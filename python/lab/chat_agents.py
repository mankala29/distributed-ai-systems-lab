"""Sam and Priya, two friends planning a trip, text each other in turns: the web demo's engine.

The prompt is a plain chat log ("Sam: ...", "Priya: ...") that ends with the next
speaker's name, so the model only has to write that person's next line. The friends
never run at the same moment, the loop (not the model) chooses the tools, and nothing
is sandboxed: the tools are plain functions over made-up data.

Two prompt layouts, as in experiment F:
  private  the description at the very top is about this speaker only, so the two
           friends' prompts begin differently
  shared   the description is the same for both, so each prompt extends the one before
"""

import random
import re
import time

from .contracts import SCHEMA_VERSION, InferenceRequest
from .tools import run_tools
from .workload import _PLACES

LAYOUTS = ("private", "shared")
# (key, name, what the page shows, what they are like). Two friends on one trip.
AGENTS = (
    ("itinerary", "Sam", "picks the places",
     "Sam loves choosing the places to visit and always names a specific place from the travel notes. Sam answers questions and never asks them."),
    ("budget", "Priya", "watches the budget",
     "Priya keeps an eye on the money and the time, and asks pointed questions before she agrees to anything."),
)
# What each turn is for, so the chat has real questions and answers in it.
GOALS = (
    "name one specific place from the travel notes and give one reason for choosing it",
    "ask one pointed question about the cost or the time it would take",
    "answer Priya's question directly, in a sentence, and adjust the plan",
    "agree to the museum, market or other place Sam named, and say it fits the budget",
    "name one more place for the remaining days and give one reason",
    "ask one pointed question about getting there or the opening hours",
)
TEXTING = ("They text like friends: each message is one or two short, friendly sentences that "
           "answer what the other just said.")
TOOL_LABELS = {"opening_hours": "Opening hours", "estimate_cost": "Cost check"}
DEFAULT_REQUEST = ("Plan 5 days in Japan together. We love the market, the garden and the old-town. "
                   "Budget $2,500 in total. Keep it relaxed, no more than two stops a day.")

_FEELS = ("quiet", "lively", "historic", "small", "popular", "hidden", "restored")
_FACTS = ("opens early in the morning", "is lovely at sunset", "is best explored on foot",
          "has a good little cafe nearby", "is a short walk from the station",
          "is quieter on weekday mornings", "has a stall selling local snacks",
          "closes early on Mondays", "is popular with families", "has a view over the water")


def default_guide(sentences: int = 85, seed: int = 11) -> str:
    """Plain made-up travel notes, about 1,000 tokens: readable, no codes or numbers."""
    rng = random.Random("friendly:%d" % seed)
    notes = ("The %s %s %s." % (rng.choice(_FEELS), rng.choice(_PLACES), rng.choice(_FACTS))
             for _ in range(sentences))
    return "Japan travel notes. All places and prices here are made up. " + " ".join(notes)


def description(layout: str, agent: tuple) -> str:
    if layout == "shared":
        return "Sam and Priya are friends planning a trip together. %s %s %s" % (
            AGENTS[0][3], AGENTS[1][3], TEXTING)
    mate = next(x for x in AGENTS if x is not agent)
    return "%s is planning a trip with a friend, %s. %s %s" % (agent[1], mate[1], agent[3], TEXTING)


def build_prompt(layout: str, agent: tuple, guide: str, request_text: str, transcript: list,
                 turn: int = 0) -> str:
    """The chat log so far, then this turn's goal, then the speaker's name for the model to continue."""
    log = "".join(line + "\n" for line in transcript)
    goal = GOALS[turn] if turn < len(GOALS) else "keep the plan moving without repeating yourself"
    return "%s\n\nTravel notes:\n%s\n\nWhat they want: %s\n\nChat:\n%s\nNext message, from %s. %s should %s.\n%s:" % (
        description(layout, agent), guide, request_text, log, agent[1], agent[1], goal, agent[1])


def tidy(reply: str, name: str) -> str:
    """One chat message: no repeated name or quote marks, at most two whole sentences."""
    first = reply.strip().splitlines()[0] if reply.strip() else ""
    text = re.sub(r"^\s*(Sam|Priya)\s*:\s*", "", first).strip().strip('"\u201c\u201d').strip()
    sentences = re.findall(r"[^.!?]*[.!?]", text)  # whole sentences only; drops a cut-off tail
    text = ("".join(sentences[:2]).strip() if sentences else text)
    if text.count("(") > text.count(")"):  # a bracket the model never closed
        text = text[:text.rindex("(")].strip()
    return text or "(no answer)"


def parse_facts(request_text: str) -> dict:
    """Days and budget for the tools, read from the request or assumed."""
    days = re.search(r"(\d{1,2})[\s-]*days?", request_text, re.I)
    budget = re.search(r"(?:\$|budget(?:\s+of)?\s*)\s*(\d[\d,]{2,6})", request_text, re.I)
    place = next((w for w in re.findall(r"[a-z-]+", request_text.lower()) if w in _PLACES), "market")
    facts = {"days": int(days.group(1)) if days else 5,
             "budget": int(budget.group(1).replace(",", "")) if budget else 2000,
             "places": (place, place)}
    facts["assumed"] = [n for n, found in (("days", days), ("budget", budget)) if not found]
    return facts


def pause(seconds, should_stop=lambda: False, sleep=time.sleep):
    """Wait between turns for a screen recording. Never inside a timed request."""
    for _ in range(int(seconds / 0.25)):
        if should_stop():
            return
        sleep(0.25)


def run_conversation(backend, model, layout, guide, request_text, rounds, max_output_tokens,
                     emit, reset_cache=True, should_stop=lambda: False, pace=0.0,
                     sleep=time.sleep) -> list:
    """Run one conversation, calling emit(event dict) as it goes; returns turn summaries.

    `pace` is seconds to wait before each turn after the first. The wait happens outside
    the timed request, so the waits shown are the real ones.
    """
    if reset_cache and not backend.reset_cache():
        raise RuntimeError("backend cannot reset its cache")
    facts = parse_facts(request_text)
    transcript, summaries = [], []
    for round_number in range(1, rounds + 1):
        for agent in AGENTS:
            if summaries:
                pause(pace, should_stop, sleep)
            if should_stop():
                return summaries
            turn = len(summaries)
            who = {"layout": layout, "turn": turn, "agent": agent[0], "name": agent[1],
                   "role": agent[2], "round": round_number}
            request = InferenceRequest(
                schema_version=SCHEMA_VERSION, request_id="chat:%s:%d" % (layout, turn),
                tenant_id="tenant-synthetic-a", session_id="chat:" + layout, model_id=model[0],
                model_revision=model[1], guide_id="japan", guide_version="3", agent_role=agent[0],
                rendered_prompt=build_prompt(layout, agent, guide, request_text, transcript, turn),
                max_output_tokens=max_output_tokens, temperature=0.7, deadline_ms=120000,
                stop=("\n",))
            emit(dict(who, type="turn_start"))
            start, first, parts, usage = time.monotonic_ns(), None, [], None
            for item in backend.infer(request):
                if isinstance(item, str):
                    if first is None:
                        first = time.monotonic_ns()
                        emit(dict(who, type="first_token", ttft_ms=(first - start) / 1e6))
                    parts.append(item)
                    emit(dict(who, type="token", text=item))
                else:
                    usage = item
            end = time.monotonic_ns()
            said = tidy("".join(parts), agent[1])
            summary = dict(who, ttft_ms=None if first is None else (first - start) / 1e6,
                           end_to_end_ms=(end - start) / 1e6, prompt_tokens=usage.prompt_tokens,
                           cached_tokens=usage.observed_cached_tokens,
                           completion_tokens=usage.completion_tokens, reply=said)
            emit(dict(summary, type="turn_end"))
            summaries.append(summary)
            transcript.append("%s: %s" % (agent[1], said))
            if agent[0] == "itinerary":
                for name, result in run_tools(said, facts, 11):
                    label = TOOL_LABELS[name]
                    transcript.append("(%s: %s)" % (label, result))
                    emit(dict(who, type="tool", tool=name, label=label, result=result))
    return summaries
