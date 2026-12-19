from lab.chat_agents import (AGENTS, build_prompt, default_guide, description, parse_facts,
                             run_conversation, tidy)
from lab.contracts import Usage


class FakeBackend:
    """Replies with its turn number and records every request."""

    def __init__(self):
        self.requests = []

    def reset_cache(self):
        return True

    def infer(self, request):
        self.requests.append(request)
        yield "reply %d." % len(self.requests)
        yield Usage(prompt_tokens=100, completion_tokens=2, observed_cached_tokens=64)


def test_shared_prompts_extend_each_other_and_private_ones_do_not():
    for layout, shared in (("shared", True), ("private", False)):
        backend, events = FakeBackend(), []
        run_conversation(backend, ("m", "1"), layout, "GUIDE", "Plan 3 days. Budget 900.", 2, 20,
                         events.append)
        prompts = [r.rendered_prompt for r in backend.requests]
        assert len(prompts) == 4 and all(r.stop == ("\n",) for r in backend.requests)
        assert (prompts[0].split("\n")[0] == prompts[1].split("\n")[0]) == shared
        # From turn 2 on, a shared prompt begins with the whole previous prompt.
        assert prompts[2].startswith(prompts[1]) == shared


def test_events_stream_in_order_and_tools_follow_the_first_friend():
    events = []
    run_conversation(FakeBackend(), ("m", "1"), "shared", "GUIDE", "Plan 3 days. Budget 900.", 1, 20,
                     events.append)
    kinds = [e["type"] for e in events]
    assert kinds == ["turn_start", "first_token", "token", "turn_end", "tool", "tool", "tool",
                     "turn_start", "first_token", "token", "turn_end"]
    assert events[3]["cached_tokens"] == 64 and "900" in events[6]["result"]
    assert [e["label"] for e in events[4:7]] == ["Opening hours", "Ticket check", "Cost check"]


def test_ticket_total_is_computed_not_guessed():
    import re
    from lab.tools import ticket_price
    facts = {"days": 5, "budget": 2500, "places": ("market", "market")}
    for seed in range(20):
        each, total, people = map(int, re.findall(r"\$?(\d+)", ticket_price("Let's see the museum.", facts, seed))[-3:])
        assert total == each * people == each * 2


def test_the_chat_log_has_stage_directions_and_ends_with_the_speakers_name():
    sam, priya = AGENTS
    prompt = build_prompt("shared", priya, "NOTES", "Plan 3 days.", ["Sam: Let's go.", "(Cost check: ok)"])
    assert prompt.endswith("Chat:\n[Sam suggests a specific place and says why]\nSam: Let's go.\n"
                           "(Cost check: ok)\n[Priya asks how much the tickets cost]\nPriya:")
    assert "itinerary" not in prompt.lower() and "agent" not in prompt.lower()
    assert description("private", sam).startswith("You are Sam, texting your friend Priya")
    assert description("shared", sam) == description("shared", priya)


def test_tidy_keeps_one_whole_message():
    assert tidy("Sam: Sounds great! Let's start at the market. And then we could", "Sam") == "Sounds great! Let's start at the market."
    assert tidy("Fine.\nPriya: next line", "Sam") == "Fine."
    assert tidy("   ", "Sam") == "(no answer)"
    assert tidy('"Hi! Want to go? It is cheap. Really cheap."', "Sam") == "Hi! Want to go?"
    assert tidy("Just one thought here.", "Sam") == "Just one thought here."
    assert tidy("What time? (That would be 10:00.", "Priya") == "What time?"


def test_default_guide_is_plain_text():
    guide = default_guide()
    assert "area" not in guide and "version" not in guide and len(guide) < 12000


def test_facts_are_read_or_assumed():
    assert parse_facts("Plan 7 days in the old-town. Budget 3,500") == {
        "days": 7, "budget": 3500, "places": ("old-town", "old-town"), "assumed": []}
    assert parse_facts("somewhere nice")["assumed"] == ["days", "budget"]


def test_pace_waits_between_turns_but_not_before_the_first():
    pauses, events = [], []
    run_conversation(FakeBackend(), ("m", "1"), "shared", "GUIDE", "Plan 3 days. Budget 900.", 2, 20,
                     events.append, pace=1.0, sleep=pauses.append)
    assert len(pauses) == 3 * 4 and set(pauses) == {0.25}  # three gaps between four turns
    quiet = []
    run_conversation(FakeBackend(), ("m", "1"), "shared", "GUIDE", "Plan 3 days.", 1, 20,
                     events.append, sleep=quiet.append)
    assert quiet == []


def test_junk_reply_is_retried_and_the_wait_covers_it():
    from lab.chat_agents import is_junk
    assert is_junk("2.") and not is_junk("Let's go to the market.")
    answers = iter(["2.", "Let's go to the market. It is lovely."] + ["Fine by me."] * 5)

    class Flaky(FakeBackend):
        def infer(self, request):
            yield next(answers)
            yield Usage(prompt_tokens=10, completion_tokens=3, observed_cached_tokens=0)

    events = []
    run_conversation(Flaky(), ("m", "1"), "shared", "G", "Plan 3 days.", 1, 20, events.append)
    first_turn = [e for e in events if e["turn"] == 0]
    assert [e["type"] for e in first_turn].count("retry") == 1
    assert [e["reply"] for e in first_turn if e["type"] == "turn_end"][0].startswith("Let's go")
