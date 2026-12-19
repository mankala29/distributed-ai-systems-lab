"""POC 01, experiment F: two agents take turns on one trip, timed turn by turn.

The itinerary agent and the budget agent each answer in turn and each reads what the
other said. A short loop coordinates them: build a prompt, call the local model, keep
the first line of the reply, pass it on. The agents never run at the same moment and
the number of rounds is fixed. After each itinerary reply the loop runs two small tools
(opening hours and a cost estimate over synthetic data) and adds their results to the
conversation, so the prompt grows the way an agent's context does. The model does not
choose the tools; Qwen3-0.6B is too small to call them reliably.

Two prompt layouts are compared:
  private  each agent's own instructions come first, then the guide
  shared   the guide and both agents' instructions come first, so every turn starts
           the same way and each prompt extends the one before it

    cd python && python3 -m lab.agents --config ../configs/local/poc01_agents.json
"""

import argparse
import csv
import json
import random
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .bench import _commit, _setup, timed_infer
from .contracts import SCHEMA_VERSION, InferenceRequest
from .prefix import common_prefix_len
from .tools import run_tools
from .workload import ROLES, shared_prefix, trip_facts, trip_text

LAYOUTS = ("private", "shared")


class Agent:
    """One participant: a role, and the prompt it sees on its turn."""

    def __init__(self, key, name):
        self.key, self.name = key, name

    @property
    def label(self):
        return "%s agent:" % self.name

    def cue(self, codec):
        """The speaker label that ends the prompt and starts this agent's reply."""
        return codec.encode("\n" + self.label)

    def prompt(self, codec, layout, guide, trip, transcript):
        if layout == "shared":
            head = guide + codec.encode("".join(ROLES[a.key] for a in AGENTS))
        else:
            head = codec.encode(ROLES[self.key]) + guide
        body = list(trip)
        for label, text in transcript:
            body += codec.encode("\n" + label) + codec.encode(" " + text)
        return head + body + self.cue(codec)


AGENTS = (Agent("itinerary", "Itinerary"), Agent("budget", "Budget"))


def first_line(text: str) -> str:
    """Raw completions keep going; an agent's reply is its first line."""
    lines = text.strip().splitlines()
    return lines[0].strip() if lines else "(no answer)"


def take_turn(backend, codec, model, agent, tokens, max_output_tokens, label) -> dict:
    text, token_ids = codec.render(tokens)
    request = InferenceRequest(
        schema_version=SCHEMA_VERSION,
        request_id=label,
        tenant_id="tenant-synthetic-a",
        session_id=label.rsplit(":", 1)[0],
        model_id=model[0],
        model_revision=model[1],
        guide_id="japan",
        guide_version="2",
        agent_role=agent.key,
        rendered_prompt=text,
        prompt_token_ids=token_ids,
        max_output_tokens=max_output_tokens,
        temperature=0.0,
        deadline_ms=120000,
    )
    return timed_infer(backend, request)


def converse(backend, codec, model, layout, guide, traveler, seed, rounds,
             max_output_tokens, label, on_turn=None) -> list:
    """One conversation from an empty cache; returns one event per turn.

    `on_turn(event)` is called after each turn, tools included, for live display.
    """
    if not backend.reset_cache():
        raise RuntimeError("backend cannot reset its cache; conversations would leak")
    trip = codec.encode(trip_text(traveler, seed))
    facts = trip_facts(traveler, seed)
    transcript, history, events = [], [], []
    for round_number in range(1, rounds + 1):
        for agent in AGENTS:
            tokens = agent.prompt(codec, layout, guide, trip, transcript)
            turn = len(events)
            event = take_turn(backend, codec, model, agent, tokens, max_output_tokens,
                              "%s:%d" % (label, turn))
            event.update(
                layout=layout, turn=turn, round=round_number, agent=agent.key,
                reusable_prefix_tokens=max(
                    (common_prefix_len(tokens, old) for old in history), default=0),
            )
            history.append(tokens)
            events.append(event)
            if event["error"]:
                break
            reply = first_line(event["output"])
            transcript.append((agent.label, reply))
            event["tool_results"] = []
            if agent.key == "itinerary":
                # The loop, not the model, decides to run the tools.
                for name, result in run_tools(reply, facts, seed):
                    transcript.append(("Tool %s:" % name, result))
                    event["tool_results"].append("%s: %s" % (name, result))
            if on_turn:
                on_turn(event)
        else:
            continue
        break
    return events


def summarize(events) -> list:
    rows = []
    groups = {}
    for event in events:
        if event["repeat"] >= 0 and event["error"] is None:
            groups.setdefault((event["layout"], event["turn"]), []).append(event)
    for (layout, turn), group in sorted(groups.items()):
        rows.append({
            "layout": layout,
            "turn": turn,
            "agent": group[0]["agent"],
            "round": group[0]["round"],
            "runs": len(group),
            "median_prompt_tokens": statistics.median(e["prompt_tokens"] for e in group),
            "median_cached_tokens": statistics.median(e["observed_cached_tokens"] for e in group),
            "median_cached_share": statistics.median(
                e["observed_cached_tokens"] / e["prompt_tokens"] for e in group),
            "median_ttft_ms": statistics.median(e["ttft_ms"] for e in group),
        })
    return rows


TITLES = {
    "private": ("Each agent starts with its own instructions",
                "so the two agents' prompts begin differently"),
    "shared": ("Both agents read one shared conversation",
               "so every prompt begins the same way"),
}


def plot(rows, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted = "#fcfcfb", "#0b0b0b", "#52514e"
    plt.rcParams.update({"font.size": 12, "text.color": ink})
    figure, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True, sharex=True,
                                facecolor=surface)
    longest = max(r["median_ttft_ms"] for r in rows)
    for axis, layout in zip(axes, LAYOUTS):
        part = [r for r in rows if r["layout"] == layout]
        for y, row in enumerate(part):
            wait, share = row["median_ttft_ms"], row["median_cached_share"]
            axis.barh(y, wait, height=0.6, color="#eb6834" if share >= 0.5 else "#2a78d6")
            axis.text(wait + longest * 0.015, y, "%.2f s, %d%% remembered" % (wait / 1000, round(share * 100)),
                      va="center", fontsize=11)
        axis.set_yticks(range(len(part)), ["%s, round %d" % (r["agent"].capitalize(), r["round"])
                                           for r in part])
        axis.tick_params(axis="y", length=0, pad=8)
        axis.set_xticks([])
        axis.set_xlim(0, longest * 1.9)
        axis.set_title(TITLES[layout][0], loc="left", fontsize=13, pad=26)
        axis.text(0, 1.02, TITLES[layout][1], transform=axis.transAxes, color=muted)
        axis.set_facecolor(surface)
        for side in axis.spines.values():
            side.set_visible(False)
    axes[0].invert_yaxis()
    figure.suptitle("Two travel agents take turns: how long before each one answers?",
                    x=0.02, ha="left", fontsize=17)
    figure.text(0.02, 0.02, "Orange: most of the prompt was remembered. Blue: most of it was read "
                "again.\nBetween turns the program runs two small tools and adds their results. "
                "Real timings, middle of 5 runs, Qwen3-0.6B on one Mac.",
                color=muted, fontsize=9)
    figure.tight_layout(rect=(0, 0.07, 1, 0.95))
    figure.savefig(out / "agents.png", dpi=160, facecolor=surface)
    plt.close(figure)


def run(config: dict, out_root: Path) -> Path:
    make_backend, codec, model = _setup(config)
    backend = make_backend(True)
    now = datetime.now(timezone.utc)
    run_id = "%s-agents-%s" % (now.strftime("%Y%m%dT%H%M%SZ"), uuid.uuid4().hex[:6])
    out = out_root / run_id
    out.mkdir(parents=True)
    guide = shared_prefix("japan", config["guide_tokens"], config["seed"], codec)
    order, events = random.Random(config["seed"]), []
    # The first pass is discarded: it loads the model and compiles kernels.
    for repeat in range(-1, config["repeats"]):
        for layout in order.sample(LAYOUTS, len(LAYOUTS)):
            label = "%s:%s:%d" % (run_id, layout, repeat)
            done = converse(backend, codec, model, layout, guide, repeat + 2, config["seed"],
                            config["rounds"], config["max_output_tokens"], label)
            events += [dict(e, repeat=repeat) for e in done]
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    errors = sum(e["error"] is not None for e in events)
    if errors:
        raise SystemExit("%d turns failed; see %s" % (errors, out / "events.jsonl"))

    rows = summarize(events)
    with (out / "agents_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = []
    for layout in LAYOUTS:
        lines.append("## Layout: %s (first measured conversation)\n" % layout)
        for e in (e for e in events if e["repeat"] == 0 and e["layout"] == layout):
            lines.append("- **%s, round %d:** %s" % (e["agent"], e["round"], first_line(e["output"])))
            lines += ["  - tool %s" % result for result in e.get("tool_results", [])]
        lines.append("")
    (out / "conversation.md").write_text("\n".join(lines))
    manifest = {
        "run_id": run_id,
        "utc_time": now.isoformat(),
        "engine": config["backend"],
        "engine_version": backend.version(),
        "commit": _commit(),
        "model": {"id": model[0], "revision": model[1]},
        "config": config,
        "errors": errors,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plot(rows, out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "results")
    args = parser.parse_args()
    out = run(json.loads(args.config.read_text()), args.out)
    print((out / "agents_results.csv").read_text())
    print((out / "conversation.md").read_text())
    print(out / "agents.png")


if __name__ == "__main__":
    main()
