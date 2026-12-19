"""Live demo: two travel agents take turns, with the wait before each answer.

    sh scripts/demo.sh            # starts the local model, runs this, stops the model
    cd python && python3 -m lab.demo --config ../configs/local/poc01_agents.json

Needs a running server (scripts/serve_vllm.sh). Prompts are the same as experiment F.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .agents import AGENTS, LAYOUTS, TITLES, converse, first_line
from .bench import _setup
from .workload import shared_prefix

COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ


def paint(text, code):
    return "\033[%sm%s\033[0m" % (code, text) if COLOR else text


def short(text, width=78):
    return text if len(text) <= width else text[:width - 1].rstrip() + "…"


def show(event, pace):
    wait = event["ttft_ms"] / 1000
    share = event["observed_cached_tokens"] / event["prompt_tokens"]
    remembered = share >= 0.5
    bar = "█" * max(1, round(wait * 40))
    print("  Turn %d  %-9s %s %s" % (
        event["turn"] + 1, event["agent"].capitalize(), paint(bar, "38;5;208" if remembered else "38;5;33"),
        "%.2f s" % wait))
    print("          prompt %d tokens, remembered %s" % (
        event["prompt_tokens"], paint("%d%%" % round(share * 100), "1")))
    print("          says: %s" % short(first_line(event["output"])))
    for result in event.get("tool_results", []):
        print("          tool: %s" % short(result))
    print(flush=True)
    time.sleep(pace)


def run(config, pace):
    make_backend, codec, model = _setup(config)
    backend = make_backend(True)
    guide = shared_prefix("japan", config["guide_tokens"], config["seed"], codec)
    args = (codec, model)

    print(paint("Two travel agents, one Japan guide (%d tokens)" % config["guide_tokens"], "1"))
    print("Orange bar: most of the prompt was remembered. Blue bar: it was read again.\n")
    print("Warming up the model (not shown)...", flush=True)
    converse(backend, *args, "shared", guide, 0, config["seed"], 1, config["max_output_tokens"], "demo:warmup")

    totals = {}
    for layout in LAYOUTS:
        print(paint("%s, %s" % TITLES[layout], "1"))
        events = converse(backend, *args, layout, guide, 1, config["seed"], config["rounds"],
                          config["max_output_tokens"], "demo:" + layout, on_turn=lambda e: show(e, pace))
        totals[layout] = sum(e["ttft_ms"] for e in events) / 1000
    print(paint("Total waiting over %d turns" % len(events), "1"))
    for layout in LAYOUTS:
        print("  %-8s %.2f s" % (layout, totals[layout]))
    print("\nWhat goes first in the prompt decides what the next agent can reuse.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--pace", type=float, default=1.0, help="seconds to pause after each turn")
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.pace)


if __name__ == "__main__":
    main()
