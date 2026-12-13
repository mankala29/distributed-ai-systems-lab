"""POC 01 as a travel story: two agents share one Japan guide; one bar per timed moment.

    cd python && python3 -m lab.story --config ../configs/local/poc01_eviction.json
"""

import argparse
import csv
import json
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .bench import _commit, _setup
from .eviction import run_trial
from .workload import ROLES, shared_prefix, trip_text

CROWD = 10  # enough unrelated prompts to overflow the cache

# (phase, what happened), in story order. Other requests are not drawn.
MOMENTS = (
    ("first", "1. Itinerary agent asks first"),
    ("again", "2. Budget agent asks right after"),
    ("forgotten", "3. After lots of other trips\n(nobody asked about Japan)\nItinerary agent asks"),
    ("back", "4. Budget agent asks right after"),
    ("kept", "5. After lots more other trips\n(Japan planners kept asking)\nItinerary agent asks"),
)


def build_story(codec, seed, target_tokens, filler_tokens, crowd=CROWD) -> list:
    """[(phase, prompt tokens)] for one telling."""
    guide = shared_prefix("japan", target_tokens, seed, codec)
    other = shared_prefix("italy", filler_tokens, seed, codec)
    markers = codec.markers(2 * crowd, other[0])

    def prompt(shared, traveler, role="itinerary"):
        return shared + codec.encode(ROLES[role]) + codec.encode(trip_text(traveler, seed))

    def stranger(i):
        # A different first token gives every stranger their own cache blocks.
        return ("other", prompt([markers[i]] + other[1:], 100 + i))

    steps = [("first", prompt(guide, 1)), ("again", prompt(guide, 2, "budget"))]
    steps += [stranger(i) for i in range(crowd)]
    steps += [("forgotten", prompt(guide, 3)), ("back", prompt(guide, 4, "budget"))]
    for i in range(crowd):
        steps += [("japan", prompt(guide, 10 + i)), stranger(crowd + i)]
    steps.append(("kept", prompt(guide, 5)))
    return steps


def summarize(events) -> list:
    rows = []
    for phase, label in MOMENTS:
        group = [e for e in events if e["phase"] == phase and e["repeat"] >= 0]
        rows.append({
            "moment": phase,
            "label": label.replace("\n", " "),
            "runs": len(group),
            "median_ttft_ms": statistics.median(e["ttft_ms"] for e in group),
            "median_cached_tokens": statistics.median(e["observed_cached_tokens"] for e in group),
        })
    return rows


def plot(rows, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted = "#fcfcfb", "#0b0b0b", "#52514e"
    plt.rcParams.update({"font.size": 12, "text.color": ink})
    figure, axis = plt.subplots(figsize=(11, 6), facecolor=surface)
    longest = max(r["median_ttft_ms"] for r in rows)
    for y, (row, (_, label)) in enumerate(zip(rows, MOMENTS)):
        wait = row["median_ttft_ms"]
        # Color and words both say whether the guide was remembered.
        remembered = row["median_cached_tokens"] > 0
        axis.barh(y, wait, height=0.6, color="#eb6834" if remembered else "#2a78d6")
        axis.text(wait + longest * 0.015, y, "%.2f seconds  %s" % (
            wait / 1000, "remembered the guide" if remembered else "read the whole guide"),
            va="center", fontsize=12)
    axis.set_yticks(range(len(rows)), [label for _, label in MOMENTS])
    axis.tick_params(axis="y", length=0, pad=10)
    axis.set_xticks([])
    axis.set_xlim(0, longest * 1.75)
    axis.invert_yaxis()
    axis.set_facecolor(surface)
    for side in axis.spines.values():
        side.set_visible(False)
    figure.suptitle("Planning a trip to Japan: how long before the assistant answers?",
                    x=0.02, ha="left", fontsize=18)
    figure.text(0.02, 0.89, "Two helpers, one Japan travel guide. Shorter bar = less waiting.", color=muted)
    figure.text(0.02, 0.02, "Real timings, middle value of 5 runs: one Mac, a small model, "
                "a guide of 1,024 tokens (pieces of words).", color=muted, fontsize=9)
    figure.tight_layout(rect=(0, 0.05, 1, 0.9))
    figure.savefig(out / "story.png", dpi=160, facecolor=surface)
    plt.close(figure)


def run(config: dict, out_root: Path) -> Path:
    make_backend, codec, model = _setup(config)
    backend = make_backend(True)
    now = datetime.now(timezone.utc)
    run_id = "%s-story-%s" % (now.strftime("%Y%m%dT%H%M%SZ"), uuid.uuid4().hex[:6])
    out = out_root / run_id
    out.mkdir(parents=True)
    steps = build_story(codec, config["seed"], config["target_tokens"], config["filler_tokens"])
    events = []
    # The first telling is discarded: it loads the model and compiles kernels.
    for repeat in range(-1, config["repeats"]):
        done = run_trial(backend, codec, model, steps, config["max_output_tokens"],
                         "%s:%d" % (run_id, repeat))
        events += [dict(e, repeat=repeat) for e in done]
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    errors = sum(e["error"] is not None for e in events)
    if errors:
        raise SystemExit("%d requests failed; see %s" % (errors, out / "events.jsonl"))
    rows = summarize(events)
    with (out / "story_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "run_id": run_id,
        "utc_time": now.isoformat(),
        "engine": config["backend"],
        "engine_version": backend.version(),
        "commit": _commit(),
        "model": {"id": model[0], "revision": model[1]},
        "config": config,
        "crowd": CROWD,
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
    print((out / "story_results.csv").read_text())
    print(out / "story.png")


if __name__ == "__main__":
    main()
