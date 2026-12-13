"""POC 01 capacity pressure: how much of a cached prefix survives unrelated traffic.

One target prefix is cached, unrelated prompts fill the cache, then the target is
probed. "idle" leaves the target alone in between; "reused" requests it again
before every unrelated prompt.

    cd python && python3 -m lab.eviction --config ../configs/local/poc01_eviction.json
"""

import argparse
import csv
import json
import random
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .bench import _commit, _setup, timed_infer
from .contracts import SCHEMA_VERSION, InferenceRequest
from .workload import ROLES, shared_prefix, trip_text

CONDITIONS = ("idle", "reused")


def build_sequence(codec, seed, condition, fillers, target_tokens, filler_tokens) -> list:
    """[(phase, prompt tokens)] for one trial, ending with the probe."""
    target = shared_prefix("japan", target_tokens, seed, codec)
    other = shared_prefix("italy", filler_tokens, seed, codec)
    markers = codec.markers(fillers, other[0])

    def prompt(shared, traveler):
        return shared + codec.encode(ROLES["itinerary"]) + codec.encode(trip_text(traveler, seed))

    steps = [("prime", prompt(target, 1))]
    for i, marker in enumerate(markers):
        if condition == "reused":
            steps.append(("touch", prompt(target, 10 + i)))
        # A different first token gives every filler its own blocks.
        steps.append(("filler", prompt([marker] + other[1:], 100 + i)))
    steps.append(("probe", prompt(target, 2)))
    return steps


def run_trial(backend, codec, model, steps, max_output_tokens, label) -> list:
    if not backend.reset_cache():
        raise RuntimeError("backend cannot reset its cache; trials would leak")
    events = []
    for index, (phase, tokens) in enumerate(steps):
        text, token_ids = codec.render(tokens)
        request = InferenceRequest(
            schema_version=SCHEMA_VERSION,
            request_id="%s:%d" % (label, index),
            tenant_id="tenant-synthetic-a",
            session_id=label,
            model_id=model[0],
            model_revision=model[1],
            guide_id="japan",
            guide_version="2",
            agent_role="itinerary",
            rendered_prompt=text,
            prompt_token_ids=token_ids,
            max_output_tokens=max_output_tokens,
            temperature=0.0,
            deadline_ms=120000,
        )
        event = timed_infer(backend, request)
        events.append(dict(event, phase=phase, index=index, request_id=request.request_id))
    return events


def summarize(events) -> list:
    groups = {}
    for event in events:
        if event["repeat"] >= 0:
            groups.setdefault((event["condition"], event["fillers"]), []).append(event)
    rows = []
    for (condition, fillers), group in sorted(groups.items()):
        probes = [e for e in group if e["phase"] == "probe" and e["error"] is None]
        repeats = len({e["repeat"] for e in group})
        cached = [e["observed_cached_tokens"] for e in probes]
        ttft = [e["ttft_ms"] for e in probes]
        rows.append({
            "condition": condition,
            "fillers": fillers,
            "unrelated_tokens": sum(
                e["prompt_tokens"] or 0 for e in group if e["phase"] == "filler") // repeats,
            "trials": repeats,
            "errors": sum(e["error"] is not None for e in group),
            "median_cached_tokens": statistics.median(cached) if cached else None,
            "min_cached_tokens": min(cached, default=None),
            "max_cached_tokens": max(cached, default=None),
            "median_ttft_ms": statistics.median(ttft) if ttft else None,
        })
    return rows


def run(config: dict, out_root: Path) -> Path:
    make_backend, codec, model = _setup(config)
    backend = make_backend(True)
    repeats = config["repeats"]
    now = datetime.now(timezone.utc)
    run_id = "%s-eviction-%s" % (now.strftime("%Y%m%dT%H%M%SZ"), uuid.uuid4().hex[:6])
    out = out_root / run_id
    out.mkdir(parents=True)

    points = [(c, k) for c in CONDITIONS for k in config["fillers"]]
    order = random.Random(config["seed"])
    started, events = time.monotonic(), []
    # The first pass is discarded: it loads the model and compiles kernels.
    for repeat in range(-1, repeats):
        for condition, fillers in order.sample(points, len(points)):
            steps = build_sequence(codec, config["seed"], condition, fillers,
                                   config["target_tokens"], config["filler_tokens"])
            label = "%s:%s:%d:%d" % (run_id, condition, fillers, repeat)
            done = run_trial(backend, codec, model, steps, config["max_output_tokens"], label)
            events += [dict(e, condition=condition, fillers=fillers, repeat=repeat) for e in done]
        print("pass %d/%d done (%.0f s)" % (repeat + 1, repeats, time.monotonic() - started),
              flush=True)
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))

    rows = summarize(events)
    with (out / "eviction_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "utc_time": now.isoformat(),
        "engine": config["backend"],
        "engine_version": backend.version(),
        "commit": _commit(),
        "model": {"id": model[0], "revision": model[1]},
        "config": config,
        "errors": sum(e["error"] is not None for e in events),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "results")
    args = parser.parse_args()
    print(run(json.loads(args.config.read_text()), args.out))


if __name__ == "__main__":
    main()
