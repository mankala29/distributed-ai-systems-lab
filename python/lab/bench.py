"""POC 01 benchmark CLI: run prefix cases with cache off and on, keep raw events.

    cd python && python3 -m lab.bench --config ../configs/local/poc01_mock.json
"""

import argparse
import csv
import hashlib
import json
import platform
import statistics
import subprocess
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .contracts import SCHEMA_VERSION, InferenceRequest, Usage
from .mock_backend import MockBackend
from .prefix import common_prefix_len
from .workload import MOCK_TOKENIZER, build_cases, tokenize

CONDITIONS = ("cache_off", "cache_on")


def timed_infer(backend, request, clock=time.monotonic_ns) -> dict:
    """TTFT runs from submission to the first actual token."""
    start = clock()
    first, output, usage, error = None, [], Usage(), None
    try:
        for item in backend.infer(request):
            if isinstance(item, Usage):
                usage = item
            elif item:
                if first is None:
                    first = clock()
                output.append(item)
    except Exception as exc:  # A failed request is a recorded outcome.
        error = "%s: %s" % (type(exc).__name__, exc)
    end = clock()
    return dict(
        asdict(usage),
        output="".join(output),
        ttft_ms=None if first is None else (first - start) / 1e6,
        end_to_end_ms=(end - start) / 1e6,
        error=error,
    )


def run_case(backend, case, condition, run_id, max_output_tokens) -> list:
    if not backend.reset_cache():
        raise RuntimeError("backend cannot reset its cache; conditions would leak")
    events, history = [], []
    phases = [("warmup", p) for p in case["priming"]] + [("measured", p) for p in case["measured"]]
    for index, (phase, prompt) in enumerate(phases):
        request = InferenceRequest(
            schema_version=SCHEMA_VERSION,
            request_id="%s:%s:%s:%d" % (run_id, case["case_id"], condition, index),
            tenant_id="tenant-synthetic-a",
            session_id=case["case_id"],
            model_id="mock-model",
            model_revision="0",
            guide_id=case["guide_id"],
            guide_version=case["guide_version"],
            agent_role=prompt["agent_role"],
            rendered_prompt=prompt["prompt"],
            max_output_tokens=max_output_tokens,
            temperature=0.0,
            deadline_ms=30000,
        )
        tokens = tokenize(prompt["prompt"])
        reusable = max((common_prefix_len(tokens, old) for old in history), default=0)
        history.append(tokens)
        event = timed_infer(backend, request)
        event.update(
            run_id=run_id,
            request_id=request.request_id,
            case_id=case["case_id"],
            condition=condition,
            phase=phase,
            index=index,
            reusable_prefix_tokens=reusable,
        )
        events.append(event)
    return events


def _median(values):
    known = [v for v in values if v is not None]
    return statistics.median(known) if known else None


def _total(values):
    """Sum, or None if any value is unknown."""
    values = list(values)
    return None if not values or None in values else sum(values)


def summarize(events) -> list:
    groups = {}
    for event in events:
        if event["phase"] == "measured":
            groups.setdefault((event["case_id"], event["condition"]), []).append(event)
    off_outputs = {
        (e["case_id"], e["index"]): e["output"]
        for e in events
        if e["condition"] == "cache_off" and e["error"] is None
    }
    rows = []
    for (case_id, condition), group in groups.items():
        rows.append({
            "case_id": case_id,
            "condition": condition,
            "requests": len(group),
            "errors": sum(e["error"] is not None for e in group),
            "output_matches_cache_off": all(
                e["output"] == off_outputs.get((case_id, e["index"])) for e in group
            ),
            "median_ttft_ms": _median(e["ttft_ms"] for e in group),
            "median_end_to_end_ms": _median(e["end_to_end_ms"] for e in group),
            "prompt_tokens": _total(e["prompt_tokens"] for e in group),
            "reusable_prefix_tokens": _total(e["reusable_prefix_tokens"] for e in group),
            "predicted_cached_tokens": _total(e["predicted_cached_tokens"] for e in group),
            "observed_cached_tokens": _total(e["observed_cached_tokens"] for e in group),
        })
    return rows


def _commit():
    """Current commit, suffixed -dirty if the tree has changes; None outside git."""
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=Path(__file__).parent, check=True,
            capture_output=True, text=True,
        ).stdout.strip()

    try:
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def run(config: dict, out_root: Path) -> Path:
    if config["backend"] != "mock":
        raise SystemExit("only the mock backend exists so far")
    now = datetime.now(timezone.utc)
    run_id = "%s-%s" % (now.strftime("%Y%m%dT%H%M%SZ"), uuid.uuid4().hex[:6])
    out = out_root / run_id
    out.mkdir(parents=True)

    cases = build_cases(config["seed"], tuple(config["shared_lengths"]))
    case_text = "".join(json.dumps(c, sort_keys=True) + "\n" for c in cases)
    (out / "prefix_cases.jsonl").write_text(case_text)

    events = []
    for condition in CONDITIONS:
        backend = MockBackend(condition == "cache_on", config["block_size"])
        for case in cases:
            events += run_case(backend, case, condition, run_id, config["max_output_tokens"])
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))

    rows = summarize(events)
    with (out / "cache_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = asdict(MockBackend().capabilities())
    (out / "capabilities.json").write_text(json.dumps(report, indent=2) + "\n")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "utc_time": now.isoformat(),
        "mode": "mock",
        "engine": "mock",
        "engine_version": None,
        "commit": _commit(),
        "model": None,
        "tokenizer": MOCK_TOKENIZER,
        "hardware_os": platform.platform(),
        "python": platform.python_version(),
        "quantization": None,
        "cache_dtype": None,
        "config": config,
        "warmup_method": "cache reset per case and condition, then the case's priming requests",
        "input_sha256": hashlib.sha256(case_text.encode()).hexdigest(),
        "metrics_available": ["client_ttft_ms", "end_to_end_ms", "predicted_cached_tokens"],
        "errors": sum(e["error"] is not None for e in events),
        "skips": [],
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
