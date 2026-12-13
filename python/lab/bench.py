"""POC 01 benchmark CLI: run prefix cases with cache off and on, keep raw events.

    cd python && python3 -m lab.bench --config ../configs/local/poc01_mock.json
    cd python && python3 -m lab.bench --config ../configs/local/poc01_vllm.json
"""

import argparse
import csv
import hashlib
import json
import platform
import random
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
from .vllm_backend import VllmBackend, VllmCodec
from .workload import MockCodec, build_cases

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


def run_case(backend, case, condition, run_id, max_output_tokens, codec=None,
             model=("mock-model", "0"), repeat=0) -> list:
    if not backend.reset_cache():
        raise RuntimeError("backend cannot reset its cache; conditions would leak")
    events, history = [], []
    phases = [("warmup", p) for p in case["priming"]] + [("measured", p) for p in case["measured"]]
    for index, (phase, prompt) in enumerate(phases):
        tokens = prompt["tokens"]
        text, token_ids = codec.render(tokens)
        if not backend.cache_enabled:
            backend.reset_cache()  # before the clock starts
        request = InferenceRequest(
            schema_version=SCHEMA_VERSION,
            request_id="%s:%s:%s:%d:%d" % (run_id, case["case_id"], condition, repeat, index),
            tenant_id="tenant-synthetic-a",
            session_id=case["case_id"],
            model_id=model[0],
            model_revision=model[1],
            guide_id=case["guide_id"],
            guide_version=case["guide_version"],
            agent_role=prompt["agent_role"],
            rendered_prompt=text,
            prompt_token_ids=token_ids,
            max_output_tokens=max_output_tokens,
            temperature=0.0,
            deadline_ms=120000,
        )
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
            repeat=repeat,
            reusable_prefix_tokens=reusable,
        )
        events.append(event)
    return events


def _median(values):
    known = [v for v in values if v is not None]
    return statistics.median(known) if known else None


def _mean(values):
    known = [v for v in values if v is not None]
    return statistics.fmean(known) if known else None


def _quartile(values, which):
    known = [v for v in values if v is not None]
    return statistics.quantiles(known, n=4, method="inclusive")[which] if len(known) > 1 else None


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
        (e["case_id"], e.get("repeat", 0), e["index"]): e["output"]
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
                e["output"] == off_outputs.get((case_id, e.get("repeat", 0), e["index"])) for e in group
            ),
            "median_ttft_ms": _median(e["ttft_ms"] for e in group),
            "mean_ttft_ms": _mean(e["ttft_ms"] for e in group),
            "p25_ttft_ms": _quartile((e["ttft_ms"] for e in group), 0),
            "p75_ttft_ms": _quartile((e["ttft_ms"] for e in group), 2),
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


def _setup(config):
    """(backend factory, codec, (model id, revision))."""
    if config["backend"] == "mock":
        return (lambda cached: MockBackend(cached, config["block_size"]),
                MockCodec(), ("mock-model", "0"))
    if config["backend"] != "vllm-metal":
        raise SystemExit("unknown backend: " + config["backend"])
    url, model = config["base_url"], config["model"]
    if not VllmBackend(url, model).health():
        raise SystemExit("no server at %s; run: sh scripts/serve_vllm.sh" % url)
    ref = Path.home() / ".cache/huggingface/hub" / ("models--" + model.replace("/", "--")) / "refs/main"
    revision = ref.read_text().strip() if ref.exists() else "unknown"
    return (lambda cached: VllmBackend(url, model, cached), VllmCodec(url, model), (model, revision))


def run(config: dict, out_root: Path) -> Path:
    make_backend, codec, model = _setup(config)
    real = config["backend"] != "mock"
    repeats = config.get("repeats", 1)
    now = datetime.now(timezone.utc)
    run_id = "%s-%s" % (now.strftime("%Y%m%dT%H%M%SZ"), uuid.uuid4().hex[:6])
    out = out_root / run_id
    out.mkdir(parents=True)

    cases = build_cases(config["seed"], tuple(config["shared_lengths"]), codec=codec)
    case_text = "".join(json.dumps(c, sort_keys=True) + "\n" for c in cases)
    (out / "prefix_cases.jsonl").write_text(case_text)

    backends = {c: make_backend(c == "cache_on") for c in CONDITIONS}
    order = random.Random(config["seed"])
    events = []
    # A real engine gets one discarded pass first, to load the model and compile kernels.
    for repeat in range(-1 if real else 0, repeats):
        for case in cases:
            # Pair the two conditions and alternate which goes first.
            for condition in order.sample(CONDITIONS, len(CONDITIONS)):
                done = run_case(backends[condition], case, condition, run_id,
                                config["max_output_tokens"], codec, model, repeat)
                if repeat < 0:
                    done = [dict(e, phase="warmup") for e in done]
                events += done
        print("pass %d/%d done" % (repeat + 1, repeats), flush=True)
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))

    rows = summarize(events)
    with (out / "cache_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = asdict(backends["cache_on"].capabilities())
    (out / "capabilities.json").write_text(json.dumps(report, indent=2) + "\n")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "utc_time": now.isoformat(),
        "mode": "metal" if real else "mock",
        "engine": config["backend"],
        "engine_version": report["engine_version"],
        "commit": _commit(),
        "model": {"id": model[0], "revision": model[1]},
        "tokenizer": codec.name,
        "chat_template": None,
        "hardware_os": platform.platform(),
        "python": platform.python_version(),
        "quantization": None,
        "cache_dtype": None,
        "config": config,
        "warmup_method": ("one discarded pass; " if real else "") +
                         "cache reset per case and condition, then the case's priming requests",
        "cache_off_method": "cache reset before every request; caching stays configured",
        "input_sha256": hashlib.sha256(case_text.encode()).hexdigest(),
        "metrics_available": ["client_ttft_ms", "end_to_end_ms",
                              "observed_cached_tokens" if real else "predicted_cached_tokens"],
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
