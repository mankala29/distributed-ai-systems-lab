"""Smoke test a running local vLLM server: streaming, cache counts, output match.

Needs a server started with --enable-prompt-tokens-details and
VLLM_SERVER_DEV_MODE=1 (for /reset_prefix_cache). Standard library only.

    python3 scripts/smoke_vllm.py
"""

import argparse
import json
import statistics
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from lab.workload import shared_prefix, trip_context  # noqa: E402


def post(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=120)


def complete(base, model, prompt, max_tokens):
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    start = time.monotonic_ns()
    first, text, usage = None, [], None
    with post(base + "/v1/completions", body) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                if choice.get("text"):
                    first = first or time.monotonic_ns()
                    text.append(choice["text"])
    end = time.monotonic_ns()
    details = (usage or {}).get("prompt_tokens_details") or {}
    return {
        "ttft_ms": None if first is None else (first - start) / 1e6,
        "end_to_end_ms": (end - start) / 1e6,
        "text_chunks": len(text),
        "output": "".join(text),
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "completion_tokens": (usage or {}).get("completion_tokens"),
        "observed_cached_tokens": details.get("cached_tokens"),
    }


def reset(base):
    post(base + "/reset_prefix_cache").close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--model", default="mlx-community/Qwen3-0.6B-4bit")
    parser.add_argument("--guide-words", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()

    guide = shared_prefix("japan", args.guide_words, seed=11)
    first, second = (" ".join(guide + trip_context(t, 11)) for t in (1, 2))

    def send(prompt):
        return complete(args.base_url, args.model, prompt, args.max_tokens)

    send(" ".join(trip_context(99, 11)))  # warm the model with an unrelated prompt
    events = []
    for repeat in range(args.repeats):
        reset(args.base_url)
        cold = send(second)  # same prompt as "warm", with an empty cache
        reset(args.base_url)
        prime = send(first)
        warm = send(second)
        for condition, result in (("cold", cold), ("prime", prime), ("warm", warm)):
            events.append(dict(result, repeat=repeat, condition=condition))

    out = ROOT / "results" / ("smoke-vllm-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True)
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (out / "manifest.json").write_text(json.dumps(
        {"mode": "metal", "engine": "vllm-metal", "args": vars(args), "kind": "smoke"}, indent=2) + "\n")

    for condition in ("cold", "warm"):
        group = [e for e in events if e["condition"] == condition]
        ttft = [e["ttft_ms"] for e in group]
        print("%s: prompt_tokens=%s cached=%s ttft_ms median=%.1f min=%.1f max=%.1f" % (
            condition, group[0]["prompt_tokens"],
            sorted({str(e["observed_cached_tokens"]) for e in group}),
            statistics.median(ttft), min(ttft), max(ttft)))
    matches = sum(
        a["output"] == b["output"]
        for a, b in zip((e for e in events if e["condition"] == "cold"),
                        (e for e in events if e["condition"] == "warm")))
    print("cold and warm outputs identical: %d/%d" % (matches, args.repeats))
    print("sample output:", repr(events[0]["output"][:120]))
    print(out)


if __name__ == "__main__":
    main()
