# Distributed AI Systems Lab

A reproducible lab for studying how LLM serving behaves when agents become workloads:
KV-cache reuse, orchestration, cache-aware routing, tenant isolation and profiling. It runs
locally on one Apple Silicon Mac against a real vLLM server and a small model, uses
synthetic data only, and needs no API keys or GPU. The orchestration code is plain Python
(standard library), so each result can be traced from raw events to chart. One synthetic
travel-planning workload is shared by five studies. Design:
[IMPLEMENTATION_SPEC.md](IMPLEMENTATION_SPEC.md).

| Study | Question | Status |
|---|---|---|
| [01 Prefix caching for multi-agent workloads](experiments/poc01_prefix_caching/README.md) | How much prefill work and time to first token does reusing an identical prefix save, and what decides it? | Measured on vLLM-Metal (experiments A–F), plus a live demo |
| [02 Stateful agent orchestration](experiments/poc02_agent_orchestration/README.md) | What happens when agents become workloads? | Not started |
| [03 Cache-aware routing](experiments/poc03_cache_aware_routing/README.md) | Wait for the cache, or recompute? | Not started |
| [04 Tenant cache isolation](experiments/poc04_tenant_isolation/README.md) | What does cache isolation cost? | Not started |
| [05 Inference profiling](experiments/poc05_inference_profiling/README.md) | Where is the bottleneck? | Not started |

Real measurements so far are study 01, on one Mac with a small model.

## Layout

- `python/lab`: contracts, block identity, workload, backends, benchmark CLI
- `datasets/fixtures`: shared test cases
- `configs`, `scripts`, `docs`, `results`

Gateway, orchestrator, router and simulator modules are added by the POC that needs them.

## Run the prefix-caching demo yourself

![The demo page: two friends, Sam and Priya, take turns on one shared prompt, and the page
shows how much of each prompt the server remembered.](experiments/poc01_prefix_caching/images/web-demo.png)

*The web demo. Orange squares are prompt text the server did not have to read again.*

**What you need.** An Apple Silicon Mac (tested on an M2 Pro with 16 GB, macOS 15 or
later), Python 3.9+, `git` and `curl`. About 3 GB of disk: 1.8 GB for the inference engine and
a 1 GB model (Qwen3-1.7B, 4-bit), which downloads on first start. Everything runs locally: no API keys, no
GPU, no paid service.

**1. Get the code.**

```sh
git clone https://github.com/mankala29/distributed-ai-systems-lab.git
cd distributed-ai-systems-lab
sh scripts/check.sh        # runs the tests, no model needed
```

**2. Install the local model server (once).** This installs vLLM-Metal into
`~/.venv-vllm-metal`. It is the project's installer from the upstream repository; read it
before you run it.

```sh
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash -s -- --stable
```

**3. Run the web demo.**

```sh
sh scripts/webdemo.sh
```

Wait about 25 seconds (a few minutes on the very first run, while the model downloads), and your browser opens at `http://127.0.0.1:8800` (this machine
only). Type a trip request, keep "Compare both, side by side", and press Run. Sam and
Priya text each other twice; the left column gives each friend a private description,
the right column gives both the same one. Compare the "Started answering after" times
and the orange strips. Press Ctrl-C in the terminal to stop everything.

Other ways to run it:

```sh
sh scripts/demo.sh                                  # the same idea in the terminal
sh scripts/serve_vllm.sh                            # just the model server, port 8765
cd python && python3 -m lab.bench --config ../configs/local/poc01_mock.json   # no model, fake backend
```

The experiments A to F, their results and what they mean are in the
[prefix-caching write-up](experiments/poc01_prefix_caching/README.md), and
[how it runs](experiments/poc01_prefix_caching/how-it-runs.md) explains each step.

**If something fails.** "Port already in use": stop whatever uses port 8765 or 8800.
"The model did not start": the script prints a log path; the first start downloads about 1 GB,
so check your connection and wait a few minutes. The timings depend on your Mac, so yours will differ from
the screenshot; what should hold is that the shared layout waits less than the private one.

## Run the checks

```sh
sh scripts/preflight.sh
sh scripts/check.sh
cd python && python3 -m lab.bench --config ../configs/local/poc01_mock.json
```

Each run writes `results/<run_id>/`. The code needs only the standard library
(Python 3.9+), plus `pytest` for tests.

## Roadmap

Studies 02 to 05 are planned, not built. Each one needs reviewed, reproducible evidence
before the next starts. The full design is in [IMPLEMENTATION_SPEC.md](IMPLEMENTATION_SPEC.md).

| Study | What it builds | Compares | Runs on | Output |
|---|---|---|---|---|
| **02 Stateful agent orchestration** | A Python gateway and an asyncio orchestrator with bounded concurrency, retries and SQLite checkpoints, running the itinerary and budget agents | Sequential vs parallel steps; concurrency limits; injected tool failures with and without retry; resume after a stop; invalid model output | This Mac, small model | Workflow traces, including a replayable inference-only trace that feeds study 03 |
| **03 Cache-aware routing** | A discrete-event simulator of a worker pool with finite per-worker caches, five routing policies and a cost-aware candidate | Round robin, least queued, session sticky, longest cached prefix and the cost-aware policy under skew, bursts, cache size and stale metadata, on held-out traces | Simulation on this Mac; an upstream NVIDIA Dynamo simulator comparison if it runs here | P95 TTFT, cache hit rate, recomputed tokens, and where waiting for a cache beats recomputing |
| **04 Tenant cache isolation** | Server-assigned cache namespaces per tenant and session | Shared, per-tenant, per-session and cache-off policies; spoofed tenants and salts; same salt with different prefix, and the reverse | Mock and simulator; real enforcement only if the Metal backend honors `cache_salt`, which gets tested first | The cost of isolation in reused tokens and TTFT, and a threat model |
| **05 End-to-end benchmarking and profiling** | A trace-replay benchmark harness with request IDs across layers | Prompt length, output length, concurrency, cache state, and routing plus isolation on the same traces | Local benchmark on this Mac; GPU profiling with Nsight needs NVIDIA hardware, which is not available yet | Benchmark matrix, metrics cross-checked against an external client, and where the bottleneck moves |

**Where the compute benefit is measured.** Study 01 measures work avoided per request: prefill
tokens reused and time to first token, one request at a time. It does not measure how much
more load a server can carry, or GPU-level effects. Study 05 measures throughput and
latency under concurrency on this Mac. Hardware-level compute (GPU time, memory bandwidth,
roofline analysis) needs NVIDIA hardware and is marked blocked until that is available.

Rules that apply to every study: synthetic data only; no invented results; unavailable
metrics are reported as unavailable; anything that needs hardware this lab doesn't have
is marked blocked instead of simulated and presented as a measurement. Every study also
checks that outputs under caching match uncached outputs, because study 01 found that
some do not.
