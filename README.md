# Distributed AI Systems Lab

A Python inference infrastructure lab, studied through distributed data
engineering. One project, one synthetic travel workload, five POCs that share code.
Design: [IMPLEMENTATION_SPEC.md](IMPLEMENTATION_SPEC.md).

| POC | Question | Status |
|---|---|---|
| [01](experiments/poc01_prefix_caching/README.md) | What does prefix reuse save? | Experiments A–F run on vLLM-Metal, plus a live demo |
| [02](experiments/poc02_agent_orchestration/README.md) | What happens when agents become workloads? | Not started |
| [03](experiments/poc03_cache_aware_routing/README.md) | Wait for the cache, or recompute? | Not started |
| [04](experiments/poc04_tenant_isolation/README.md) | What does cache isolation cost? | Not started |
| [05](experiments/poc05_inference_profiling/README.md) | Where is the bottleneck? | Not started |

Real measurements so far are POC 01 on one Mac with a small model.

## Layout

- `python/lab`: contracts, block identity, workload, backends, benchmark CLI
- `datasets/fixtures`: shared test cases
- `configs`, `scripts`, `docs`, `results`

Gateway, orchestrator, router and simulator modules are added by the POC that needs them.

## Try POC 01 yourself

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
[POC 01 write-up](experiments/poc01_prefix_caching/README.md), and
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
