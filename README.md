# Distributed AI Systems Lab

A Python inference infrastructure lab, studied through distributed data
engineering. One project, one synthetic travel workload, five POCs that share code.
Design: [IMPLEMENTATION_SPEC.md](IMPLEMENTATION_SPEC.md).

| POC | Question | Status |
|---|---|---|
| [01](experiments/poc01_prefix_caching/README.md) | What does prefix reuse save? | Scaffold, mock only |
| [02](experiments/poc02_agent_orchestration/README.md) | What happens when agents become workloads? | Not started |
| [03](experiments/poc03_cache_aware_routing/README.md) | Wait for the cache, or recompute? | Not started |
| [04](experiments/poc04_tenant_isolation/README.md) | What does cache isolation cost? | Not started |
| [05](experiments/poc05_inference_profiling/README.md) | Where is the bottleneck? | Not started |

**No real inference has been run.** Every number this repo can currently produce
comes from a mock.

## Layout

- `python/lab`: contracts, block identity, workload, backends, benchmark CLI
- `datasets/fixtures`: shared test cases
- `configs`, `scripts`, `docs`, `results`

Gateway, orchestrator, router and simulator modules are added by the POC that needs them.

## Run

```sh
sh scripts/preflight.sh
sh scripts/check.sh
cd python && python3 -m lab.bench --config ../configs/local/poc01_mock.json
```

Each run writes `results/<run_id>/`. The code needs only the standard library
(Python 3.9+), plus `pytest` for tests.
