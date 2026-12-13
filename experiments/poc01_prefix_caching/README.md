# POC 01: Prefix caching and redundant computation

**Research question.** How much prefill work and TTFT does reusing an exact prefix
save, and how does that depend on prefix length, reuse frequency and capacity?

**Analogy and its limit.** Like Spark `persist`: keep an intermediate instead of
recomputing it. But what is kept is attention keys and values, not a result, and it
is reusable only for an identical token prefix at the same position.

**Architecture.** workload generator → backend (mock or vLLM-Metal) → raw events → CSV.
`lab/block_identity.py` is the base for POC 03.

**Baseline.** Cross-request prefix cache off. Decode KV caching stays on.

**Commands.** See the [top-level README](../../README.md#run).

## Experiments

| ID | Comparison | Scaffolded |
|---|---|---|
| A | Cache off vs on, cold and warm | yes (mock) |
| B | Shared prefix 512 / 1024 / 2048 | yes |
| C | One token changed near beginning, middle, end | yes |
| D | Guide before vs after role instructions | yes |
| E | Reuse ratio 0–100% | yes; capacity pressure not yet |

Lengths are exact in the running backend's tokens.

## Metrics

- `ttft_ms`: submission to first non-empty token (monotonic clock)
- `end_to_end_ms`: submission to terminal completion
- `reusable_prefix_tokens`: longest common prefix with an earlier request in the case
- `predicted_cached_tokens`: our block-aligned estimate
- `observed_cached_tokens`: engine counter; empty until an engine reports it

## Expected artifacts

| Artifact | State |
|---|---|
| `prefix_cases.jsonl`, `events.jsonl`, `manifest.json`, `cache_results.csv`, `capabilities.json` | written by each mock run |
| `kv_memory_estimate.json` | calculator exists (`lab.kv_memory`); needs a chosen model |
| `ttft_vs_prefix.png` | `python3 -m lab.plot <run dir>` |
| [`source-study.md`](source-study.md) | first pass done; open questions need a running engine |

**Observations.** Run `20261213T090106Z-992af2` (2026-12-13): vLLM-Metal 0.35.0,
`Qwen3-0.6B-4bit`, M2 Pro, one request at a time, 10 repeats (80 requests per
condition in E), no errors. TTFT in ms; median except E, which is the mean.

| Case | Cold | Cache on | Cached tokens per request |
|---|---|---|---|
| Shared prefix 512 | 229 | 34 | 528 |
| Shared prefix 1,024 | 446 | 41 | 1,040 |
| Shared prefix 2,048 | 997 | 53 | 2,064 |
| One token changed near the beginning | 447 | 436 | 16 |
| ... in the middle | 446 | 273 | 512 |
| ... near the end | 446 | 73 | 992 |
| Second role, guide first | 446 | 53 | 1,024 |
| Second role, role first | 448 | 448 | 0 |
| Reuse 0 / 25 / 50 / 75 / 100% | about 449 | 449 / 347 / 245 / 143 / 41 | |

**Outputs differ on some cache hits.** 70 of 200 cache-hit requests in E (7 distinct
prompts) produced different greedy text from the cold run; 0 of 200 misses did, and
A-D matched. Each condition was self-consistent across repeats. In the two prompts
where the difference was reproduced with log-probabilities, the cold run had an
exact tie for the top token and the cached run broke it differently (values within
about 0.1). This points to small numeric differences between cached and fresh
prefill. That cause is an inference; the other prompts were not examined.

**Limitations.** One machine, one small 4-bit model, concurrency 1. "Cold" resets
the cache before each request; caching stays configured. Prompts are raw
completions without a chat template. No capacity pressure or eviction was tested.
Too few samples for tail latency. The run used uncommitted code.

**Acceptance.** Real streaming inference and experiments A-E run, with raw data and
chart. Still open: capacity pressure, the output differences above, and review.
