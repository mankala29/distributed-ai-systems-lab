# POC 01: Prefix caching and redundant computation

**Research question.** How much prefill work and TTFT does reusing an exact prefix
save, and how does that depend on prefix length, reuse frequency and capacity?

**Analogy and its limit.** Like Spark `persist`: keep an intermediate instead of
recomputing it. But what is kept is attention keys and values, not a result, and it
is reusable only for an identical token prefix at the same position.

**Architecture.** workload generator → backend (mock today) → raw events → CSV.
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

Lengths are in mock tokens and must be re-checked with the real tokenizer.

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
| `ttft_vs_prefix.png` | waits for real data |
| [`source-study.md`](source-study.md) | not started |

**Observations.** None yet.

**Limitations.** The mock models no latency, so its timings are Python overhead and
say nothing about caching. Its cache is unbounded.

**Acceptance.** Not met: no real streaming inference has run.
