# POC 01: Prefix caching and redundant computation

## The story: planning a trip to Japan

Two helpers are planning a trip to Japan. The **itinerary helper** plans what to do,
and the **budget helper** works out what it costs. Both need to read the same Japan
travel guide.

1. The itinerary helper asks first. The computer reads the whole guide. **Slow.**
2. The budget helper asks next. The computer still remembers the guide. **Fast!**
3. Lots of people ask about other trips. The computer's memory fills up, and it
   forgets Japan. **Slow again.**
4. The budget helper asks right after. Now it remembers again. **Fast!**
5. Even more people ask about other trips, but Japan planners keep asking too. This
   time it doesn't forget. **Fast!**

**The lesson:** the computer has limited memory, so it keeps what people keep asking
about.

![Five bars showing the wait before the assistant answers. Reading the whole guide
takes 0.45 seconds; remembering it takes 0.03 to 0.04 seconds.](images/story.png)

### Notes for writing about it

- "Remembers" means the computer kept the work it did while reading the guide. The
  model did not learn anything, and each request still sends the whole guide.
- Every wait is the time until the answer starts, not until it finishes.
- In moment 5, someone asked about Japan between every two other requests. A guide
  that is asked about less often can still be forgotten.
- The memory was capped at 512 MiB, about 4,700 tokens, on one Mac with a small model
  and one request at a time. The exact seconds will differ elsewhere.
- Do not claim that caching never changes the answer. It did on some cache hits (see
  "Outputs differ" below).

## The experiment

Which tools did what, every run, and what was monitored: [`how-it-runs.md`](how-it-runs.md).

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
| E | Reuse ratio 0–100% | yes; capacity pressure in `lab.eviction` |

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

**Capacity pressure.** Run `20261213T220925Z-eviction-89e42b`: same model, 512 MiB
cache (292 blocks of 16 tokens, about 4,670 tokens), 5 repeats, no errors. A
1,024-token prefix is cached, then unrelated prompts of about 560 tokens are sent.

| Unrelated tokens sent | Left idle: cached / TTFT ms | Kept in use: cached / TTFT ms |
|---|---|---|
| 0 to 3,354 | 1,040 / 33 to 34 | 1,040 / 33 to 34 |
| 3,913 | 816 / 138 | 1,040 / 33 |
| 4,473 | 272 / 352 | 1,040 / 33 |
| 5,032 to 8,947 | 0 / 447 | 1,040 / 33 |

"Kept in use" requests the prefix again before every unrelated prompt, so at most
about 560 unrelated tokens arrive between two uses. All 320 such reuses hit 1,040
tokens. An idle prefix loses its end first and keeps a shorter usable beginning.
This fits least-recently-used eviction. It does not show behavior under concurrent
requests, where running requests also occupy blocks.

```bash
sh scripts/serve_vllm.sh   # in another terminal
cd python && python3 -m lab.eviction --config ../configs/local/poc01_eviction.json
python3 -m lab.plot ../results/<run_id>
```

**The travel story.** Run `20261213T223523Z-story-4eb803`, same setup, 5 repeats,
for readers new to caching (`python3 -m lab.story --config
../configs/local/poc01_eviction.json`, chart `story.png`).

| Moment | TTFT ms | Cached tokens |
|---|---|---|
| Itinerary agent asks first | 447 | 0 |
| Budget agent asks right after | 45 | 1,024 |
| After 10 other trips, Japan not asked for | 447 | 0 |
| Budget agent asks right after | 45 | 1,024 |
| After 10 more, Japan asked for in between | 34 | 1,040 |

The fourth row shows that a dropped guide is reused again once one request has
recomputed it.

**Limitations.** One machine, one small 4-bit model, concurrency 1. "Cold" resets
the cache before each request; caching stays configured. Prompts are raw
completions without a chat template.
Too few samples for tail latency. The run used uncommitted code.

**Acceptance.** Real streaming inference and experiments A-E run, with raw data and
chart. Capacity pressure is tested below. Still open: the output differences above, and
review.
