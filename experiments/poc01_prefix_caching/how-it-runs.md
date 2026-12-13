# POC 01: how it runs, what ran, and what we watched

## The layers

```mermaid
flowchart TD
    A["Lab runner (our Python)<br/>builds prompts, resets the cache, times replies"]
    B["vLLM 0.35.0<br/>web API, scheduler, block manager"]
    C["vLLM-Metal 0.35.0<br/>attention over the KV cache on the Mac GPU"]
    D["MLX 0.32.5 and MLX LM<br/>array library and model layers"]
    E["M2 Pro GPU, 16 GB shared memory<br/>Qwen3-0.6B, 4-bit weights"]
    A -- "HTTP on this machine only" --> B --> C --> D --> E
```

| Piece | Whose | Its job here |
|---|---|---|
| Lab runner (`python/lab`) | ours | The conductor: decides what is asked, in what order, and records the result |
| vLLM | open source | Decides what can be reused (16-token blocks) and what to drop when full |
| vLLM-Metal | open source | Lets vLLM run on Apple Silicon |
| MLX, MLX LM | Apple | Do the model's arithmetic; MLX LM loads and defines the model |
| Qwen3-0.6B-4bit | Qwen, MLX conversion | The model being served |

The server runs as two processes: an API server that receives requests, and an
engine core that schedules them and runs the model.

## One request, start to finish

```mermaid
sequenceDiagram
    participant R as Lab runner
    participant S as vLLM API server
    participant E as vLLM engine core
    participant G as vLLM-Metal + MLX
    R->>S: reset the prefix cache (only for a cold run)
    R->>R: start the clock
    R->>S: POST /v1/completions (token IDs, stream)
    S->>E: queue the request
    E->>E: hash the prompt in blocks, look for blocks already cached
    E->>G: compute only the tokens not cached
    G-->>E: first new token
    E-->>S: token
    S-->>R: first text (stop the first-token clock)
    S-->>R: final counts: prompt, completion and cached tokens
```

The "itinerary agent" and "budget agent" are **two sets of instructions in the
prompt**, sent by the runner one at a time. No agent framework runs, and the agents
do not talk to each other. Agent orchestration is POC 02.

## What ran

All runs were on 2026-12-13 (UTC) on one MacBook with an M2 Pro. "Requests" includes
warm-up and filler requests.

| Run | Purpose | Requests | Outcome |
|---|---|---|---|
| Two mock runs | Check the runner without a model | 126 each | Predicted reuse only; no real timings |
| First server start | 2 GiB KV cache | none | Failed to start: not enough free memory. Lowered to 512 MiB |
| `smoke-vllm-…085400Z` | Does streaming, cache counting and reset work? | 15 | Cold 434 ms, warm 44 ms |
| `…090106Z-992af2` | Experiments A to E | 1,386 | No errors; some cache hits changed the output |
| `…220925Z-eviction` | Fill the cache | 1,368 | No errors |
| `…223523Z-story` | The travel story | 210 | No errors |
| `smoke-vllm-…224135Z` | Recheck after fixing the script | 15 | Cold 580 ms, warm 46 ms (a longer prompt than the first smoke run) |

## What we watched

| Signal | Who reports it | What it told us | Saved with the run? |
|---|---|---|---|
| Time to first token | our clock | How long before the answer starts | yes |
| End-to-end time | our clock | How long the whole request took | yes |
| Cached tokens per request | vLLM, in the reply | Proof that reuse happened, and how much | yes |
| Prompt and completion tokens | vLLM, in the reply | Size of each request | yes |
| Errors and finish reason | our runner | Whether the request worked | yes |
| Output text | the model | Whether caching changed the answer | yes |
| Cache query, hit and preemption counters | vLLM `/metrics` | Server-wide cross-check | no, read by hand after smoke runs |
| Throughput and hit rate | server log | A running summary every 10 seconds | no |

**The two views agree.** After the last smoke run, the server counted 6,480 cache
hit tokens. That is exactly 5 warm requests × 1,296 cached tokens each, as reported
in the replies. It also counted no preemptions.

**Not watched:** GPU use, memory over time, how the time splits between waiting,
reading the prompt and writing the answer, how full the cache was during a run, and
anything with several requests at once.

## Studied but not run

`mlx_lm.server` (a possible second engine), NVIDIA Dynamo, NIXL, AIPerf and
TensorRT-LLM. See [`source-study.md`](source-study.md). Do not describe them as part
of these results.
