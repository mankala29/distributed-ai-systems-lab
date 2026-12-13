# POC 01 source study

**Status: first pass done (2026-12-13).** The paths that matter for POC 01 have been
read in each project, not whole codebases. Everything comes from reading source and
docs, except the section "First run", which is observed.

## What each project is

POC 01 asks one question: how much work does reusing a prompt prefix save? Each
project below is studied for a different part of that answer.

### Studied for POC 01

**vLLM**
- *What it is:* an open-source engine for serving language models. It takes
  requests, batches them, and manages the memory holding the KV cache.
- *Why explore it:* it decides what counts as a reusable prefix, how that is
  stored in blocks, and what gets evicted.
- *Tie to the POC:* our block identity and the mock's reuse rules are simplified
  versions of its rules. Its cache counters are what we hope to record as observed
  reuse.

**vLLM-Metal**
- *What it is:* a plugin that runs vLLM on Apple Silicon GPUs, using Apple's MLX
  library for the computation.
- *Why explore it:* it is our first-choice real engine, since plain vLLM's GPU
  path targets other hardware.
- *Tie to the POC:* it would replace the mock behind `lab.backend.Backend` for
  experiments A–E. Its block size and memory settings shape the results.

**MLX LM**
- *What it is:* Apple's MLX-based library for running and serving language models
  on Apple Silicon.
- *Why explore it:* it is the fallback if vLLM-Metal does not work on this Mac.
- *Tie to the POC:* a second possible adapter. It caches differently, so its
  results must be labeled separately.

**NVIDIA Dynamo**
- *What it is:* a layer above engines such as vLLM that routes requests across
  many workers, taking into account what each one has cached.
- *Why explore it:* it shows how cache information is used to make decisions
  without moving the cached data itself.
- *Tie to the POC:* nothing in POC 01 runs it. It informs the block identity we
  build now and reuse for routing in POC 03.

### Not on POC 01's code path

| Project | What it is | When it matters |
|---|---|---|
| NIXL | NVIDIA's library for moving data, such as KV cache, between memory types and machines | POC 03, transfer costs |
| AIPerf | A benchmarking tool that sends load to a model server and reports latency and throughput | POC 02 and 05, to cross-check our timings |
| TensorRT-LLM | NVIDIA's optimized inference library for its own GPUs | POC 05, only with NVIDIA hardware |

### How they fit together

```text
lab benchmark ──> Backend ──> vLLM-Metal (vLLM + MLX)   first choice
                         └──> MLX LM                    fallback

Dynamo: would sit between the benchmark and several engines (POC 03 study only)
```

## Versions read

| Repository | Ref | Commit | License |
|---|---|---|---|
| [vllm-project/vllm-metal](https://github.com/vllm-project/vllm-metal) | `main` | `d539c333bdb6d9acfbab66977866f90097903201` | Apache-2.0 |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | `v0.35.0` (the release vLLM-Metal pins) | `4cc0dd4cb95e7cbe783e2532778520cfda95b914` | Apache-2.0 |
| [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) | `main` | `ba37bdb78c9990b248a22a3b9994eb30722ace08` | MIT |
| [ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo) | `v1.7.1` | `c3420db28514c60335e7bb1dc514f084bf2c51c3` | Apache-2.0 (file headers); `LICENSE` adds third-party notices |

vLLM-Metal depends on a different MLX LM commit (`4cfc647`) from the one read here.

## Requirements to run it on this Mac

This Mac: M2 Pro, 16 GB, macOS 15.6.1, 68 GB free, system Python 3.9.6.

| Requirement | Source | This Mac |
|---|---|---|
| Apple Silicon, macOS 15 or later | `docs/installation.md` | met |
| Python `>=3.12,<3.14` | `pyproject.toml` | the installer creates its own environment |
| `uv` | `install.sh` | missing; the installer adds it |
| Qwen3 with automatic prefix cache | `docs/supported_models.md` | listed as supported (MLX, paged GQA) |

Two documented installs (`docs/installation.md`). `pip install vllm-metal` is not
supported.

```sh
# Stable, through Homebrew
brew tap vllm-project/vllm-metal https://github.com/vllm-project/vllm-metal
brew install vllm-project/vllm-metal/vllm-metal

# Or the install script into ~/.venv-vllm-metal (default channel: dev builds)
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash -s -- --stable
```

Model weight downloads (Hugging Face file sizes):

| Checkpoint | Weights |
|---|---|
| `Qwen/Qwen3-4B-MLX-4bit` (spec candidate) | 2.14 GB |
| `mlx-community/Qwen3-1.7B-4bit` | 0.97 GB |
| `mlx-community/Qwen3-0.6B-4bit` | 0.34 GB |

Tokenizer files add about 16 MB. The installed size of the engine and its
dependencies has not been determined.

## vLLM: how prefix reuse works

| Concept | Path | What the source says |
|---|---|---|
| Block identity | `vllm/v1/core/kv_cache_utils.py`, `hash_block_tokens` | Hash of (parent hash, this block's token IDs, extra keys) |
| Extra keys | same file, `generate_block_hash_extra_keys` | LoRA, multimodal input, prompt embeddings, `cache_salt` (first block only; later blocks inherit it through the chain) |
| Full blocks only | `docs/design/prefix_caching.md` | A partial block is never reused |
| Last token | `vllm/v1/core/kv_cache_manager.py`, `get_computed_blocks` | Always recomputed, so a fully cached prompt can lose a whole block of reuse |
| Eviction | `vllm/v1/core/block_pool.py`, `free_blocks`; design doc | LRU over unreferenced blocks; a request's later blocks are evicted first |
| Hash algorithm | design doc | Default `sha256` with pickle; `sha256_cbor` is reproducible across versions |
| Metrics | `vllm/v1/metrics/loggers.py` | Counters `vllm:prefix_cache_queries` and `vllm:prefix_cache_hits` |
| Per-request cached tokens | `entrypoints/openai/chat_completion/serving.py`, `entrypoints/common/cli_args.py` | `cached_tokens` in usage; needs `--enable-prompt-tokens-details` (off by default) |
| Cache reset | `entrypoints/serve/dev/cache/api_router.py` | `POST /reset_prefix_cache`; registered only when `VLLM_SERVER_DEV_MODE` is set (`launchers/api_server/routers.py`) |

This separates two things. The **hashes and block table** are metadata saying which
tokens a block covers. The **KV tensors** are the data in the block. A router only
needs the first.

## vLLM-Metal: what differs on the Mac

| Concept | Path | What the source says |
|---|---|---|
| Division of work | `README.md` | vLLM provides server, scheduler and block manager; `mlx_lm` the model layers; vLLM-Metal the attention path |
| Block size | `attention/synthetic_backend.py`, `platform.py` | 16 tokens unless set by the user (hybrid models differ) |
| Prefix caching | `docs/supported_models.md` | On by default where supported |
| KV cache dtype | `platform.py` | The paged cache is stored in the model's dtype (`float16` or `bfloat16`), even with 4-bit weights |
| KV memory | `docs/configuration.md` | The pool is held at full size; by default pool plus weights take about 0.92 of Metal's recommended working set |

**On 16 GB, cap the pool** with `--kv-cache-memory-bytes`, for example
`2147483648` (2 GiB). The default leaves little room for other applications.

## MLX LM (fallback engine): how prefix reuse works

| Concept | Path | What the source says |
|---|---|---|
| Cross-request cache | `mlx_lm/server.py` | The server looks up each new prompt in an `LRUPromptCache` and stores caches after generating |
| Lookup | `mlx_lm/models/cache.py`, `fetch_nearest_cache` | Token-level prefix tree, not fixed blocks |
| Partial match | same | Copies a longer cached prompt and trims it back, if the cache type can be trimmed; keeps at most all but the last token |
| Isolation of copies | same | Returns a deep copy, so a request cannot change the stored cache |
| Limits | `server.py` arguments | `--prompt-cache-size` (default 10 caches) and `--prompt-cache-bytes` |
| Eviction | `LRUPromptCache.CacheOrder` | LRU, grouped by segment type (assistant, user, system) |
| Reported reuse | `server.py` | `cached_tokens` in usage |

**This corrects the spec.** It describes MLX LM reuse as an explicit prompt-cache
API, but `mlx_lm.server` also reuses prefixes across requests by itself. It still
differs from vLLM (tokens rather than blocks, copies rather than shared blocks),
so results from the two must be labeled separately.

## KV memory estimate for the 4B candidate

From its `config.json`: 36 layers, 8 KV heads, head dimension 128. Assuming a
16-bit cache (the config says `bfloat16`; not confirmed for the engine):

- 147,456 bytes (144 KiB) per token
- 288 MiB for 2,048 tokens

## Dynamo: how routing uses cache information

| Concept | Path | What the source says |
|---|---|---|
| Router state | `docs/fern/pages/developer-guide/knowledge-base/modular-components/router/router-design.md` | Cached blocks (from worker KV events) and active load, per worker |
| Index | `lib/kv-router/src/indexer/` | Prefix tree recording which workers hold each block. Metadata only, no KV tensors |
| Block identity | `indexer/README.md`; `protocols.rs`, `compute_block_hash` | A per-block content hash (XXH3, seed 1337) plus a chained sequence hash |
| Engine hashes | `indexer/README.md` | Engines may supply their own sequence hashes, and must include adapter identity in them |
| Routing cost | router design doc; `scheduling/selector/reference.rs` | See below; lowest cost wins, with optional random sampling by temperature |

```text
cost = prefill_load_scale * max(0, prefill_blocks - credit * cached_blocks - ...)
       + potential_decode_blocks
       + active_request_weight * active_requests
```

The full formula also credits host, disk and shared cache tiers.

**For POC 03:** Dynamo scores workers in blocks. The spec's candidate policy scores
them in estimated milliseconds, so the two costs are not directly comparable.

## Not applicable to POC 01

NIXL, AIPerf and TensorRT-LLM are not on this POC's code path.

## First run (observed 2026-12-13)

vLLM-Metal 0.35.0 (stable), `mlx-community/Qwen3-0.6B-4bit`.

- The server reports `cached_tokens` per request (0 cold, 1,024 of 1,048 warm) and
  the `vllm:prefix_cache_queries` and `vllm:prefix_cache_hits` counters move.
- `/reset_prefix_cache` works with `VLLM_SERVER_DEV_MODE=1`.
- A 512 MiB pool gave 292 blocks of 16 tokens: about 114,688 bytes per token, which
  is `2 x 28 layers x 8 KV heads x 128 x 2 bytes`. The cache is 16-bit.
- A 2 GiB pool failed to start: only about 2.4 GiB was free and the startup probe
  saw swapping.

## Adopt and simplify

**Adopt**
- Block size 16 and "last token is recomputed" (our mock already does both).
- Chained hashes, with model and template in the namespace.
- Engine-reported `cached_tokens` as the observed value, kept apart from predictions.
- For POC 03, Dynamo's split between cache overlap and worker load.

**Simplify**
- Our hashes are lab keys, not vLLM's, and must not be compared with them.
- Our mock cache is unbounded: no eviction and no reference counting.

## Open questions

Need a running engine:

1. Does the 4B MLX checkpoint load, and how much memory must be free for it?
2. Can cross-request reuse be turned off in `mlx_lm.server`, for the cache-off baseline?

Need more reading:

3. Does vLLM-Metal publish the KV events Dynamo's router consumes (POC 03)?
4. Is `selector/reference.rs` the selector used by default, or only a reference (POC 03)?
