# Distributed AI Systems Lab
## Reviewed implementation specification — v0.2 (NVIDIA ecosystem alignment)

**Series:** Understanding modern AI infrastructure through the principles of distributed data engineering  
**Target:** Personal Apple M2 Pro, 16 GB unified memory; macOS arm64  
**Status:** Reviewed design, 2026-12-12. No code execution, installation, or new benchmark results are claimed. This version supersedes v0.1; the original file is preserved.

## 1. Project objective

Build a small but extensible, Rust-first inference infrastructure lab that investigates the trade-offs between computational reuse, workload scheduling, resource contention, and tenant isolation for agentic workloads. Use a single synthetic travel-planning workload throughout the five POCs. The product is the infrastructure and its experimental evidence, not a travel chatbot.

Central question: **When is it cheaper to recompute a shared context than to wait for an overloaded worker that already has its KV cache, and how does that decision change under memory and isolation constraints?**

Do not claim to invent prefix caching or KV-aware routing. The contribution is a reproducible comparison of policies, their failure modes, and a proposed scheduling policy evaluated against established baselines. A null result is valid.

### Research contribution and scope

NVIDIA Dynamo is the primary upstream reference, not an assumed dependency for every component. The lab has three evidence tracks: (1) real local inference on Metal, (2) our own and upstream offline simulation, and (3) future approved NVIDIA GPU runs. An upstream documentation walkthrough alone does not count as a completed experiment. Conversely, an independent simulator is useful for explanation but is not a substitute for comparing with an established implementation.

The five POCs remain one project, one synthetic travel workload and one article series. POC 03 is the central systems research contribution. POCs 01–02 supply evidence and workload traces, POC 04 introduces isolation constraints, and POC 05 validates and profiles the combined system. An early, time-boxed DynoSim smoke test is allowed in POC 01; do not implement POC 03 ahead of schedule.

### Constraints and non-goals

- Personal hardware, public models, entirely synthetic data, independent code. Do not import employer code, data, credentials, internal designs, or benchmarks.
- Local-first; do not provision paid infrastructure or call paid model APIs without approval. Do not install system packages or download model weights without telling the user the command and likely disk/memory impact.
- Rust owns the orchestration, gateway, simulation, and policy logic. Python owns model-engine adapters and benchmark/analysis utilities. Do not reimplement a transformer or GPU allocator in Rust.
- No LangChain, CrewAI, Kubernetes, vector database, or mandatory external services in the initial scope. No frontend is required.
- Do not pretend simulated cache hits or process-level memory are measurements of real GPU cache behavior. Do not imply native NVIDIA CUDA support on Apple Silicon.

## 2. Shared architecture and decisions

### NVIDIA integration map

Documentation baseline: Dynamo **v1.7.1** is a candidate reference release, not a promise of macOS installation compatibility. Record the actual tested release/tag/commit, wheel versions and exact commands. If native installation fails, investigate a compatible offline build (or a CPU-only Linux environment if supported); keep that result labeled and do not downgrade silently. Do not try to run CUDA containers with Metal acceleration.

| POC | Upstream technology and concept | Concrete deliverable on the Mac | Extension requiring suitable NVIDIA hardware |
|---|---|---|---|
| 01 | vLLM prefix caching; Dynamo KV router and native engine KV offload | Real local cache benchmark; prefix/block identity explanation; optional DynoSim smoke | Native GPU KV events and host/disk offload |
| 02 | Dynamo agent-aware serving/tracing; AIPerf | Rust agent harness; request/dependency trace and replay exporter | Live Dynamo frontend trace and AIPerf replay |
| 03 | Dynamo KV router, DynoSim/AISimulate, NIXL | Independent policy simulator plus actual upstream offline comparison if build succeeds | Physical multi-worker routing; prefill/decode separation and KV transfers |
| 04 | Dynamo cache-salt-aware routing and vLLM cache salts | Namespace-aware policy tests and real isolation tests where supported | Salt-aware router/backend integration tests |
| 05 | AIPerf, TensorRT-LLM, CUDA, Nsight | Cross-check latency harness with AIPerf if compatible; profile Metal | Native inference benchmarks and GPU kernel/roofline profiling |

**Lifecycle correction:** Dynamo's standalone KVBM was deprecated in v1.5.0 and removed in v1.7.0. It can be discussed historically, but must not be installed or used as a new architectural dependency. Study current native engine KV cache management/offloading and supported connectors instead [N1, N2]. DynoSim's old `python -m dynamo.replay` CLI was also removed; use the version-matched AISimulate CLI for current releases [N3, N4]. The Python replay API and the CLI are different interfaces.

**Optional, not part of the five-POC critical path:** RAPIDS cuDF as a later independent GPU data processing study. It is relevant to the author's data engineering background but adding it now would dilute the inference research. Do not add frameworks merely for brand alignment.

### Required upstream source study (every POC)

Every POC includes a required source-study component. Read the upstream code, not only its documentation, and record findings in that POC's `source-study.md` using the `SourceStudy` contract below. Review and design discussions happen as we code, so study the relevant module before implementing the corresponding part of our own design.

| Repository | What we'll study | Reference |
|---|---|---|
| NVIDIA Dynamo | Rust architecture, worker state, routing and cache indexing | [Dynamo source](https://github.com/ai-dynamo/dynamo) [N5, N9] |
| NIXL | Distributed memory and data transfer | [NIXL source](https://github.com/ai-dynamo/nixl) [N9] |
| AIPerf | Benchmark design and workload generation | [AIPerf repository](https://github.com/ai-dynamo/aiperf) [N8] |
| TensorRT-LLM | Inference optimization | [TensorRT-LLM source](https://github.com/NVIDIA/TensorRT-LLM), [documentation](https://docs.nvidia.com/tensorrt-llm/index.html) [N11] |
| vLLM-Metal | Local inference on Apple Silicon | [vLLM-Metal source](https://github.com/vllm-project/vllm-metal), [installation](https://docs.vllm.ai/projects/vllm-metal/en/stable/installation/) [V2] |

Rules:

- Each POC's `source-study.md` has at least one entry per repository that is relevant to that POC's code path; mark a repository "not applicable to this POC" explicitly rather than omitting it.
- Pin the release/tag/commit studied. Cite file or module paths. Never assert a code path from a blog or from memory.
- Studying source is separate from running it: reading TensorRT-LLM or NIXL on the Mac does not imply either can be built or executed here. Execution claims still require `CapabilityReport` evidence.
- Each study ends with what we adopt, what we deliberately simplify in our own Rust or Python code, and open questions to resolve before the POC is accepted.
- Track upstream licenses and attribution if any code is adapted. Study notes are our own explanations, not copied source.

### Architecture

```text
Seeded workload generator / benchmark client (Python)
                    |
             Rust HTTP gateway
          identity + admission control
                    |
             Rust orchestrator
        +-----------+-----------+
        |                       |
  Itinerary agent          Budget agent
        |                       |
        +-----------+-----------+
                    |
       Context builder + tool adapters
                    |
          Rust routing / policy layer
                    |
        Inference backend interface
        +-----------+------------+
        |           |            |
   Mock/sim     MLX LM or     Linux Dynamo
   workers      vLLM-Metal    + vLLM/TRT-LLM
        |                        (future GPUs)
   Trace export -> DynoSim/AISimulate (offline)
                    |
      SQLite state + JSONL events + metrics
```

- Rust: stable toolchain, Cargo workspace, Tokio, Axum, Serde, reqwest, tracing, SQLite via sqlx or rusqlite (choose one and document), clap for simulator CLI. Prefer simple abstractions, dependency locking, explicit errors.
- Python: pinned environment (uv or equivalent), MLX LM, tokenizer compatible with the chosen model, pytest, pandas/matplotlib as needed. Use a small HTTP adapter only if required. Native inference runs on macOS, not inside a Linux Docker container expecting Metal access.
- First model candidate: `Qwen/Qwen3-4B-MLX-4bit`. Verify checkpoint, chat template, tool/structured output support and memory fit. Fall back to a supported dense 1–2B quantized model if memory is tight. Model selection is provisional, not a claim about intelligence.
- First real server: test vLLM-Metal's supported model matrix, macOS requirement, streaming API, prefix caching toggles and metrics. If not supported/reliable on this machine, use MLX LM's explicit prompt-cache API as a controlled fallback. These are different mechanisms: do not report MLX explicit reuse as automatic server-side cross-request caching. Keep engine selection configurable.
- Start with one physical worker, max context approximately 2K tokens, max output 64, concurrency 1, then 2 and 4 if memory allows; expand to 4K/8K context and 128 output only after smoke testing. Leave headroom for macOS and stop on sustained memory pressure, swap growth, or instability. Log skipped cells.
- Backend abstraction: `infer(request) -> token stream + final usage`, `health()`, `capabilities()`, optional `metrics()` and cache reset. Capability fields must be verified, not inferred from a successful HTTP response. Return unsupported explicitly for missing capabilities. Model/provider adapters for remote frontier models are optional later; no need for them for POC 1.
- Upstream tools are adapters, not hard dependencies of the Rust workspace. Use separate virtual environments for MLX/Metal, AIPerf, and Dynamo/AISimulate to avoid incompatible packages. Record install logs and resource use. Never install an NVIDIA GPU runtime on the Mac as a prerequisite for local POC 01.
- Use a single canonical trace format internally and versioned converters to upstream formats. Keep raw tool output alongside normalized metrics; conversion must not erase arrivals, dependency edges, block identity, errors or unknown values.
- Local gateway binds to loopback. Persist state in SQLite, experiment events in JSONL, raw metrics in CSV/Parquet optionally, run manifests in JSON. Grafana/Prometheus optional after the raw metrics path works.

### Shared workload

Three synthetic destinations (Japan, Italy, Portugal), deterministic destination guide versions, fabricated hotel and transport options, and seeded traveler profiles. Prices and availability are fixtures, not live travel advice. Two agents use read-only fixture tools: itinerary agent (activities, schedule) and budget agent (transport and accommodation quotes). Budget agent initially estimates independently from trip constraints; merge validates compatibility with the proposed itinerary. A later dependency-aware variant may run budget after itinerary. Never assume dependent tasks can run in parallel.

For prefix tests, render prompts as `[common instruction + guide][role instructions][private trip context]`. Tokenize the final serialized input including chat template, BOS and special tokens. Record exact longest common token prefix and full-cache-block alignment where relevant. Same document content at a different position is not necessarily reusable. Benchmark variants isolate prefix changes from prompt length and output length changes.

### Core contracts (initial fields; extend through versioned schemas)

- `InferenceRequest`: request_id, tenant_id (trusted internal identity), session_id, model_id/revision, guide_id/version, agent_role, rendered_prompt/messages, max_output_tokens, sampling parameters, deadline_ms. Salt is server-owned, never client-selected.
- `InferenceResult`: request_id, worker_id, output, prompt_tokens, completion_tokens, finish_reason, timing, optional observed cached_tokens, optional predicted cached_tokens, error/status. Unknown is null, never zero by default.
- `WorkerSnapshot`: worker_id, model/cache namespace, queue depth, running count, cache capacity, optional block index, snapshot timestamp, health. Distinguish actual observed data from simulator state.
- `WorkflowState`: workflow_id, tenant_id, stage, step attempt, tool idempotency key, checkpoint version, terminal state, validated result.
- `RunManifest`: run_id, UTC time, mode (`mock`, `simulation`, `metal`, `cuda`), seed, commit, model/revision, tokenizer/template, engine/version, hardware/OS, quantization and cache dtype, cache policy, workload distribution, parameters, warm-up method, metrics available, errors/skips.

### Shared research contracts (v0.2 additions)

- `TraceRecord`: schema_version, trace_id, request_id, workflow_id, parent_request_id or dependency_ids, session_id, tenant_namespace (synthetic opaque value), role, arrival_offset_ns, tool_wait_ns (optional), prompt_token_count, output_token_count, prefix_block_ids, trace_block_size, model/tokenizer/template revision, result status. Include token IDs only for synthetic fixtures; no private prompt logging by default. Export immutable traces with seed and checksum.
- `ExperimentProvenance`: tool/repo/tag/commit, documentation version, command, config hash, execution mode, timing model and calibration source, input trace hash, metrics mapping version. Distinguish `lab_sim`, `dynosim`, `metal`, `cuda`, and `mock` via a separate `engine` field; `mode` remains the original broad classification. For simulation also store simulated target hardware and actual host hardware separately.
- `SourceStudy`: upstream repo, release/commit, file/module or documentation path, concept examined, test/example followed, observed behavior, unresolved questions. Write this after inspecting source; never assert code paths based solely on a blog. Track third-party licenses and attribution if adapting code.
- `CapabilityReport`: exact engine version, streaming, prefix cache control, cache metrics, salt enforcement, KV events, trace export, offload and profiling availability. Each entry is `verified`, `unsupported`, `unknown` or `blocked` with evidence and the test command. Unknown does not mean false or supported.

## POC 01 — Prefix caching and redundant computation

**Article:** Caching in Distributed AI Systems  
**Data engineering bridge:** Spark persistence, materialization, intermediate computation reuse.  
**Fundamentals:** tokenization, causal attention, prefill vs decode, request-local KV caching vs cross-request prefix caching, cache blocks and eviction. KV caching stores attention keys/values, not the generated answer or generic agent memory.

**Hypothesis:** Repeated exact prefixes reduce prefill work and TTFT. Benefits depend on prefix length, reuse frequency, and cache capacity. Reuse may not improve decode speed or tail latency under pressure.

**Implementation:**
1. Add deterministic guide and prompt generator with token-length controls and hashes. Inspect actual token IDs.
2. Implement Python mock and real inference adapters. For vLLM-Metal, probe explicit caching on/off and engine metrics. If using MLX LM, use independent/copy-safe prompt-cache state, and test reuse vs fresh computation without conflating disk cache loading with warm in-memory reuse.
3. Implement streaming benchmark, explicit warm-up/cache lifecycle, per-request usage and timing, and output correctness checks. The benchmark can call the engine directly to establish a lower-overhead baseline before Rust gateway integration.
4. Export raw events and aggregate metrics; plot TTFT against shared-prefix length and reuse frequency.

| Experiment | Controlled comparison |
|---|---|
| A | Cross-request prefix cache off vs on, cold and warm; keep normal decode KV cache enabled |
| B | Shared prefix 512, 1024, 2048 tokens; extend to 4096/8192 only if safe |
| C | Equal-length prompt with a token mutation near the beginning, middle, and end of the shared prefix |
| D | Shared guide before vs after distinct agent role instructions |
| E | Reuse ratio 0%, 25%, 50%, 75%, 100%; capacity pressure extension |

**Metrics:** observed cached input tokens where available, actual reusable prefix length, TTFT, end-to-end latency, output tokens/s, peak process memory and engine-reported cache usage (if available). Engine prefill timing only if exposed; otherwise report client TTFT as such.

**NVIDIA study and concrete additions [N1–N3, N5, V1–V3]:**

- Read vLLM's prefix caching design and Dynamo's router design. Trace how token-block identity, worker cache events and overlap estimates are different from storing tensors. Explain why routing metadata is not the engine allocator, and distinguish request-local decode caching, cross-request prefix reuse, and offloading.
- Compute analytical KV memory for a conventional dense decoder-only attention model: `2 * layers * kv_heads * head_dim * bytes_per_element * tokens` per sequence before sharing/overheads. Obtain architecture fields from the selected model configuration; do not infer KV dtype from 4-bit weight quantization. Report assumptions (GQA, sliding window, padding and allocator metadata affect the estimate). Compare estimated scaling with real counters only when available.
- Produce a small Rust block-identity unit-test fixture as the shared foundation for POC 03 (not a replacement for vLLM hashing); verify that a changed block invalidates later chained blocks and that incompatible model/template namespaces never match.
- Optional upstream smoke: inspect DynoSim/AISimulate release instructions and run one small offline synthetic configuration if it installs within local resource limits. Record `prediction.json` and exact target hardware/timing model; do not treat the output as a measurement of Metal inference. See POC 03 for full comparison. No need to block the local cache experiment on this smoke test.
- KVBM is historical reading only; study native offload at the documentation level now. Physical GPU-to-host/disk offload evaluation is deferred; a simulated offload is not a measured transfer.

**Artifacts:** `prefix_cases.jsonl`, `kv_memory_estimate.json`, `cache_results.csv`, `ttft_vs_prefix.png`, `source-study.md`, `capabilities.json` plus raw events and manifest. Article figure: familiar Spark persistence versus attention KV reuse; show the difference in what is being cached.

**Acceptance:** real local streaming inference runs; cache-on/off or explicit reuse/fresh comparison is repeatable; known matching and nonmatching prefixes pass tests; correctness baseline validated for each condition; raw output + chart + limitations documented. If cache counters are unavailable, label estimates and do not claim observed hit rate. No claimed performance improvement is required to pass.

## POC 02 — Stateful agent orchestration

**Article:** When Agents Become Workloads  
**Data engineering bridge:** DAGs, Airflow, Step Functions, retries, checkpointing, backpressure and idempotency.  
**Fundamentals:** agents vs workflows, tools, skills as reusable instruction/config modules, state vs memory vs context, structured outputs, validation and evaluations.

**Hypothesis:** Parallelizing independent agent steps improves latency under light load but can increase queuing or failure rates when shared inference capacity is saturated. Checkpoints reduce duplicate work after failures.

**Implementation:**
- Rust Axum gateway: `POST /v1/workflows`, `GET /v1/workflows/{id}`, `GET /health`, optional `/metrics`. Use typed contracts, local fixture identity and workflow ownership checks. Inference engine remains behind the backend adapter.
- Tokio orchestrator with bounded semaphore, deadline/cancellation, explicit stage transitions, limited tool-call loop, tool allowlist, timeouts and retry policy. Two agent definitions and two deterministic read-only fixture tools. Validate model tool arguments; if model emits invalid output, bounded repair/retry then record failure (not silent success).
- SQLite checkpoints with transactional step status and unique idempotency keys. Demonstrate at-least-once execution with deduplicated effects; do not promise exactly-once external execution.
- Combine itinerary and budget outputs via validated schemas; deterministic checks for budget arithmetic, valid fixture IDs, day counts and consistency. Record model failures separately from infrastructure failures.

| Experiment | Comparison |
|---|---|
| A | Sequential vs parallel independent branches |
| B | Bounded concurrency 1/2/4 vs deliberately higher offered load within safe limits |
| C | Deterministic injected transient tool failure vs retry policy |
| D | Stop process after persisted checkpoint, resume, count duplicate tool effects |
| E | Invalid structured output or tool arguments; verify validation and terminal state |

**Metrics:** workflow latency, throughput, completion/validation rate, token consumption, retry count, duplicate effects, resume/recovery time, queue wait.

**NVIDIA study and concrete additions [N6, N7, N8]:**

Dynamo is an inference-serving runtime, not our itinerary/budget agent orchestrator. Keep the prompts, skills, tool calls, checkpointing and business validation in Rust. Study Dynamo's session/parent-session metadata and serving traces to understand what a scheduler can infer from an agent workload.

- Add stable workflow/session IDs, request IDs, causal dependency edges and tool timing to spans. Separate model time from tool time and queue time. Use the same frozen workflow fixtures in sequential and parallel tests.
- Export canonical trace records with actual arrival offsets and parent-child relationships. Build a small conversion/round-trip test into the pinned Dynamo or agentic Mooncake trace format only after reading its schema. If the chosen format cannot encode a dependency, mark it lossy and do not use it for causal replay comparisons.
- Capture one reproducible multi-turn run (including a tool-induced pause) and export a replayable inference-only trace for POC 03. For fixed open-loop replay, reuse arrival times across policies; for closed-loop/agentic replay, preserve causal dependencies and model tool delays separately. These are different experiments.
- Try AIPerf as an independent HTTP benchmark client on the local OpenAI-compatible endpoint if installation succeeds. Start with a small fixture dataset and low concurrency; compare request count, output length and streaming timing against our client. Keep the orchestration harness as the authority for end-to-end workflow measurements; AIPerf is not the agent state machine.
- Future native Dynamo: pass version-supported metadata on the gateway's outbound requests; collect Dynamo's own request trace and replay it with DynoSim/AIPerf. Do not claim our local traces are native Dynamo traces.

**Artifacts:** `workflow_trace.jsonl`, `replay_trace.jsonl`, `trace_conversion_report.json`, `workflow_bench.csv`, failure/recovery test logs and `source-study.md`. Article: distinguish agent execution state from serving state and show why tool pauses create a distinct workload.

**Acceptance:** both agents complete an end-to-end fixture workflow; concurrency never exceeds configured bound; restart recovers the workflow and doesn't duplicate fixture side effects; negative tests reject invalid arguments and cross-tenant workflow reads. Mock tests run without a model. Report real-model success rate separately.

## POC 03 — Cache-aware distributed routing

**Article:** The Geography of AI Computation  
**Data engineering bridge:** data locality, hot partitions, skew, shuffle/recomputation and scheduler cost models.  
**Fundamentals:** worker pools, routing vs engine scheduling, prefix block identity, cache capacity/eviction, stale metadata, locality vs load.

**Hypothesis:** Maximizing cache reuse alone can worsen P95/P99 latency under skew or bursts. A policy trading off queue delay, uncached prefill and memory pressure may improve tail latency in some workload regimes but not all.

**Implementation:**
- Inspect the existing KV Cache Routing Lab if available; preserve its original code/results and reproduce it before porting or extending. Earlier results are historical simulation observations, not verified measurements for this repo. If unavailable, implement a clean Rust discrete-event simulator with deterministic simulated time, finite per-worker block cache, LRU-like eviction of inactive blocks, request arrivals, queueing and failure events. Never evict blocks required by active requests.
- Implement policy trait and baselines: round robin, least queued, session sticky, longest authorized cached prefix, combined cost-aware. Define deterministic tie-breaking. Namespace-aware cache keys include model identity and chained token-block hashes; simulated keys are not actual engine keys.
- Candidate policy: choose eligible worker with smallest `estimated_wait_ms + estimated_uncached_prefill_ms + estimated_decode_ms + memory_pressure_penalty_ms`. Calibrate coefficients using separate POC 01 trials; do not tune on the final comparison workload. Exclude unhealthy/incompatible workers and enforce cache namespace rules. Report estimation error. Router is not replacing vLLM's continuous batching scheduler.
- Add worker registry and optional real HTTP routing. Use actual engine events/counters only if exposed; otherwise label routing based on predicted cache state. Do not claim simulated workers on a single Mac are independent GPUs.

| Experiment | Workload |
|---|---|
| A | 4 simulated workers, 100 sessions x 6 turns, replay original trace if available |
| B | Uniform vs 80/20 and 95/5 destination skew |
| C | Steady arrivals vs bursts; sweep offered load |
| D | Small vs large cache, eviction pressure, stale snapshots |
| E | Worker failure and recovery; no request loss/duplication in accounting |
| F | Holdout traces: compare frozen cost-aware policy against all baselines |

**Metrics:** simulated TTFT/P95/P99 latency, makespan, cache hit rate by eligible prefix tokens, recomputed tokens, queue imbalance, evictions, throughput, rejected requests, policy overhead. Use identical arrival traces and seeds per policy. Report actual HTTP measurements separately if added.

### Upstream comparison: DynoSim and Dynamo KV Router [N3–N5, N9]

This is a required research milestone, not a name-drop. Compare our transparent Rust simulator with the upstream offline simulation if the tool runs on a supported local environment. If it cannot be run, deliver the documented build blocker and defer the numerical comparison rather than claim parity.

1. Inspect the pinned Dynamo source and router design; identify the worker/cache event index, prefix overlap, active decode load and routing cost calculation. Record exact files and commits in `source-study.md`. Explain how this differs from our simplified queue/cost model.
2. Build the upstream environment separately. NVIDIA demonstrated CPU-based offline Rust replay on an Apple M4; that is evidence of feasibility, not verification of the current release on this 16 GB M2 Pro. Start with small workloads and fixed or documented timing configuration; avoid huge trace downloads or system modifications without approval.
3. Run the release's official small synthetic example and retain raw JSON. For the v1.7.1 reference the documented CLI entrypoint is:

   ```sh
   aisimulate predict --stack dynamo --config prediction.yaml --output-dir results/upstream/smoke --capture-per-request
   ```

   This is a reference command, not an executed command. Generate `prediction.yaml` from the pinned release's validated example; its sections include traffic, engine, router, planner and evaluation. Select `engine.mode: aggregated`, a supported simulated model/hardware profile, fixed worker topology and `planner.policy: disabled`; record scheduler, block size, capacity and timing model. Target GPU name in YAML describes the simulated environment, not the Mac. Use fresh output directories. Verify `--help` before running. The older v1.4 replay CLI is historical; if deliberately using it, document that version and keep its artifacts separate.
4. Convert the shared seeded trace into the accepted upstream schema. Check total request count, arrival/time units, input/output token counts, prefix groups, trace block size, and expected sharing with a tiny manually auditable trace. Trace blocks and engine blocks need not match; validate conversion and distinguish truncation/padding. Do not invent native block hash IDs or equate them with ours.
5. With upstream configuration fixed, compare `router.policy: round_robin` and `router.policy: kv_router`. Match our own round-robin and prefix-aware baselines on a supported subset. Export our candidate policy results as a separate simulator comparison; do not claim a custom policy runs inside Dynamo unless actually integrated. A fair absolute cross-simulator comparison requires compatible engine timing, capacity, cache semantics and scheduling; otherwise compare qualitative trends and disclose differences. Calibration data are separate from final holdout traces. Do not calibrate an NVIDIA hardware model using Apple latency as though it were NVIDIA performance.
6. Sweep skew, arrival rates, cache capacity and stale metadata where supported. Add a small topology experiment with aggregated versus separated prefill/decode simulated pools. Keep the total modeled device budget fixed, record transfer assumptions, and identify when extra transfer/queue cost could overwhelm specialization benefits. Unsupported knobs stay in our simulator only. For transfer, study NIXL's data movement abstraction and descriptor/memory-space model. Our simple transfer-cost estimate (`fixed overhead + bytes / effective bandwidth`) is a hypothesis, not NIXL performance.
7. Report cache hit rate at admission versus completed request reuse, queue and latency percentiles, goodput, and recomputed work. Verify units and denominators from each tool. Provide uncertainty and one regime where our candidate is worse, if observed; never cherry-pick a winner. Report policy CPU overhead separately from simulated serving time.

**Artifacts:** canonical trace + upstream converter tests, frozen `prediction.yaml` files, `prediction.json`/per-request upstream output, `policy_comparison.csv`, queue-vs-reuse trade-off plots, `metric_mapping.md`, `source-study.md`, and a cross-simulator discrepancy report. Article: data skew and locality analogies, followed by an evidence-based crossover between waiting and recomputing.

**Acceptance:** reproducible simulation with conservation tests for requests/tokens/cache capacity; all policies implement same interface; results show trade-off curves and at least one controlled regime where policies differ. Physical multi-worker validation is a separate milestone requiring suitable independent GPUs. Upstream comparison is complete only after a successful pinned DynoSim run and a documented matched comparison, or explicitly blocked with a reproducible reason. Physical runtime integration follows only after baseline stability and hardware approval.

## POC 04 — Cache isolation and privacy/performance trade-offs

**Article:** Sharing Computation Without Sharing Secrets  
**Data engineering bridge:** multi-tenant namespaces, access controls, partition isolation, resource sharing.  
**Fundamentals:** cache salting, trust boundaries, timing side channels, isolation vs cache efficiency, distinction between authentication and caching.

**Hypothesis:** Restricting cache reuse across tenants reduces effective reuse for overlapping workloads and can increase prefill cost, but the magnitude depends on tenant count and workload overlap.

**Implementation:**
- Add gateway tenant registry with synthetic credentials (not caller-provided tenant identity). Derive cache namespaces server-side using opaque random identifiers or HMAC over tenant/session plus deployment namespace with a server-held secret. Reject/ignore client-supplied salts; do not expose salts or private prompts in logs. Scope workflow/session access by authenticated tenant.
- Implement four policies: shared (explicit synthetic-data experiment only), tenant, session, and caching disabled. Default to tenant isolation; for the local mock/simulator enforce namespace in lookup keys and routing eligibility.
- For real vLLM, capability-test native `cache_salt` end to end for same/different salts; acceptance of the request field alone is not evidence that isolation works. If the Metal backend cannot demonstrate enforcement, use no cross-request caching for isolated real runs or separate isolated processes only if safe; keep the namespace experiment simulated and explicitly label the limitation. A gateway-side hash alone cannot isolate an engine's internal cache.
- Use only synthetic tenants; do not conduct timing probes against real users/services. Cache isolation does not establish complete security, memory erasure, output privacy, or protection from resource contention.

| Experiment | Comparison |
|---|---|
| A | Same exact prefix across different sessions within one tenant |
| B | Same exact prefix across 2, 8, 32 synthetic tenants |
| C | Global vs tenant vs session vs cache-off, same trace |
| D | Invalid credentials, spoofed tenant/salt, foreign session/workflow |
| E | Same salt but different prefix; different salt but identical prefix |

**Metrics:** observed vs simulated reused tokens, TTFT, throughput, memory pressure, recomputation cost, rejected invalid requests. Quantify isolation overhead at matched workload and output conditions.

**NVIDIA study and concrete additions [N1, N10, V4]:**

- Read Dynamo v1.4 release notes for cache-salt-aware KV routing and the chosen release's request extensions and backend compatibility. A matching namespace must be enforced both by the router/index and the inference engine; mapping `x-tenant-id` or `nvext.cache_salt` is version-dependent and never a substitute for authentication. Strip untrusted tenant headers and extension fields at ingress before assigning trusted values.
- Add a matrix across identical/different prefixes and same/different server-assigned salts. For same authorized tenant, cache reuse should remain possible; different tenant must never hit the other namespace. Check routing index lookup and backend counters independently. Tests on mock state are not evidence about actual backend isolation.
- Test the policy when a worker reports stale or incomplete cache metadata. Fail closed for trust boundaries; inaccurate overlap estimates can reduce performance but must never authorize foreign cache access.
- Current native offloading documentation notes restrictions on tracking salted storage-tier blocks [N2]. Record backend-specific limitations; do not assume a salt-aware device cache implies salt-aware storage routing or offload. No actual private data, live adversarial service tests or side-channel exploitation.
- If local native salt enforcement is unsupported, run the real shared/disabled benchmark and the simulated tenant/session experiment separately. Future Dynamo + CUDA integration must test the exact frontend, backend and offload combination before claiming isolation.

**Artifacts:** `threat-model.md`, `namespace_test_matrix.json`, negative test logs, `isolation_bench.csv`, cache reuse versus isolation scope plot, `source-study.md`. Article: namespace partitioning analogy and the efficiency/authorization boundary.

**Acceptance:** automated tests prove tenant-scoped state and simulated cache access; real isolation claims require verified engine behavior (or explicitly mark unavailable). No synthetic private marker appears in unauthorized workflow outputs in test fixtures; no blanket security guarantees. Record threat model and remaining side channels.

## POC 05 — End-to-end benchmarking and GPU profiling

**Article:** Benchmarking Distributed AI Systems  
**Data engineering bridge:** execution plans, stage profiling, bottleneck analysis, executor sizing.  
**Fundamentals:** TTFT, inter-token latency, throughput vs latency, continuous batching, queueing, memory bandwidth, roofline analysis, profiling overhead.

**Hypothesis:** The dominant bottleneck changes with prompt length, output length, concurrency, cache pressure and routing. No single policy is optimal across all regimes.

**Implementation:**
- Consolidate Python harness to replay workload traces against real or simulated endpoints. Collect Rust tracing spans, engine metrics when exposed, client streaming timing, and process/system memory snapshots. Correlate request IDs across layers. Optional Prometheus/Grafana dashboards only after measurement integrity is established.
- Local Metal: record actual supported engine timing, memory counters and OS memory pressure; optional Apple Instruments/Metal System Trace if available. Do not label RSS as GPU memory or infer kernel bottlenecks from client latency alone.
- Future CUDA: use rented or otherwise approved NVIDIA hardware, native Linux vLLM, record GPU type/count and driver/CUDA/model/precision versions. Run the same logical workload and baselines with hardware-specific manifests; not a controlled hardware comparison if other variables differ. Use Nsight Systems for timelines and Nsight Compute for selected CUDA kernels and roofline analysis where counters are available. Run profiler experiments separately from clean latency benchmarks. Optional extension: compare a simple baseline CUDA reduction/attention-related kernel with an optimized variant, verify numerical correctness, and profile both. Do not imply that a toy kernel optimization speeds up vLLM unless integrated and measured.

| Experiment | Matrix (staged; not full Cartesian product initially) |
|---|---|
| A | 512/1024/2048 prompt tokens, then 4096/8192 if safe |
| B | 32/64/128 max output tokens; record actual generated lengths |
| C | 1/2/4 concurrent local requests, then 8 only if safe; rate-controlled load |
| D | Cold/warm/disabled prefix cache; multiple reuse frequencies |
| E | Routing + isolation policies on same replay traces |
| F | Memory-pressure/capacity sweep, stopping before instability |

**Metrics:** median/P95/P99 TTFT and end-to-end latency, output tokens/s, requests/s, goodput under stated SLO, queue wait, actual tokens, errors, observed cache reuse, memory/eviction metrics, optional kernel bandwidth/FLOP metrics and arithmetic intensity on CUDA. Do not calculate a meaningful P99 from tiny samples. Report unavailable metrics as unavailable.

**NVIDIA study and concrete additions [N8, N11–N13]:**

- AIPerf is the external measurement cross-check, not an additional model server. Install only in a separate environment after checking Python/platform support. Against the same loopback endpoint, replay the same supported synthetic request set and match load mode, warm-up, output cap and sampling. Save raw AIPerf artifacts and compare overlapping metrics to our harness; investigate discrepancies rather than average them away. Do not equate streaming chunks with tokens when the engine does not expose token-level timing. If AIPerf cannot run locally, record the blocker and keep the custom harness.
- Use DynoSim to explore a fixed target topology and candidate policies on the held-out trace, optionally explore planner decisions after fixed-worker experiments. Keep offline predictions separate from real measurements and report simulated target hardware, input timing assumptions, and the host CPU wall time to run the simulation.
- With approved NVIDIA resources, run native Linux Dynamo + vLLM first. Then compare TensorRT-LLM only if the same model/revision, effective precision, parallelism, hardware, workload and metrics can be controlled; if not, label as separate engine case studies. For disaggregated serving, measure transfer latency/volume separately and use supported NIXL/backend connectors where applicable. No expectation of running TensorRT-LLM or Nsight CUDA profiling on macOS.
- For GPU profiling, choose one reproducible slow path and a hypothesis from clean benchmark data. Capture Nsight Systems timeline; inspect selected kernels with Nsight Compute, collecting only supported counters. Explain memory-bound versus compute-bound behavior using a roofline plot with documented precision and ceiling assumptions. Run profiler captures separately from uninstrumented benchmarks. Optional toy CUDA kernel extension must remain separate from serving performance claims.
- Final synthesis: report operating regions and decision boundaries (low vs high reuse, uniform vs skewed load, low vs high isolation constraints, cache capacity). If no policy consistently beats Dynamo or simpler baselines, that is a publishable finding; avoid turning this into a leaderboard against NVIDIA.

**Artifacts:** `benchmark_matrix.csv`, raw AIPerf output or blocker report, `metrics_reconciliation.md`, traces and latency/goodput plots, local performance report, optional Nsight captures and `roofline_notes.md`, final research synthesis. Article: start from Spark-stage bottlenecks and show how evidence changes at inference and kernel layers.

**Acceptance:** one-command reproducible local benchmark with raw data, manifests, charts, error/skip accounting and correctness outcomes; identify bottlenecks only when supported by measured evidence. CUDA extension may remain explicitly blocked by hardware access. No invented results.

## 3. Benchmark protocol (applies to all five POCs)

### Research design additions after review

- Primary endpoint for POC 03 is P95 request TTFT at matched offered load, subject to correctness and isolation; secondary outcomes are goodput, reused input tokens and recomputation. Distinguish TTFT from full completion time when optimizing the policy. The candidate cost score is a completion-oriented proxy, not a proven TTFT optimum; compare it against a queue-plus-prefill-only variant before selecting one objective. Freeze the choice on calibration traces, then use held-out traces. No required percentage improvement.
- Maintain a small smoke matrix, a calibration matrix and a frozen holdout matrix. Start with four workers, 100 sessions, six turns in simulation, and independent seeds (for example 11, 23, 47). Use one-worker real experiments on Mac; do not compare absolute Mac timings with simulated H200 timings. Any later cross-device or cross-engine comparison must record all confounders.
- Predeclare SLOs in configs before final trials (example simulation threshold only: TTFT 500 ms; choose and justify a realistic local threshold after pilot). Count failed, rejected and timed-out requests in offered load and goodput denominators. For closed-loop workloads report concurrency and pacing; for open-loop workloads report offered rate and backlog.
- Record actual prefix length and engine-eligible reuse separately; the former is a deterministic property of the trace, not observed cache hits. Capture cache policy, capacity and initial state. For multi-turn replay distinguish a fixed trace from a live adaptive agent whose generated context may change across conditions.
- Preserve upstream raw JSON and CLI stdout/stderr; document unit conversions and report schemas. AIPerf summary values and DynoSim predictions should never be merged with real observations in unlabeled averages. A simulator's wall-clock speed is not request-serving throughput.

### Original measurement protocol

- Same model revision, tokenizer/template, quantization, sampling configuration, output cap and seeded workloads within paired comparisons. Prefer greedy decoding for infrastructure tests, disable thinking if supported consistently; record actual output lengths and termination reasons. Test semantic/structured correctness; exact token parity where deterministic and appropriate, numerical tolerance if comparing logits. Do not ignore output divergence.
- Warm model separately from prefix cache. Cold cache means cleared/restarted cache with model already warmed using a disjoint prefix where supported; otherwise disclose restart/model-load confound. Warm-cache population requests excluded from steady-state measurements but report their cost separately and include cold-start/amortization analysis.
- Use monotonic timestamps: TTFT = request submission to first actual generated token (not headers/empty SSE event); end-to-end = submission to terminal completion; report network/gateway inclusion. Measure inter-token gaps only when chunks can be resolved to tokens, otherwise label chunk timing. Use engine-provided prefill time only when available.
- Pilot 5 warm-up requests and 10–20 measured per cell; expand to at least 100 measured per selected condition for tail summaries and at least 1,000 if claiming stable P99 (report uncertainty). Use at least 3 independent runs where practical; randomize/interleave paired conditions as cache lifecycle permits. Publish sample counts, seeds, distributions and uncertainty; simulator uses matched traces. Do not claim statistical significance without appropriate analysis.
- Distinguish closed-loop concurrency tests from open-loop offered-rate tests. Capture scheduled arrival, actual submission, completion, timeout and rejected requests. Throughput = completed requests or generated tokens / measured wall-clock interval, not average individual token speeds. Define cache-hit rate as reused eligible input tokens / eligible input tokens, specify denominator; don't conflate with request-level hit rate.
- All events carry run_id and request_id. Never substitute zero for unavailable metrics. Capture peak memory using named measurement source, thermal/environment conditions when available, background load, errors and failed runs. Results tagged mock/simulation/metal/cuda; never mix them in a single unlabeled aggregate.
- Store conclusions as observations, limitations and hypotheses. Do not claim a general winner from one model/device/workload. No fabricated metrics or cherry-picked successful runs.

## 4. Proposed repository

```text
distributed-ai-systems-lab/
├── README.md
├── IMPLEMENTATION_SPEC.md
├── Cargo.toml
├── Cargo.lock
├── crates/
│   ├── contracts/       # requests, results, capabilities
│   ├── gateway/         # HTTP, auth, admission
│   ├── orchestrator/    # DAG/state/checkpoints
│   ├── router/          # policy trait and implementations
│   └── simulator/       # discrete-event engine
├── python/
│   ├── pyproject.toml
│   ├── lab/             # workload, engine adapters, benchmarks, analysis
│   └── tests/
├── datasets/           # synthetic guides, travelers and fixture tools
├── configs/            # local/simulation/optional CUDA profiles
│   ├── dynosim/        # pinned upstream prediction configurations
│   └── aiperf/         # matched load and client configurations
├── integrations/
│   ├── dynamo/         # trace converter, CLI wrapper, report parser
│   └── aiperf/         # fixture exporter and metric reconciliation
├── experiments/
│   ├── poc01_prefix_caching/
│   ├── poc02_agent_orchestration/
│   ├── poc03_cache_aware_routing/
│   ├── poc04_tenant_isolation/
│   └── poc05_inference_profiling/
├── docs/               # ADRs, fundamentals, research notes, threat model
│   ├── upstream/       # versioned NVIDIA source studies and citations
│   └── publication/    # per-article outline and evidence register
├── scripts/            # reproducible commands, preflight, smoke tests
└── results/            # manifests and small published samples; ignore bulky data
```

Each POC README must contain research question, distributed-data analogy and its limits, architecture, baseline, commands, experiment matrix, metrics definitions, expected artifacts, observations (initially empty), limitations, and acceptance status. Keep shared code shared, no five independent copies.

## 5. Instructions to the implementing coding agent

### Milestone sequencing and publication gates

| Milestone | Mandatory local evidence | Upstream evidence / optional GPU gate |
|---|---|---|
| 01 | Real cache reuse/fresh baseline (or explicit environment blocker), token tests, memory model | Source-study of prefix/engine cache and router; optional small DynoSim smoke |
| 02 | Agent workflow, trace export, failure/recovery tests | Version-matched trace mapping; AIPerf smoke if supported |
| 03 | Reproduced or clean policy simulator, matched traces and frozen holdout analysis | Actual DynoSim comparison or reproducible blocker; NIXL/PD design study; later real worker run |
| 04 | Tenant state and cache namespace tests, isolation-policy comparison | Verified backend salt capability or blocked; later native Dynamo tests |
| 05 | Consolidated local benchmark with evidence-backed bottleneck | AIPerf metric reconciliation or blocker; CUDA/TensorRT-LLM/Nsight only with approved hardware |

For each article produce a short source-grounded explanation, a distributed data engineering analogy and its limit, a reproducible experiment, an architecture diagram, the raw-results link, a result (including null findings), limitations and what remains unanswered. Put artifacts in GitHub only after the user reviews them; do not auto-publish. Do not use employer materials, branding, credentials or benchmarks. Review applicable employment/IP policies separately; the use of synthetic data is not a legal determination. Optional upstream contributions: reproduce an issue, confirm existing tickets, write a small test or doc clarification against the pinned release; obtain approval before submitting any issue or PR. No contribution is claimed until actually made.

### Phase 01 coding instruction

Start with the repository scaffold and POC 01 only. Do not implement five POCs in one pass. Inspect any existing repo and routing lab first, preserve user changes and do not overwrite without permission. Write ADRs for backend selection and measurement definitions. Keep scope small, code reviewable and explained for a systems engineer learning inference internals.

**Initial milestone (deliver first):**
1. Print a short implementation plan and inspect OS version, available memory/disk, Rust and Python versions. Report exact prerequisites and engine/model compatibility; no unapproved installs or large downloads. vLLM-Metal documentation currently requires macOS 15+ [V2]; verify the user's actual OS, supported checkpoint and version. Check the release's installation method; do not assume `pip install vllm-metal` works. Pin toolchain/model revisions after successful smoke tests. Create a capability and upstream version register, noting KVBM removal and the modern DynoSim CLI. Do not make upstream installation a prerequisite for local POC 01.
2. Create the repo structure, README, five POC READMEs, versioned contracts, seeded synthetic guide/workload generator, minimal backend interface, and mock streaming backend.
3. Implement POC 01 benchmark CLI with manifest, raw event output, summary CSV, and unit tests for prefix matching, metrics and deterministic workload generation. Prefer actual tokenizer when weights/tokenizer available; use mock token IDs only in clearly labeled tests.
4. Provide native macOS setup instructions for a small verified model, one real smoke test, and cache capability checks. Then implement/run the minimal real cache experiment if prerequisites and user permission exist. Report exact commands/results; otherwise show the blocker and runnable instructions.
5. Create the first source-study note covering the required upstream repositories (see "Required upstream source study"; vLLM-Metal and Dynamo are central to POC 01) with precise upstream references and an explanation of cache allocation vs index/routing. Add the small DynoSim feasibility task as optional and time-box it; report its real outcome separately. Run available tests (`cargo fmt --check`, `cargo clippy`, `cargo test`, Python pytest) and provide changed files, actual test outcomes, next commands and open decisions. Do not claim a test passed unless it ran. Stop after the first milestone for review, not after generating an entire untested platform.

Subsequent milestones: POC 02 -> POC 03 (reuse historical lab) -> POC 04 -> POC 05, with a review and reproducible evidence gate at each step. If a capability or hardware requirement is missing, keep the interface and explicitly mark the experiment blocked rather than silently simulating a claimed real measurement.

## 6. Public implementation references and review notes

These documents were reviewed for the v0.2 technology direction. Versioned documentation is the reference contract, not confirmation that the package builds on the user's machine. Recheck release documentation before executing commands. Code internals have not been exhaustively audited; source studies are implementation work.

| ID | Public reference | Purpose |
|---|---|---|
| N1 | [Dynamo v1.7.0 deprecations](https://docs.nvidia.com/dynamo/v1.7.0/reference/releases/deprecations) | KVBM removal and migration; use supported current components |
| N2 | [Dynamo native KV offloading](https://docs.dynamo.nvidia.com/dynamo/v1.7.1/knowledge-base/modular-components/backends/v-llm/native-kv-offloading) | Engine-native offload and salted storage routing limitations |
| N3 | [DynoSim v1.7.1 overview](https://docs.nvidia.com/dynamo/v1.7.1/knowledge-base/concepts/simulation/overview) | Offline simulation and distinct deployment/measurement modes |
| N4 | [DynoSim v1.7.1 CLI reference](https://docs.dynamo.nvidia.com/dynamo/v1.7.1/reference/components/dyno-sim-replay-cli-reference) | AISimulate predict/config/output contract; legacy CLI changes |
| N5 | [Dynamo v1.7.1 router design](https://docs.dynamo.nvidia.com/dynamo/v1.7.1/knowledge-base/modular-components/router/router-design) | Prefix indexing, load and routing cost |
| N6 | [Dynamo agent tracing](https://docs.nvidia.com/dynamo/v1.7.1/agents/agent-tracing) | Request-level evidence and session context |
| N7 | [Dynamo agent trace replay](https://docs.nvidia.com/dynamo/v1.6.0/agents/agent-simulation) | Trace conversion and replay concepts; check selected release schema |
| N8 | [AIPerf repository](https://github.com/ai-dynamo/aiperf) and [documentation](https://docs.nvidia.com/aiperf/) | Benchmark tooling, installation and metrics |
| N9 | [NVIDIA DynoSim technical blog](https://developer.nvidia.com/blog/?p=117661), [Dynamo source](https://github.com/ai-dynamo/dynamo), [NIXL source](https://github.com/ai-dynamo/nixl) | Apple-host offline replay example; scheduling and transfer source studies |
| N10 | [Dynamo v1.4 release notes](https://docs.dynamo.nvidia.com/dynamo/v1.4.0/reference/releases/v1-4-0), [v1.7.1 router configuration](https://docs.nvidia.com/dynamo/v1.7.1/knowledge-base/modular-components/router/configuration-and-tuning) | Salt-aware routing history and versioned policy configuration |
| N11 | [TensorRT-LLM documentation](https://docs.nvidia.com/tensorrt-llm/index.html) | Supported GPU/Linux inference environment |
| N12 | [Nsight Systems](https://developer.nvidia.com/nsight-systems) | CUDA timeline profiling |
| N13 | [Nsight Compute](https://docs.nvidia.com/nsight-compute/NsightCompute/) | Kernel counters and roofline analysis |
| V1 | [MLX LM](https://github.com/ml-explore/mlx-lm), [Qwen model candidate](https://huggingface.co/Qwen/Qwen3-4B-MLX-4bit) | Local inference fallback and provisional model |
| V2 | [vLLM-Metal installation](https://docs.vllm.ai/projects/vllm-metal/en/stable/installation/), [supported models](https://docs.vllm.ai/projects/vllm-metal/en/stable/supported_models/) | Local prerequisites and model-specific capabilities |
| V3 | [vLLM prefix caching design](https://docs.vllm.ai/en/latest/design/prefix_caching/) | Token-block cache behavior |
| V4 | [vLLM security guidance](https://github.com/vllm-project/vllm/blob/main/docs/usage/security.md) | Trust boundaries and security caveats |

## 7. Review record and unresolved decisions

| Review area | Decision or status |
|---|---|
| Research scope | Five original POCs retained. Central scheduler trade-off remains the research focus; NVIDIA is upstream comparison, not a sixth POC. |
| Local stack | Rust-first architecture retained; Metal model and backend are provisional. Actual macOS version, free RAM/disk, supported cache metrics, and model memory fit untested. |
| NVIDIA compatibility | KVBM removed from dependency plan; DynoSim current CLI and trace format updated. AIPerf and DynoSim installation on this exact Mac not verified. |
| Historical lab | Original routing code/results not present in this document review; reproduce from original repo if available, otherwise build clean baseline. Do not reuse unverified reported percentages as facts. |
| Research validity | Separate mock, simulation, Metal, CUDA; calibrate then freeze policies; distinguish token reuse from inferred overlap; match workload and count failures. |
| GPU scope | NIXL transfer performance, TensorRT-LLM, native CUDA/Nsight, and physical multi-GPU experiments are deferred until hardware and budget are approved. |
| Security | Native salt support and offload-specific behavior need testing; namespace hashing is not a full security boundary. |
| Source coverage | Public docs and selected upstream repository descriptions reviewed; no full upstream source audit or local builds performed. |
| Dependencies | Pin exact versions during preflight. Do not assume the reference release is compatible with all other package versions. |
| Cost | No paid APIs, GPU instances, or purchases authorized. |

### Claude kickoff prompt

Read this entire specification and inspect the existing repository, if any. Treat v0.2 as the current design, preserving user changes and v0.1 history. Start with POC 01 only: preflight, a small scaffold, shared contracts, synthetic workload, local inference capability probe, cache experiment, tests and source-study. Verify the current upstream release and document exact versions; KVBM is historical, and DynoSim offline replay is an optional initial smoke check, not a prerequisite for real local inference. Keep Rust responsible for infrastructure and Python for model adapters and benchmark tooling. Explain code as you go, in terms of distributed data engineering and where the analogy breaks. Do not install large dependencies, download model weights, use paid services, publish content or provision GPUs without permission. Do not manufacture measurements, test success, supported features, or native NVIDIA execution. Stop after the first milestone with actual artifacts, test output, blockers and a small next-step recommendation. Subsequent POCs must consume the previous evidence, not be generated all at once.
