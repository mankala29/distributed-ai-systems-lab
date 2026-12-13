# POC 05: End-to-end benchmarking and GPU profiling

**Status: not started.** Spec: [§ POC 05](../../IMPLEMENTATION_SPEC.md#poc-05--end-to-end-benchmarking-and-gpu-profiling).

- **Research question:** how does the dominant bottleneck move with prompt length, load, cache pressure and routing?
- **Analogy and its limit:** like Spark stage profiling, but continuous batching has no fixed stage boundaries.
- **Architecture:** one harness replaying shared traces; engine metrics and tracing correlated by request ID.
- **Baseline:** cache disabled, simplest routing, concurrency 1.
- **Commands:** none yet.
- **Experiment matrix:** A–F in the spec, staged.
- **Metrics:** TTFT and end-to-end percentiles, tokens/s, goodput, queue wait, memory, errors.
- **Expected artifacts:** `benchmark_matrix.csv`, `metrics_reconciliation.md`, performance report, `source-study.md`.
- **Observations:** none.
- **Limitations:** CUDA work needs approved NVIDIA hardware.
- **Acceptance:** not met.
