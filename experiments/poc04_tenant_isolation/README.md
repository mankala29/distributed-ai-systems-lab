# POC 04: Cache isolation and privacy/performance trade-offs

**Status: not started.** Spec: [§ POC 04](../../IMPLEMENTATION_SPEC.md#poc-04--cache-isolation-and-privacyperformance-trade-offs).

- **Research question:** how much reuse and latency does restricting cache sharing across tenants cost?
- **Analogy and its limit:** like partition isolation, but a namespace key does not stop timing side channels or resource contention.
- **Architecture:** server-derived cache namespaces at the gateway, enforced by router and engine.
- **Baseline:** global sharing (synthetic data only) and caching disabled.
- **Commands:** none yet.
- **Experiment matrix:** A–E in the spec.
- **Metrics:** reused tokens, TTFT, throughput, memory pressure, recomputation, rejected requests.
- **Expected artifacts:** `threat-model.md`, `namespace_test_matrix.json`, `isolation_bench.csv`, `source-study.md`.
- **Observations:** none.
- **Limitations:** to be recorded.
- **Acceptance:** not met.
