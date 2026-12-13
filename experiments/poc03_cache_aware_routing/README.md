# POC 03: Cache-aware distributed routing

**Status: not started.** Spec: [§ POC 03](../../IMPLEMENTATION_SPEC.md#poc-03--cache-aware-distributed-routing).

- **Research question:** when is recomputing cheaper than waiting for the worker that holds the cache?
- **Analogy and its limit:** like data locality under hot partitions, but cached state is evictable and recomputable.
- **Architecture:** Python discrete-event simulator with a policy trait; DynoSim comparison offline.
- **Baseline:** round robin, least queued, session sticky, longest cached prefix.
- **Commands:** none yet.
- **Experiment matrix:** A–F in the spec.
- **Metrics:** simulated TTFT P95/P99, makespan, token hit rate, recomputed tokens, imbalance, evictions.
- **Expected artifacts:** canonical trace, `prediction.json`, `policy_comparison.csv`, `metric_mapping.md`, `source-study.md`.
- **Observations:** none.
- **Limitations:** to be recorded.
- **Acceptance:** not met.
