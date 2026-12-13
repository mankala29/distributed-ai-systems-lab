# POC 02: Stateful agent orchestration

**Status: not started.** Spec: [§ POC 02](../../IMPLEMENTATION_SPEC.md#poc-02--stateful-agent-orchestration).

- **Research question:** when do parallel agent steps help, and when do they just add queueing?
- **Analogy and its limit:** like an Airflow DAG with checkpoints, but steps are nondeterministic and can emit invalid output.
- **Architecture:** Python HTTP gateway → asyncio orchestrator → backend; SQLite checkpoints.
- **Baseline:** sequential execution.
- **Commands:** none yet.
- **Experiment matrix:** A–E in the spec.
- **Metrics:** workflow latency, throughput, validation rate, retries, duplicate effects, recovery time, queue wait.
- **Expected artifacts:** `workflow_trace.jsonl`, `replay_trace.jsonl`, `trace_conversion_report.json`, `workflow_bench.csv`, `source-study.md`.
- **Observations:** none.
- **Limitations:** to be recorded.
- **Acceptance:** not met.
