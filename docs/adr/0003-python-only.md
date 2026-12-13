# ADR 0003: Python instead of Rust

**Status:** accepted 2026-12-13.

**Context.** The spec was Rust-first. The author knows little Rust, and the goal
is to learn and explain inference systems.

**Decision.** Gateway, orchestrator, router and simulator are written in Python.

**Consequences.** The code is easier to review and explain. Router CPU overhead
will reflect Python and must not be read as what a production router costs.
Dynamo's source is still Rust and is studied by reading it.
