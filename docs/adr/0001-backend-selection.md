# ADR 0001: Inference backend selection

**Status:** vLLM-Metal passed a smoke test on 2026-12-13; MLX LM not tried.

**Decision.** All engines sit behind `lab.backend.Backend`. Start with a mock. Try
vLLM-Metal first; fall back to MLX LM's explicit prompt-cache API. Model candidate:
`Qwen/Qwen3-4B-MLX-4bit`, or a 1–2B model if memory is tight.

**Consequences.** The two engines cache differently: MLX explicit reuse must never
be reported as server-side cross-request caching. Both need a newer Python in its
own virtual environment than the system 3.9 (to be confirmed against each release).
