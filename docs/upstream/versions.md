# Upstream version and capability register

Only vLLM-Metal has been installed and run (2026-12-13). Other entries repeat the
spec until verified.

| Component | Candidate version | Status on this Mac |
|---|---|---|
| vLLM-Metal | 0.35.0 stable (vLLM 0.35.0) in `~/.venv-vllm-metal`, 1.8 GB | streaming, cached token counts and cache reset verified with `scripts/smoke_vllm.py` |
| MLX LM | unpinned | unknown (not installed) |
| NVIDIA Dynamo | v1.7.1 reference | unknown |
| DynoSim / AISimulate CLI | match Dynamo release | unknown |
| AIPerf | unpinned | unknown |

Per the spec: Dynamo's standalone KVBM was removed in v1.7.0 and must not be a
dependency, and `python -m dynamo.replay` was replaced by the AISimulate CLI.
