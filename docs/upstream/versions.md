# Upstream version and capability register

Nothing here has been installed, run or checked against upstream docs. Entries
repeat the spec (2026-12-12) until verified.

| Component | Candidate version | Status on this Mac |
|---|---|---|
| vLLM-Metal | unpinned | unknown |
| MLX LM | unpinned | unknown (not installed) |
| NVIDIA Dynamo | v1.7.1 reference | unknown |
| DynoSim / AISimulate CLI | match Dynamo release | unknown |
| AIPerf | unpinned | unknown |

Per the spec: Dynamo's standalone KVBM was removed in v1.7.0 and must not be a
dependency, and `python -m dynamo.replay` was replaced by the AISimulate CLI.
