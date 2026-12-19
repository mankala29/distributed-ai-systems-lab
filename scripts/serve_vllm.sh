#!/bin/sh
# Local vLLM-Metal server for POC 01, loopback only. Stop it with Ctrl-C.
# The reset route used by the smoke test exists only in dev server mode.
set -eu
. "$HOME/.venv-vllm-metal/bin/activate"
export VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_SERVER_DEV_MODE=1
exec vllm serve "${MODEL:-mlx-community/Qwen3-0.6B-4bit}" \
    --host 127.0.0.1 --port 8765 \
    --max-model-len 4096 \
    --kv-cache-memory-bytes 536870912 \
    --enable-prompt-tokens-details
