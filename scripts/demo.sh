#!/bin/sh
# Live demo: start the local model, run two travel agents turn by turn, stop the model.
# Usage: sh scripts/demo.sh [seconds to pause after each turn]
set -eu
cd "$(dirname "$0")/.."
if curl -sf http://127.0.0.1:8765/health >/dev/null 2>&1; then
    echo "A server is already running on port 8765; stop it first or run the demo module directly." >&2
    exit 1
fi
log=$(mktemp)
sh scripts/serve_vllm.sh >"$log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT INT TERM
printf "Starting the local model"
tries=0
until curl -sf http://127.0.0.1:8765/health >/dev/null 2>&1; do
    tries=$((tries + 1))
    if [ "$tries" -gt 150 ] || ! kill -0 $server 2>/dev/null; then
        echo; echo "The model did not start. Log: $log" >&2; exit 1
    fi
    printf "."; sleep 2
done
echo " ready"
cd python
python3 -m lab.demo --config ../configs/local/poc01_agents.json --pace "${1:-1}"
