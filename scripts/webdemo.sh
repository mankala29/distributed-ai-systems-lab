#!/bin/sh
# Live web demo: start the local model and the demo page, open the browser, stop both on exit.
# Usage: sh scripts/webdemo.sh
set -eu
cd "$(dirname "$0")/.."
for port in 8765 8800; do
    if lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1; then
        echo "Port $port is already in use; stop that program first." >&2
        exit 1
    fi
done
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
(sleep 2; open http://127.0.0.1:8800) &
cd python
python3 -m lab.webdemo --config ../configs/local/poc01_agents.json
