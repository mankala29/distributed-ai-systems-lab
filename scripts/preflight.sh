#!/bin/sh
# Report OS, memory, disk and toolchains. Read-only; installs nothing.
sw_vers
uname -m
sysctl -n machdep.cpu.brand_string hw.memsize
df -h . | tail -1
for tool in python3 python3.12 uv; do
    printf '%s: ' "$tool"
    if command -v "$tool" >/dev/null; then "$tool" --version 2>&1 | head -1; else echo missing; fi
done
python3 -c 'import importlib.util as u; print({m: bool(u.find_spec(m)) for m in ["pytest", "mlx", "mlx_lm", "matplotlib", "transformers"]})'
