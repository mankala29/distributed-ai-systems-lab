"""Analytical KV cache size for a dense decoder-only attention model.

Take the architecture fields from the selected model's config.json and the KV dtype
from the engine. Do not infer it from 4-bit weights. Ignores padding, block
rounding, sliding windows and allocator metadata.

    python3 -m lab.kv_memory --layers L --kv-heads H --head-dim D \\
        --bytes-per-element B --tokens N
"""

import argparse
import json


def kv_bytes(layers, kv_heads, head_dim, bytes_per_element, tokens) -> int:
    """Bytes for one sequence; the 2 is one key tensor plus one value tensor."""
    return 2 * layers * kv_heads * head_dim * bytes_per_element * tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    fields = ("layers", "kv_heads", "head_dim", "bytes_per_element", "tokens")
    for field in fields:
        parser.add_argument("--" + field.replace("_", "-"), type=int, required=True)
    inputs = vars(parser.parse_args())
    print(json.dumps({"inputs": inputs, "kv_bytes": kv_bytes(**inputs), "kind": "analytical"}, indent=2))


if __name__ == "__main__":
    main()
