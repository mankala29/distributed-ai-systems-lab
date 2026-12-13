"""Chained token-block identity. These are lab keys, not vLLM's hashes.

Each block's hash includes its parent's, so one changed token changes that block
and every later one. Like a lineage hash, not a per-partition checksum.
"""

import hashlib
from dataclasses import dataclass
from typing import List, Sequence


def _field(value) -> bytes:
    """Length prefix keeps ("ab", "c") distinct from ("a", "bc")."""
    data = str(value).encode()
    return len(data).to_bytes(8, "little") + data


@dataclass(frozen=True)
class Namespace:
    """Everything that must match before two caches are comparable."""

    model_id: str
    model_revision: str
    template_revision: str

    def root(self) -> bytes:
        parts = (self.model_id, self.model_revision, self.template_revision)
        return hashlib.sha256(b"".join(map(_field, parts))).digest()


def block_hashes(namespace: Namespace, tokens: Sequence, block_size: int) -> List[bytes]:
    """Hashes of the full blocks only; a partial tail block has no identity."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    parent, hashes = namespace.root(), []
    for start in range(0, len(tokens) - block_size + 1, block_size):
        block = b"".join(map(_field, tokens[start : start + block_size]))
        parent = hashlib.sha256(parent + block).digest()
        hashes.append(parent)
    return hashes


def matching_blocks(a: Sequence[bytes], b: Sequence[bytes]) -> int:
    """Number of leading blocks two chains share."""
    count = 0
    for x, y in zip(a, b):
        if x != y:
            break
        count += 1
    return count
