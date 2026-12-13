"""Deterministic prefix properties of token sequences (not observed cache hits)."""

from typing import Sequence


def common_prefix_len(a: Sequence, b: Sequence) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def block_aligned(tokens: int, block_size: int) -> int:
    """Round down to whole cache blocks."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    return tokens // block_size * block_size
