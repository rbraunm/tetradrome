# SPDX-License-Identifier: Apache-2.0

"""What follows from integral homology ``{(h, q): (free rank, torsion orders)}``."""
from __future__ import annotations


def over_q(groups: dict) -> dict:
    return {key: free for key, (free, _) in groups.items() if free}


def over_f2(groups: dict) -> dict:
    """By universal coefficients: Z/2^k gives a class at its degree and one below."""
    ranks: dict = {}
    for (h, q), (free, orders) in groups.items():
        even = sum(1 for order in orders if order % 2 == 0)
        ranks[h, q] = ranks.get((h, q), 0) + free + even
        ranks[h - 1, q] = ranks.get((h - 1, q), 0) + even
    return {key: rank for key, rank in ranks.items() if rank}


def width(groups: dict) -> int:
    """The number of diagonals q - 2 h that carry homology, torsion included."""
    diagonals = {q - 2 * h for h, q in groups}
    return (max(diagonals) - min(diagonals)) // 2 + 1
