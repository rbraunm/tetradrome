# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The reference reducer over Q, in exact fractions."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction

from .rational_complex import RationalComplex


def rational_rank(columns: Sequence[Mapping[int, object]]) -> int:
    """Rank over Q of a rational matrix given column-wise as {row: coeff} maps."""
    pivots: dict[int, dict[int, Fraction]] = {}
    rank = 0
    for col in columns:
        v = {int(r): Fraction(c) for r, c in col.items() if c != 0}
        while v:
            lead = max(v)
            piv = pivots.get(lead)
            if piv is None:
                inv = Fraction(1) / v[lead]
                pivots[lead] = {r: c * inv for r, c in v.items()}
                rank += 1
                break
            factor = v[lead]
            for r, c in piv.items():
                nv = v.get(r, Fraction(0)) - factor * c
                if nv == 0:
                    v.pop(r, None)
                else:
                    v[r] = nv
    return rank


def rational_homology(cx: RationalComplex, *, verify: bool = True) -> dict[int, int]:
    """Q homology of `cx`, as {degree: dim H^n} for every degree with non-zero homology."""
    if verify:
        cx.verify_d_squared()

    rank = {n: rational_rank(cx.differential(n)) for n in cx.degrees()}
    result: dict[int, int] = {}
    for n in cx.degrees():
        h = cx.dim(n) - rank.get(n, 0) - rank.get(n - 1, 0)
        if h < 0:
            raise RuntimeError(
                f"negative homology dimension {h} at degree {n}: not a valid complex "
                f"(d^2 != 0?)."
            )
        if h:
            result[n] = h
    return result
