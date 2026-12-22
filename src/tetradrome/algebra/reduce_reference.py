# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The reference F2 reducer: every other one must equal it."""
from __future__ import annotations

from array import array
from collections.abc import Sequence

from .complex import GradedComplex


def f2_rank(csc: tuple[array, array]) -> int:
    """Rank over F2 of a CSC matrix ``(indices, indptr)``."""
    indices, indptr = csc
    pivots: dict[int, set[int]] = {}
    rank = 0
    for j in range(len(indptr) - 1):
        v = set(indices[indptr[j]:indptr[j + 1]])
        while v:
            lead = max(v)
            piv = pivots.get(lead)
            if piv is None:
                pivots[lead] = v
                rank += 1
                break
            v ^= piv
    return rank


def f2_kernel(columns: Sequence[frozenset[int]]) -> list[frozenset[int]]:
    """A basis of the kernel, each element the set of column indices that sum to zero."""
    pivots: dict[int, tuple[set[int], set[int]]] = {}
    kernel: list[frozenset[int]] = []
    for i, col in enumerate(columns):
        v = set(col)
        combo = {i}
        while v:
            lead = max(v)
            piv = pivots.get(lead)
            if piv is None:
                pivots[lead] = (v, combo)
                break
            piv_col, piv_combo = piv
            v ^= piv_col
            combo ^= piv_combo
        if not v:
            kernel.append(frozenset(combo))
    return kernel


def f2_kernel_escape(columns: Sequence[frozenset[int]], levels: Sequence[int],
                     image: Sequence[frozenset[int]]) -> tuple[int | None, int]:
    """``(level, image_rank)``: the least level whose kernel is not in the image's span, or None."""
    image_pivots: dict[int, set[int]] = {}
    for col in image:
        v = set(col)
        while v:
            lead = max(v)
            piv = image_pivots.get(lead)
            if piv is None:
                image_pivots[lead] = v
                break
            v ^= piv

    pivots: dict[int, tuple[set[int], set[int]]] = {}
    for i in sorted(range(len(columns)), key=levels.__getitem__):
        v = set(columns[i])
        combo = {i}
        while v:
            lead = max(v)
            piv = pivots.get(lead)
            if piv is None:
                pivots[lead] = (v, combo)
                break
            piv_col, piv_combo = piv
            v ^= piv_col
            combo ^= piv_combo
        if v:
            continue
        while combo:
            piv = image_pivots.get(max(combo))
            if piv is None:
                return levels[i], len(image_pivots)
            combo ^= piv
    return None, len(image_pivots)


def homology(cx: GradedComplex, *, verify: bool = True) -> dict[int, int]:
    """``{degree: dim H^n}`` for the degrees with homology."""
    if verify:
        cx.verify_d_squared()

    rank = {n: f2_rank(cx.differential(n)) for n in cx.degrees()}
    result: dict[int, int] = {}
    for n in cx.degrees():
        h = cx.dim(n) - rank.get(n, 0) - rank.get(n - 1, 0)
        if h < 0:
            # Ranks that exceed the dimension mean d^2 != 0, which verify=False would otherwise hide.
            raise RuntimeError(
                f"negative homology dimension {h} at degree {n}: not a valid complex "
                f"(d^2 != 0?)."
            )
        if h:
            result[n] = h
    return result
