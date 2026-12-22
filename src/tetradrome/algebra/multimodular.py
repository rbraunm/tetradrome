# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Rank over Q as the largest rank modulo several primes: a probabilistic check, never an answer."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

DEFAULT_PRIMES = (1_000_000_007, 1_000_000_009, 998_244_353)


def _to_fp(x, p: int) -> int:
    """Reduce an int or Fraction into F_p; raises when p divides the denominator."""
    if isinstance(x, int):
        return x % p
    num, den = x.numerator % p, x.denominator % p
    if den == 0:
        raise ValueError(f"prime {p} divides a denominator; choose a different prime.")
    return num * pow(den, p - 2, p) % p


def rank_mod_p(columns: Iterable[Mapping[int, object]], p: int) -> int:
    """Column rank over F_p."""
    pivots: dict[int, dict[int, int]] = {}
    rank = 0
    for col in columns:
        v = {r: m for r, c in col.items() if (m := _to_fp(c, p))}
        while v:
            lead = max(v)
            piv = pivots.get(lead)
            if piv is None:
                pivots[lead] = v
                rank += 1
                break
            factor = v[lead] * pow(piv[lead], p - 2, p) % p
            for r, c in piv.items():
                nv = (v.get(r, 0) - factor * c) % p
                if nv:
                    v[r] = nv
                else:
                    v.pop(r, None)
    return rank


def rational_rank_multimodular(columns, primes: tuple[int, ...] = DEFAULT_PRIMES) -> int:
    """Rank over ℚ as the max of the ranks mod several primes (bad primes only lower it)."""
    cols = list(columns)
    return max(rank_mod_p(cols, p) for p in primes)


def rational_homology_multimodular(cx, primes: tuple[int, ...] = DEFAULT_PRIMES) -> dict[int, int]:
    ranks = {n: rational_rank_multimodular(cx.differential(n), primes) for n in cx.degrees()}
    result: dict[int, int] = {}
    for n in cx.degrees():
        h = cx.dim(n) - ranks.get(n, 0) - ranks.get(n - 1, 0)
        if h < 0:
            raise RuntimeError(f"negative Betti number at degree {n}: not a valid complex.")
        if h:
            result[n] = h
    return result
