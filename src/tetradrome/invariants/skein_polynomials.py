# SPDX-License-Identifier: Apache-2.0

"""HOMFLY, Kauffman and Q polynomials, in KnotInfo's variables."""
from __future__ import annotations

from ..engines import skein
from .jones import canonical_laurent


def _writhe(morse) -> int:
    positive, negative = morse.crossing_signs()
    return positive - negative


def homfly_polynomial(morse) -> dict:
    """``{(v exponent, z exponent): coefficient}``, where P(+) / v - v P(-) = z P(0)."""
    w = _writhe(morse)
    return dict(sorted(((w - a, z), c)
                       for (a, z), c in skein.evaluate(skein.HOMFLY, morse).items()))


def kauffman_polynomial(morse) -> dict:
    """``{(a exponent, z exponent): coefficient}`` of Kauffman's F."""
    w = _writhe(morse)
    return dict(sorted(((a - w, z), c)
                       for (a, z), c in skein.evaluate(skein.KAUFFMAN, morse).items()))


def q_from_kauffman(kauffman: dict) -> tuple[int, tuple[int, ...]]:
    """Q(x) = F(1, x), as (low_exponent, coeffs)."""
    low, high = min(z for _, z in kauffman), max(z for _, z in kauffman)
    return canonical_laurent(low, [sum(c for (_, z), c in kauffman.items() if z == power)
                                   for power in range(low, high + 1)])
