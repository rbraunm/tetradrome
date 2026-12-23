# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The Jones polynomial, from the Kauffman bracket."""
from __future__ import annotations

from fractions import Fraction

from ..diagrams import OrientedDiagram
from ..diagrams.model import PDCode
from ..engines import cube, skein

# Laurent polynomials in A as {exponent: coefficient}, zero coefficients dropped.
_ALaurent = dict[int, int]
_DELTA: _ALaurent = {2: -1, -2: -1}  # -A^2 - A^-2


def _add(p: _ALaurent, q: _ALaurent) -> _ALaurent:
    r = dict(p)
    for e, c in q.items():
        r[e] = r.get(e, 0) + c
        if r[e] == 0:
            del r[e]
    return r


def _mul(p: _ALaurent, q: _ALaurent) -> _ALaurent:
    r: _ALaurent = {}
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            r[e1 + e2] = r.get(e1 + e2, 0) + c1 * c2
    return {e: c for e, c in r.items() if c}


def _pow(p: _ALaurent, k: int) -> _ALaurent:
    if k < 0:
        raise ValueError(
            f"_pow: negative exponent {k}; this helper only computes k >= 0 powers by "
            "repeated multiplication, and a negative power of a non-monomial Laurent "
            "polynomial is not a Laurent polynomial. The crossingless unknot "
            "(circle_count 0) is handled in jones_polynomial, not here."
        )
    r: _ALaurent = {0: 1}
    for _ in range(k):
        r = _mul(r, p)
    return r


def kauffman_bracket(pd: PDCode) -> _ALaurent:
    """The Kauffman bracket as a Laurent polynomial in A."""
    if not pd:
        raise ValueError(
            "kauffman_bracket: empty diagram. The crossingless unknot has no arcs, so "
            "its one state has 0 circles and delta^(circles-1) = delta^-1 is undefined "
            "in this representation. The unknot is handled in jones_polynomial."
        )
    n = len(pd)
    total: _ALaurent = {}
    for state in cube.states(n):
        circles = cube.circle_count(pd, state)
        b = sum(state)
        sigma = (n - b) - b
        total = _add(total, _mul({sigma: 1}, _pow(_DELTA, circles - 1)))
    return total


def canonical_laurent(low: int, coeffs) -> tuple[int, tuple[int, ...]]:
    """Strip leading/trailing zeros from `coeffs` (ascending from t^low), adjusting `low`."""
    c = [int(x) for x in coeffs]
    i = 0
    while i < len(c) and c[i] == 0:
        i += 1
        low += 1
    j = len(c)
    while j > i and c[j - 1] == 0:
        j -= 1
    return (low, tuple(c[i:j]))


def _from_bracket(bracket: _ALaurent, w: int) -> tuple[int, tuple[int, ...]]:
    """(low_exponent, coeffs) in t, from the bracket of a diagram of writhe w."""
    sign = -1 if w % 2 else 1
    f: _ALaurent = {}
    for a_exp, coeff in bracket.items():
        e = a_exp - 3 * w
        f[e] = f.get(e, 0) + sign * coeff

    # A = t^(-1/4). A knot's exponents are multiples of 4 (integer powers of t); an even-component
    # link's are even but not all multiples of 4 (half-integer powers). An odd one is neither.
    by_t: dict[Fraction, int] = {}
    for a_exp, coeff in f.items():
        if a_exp % 2 != 0:
            raise ArithmeticError(
                f"Jones exponent {a_exp} is odd; the input is neither a knot nor a link."
            )
        t_exp = Fraction(-a_exp, 4)
        by_t[t_exp] = by_t.get(t_exp, 0) + coeff

    by_t = {e: c for e, c in by_t.items() if c}
    if not by_t:
        raise RuntimeError(
            "Jones polynomial came out identically zero, which is impossible for a "
            "knot or link -- this indicates a bug in the Kauffman bracket or the substitution."
        )
    low, high = min(by_t), max(by_t)
    span = high - low   # the powers of t step by one, so this is a nonnegative integer
    if span.denominator != 1:
        raise RuntimeError(f"Jones terms are not spaced by whole powers of t (span {span}).")
    coeffs = [by_t.get(low + i, 0) for i in range(int(span) + 1)]
    # Integer powers (a knot) report an int exponent; half-integer powers (a link) a Fraction.
    return canonical_laurent(int(low) if low.denominator == 1 else low, coeffs)


def jones_by_scan(morse) -> tuple[int, tuple[int, ...]]:
    """Jones polynomial from the bracket of a Morse presentation."""
    positive, negative = morse.crossing_signs()
    bracket = {a: c for (a, _), c in skein.evaluate(skein.BRACKET, morse).items()}
    return _from_bracket(bracket, positive - negative)


def jones_polynomial(pd: PDCode) -> tuple[int, tuple[int, ...]]:
    """Jones polynomial of the knot or link given by `pd`, over the resolution cube.

    An even-component link's Jones polynomial has half-integer powers of t, reported with a
    ``Fraction`` lowest exponent; a knot's and an odd-component link's stay integer powers.
    """
    # The unknot's PD is empty, which the cube cannot express.
    if not pd:
        return (0, (1,))

    # A link's PD does not meet the knot labelling convention, so it is oriented by its components.
    try:
        writhe = OrientedDiagram.from_pd(pd).writhe
    except ValueError:
        writhe = OrientedDiagram.from_link(pd).writhe
    return _from_bracket(kauffman_bracket(pd), writhe)
