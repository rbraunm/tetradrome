# SPDX-License-Identifier: Apache-2.0

"""Invariant factors of a matrix over Q[t], and how many are not units of Q[t, 1/t].

A polynomial is a list of ``Fraction`` coefficients, constant first, with no trailing zero.
"""
from __future__ import annotations

from fractions import Fraction

Polynomial = list


def _trim(p: Polynomial) -> Polynomial:
    while p and p[-1] == 0:
        p.pop()
    return p


def _add(p: Polynomial, q: Polynomial) -> Polynomial:
    size = max(len(p), len(q))
    return _trim([(p[i] if i < len(p) else Fraction(0)) + (q[i] if i < len(q) else Fraction(0))
                  for i in range(size)])


def _scale(p: Polynomial, factor, shift: int = 0) -> Polynomial:
    if factor == 0:
        return []
    return _trim([Fraction(0)] * shift + [c * factor for c in p])


def _divmod(p: Polynomial, q: Polynomial) -> tuple[Polynomial, Polynomial]:
    remainder = [Fraction(c) for c in p]
    quotient: Polynomial = []
    while len(remainder) >= len(q) and remainder:
        factor = remainder[-1] / q[-1]
        shift = len(remainder) - len(q)
        quotient = _add(quotient, _scale([Fraction(1)], factor, shift))
        remainder = _add(remainder, _scale(q, -factor, shift))
    return _trim(quotient), _trim(remainder)


def _gcd(p: Polynomial, q: Polynomial) -> Polynomial:
    p, q = _trim([Fraction(c) for c in p]), _trim([Fraction(c) for c in q])
    while q:
        p, q = q, _divmod(p, q)[1]
    return [c / p[-1] for c in p] if p else []


def _is_laurent_unit(p: Polynomial) -> bool:
    """A unit of Q[t, 1/t]: a single nonzero monomial ``c t^k``."""
    return sum(1 for c in p if c) == 1


def invariant_factors(matrix) -> list:
    """The nonzero invariant factors of a matrix over Q[t], each monic, dividing the next."""
    rows = [[_trim([Fraction(x) for x in entry]) for entry in row] for row in matrix]
    height = len(rows)
    width = len(rows[0]) if rows else 0
    factors: list = []
    top = 0
    for _ in range(min(height, width)):
        pivot = _find_pivot(rows, top, width)
        if pivot is None:
            break
        _move_to(rows, top, pivot)
        while True:
            _reduce_column(rows, top, width)
            if any(rows[r][top] for r in range(top + 1, height)):
                continue
            _reduce_row(rows, top, height)
            if not any(rows[top][c] for c in range(top + 1, width)):
                break
        remainder_dirty = _clear_divisibility(rows, top, height, width)
        if remainder_dirty:
            continue
        factors.append([c / rows[top][top][-1] for c in rows[top][top]])
        top += 1
    return factors


def _find_pivot(rows, top, width):
    best = None
    for r in range(top, len(rows)):
        for c in range(top, width):
            if rows[r][c] and (best is None or len(rows[r][c]) < best[0]):
                best = (len(rows[r][c]), r, c)
    return best[1:] if best else None


def _move_to(rows, top, pivot):
    r, c = pivot
    rows[top], rows[r] = rows[r], rows[top]
    for row in rows:
        row[top], row[c] = row[c], row[top]


def _reduce_column(rows, top, width):
    for r in range(top + 1, len(rows)):
        if rows[r][top]:
            quotient, _ = _divmod(rows[r][top], rows[top][top])
            if quotient:
                rows[r] = [_add(rows[r][c], _scale_poly(rows[top][c], quotient, -1))
                           for c in range(width)]
            if rows[r][top] and len(rows[r][top]) <= len(rows[top][top]):
                rows[top], rows[r] = rows[r], rows[top]


def _reduce_row(rows, top, height):
    width = len(rows[0])
    for c in range(top + 1, width):
        if rows[top][c]:
            quotient, _ = _divmod(rows[top][c], rows[top][top])
            if quotient:
                for r in range(height):
                    rows[r][c] = _add(rows[r][c], _scale_poly(rows[r][top], quotient, -1))
            if rows[top][c] and len(rows[top][c]) < len(rows[top][top]):
                for r in range(height):
                    rows[r][top], rows[r][c] = rows[r][c], rows[r][top]


def _clear_divisibility(rows, top, height, width) -> bool:
    pivot = rows[top][top]
    for r in range(top + 1, height):
        for c in range(top + 1, width):
            if rows[r][c] and _divmod(rows[r][c], pivot)[1]:
                for cc in range(width):
                    rows[top][cc] = _add(rows[top][cc], rows[r][cc])
                return True
    return False


def _scale_poly(p: Polynomial, q: Polynomial, sign: int) -> Polynomial:
    product: Polynomial = []
    for i, a in enumerate(p):
        if a:
            product = _add(product, _scale(q, sign * a, i))
    return product


def laurent_nonunit_count(matrix) -> int:
    """How many invariant factors are not units of Q[t, 1/t] (not single monomials)."""
    return sum(1 for factor in invariant_factors(matrix) if not _is_laurent_unit(factor))
