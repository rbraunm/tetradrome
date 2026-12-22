# SPDX-License-Identifier: Apache-2.0

"""First homology of the cyclic branched covers, from a Seifert matrix."""
from __future__ import annotations

from ..algebra.integer_matrices import (
    Matrix,
    hermite,
    identity,
    product,
    smith_diagonal,
    transpose,
)

# The sheets KnotInfo tabulates.
_SHEETS = range(2, 10)


def _power(a: Matrix, exponent: int) -> Matrix:
    result = identity(len(a))
    for _ in range(exponent):
        result = product(result, a)
    return result


def cover_homology(seifert: Matrix, sheets: int) -> tuple[int, ...]:
    """The orders of the cyclic summands, each dividing the next and 0 for an infinite one."""
    if not seifert:
        return ()
    size = len(seifert)
    skew = [[x - y for x, y in zip(row, column)]
            for row, column in zip(seifert, transpose(seifert))]
    form, inverse = hermite(skew)
    if form != identity(size):
        raise ArithmeticError("V - V^T is not unimodular: not a Seifert matrix of a knot.")
    # G^n - (G - 1)^n with G = V (V - V^T)^-1 presents the homology (Seifert).
    g = product(seifert, inverse)
    less = [[x - int(i == j) for j, x in enumerate(row)] for i, row in enumerate(g)]
    relations = [[x - y for x, y in zip(row, other)]
                 for row, other in zip(_power(g, sheets), _power(less, sheets))]
    factors = smith_diagonal(relations)
    return tuple(f for f in factors if f != 1) + (0,) * (size - len(factors))


def torsion_numbers(seifert: Matrix) -> dict[int, tuple[int, ...]]:
    """``{sheets: orders of the summands}`` for the covers of 2 to 9 sheets."""
    return {sheets: cover_homology(seifert, sheets) for sheets in _SHEETS}
