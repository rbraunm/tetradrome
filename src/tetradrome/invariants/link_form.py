# SPDX-License-Identifier: Apache-2.0

"""Classical invariants of a link from the Seifert matrix of a braid closure.

A link's Seifert surface from a braid gives a Seifert matrix the same way a knot's does, but its
``V - V^T`` is not unimodular, so the knot's nonsingular reduction does not apply. The determinant,
signature and the one-variable Alexander polynomial are read from the full form; the nullity of
``V + V^T`` is the link's nullity.
"""
from __future__ import annotations

from ..algebra import integer_matrices
from ..algebra.integer_matrices import Matrix
from ..diagrams.braid_closure import braid_permutation
from .seifert import alexander_polynomial as _alexander_of_matrix
from .seifert import seifert_matrix_from_braid


def components(braid) -> int:
    """How many components the closure of ``braid`` has: the cycles of its permutation."""
    permutation = braid_permutation(braid)
    seen: set = set()
    count = 0
    for start in range(len(permutation)):
        if start in seen:
            continue
        count += 1
        point = start
        while point not in seen:
            seen.add(point)
            point = permutation[point]
    return count


def seifert_form(braid) -> Matrix:
    return seifert_matrix_from_braid(braid)


def _symmetrized(v: Matrix) -> Matrix:
    return [[x + y for x, y in zip(row, column)]
            for row, column in zip(v, integer_matrices.transpose(v))]


def determinant(braid) -> int:
    """``|det(V + V^T)|``; zero exactly when the symmetrized form is singular."""
    v = seifert_form(braid)
    return abs(integer_matrices.determinant(_symmetrized(v))) if v else 0


def signature(braid) -> int:
    v = seifert_form(braid)
    return integer_matrices.signature(_symmetrized(v)) if v else 0


def nullity(braid) -> int:
    """The nullity of ``V + V^T``, one less than the components for a trivial link."""
    v = seifert_form(braid)
    if not v:
        return 0
    symmetric = _symmetrized(v)
    return len(symmetric) - _rank(symmetric)


def alexander_polynomial(braid) -> tuple[int, ...]:
    """The one-variable Alexander polynomial of the oriented link, canonically normalized."""
    return _alexander_of_matrix(seifert_form(braid))


def _rank(matrix: Matrix) -> int:
    from fractions import Fraction

    rows = [[Fraction(x) for x in row] for row in matrix]
    size = len(rows)
    rank = 0
    for column in range(size):
        pivot = next((r for r in range(rank, size) if rows[r][column]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for r in range(size):
            if r != rank and rows[r][column]:
                factor = rows[r][column] / rows[rank][column]
                rows[r] = [x - factor * y for x, y in zip(rows[r], rows[rank])]
        rank += 1
    return rank
