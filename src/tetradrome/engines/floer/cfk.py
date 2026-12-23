# SPDX-License-Identifier: Apache-2.0

"""The full knot Floer complex CFK(K) over F2[U, V] from a grid.

Every empty rectangle from x to y contributes ``U^(O markers inside) V^(X markers inside)``. Between
two points of a grid state only genuine rectangles appear, never a thin annulus, so no U V curvature
arises and d^2 = 0 over F2[U, V]. U has (Maslov, Alexander) = (-2, -1) and V = (-2, +1), so d drops
Maslov by one and preserves Alexander. Setting V = 0 leaves the minus complex (the X-avoiding
rectangles); setting U = V = 0 leaves the fully blocked HFK-hat differential.
"""
from __future__ import annotations

from collections import defaultdict

from .gradings import alexander, maslov
from .tmodified import _rectangle_weights


def full_differential(grid, x) -> dict:
    """``{target: set of (U exponent, V exponent)}``: every empty rectangle out of ``x``, weighted
    by ``U^(O inside) V^(X inside)`` and summed mod two per exponent pair."""
    row: dict = defaultdict(lambda: defaultdict(int))
    for y, x_in, o_in in _rectangle_weights(grid, x):
        row[y][(o_in, x_in)] += 1
    return {y: {exponents for exponents, count in powers.items() if count % 2}
            for y, powers in row.items() if any(count % 2 for count in powers.values())}


class FullComplex:
    """CFK(K) over F2[U, V]: grid states graded (Maslov, Alexander), with the U, V weighted
    differential. The minus complex is its V = 0 slice; HFK-hat its U = V = 0 slice."""

    def __init__(self, grid):
        self.grid = grid
        self.states = list(grid.generators())
        self.maslov = {x: maslov(grid, x) for x in self.states}
        self.alexander = {x: alexander(grid, x) for x in self.states}
        self.differential = {x: full_differential(grid, x) for x in self.states}

    def d_squared_is_zero(self) -> bool:
        """Whether the differential squares to zero over F2[U, V] (no thin-annulus curvature)."""
        for x in self.states:
            total: dict = defaultdict(lambda: defaultdict(int))
            for y, y_exponents in self.differential[x].items():
                for z, z_exponents in self.differential[y].items():
                    for a_u, a_v in y_exponents:
                        for b_u, b_v in z_exponents:
                            total[z][(a_u + b_u, a_v + b_v)] += 1
            if any(count % 2 for powers in total.values() for count in powers.values()):
                return False
        return True

    def hat_differential(self) -> dict:
        """``{x: {y}}``: the U = V = 0 slice, the arrows whose rectangles hold no marker -- the
        fully blocked HFK-hat differential."""
        return {x: {y for y, exponents in row.items() if (0, 0) in exponents}
                for x, row in self.differential.items()}

    def minus_arrows(self) -> dict:
        """``{x: {y: set of U exponents}}``: the V = 0 slice, the X-avoiding rectangles -- the minus
        complex's differential."""
        return {x: {y: {u for u, v in exponents if v == 0}
                    for y, exponents in row.items() if any(v == 0 for _, v in exponents)}
                for x, row in self.differential.items()}
