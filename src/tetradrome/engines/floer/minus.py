# SPDX-License-Identifier: Apache-2.0

"""The grid minus complex CFK^-(K) over F2[U] (Manolescu-Ozsvath-Sarkar-Thurston).

A grid state generates a free F2[U] module; the differential counts every empty rectangle from x to
y that avoids the X markers, weighted by U^(number of O markers inside). U drops the Maslov grading
by two and the Alexander grading by one, so the differential lowers Maslov by one and preserves
Alexander. Setting U = 0 leaves the rectangles that avoid every marker -- the fully blocked
differential of HFK-hat -- which is how the construction is checked.
"""
from __future__ import annotations

from collections import defaultdict

from .gradings import alexander, maslov
from .tmodified import _rectangle_weights, _reduce_over_u


def minus_differential(grid, x) -> dict:
    """``{target: set of U exponents}`` over F2[U]: empty rectangles out of ``x`` that avoid the X
    markers, each weighted by ``U^(O markers inside)`` and summed mod two per exponent."""
    row: dict = defaultdict(lambda: defaultdict(int))
    for y, x_in, o_in in _rectangle_weights(grid, x):
        if x_in == 0:
            row[y][o_in] += 1
    return {y: {exponent for exponent, count in powers.items() if count % 2}
            for y, powers in row.items() if any(count % 2 for count in powers.values())}


class MinusComplex:
    """CFK^-(K) from a grid: states graded (Maslov, Alexander), with the U-weighted differential."""

    def __init__(self, grid):
        self.grid = grid
        self.states = list(grid.generators())
        self.maslov = {x: maslov(grid, x) for x in self.states}
        self.alexander = {x: alexander(grid, x) for x in self.states}
        self.differential = {x: minus_differential(grid, x) for x in self.states}

    def d_squared_is_zero(self) -> bool:
        """Whether the minus differential squares to zero over F2[U]."""
        for x in self.states:
            total: dict = defaultdict(lambda: defaultdict(int))
            for y, y_exponents in self.differential[x].items():
                for z, z_exponents in self.differential[y].items():
                    for a in y_exponents:
                        for b in z_exponents:
                            total[z][a + b] += 1
            if any(count % 2 for powers in total.values() for count in powers.values()):
                return False
        return True

    def blocked_differential(self) -> dict:
        """The U = 0 part ``{x: {y}}``: the arrows whose rectangles hold no O marker, which are the
        rectangles avoiding every marker -- the fully blocked HFK-hat differential."""
        return {x: {y for y, exponents in row.items() if 0 in exponents}
                for x, row in self.differential.items()}

    def reduced(self):
        """A minimal model over F2[U]: ``(maslov, alexander, arrows)`` with every surviving arrow
        carrying only positive U powers, got by cancelling the U^0 arrows (the cancellation lemma).

        ``arrows[x] = {y: set of exponents >= 1}``; cancellation preserves the chain homotopy type,
        so the result still presents CFK^-(K)."""
        grading = {x: (self.maslov[x], self.alexander[x]) for x in self.states}
        survivors, arrows = _reduce_over_u(self.states, grading, self.differential)
        return ({x: survivors[x][0] for x in survivors},
                {x: survivors[x][1] for x in survivors}, arrows)
