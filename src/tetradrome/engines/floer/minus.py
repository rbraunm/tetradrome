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


def _x_avoiding_rectangles(grid, x):
    """For each empty rectangle out of ``x`` that avoids the X markers: ``(target, frozenset of the
    rows whose O marker lies inside)``. An O marker sits in row ``k`` at column ``grid.O[k]``."""
    n = grid.n
    x_cells = {(r, grid.X[r]) for r in range(n)}
    for i in range(n):
        ci = x[i]
        for j in range(n):
            if i == j:
                continue
            height = (j - i) % n
            width = (x[j] - ci) % n
            open_rows = {(i + t) % n for t in range(1, height)}
            open_cols = {(ci + t) % n for t in range(1, width)}
            if any(x[k] in open_cols for k in open_rows):
                continue
            cell_rows = {(i + t) % n for t in range(height)}
            cell_cols = {(ci + t) % n for t in range(width)}
            if any(mr in cell_rows and mc in cell_cols for mr, mc in x_cells):
                continue
            y = list(x)
            y[i], y[j] = x[j], ci
            inside = frozenset(k for k in range(n) if k in cell_rows and grid.O[k] in cell_cols)
            yield tuple(y), inside


def multivariable_minus_differential(grid, x) -> dict:
    """``{target: set of exponent tuples}`` over F2[U_0, ..., U_{n-1}], one variable per O marker:
    each X-avoiding rectangle is weighted by the product of U_k over the O markers k it contains, and
    like terms are summed mod two. Collapsing every U_k to a single U recovers the minus complex."""
    n = grid.n
    counts: dict = defaultdict(lambda: defaultdict(int))
    for y, inside in _x_avoiding_rectangles(grid, x):
        counts[y][tuple(1 if k in inside else 0 for k in range(n))] += 1
    return {y: {exponents for exponents, count in powers.items() if count % 2}
            for y, powers in counts.items() if any(count % 2 for count in powers.values())}


class MultiVariableMinus:
    """GC^-(G) over F2[U_0, ..., U_{n-1}], one variable per O marker. Keeping the markers apart is
    what lets the extra basepoints be cancelled (the U_i are a regular sequence), recovering the
    honest CFK^-(K) rather than the grid's HFK^- tensor the W^(n-1) junk."""

    def __init__(self, grid):
        self.grid = grid
        self.n = grid.n
        self.states = list(grid.generators())
        self.maslov = {x: maslov(grid, x) for x in self.states}
        self.alexander = {x: alexander(grid, x) for x in self.states}
        self.differential = {x: multivariable_minus_differential(grid, x) for x in self.states}

    def d_squared_is_zero(self) -> bool:
        """Whether the differential squares to zero over F2[U_0, ..., U_{n-1}]."""
        for x in self.states:
            total: dict = defaultdict(lambda: defaultdict(int))
            for y, y_exponents in self.differential[x].items():
                for z, z_exponents in self.differential[y].items():
                    for a in y_exponents:
                        for b in z_exponents:
                            total[z][tuple(ai + bi for ai, bi in zip(a, b))] += 1
            if any(count % 2 for powers in total.values() for count in powers.values()):
                return False
        return True

    def collapsed(self) -> dict:
        """``{x: {y: set of U exponents}}`` with every U_k set to one U -- the single-variable minus
        differential, each exponent tuple summed."""
        out: dict = {}
        for x, row in self.differential.items():
            collapsed: dict = defaultdict(lambda: defaultdict(int))
            for y, exponents in row.items():
                for exponent in exponents:
                    collapsed[y][sum(exponent)] += 1
            out[x] = {y: {total for total, count in powers.items() if count % 2}
                      for y, powers in collapsed.items() if any(count % 2 for count in powers.values())}
        return out
