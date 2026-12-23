# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Maslov and Alexander gradings of grid generators."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction


def _sw(a, b) -> int:
    """Number of pairs (p in a, q in b) with p strictly south-west of q."""
    return sum(1 for px, py in a for qx, qy in b if px < qx and py < qy)


def _marker_points(grid):
    gen_o = [(i + 0.5, grid.O[i] + 0.5) for i in range(grid.n)]
    gen_x = [(i + 0.5, grid.X[i] + 0.5) for i in range(grid.n)]
    return gen_o, gen_x


def _maslov_rel(gen, markers) -> int:
    return _sw(gen, gen) - _sw(gen, markers) - _sw(markers, gen) + _sw(markers, markers) + 1


def maslov(grid, sigma) -> int:
    gen = [(i, sigma[i]) for i in range(grid.n)]
    o, _ = _marker_points(grid)
    return _maslov_rel(gen, o)


def real_alexander(twice: int):
    """The Alexander grading from twice its value: an integer, or a half-integer as a ``Fraction``.

    It is an integer for a knot and an odd-component link, a half-integer for an even-component
    link, so the compiled gradings carry the doubled value and halve it here.
    """
    return twice // 2 if twice % 2 == 0 else Fraction(twice, 2)


def alexander(grid, sigma):
    gen = [(i, sigma[i]) for i in range(grid.n)]
    o, x = _marker_points(grid)
    # The collapsed Alexander grading normalizes by n - l (n - 1 for a knot).
    twice = _maslov_rel(gen, o) - _maslov_rel(gen, x) - (grid.n - grid.components)
    return real_alexander(twice)


def _row_components(grid) -> tuple[dict, int]:
    """Each row's link component (0-based) and the number of components. A row's O leads along the
    knot to its X, whose column's O is the next row."""
    row_of_o = {grid.O[r]: r for r in range(grid.n)}
    component: dict = {}
    count = 0
    for start in range(grid.n):
        if start in component:
            continue
        row = start
        while row not in component:
            component[row] = count
            row = row_of_o[grid.X[row]]
        count += 1
    return component, count


def alexander_multi(grid, sigma) -> tuple:
    """The Alexander multi-grading ``(A_1, ..., A_l)``, one per component (MOST, math/0610559).

    ``A_i(x) = J(x - (X + O) / 2, X_i - O_i) - (n_i - 1) / 2`` with the symmetric south-west pairing
    ``J(P, Q) = (sw(P, Q) + sw(Q, P)) / 2``, component ``i``'s markers ``X_i, O_i`` and their count
    ``n_i``. The entries sum to the collapsed Alexander grading.
    """
    component, count = _row_components(grid)
    gen = [(i, sigma[i]) for i in range(grid.n)]
    o, x = _marker_points(grid)

    def pairing(first, second):
        return Fraction(_sw(first, second) + _sw(second, first), 2)

    out = []
    for i in range(count):
        o_i = [o[r] for r in range(grid.n) if component[r] == i]
        x_i = [x[r] for r in range(grid.n) if component[r] == i]
        value = (pairing(gen, x_i) - pairing(gen, o_i)
                 - (pairing(x, x_i) - pairing(x, o_i) + pairing(o, x_i) - pairing(o, o_i)) / 2
                 - Fraction(len(o_i) - 1, 2))
        out.append(value.numerator if value.denominator == 1 else value)
    return tuple(out)


def alexander_euler_characteristic(grid) -> dict[int, int]:
    """Graded Euler characteristic ``{Alexander grading: signed generator count}``."""
    poly: dict[int, int] = defaultdict(int)
    for sigma in grid.generators():
        poly[alexander(grid, sigma)] += -1 if maslov(grid, sigma) % 2 else 1
    return {a: c for a, c in poly.items() if c}
