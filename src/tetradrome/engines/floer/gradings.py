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


def alexander(grid, sigma):
    gen = [(i, sigma[i]) for i in range(grid.n)]
    o, x = _marker_points(grid)
    # The collapsed Alexander grading normalizes by n - l (n - 1 for a knot). It is an integer for a
    # knot and an odd-component link, a half-integer for an even-component link.
    twice = _maslov_rel(gen, o) - _maslov_rel(gen, x) - (grid.n - grid.components)
    return twice // 2 if twice % 2 == 0 else Fraction(twice, 2)


def alexander_euler_characteristic(grid) -> dict[int, int]:
    """Graded Euler characteristic ``{Alexander grading: signed generator count}``."""
    poly: dict[int, int] = defaultdict(int)
    for sigma in grid.generators():
        poly[alexander(grid, sigma)] += -1 if maslov(grid, sigma) % 2 else 1
    return {a: c for a, c in poly.items() if c}
