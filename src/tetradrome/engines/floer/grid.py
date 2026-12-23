# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Grid diagrams for combinatorial knot Floer homology."""
from __future__ import annotations

import itertools
from collections import defaultdict
from functools import cached_property

from ...errors import TetradromeError


class GridDiagram:
    """An n x n grid given by its O and X markers (``O[row]`` / ``X[row]`` = column)."""

    def __init__(self, o_markers, x_markers):
        n = len(o_markers)
        if len(x_markers) != n:
            raise TetradromeError("O and X marker counts differ.")
        if sorted(o_markers) != list(range(n)) or sorted(x_markers) != list(range(n)):
            raise TetradromeError("O and X must each place one marker per column (a permutation).")
        if any(o_markers[i] == x_markers[i] for i in range(n)):
            raise TetradromeError("O and X share a cell in some row.")
        self.n = n
        self.O = list(o_markers)
        self.X = list(x_markers)

    @classmethod
    def from_markers(cls, markers) -> "GridDiagram":
        """From KnotInfo's 2n [row, column] markers, 1-based."""
        if len(markers) % 2:
            raise TetradromeError("grid has an odd number of markers.")
        n = len(markers) // 2
        pts = [(r - 1, c - 1) for r, c in markers]
        by_row: dict[int, list[int]] = defaultdict(list)
        by_col: dict[int, list[int]] = defaultdict(list)
        for i, (r, c) in enumerate(pts):
            by_row[r].append(i)
            by_col[c].append(i)
        if any(len(v) != 2 for v in by_row.values()) or any(len(v) != 2 for v in by_col.values()):
            raise TetradromeError("each row and column must hold exactly two markers.")

        def partner(groups, i, key):
            a, b = groups[key]
            return b if a == i else a

        # Two-colour the markers O/X around each cycle; a knot is one cycle, a link several.
        color: dict[int, int] = {}
        for start in range(2 * n):
            if start in color:
                continue
            color[start] = 0
            cur, use_row = start, True
            while True:
                nxt = (partner(by_row, cur, pts[cur][0]) if use_row
                       else partner(by_col, cur, pts[cur][1]))
                if nxt in color:
                    break
                color[nxt] = 1 - color[cur]
                cur, use_row = nxt, not use_row
        o = [0] * n
        x = [0] * n
        for i, (r, c) in enumerate(pts):
            (o if color[i] == 0 else x)[r] = c
        # KnotInfo does not label O and X; reversing the rows restores its chirality after 2-colouring.
        return cls(o[::-1], x[::-1])

    @classmethod
    def from_knotinfo(cls, name: str) -> "GridDiagram":
        from ...backends import knotinfo_backend as ki

        return cls.from_markers(ki.grid_notation(name))

    @cached_property
    def marker_cells(self) -> frozenset:
        """The 2n cells holding a marker (O or X), as (row, column) pairs."""
        return frozenset(
            [(r, self.O[r]) for r in range(self.n)] + [(r, self.X[r]) for r in range(self.n)]
        )

    @cached_property
    def o_cells(self) -> frozenset:
        """The n cells holding an O marker, as (row, column) pairs."""
        return frozenset((r, self.O[r]) for r in range(self.n))

    @cached_property
    def components(self) -> int:
        """How many link components the grid draws (1 for a knot).

        Follow each row from its O to its X, then up its X column to that column's O, and count the
        closed loops this traces."""
        row_of_o = {self.O[r]: r for r in range(self.n)}
        seen: set[int] = set()
        loops = 0
        for start in range(self.n):
            if start in seen:
                continue
            loops += 1
            r = start
            while r not in seen:
                seen.add(r)
                r = row_of_o[self.X[r]]
        return loops

    def generators(self):
        """Permutations sigma, each with a point at (row i, column sigma[i])."""
        return itertools.permutations(range(self.n))

    def __repr__(self) -> str:
        return f"GridDiagram(n={self.n}, O={self.O}, X={self.X})"


def staircase_grid(n: int) -> GridDiagram:
    """A valid n x n grid (O on the diagonal, X one step right) -- the unknot on an n-grid."""
    if n < 2:
        raise ValueError("grid size must be at least 2.")
    return GridDiagram(list(range(n)), [(i + 1) % n for i in range(n)])
