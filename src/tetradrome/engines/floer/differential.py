# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The grid differentials: empty rectangles between grid states."""
from __future__ import annotations

from collections import defaultdict


def _empty_rectangles(grid, x, avoid):
    """The targets of the empty rectangles out of ``x`` that avoid the (row, column) cells."""
    n = grid.n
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
            if any(mr in cell_rows and mc in cell_cols for mr, mc in avoid):
                continue
            y = list(x)
            y[i], y[j] = x[j], ci
            yield tuple(y)


def _reduce_mod_2(targets):
    counts: dict = defaultdict(int)
    for y in targets:
        counts[y] += 1
    return {y: 1 for y, count in counts.items() if count % 2}


def differential(grid, sigma) -> dict:
    """``{target: 1}`` over F2: empty rectangles avoiding every marker."""
    return _reduce_mod_2(_empty_rectangles(grid, list(sigma), grid.marker_cells))


def filtered_differential(grid, sigma) -> dict:
    """``{target: 1}`` over F2: empty rectangles avoiding the O markers only."""
    return _reduce_mod_2(_empty_rectangles(grid, list(sigma), grid.o_cells))
