# SPDX-License-Identifier: Apache-2.0

"""A grid diagram for any knot, built from its crossing diagram."""
from __future__ import annotations

from dataclasses import dataclass

from ...diagrams.leveling import sweep
from ...diagrams.model import PDCode
from ...diagrams.reduction import reduced
from .grid import GridDiagram


@dataclass(frozen=True)
class Drawing:
    """A knot drawn with horizontal and vertical segments."""

    columns: tuple
    spans: dict
    horizontals: tuple


def _passes_over(positions) -> bool:
    # Positions 1 and 3 of a PD crossing are its overstrand.
    return {position % 4 for position in positions} == {1, 3}


def drawing(pd: PDCode) -> Drawing:
    """The drawing of a reduced diagram with three or more crossings, swept up its leveling."""
    columns: list = []
    spans: dict = {}
    horizontals: list = []

    def new_column(bottom):
        column = len(spans)
        spans[column] = [bottom, None]
        return column

    # Crossing 0's arcs leave upward in positions 0, 3, 2, 1. The cup on 3 and 1 lies lowest; the cup on 0
    # and 2 crosses the column of 3.
    up = [new_column(1), new_column(0), new_column(1), new_column(0)]
    columns.extend(up)
    horizontals.append((up[1], up[3], None, False))
    horizontals.append((up[0], up[2], up[1], _passes_over((0, 2))))
    line = list(up)  # left to right

    for _, i, s, p in sweep(pd):
        height = len(horizontals)
        block = line[i:i + p]
        if p == 4:
            # The last crossing: a cap on positions s and s+2 across the column of s+1, and
            # above it a cap on s+1 and s+3.
            spans[block[0]][1] = spans[block[2]][1] = height
            spans[block[1]][1] = spans[block[3]][1] = height + 1
            horizontals.append((block[0], block[2], block[1], _passes_over((s, s + 2))))
            horizontals.append((block[1], block[3], None, False))
            line = []
        elif p == 1:
            # A cup on positions s+3 and s+1 across the strand from s straight up to s+2.
            left, right = new_column(height), new_column(height)
            columns.insert(columns.index(block[0]), left)
            columns.insert(columns.index(block[0]) + 1, right)
            horizontals.append((left, right, block[0], _passes_over((s + 1, s + 3))))
            line[i:i + 1] = [left, block[0], right]
        elif p == 2:
            # The strand from s goes straight up to s+2; the one from s+1 turns left across it
            # to a new column for s+3.
            left = new_column(height)
            columns.insert(columns.index(block[0]), left)
            spans[block[1]][1] = height
            horizontals.append((left, block[1], block[0], _passes_over((s + 1, s + 3))))
            line[i:i + 2] = [left, block[0]]
        else:
            # A cap on positions s and s+2 across the strand from s+1 straight up to s+3.
            spans[block[0]][1] = spans[block[2]][1] = height
            horizontals.append((block[0], block[2], block[1], _passes_over((s, s + 2))))
            line[i:i + 3] = [block[1]]
    return Drawing(tuple(columns), {column: tuple(span) for column, span in spans.items()},
                   tuple(horizontals))


def _grid(rows: list) -> GridDiagram:
    """Trace the knot through rows of column pairs; the marker a row is entered at is O."""
    size = len(rows)
    rows_of_column: dict = {}
    for row, pair in enumerate(rows):
        for column in pair:
            rows_of_column.setdefault(column, []).append(row)
    o_markers, x_markers = [None] * size, [None] * size
    # Trace each closed curve; a knot is one, a link several. Start each component at an unfilled row.
    for start in range(size):
        if o_markers[start] is not None:
            continue
        row, entered = start, rows[start][0]
        while o_markers[row] is None:
            left = rows[row][1] if rows[row][0] == entered else rows[row][0]
            o_markers[row], x_markers[row] = entered, left
            a, b = rows_of_column[left]
            row, entered = (b if a == row else a), left
    return GridDiagram(o_markers, x_markers)


def built(diagram: PDCode) -> GridDiagram:
    """The grid of size c + 2 of a reduced diagram."""
    if not diagram:
        return GridDiagram([0, 1], [1, 0])
    drawn = drawing(diagram)
    rank = {column: x for x, column in enumerate(drawn.columns)}
    behind = [segment for segment in drawn.horizontals if not segment[3]]
    in_front = [segment for segment in reversed(drawn.horizontals) if segment[3]]
    return _grid([(rank[segment[0]], rank[segment[1]]) for segment in behind + in_front])


def grid_from_pd(pd: PDCode) -> GridDiagram:
    """A grid of the knot, at most two larger than its reduced crossing count."""
    return built(reduced(pd))
