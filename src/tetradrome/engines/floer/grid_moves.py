# SPDX-License-Identifier: Apache-2.0

"""Grid moves that keep the knot, and a search that uses them to make a grid smaller."""
from __future__ import annotations

from collections import deque

from .grid import GridDiagram

Markers = tuple  # (O, X): O[row] and X[row] are the columns of the row's two markers


def _transposed(markers: Markers) -> Markers:
    o_markers, x_markers = markers
    size = len(o_markers)
    o_rows, x_rows = [0] * size, [0] * size
    for row in range(size):
        o_rows[o_markers[row]] = row
        x_rows[x_markers[row]] = row
    return tuple(o_rows), tuple(x_rows)


def _row_destabilized(markers: Markers) -> Markers | None:
    o_markers, x_markers = markers
    size = len(o_markers)
    if size <= 2:
        return None
    for row in range(size):
        gap = (x_markers[row] - o_markers[row]) % size
        if gap == 1:
            left = o_markers[row]
        elif gap == size - 1:
            left = x_markers[row]
        else:
            continue

        def merged(column):
            shifted = (column - left) % size
            return 0 if shifted <= 1 else shifted - 1

        return (tuple(merged(o_markers[r]) for r in range(size) if r != row),
                tuple(merged(x_markers[r]) for r in range(size) if r != row))
    return None


def destabilized(markers: Markers) -> Markers | None:
    """The grid one smaller by a destabilization, or None when no row or column allows one."""
    smaller = _row_destabilized(markers)
    if smaller is not None:
        return smaller
    smaller = _row_destabilized(_transposed(markers))
    return None if smaller is None else _transposed(smaller)


def _separate(first: tuple, second: tuple, size: int) -> bool:
    """Whether exactly one point of ``second`` lies between the points of ``first``."""
    start, length = first[0], (first[1] - first[0]) % size

    def inside(point):
        return 0 < (point - start) % size < length

    return inside(second[0]) != inside(second[1])


def _row_commutations(markers: Markers):
    o_markers, x_markers = markers
    size = len(o_markers)
    for row in range(size):
        below = (row + 1) % size
        first = (o_markers[row], x_markers[row])
        second = (o_markers[below], x_markers[below])
        if len(set(first + second)) < 4 or _separate(first, second, size):
            continue
        o_swapped, x_swapped = list(o_markers), list(x_markers)
        o_swapped[row], o_swapped[below] = o_swapped[below], o_swapped[row]
        x_swapped[row], x_swapped[below] = x_swapped[below], x_swapped[row]
        yield tuple(o_swapped), tuple(x_swapped)


def commutations(markers: Markers):
    """Every grid one commutation away."""
    yield from _row_commutations(markers)
    for swapped in _row_commutations(_transposed(markers)):
        yield _transposed(swapped)


def _destabilizable_within(markers: Markers, depth: int) -> Markers | None:
    """A grid at most ``depth`` commutations away that allows a destabilization, or None."""
    seen = {markers}
    layer = deque([markers])
    for _ in range(depth):
        following = deque()
        for current in layer:
            for neighbour in commutations(current):
                if neighbour in seen:
                    continue
                if destabilized(neighbour) is not None:
                    return neighbour
                seen.add(neighbour)
                following.append(neighbour)
        layer = following
    return None


def simplified(grid: GridDiagram, depth: int) -> GridDiagram:
    """Destabilized while one is reachable within ``depth`` commutations."""
    markers = (tuple(grid.O), tuple(grid.X))
    while True:
        smaller = destabilized(markers)
        if smaller is None:
            reachable = _destabilizable_within(markers, depth)
            if reachable is None:
                return GridDiagram(list(markers[0]), list(markers[1]))
            smaller = destabilized(reachable)
        markers = smaller
