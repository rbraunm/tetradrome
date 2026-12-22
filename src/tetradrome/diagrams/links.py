# SPDX-License-Identifier: Apache-2.0

"""Components of a link diagram, their orientations, and linking numbers.

A PD crossing (a, b, c, d) lists its arcs counterclockwise from the incoming understrand, so the
understrand is at positions 0 and 2 and the overstrand at 1 and 3. A strand runs straight through a
crossing, from a position to the opposite one.
"""
from __future__ import annotations

from .model import PDCode


def _ends(pd: PDCode) -> dict:
    ends: dict = {}
    for index, crossing in enumerate(pd):
        for position, arc in enumerate(crossing):
            ends.setdefault(arc, []).append((index, position))
    return ends


def _other_end(ends, pd, index, position):
    first, second = ends[pd[index][position]]
    return second if first == (index, position) else first


def oriented_components(pd: PDCode) -> tuple[dict, dict]:
    """``(component, entered)``: each arc's component index, and the (crossing, position) slot at
    which the strand enters a crossing along that arc, walking each component from its least arc."""
    ends = _ends(pd)
    component: dict = {}
    entered: dict = {}
    number = 0
    for first in sorted(ends):
        if first in component:
            continue
        index, position = ends[first][0]
        start = (index, position)
        while True:
            arc = pd[index][position]
            if arc not in component:
                component[arc] = number
                entered[arc] = (index, position)
            leaving = pd[index][(position + 2) % 4]
            index, position = _other_end(ends, pd, index, (position + 2) % 4)
            if (index, position) == start:
                break
        number += 1
    return component, entered


def _sign_at(pd: PDCode, entered: dict, index: int) -> int:
    crossing = pd[index]
    under_in = next(p for p in (0, 2) if entered[crossing[p]] == (index, p))
    over_in = next(p for p in (1, 3) if entered[crossing[p]] == (index, p))
    return 1 if (under_in, over_in) in ((0, 3), (2, 1)) else -1


def crossing_signs(pd: PDCode) -> tuple[int, ...]:
    """The sign of each crossing under the components' own orientations."""
    _, entered = oriented_components(pd)
    return tuple(_sign_at(pd, entered, index) for index in range(len(pd)))


def component_count(pd: PDCode) -> int:
    if not pd:
        return 1
    component, _ = oriented_components(pd)
    return len(set(component.values()))


def linking_numbers(pd: PDCode) -> dict:
    """``{(i, j): lk}`` for i < j, under the orientation each component is walked with.

    The magnitudes are invariants of the unoriented link; the sign of each entry is fixed by the
    components' orientations, here the direction each is walked from its least arc.
    """
    component, entered = oriented_components(pd)
    totals: dict = {}
    for index, crossing in enumerate(pd):
        under, over = component[crossing[0]], component[crossing[1]]
        if under != over:
            pair = (min(under, over), max(under, over))
            totals[pair] = totals.get(pair, 0) + _sign_at(pd, entered, index)
    result = {}
    for pair, total in totals.items():
        if total % 2:
            raise ValueError(f"components {pair} cross an odd number of times: not a link diagram.")
        result[pair] = total // 2
    return result


def linking_matrix(pd: PDCode) -> list:
    """The symmetric linking matrix; the diagonal is left at zero (self-linking is not defined)."""
    n = component_count(pd)
    numbers = linking_numbers(pd)
    matrix = [[0] * n for _ in range(n)]
    for (i, j), value in numbers.items():
        matrix[i][j] = matrix[j][i] = value
    return matrix
