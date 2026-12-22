# SPDX-License-Identifier: Apache-2.0

"""Odd Khovanov homology over the cube (Ozsvath, Rasmussen and Szabo, arXiv:0710.4300).

A state's group is the exterior algebra on its circles. A merge identifies two circles; a split
multiplies by their difference, from the tail of the crossing's arrow to its head. A face of the
cube commutes, anticommutes or, on one configuration, does both, and signs on the edges make every
face anticommute. The reduced theory is the part divisible by the circle through arc 1.

A monomial is a mask of circles, multiplied in increasing order.
"""
from __future__ import annotations

from collections import defaultdict

from ...algebra import integral_complex
from ...diagrams.model import PDCode
from ...errors import TetradromeError
from .gradings import crossing_counts


class _State:
    """The circles of a resolution; circle 0 is the one through arc 1."""

    def __init__(self, pd: PDCode, bits: int):
        # A smoothing's strands as (from, to) with the crossing's middle on the left.
        self.strands = [((a, b), (c, d)) if not bits >> k & 1 else ((d, a), (b, c))
                        for k, (a, b, c, d) in enumerate(pd)]
        ends = defaultdict(list)
        for k, pair in enumerate(self.strands):
            for side, (start, stop) in enumerate(pair):
                ends[start].append((k, side, stop, True))
                ends[stop].append((k, side, start, False))
        self.circle: dict = {}
        self.walks: list = []
        for first in sorted(ends):
            if first in self.circle:
                continue
            walk, arc, arrived = [], first, None
            while arc not in self.circle:
                self.circle[arc] = len(self.walks)
                k, side, beyond, on_left = next(
                    end for end in ends[arc] if (end[0], end[1]) != arrived)
                walk.append((k, side, on_left))
                arc, arrived = beyond, (k, side)
            self.walks.append(walk)
        self.count = len(self.walks)

    def at(self, crossing: int) -> tuple[int, int]:
        """The circles through the crossing's two strands, the arrow's tail first."""
        tail, head = self.strands[crossing]
        return self.circle[tail[0]], self.circle[head[0]]


def _wedge(one: int, other: int) -> int:
    """The sign that sorts the product of two disjoint monomials."""
    swaps = 0
    while one := one >> 1:
        swaps += (one & other).bit_count()
    return -1 if swaps % 2 else 1


class _Edge:
    """The unsigned map of one surgery."""

    def __init__(self, pd: PDCode, source: _State, target: _State, crossing: int):
        # Each circle that goes on is found again by any of its arcs.
        self.image = [0] * source.count
        for arc, circle in source.circle.items():
            self.image[circle] = target.circle[arc]
        self.split = None
        if target.count > source.count:
            a, b, c, d = pd[crossing]
            # The arrow, across the crossing from strand ab to strand cd, turns with the surgery
            # into one from strand da to strand bc.
            self.split = target.circle[d], target.circle[b]
            basepoint = source.circle[1]
            self.image[basepoint] = target.circle[1]

    def apply(self, monomial: int) -> list:
        result, sign, rest, at = 0, 1, monomial, 0
        while rest:
            if rest & 1:
                bit = 1 << self.image[at]
                if result & bit:
                    return []
                sign *= _wedge(result, bit)
                result |= bit
            rest, at = rest >> 1, at + 1
        if self.split is None:
            return [(result, sign)]
        terms = []
        for circle, c in zip(self.split, (1, -1)):
            bit = 1 << circle
            if not result & bit:
                terms.append((result | bit, c * sign * _wedge(bit, result)))
        return terms


def _composite(first: _Edge, second: _Edge, monomial: int) -> dict:
    total: dict = {}
    for middle, c in first.apply(monomial):
        for result, d in second.apply(middle):
            total[result] = total.get(result, 0) + c * d
    return {result: c for result, c in total.items() if c}


def _interleaved_type(state: _State, i: int, j: int) -> bool:
    """For two crossings whose arrows interleave on one circle, one inside and one outside: which
    of the two ways they are turned. The face there has both composites zero."""
    walk = [(k, side, left) for k, side, left in state.walks[state.at(i)[0]] if k in (i, j)]
    inner = next(k for k, _, left in walk if left)
    start = next(place for place, (k, side, _) in enumerate(walk) if k == inner and side == 0)
    return walk[(start + 1) % 4][1] == 0


class _Cube:
    def __init__(self, pd: PDCode):
        self.pd, self.size = pd, len(pd)
        self.states = [_State(pd, bits) for bits in range(1 << self.size)]
        self.edges = {(bits, k): _Edge(pd, state, self.states[bits | 1 << k], k)
                      for bits, state in enumerate(self.states)
                      for k in range(self.size) if not bits >> k & 1}
        self.signs = self._signs()

    def _commutes(self, bits: int, i: int, j: int) -> bool:
        one = self.edges[bits, i], self.edges[bits | 1 << i, j]
        other = self.edges[bits, j], self.edges[bits | 1 << j, i]
        state = self.states[bits]
        for monomial in range(1 << state.count):
            left, right = _composite(*one, monomial), _composite(*other, monomial)
            if left or right:
                if left == right:
                    return True
                if left == {result: -c for result, c in right.items()}:
                    return False
                raise TetradromeError("a face of the odd cube neither commutes nor anticommutes.")
        return _interleaved_type(state, i, j)

    def _signs(self) -> dict:
        """A sign for each edge, so that each face anticommutes."""
        signs = {}
        for bits, k in self.edges:
            # Reach the edge from the empty state by adding crossings in order, then move k past the
            # later ones, a face at a time.
            sign = 1
            for later in range(k + 1, self.size):
                if bits >> later & 1 and self._commutes(bits & ((1 << later) - 1), k, later):
                    sign = -sign
            signs[bits, k] = sign
        for bits in range(1 << self.size):
            absent = [k for k in range(self.size) if not bits >> k & 1]
            for place, i in enumerate(absent):
                for j in absent[place + 1:]:
                    around = (signs[bits, i] * signs[bits | 1 << i, j]
                              * signs[bits, j] * signs[bits | 1 << j, i])
                    if around != (-1 if self._commutes(bits, i, j) else 1):
                        raise TetradromeError("the odd cube has no consistent signs.")
        return signs


def reduced_odd_khovanov(pd: PDCode) -> dict:
    """``{(h, q): (free rank, torsion orders)}``, the unknot's one class in (0, 0)."""
    if not pd:
        return {(0, 0): (1, ())}
    cube = _Cube(pd)
    n_plus, n_minus = crossing_counts(pd)
    degrees: dict = defaultdict(dict)
    differential: dict = defaultdict(dict)
    grading = {}
    for bits, state in enumerate(cube.states):
        height = bits.bit_count()
        for monomial in range(1, 1 << state.count, 2):
            q = (state.count - 2 * monomial.bit_count() + 1 + height + n_plus - 2 * n_minus)
            degrees[q][bits, monomial] = height - n_minus
            grading[bits, monomial] = q
    for (bits, k), edge in cube.edges.items():
        above, sign = bits | 1 << k, cube.signs[bits, k]
        for monomial in range(1, 1 << cube.states[bits].count, 2):
            q = grading[bits, monomial]
            row = differential[q].setdefault((bits, monomial), {})
            for result, c in edge.apply(monomial):
                if grading.get((above, result)) != q:
                    raise TetradromeError("the odd differential does not keep the q-degree.")
                row[above, result] = sign * c
    groups = {}
    for q, members in degrees.items():
        rows = differential[q]
        for row in rows.values():
            total: dict = {}
            for middle, c in row.items():
                for target, d in rows.get(middle, {}).items():
                    total[target] = total.get(target, 0) + c * d
            if any(total.values()):
                raise TetradromeError("d^2 is not zero on the odd cube.")
        for h, group in integral_complex.homology(members, rows).items():
            groups[h, q] = group
    return groups
