# SPDX-License-Identifier: Apache-2.0

"""A braid whose closure is a given knot, by Vogel's algorithm (Comment. Math. Helv. 65, 1990)."""
from __future__ import annotations

from collections import defaultdict

from .links import component_count
from .model import PDCode
from .oriented import OrientedDiagram
from .reduction import reduced


def _incoherent_pair(diagram: OrientedDiagram):
    """Two arcs of different Seifert circles that run the same way round a face, or None."""
    for face in diagram.faces:
        first: dict = {}
        for arc, forward in face:
            other = first.setdefault(forward, arc)
            if diagram.circle[other] != diagram.circle[arc]:
                return other, arc, forward
    return None


def _pushed_over(diagram: OrientedDiagram, over, under, on_left: bool) -> OrientedDiagram:
    """A second Reidemeister move of arc ``over`` across the face it shares with ``under``."""
    o1, o2, o3 = ((over, part) for part in "abc")
    u1, u2, u3 = ((under, part) for part in "abc")
    crossings = [list(crossing) for crossing in diagram.crossings]
    for arc, first, last in ((over, o1, o3), (under, u1, u3)):
        index, position = diagram.tail[arc]
        crossings[index][position] = first
        index, position = diagram.head[arc]
        crossings[index][position] = last
    added = ([[u2, o2, u3, o1], [u1, o2, u2, o3]] if on_left
             else [[u1, o3, u2, o2], [u2, o1, u3, o2]])
    # The move keeps the orientation of a link, which the knot-convention default would not recover,
    # so each new arc's entering corner is recorded explicitly. ``over`` and ``under`` flow through
    # the bigon as o1 -> o2 -> o3 and u1 -> u2 -> u3, keeping their old entering corners as o3 and u3;
    # the two added crossings hold the rest. The recorded signs (+1, -1) match this orientation.
    first_added, second_added = len(crossings), len(crossings) + 1
    entered = {arc: corner for arc, corner in diagram.head.items() if arc not in (over, under)}
    entered[o3], entered[u3] = diagram.head[over], diagram.head[under]
    if on_left:
        entered[o1], entered[o2] = (first_added, 3), (second_added, 1)
        entered[u1], entered[u2] = (second_added, 0), (first_added, 0)
    else:
        entered[o1], entered[o2] = (second_added, 1), (first_added, 3)
        entered[u1], entered[u2] = (first_added, 0), (second_added, 0)
    return OrientedDiagram(crossings + added, diagram.signs + (1, -1), entered=entered)


def _nested(diagram: OrientedDiagram) -> list:
    """The Seifert circles of a coherent diagram from one end of the nest to the other."""
    beside = defaultdict(set)
    for crossing, sign in zip(diagram.crossings, diagram.signs):
        over_in = crossing[3 if sign > 0 else 1]
        one, other = diagram.circle[crossing[0]], diagram.circle[over_in]
        beside[one].add(other)
        beside[other].add(one)
    order = [next(circle for circle, near in beside.items() if len(near) == 1)]
    while len(order) < len(beside):
        (following,) = beside[order[-1]] - set(order[-2:-1])
        order.append(following)
    return order


def _cut(diagram: OrientedDiagram, order: list) -> dict:
    """An arc of each circle met by one line drawn across the nest."""
    met = {}
    start = next(arc for arc, circle in diagram.circle.items() if circle == order[0])
    arc = start
    for circle, following in zip(order, order[1:]):
        met[circle] = arc
        for forward in (True, False):
            face = diagram.faces[diagram.face_on[arc, forward]]
            onward = [a for a, _ in face if diagram.circle[a] == following]
            if onward:
                arc = onward[0]
                break
    met[order[-1]] = arc
    return met


def braid_from_pd(pd: PDCode) -> tuple[int, ...]:
    """A braid word whose closure is the knot ``pd`` draws; empty for the unknot.

    ``+j`` crosses the strand at position j over the one at j + 1.
    """
    pd = reduced(pd)
    if not pd:
        return ()
    # A link is oriented by walking each component; the knot convention orients only one strand, so
    # a link read that way leaves Vogel's algorithm with Seifert circles it can never make coherent.
    diagram = (OrientedDiagram.from_link(pd) if component_count(pd) > 1
               else OrientedDiagram.from_pd(pd))
    while (pair := _incoherent_pair(diagram)) is not None:
        diagram = _pushed_over(diagram, *pair)

    order = _nested(diagram)
    place = {circle: number for number, circle in enumerate(order)}
    met = _cut(diagram, order)
    # A crossing comes after those that either of its circles passes earlier, counting from the cut.
    waiting, after = defaultdict(int), defaultdict(list)
    for circle in order:
        arc, passed = met[circle], []
        while True:
            passed.append(diagram.head[arc][0])
            arc = diagram.after_smoothing(arc)
            if arc == met[circle]:
                break
        for earlier, later in zip(passed, passed[1:]):
            after[earlier].append(later)
            waiting[later] += 1
    ready = [index for index in range(len(diagram.crossings)) if not waiting[index]]
    word = []
    while ready:
        index = ready.pop()
        crossing, sign = diagram.crossings[index], diagram.signs[index]
        over_in = crossing[3 if sign > 0 else 1]
        word.append(sign * (1 + min(place[diagram.circle[crossing[0]]],
                                    place[diagram.circle[over_in]])))
        for later in after[index]:
            waiting[later] -= 1
            if not waiting[later]:
                ready.append(later)
    if len(word) != len(diagram.crossings):
        raise AssertionError("the crossings of a coherent diagram are not in a braid's order.")
    return tuple(word)
