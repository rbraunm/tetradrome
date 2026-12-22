# SPDX-License-Identifier: Apache-2.0

"""A braid whose closure is a given knot, by Vogel's algorithm (Comment. Math. Helv. 65, 1990)."""
from __future__ import annotations

from collections import defaultdict

from .model import PDCode
from .reduction import reduced


class _Oriented:
    """A knot diagram with its arcs' ends, faces and Seifert circles.

    A crossing is a list of arcs counterclockwise from the incoming understrand, with its sign.
    """

    def __init__(self, crossings: list, signs: list):
        self.crossings, self.signs = crossings, signs
        self.tail, self.head = {}, {}
        for index, (crossing, sign) in enumerate(zip(crossings, signs)):
            over_in, over_out = (3, 1) if sign > 0 else (1, 3)
            for position in (0, over_in):
                self.head[crossing[position]] = (index, position)
            for position in (2, over_out):
                self.tail[crossing[position]] = (index, position)
        self.circle = self._circles()
        self.faces = self._faces()

    def _after_smoothing(self, arc):
        """The arc that follows ``arc`` once every crossing is smoothed along the orientation."""
        index, position = self.head[arc]
        over_out = 1 if self.signs[index] > 0 else 3
        return self.crossings[index][over_out if position == 0 else 2]

    def _circles(self) -> dict:
        circle = {}
        for start in self.tail:
            arc = start
            while arc not in circle:
                circle[arc] = start
                arc = self._after_smoothing(arc)
        return circle

    def _faces(self) -> list:
        """Each face as its sides ``(arc, forward)``, walked with the face on the left."""
        faces, seen = [], set()
        for start in ((arc, forward) for arc in self.tail for forward in (True, False)):
            face, side = [], start
            while side not in seen:
                seen.add(side)
                face.append(side)
                arc, forward = side
                index, position = self.head[arc] if forward else self.tail[arc]
                leaving = (index, (position - 1) % 4)
                arc = self.crossings[index][leaving[1]]
                side = (arc, self.tail[arc] == leaving)
            if face:
                faces.append(face)
        return faces

    def incoherent_pair(self):
        """Two arcs of different Seifert circles that run the same way round a face, or None."""
        for face in self.faces:
            first: dict = {}
            for arc, forward in face:
                other = first.setdefault(forward, arc)
                if self.circle[other] != self.circle[arc]:
                    return other, arc, forward
        return None

    def pushed_over(self, over, under, on_left: bool) -> _Oriented:
        """A second Reidemeister move of arc ``over`` across the face it shares with ``under``."""
        o1, o2, o3 = ((over, part) for part in "abc")
        u1, u2, u3 = ((under, part) for part in "abc")
        crossings = [list(crossing) for crossing in self.crossings]
        for arc, first, last in ((over, o1, o3), (under, u1, u3)):
            index, position = self.tail[arc]
            crossings[index][position] = first
            index, position = self.head[arc]
            crossings[index][position] = last
        if on_left:
            added = [[u2, o2, u3, o1], [u1, o2, u2, o3]]
            signs = [1, -1]
        else:
            added = [[u1, o3, u2, o2], [u2, o1, u3, o2]]
            signs = [1, -1]
        return _Oriented(crossings + added, self.signs + signs)


def _oriented(pd: PDCode) -> _Oriented:
    arcs = 2 * len(pd)
    return _Oriented([list(crossing) for crossing in pd],
                     [1 if b == d % arcs + 1 else -1 for _, b, _, d in pd])


def _nested(diagram: _Oriented) -> list:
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


def _cut(diagram: _Oriented, order: list) -> dict:
    """An arc of each circle met by one line drawn across the nest."""
    face_on = {side: number for number, face in enumerate(diagram.faces) for side in face}
    met = {}
    start = next(arc for arc, circle in diagram.circle.items() if circle == order[0])
    arc = start
    for circle, following in zip(order, order[1:]):
        met[circle] = arc
        for forward in (True, False):
            face = diagram.faces[face_on[arc, forward]]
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
    diagram = _oriented(pd)
    while (pair := diagram.incoherent_pair()) is not None:
        diagram = diagram.pushed_over(*pair)

    order = _nested(diagram)
    place = {circle: number for number, circle in enumerate(order)}
    met = _cut(diagram, order)
    # A crossing comes after those that either of its circles passes earlier, counting from the cut.
    waiting, after = defaultdict(int), defaultdict(list)
    for circle in order:
        arc, passed = met[circle], []
        while True:
            passed.append(diagram.head[arc][0])
            arc = diagram._after_smoothing(arc)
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
