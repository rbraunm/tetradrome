# SPDX-License-Identifier: Apache-2.0

"""A knot diagram with its orientation: crossing signs, faces, Seifert circles."""
from __future__ import annotations

from functools import cached_property

from .model import PDCode


class OrientedDiagram:
    """Crossings as lists of arcs, counterclockwise from the incoming understrand, with signs.

    A crossing is positive when the overstrand turns counterclockwise onto the understrand; the
    overstrand then enters at position 3 and leaves at 1.
    """

    def __init__(self, crossings, signs, entered=None):
        self.crossings, self.signs = tuple(map(tuple, crossings)), tuple(signs)
        self.tail, self.head = {}, {}  # arc -> the (crossing, position) it leaves, and enters
        if entered is None:
            # The knot convention: the understrand enters at position 0, the overstrand by its sign.
            for index, (crossing, sign) in enumerate(zip(self.crossings, self.signs)):
                over_in, over_out = (3, 1) if sign > 0 else (1, 3)
                for position in (0, over_in):
                    self.head[crossing[position]] = (index, position)
                for position in (2, over_out):
                    self.tail[crossing[position]] = (index, position)
        else:
            # A given orientation: each arc enters a crossing at the recorded slot and leaves at
            # its other end.
            slots: dict = {}
            for index, crossing in enumerate(self.crossings):
                for position, arc in enumerate(crossing):
                    slots.setdefault(arc, []).append((index, position))
            for arc, (one, other) in slots.items():
                self.head[arc] = entered[arc]
                self.tail[arc] = other if entered[arc] == one else one

    @classmethod
    def from_pd(cls, pd: PDCode) -> OrientedDiagram:
        arcs = 2 * len(pd)
        signs = []
        for a, b, c, d in pd:
            if c != a % arcs + 1:
                raise ValueError(f"PD crossing {(a, b, c, d)} does not start at the incoming "
                                 f"understrand: the third arc should follow the first.")
            if d == b % arcs + 1:
                signs.append(-1)
            elif b == d % arcs + 1:
                signs.append(1)
            else:
                raise ValueError(f"PD crossing {(a, b, c, d)}: neither overstrand arc follows the "
                                 f"other.")
        return cls(pd, signs)

    @classmethod
    def from_link(cls, pd: PDCode) -> OrientedDiagram:
        """Any diagram, oriented as each component is walked from its least arc (``links``)."""
        from .links import oriented_components

        component, entered = oriented_components(pd)
        signs = []
        for index, crossing in enumerate(pd):
            under_in = next(p for p in (0, 2) if entered[crossing[p]] == (index, p))
            over_in = next(p for p in (1, 3) if entered[crossing[p]] == (index, p))
            signs.append(1 if (under_in, over_in) in ((0, 3), (2, 1)) else -1)
        return cls(pd, signs, entered=entered)

    @property
    def writhe(self) -> int:
        return sum(self.signs)

    def after_smoothing(self, arc):
        """The arc that follows ``arc`` once every crossing is smoothed along the orientation.

        The oriented smoothing joins each incoming strand to the adjacent outgoing one, the single
        neighbour position whose arc leaves this crossing.
        """
        index, position = self.head[arc]
        for step in (1, 3):
            neighbour = (position + step) % 4
            candidate = self.crossings[index][neighbour]
            if self.tail[candidate] == (index, neighbour):
                return candidate
        raise ValueError(f"crossing {index} has no outgoing arc beside position {position}.")

    @cached_property
    def circle(self) -> dict:
        """Each arc's Seifert circle, named by one of its arcs."""
        circle: dict = {}
        for start in self.tail:
            arc = start
            while arc not in circle:
                circle[arc] = start
                arc = self.after_smoothing(arc)
        return circle

    @property
    def seifert_circles(self) -> int:
        return len(set(self.circle.values())) if self.crossings else 1

    @property
    def genus(self) -> int:
        """Of the surface Seifert's algorithm gives."""
        return (len(self.crossings) - self.seifert_circles + 1) // 2

    @cached_property
    def faces(self) -> tuple:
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
                faces.append(tuple(face))
        return tuple(faces)

    @cached_property
    def face_on(self) -> dict:
        """``(arc, forward)`` -> the number of the face on its left."""
        return {side: number for number, face in enumerate(self.faces) for side in face}
