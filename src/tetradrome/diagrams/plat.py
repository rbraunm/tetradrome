# SPDX-License-Identifier: Apache-2.0

"""Build a link diagram from cup, cap and crossing events on a row of strands, as a PD code.

Strands run upward; ``ends`` holds the open endpoints left to right. ``cup`` opens a new strand
(a minimum), ``cap`` closes two adjacent endpoints (a maximum), and ``cross`` puts a crossing on
two adjacent strands. A finished diagram (no open ends) resolves to a PD code: 2-valent minima and
maxima are contracted into arcs between crossings. Crossing slots are assigned so that slots 0, 2
carry the understrand and 1, 3 the overstrand in cyclic order, matching ``OrientedDiagram`` and
``relabellings``.
"""
from __future__ import annotations

from .model import PDCode
from .reduction import relabellings


class _Node:
    __slots__ = ("link",)

    def __init__(self, valence: int):
        self.link: list = [None] * valence  # link[slot] = (node, slot) it connects to


def _join(a: _Node, slot_a: int, b: _Node, slot_b: int) -> None:
    a.link[slot_a] = (b, slot_b)
    b.link[slot_b] = (a, slot_a)


class PlatBuilder:
    """Cup, cap and crossing events assembling one link as a PD code."""

    def __init__(self):
        self.crossings: list = []   # crossing nodes in creation order
        self.ends: list = []        # open endpoints (node, slot), left to right

    def cup(self, at: int) -> None:
        """A minimum: a new strand whose two ends open upward at ``at`` and ``at + 1``."""
        strand = _Node(2)
        self.ends[at:at] = [(strand, 0), (strand, 1)]

    def cap(self, at: int) -> None:
        """A maximum joining the endpoints at ``at`` and ``at + 1``."""
        (left, left_slot), (right, right_slot) = self.ends[at:at + 2]
        _join(left, left_slot, right, right_slot)
        del self.ends[at:at + 2]

    def cross(self, at: int, sign: int) -> None:
        """A crossing of the strands at ``at`` (left) and ``at + 1`` (right), both running up.

        Both strands head up and swap sides; the left enters the southwest corner and leaves the
        northeast, the right enters the southeast and leaves the northwest. The corner-to-slot map
        is spherogram's: for sign < 0 the left strand is the understrand (slots 0, 2), for sign > 0
        the right strand is -- which fixes the crossing's sign.
        """
        southwest, southeast, northeast, northwest = (0, 1, 2, 3) if sign < 0 else (3, 0, 1, 2)
        crossing = _Node(4)
        (left, left_slot), (right, right_slot) = self.ends[at:at + 2]
        _join(crossing, southwest, left, left_slot)
        _join(crossing, southeast, right, right_slot)
        self.crossings.append(crossing)
        self.ends[at:at + 2] = [(crossing, northwest), (crossing, northeast)]

    def _labelled_crossings(self) -> list:
        if self.ends:
            raise ValueError(f"{len(self.ends)} strand ends are still open.")
        # Label every arc: a maximal path of 2-valent nodes between two crossing slots.
        arc_of: dict = {}
        next_arc = 1
        for crossing in self.crossings:
            for slot in range(4):
                if (crossing, slot) in arc_of:
                    continue
                node, node_slot = crossing, slot
                path = [(node, node_slot)]
                while True:
                    other, other_slot = node.link[node_slot]
                    path.append((other, other_slot))
                    if len(other.link) == 4:
                        break
                    node, node_slot = other, 1 - other_slot  # pass through a 2-valent strand
                for endpoint in path:
                    arc_of[endpoint] = next_arc
                next_arc += 1
        return [[arc_of[(crossing, slot)] for slot in range(4)] for crossing in self.crossings]

    def pd(self) -> PDCode:
        """The PD code of a one-component diagram, canonically relabelled."""
        return relabellings(self._labelled_crossings())[0]

    def link_pd(self) -> PDCode:
        """The PD code of a diagram of any number of components, labelled along the strands."""
        return tuple(tuple(crossing) for crossing in self._labelled_crossings())
