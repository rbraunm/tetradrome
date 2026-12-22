# SPDX-License-Identifier: Apache-2.0

"""New diagrams from old: mirror images, sums, satellites."""
from __future__ import annotations

from .model import PDCode
from .oriented import OrientedDiagram
from .reduction import relabellings


def mirror(pd: PDCode) -> PDCode:
    """The mirror image: every crossing changed, the arcs' labels kept."""
    signs = OrientedDiagram.from_pd(pd).signs if pd else ()
    # The old overstrand is the new understrand, so its incoming arc comes first.
    return tuple(crossing[3:] + crossing[:3] if sign > 0 else crossing[1:] + crossing[:1]
                 for crossing, sign in zip(pd, signs))


def connected_sum(first: PDCode, second: PDCode) -> PDCode:
    """The sum of two oriented knots, joined in their first arcs."""
    if not first or not second:
        return first or second
    size = 2 * len(first)
    crossings = []
    for pd, shift, joined in ((first, 0, size + 1), (second, size, 1)):
        leaving = OrientedDiagram.from_pd(pd).tail[1]
        for index, crossing in enumerate(pd):
            crossings.append([joined if (index, position) == leaving else label + shift
                              for position, label in enumerate(crossing)])
    return relabellings(crossings)[0]


class _Strands:
    """Crossings being laid down on parallel strands, each strand known by its current arc."""

    def __init__(self):
        self.crossings: list = []
        self.count = 0

    def fresh(self) -> int:
        self.count += 1
        return self.count

    def cross(self, ends: list, at: int, right_over: bool) -> None:
        """Cross the strands at ``at`` and ``at + 1``, both seen running upward."""
        left_in, right_in = ends[at], ends[at + 1]
        left_out, right_out = self.fresh(), self.fresh()
        # Counterclockwise from the incoming understrand; the strands swap places.
        if right_over:
            self.crossings.append([left_in, right_in, right_out, left_out])
        else:
            self.crossings.append([right_in, right_out, left_out, left_in])
        ends[at], ends[at + 1] = left_out, right_out

    def join(self, old: int, new: int) -> None:
        self.crossings = [[new if label == old else label for label in crossing]
                          for crossing in self.crossings]


def _parallel(pd: PDCode, strands: int) -> tuple[_Strands, list, list]:
    """The blackboard ``strands``-parallel cut open at arc 1.

    Returns the crossings and the arcs at the two ends of the cut, each from left to right along the
    knot's direction: those that leave the cut forward, and those that arrive at it.
    """
    diagram = OrientedDiagram.from_pd(pd)
    laid = _Strands()
    # The strands of each arc, left to right as it runs, at its start and at its end.
    starts = {arc: [laid.fresh() for _ in range(strands)] for arc in range(1, 2 * len(pd) + 1)}
    arriving = [laid.fresh() for _ in range(strands)]
    for crossing, sign in zip(diagram.crossings, diagram.signs):
        under_in, under_out = crossing[0], crossing[2]
        over_in, over_out = (crossing[3], crossing[1]) if sign > 0 else (crossing[1], crossing[3])
        ends = {arc: arriving if arc == 1 else starts[arc] for arc in (under_out, over_out)}
        under = [[None] * (strands + 1) for _ in range(strands)]
        over = [[None] * (strands + 1) for _ in range(strands)]
        for k in range(strands):
            under[k][0], under[k][strands] = starts[under_in][k], ends[under_out][k]
            over[k][0], over[k][strands] = starts[over_in][k], ends[over_out][k]
            for step in range(1, strands):
                under[k][step], over[k][step] = laid.fresh(), laid.fresh()
        for u in range(strands):
            for o in range(strands):
                # A positive overstrand comes from the left, so the understrand meets the overstrands
                # right to left, and an overstrand meets the understrands left to right.
                along_under = strands - 1 - o if sign > 0 else o
                along_over = u if sign > 0 else strands - 1 - u
                before, after = over[o][along_over], over[o][along_over + 1]
                laid.crossings.append(
                    [under[u][along_under], after, under[u][along_under + 1], before] if sign > 0
                    else [under[u][along_under], before, under[u][along_under + 1], after])
    return laid, list(starts[1]), arriving


def _twisted(laid: _Strands, ends: list, full_twists: int) -> None:
    """Full twists of parallel strands, positive ones linking them positively."""
    width = len(ends)
    for _ in range(abs(full_twists)):
        for _ in range(width):
            for at in range(width - 1):
                laid.cross(ends, at, right_over=full_twists < 0)


def cable(pd: PDCode, strands: int, twists: int) -> PDCode:
    """The (strands, twists) cable: that torus knot's braid on the knot's 0-framed parallel."""
    from math import gcd

    if strands < 2 or gcd(strands, twists) != 1:
        raise ValueError(f"the ({strands}, {twists}) cable is not a knot on two or more strands.")
    if not pd:
        raise ValueError("a cable of the crossingless unknot is a torus knot: give its braid.")
    laid, leaving, arriving = _parallel(pd, strands)
    ends = list(arriving)
    _twisted(laid, ends, -OrientedDiagram.from_pd(pd).writhe)
    for _ in range(abs(twists)):
        for at in range(strands - 1):
            laid.cross(ends, at, right_over=twists < 0)
    for old, new in zip(ends, leaving):
        laid.join(old, new)
    return relabellings(laid.crossings)[0]


def whitehead_double(pd: PDCode, twists: int, positive_clasp: bool = True) -> PDCode:
    """The Whitehead double with ``twists`` full twists in its band and the given clasp."""
    if not pd:
        raise ValueError("a Whitehead double of the crossingless unknot is a twist knot: give its "
                         "own code.")
    laid, leaving, arriving = _parallel(pd, 2)
    ends = list(arriving)
    _twisted(laid, ends, twists - OrientedDiagram.from_pd(pd).writhe)
    # The arriving ends are joined by a cap and the leaving ones by a cup; the two overlap in a bigon
    # with the cap above and the cup below, and hook when the cap is over at one corner only.
    (left_in, right_in), (left_out, right_out) = ends, leaving
    cap, cup = laid.fresh(), laid.fresh()
    laid.crossings += ([[left_out, left_in, cup, cap], [cap, cup, right_in, right_out]]
                       if positive_clasp else
                       [[left_in, cup, cap, left_out], [cup, right_in, right_out, cap]])
    return relabellings(laid.crossings)[0]
