# SPDX-License-Identifier: Apache-2.0

"""Certified slice upper bounds from oriented band moves on a diagram.

An oriented band (a saddle) in a face of a knot diagram splits the knot into a two-component link
without adding a crossing. If that link is the two-component unlink, the knot bounds a disk in the
4-ball built from one band and two caps -- a genus-0 slice surface -- so its 4-genus is zero. The
search is sound and one-sided, like the unknotting-number-one certificate: a band found proves
sliceness, none found proves nothing.

The result is the two-component unlink exactly when its reduced diagram is split -- no crossing
joins the two components -- and each component is an unknot (its reduced Khovanov homology has rank
one, Kronheimer-Mrowka). Khovanov rank alone does not tell the unlink from the Hopf link, which also
has rank four, so the split structure is checked, not the rank.

The band's reconnection is forced by the orientation (the only orientation-respecting way to rejoin
two arcs that is not the identity), and each candidate is kept only when it stays planar, checked by
the Euler characteristic of the embedding its rotation system defines.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..diagrams.links import component_count, oriented_components
from ..diagrams.model import PDCode
from ..diagrams.oriented import OrientedDiagram
from ..diagrams.reduction import reduced


def _ends(pd: PDCode) -> dict:
    ends: dict = {}
    for index, crossing in enumerate(pd):
        for position, arc in enumerate(crossing):
            ends.setdefault(arc, []).append((index, position))
    return ends


def _head_slot(pd: PDCode, ends: dict, arc: int) -> tuple:
    """The slot where the strand enters a crossing along ``arc`` (its head); the other is the tail."""
    from ..diagrams.links import oriented_components

    _, entered = oriented_components(pd)
    return entered[arc]


def _face_count(pd: PDCode) -> int:
    """Faces of the embedding the PD rotation system defines, by its face permutation.

    Each dart (crossing, position) is followed to the other end of its arc and turned one step
    counterclockwise; the orbits are the faces, independent of any orientation.
    """
    ends = _ends(pd)
    partner = {}
    for arc, (first, second) in ends.items():
        partner[first] = second
        partner[second] = first
    darts = [(index, position) for index in range(len(pd)) for position in range(4)]
    seen: set = set()
    faces = 0
    for start in darts:
        if start in seen:
            continue
        faces += 1
        current = start
        while current not in seen:
            seen.add(current)
            index, position = partner[current]
            current = (index, (position + 1) % 4)
    return faces


def _graph_components(pd: PDCode) -> int:
    """Connected components of the 4-valent graph (shared arcs join crossings)."""
    if not pd:
        return 0
    ends = _ends(pd)
    adjacency: dict = {index: set() for index in range(len(pd))}
    for first, second in ends.values():
        adjacency[first[0]].add(second[0])
        adjacency[second[0]].add(first[0])
    seen: set = set()
    components = 0
    for start in range(len(pd)):
        if start in seen:
            continue
        components += 1
        stack = [start]
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            stack.extend(adjacency[node] - seen)
    return components


def is_planar(pd: PDCode) -> bool:
    """Whether the PD rotation system embeds in the plane: V - E + F = 2 per graph component."""
    if not pd:
        return True
    crossings = len(pd)
    return _face_count(pd) == crossings + 2 * _graph_components(pd)


def oriented_band(pd: PDCode, first_arc: int, second_arc: int) -> PDCode | None:
    """The diagram after the oriented saddle rejoining ``first_arc`` and ``second_arc``, or None.

    The strand leaving each arc's tail is rerouted to the other arc's head -- the one nontrivial
    reconnection that respects the orientation. The result is returned only when it stays planar.
    """
    if first_arc == second_arc:
        return None
    ends = _ends(pd)
    head_first, head_second = _head_slot(pd, ends, first_arc), _head_slot(pd, ends, second_arc)
    tail_first = next(slot for slot in ends[first_arc] if slot != head_first)
    tail_second = next(slot for slot in ends[second_arc] if slot != head_second)
    fresh = max(arc for crossing in pd for arc in crossing) + 1
    new_label = {tail_first: fresh, head_second: fresh,
                 tail_second: fresh + 1, head_first: fresh + 1}
    crossings = [list(crossing) for crossing in pd]
    for (index, position), label in new_label.items():
        crossings[index][position] = label
    result = tuple(tuple(crossing) for crossing in crossings)
    return result if is_planar(result) else None


# Beyond this a component's Khovanov cube is too large to be worth the unknot check; skipping a
# candidate only forgoes a certificate, never asserts one, so the search stays sound.
_UNKNOT_CROSSING_CAP = 16


@dataclass(frozen=True)
class SliceBandCertificate:
    """A single oriented band that turns a knot into the two-component unlink, so its 4-genus is 0."""

    knot: str
    arcs: tuple[int, int] | None  # the two arcs the band rejoins, or None if none was found
    certified: bool
    witness: str


def _is_unknot(pd: PDCode, validate: str) -> bool:
    """Whether ``pd`` is the unknot: reduced Khovanov homology of rank one (Kronheimer-Mrowka)."""
    reduced_pd = reduced(pd)
    if not reduced_pd:
        return True
    if len(reduced_pd) > _UNKNOT_CROSSING_CAP:
        return False
    from ..diagrams import from_pd
    from ..invariants import compute

    khovanov = compute(from_pd(reduced_pd), "reduced_rational_khovanov_homology",
                       validate=validate).value
    return sum(khovanov.values()) == 1


def _is_two_component_unlink(pd: PDCode, validate: str) -> bool:
    """Whether ``pd`` is the two-component unlink: split into two unknots.

    The reduced diagram is split when no crossing joins its two components; it is then the unlink
    when each component is an unknot. Rank alone is not enough -- the Hopf link also has Khovanov
    rank four -- so the split structure is what is checked.
    """
    reduced_pd = reduced(pd)
    if not reduced_pd:
        return True   # no crossings: a split two-component unlink
    component, _ = oriented_components(reduced_pd)
    if component_count(reduced_pd) != 2:
        return False
    for crossing in reduced_pd:
        if len({component[arc] for arc in crossing}) != 1:
            return False   # a crossing joins the two components: not presented split
    for number in set(component.values()):
        own = tuple(crossing for crossing in reduced_pd if component[crossing[0]] == number)
        if own and not _is_unknot(own, validate):
            return False
    return True


def single_band_slice_certificate(knot, validate: str = "off") -> SliceBandCertificate:
    """Search the knot's diagram for one oriented band whose result is the two-component unlink.

    A knot that becomes the two-component unlink after a single oriented band move bounds a disk made
    of that band and two caps, a genus-0 surface in the 4-ball: its smooth 4-genus is zero. Finding
    none is inconclusive -- such a band may live only in another diagram -- never a proof that the
    knot is not slice.
    """
    diagram = reduced(knot.pd_code)
    if component_count(diagram) != 1:
        raise ValueError("the single-band slice certificate is for a one-component knot.")
    # A genuine band lies in one face, so it crosses no strand; the two arcs it joins must share a
    # face. Without this the reconnection is a re-embedding that can change the knot type.
    faces = OrientedDiagram.from_pd(diagram).faces
    face_of_arc: dict = {}
    for number, face in enumerate(faces):
        for arc, _forward in face:
            face_of_arc.setdefault(arc, set()).add(number)
    arcs = sorted({arc for crossing in diagram for arc in crossing})
    candidates = []
    for i, first_arc in enumerate(arcs):
        for second_arc in arcs[i + 1:]:
            if not (face_of_arc.get(first_arc, set()) & face_of_arc.get(second_arc, set())):
                continue
            result = oriented_band(diagram, first_arc, second_arc)
            if result is not None and component_count(result) == 2:
                candidates.append((len(reduced(result)), first_arc, second_arc, result))
    # Smallest reductions first: an unlink reduces far, and its Khovanov is then cheapest.
    for _, first_arc, second_arc, result in sorted(candidates, key=lambda c: c[0]):
        if _is_two_component_unlink(result, validate):
            return SliceBandCertificate(
                knot.shown_as, (first_arc, second_arc), True,
                "one oriented band move gives the two-component unlink, so the knot bounds a "
                "genus-0 disk in the 4-ball (slice)")
    return SliceBandCertificate(knot.shown_as, None, False,
                                "no single oriented band in this diagram gives the unlink")
