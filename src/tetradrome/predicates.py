# SPDX-License-Identifier: Apache-2.0

"""Properties a diagram can certify for a knot, with KnotInfo's value shown beside the certificate.

A diagram is a one-sided witness: an all-positive diagram proves the knot is positive, but a diagram
that is not positive proves nothing -- another diagram might still be. So a certificate is reported
as certified-or-undecided, never as a negative claim about the knot.
"""
from __future__ import annotations

from dataclasses import dataclass

from .backends import knotinfo_backend
from .diagrams import NormalizedDiagram
from .diagrams.braiding import braid_from_pd
from .diagrams.codes import gauss_code
from .diagrams.oriented import OrientedDiagram
from .diagrams.reduction import reduced
from .engines.cube import resolve
from .errors import TetradromeError
from .fourmanifolds.branched_double_covers import is_alternating


@dataclass(frozen=True)
class Certificate:
    """Whether a diagram proves a knot has a property.

    ``certified`` true means this diagram is a witness, so the knot has the property; false means the
    diagram does not decide it. ``tabulated`` is KnotInfo's value for the knot, shown beside the
    certificate and never taken as it.
    """

    knot: str
    property: str
    certified: bool
    reason: str
    tabulated: bool | None


def _tabulated(knot: NormalizedDiagram, column: str) -> bool | None:
    if knot.identity is None:
        return None
    value = str(knotinfo_backend.lookup(knot.identity).get(column) or "").strip()
    return {"Y": True, "N": False}.get(value)


def _certificate(knot: NormalizedDiagram, prop: str, certified: bool, reason: str,
                 column: str) -> Certificate:
    tabulated = _tabulated(knot, column)
    if certified and tabulated is False:
        raise TetradromeError(
            f"{knot.shown_as}: a diagram certifies {prop!r}, but KnotInfo records the knot as not "
            f"{prop}.")
    return Certificate(knot.shown_as, prop, certified, reason, tabulated)


def positive(knot: NormalizedDiagram) -> Certificate:
    """Whether this diagram is positive (every crossing positive), which certifies a positive knot."""
    diagram = reduced(knot.pd_code)
    signs = OrientedDiagram.from_pd(diagram).signs if diagram else ()
    certified = bool(signs) and all(sign > 0 for sign in signs)
    return _certificate(
        knot, "positive", certified,
        "every crossing of this diagram is positive" if certified
        else "this diagram has a non-positive crossing, so it does not certify positivity",
        "positive")


def positive_braid(knot: NormalizedDiagram) -> Certificate:
    """Whether a braid word for this diagram is positive, which certifies a positive-braid knot."""
    word = braid_from_pd(knot.pd_code)
    certified = bool(word) and all(generator > 0 for generator in word)
    return _certificate(
        knot, "positive braid", certified,
        "a braid word read from this diagram is positive" if certified
        else "the braid word read from this diagram has a negative generator",
        "positive_braid")


def strongly_quasipositive(knot: NormalizedDiagram) -> Certificate:
    """Certified when the knot is positive: positive links are strongly quasipositive (Rudolph)."""
    certified = positive(knot).certified or positive_braid(knot).certified
    return _certificate(
        knot, "strongly quasipositive", certified,
        "a positive diagram or braid certifies positivity, and positive links are strongly "
        "quasipositive (Rudolph)" if certified
        else "no positive diagram or braid witnesses this knot, so it is not certified here",
        "strongly_quasipositive")


def quasipositive(knot: NormalizedDiagram) -> Certificate:
    """Certified when the knot is strongly quasipositive, which is a special case of quasipositive."""
    certified = strongly_quasipositive(knot).certified
    return _certificate(
        knot, "quasipositive", certified,
        "a strongly quasipositive knot is quasipositive" if certified
        else "not certified strongly quasipositive, so not certified quasipositive here",
        "quasipositive")


def _has_a_state_loop(diagram, bit: int) -> bool:
    """Whether a crossing joins a state circle to itself in the all-``bit`` Kauffman smoothing."""
    where = {arc: index
             for index, circle in enumerate(resolve(diagram, (bit,) * len(diagram)))
             for arc in circle}
    # A-smoothing joins arcs 0-1 and 2-3, so a crossing loops when arcs 0 and 2 share a circle;
    # B-smoothing joins 1-2 and 3-0, so when arcs 1 and 3 share one.
    first, second = (0, 2) if bit == 0 else (1, 3)
    return any(where[crossing[first]] == where[crossing[second]] for crossing in diagram)


def adequate(knot: NormalizedDiagram) -> Certificate:
    """Whether this diagram is adequate (A- and B-adequate), which certifies an adequate knot.

    A diagram is adequate when no crossing joins a state circle to itself in either the all-A or the
    all-B smoothing; an adequate diagram is one a knot is adequate by.
    """
    diagram = reduced(knot.pd_code)
    certified = (bool(diagram) and not _has_a_state_loop(diagram, 0)
                 and not _has_a_state_loop(diagram, 1))
    return _certificate(
        knot, "adequate", certified,
        "no crossing joins a state circle to itself in the all-A or all-B smoothing of this diagram"
        if certified
        else "a crossing joins a state circle to itself in this diagram, so it is not certified "
             "adequate",
        "adequate")


def quasi_alternating(knot: NormalizedDiagram) -> Certificate:
    """Certified when this diagram is alternating, since alternating links are quasi-alternating."""
    diagram = reduced(knot.pd_code)
    certified = bool(diagram) and is_alternating(diagram)
    return _certificate(
        knot, "quasi-alternating", certified,
        "this diagram is alternating, and an alternating link is quasi-alternating" if certified
        else "this diagram is not alternating, so it does not certify quasi-alternating",
        "quasi_alternating")


def _alternates(code: tuple[int, ...]) -> bool:
    """Whether a Gauss code's over/under signs alternate cyclically -- an alternating diagram."""
    return bool(code) and all((code[i] > 0) != (code[(i + 1) % len(code)] > 0)
                              for i in range(len(code)))


def _one_switch_from_alternating(code: tuple[int, ...]) -> bool:
    """Whether switching a single crossing (flipping both its Gauss entries) gives an alternating code."""
    return any(_alternates(tuple(-entry if abs(entry) == name else entry for entry in code))
               for name in {abs(entry) for entry in code})


def almost_alternating(knot: NormalizedDiagram) -> Certificate:
    """Whether this diagram is almost alternating (one crossing switch from alternating, not itself).

    Such a diagram witnesses an almost-alternating knot. The witness is usually not a minimal
    diagram, so the reduced diagram here rarely certifies -- it is one of the properties a single
    diagram seldom decides.
    """
    diagram = reduced(knot.pd_code)
    code = gauss_code(diagram)[0] if diagram else ()
    certified = bool(code) and not _alternates(code) and _one_switch_from_alternating(code)
    return _certificate(
        knot, "almost alternating", certified,
        "this diagram is one crossing switch from alternating and not alternating" if certified
        else "this diagram is alternating or more than one switch from alternating, so it does not "
             "certify almost-alternating",
        "almost_alternating")
