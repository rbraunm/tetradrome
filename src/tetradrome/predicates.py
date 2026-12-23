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
from .diagrams.oriented import OrientedDiagram
from .diagrams.reduction import reduced
from .errors import TetradromeError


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
