# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import knots, predicates
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.predicates import _alternates, _one_switch_from_alternating

NAMES = [row["name"] for row in ki.rows()[1:2977:60]]


@pytest.mark.parametrize("name", NAMES)
def test_a_positivity_certificate_never_contradicts_knotinfo(name):
    """Certifying a property KnotInfo denies raises; this sweep asserts it never does."""
    knot = knots.from_name(name)
    for certificate in (predicates.positive(knot), predicates.positive_braid(knot),
                        predicates.strongly_quasipositive(knot), predicates.quasipositive(knot),
                        predicates.adequate(knot), predicates.quasi_alternating(knot),
                        predicates.almost_alternating(knot)):
        if certificate.certified:
            assert certificate.tabulated is True


def test_almost_alternating_recognises_one_switch_from_alternating():
    """The trefoil's Gauss code alternates; a code one crossing off it is almost-alternating."""
    alternating = (1, -2, 3, -1, 2, -3)
    assert _alternates(alternating)
    # Switching any single crossing of an alternating code breaks alternation and does not restore it.
    assert not _one_switch_from_alternating(alternating)
    one_off = (-1, -2, 3, 1, 2, -3)  # the same code with crossing 1 switched
    assert not _alternates(one_off)
    assert _one_switch_from_alternating(one_off)


def test_an_alternating_knot_is_not_almost_alternating():
    certificate = predicates.almost_alternating(knots.from_name("6_2"))
    assert not certificate.certified and certificate.tabulated is False


def test_quasi_alternating_is_certified_for_an_alternating_knot():
    assert predicates.quasi_alternating(knots.from_name("6_2")).certified
    assert predicates.quasi_alternating(knots.from_name("6_2")).tabulated is True
    # 8_19 is not alternating, so this diagram does not certify quasi-alternating.
    assert not predicates.quasi_alternating(knots.from_name("8_19")).certified


def test_adequate_certifies_alternating_knots_and_not_a_torus_knot():
    for name in ("3_1", "4_1", "6_1", "7_4"):
        certificate = predicates.adequate(knots.from_name(name))
        assert certificate.certified and certificate.tabulated is True
    torus = predicates.adequate(knots.from_name("8_19"))
    assert not torus.certified and torus.tabulated is False


def test_positivity_implies_strong_quasipositivity_and_quasipositivity():
    """5_2 is positive but not a positive braid, yet still certified strongly quasipositive."""
    knot = knots.from_name("5_2")
    assert predicates.strongly_quasipositive(knot).certified
    assert predicates.quasipositive(knot).certified
    figure_eight = knots.from_name("4_1")
    assert not predicates.strongly_quasipositive(figure_eight).certified
    assert not predicates.quasipositive(figure_eight).certified


def test_positive_and_positive_braid_on_a_torus_knot():
    knot = knots.from_name("8_19")
    assert predicates.positive(knot).certified
    assert predicates.positive_braid(knot).certified


def test_positive_but_not_a_positive_braid():
    """5_2 has a positive diagram but is not the closure of a positive braid."""
    knot = knots.from_name("5_2")
    assert predicates.positive(knot).certified
    assert predicates.positive(knot).tabulated is True
    assert not predicates.positive_braid(knot).certified
    assert predicates.positive_braid(knot).tabulated is False


def test_the_figure_eight_is_certified_for_neither():
    knot = knots.from_name("4_1")
    positive, positive_braid = predicates.positive(knot), predicates.positive_braid(knot)
    assert not positive.certified and positive.tabulated is False
    assert not positive_braid.certified and positive_braid.tabulated is False


def test_an_uncertified_diagram_makes_no_negative_claim():
    """Not certified leaves the property open: the certificate carries KnotInfo's value, not a 'no'."""
    certificate = predicates.positive_braid(knots.from_name("5_2"))
    assert certificate.certified is False
    assert certificate.property == "positive braid"
