# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import knots
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.diagrams.predicates import _alternates, _one_switch_from_alternating

NAMES = [row["name"] for row in ki.rows()[1:2977:60]]

# A diagram witness (via knots) and the KnotInfo column it may certify.
_WITNESSED = {
    knots.positivity: "positive",
    knots.positive_braid: "positive_braid",
    knots.strongly_quasipositive: "strongly_quasipositive",
    knots.quasipositive: "quasipositive",
    knots.adequacy: "adequate",
    knots.quasi_alternating: "quasi_alternating",
    knots.almost_alternating: "almost_alternating",
}


@pytest.mark.parametrize("name", NAMES)
def test_a_diagram_witness_never_contradicts_knotinfo(name):
    """A diagram that witnesses a property must agree with KnotInfo that the knot has it."""
    knot = knots.from_name(name)
    row = ki.lookup(knot.identity)
    for predicate, column in _WITNESSED.items():
        if predicate(knot).holds:
            assert row.get(column) == "Y", f"{name}: {column} witnessed but KnotInfo says {row.get(column)!r}"


@pytest.mark.parametrize("name", NAMES)
def test_turaev_genus_bound_is_an_upper_bound(name):
    knot = knots.from_name(name)
    assert knots.turaev_genus_bound(knot) >= int(ki.lookup(knot.identity)["turaev_genus"])


def test_turaev_genus_is_zero_for_alternating_knots():
    for name in ("3_1", "4_1", "5_2", "7_4"):
        assert knots.turaev_genus_bound(knots.from_name(name)) == 0


def test_positive_but_not_a_positive_braid():
    """5_2 has a positive diagram but is not the closure of a positive braid."""
    knot = knots.from_name("5_2")
    assert knots.positivity(knot).holds
    assert not knots.positive_braid(knot).holds


def test_positivity_implies_strong_quasipositivity_and_quasipositivity():
    knot = knots.from_name("5_2")  # positive, not a positive braid, still strongly quasipositive
    assert knots.strongly_quasipositive(knot).holds
    assert knots.quasipositive(knot).holds
    figure_eight = knots.from_name("4_1")
    assert knots.strongly_quasipositive(figure_eight).for_the_knot is None


def test_adequacy_and_quasi_alternating_track_alternating():
    for name in ("3_1", "6_1", "7_4"):
        assert knots.adequacy(knots.from_name(name)).holds
        assert knots.quasi_alternating(knots.from_name(name)).holds
    assert not knots.adequacy(knots.from_name("8_19")).holds
    assert not knots.quasi_alternating(knots.from_name("8_19")).holds


def test_almost_alternating_recognises_one_switch_from_alternating():
    """The trefoil's Gauss code alternates; a code one crossing off it is almost-alternating."""
    alternating = (1, -2, 3, -1, 2, -3)
    assert _alternates(alternating)
    assert not _one_switch_from_alternating(alternating)
    one_off = (-1, -2, 3, 1, 2, -3)  # the same code with crossing 1 switched
    assert not _alternates(one_off)
    assert _one_switch_from_alternating(one_off)


def test_an_uncertified_diagram_leaves_the_property_open():
    """A diagram that is not a positive braid makes no negative claim: the knot property stays open."""
    assert knots.positive_braid(knots.from_name("5_2")).for_the_knot is None
