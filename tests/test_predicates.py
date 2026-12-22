# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import knots
from tetradrome.backends import knotinfo_backend as ki

NAMES = [row["name"] for row in ki.rows()[1:2977:25]]


@pytest.mark.parametrize("name", NAMES)
def test_the_predicates_agree_with_knotinfo_on_its_diagram(name):
    knot = knots.from_name(name)
    row = ki.lookup(name)
    assert knots.adequacy(knot).holds is (row["adequate"] == "Y")
    bound = knots.turaev_genus_bound(knot)
    tabulated = row["turaev_genus"]
    if tabulated not in ("", "[1,2]"):
        assert bound >= int(tabulated)
    # KnotInfo's diagram is all-positive exactly for the knots it marks positive.
    assert knots.positivity(knot).holds is (row["positive"] == "Y")


def test_adequacy_certifies_only_in_the_affirmative():
    # An alternating knot's reduced diagram is adequate, so the knot is.
    adequate = knots.adequacy(knots.from_name("6_2"))
    assert adequate.holds and adequate.for_the_knot is True
    # 8_19 is A-adequate only; not knowing it is adequate from this diagram leaves the knot open.
    inadequate = knots.adequacy(knots.from_name("8_19"))
    assert not inadequate.holds and inadequate.for_the_knot is None and "all-A" in inadequate.detail


def test_a_positive_certificate_and_an_open_verdict():
    trefoil = knots.positivity(knots.from_name("3_1"))
    assert trefoil.holds and trefoil.for_the_knot is True
    figure_eight = knots.positivity(knots.from_name("4_1"))
    # The figure eight is amphichiral, not positive; its diagram is not all one sign.
    assert not figure_eight.holds and figure_eight.for_the_knot is None


def test_the_mirror_of_a_positive_diagram_is_negative():
    detail = knots.positivity(knots.mirror(knots.from_name("3_1"))).detail
    assert "mirror image is positive" in detail


def test_alternating_knots_have_turaev_genus_zero():
    for name in ("4_1", "5_2", "7_4", "8_15"):
        assert knots.turaev_genus_bound(knots.from_name(name)) == 0
    # 8_19 is not alternating; its Turaev genus is 1.
    assert knots.turaev_genus_bound(knots.from_name("8_19")) == 1


def test_the_unknot():
    unknot = knots.NormalizedDiagram(pd_code=(), source_notation="pd")
    assert knots.adequacy(unknot).holds
    assert knots.turaev_genus_bound(unknot) == 0
    assert knots.positivity(unknot).holds
