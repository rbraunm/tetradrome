# SPDX-License-Identifier: Apache-2.0

import database_knotinfo
import pytest

from tetradrome import bounds, knots
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.errors import TetradromeError

NAMES = [row["name"] for row in ki.rows()[1:2977:60]]


@pytest.mark.parametrize("name", NAMES)
def test_the_bounds_hold_knotinfo_s_values(name):
    """A bound on the wrong side of a tabulated value raises."""
    knot = knots.from_name(name)
    for quantity in (bounds.braid_index, bounds.arc_index, bounds.thurston_bennequin):
        assert quantity(knot, validate="off").tabulated is not None


@pytest.mark.parametrize("name,found,tabulated", [
    ("3_1", (2, 5, 1), (2, 5, 1)), ("4_1", (3, 6, -3), (3, 6, -3)),
    ("8_19", (3, 6, 5), (3, 7, 5)), ("10_139", (3, 9, 7), (3, 9, 7))])
def test_values(name, found, tabulated):
    """The arc index of 8_19 is one more than Kauffman's polynomial shows."""
    knot = knots.from_name(name)
    braid, arc, legendrian = (quantity(knot, validate="off") for quantity in (
        bounds.braid_index, bounds.arc_index, bounds.thurston_bennequin))
    assert (braid.least, arc.least, legendrian.greatest) == found
    assert (braid.tabulated, arc.tabulated, legendrian.tabulated) == tabulated


def test_a_knot_and_its_mirror_have_different_thurston_bennequin_numbers():
    left = knots.mirror(knots.from_name("3_1"))
    assert bounds.thurston_bennequin(left, validate="off").greatest == -6
    assert bounds.thurston_bennequin(left, validate="off").tabulated is None


def test_the_homfly_bound_is_not_the_braid_index():
    """9_42 is the first knot on which it falls short."""
    found = bounds.braid_index(knots.from_name("9_42"), validate="off")
    assert (found.least, found.tabulated) == (3, 4)
    assert not found.settled


def test_an_alternating_knot_s_arc_index_is_settled():
    found = bounds.arc_index(knots.from_name("7_6"), validate="off")
    assert found.settled and found.least == found.tabulated == 9


def test_a_bound_past_the_tabulated_value_raises():
    knot = knots.from_name("3_1")
    with pytest.raises(TetradromeError, match="at least 4 and at most 3"):
        bounds._bounded(knot, "n", [bounds.Bound(4, "a")], [bounds.Bound(3, "b")], None)
    with pytest.raises(TetradromeError, match="and 2 in KnotInfo"):
        bounds._bounded(knot, "n", [bounds.Bound(3, "a")], [], 2)


@pytest.mark.parametrize("name,least", [
    ("3_1", 1), ("5_1", 2), ("7_1", 3), ("8_19", 3), ("10_124", 4), ("4_1", 1)])
def test_unknotting_number_lower_bound(name, least):
    # u >= ceil(|sigma|/2), refined by |s|/2 and by the Nakanishi index (which gives 4_1 the exact
    # bound 1 where its zero signature and s give nothing); all <= KnotInfo's unknotting number.
    found = bounds.unknotting_number(knots.from_name(name), validate="off")
    assert found.least == least


def test_the_unknotting_bound_never_exceeds_knotinfo():
    rows = {r["name"]: r for r in database_knotinfo.link_list() if isinstance(r, dict)}
    for name in NAMES:
        found = bounds.unknotting_number(knots.from_name(name), validate="off")
        tabulated = str(rows[name].get("unknotting_number") or "").strip()
        if tabulated.isdigit():
            assert found.least <= int(tabulated), name


@pytest.mark.parametrize("name", ["3_1", "4_1", "6_2"])
def test_four_genus_bounds_bracket_knotinfo(name):
    """_bounded raises if a computed 4-genus bound falls outside KnotInfo's tabulated value."""
    knot = knots.from_name(name)
    for quantity in (bounds.smooth_four_genus, bounds.topological_four_genus):
        found = quantity(knot, validate="off")
        assert found.tabulated is not None


def test_the_trefoil_four_genus_is_one():
    found = bounds.smooth_four_genus(knots.from_name("3_1"), validate="off")
    assert found.least == 1 and found.greatest == 1 and found.settled  # tau below, Seifert genus above


@pytest.mark.parametrize("name", ["3_1", "6_2"])
def test_concordance_genus_is_bounded_between_the_four_genus_and_the_seifert_genus(name):
    # KnotInfo does not tabulate every concordance genus, so check the bracket, not its value.
    knot = knots.from_name(name)
    for quantity in (bounds.smooth_concordance_genus, bounds.topological_concordance_genus):
        found = quantity(knot, validate="off")
        assert found.least is not None and found.greatest is not None
        assert found.least <= found.greatest


def test_the_trefoil_concordance_genus_is_one():
    found = bounds.smooth_concordance_genus(knots.from_name("3_1"), validate="off")
    assert found.least == 1 and found.greatest == 1 and found.settled  # g_4 below, Seifert genus above


def test_the_double_branched_cover_obstruction_to_unknotting_one():
    forbids = bounds._double_branched_cover_forbids_unknotting_one
    assert forbids(knots.from_name("8_18").pd_code)   # H_1 = Z/3 + Z/15, not cyclic
    assert forbids(knots.from_name("5_1").pd_code)    # cyclic Z/5 but no generator of self-linking +-2/5
    assert not forbids(knots.from_name("3_1").pd_code)   # u = 1
    assert not forbids(knots.from_name("4_1").pd_code)   # u = 1


def test_the_montesinos_obstruction_bounds_the_unknotting_number_below():
    # 5_1 has cyclic double-cover homology whose linking form forbids a single crossing change,
    # so its unknotting number is at least two (it is exactly two).
    found = bounds.unknotting_number(knots.from_name("5_1"), validate="off")
    assert found.least >= 2
    assert any("double branched cover" in bound.theorem for bound in found.below)


from math import ceil as _ceil   # noqa: F401  (crosscap test helpers below)

from tetradrome.bounds import _crosscap_bounds, _is_two_bridge_torus, crosscap_number
from tetradrome.diagrams.reduction import reduced
from tetradrome.diagrams.oriented import OrientedDiagram as _OrientedDiagram
from tetradrome.fourmanifolds.branched_double_covers import is_alternating as _is_alternating
from tetradrome.invariants import seifert as _seifert
from tetradrome.invariants.jones import jones_polynomial as _jones_polynomial

_CROSSCAP_NAMES = [row["name"] for row in ki.rows()[1:2977:25]]


def _crosscap_tabulated(name):
    value = str(ki.lookup(knots.from_name(name).identity).get("crosscap_number", "")).strip()
    return int(value) if value.isdigit() else None


def _crosscap_direct(name):
    """The crosscap bounds computed straight from the Seifert form (no scheduler), for speed."""
    knot = knots.from_name(name)
    pd = reduced(knot.pd_code)
    alexander = _seifert.alexander_polynomial(_seifert.nonsingular(_seifert.seifert_matrix_from_pd(pd)))
    alternating = _is_alternating(pd)
    jones_value = (_jones_polynomial(pd)
                   if alternating and not _is_two_bridge_torus(alexander) else None)
    genus = _OrientedDiagram.from_pd(pd).genus if pd else 0
    return _crosscap_bounds(knot, alexander, jones_value, genus, _crosscap_tabulated(name), alternating)


@pytest.mark.parametrize("name", [n for n in _CROSSCAP_NAMES if _crosscap_tabulated(n) is not None])
def test_crosscap_bounds_hold_knotinfo_s_values(name):
    """A bound on the wrong side of KnotInfo's crosscap number raises inside _bounded."""
    found = _crosscap_direct(name)
    assert found.least <= found.tabulated <= found.greatest


def test_crosscap_number_values_via_the_public_function():
    torus = crosscap_number(knots.from_name("3_1"), validate="off")   # (2,3) torus -> 1
    assert torus.settled and torus.least == 1
    figure_eight = crosscap_number(knots.from_name("4_1"), validate="off")
    assert figure_eight.settled and figure_eight.least == 2   # Kalfagianni-Lee settles it


def test_two_bridge_torus_detection():
    assert _is_two_bridge_torus([1, -1, 1])           # 3_1 = T(2,3)
    assert _is_two_bridge_torus([1, -1, 1, -1, 1])    # 5_1 = T(2,5)
    assert not _is_two_bridge_torus([1, -3, 1])       # 4_1
    assert not _is_two_bridge_torus([2, -5, 2])       # 6_1


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_1", "5_2", "6_1", "7_4", "8_15"])
def test_crossing_number_of_an_alternating_knot_is_settled_by_the_jones_span(name):
    found = bounds.crossing_number(knots.from_name(name), validate="off")
    assert found.settled                       # alternating: the Jones span meets the diagram count
    assert found.least == found.tabulated       # and equals the tabulated crossing number
    assert found.least == int(name.split("_")[0])


@pytest.mark.parametrize("name", ["8_19", "8_20", "9_42", "10_124"])
def test_crossing_number_brackets_a_non_alternating_knot(name):
    found = bounds.crossing_number(knots.from_name(name), validate="off")
    assert found.tabulated == int(name.split("_")[0])
    assert found.least <= found.tabulated <= found.greatest   # the Jones span never overshoots
    assert found.greatest == found.tabulated                  # the minimal diagram realizes it


_CROSSING_NAMES = [row["name"] for row in ki.rows()[1:2000:90]]


@pytest.mark.parametrize("name", _CROSSING_NAMES)
def test_the_jones_span_never_exceeds_the_crossing_number(name):
    found = bounds.crossing_number(knots.from_name(name), validate="off")
    if found.tabulated is not None:
        assert found.least <= found.tabulated
        assert found.greatest >= found.tabulated


def test_the_nakanishi_index_bounds_the_unknotting_number_of_a_zero_signature_knot():
    # 8_18 is amphichiral (signature and s are 0), so only the Nakanishi index gives a bound:
    # its Alexander module needs two generators, so u >= 2, which is exact (KnotInfo u = 2).
    found = bounds.unknotting_number(knots.from_name("8_18"), validate="off")
    assert found.least >= 2
    assert any("Nakanishi" in bound.theorem for bound in found.below)
    assert found.least <= found.tabulated


@pytest.mark.parametrize("name,crossing_found", [
    ("3_1", True), ("4_1", True), ("6_1", True), ("7_2", True),   # unknotting number one
    ("5_1", False), ("7_1", False), ("8_19", False)])             # unknotting number two or more
def test_unknotting_one_certificate_is_sound_and_one_sided(name, crossing_found):
    certificate = bounds.unknotting_one_certificate(knots.from_name(name), validate="off")
    assert certificate.certified == crossing_found
    if crossing_found:
        # a crossing of the reduced diagram was found whose change is the unknot
        assert certificate.crossing is not None
    else:
        # no false certification: a knot of unknotting number >= 1 has no unknotting crossing here
        assert certificate.crossing is None


@pytest.mark.parametrize("name,least", [
    ("3_1", 1), ("5_1", 2), ("7_1", 3), ("4_1", 1), ("8_18", 2)])
def test_algebraic_unknotting_number_lower_bound(name, least):
    # u_a >= ceil(|sigma|/2), refined by the Nakanishi index (which gives 8_18 its bound of 2
    # where the signature is zero); all <= KnotInfo's algebraic unknotting number.
    found = bounds.algebraic_unknotting_number(knots.from_name(name), validate="off")
    assert found.least == least
    if found.tabulated is not None:
        assert found.least <= found.tabulated


_ALGEBRAIC_UNKNOTTING_NAMES = [row["name"] for row in ki.rows()[1:1400:60]]


@pytest.mark.parametrize("name", _ALGEBRAIC_UNKNOTTING_NAMES)
def test_the_algebraic_unknotting_bound_never_exceeds_knotinfo(name):
    found = bounds.algebraic_unknotting_number(knots.from_name(name), validate="off")
    if found.tabulated is not None:
        assert found.least <= found.tabulated


def test_the_smooth_4d_crosscap_of_the_trefoil_is_settled_at_one():
    # 3_1 = T(2,3): not slice gives gamma_4 >= 1, its 3d crosscap number 1 gives <= 1, so settled
    found = bounds.smooth_4d_crosscap_number(knots.from_name("3_1"), validate="off")
    assert found.least == 1 and found.greatest == 1 and found.settled
    assert found.tabulated == 1


def test_the_golla_marengon_bound_fires_for_the_3_4_torus_knot():
    # 8_19 = T(3,4): the correction-term bound gives gamma_4 >= 1 from sigma and the V_i
    found = bounds.smooth_4d_crosscap_number(knots.from_name("8_19"), validate="off")
    assert found.least >= 1
    assert any("Golla-Marengon" in bound.theorem for bound in found.below)


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_1", "8_19", "10_124", "7_4", "9_42"])
def test_smooth_4d_crosscap_brackets_knotinfo(name):
    found = bounds.smooth_4d_crosscap_number(knots.from_name(name), validate="off")
    if found.tabulated is not None:
        if found.least is not None:
            assert found.least <= found.tabulated
        if found.greatest is not None:
            assert found.greatest >= found.tabulated


_FOUR_D_CROSSCAP_NAMES = [row["name"] for row in ki.rows()[1:1500:160]]


@pytest.mark.parametrize("name", _FOUR_D_CROSSCAP_NAMES)
def test_the_4d_crosscap_bounds_never_cross_knotinfo(name):
    for quantity in (bounds.smooth_4d_crosscap_number, bounds.topological_4d_crosscap_number):
        found = quantity(knots.from_name(name), validate="off")
        if found.tabulated is not None:
            if found.least is not None:
                assert found.least <= found.tabulated
            if found.greatest is not None:
                assert found.greatest >= found.tabulated


@pytest.mark.parametrize("name,least", [
    ("3_1", 2), ("4_1", 2), ("5_1", 4), ("8_19", 6), ("10_124", 8)])
def test_double_slice_genus_is_at_least_twice_the_four_genus(name, least):
    # g_ds >= 2 g_4; for these torus/twist knots the 4-genus is sharp so this is twice it.
    found = bounds.double_slice_genus(knots.from_name(name), validate="off")
    assert found.least == least
    if found.tabulated is not None:
        assert found.least <= found.tabulated


_DOUBLE_SLICE_NAMES = [row["name"] for row in ki.rows()[1:1500:130]]


@pytest.mark.parametrize("name", _DOUBLE_SLICE_NAMES)
def test_double_slice_lower_bound_never_exceeds_knotinfo(name):
    found = bounds.double_slice_genus(knots.from_name(name), validate="off")
    if found.tabulated is not None and found.least is not None:
        assert found.least <= found.tabulated
