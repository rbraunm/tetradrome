# SPDX-License-Identifier: Apache-2.0

import random

import pytest

from tetradrome import catalog, knots
from tetradrome.algebra.factoring import factored, times
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.concordance import obstruction_profile, satisfies_fox_milnor
from tetradrome.diagrams import OrientedDiagram
from tetradrome.diagrams.reduction import reduced
from tetradrome.errors import TetradromeError, UnknownKnot
from tetradrome.invariants.seifert import (
    alexander_polynomial,
    canonical_alexander,
    nonsingular,
    seifert_matrix_from_pd,
)
from tetradrome.reports import four_genus_report, profile_conclusion, profile_table


def _product(factors):
    p = [1]
    for factor, multiplicity in factors:
        for _ in range(multiplicity):
            p = times(p, factor)
    return p


def test_factoring_random_products():
    source = random.Random(3)
    for _ in range(80):
        chosen = [([source.randint(-6, 6) or 1 for _ in range(source.randint(1, 5))]
                   + [source.choice([1, 1, 2, 3])], source.choice([1, 1, 2]))
                  for _ in range(source.randint(1, 4))]
        p = _product(chosen)
        found = factored(p)
        rebuilt = _product(found)
        assert len(rebuilt) == len(p)
        assert all(a * rebuilt[-1] == b * p[-1] for a, b in zip(p, rebuilt))
        assert sum(m for _, m in found) >= sum(m for _, m in chosen)


@pytest.mark.parametrize("p,factors", [
    ([1, 0, 0, 0, 1], [([1, 0, 0, 0, 1], 1)]),          # splits mod every prime
    ([1, 0, -10, 0, 1], [([1, 0, -10, 0, 1], 1)]),      # so does this one
    ([-1, 0, 0, 0, 0, 0, 1], [([-1, 1], 1), ([1, 1], 1), ([1, -1, 1], 1), ([1, 1, 1], 1)]),
    ([4, -12, 9], [([-2, 3], 2)]),
])
def test_factoring_known_polynomials(p, factors):
    assert factored(p) == factors


@pytest.mark.parametrize("name,expected", [
    ("6_1", True), ("8_8", True), ("3_1", False), ("4_1", False), ("8_1", False), ("11n_34", True)])
def test_fox_milnor(name, expected):
    assert satisfies_fox_milnor(
        canonical_alexander(ki.known_answer(name, "alexander_polynomial"))) is expected


def test_no_topologically_slice_knot_fails_fox_milnor():
    slices = [row["name"] for row in ki.rows()
              if row.get("topological_four_genus") == "0" and row["name"] != "0_1"]
    assert len(slices) > 150
    assert all(satisfies_fox_milnor(canonical_alexander(ki.known_answer(name, "alexander_polynomial")))
               for name in slices)


@pytest.mark.parametrize("name,topological,smooth", [
    ("6_1", 0, 0), ("4_1", 1, 1), ("3_1", 1, 1), ("8_19", 3, 3), ("11n_34", 0, 0), ("11n_42", 0, 0)])
def test_profiles_of_table_knots(name, topological, smooth):
    profile = obstruction_profile(knots.from_name(name), validate="off")
    assert profile.topological_four_genus_at_least == topological
    assert profile.smooth_four_genus_at_least == smooth
    assert profile.all_vanish is (smooth == 0)
    assert profile.tabulated_smooth is not None
    assert len(profile_table(profile).splitlines()) == 2 + len(profile.obstructions)


def test_a_vanishing_profile_is_not_called_slice():
    text = profile_conclusion(obstruction_profile(knots.from_name("11n_34"), validate="off"))
    assert "does not show that it is slice" in text


def test_nu_of_the_mirror_counts():
    """Both trefoils have 4-genus one, whichever of nu(K), nu(-K) shows it."""
    for word in ([1, 1, 1], [-1, -1, -1]):
        profile = obstruction_profile(knots.from_braid(word), validate="off")
        (entry,) = [o for o in profile.obstructions if o.name == "nu"]
        assert entry.four_genus_at_least == 1
        assert profile.tabulated_smooth is None


def test_a_bound_above_knotinfo_s_value_raises(monkeypatch):
    from tetradrome import concordance

    monkeypatch.setattr(concordance, "_tabulated", lambda knot, column: (0, 0))
    with pytest.raises(TetradromeError, match="at most 0 in KnotInfo"):
        obstruction_profile(knots.from_name("3_1"), validate="off")


def test_catalog():
    assert catalog.names() == ["14n19265", "piccirillo_conway_sibling"]
    sibling = catalog.get("piccirillo_conway_sibling")
    assert sibling.crossing_number == 55
    assert reduced(sibling.pd_code) and "arXiv:1808.02923" in catalog.entry(
        "piccirillo_conway_sibling").source
    with pytest.raises(UnknownKnot, match="not in the catalog"):
        catalog.get("no_such_knot")


def test_the_sibling_has_the_alexander_polynomial_of_the_conway_knot():
    """A knot's 0-surgery determines its Alexander polynomial."""
    pd = reduced(catalog.get("piccirillo_conway_sibling").pd_code)
    matrix = seifert_matrix_from_pd(pd)
    assert len(matrix) == 2 * OrientedDiagram.from_pd(pd).genus
    assert alexander_polynomial(nonsingular(matrix)) == (1,)


def test_the_published_khovanov_homology_is_a_knot_s():
    ranks = {(h, q): r for h, row in catalog.PICCIRILLO_KHOVANOV.items() for q, r in row.items()}
    assert sum(ranks.values()) == 264
    # At q = 1 the Euler characteristic is 2 V(1) = 2.
    assert sum((-1) ** h * r for (h, _), r in ranks.items()) == 2


def test_four_genus_report_bounds_each_category_and_shows_knotinfo():
    profile = obstruction_profile(knots.from_name("8_19"), validate="off")
    text = four_genus_report(profile)
    assert "### Smooth 4-genus" in text and "### Topological 4-genus" in text
    assert f"At least **{profile.smooth_four_genus_at_least}**" in text
    assert "`rasmussen_s`" in text and "Rasmussen" in text
    # KnotInfo records 8_19's smooth 4-genus as 3.
    assert "KnotInfo records 3" in text.split("### Smooth")[1]


def test_four_genus_report_of_a_knot_with_no_obstruction():
    text = four_genus_report(obstruction_profile(knots.from_name("11n_34"), validate="off"))
    assert text.count("At least **0**") == 2


from tetradrome.concordance import slice_status


def test_slice_status_rules_out_the_trefoil():
    verdict = slice_status(knots.from_name("3_1"), validate="off")
    assert verdict.topologically_slice is False and verdict.smoothly_slice is False
    assert "signature_function" in verdict.obstructed_by


def test_slice_status_is_undetermined_for_a_slice_knot():
    # 6_1 is slice, so every obstruction vanishes and neither sliceness is ruled out.
    verdict = slice_status(knots.from_name("6_1"), validate="off")
    assert verdict.topologically_slice is None and verdict.smoothly_slice is None
    assert verdict.obstructed_by == ()


import math
from types import SimpleNamespace

from tetradrome.concordance import _algebraic_order, algebraic_concordance_order
from tetradrome.invariants.signature_function import signature_function

_ORDER_NAMES = [row["name"] for row in ki.rows()[1:2977:20]]


def _knotinfo_order(name):
    value = str(ki.lookup(knots.from_name(name).identity).get("algebraic_concordance_order")).strip()
    return math.inf if value in ("infty", "infinity") else (int(value) if value in ("1", "2", "4")
                                                             else None)


@pytest.mark.parametrize("name", [n for n in _ORDER_NAMES if _knotinfo_order(n) is not None])
def test_algebraic_concordance_order_matches_knotinfo(name):
    """A broad sweep, computed directly (no scheduler) from the Seifert form for speed."""
    expected = _knotinfo_order(name)
    v = nonsingular(seifert_matrix_from_pd(reduced(knots.from_name(name).pd_code)))
    from tetradrome.invariants import seifert
    try:
        got = _algebraic_order(name, seifert.signature(v), signature_function(v),
                               alexander_polynomial(v), seifert.determinant(v))
    except TetradromeError:
        assert expected in (2, 4)   # the genuine 2-or-4 case the p-adic step would settle
    else:
        assert got == expected


def test_algebraic_concordance_order_values():
    order = lambda name: algebraic_concordance_order(knots.from_name(name), validate="off")
    assert order("3_1") == math.inf     # nonzero signature
    assert order("4_1") == 2            # symmetric odd factor, no p = 3 mod 4 in the determinant
    assert order("6_1") == 1            # reciprocal-pair factors, no symmetric odd factor
    assert order("7_7") == 4            # p = 3 mod 4 to an odd power in the determinant


def test_the_two_or_four_case_refuses_rather_than_guess():
    with pytest.raises(TetradromeError, match="2 or 4"):
        algebraic_concordance_order(knots.from_name("10_10"), validate="off")


def test_a_signature_only_at_a_root_is_not_infinite_order():
    """The degenerate value at a root (point.at) is not a concordance signature; only arcs count."""
    at_a_root = [SimpleNamespace(before=0, at=4, after=0)]
    assert _algebraic_order("x", 0, at_a_root, [2, -5, 2], 9) == 1          # 6_1-shaped
    on_an_arc = [SimpleNamespace(before=0, at=0, after=2)]
    assert _algebraic_order("x", 0, on_an_arc, [2, -5, 2], 9) == math.inf   # a real arc signature


def test_algebraic_order_logic_by_branch():
    assert _algebraic_order("x", -2, [], [1, -1, 1], 3) == math.inf   # nonzero ordinary signature
    assert _algebraic_order("x", 0, [], [2, -5, 2], 9) == 1           # no symmetric odd factor
    assert _algebraic_order("x", 0, [], [1, -3, 1], 5) == 2           # symmetric odd, det 5
    assert _algebraic_order("x", 0, [], [1, -1, 1], 3) == 4           # symmetric odd, det 3 (3 mod 4)


from tetradrome.concordance import ConcordanceOrder, concordance_order

_CONCORDANCE_ORDER_NAMES = [n for n in (row["name"] for row in ki.rows()[1:2977:150])
                            if _knotinfo_order(n) is not None]


def test_concordance_order_is_the_algebraic_order_as_a_lower_bound():
    smooth = lambda name: concordance_order(knots.from_name(name), "smooth", validate="off")
    assert smooth("3_1").infinite and smooth("3_1").at_least == math.inf
    assert smooth("4_1").at_least == 2 and not smooth("4_1").infinite
    assert smooth("6_1").at_least == 1 and not smooth("6_1").infinite
    assert smooth("7_7").at_least == 4 and not smooth("7_7").infinite


def test_concordance_order_falls_back_to_two_for_the_unsettled_algebraic_case():
    order = concordance_order(knots.from_name("10_10"), validate="off")
    assert order.at_least == 2 and not order.infinite


def test_concordance_order_covers_both_categories():
    for category in ("smooth", "topological"):
        order = concordance_order(knots.from_name("4_1"), category, validate="off")
        assert isinstance(order, ConcordanceOrder)
        assert order.category == category and order.at_least == 2


def test_concordance_order_rejects_an_unknown_category():
    with pytest.raises(ValueError):
        concordance_order(knots.from_name("3_1"), "exotic", validate="off")


@pytest.mark.parametrize("name", _CONCORDANCE_ORDER_NAMES)
def test_concordance_order_never_exceeds_knotinfos_order(name):
    """The algebraic lower bound must not contradict KnotInfo's tabulated concordance order."""
    order = concordance_order(knots.from_name(name), "smooth", validate="off")
    tabulated = order.tabulated
    if tabulated is None:
        return
    upper = tabulated[1] if isinstance(tabulated, tuple) else tabulated
    if order.infinite:
        assert upper == math.inf
    else:
        assert order.at_least <= upper
