# SPDX-License-Identifier: Apache-2.0

from fractions import Fraction

import pytest

import database_knotinfo
from tetradrome import knots
from tetradrome.algebra.polynomial_smith import invariant_factors, laurent_nonunit_count


def test_smith_invariant_factors():
    # diag(t - 1, (t - 1)(t + 1)); both are non-monomials.
    matrix = [[[Fraction(-1), Fraction(1)], []], [[], [Fraction(-1), Fraction(0), Fraction(1)]]]
    assert laurent_nonunit_count(matrix) == 2
    # a monomial t is a unit of Q[t, 1/t].
    assert laurent_nonunit_count([[[Fraction(0), Fraction(1)]]]) == 0
    # a cyclic presentation reduces to one non-monomial factor.
    cyclic = [[[Fraction(-1), Fraction(1)], [Fraction(1)]], [[], [Fraction(-1), Fraction(1)]]]
    assert laurent_nonunit_count(cyclic) == 1


@pytest.mark.parametrize("name,bound", [
    ("3_1", 1), ("4_1", 1), ("6_1", 1), ("8_18", 2), ("9_40", 2), ("9_35", 1)])
def test_nakanishi_bound_values(name, bound):
    # 8_18 and 9_40 have Nakanishi index 2; 9_35 has index 2 but the rational bound is 1.
    assert knots.nakanishi_lower_bound(knots.from_name(name)) == bound


def test_the_bound_can_fall_below_the_integral_index():
    # 9_35's Alexander module is cyclic over Q but needs two generators over Z.
    import database_knotinfo
    rows = {r["name"]: r for r in database_knotinfo.link_list() if isinstance(r, dict)}
    assert knots.nakanishi_lower_bound(knots.from_name("9_35")) == 1
    assert str(rows["9_35"]["nakanishi_index"]).strip() == "2"


def test_the_bound_never_exceeds_knotinfo():
    rows = {r["name"]: r for r in database_knotinfo.link_list() if isinstance(r, dict)}
    checked = exact = 0
    for name in [r["name"] for r in database_knotinfo.link_list()
                 if isinstance(r, dict) and r.get("category") in ("3", "4", "5", "6", "7", "8")
                 and r.get("name") != "0_1"]:
        tabulated = str(rows[name].get("nakanishi_index") or "").strip()
        if not tabulated:
            continue
        bound = knots.nakanishi_lower_bound(knots.from_name(name))
        if tabulated.startswith("["):
            ceiling = max(int(x) for x in tabulated.strip("[]").replace(";", " ").split())
        else:
            ceiling = int(tabulated)
        assert bound <= ceiling, name
        checked += 1
        exact += bound == ceiling
    assert checked > 30 and exact > 30
