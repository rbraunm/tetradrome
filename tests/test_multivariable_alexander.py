# SPDX-License-Identifier: Apache-2.0

import itertools
import re

import pytest

import database_knotinfo
from tetradrome import knots
from tetradrome.algebra import laurent
from tetradrome.diagrams import pd as pd_module
from tetradrome.invariants import seifert
from tetradrome.invariants.multivariable_alexander import alexander_matrix, multivariable_alexander


def _link_rows():
    out = []
    for r in database_knotinfo.link_list(proper_links=True):
        if not (isinstance(r, dict) and r.get("name") not in (None, "Name") and r.get("pd_notation_vector") and r.get("multivariable_alexander")):
            continue
        out.append(r)
    return out


def _pd(vector):
    numbers = [int(x) for x in re.findall(r"-?\d+", vector)]
    return pd_module.normalize(tuple(tuple(numbers[i:i + 4]) for i in range(0, len(numbers), 4)))


def _parse(text, variables):
    text = text.replace(" ", "").replace("(", "").replace(")", "")
    poly: dict = {}
    for term in re.findall(r"[+-]?[^+-]+", text):
        sign = -1 if term[0] == "-" else 1
        exponents = [0] * variables
        coefficient = 1
        for factor in term.lstrip("+-").split("*"):
            match = re.fullmatch(r"t(\d+)(?:\^(-?\d+))?", factor)
            if match:
                exponents[int(match.group(1)) - 1] += int(match.group(2) or 1)
            elif factor:
                coefficient *= int(factor)
        exponents = tuple(exponents)
        poly[exponents] = poly.get(exponents, 0) + sign * coefficient
    return {m: c for m, c in poly.items() if c}


def _classes(poly, variables):
    """Every form under permuting the variables and inverting any subset: the invariant content,
    since a component's orientation and the components' order are conventions."""
    forms = set()
    for permutation in itertools.permutations(range(variables)):
        for flip in range(1 << variables):
            turned = {}
            for monomial, coefficient in poly.items():
                exponents = tuple(-monomial[permutation[i]] if flip >> i & 1 else monomial[permutation[i]]
                                  for i in range(variables))
                turned[exponents] = coefficient
            forms.add(frozenset(laurent.normalized(turned).items()))
    return forms


ROWS = _link_rows()
SAMPLE = ROWS[::80]


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_2", "8_19", "10_124"])
def test_a_knot_s_is_its_one_variable_alexander(name):
    pd = knots.from_name(name).pd_code
    mine = multivariable_alexander(pd)
    from tetradrome.diagrams.reduction import reduced

    one_variable = seifert.alexander_polynomial(
        seifert.nonsingular(seifert.seifert_matrix_from_pd(reduced(pd))))
    expected = laurent.normalized({(i,): c for i, c in enumerate(one_variable)})
    assert laurent.normalized(mine) == expected


def test_every_row_of_the_alexander_matrix_vanishes_under_the_component_weights():
    pd = _pd(next(r["pd_notation_vector"] for r in ROWS if r["name"] == "L6a5{0,0}"))
    rows, arc_component = alexander_matrix(pd)
    variables = max(arc_component.values()) + 1
    for row in rows:
        total = laurent.zero()
        for column, entry in enumerate(row):
            weight = laurent.add(laurent.variable(arc_component[column], variables),
                                 laurent.constant(-1, variables))
            total = laurent.add(total, laurent.multiply(entry, weight))
        assert total == {}


@pytest.mark.parametrize("row", SAMPLE, ids=[r["name"] for r in SAMPLE])
def test_links_match_linkinfo_up_to_orientation_and_order(row):
    variables = int(row["components"])
    mine = multivariable_alexander(_pd(row["pd_notation_vector"]))
    expected = _parse(row["multivariable_alexander"], variables)
    assert _classes(mine, variables) & _classes(expected, variables)


def test_the_hopf_link():
    # Both orientations of the Hopf link have trivial multivariable Alexander polynomial.
    for word in ([-1, -1], [1, 1]):
        pd = knots.link_from_braid(word).pd_code
        assert multivariable_alexander(pd) == {(0, 0): 1}


def test_the_whole_table_agrees():
    checked = matched = 0
    for row in ROWS:
        variables = int(row["components"])
        mine = multivariable_alexander(_pd(row["pd_notation_vector"]))
        expected = _parse(row["multivariable_alexander"], variables)
        checked += 1
        matched += bool(_classes(mine, variables) & _classes(expected, variables))
    assert checked > 4000 and matched == checked
