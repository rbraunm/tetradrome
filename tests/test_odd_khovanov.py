# SPDX-License-Identifier: Apache-2.0

import shutil

import pytest

from tetradrome import invariants, knots
from tetradrome.algebra import integral_complex
from tetradrome.backends import khovanov_groups
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.diagrams.morse import morse_diagram
from tetradrome.diagrams.reduction import reduced
from tetradrome.engines.khovanov import odd
from tetradrome.engines.khovanov.scan import khovanov_ranks

SMALL = [row["name"] for row in ki.rows() if row["category"] in ("3", "4", "5", "6", "7", "8")]
WORDS = [[1, -2, 1, 1, -2, -2], [1, 1, 1, 2, -1, 2], [1, 2, 3, -2, 1, 2, -3, 2, 2]]


@pytest.mark.parametrize("name", SMALL)
def test_the_table(name):
    assert odd.reduced_odd_khovanov(knots.from_name(name).pd_code) == ki.known_answer(
        name, "reduced_integral_odd_khovanov_homology")


@pytest.mark.parametrize("word", WORDS + [[1] * 5, [1, 2] * 4])
def test_modulo_two_it_is_the_even_theory(word):
    pd = knots.from_braid(word).pd_code
    assert khovanov_groups.over_f2(odd.reduced_odd_khovanov(pd)) == khovanov_ranks(
        morse_diagram(reduced(pd)), 2, reduced=True)


def test_torsion_tells_it_from_the_even_theory():
    pd = knots.from_name("8_19").pd_code
    orders = [{order for _, found in groups.values() for order in found} for groups in (
        odd.reduced_odd_khovanov(pd), ki.known_answer("8_19", "reduced_integral_khovanov_homology"))]
    assert 3 in orders[0] and 3 not in orders[1]


def test_the_mirror_is_dual():
    knot = knots.from_name("8_19")
    dual: dict = {}
    for (h, q), (free, orders) in odd.reduced_odd_khovanov(knot.pd_code).items():
        if free:
            dual[-h, -q] = (free, dual.get((-h, -q), (0, ()))[1])
        if orders:
            dual[1 - h, -q] = (dual.get((1 - h, -q), (0, ()))[0], orders)
    assert odd.reduced_odd_khovanov(knots.mirror(knot).pd_code) == dual


def test_the_unknot():
    assert odd.reduced_odd_khovanov(()) == {(0, 0): (1, ())}


def test_two_mutants_agree():
    """Odd homology does not see mutation (Bloom), and even homology over F2 does not either."""
    values = [ki.known_answer(name, "reduced_integral_odd_khovanov_homology")
              for name in ("11n_34", "11n_42")]
    assert values[0] == values[1]


def test_integral_homology_of_small_complexes():
    # Z --2--> Z, and the cellular cochains of RP^2: Z --0--> Z --2--> Z.
    assert integral_complex.homology({"a": 0, "b": 1}, {"a": {"b": 2}}) == {1: (0, (2,))}
    assert integral_complex.homology({"a": 0, "b": 1, "c": 2}, {"b": {"c": 2}}) == {
        0: (1, ()), 2: (0, (2,))}
    # 12 splits into its prime powers; a unit cancels.
    assert integral_complex.homology({"a": 0, "b": 1, "c": 0, "d": 1},
                                     {"a": {"b": 12, "d": 1}, "c": {"d": 1}}) == {1: (0, (3, 4))}


@pytest.mark.skipif(shutil.which("knotjob") is None, reason="knotjob not on PATH")
@pytest.mark.parametrize("name", ["4_1", "8_19", "9_42"])
def test_knotjob_agrees(name):
    result = invariants.compute(knots.from_name(name), "reduced_integral_odd_khovanov_homology")
    assert result.validation.verdict("knotjob") == "pass"
    assert result.validation.verdict("knotinfo") == "pass"
