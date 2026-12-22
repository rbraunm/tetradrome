# SPDX-License-Identifier: Apache-2.0

import random

import pytest

from tetradrome import catalog, invariants, knots
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.diagrams.morse import morse_diagram
from tetradrome.diagrams.reduction import reduced
from tetradrome.engines import skein
from tetradrome.invariants import seifert
from tetradrome.invariants.jones import jones_by_scan, jones_polynomial
from tetradrome.invariants.skein_polynomials import (
    homfly_polynomial,
    kauffman_polynomial,
    q_from_kauffman,
)

NAMES = [row["name"] for row in ki.rows() if row["category"] in ("3", "4", "5", "6", "7", "8")]
LARGER = ["9_42", "10_132", "10_161", "11a_100", "11n_34", "12a_1202", "12n_242", "12n_888"]


def _morse(name):
    return morse_diagram(reduced(knots.from_name(name).pd_code))


def _closes_to_a_knot(word, strands):
    order = list(range(strands))
    for generator in word:
        at = abs(generator) - 1
        order[at], order[at + 1] = order[at + 1], order[at]
    strand, length = order[0], 1
    while strand:
        strand, length = order[strand], length + 1
    return length == strands


@pytest.fixture(scope="module")
def random_knots():
    """Morse presentations of random closed braids on three to six strands."""
    source, found = random.Random(5), []
    while len(found) < 25:
        strands = source.randint(3, 6)
        word = [source.choice([1, -1]) * source.randint(1, strands - 1)
                for _ in range(source.randint(8, 20))]
        if _closes_to_a_knot(word, strands):
            pd = reduced(knots.from_braid(word).pd_code)
            if pd:
                found.append(pd)
    return found


@pytest.mark.parametrize("name", NAMES + LARGER)
def test_the_polynomials_are_knotinfo_s(name):
    morse = _morse(name)
    kauffman = kauffman_polynomial(morse)
    assert homfly_polynomial(morse) == ki.known_answer(name, "homfly_polynomial")
    assert kauffman == ki.known_answer(name, "kauffman_polynomial")
    assert q_from_kauffman(kauffman) == ki.known_answer(name, "q_polynomial")
    assert jones_by_scan(morse) == ki.known_answer(name, "jones_polynomial")


def test_the_right_handed_trefoil():
    morse = _morse("3_1")
    assert homfly_polynomial(morse) == {(2, 0): 2, (4, 0): -1, (2, 2): 1}
    assert kauffman_polynomial(morse) == {
        (-4, 0): -1, (-2, 0): -2, (-5, 1): 1, (-3, 1): 1, (-4, 2): 1, (-2, 2): 1}


def test_the_unknot():
    morse = morse_diagram(())
    assert homfly_polynomial(morse) == kauffman_polynomial(morse) == {(0, 0): 1}
    assert jones_by_scan(morse) == (0, (1,))


def _collected(terms):
    total: dict = {}
    for power, c in terms:
        total[power] = total.get(power, 0) + c
    return {power: c for power, c in total.items() if c}


def _difference_power(z, plus):
    """(x + plus / x)^z as {exponent: coefficient}."""
    p = {0: 1}
    for _ in range(z):
        p = _collected([(e + 1, c) for e, c in p.items()] + [(e - 1, plus * c) for e, c in p.items()])
    return p


def test_homfly_gives_conway_and_jones(random_knots):
    for pd in random_knots:
        homfly = homfly_polynomial(morse_diagram(pd))
        conway = seifert.conway_polynomial(seifert.nonsingular(seifert.seifert_matrix_from_pd(pd)))
        assert _collected((z, c) for (_, z), c in homfly.items()) == {
            2 * k: c for k, c in enumerate(conway) if c}
        # v = t and z = t^(1/2) - t^(-1/2), in powers of t^(1/2)
        low, coefficients = jones_by_scan(morse_diagram(pd))
        assert _collected((2 * v + e, c * d) for (v, z), c in homfly.items()
                          for e, d in _difference_power(z, -1).items()) == {
            2 * (low + k): c for k, c in enumerate(coefficients) if c}


def test_kauffman_gives_jones(random_knots):
    """V(t) = F(-t^(-3/4), t^(1/4) + t^(-1/4)) (Lickorish), in powers of t^(1/4)."""
    for pd in random_knots:
        morse = morse_diagram(pd)
        low, coefficients = jones_by_scan(morse)
        assert _collected((-3 * a + e, (-1) ** a * c * d)
                          for (a, z), c in kauffman_polynomial(morse).items()
                          for e, d in _difference_power(z, 1).items()) == {
            4 * (low + k): c for k, c in enumerate(coefficients) if c}


def test_the_scanned_bracket_is_the_cube_s(random_knots):
    small = [pd for pd in random_knots if len(pd) <= 12]
    assert len(small) >= 5
    for pd in small:
        assert jones_by_scan(morse_diagram(pd)) == jones_polynomial(pd)


def test_the_mirror_inverts_the_framing_variable():
    for word in ([1, 1, 1, 2, -1, 2], [1, -2, 3, 3, 3, 2, 2, 1, 1]):
        one, other = (morse_diagram(reduced(knots.from_braid([sign * s for s in word]).pd_code))
                      for sign in (1, -1))
        assert homfly_polynomial(other) == {
            (-v, z): c for (v, z), c in homfly_polynomial(one).items()}
        assert kauffman_polynomial(other) == {
            (-a, z): c for (a, z), c in kauffman_polynomial(one).items()}
        assert homfly_polynomial(other) != homfly_polynomial(one)


def test_mutants_share_their_homfly_and_kauffman_polynomials():
    conway, kinoshita = _morse("11n_34"), _morse("11n_42")
    assert homfly_polynomial(conway) == homfly_polynomial(kinoshita)
    assert kauffman_polynomial(conway) == kauffman_polynomial(kinoshita)


def test_the_sibling_s_jones_polynomial_is_that_of_the_published_homology():
    low, coefficients = jones_by_scan(
        morse_diagram(reduced(catalog.get("piccirillo_conway_sibling").pd_code)))
    euler = _collected((q, (-1) ** h * rank) for h, row in catalog.PICCIRILLO_KHOVANOV.items()
                       for q, rank in row.items())
    assert _collected((2 * (low + k) + shift, c) for k, c in enumerate(coefficients)
                      for shift in (1, -1)) == euler


@pytest.mark.parametrize("name", ["4_1", "8_19", "9_42"])
def test_homfly_validates_by_every_oracle(name):
    result = invariants.compute(knots.from_name(name), "homfly_polynomial")
    assert result.validation.verdict("regina") == "pass"
    assert result.validation.verdict("knotinfo") == "pass"
    assert result.validation.d_squared_check == "not_applicable"
    assert result.provenance.method == "homfly_scan"


def test_kauffman_and_q_share_one_calculation():
    results = invariants.compute_all(knots.from_name("7_4"), ["kauffman_polynomial", "q_polynomial"])
    assert all(r.validation.verdict("knotinfo") == "pass" for r in results.values())
    one, other = (r.provenance.computation.jobs for r in results.values())
    assert one == other and [job.kind for job in one] == ["invariant.kauffman_scan"]


def test_a_level_keeps_no_more_stacks_than_there_are_pairings():
    morse = _morse("12a_1202")
    for theory, count in ((skein.BRACKET, {2: 1, 4: 2, 6: 5}), (skein.HOMFLY, {2: 1, 4: 2, 6: 6}),
                          (skein.KAUFFMAN, {2: 1, 4: 3, 6: 15})):
        states, widths = {()}, morse.widths()
        for step, width in zip(skein._steps(theory, morse), widths[1:-1]):
            states = {image for stack in states for image in step(stack)}
            assert len(states) <= count[width]
