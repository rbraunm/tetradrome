# SPDX-License-Identifier: Apache-2.0

import itertools

import pytest

from tetradrome import invariants, knots
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.diagrams.morse import morse_diagram, pd_from_morse
from tetradrome.diagrams.reduction import reduced
from tetradrome.engines import khovanov
from tetradrome.engines.khovanov import cobordisms, scan
from tetradrome.errors import TetradromeError

SMALL = [row["name"] for row in ki.rows() if row["category"] in ("3", "4", "5", "6", "7")]
LARGER = ["8_19", "9_42", "10_124", "10_132", "11n_34", "12n_242", "12a_166"]

# Thistlethwaite's 14n19265. s is 0 over Q and -2 over F2 (arXiv:2610.37595, Table 2); every KnotInfo
# knot has s = 2 tau over every field.
K14N19265 = ((4, 2, 5, 1), (2, 17, 3, 18), (16, 3, 17, 4), (5, 10, 6, 11), (13, 6, 14, 7),
             (26, 8, 27, 7), (8, 26, 9, 25), (9, 14, 10, 15), (22, 12, 23, 11), (12, 22, 13, 21),
             (18, 16, 19, 15), (19, 24, 20, 25), (27, 20, 28, 21), (23, 28, 24, 1))


def _morse(name):
    return morse_diagram(reduced(knots.from_name(name).pd_code))


def _torus(p, q):
    return morse_diagram(reduced(knots.from_braid(list(range(1, p)) * q).pd_code))


def _matchings(points):
    if not points:
        yield {}
        return
    first = points[0]
    for k in range(1, len(points), 2):
        for inside in _matchings(points[1:k]):
            for outside in _matchings(points[k + 1:]):
                yield {first: points[k], points[k]: first, **inside, **outside}


@pytest.mark.parametrize("deformed", [False, True])
def test_composition_of_cobordisms_is_associative_with_identities(deformed):
    matchings = [cobordisms.number(tuple(m[p] for p in range(6)))
                 for m in _matchings(list(range(6)))]
    assert len(matchings) == 5

    def compose(a, b, c, first, second):
        total = {}
        for (f, x), (g, y) in itertools.product(first.items(), second.items()):
            for mask, z in cobordisms.compositions(a, b, c, deformed)[f, g]:
                total[mask] = total.get(mask, 0) + x * y * z
        return {mask: value for mask, value in total.items() if value}

    for a, b, c, d in itertools.product(matchings, repeat=4):
        first, second = {0: 1}, {1: 1}
        for third in ({0: 1}, {1: 2, 0: 3}):
            left = compose(a, c, d, compose(a, b, c, first, second), third)
            right = compose(a, b, d, first, compose(b, c, d, second, third))
            assert left == right
        assert compose(a, a, b, {0: 1}, {1: 1}) == {1: 1} == compose(a, b, b, {1: 1}, {0: 1})


@pytest.mark.parametrize("name", SMALL)
def test_scan_equals_the_cube(name):
    pd = reduced(knots.from_name(name).pd_code)
    morse = morse_diagram(pd)
    assert scan.khovanov_ranks(morse, 2) == khovanov.khovanov_homology(pd)
    assert scan.khovanov_ranks(morse, None) == khovanov.khovanov_homology_q(pd)
    assert scan.rasmussen_s(morse) == khovanov.rasmussen_s(pd)


@pytest.mark.parametrize("name", SMALL + LARGER)
@pytest.mark.parametrize("invariant,compute", [
    ("integral_khovanov_homology", scan.integral_khovanov),
    ("reduced_integral_khovanov_homology", lambda m: scan.integral_khovanov(m, reduced=True)),
    ("khovanov_homology", lambda m: scan.khovanov_ranks(m, 2)),
    ("rational_khovanov_homology", lambda m: scan.khovanov_ranks(m, None)),
    ("reduced_khovanov_homology", lambda m: scan.khovanov_ranks(m, 2, reduced=True)),
    ("reduced_rational_khovanov_homology", lambda m: scan.khovanov_ranks(m, None, reduced=True)),
    ("rasmussen_s", scan.rasmussen_s),
])
def test_scan_is_knotinfo_s(name, invariant, compute):
    assert compute(_morse(name)) == ki.known_answer(name, invariant)


@pytest.mark.parametrize("name", SMALL[:8] + ["8_19", "9_42"])
def test_the_theories_are_related_as_they_must_be(name):
    morse = _morse(name)
    integral = scan.integral_khovanov(morse)
    for characteristic in (2, 3, 5):
        expected = {}
        for (h, q), (free, orders) in integral.items():
            torsion = sum(1 for order in orders if order % characteristic == 0)
            for key, count in (((h, q), free + torsion), ((h - 1, q), torsion)):
                if count:
                    expected[key] = expected.get(key, 0) + count
        assert scan.khovanov_ranks(morse, characteristic) == expected
    # Over F2 the unreduced theory is two copies of the reduced one (Shumakovitch).
    doubled = {}
    for (h, q), rank in scan.khovanov_ranks(morse, 2, reduced=True).items():
        for shift in (-1, 1):
            doubled[h, q + shift] = doubled.get((h, q + shift), 0) + rank
    assert doubled == scan.khovanov_ranks(morse, 2)


@pytest.mark.parametrize("name", ["3_1", "4_1", "8_19", "9_42", "10_132"])
@pytest.mark.parametrize("characteristic", [None, 2, 3])
def test_bar_natan_homology_reduces_to_khovanov(name, characteristic):
    """Setting h = 0 turns a tower into one class and F[h] / h^k into two."""
    morse = _morse(name)
    for is_reduced in (True, False):
        towers, torsion = scan.bar_natan(morse, characteristic, reduced=is_reduced)
        ranks = {}
        for h, q in towers:
            ranks[h, q] = ranks.get((h, q), 0) + 1
        for (h, q, k), count in torsion.items():
            for key in ((h, q), (h - 1, q - 2 * k)):
                ranks[key] = ranks.get(key, 0) + count
        assert ranks == scan.khovanov_ranks(morse, characteristic, reduced=is_reduced)
        s = scan.rasmussen_s(morse, characteristic)
        assert towers == (((0, s),) if is_reduced else ((0, s - 1), (0, s + 1)))


@pytest.mark.parametrize("name", ["6_2", "8_19", "9_42", "10_132"])
def test_one_degree_alone_is_the_whole_calculation_s(name):
    morse = _morse(name)
    ranks = scan.khovanov_ranks(morse, 2)
    for degree in range(-3, 4):
        complex_ = scan.scanned(morse, 2, degree=degree)
        found = {}
        for _, h, q in complex_.objects.values():
            if h == degree:
                found[h, q] = found.get((h, q), 0) + 1
        assert found == {key: rank for key, rank in ranks.items() if key[0] == degree}


def test_a_broken_complex_is_refused():
    complex_ = scan.scanned(_morse("4_1"), 0, open_ends=True)
    first, second = scan.ScannedComplex(scan.Ring(0), False), complex_.objects
    empty = cobordisms.number(())
    first._rebuild({k: (empty, k, 0) for k in range(3)}, [(0, 1, 0, 1), (1, 2, 0, 1)])
    assert second
    with pytest.raises(TetradromeError, match="d\\^2 is not zero"):
        first.check()


def test_s_depends_on_the_field():
    morse = morse_diagram(reduced(K14N19265))
    assert [scan.rasmussen_s(morse, field) for field in (None, 2, 3)] == [0, -2, 0]


@pytest.mark.parametrize("p,q", [(3, 7), (4, 5), (5, 6)])
def test_s_of_a_torus_knot_is_twice_its_genus(p, q):
    assert scan.rasmussen_s(_torus(p, q)) == (p - 1) * (q - 1)


def test_t56_has_three_and_five_torsion():
    groups = scan.integral_khovanov(_torus(5, 6))
    assert {order for _, orders in groups.values() for order in orders} >= {2, 3, 5}


def test_the_unknot():
    morse = morse_diagram(())
    assert scan.khovanov_ranks(morse, 2) == {(0, -1): 1, (0, 1): 1}
    assert scan.khovanov_ranks(morse, None, reduced=True) == {(0, 0): 1}
    assert scan.rasmussen_s(morse) == 0


def test_the_answer_does_not_depend_on_the_presentation():
    pd = knots.from_name("7_5").pd_code
    presentations = {morse_diagram(relabelled) for relabelled in (
        reduced(pd), reduced(pd)[3:] + reduced(pd)[:3])}
    presentations |= {type(next(iter(presentations)))(
        (("min", 0), ("min", 2), ("cross", 1, True), ("cross", 1, False)) + m.pieces[2:])
        for m in list(presentations) if m.pieces[:2] == (("min", 0), ("min", 2))}
    assert len(presentations) >= 2
    assert all(reduced(pd_from_morse(m)) is not None for m in presentations)
    assert len({tuple(sorted(scan.integral_khovanov(m).items())) for m in presentations}) == 1


def test_crossing_signs_are_the_diagram_s():
    for name in ("3_1", "5_2", "6_2", "8_20"):
        pd = reduced(knots.from_name(name).pd_code)
        assert morse_diagram(pd).crossing_signs() == khovanov.crossing_counts(pd)


def test_the_cube_can_be_named_and_agrees():
    knot = knots.from_name("6_2")
    for invariant in ("khovanov_homology", "rational_khovanov_homology", "rasmussen_s"):
        chosen = invariants.compute(knot, invariant, validate="off")
        named = invariants.compute(knot, invariant, validate="off", engine="cube")
        assert chosen.value == named.value
        assert chosen.provenance.engine_choice == "automatic"
        assert named.provenance.engine_choice == "named"
        assert "scan" in chosen.provenance.method and "scan" not in named.provenance.method
        assert chosen.provenance.presentation.morse == _morse("6_2")


@pytest.mark.parametrize("invariant,expected", [
    ("khovanov_width", 3), ("integral_khovanov_homology", None),
    ("reduced_khovanov_homology", None), ("reduced_rational_khovanov_homology", None),
    ("reduced_integral_khovanov_homology", None)])
def test_new_khovanov_invariants_validate_under_strict(invariant, expected):
    result = invariants.compute(knots.from_name("8_19"), invariant)
    passed = {v.oracle for v in result.validation.validators if v.verdict == "pass"}
    assert "knotjob" in passed
    if expected is not None:
        assert result.value == expected
    else:
        assert {"khoca", "knotinfo"} <= passed
