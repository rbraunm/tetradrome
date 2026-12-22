# SPDX-License-Identifier: Apache-2.0

import random
from decimal import Decimal
from fractions import Fraction
from math import prod

import pytest

from tetradrome import invariants, knots
from tetradrome.algebra import integer_matrices, real_roots
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.diagrams import OrientedDiagram
from tetradrome.diagrams.braiding import braid_from_pd
from tetradrome.diagrams.reduction import reduced
from tetradrome.invariants import seifert
from tetradrome.invariants.signature_function import signature_function

SMALL = [row["name"] for row in ki.rows() if row["category"] in ("3", "4", "5", "6", "7", "8")]
# Repeated roots on the circle: nullity one and two, jumping and not.
REPEATED = ["8_10", "8_18", "8_20", "9_24", "10_123", "12a_166"]


def _matrix(name):
    return seifert.seifert_matrix_from_pd(reduced(knots.from_name(name).pd_code))


@pytest.fixture
def small_matrices():
    source = random.Random(11)
    return [[[source.randint(-4, 4) for _ in range(columns)] for _ in range(rows)]
            for rows, columns in ((source.randint(1, 6), source.randint(1, 6)) for _ in range(60))]


def test_hermite_form_and_kernel(small_matrices):
    for a in small_matrices:
        form, transform = integer_matrices.hermite(a)
        assert integer_matrices.product(transform, a) == form
        assert abs(integer_matrices.determinant(transform)) == 1
        null = integer_matrices.kernel(a)
        assert all(not any(sum(x * y for x, y in zip(row, vector)) for row in a) for vector in null)
        assert len(null) + sum(any(row) for row in form) == len(a[0])


def test_smith_factors_divide_and_multiply_to_the_determinant(small_matrices):
    for a in small_matrices:
        factors = integer_matrices.smith_diagonal(a)
        assert all(later % earlier == 0 for earlier, later in zip(factors, factors[1:]))
        if len(a) == len(a[0]) and integer_matrices.determinant(a):
            assert prod(factors) == abs(integer_matrices.determinant(a))


def test_real_roots_are_isolated_with_their_multiplicities():
    # (x - 1)^2 (x + 2)^3 (x^2 - 2)
    p = [1]
    for factor in ([-1, 1], [-1, 1], [2, 1], [2, 1], [2, 1], [-2, 0, 1]):
        p = [sum(p[i] * factor[k - i] for i in range(len(p)) if 0 <= k - i < len(factor))
             for k in range(len(p) + len(factor) - 1)]
    parts = dict(real_roots.squarefree_parts(p))
    assert parts == {1: [-2, 0, 1], 2: [-1, 1], 3: [2, 1]}
    low, high = real_roots.roots_between(parts[1], -5, 5)
    high.within(Fraction(1, 10 ** 12))
    assert abs(float(high.low) - 2 ** 0.5) < 1e-11
    assert high.sign_of([-2, 0, 1]) == 0
    assert high.sign_of([Fraction(-141421356237309504, 10 ** 17), 1]) == 1
    assert low.sign_of([0, 1]) == -1


@pytest.mark.parametrize("name", SMALL[::4] + ["9_46", "10_140", "11n_34", "12n_242"])
def test_the_nonsingular_matrix_has_the_same_invariants(name):
    full = _matrix(name)
    small = seifert.nonsingular(full)
    assert not small or integer_matrices.determinant(small)
    for read in (seifert.determinant, seifert.signature, seifert.alexander_polynomial):
        assert read(small) == read(full)


@pytest.mark.parametrize("name", SMALL + REPEATED + ["9_46", "10_161", "11n_34", "13n_1221"])
def test_the_diagram_s_surface_and_a_braid_s_give_the_same_knot(name):
    pd = knots.from_name(name).pd_code
    direct = seifert.seifert_matrix_from_pd(reduced(pd))
    diagram = OrientedDiagram.from_pd(reduced(pd))
    assert len(direct) == 2 * diagram.genus
    skew = [[x - y for x, y in zip(row, column)]
            for row, column in zip(direct, integer_matrices.transpose(direct))]
    assert integer_matrices.determinant(skew) == 1
    braided = seifert.nonsingular(seifert.seifert_matrix_from_braid(braid_from_pd(pd)))
    small = seifert.nonsingular(direct)
    for read in (seifert.alexander_polynomial, seifert.signature, signature_function):
        assert read(small) == read(braided)


def test_the_conway_knot_s_seifert_form_is_trivial():
    assert seifert.nonsingular(_matrix("11n_34")) == []


@pytest.mark.parametrize("name", SMALL[::3])
@pytest.mark.parametrize("invariant", ["conway_polynomial", "arf_invariant", "determinant",
                                       "alexander_polynomial"])
def test_classical_invariants_validate(name, invariant):
    result = invariants.compute(knots.from_name(name), invariant)
    assert result.validation.verdict("regina") == "pass"
    assert result.validation.verdict("knotinfo") == "pass"
    assert result.provenance.inputs == "pd_code"


@pytest.mark.parametrize("name", SMALL + REPEATED)
def test_signature_function_is_knotinfo_s(name):
    value = signature_function(seifert.nonsingular(_matrix(name)))
    assert value == ki.known_answer(name, "signature_function")
    ends = [0] + [point.after for point in value]
    assert ends[-1] == ki.known_answer(name, "signature")
    assert [point.before for point in value] == ends[:-1]


def test_signature_function_states_its_roots_exactly():
    (point,) = signature_function(seifert.nonsingular(_matrix("5_2")))
    assert point.angle == Decimal("0.2300534562")
    # 2 t - 3 + 2 / t = 2 u - 3
    assert point.polynomial == (-3, 2)
    low, high = point.interval
    assert low < Fraction(3, 2) < high


@pytest.mark.parametrize("word,arf", [([1] * 3, 1), ([1] * 7, 0), ([1] * 9, 0), ([1] * 11, 1)])
def test_arf_of_two_strand_torus_knots(word, arf):
    # Arf(T(2, n)) is 0 exactly when n = 1 or 7 mod 8.
    assert invariants.compute(knots.from_braid(word), "arf_invariant").value == arf
