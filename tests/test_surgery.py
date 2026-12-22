# SPDX-License-Identifier: Apache-2.0

from fractions import Fraction

import pytest

from tetradrome import knots
from tetradrome.errors import TetradromeError
from tetradrome.fourmanifolds import surgery
from tetradrome.invariants import seifert
from tetradrome.diagrams.reduction import reduced


def _alexander(name):
    return seifert.alexander_polynomial(
        seifert.nonsingular(seifert.seifert_matrix_from_pd(reduced(knots.from_name(name).pd_code))))


@pytest.mark.parametrize("name,v", [
    ("3_1", [1]),        # T(2,3): V_0 = 1
    ("5_1", [1, 1]),     # T(2,5)
    ("7_1", [2, 1, 1]),  # T(2,7): V_0 = 2
    ("8_19", [1, 1, 1]), # T(3,4): V_0 = 1
    ("10_124", [2, 1, 1, 1]),  # T(3,5): V_0 = 2
])
def test_local_h_invariants_of_torus_knots(name, v):
    assert surgery.l_space_v_invariants(_alexander(name)) == v


def test_the_unknot_has_vanishing_torsion():
    assert surgery.torsion_coefficients((1,)) == [0]


def test_the_lens_space_d_invariants():
    assert [surgery.lens_space_d(5, i) for i in range(5)] == [
        Fraction(1), Fraction(1, 5), Fraction(-1, 5), Fraction(-1, 5), Fraction(1, 5)]
    # d(L(n,1), i) = d(L(n,1), n - i).
    for i in range(1, 7):
        assert surgery.lens_space_d(7, i) == surgery.lens_space_d(7, 7 - i)


def test_an_odd_span_alexander_is_refused():
    with pytest.raises(TetradromeError, match="symmetric of even span"):
        surgery.torsion_coefficients((1, -1))  # span 1, odd


def test_large_surgery_on_the_trefoil():
    # 7-surgery on the right-handed trefoil (7 >= 2g-1 = 1). d(i) = d(L(7,1),i) - 2 V_{min(i,7-i)}.
    d = surgery.large_surgery_d_invariants(knots.from_name("3_1"), 7, validate="off")
    assert set(d) == set(range(7))
    assert all(d[i] == d[7 - i] for i in range(1, 7))  # symmetry
    # V = [1]: only i=0 (and i=7=0) gets the -2 shift.
    assert d[0] == surgery.lens_space_d(7, 0) - 2
    assert d[1] == surgery.lens_space_d(7, 1)


def test_large_surgery_refuses_small_n_and_non_l_space():
    trefoil = knots.from_name("3_1")
    # g(3_1) = 1, so 2g-1 = 1; n = 0 is not positive.
    with pytest.raises(TetradromeError, match="not a large surgery|positive"):
        surgery.large_surgery_d_invariants(trefoil, 0, validate="off")
    with pytest.raises(TetradromeError, match="L-space knots only"):
        surgery.large_surgery_d_invariants(knots.from_name("6_1"), 11, validate="off")
