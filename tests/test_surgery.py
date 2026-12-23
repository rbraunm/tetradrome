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


def test_large_surgery_refuses_small_n():
    trefoil = knots.from_name("3_1")
    # g(3_1) = 1, so 2g-1 = 1; n = 0 is not positive.
    with pytest.raises(TetradromeError, match="not a large surgery|positive"):
        surgery.large_surgery_d_invariants(trefoil, 0, validate="off")


def test_large_surgery_on_a_thick_knot():
    # 9_42 is neither L-space nor thin (Khovanov width 3); its V_i still certify to [0], so the
    # large surgeries carry the lens-space d-invariants.
    assert surgery.local_h_invariants(knots.from_name("9_42")) == [0]
    d = surgery.large_surgery_d_invariants(knots.from_name("9_42"), 11, validate="off")
    assert d == {i: surgery.lens_space_d(11, i) for i in range(11)}


@pytest.mark.parametrize("name,expected", [
    ("3_1", [1]), ("5_1", [1, 1]), ("8_19", [1, 1, 1]), ("10_124", [2, 1, 1, 1]),  # L-space
    ("6_2", [1]), ("7_4", [1]), ("6_1", [0]),                                       # thin
    ("9_42", [0]), ("11n_34", [0]), ("11n_42", [0]),                                # thick / slice
])
def test_certified_local_h_invariants(name, expected):
    assert surgery.local_h_invariants(knots.from_name(name)) == expected


def test_nu_plus_from_v():
    assert surgery.nu_plus([0]) == 0
    assert surgery.nu_plus([1]) == 1
    assert surgery.nu_plus([1, 1]) == 2
    assert surgery.nu_plus([2, 1, 1]) == 3


@pytest.mark.parametrize("name", ["3_1", "5_1", "7_1", "8_19"])
def test_general_matches_the_l_space_closed_form(name):
    assert surgery.local_h_invariants(knots.from_name(name)) == surgery.l_space_v_invariants(
        _alexander(name))


@pytest.mark.parametrize("name,tau", [("6_1", 0), ("6_2", 1), ("7_4", 1)])
def test_general_matches_the_thin_closed_form(name, tau):
    assert surgery.local_h_invariants(knots.from_name(name)) == surgery.thin_v_invariants(tau)


def test_thin_v_invariants_staircase():
    assert surgery.thin_v_invariants(0) == [0]
    assert surgery.thin_v_invariants(1) == [1]
    assert surgery.thin_v_invariants(2) == [1, 1]
    assert surgery.thin_v_invariants(3) == [2, 1, 1]
    assert surgery.thin_v_invariants(-2) == [0]


def test_is_hfk_thin_reads_one_diagonal():
    thin = {(0, 0): 1, (-1, -1): 1, (-2, -2): 1}      # delta = Alexander - Maslov = 0 throughout
    thick = {(0, 1): 1, (-1, -1): 1, (-4, 0): 1}       # deltas 1, 0, 4
    assert surgery._is_hfk_thin(thin)
    assert not surgery._is_hfk_thin(thick)


def test_large_surgery_on_a_thin_non_l_space_knot():
    # 6_2 is thin (width 2), not an L-space knot; tau = 1 gives V = [1]. Matches yui-hfk's d.
    d = surgery.large_surgery_d_invariants(knots.from_name("6_2"), 5, validate="off")
    assert d == {0: Fraction(-1), 1: Fraction(1, 5), 2: Fraction(-1, 5),
                 3: Fraction(-1, 5), 4: Fraction(1, 5)}


def test_surgery_d_invariants_cover_small_positive_surgeries():
    # Ni-Wu extends the correction-term formula below the large-surgery range; these small-surgery
    # values were checked against yui-hfk.
    assert surgery.surgery_d_invariants(knots.from_name("5_1"), 1) == {0: Fraction(-2)}
    assert surgery.surgery_d_invariants(knots.from_name("5_1"), 2) == {
        0: Fraction(-7, 4), 1: Fraction(-9, 4)}
    assert surgery.surgery_d_invariants(knots.from_name("8_19"), 3) == {
        0: Fraction(-3, 2), 1: Fraction(-13, 6), 2: Fraction(-13, 6)}


def test_surgery_d_invariants_agree_with_large_surgery_in_range():
    trefoil = knots.from_name("3_1")
    assert surgery.surgery_d_invariants(trefoil, 7) == surgery.large_surgery_d_invariants(
        trefoil, 7, validate="off")


def test_surgery_d_invariants_refuse_zero_surgery():
    with pytest.raises(TetradromeError, match="0-surgery is not a rational homology sphere"):
        surgery.surgery_d_invariants(knots.from_name("3_1"), 0)


def test_negative_surgery_negates_the_mirror_s_positive_surgery():
    # S^3_{-n}(K) = -S^3_n(mirror K), and d negates under orientation reversal (checked vs yui-hfk)
    trefoil = knots.from_name("3_1")
    negative = surgery.surgery_d_invariants(trefoil, -7)
    mirror_positive = surgery.surgery_d_invariants(knots.mirror(trefoil), 7)
    assert negative == {i: -value for i, value in mirror_positive.items()}
    assert set(negative) == set(range(7))


def test_lens_space_d_general_reduces_to_the_n_1_case():
    for n in (2, 5, 7, 9):
        for i in range(n):
            assert surgery.lens_space_d_general(n, 1, i) == surgery.lens_space_d(n, i)


def test_rational_surgery_d_invariants_of_the_trefoil():
    # 5/2-surgery on the right-handed trefoil, checked against yui-hfk
    d = surgery.surgery_d_invariants(knots.from_name("3_1"), Fraction(5, 2))
    assert d == {0: Fraction(-8, 5), 1: Fraction(-8, 5), 2: Fraction(-2, 5),
                 3: Fraction(0), 4: Fraction(-2, 5)}


@pytest.mark.parametrize("name", ["11n_24", "11n_39", "11n_74"])
def test_local_h_invariants_refuse_knots_the_uv0_complex_cannot_determine(name):
    # For these thick knots the UV=0 complex leaves more than one V_i candidate (it needs the full
    # F2[U, V] tower), so local_h_invariants refuses rather than return an unproven value.
    with pytest.raises(TetradromeError, match="not determined by the UV=0 complex"):
        surgery.local_h_invariants(knots.from_name(name))
