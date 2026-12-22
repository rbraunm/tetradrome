# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import knots
from tetradrome.errors import TetradromeError
from tetradrome.invariants import seifert
from tetradrome.invariants.phi import phi_from_lspace_alexander, phi_thin
from tetradrome.diagrams.reduction import reduced


def _alexander(name):
    return seifert.alexander_polynomial(
        seifert.nonsingular(seifert.seifert_matrix_from_pd(reduced(knots.from_name(name).pd_code))))


@pytest.mark.parametrize("name,expected", [
    ("8_19", {1: 1, 2: 1}),   # T(3,4), DHST Example 1.6
    ("5_1", {1: 2}),          # T(2,5)
    ("7_1", {1: 3}),          # T(2,7)
    ("3_1", {1: 1}),          # T(2,3)
    ("10_124", {1: 2, 2: 1}), # T(3,5)
])
def test_phi_of_l_space_knots_from_the_alexander_polynomial(name, expected):
    assert phi_from_lspace_alexander(_alexander(name)) == expected


def test_phi_thin_is_tau_in_degree_one():
    assert phi_thin(3) == {1: 3}
    assert phi_thin(0) == {}
    assert phi_thin(-2) == {1: -2}


def test_a_non_l_space_alexander_is_rejected():
    with pytest.raises(ValueError, match="not an L-space knot"):
        phi_from_lspace_alexander(_alexander("6_1"))


def test_phi_dispatches_on_the_knot_class():
    # Torus knots are L-space; alternating non-L-space knots are thin (phi_1 = tau).
    assert knots.phi(knots.from_name("8_19")) == {1: 1, 2: 1}
    assert knots.phi(knots.from_name("5_2")) == {1: 1}   # alternating, tau = 1
    assert knots.phi(knots.from_name("4_1")) == {}       # alternating, tau = 0


def test_phi_additive_shape_for_the_unknot():
    # phi vanishes on the unknot (tau 0, thin).
    assert phi_thin(0) == {}
