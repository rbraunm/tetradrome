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


def test_phi_from_the_standard_complex():
    # Computed via the general standard-complex route, not the closed forms.
    assert knots.phi(knots.from_name("8_19")) == {1: 1, 2: 1}   # T(3,4)
    assert knots.phi(knots.from_name("5_2")) == {1: 1}          # alternating, tau = 1
    assert knots.phi(knots.from_name("4_1")) == {}              # alternating, tau = 0


def test_phi_vanishes_on_conway_and_kinoshita_terasaka():
    # Both are topologically slice with trivial Alexander polynomial; phi_j all vanish.
    assert knots.phi(knots.from_name("11n_34")) == {}   # Conway
    assert knots.phi(knots.from_name("11n_42")) == {}   # Kinoshita-Terasaka


def test_phi_vanishes_on_a_thick_knot():
    assert knots.phi(knots.from_name("9_42")) == {}     # neither L-space nor thin


def test_phi_is_additive_under_connected_sum():
    trefoil = knots.from_name("3_1")
    figure_eight = knots.from_name("4_1")
    assert knots.phi(knots.connected_sum(trefoil, trefoil)) == {1: 2}
    assert knots.phi(knots.connected_sum(trefoil, figure_eight)) == {1: 1}


@pytest.mark.parametrize("name,tau", [("6_2", 1), ("6_1", 0), ("7_4", 1)])
def test_general_phi_matches_the_thin_closed_form(name, tau):
    assert knots.phi(knots.from_name(name)) == phi_thin(tau)


@pytest.mark.parametrize("name", ["3_1", "5_1", "7_1", "8_19"])
def test_general_phi_matches_the_l_space_closed_form(name):
    assert knots.phi(knots.from_name(name)) == phi_from_lspace_alexander(_alexander(name))
