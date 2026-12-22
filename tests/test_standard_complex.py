# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import knots
from tetradrome.diagrams.morse import morse_diagram
from tetradrome.engines.bordered.knot import knot_complex
from tetradrome.engines.bordered.standard_complex import (
    build_standard, locally_equivalent, phi, phi_from_sequence, standard_sequence)


def _complex(name):
    return knot_complex(morse_diagram(knots.from_name(name).pd_code))


@pytest.mark.parametrize("sequence,phi", [
    ([1, -1], {1: 1}),                 # tau = 1 staircase (right trefoil's class)
    ([-1, 1], {1: -1}),                # its mirror
    ([1, -2, 2, -1], {1: 1, 2: 1}),    # T(3,4): phi_1 = phi_2 = 1
    ([1, -1, 1, -1, 1, -1], {1: 3}),   # T(2,7)-like: phi_1 = 3
    ([2, -2], {2: 1}),                 # a single length-2 horizontal arrow
])
def test_build_and_phi(sequence, phi):
    complex_ = build_standard(sequence)          # KnotComplex construction enforces d^2 = 0
    assert len(complex_.gradings) == len(sequence) + 1
    assert phi_from_sequence(sequence) == phi
    # tau = sum_j j * phi_j (DHST), with tau read as the signed sum over odd (horizontal) entries.
    assert sum(j * c for j, c in phi.items()) == sum(
        a for i, a in enumerate(sequence, start=1) if i % 2)


def test_standard_complex_squares_to_zero_on_a_longer_sequence():
    # A longer symmetric sequence still builds (d^2 = 0 is checked in the constructor).
    build_standard([1, -2, 3, -3, 2, -1])


def test_empty_sequence_is_the_unknot_complex():
    complex_ = build_standard([])
    assert len(complex_.gradings) == 1
    assert phi_from_sequence([]) == {}


@pytest.mark.parametrize("name", ["3_1", "4_1", "6_2", "8_19", "9_42", "11n_42", "11n_34"])
def test_a_knot_complex_is_locally_equivalent_to_itself(name):
    complex_ = _complex(name)
    assert locally_equivalent(complex_, complex_)


@pytest.mark.parametrize("name,sequence", [
    ("3_1", [1, -1]), ("4_1", []), ("5_1", [1, -1, 1, -1]),
    ("5_2", [1, -1]), ("8_19", [1, -2, 2, -1]), ("9_42", []),
])
def test_standard_sequence_of_a_knot(name, sequence):
    assert standard_sequence(_complex(name)) == sequence


@pytest.mark.parametrize("name,expected", [
    ("3_1", {1: 1}), ("4_1", {}), ("8_19", {1: 1, 2: 1}),
    ("9_42", {}),              # thick, not L-space or thin: phi vanishes
    ("11n_42", {}),            # Kinoshita-Terasaka
    ("11n_34", {}),            # Conway
])
def test_phi_of_the_complex(name, expected):
    assert phi(_complex(name)) == expected


def test_phi_of_the_mirror_is_the_negated_sequence():
    complex_ = _complex("8_19")
    assert phi(complex_) == {1: 1, 2: 1}
    assert phi(complex_.dual()) == {1: -1, 2: -1}
