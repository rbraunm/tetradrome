# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

import pytest

from tetradrome import invariants, knots

CASES = [
    ("3_1", 3, -2),
    ("4_1", 5, 0),
    ("5_1", 5, -4),
    ("5_2", 7, -2),
    ("6_1", 9, 0),
    ("6_2", 11, -2),
    ("6_3", 13, 0),
]

HOMOLOGICAL = ["khovanov_homology", "rational_khovanov_homology", "rasmussen_s"]


@pytest.mark.parametrize("name,det,sig", CASES)
def test_determinant_and_signature_match_knotinfo(name, det, sig):
    k = knots.from_name(name)
    d = invariants.compute(k, "determinant")
    s = invariants.compute(k, "signature", validate="soft")
    assert d.value == det
    assert s.value == sig
    assert d.validation.verdict("knotinfo") == "pass"
    assert s.validation.verdict("knotinfo") == "pass"
    assert d.validation.is_validated and s.validation.is_validated
    assert d.provenance.backend == "tetradrome-native"
    assert d.provenance.method == "seifert_form_from_braid"


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_2", "6_2", "7_4"])
@pytest.mark.parametrize("invariant", HOMOLOGICAL)
def test_homological_invariants_validate_against_knotinfo(invariant, name):
    r = invariants.compute(knots.from_name(name), invariant)
    assert r.validation.verdict("knotinfo") == "pass"
    assert r.validation.is_validated
    assert r.validation.d_squared_check == "pass"
    assert r.provenance.backend == "tetradrome-native"


def test_rasmussen_s_values():
    # A positive knot has s = 2g: the right-handed trefoil, T(3,4).
    assert invariants.compute(knots.from_name("3_1"), "rasmussen_s").value == 2
    assert invariants.compute(knots.from_name("8_19"), "rasmussen_s").value == 6


def test_offtable_pd_homological_validates_via_computed_oracle():
    raw = knots.from_pd(knots.from_name("5_2").pd_code)
    r = invariants.compute(raw, "khovanov_homology")
    assert r.validation.verdict("knotjob") == "pass"
    assert r.validation.verdict("knotinfo") == "not_run"
    assert r.validation.is_validated
    r = invariants.compute(raw, "khovanov_homology", validate="off")
    assert r.validation.validators == ()


def test_a_braid_reaches_every_engine():
    k = knots.from_braid([1, 1, 1])
    r = invariants.compute(k, "rasmussen_s", validate="off")
    assert r.value == 2
    assert r.provenance.inputs == "braid_word"


def test_unsupported_invariant_raises():
    k = knots.from_name("3_1")
    with pytest.raises(ValueError):
        invariants.compute(k, "homfly_polynomial")


def test_an_unnamed_diagram_is_checked_by_the_computed_oracle():
    result = invariants.compute(knots.from_pd(knots.from_name("4_1").pd_code), "determinant")
    assert result.value == 5
    assert result.validation.verdict("regina") == "pass"
    assert result.validation.verdict("knotinfo") == "not_run"
