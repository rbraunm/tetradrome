# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

import shutil

import pytest

from tetradrome.backends.khoho_adapter import KhoHoValidator, _free, _integral, _rows

SWEEP = ["3_1", "4_1", "5_2", "8_19"]
COVERED = ["rational_khovanov_homology", "integral_khovanov_homology", "khovanov_homology",
           "khovanov_width"]

_TREFOIL_OUT = ("Computing Betti numbers ...\n"
                "KHFREE [[0, 1, 1], [0, 3, 1], [2, 5, 1], [3, 9, 1]]\n"
                "KHHIGHER 0\n"
                "KHTORS [[3, 7, 1]]\n")


def test_free_rows_to_ranks():
    assert _free([[0, 1, 1], [0, 3, 2], [0, 3, 1]]) == {(0, 1): 1, (0, 3): 3}


def test_free_rejects_empty_or_non_positive():
    with pytest.raises(ValueError, match="empty Khovanov homology"):
        _free([])
    with pytest.raises(ValueError, match="non-positive KhoHo free rank"):
        _free([[0, 1, 0]])


def test_missing_or_duplicate_labelled_line_fails_loud():
    with pytest.raises(ValueError, match="expected one KHFREE line"):
        _rows("no rows here\n", "KHFREE")
    with pytest.raises(ValueError, match="expected one KHFREE line"):
        _rows("KHFREE [[0, 1, 1]]\nKHFREE [[0, 1, 1]]\n", "KHFREE")


def test_integral_places_free_and_order_two_torsion():
    assert _integral(_TREFOIL_OUT) == {
        (0, 1): (1, ()), (0, 3): (1, ()), (2, 5): (1, ()), (3, 9): (1, ()), (3, 7): (0, (2,)),
    }


def test_integral_merges_a_repeated_torsion_cell():
    text = "KHFREE [[0, 1, 1]]\nKHHIGHER 0\nKHTORS [[3, 7, 1], [3, 7, 1]]\n"
    assert _integral(text) == {(0, 1): (1, ()), (3, 7): (0, (2, 2))}


def test_integral_declines_torsion_above_order_two():
    text = "KHFREE [[0, 1, 1]]\nKHHIGHER 1\nKHTORS []\n"
    assert _integral(text) is None


def test_integral_rejects_non_positive_torsion_count():
    text = "KHFREE [[0, 1, 1]]\nKHHIGHER 0\nKHTORS [[3, 7, 0]]\n"
    with pytest.raises(ValueError, match="non-positive KhoHo torsion count"):
        _integral(text)


def test_covered_invariants():
    assert KhoHoValidator().covered_invariants == set(COVERED)


khoho = pytest.mark.skipif(shutil.which("khoho") is None, reason="khoho binary not on PATH")


@khoho
def test_validator_available_and_versioned():
    validator = KhoHoValidator()
    assert validator.name == "khoho"
    assert validator.is_available() is True
    info = validator.version_info()
    assert set(info) == {"khoho"}
    assert info["khoho"].startswith("git:")


@khoho
@pytest.mark.parametrize("name", SWEEP)
@pytest.mark.parametrize("invariant", COVERED)
def test_khoho_matches_native_canonical(name, invariant):
    from tetradrome import invariants, knots

    knot = knots.from_name(name)
    native = invariants.compute(knot, invariant, validate="off").value
    assert KhoHoValidator().known_value(knot, invariant) == native


@khoho
def test_anchor_integral_for_the_right_handed_trefoil():
    from tetradrome import knots

    integral = KhoHoValidator().known_value(knots.from_name("3_1"), "integral_khovanov_homology")
    assert integral == {
        (0, 1): (1, ()), (0, 3): (1, ()), (2, 5): (1, ()), (3, 9): (1, ()), (3, 7): (0, (2,)),
    }


@khoho
def test_uncovered_invariant_returns_none():
    from tetradrome import knots

    validator = KhoHoValidator()
    knot = knots.from_name("3_1")
    assert validator.known_value(knot, "jones_polynomial") is None
    assert validator.known_value(knot, "rasmussen_s") is None


@khoho
def test_end_to_end_strict_records_khoho():
    from tetradrome import invariants, knots

    result = invariants.compute(knots.from_name("5_2"), "integral_khovanov_homology")
    record = next(v for v in result.validation.validators if v.oracle == "khoho")
    assert record.verdict == "pass"
    assert record.version.startswith("khoho git:")
