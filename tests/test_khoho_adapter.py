# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

import shutil

import pytest

from tetradrome.backends.khoho_adapter import KhoHoValidator, _groups

SWEEP = ["3_1", "4_1", "5_2", "8_19"]


def test_parse_rows_to_groups():
    text = ("Computing Betti numbers ...\n"
            "KHOHO_ROWS [[0, 1, 1], [0, 3, 1], [2, 5, 1], [3, 9, 1]]\n")
    assert _groups(text) == {(0, 1): 1, (0, 3): 1, (2, 5): 1, (3, 9): 1}


def test_parse_rows_merges_a_repeated_cell():
    assert _groups("KHOHO_ROWS [[0, 1, 1], [0, 1, 2]]\n") == {(0, 1): 3}


def test_missing_or_duplicate_rows_line_fails_loud():
    with pytest.raises(ValueError, match="expected one KHOHO_ROWS line"):
        _groups("no rows here\n")
    doubled = "KHOHO_ROWS [[0, 1, 1]]\nKHOHO_ROWS [[0, 1, 1]]\n"
    with pytest.raises(ValueError, match="expected one KHOHO_ROWS line"):
        _groups(doubled)


def test_non_positive_rank_fails_loud():
    with pytest.raises(ValueError, match="non-positive KhoHo rank"):
        _groups("KHOHO_ROWS [[0, 1, 0]]\n")


def test_empty_homology_fails_loud():
    with pytest.raises(ValueError, match="empty Khovanov homology"):
        _groups("KHOHO_ROWS []\n")


def test_covered_invariants_are_only_rational_khovanov():
    assert KhoHoValidator().covered_invariants == {"rational_khovanov_homology"}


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
def test_khoho_matches_native_canonical(name):
    from tetradrome import invariants, knots

    knot = knots.from_name(name)
    native = invariants.compute(knot, "rational_khovanov_homology", validate="off").value
    assert KhoHoValidator().known_value(knot, "rational_khovanov_homology") == native


@khoho
def test_anchor_value_for_the_right_handed_trefoil():
    from tetradrome import knots

    ranks = KhoHoValidator().known_value(knots.from_name("3_1"), "rational_khovanov_homology")
    assert ranks == {(0, 1): 1, (0, 3): 1, (2, 5): 1, (3, 9): 1}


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

    result = invariants.compute(knots.from_name("5_2"), "rational_khovanov_homology")
    record = next(v for v in result.validation.validators if v.oracle == "khoho")
    assert record.verdict == "pass"
    assert record.version.startswith("khoho git:")