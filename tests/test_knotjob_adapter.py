# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

import shutil

import pytest

if shutil.which("knotjob") is None:
    pytest.skip("knotjob binary not on PATH", allow_module_level=True)

from tetradrome import invariants, knots
from tetradrome.backends.knotjob_adapter import (
    KnotJobValidator,
    _f2_from_integral,
    _parse_khovanov,
)

COVERED = ["khovanov_homology", "rational_khovanov_homology", "rasmussen_s"]
SWEEP = ["3_1", "4_1", "5_2", "8_19"]


def test_validator_available_and_versioned():
    validator = KnotJobValidator()
    assert validator.is_available() is True
    info = validator.version_info()
    assert set(info) == {"knotjob"}
    assert info["knotjob"].startswith("sha256:")


@pytest.mark.parametrize("name", SWEEP)
@pytest.mark.parametrize("invariant", COVERED)
def test_knotjob_matches_native_canonical(name, invariant):
    """KnotJob's value under the canonical name and convention equals the native one."""
    knot = knots.from_name(name)
    native = invariants.compute(knot, invariant, validate="off").value
    assert KnotJobValidator().known_value(knot, invariant) == native


def test_anchor_values_for_chiral_knots():
    validator = KnotJobValidator()
    assert validator.known_value(knots.from_name("3_1"), "rasmussen_s") == -2
    assert validator.known_value(knots.from_name("8_19"), "rasmussen_s") == -6
    ranks = validator.known_value(knots.from_name("3_1"), "rational_khovanov_homology")
    assert sum(ranks.values()) == 4
    assert min(h for h, _ in ranks) == -3


def test_uncovered_invariant_and_pdless_knot_return_none():
    validator = KnotJobValidator()
    assert validator.known_value(knots.from_name("3_1"), "determinant") is None
    braid_only = knots.from_braid([1, 1, 1])
    assert validator.known_value(braid_only, "khovanov_homology") is None


def test_parse_khovanov_and_uct():
    assert _parse_khovanov("q^-1 + q + t^2q^5 + t^3q^9") == {
        (0, -1): 1, (0, 1): 1, (2, 5): 1, (3, 9): 1,
    }
    with pytest.raises(ValueError):
        _parse_khovanov("")
    # A Z/2 summand at (h, q) contributes F2 classes at (h, q) and (h-1, q).
    assert _f2_from_integral({(0, 1): 1}, {(3, 9): 1}) == {
        (0, 1): 1, (3, 9): 1, (2, 9): 1,
    }


def test_end_to_end_strict_records_knotjob():
    result = invariants.compute(knots.from_name("4_1"), "rasmussen_s")
    record = next(v for v in result.validation.validators if v.oracle == "knotjob")
    assert record.verdict == "pass"
    assert record.version.startswith("knotjob sha256:")


def test_f2_torsion_reads_every_even_order_in_the_unreduced_section_only():
    """KnotJob prints torsion per section and per order."""
    from tetradrome.backends.knotjob_adapter import _unreduced_even_torsion

    text = (
        "Knot 1\n"
        "S-Invariant mod 0 : 2\n"
        "Integral unreduced Khovanov Homology : q + q^3\n"
        "Torsion of order 2 : t^2 q^5\n"
        "Torsion of order 4 : t^3 q^7\n"
        "Torsion of order 3 : t^4 q^9\n"
        "Integral reduced Khovanov Homology : q^2\n"
        "Torsion of order 2 : t^5 q^11\n"
    )
    assert _unreduced_even_torsion(text) == {(2, 5): 1, (3, 7): 1}


def test_f2_torsion_on_real_output_matches_the_single_order_2_line():
    from tetradrome.backends.knotjob_adapter import _unreduced_even_torsion

    text = (
        "Knot 1\n"
        "S-Invariant mod 0 : 6\n"
        "Integral unreduced Khovanov Homology : q^5 + q^7 + t^2 q^9 + t^3 q^13 + t^4 q^11"
        " + t^4 q^13 + t^5 q^15 + t^5 q^17\n"
        "Torsion of order 2 : t^3 q^11\n"
        "Integral reduced Khovanov Homology : q^6 + t^2 q^10 + t^3 q^12 + t^4 q^12 + t^5 q^16\n"
    )
    assert _unreduced_even_torsion(text) == {(3, 11): 1}
