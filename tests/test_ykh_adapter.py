# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import knots
from tetradrome.backends.ykh_adapter import YkhValidator
from tetradrome.invariants import compute

_ykh = YkhValidator()
_FAMILIES = ["khovanov_homology", "rational_khovanov_homology",
             "reduced_khovanov_homology", "reduced_rational_khovanov_homology"]


def test_ykh_covers_the_field_khovanov_families():
    assert _ykh.covered_invariants == set(_FAMILIES)


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_1", "7_4", "6_2", "8_19"])  # thick ones have rank >= 2
@pytest.mark.parametrize("invariant", _FAMILIES)
def test_ykh_agrees_with_the_native_khovanov(name, invariant):
    if not _ykh.is_available():
        pytest.skip("ykh is not installed on this host")
    knot = knots.from_name(name)
    native = compute(knot, invariant, validate="off").value
    assert _ykh.known_value(knot, invariant) == native


def test_ykh_returns_none_for_an_uncovered_invariant():
    if not _ykh.is_available():
        pytest.skip("ykh is not installed on this host")
    assert _ykh.known_value(knots.from_name("3_1"), "jones_polynomial") is None
