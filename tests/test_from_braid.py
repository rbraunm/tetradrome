# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

import pytest

from tetradrome import invariants, knots
from tetradrome.errors import UnknownKnot


def torus(p, q):
    """Braid word for the (p, q) torus knot: (s1 s2 ... s_{p-1})^q."""
    return list(range(1, p)) * q


def test_from_braid_rejects_empty():
    with pytest.raises(ValueError):
        knots.from_braid([])


def test_from_braid_rejects_zero_entry():
    with pytest.raises(ValueError):
        knots.from_braid([1, 0, 2])


def test_from_braid_draws_the_closure():
    k = knots.from_braid([1, 1, 1])
    assert k.braid == (1, 1, 1)
    assert k.crossing_number == 3


def test_from_braid_rejects_a_link():
    with pytest.raises(ValueError, match="2-component link"):
        knots.from_braid([1, 1])


def test_from_braid_with_identity_validates():
    k = knots.from_braid([1, 1, 1], identity="3_1")
    det = invariants.compute(k, "determinant", validate="soft")
    sig = invariants.compute(k, "signature", validate="soft")
    assert det.value == 3 and det.validation.verdict("knotinfo") == "pass"
    assert sig.value == -2 and sig.validation.verdict("knotinfo") == "pass"
    assert det.provenance.inputs == "braid_word"


def test_an_offtable_braid_is_checked_by_a_computed_oracle():
    out = invariants.compute(knots.from_braid(torus(2, 15)), "determinant")
    assert out.value == 15
    assert out.validation.verdict("regina") == "pass"
    assert out.validation.verdict("knotinfo") == "not_run"
    assert out.knot == "(braid word)"


def test_compute_needs_braid_or_identity():
    pd_code = knots.from_name("3_1").pd_code
    k = knots.from_pd(pd_code)
    with pytest.raises(UnknownKnot):
        invariants.compute(k, "determinant", validate="off")


@pytest.mark.parametrize("n", [15, 17, 21, 25])
def test_offtable_torus_2n_closed_form(n):
    """T(2,n), n odd: determinant = n, signature = -(n-1)."""
    k = knots.from_braid(torus(2, n))
    det = invariants.compute(k, "determinant", validate="off")
    sig = invariants.compute(k, "signature", validate="off")
    assert det.value == n
    assert sig.value == -(n - 1)


def test_offtable_torus_symmetry():
    a = knots.from_braid(torus(4, 5))
    b = knots.from_braid(torus(5, 4))
    da = invariants.compute(a, "determinant", validate="off").value
    db = invariants.compute(b, "determinant", validate="off").value
    sa = invariants.compute(a, "signature", validate="off").value
    sb = invariants.compute(b, "signature", validate="off").value
    assert da == db
    assert sa == sb
