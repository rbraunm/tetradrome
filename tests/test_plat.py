# SPDX-License-Identifier: Apache-2.0

from tetradrome.diagrams.plat import PlatBuilder
from tetradrome.invariants.jones import jones_polynomial


def _plat4(word):
    b = PlatBuilder()
    b.cup(0)
    b.cup(2)
    for position, sign in word:
        b.cross(position, sign)
    b.cap(2)
    b.cap(0)
    return b.pd()


def _determinant(pd):
    low, coeffs = jones_polynomial(pd)
    return abs(sum(coeff * ((-1) ** (low + index)) for index, coeff in enumerate(coeffs)))


def test_middle_twists_three_make_the_trefoil():
    pd = _plat4([(1, 1), (1, 1), (1, 1)])
    assert len(pd) == 3
    assert jones_polynomial(pd) == (1, (1, 0, 1, -1))  # right-handed trefoil


def test_the_sign_mirrors_the_knot():
    right = jones_polynomial(_plat4([(1, 1), (1, 1), (1, 1)]))
    left = jones_polynomial(_plat4([(1, -1), (1, -1), (1, -1)]))
    low, coeffs = right
    high = low + len(coeffs) - 1
    assert left == (-high, tuple(reversed(coeffs)))  # mirror negates the Jones exponents


def test_five_middle_twists_make_the_cinquefoil():
    pd = _plat4([(1, 1)] * 5)
    assert _determinant(pd) == 5
    assert jones_polynomial(pd) == (2, (1, 0, 1, -1, 1, -1))  # (2, 5) torus knot


def test_open_ends_are_rejected():
    import pytest

    b = PlatBuilder()
    b.cup(0)
    with pytest.raises(ValueError):
        b.pd()
