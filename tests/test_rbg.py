# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome.errors import TetradromeError
from tetradrome.fourmanifolds.rbg import RBGLink


def test_a_special_rbg_link():
    # R a 0-framed unknot; B and G are 0-framed meridians of R (linking 1), unlinked from each other.
    link = RBGLink(((0, 1, 1), (1, 0, 0), (1, 0, 0)))
    assert link.first_homology_is_Z()
    assert link.recovers_sphere((0, 2))   # R u G surgers to a homology sphere
    assert link.recovers_sphere((0, 1))   # R u B surgers to a homology sphere
    assert link.is_rbg_link()


def test_unlinked_components_are_not_an_rbg_link():
    link = RBGLink(((0, 0, 0), (0, 0, 0), (0, 0, 0)))
    assert not link.first_homology_is_Z()   # H_1 = Z^3, not Z
    assert not link.is_rbg_link()


def test_a_sublink_that_misses_a_homology_sphere():
    # R u B has a 2x2 linking matrix of determinant -4, not +-1.
    link = RBGLink(((0, 2, 1), (2, 0, 0), (1, 0, 0)))
    assert not link.recovers_sphere((0, 1))
    assert not link.is_rbg_link()


def test_wrong_shape_rejected():
    with pytest.raises(TetradromeError):
        RBGLink(((0, 1), (1, 0)))


def test_non_symmetric_rejected():
    with pytest.raises(TetradromeError):
        RBGLink(((0, 1, 1), (2, 0, 0), (1, 0, 0)))


from tetradrome.diagrams.build import from_name
from tetradrome.fourmanifolds.rbg import k_g_pd
from tetradrome.invariants.jones import jones_polynomial

# Two special RBG links (Manolescu-Piccirillo style), each as a B-flat strand diagram: the cup,
# cap and crossing events below and above the band, the strands the band spans, and R's strand.
_EXAMPLE_A = dict(
    below=[("cup", 1, "G"), ("cup", 1, "G"), ("x", 0, -1), ("x", 2, -1), ("x", 2, -1), ("x", 2, -1)],
    above=[("x", 2, 1), ("x", 0, -1), ("x", 1, -1), ("cap", 2), ("cap", 1)],
    low=0, high=2, removed=1,
)
_EXAMPLE_B = dict(
    below=[("cup", 1, "G"), ("cup", 0, "G"), ("x", 2, -1), ("x", 1, -1), ("x", 1, -1), ("x", 3, 1)],
    above=[("x", 1, 1), ("x", 0, -1), ("x", 1, 1), ("x", 2, 1), ("cap", 2), ("cap", 0)],
    low=2, high=4, removed=4,
)


def _jones_up_to_mirror(pd):
    low, coeffs = jones_polynomial(pd)
    high = low + len(coeffs) - 1
    return min((low, coeffs), (-high, tuple(reversed(coeffs))))


def _k_g_is(example, r, name):
    pd = k_g_pd(example["below"], example["above"], example["low"], example["high"],
                example["removed"], r)
    reference = (0, (1,)) if name == "unknot" else _jones_up_to_mirror(from_name(name).pd_code)
    assert _jones_up_to_mirror(pd) == reference


def test_k_g_of_example_a_by_surgery_coefficient():
    _k_g_is(_EXAMPLE_A, -1, "unknot")
    _k_g_is(_EXAMPLE_A, 0, "6_2")
    _k_g_is(_EXAMPLE_A, 1, "8_6")
    _k_g_is(_EXAMPLE_A, 2, "10_20")


def test_k_g_of_example_b_by_surgery_coefficient():
    _k_g_is(_EXAMPLE_B, -1, "8_8")
    _k_g_is(_EXAMPLE_B, 0, "6_3")
    _k_g_is(_EXAMPLE_B, 1, "unknot")
    _k_g_is(_EXAMPLE_B, 2, "6_2")
