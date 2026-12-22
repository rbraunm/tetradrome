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
