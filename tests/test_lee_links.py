# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import knots
from tetradrome.engines.khovanov.lee import lee_dimension_check


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_2", "8_19"])
def test_a_knot_s_lee_homology_is_two_dimensional(name):
    assert knots.lee_homology(knots.from_name(name)) == {0: 2}


@pytest.mark.parametrize("word,components", [
    ([-1, -1], 2), ([1, 1], 2), ([1, 1, 1, 1], 2), ([-2, -2, -1, 2, -1], 2),
    ([1, 1, 1], 1), ([1, 2, 1, 2], 1)])
def test_lee_dimension_is_two_to_the_components(word, components):
    link = knots.link_from_braid(word)
    assert knots.components(link) == components
    assert sum(knots.lee_homology(link).values()) == 2 ** components


def test_the_hopf_link_lee_homology_splits_by_linking():
    # Both orientations: two generators in degree 0, two in degree 2.
    assert knots.lee_homology(knots.link_from_braid([-1, -1])) == {0: 2, 2: 2}
    assert knots.lee_homology(knots.link_from_braid([1, 1])) == {0: 2, 2: 2}


def test_a_wrong_component_count_is_caught():
    # The trefoil is a knot; claiming two components fails the dimension check.
    with pytest.raises(ValueError, match="not a 2-component link"):
        lee_dimension_check(knots.from_name("3_1").pd_code, 2)
