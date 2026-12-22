# SPDX-License-Identifier: Apache-2.0

from fractions import Fraction

import pytest

from tetradrome import knots
from tetradrome.backends import yui_hfk_adapter
from tetradrome.engines.floer.grid_store import knot_grid
from tetradrome.engines.floer.tmodified import upsilon_at

pytestmark = pytest.mark.skipif(not yui_hfk_adapter.is_available(),
                                reason="yhf (yui-hfk) not on PATH")


@pytest.mark.parametrize("name,points", [
    ("3_1", {Fraction(1): Fraction(-1)}),
    ("5_2", {Fraction(1): Fraction(-1)}),
    ("8_19", {Fraction(1, 2): Fraction(-3, 2), Fraction(2, 3): Fraction(-2), Fraction(1): Fraction(-2)}),
])
def test_native_upsilon_matches_yui_hfk(name, points):
    grid = knot_grid(knots.from_name(name).pd_code).grid
    for t, _ in points.items():
        assert upsilon_at(grid, t) == yui_hfk_adapter.upsilon_at(grid, t)


def test_the_non_thin_knot_agrees_across_its_breakpoints():
    grid = knot_grid(knots.from_name("8_19").pd_code).grid
    for t in (Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), Fraction(1), Fraction(4, 3)):
        assert upsilon_at(grid, t) == yui_hfk_adapter.upsilon_at(grid, t)
