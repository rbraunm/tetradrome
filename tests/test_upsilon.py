# SPDX-License-Identifier: Apache-2.0

from fractions import Fraction

import pytest

from tetradrome import knots
from tetradrome.engines.floer.grid_store import knot_grid
from tetradrome.engines.floer.tmodified import TModifiedComplex, upsilon_at
from tetradrome.errors import TetradromeError
from tetradrome.invariants import seifert
from tetradrome.diagrams.reduction import reduced

SMALL = ["3_1", "4_1"]  # the knots whose grid (n <= 6) the full grid route handles quickly


def _signature(name):
    return seifert.signature(seifert.nonsingular(
        seifert.seifert_matrix_from_pd(reduced(knots.from_name(name).pd_code))))


@pytest.mark.parametrize("name", SMALL)
@pytest.mark.parametrize("t", [Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), Fraction(1),
                               Fraction(4, 3), Fraction(3, 2)])
def test_upsilon_matches_the_alternating_formula(name, t):
    # For an alternating knot, Upsilon(t) = (1 - |t - 1|) * signature / 2 (Foldvari, OSS).
    expected = (1 - abs(t - 1)) * Fraction(_signature(name), 2)
    assert knots.upsilon(knots.from_name(name), t) == expected


@pytest.mark.parametrize("name", SMALL)
def test_upsilon_endpoints_and_symmetry(name):
    knot = knots.from_name(name)
    assert knots.upsilon(knot, 0) == 0
    assert knots.upsilon(knot, 2) == 0
    for t in (Fraction(1, 4), Fraction(3, 5)):
        assert knots.upsilon(knot, t) == knots.upsilon(knot, 2 - t)


def test_the_slope_at_zero_is_minus_tau():
    # Upsilon'(0+) = -tau; on [0, small] Upsilon(t) = -tau * t for the trefoil (tau = 1).
    trefoil = knots.from_name("3_1")
    assert knots.upsilon(trefoil, Fraction(1, 3)) == Fraction(-1, 3)
    assert knots.upsilon(trefoil, Fraction(1, 5)) == Fraction(-1, 5)


def test_the_t_modified_differential_squares_to_zero():
    grid = knot_grid(knots.from_name("3_1").pd_code).grid
    for t in (Fraction(1, 2), Fraction(1), Fraction(3, 2)):
        assert TModifiedComplex(grid, t).d_squared_is_zero()


def test_a_large_grid_is_refused():
    # A 7x7 grid has 5040 states, at the edge; something bigger must fail loud, not hang.
    grid = knot_grid(knots.from_name("6_2").pd_code).grid
    if __import__("math").factorial(grid.n) > 5040:
        with pytest.raises(TetradromeError, match="feasible only for small grids"):
            upsilon_at(grid, Fraction(1))


@pytest.mark.heavy
def test_upsilon_of_a_non_thin_knot():
    """T(3,4) = 8_19 is not thin, so it exercises Upsilon off the thin diagonal.

    Upsilon_{T(3,4)}(t) = -3t for t in [0, 2/3], then -2 on [2/3, 4/3] (Ozsvath-Stipsicz-Szabo).
    """
    knot = knots.from_name("8_19")
    assert knots.upsilon(knot, Fraction(1, 3)) == Fraction(-1)
    assert knots.upsilon(knot, Fraction(1, 2)) == Fraction(-3, 2)
    assert knots.upsilon(knot, Fraction(2, 3)) == Fraction(-2)
    assert knots.upsilon(knot, Fraction(1)) == Fraction(-2)
    # Symmetry about t = 1 holds off the diagonal too.
    assert knots.upsilon(knot, Fraction(4, 3)) == Fraction(-2)
    assert knots.upsilon(knot, Fraction(5, 3)) == Fraction(-1)
