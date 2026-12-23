# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome.diagrams.build import from_name
from tetradrome.engines.floer.differential import differential
from tetradrome.engines.floer.grid_construction import grid_from_pd
from tetradrome.engines.floer.minus import MinusComplex, MultiVariableMinus


def _grid(name):
    return grid_from_pd(from_name(name).pd_code)


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_1", "5_2"])
def test_the_minus_differential_squares_to_zero(name):
    assert MinusComplex(_grid(name)).d_squared_is_zero()


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_1", "5_2"])
def test_the_minus_complex_at_u_zero_is_the_fully_blocked_differential(name):
    # Setting U = 0 keeps the rectangles with no O marker inside, which (avoiding X already) are the
    # rectangles avoiding every marker: exactly the fully blocked HFK-hat differential.
    grid = _grid(name)
    complex_ = MinusComplex(grid)
    blocked = complex_.blocked_differential()
    for state in complex_.states:
        assert blocked[state] == set(differential(grid, state))


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_1", "5_2"])
def test_the_multivariable_minus_differential_squares_to_zero(name):
    assert MultiVariableMinus(_grid(name)).d_squared_is_zero()


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_2"])
def test_collapsing_the_variables_recovers_the_single_variable_minus_complex(name):
    grid = _grid(name)
    assert MultiVariableMinus(grid).collapsed() == MinusComplex(grid).differential


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_2"])
def test_the_reduced_minus_complex_keeps_only_positive_U_arrows(name):
    # Cancelling the U^0 arrows leaves a minimal model; every surviving arrow raises U.
    _, _, arrows = MinusComplex(_grid(name)).reduced()
    assert any(arrows.values())   # a knot of positive genus keeps some U arrow
    for row in arrows.values():
        for exponents in row.values():
            assert exponents and all(exponent >= 1 for exponent in exponents)
