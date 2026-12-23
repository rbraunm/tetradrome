# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome.diagrams.build import from_name
from tetradrome.engines.floer.cfk import FullComplex
from tetradrome.engines.floer.differential import differential
from tetradrome.engines.floer.grid_construction import grid_from_pd
from tetradrome.engines.floer.minus import MinusComplex


def _grid(name):
    return grid_from_pd(from_name(name).pd_code)


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_1", "5_2"])
def test_the_full_complex_squares_to_zero_over_f2_u_v(name):
    # No thin annulus appears between two points of a state, so there is no U V curvature.
    assert FullComplex(_grid(name)).d_squared_is_zero()


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_2"])
def test_the_full_complex_u_v_zero_slice_is_the_blocked_hat_differential(name):
    grid = _grid(name)
    complex_ = FullComplex(grid)
    hat = complex_.hat_differential()
    for state in complex_.states:
        assert hat[state] == set(differential(grid, state))


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_2"])
def test_the_full_complex_v_zero_slice_is_the_minus_complex(name):
    grid = _grid(name)
    full = FullComplex(grid).minus_arrows()
    minus = MinusComplex(grid).differential
    assert full == minus
