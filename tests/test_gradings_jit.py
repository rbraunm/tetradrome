# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

from __future__ import annotations

import math

import pytest

from tetradrome.engines.floer.grid import GridDiagram, staircase_grid
from tetradrome.engines.floer.generation import _unrank
from tetradrome.engines.floer.gradings import alexander, maslov
from tetradrome.engines.floer.gradings_jit import HAVE_NUMPY, maslov_alexander_block

pytestmark = pytest.mark.skipif(not HAVE_NUMPY, reason="the jit gradings tier needs numpy")


def _roster_params():
    try:
        from tetradrome.engines.floer import floer_roster
        from tetradrome.errors import BackendUnavailable
    except Exception:  # pragma: no cover - import wiring
        return [pytest.param(None, id="knotinfo-unavailable", marks=pytest.mark.skip(
            reason="KnotInfo backend unavailable"))]
    try:
        return [pytest.param(name, id=f"{name}_n{n}") for name, n in floer_roster(8)]
    except BackendUnavailable:
        return [pytest.param(None, id="knotinfo-unavailable", marks=pytest.mark.skip(
            reason="KnotInfo backend unavailable"))]


def _assert_exhaustive_agreement(grid):
    import numpy as np

    total = math.factorial(grid.n)
    states = np.array([_unrank(k, grid.n) for k in range(total)], dtype=np.int64)
    maslov_jit, alexander_jit = maslov_alexander_block(states, grid.O, grid.X)
    assert maslov_jit.shape == (total,)
    assert alexander_jit.shape == (total,)
    for index in range(total):
        sigma = tuple(int(value) for value in states[index])
        assert int(maslov_jit[index]) == maslov(grid, sigma), (grid.n, sigma, "maslov")
        assert int(alexander_jit[index]) == alexander(grid, sigma), (grid.n, sigma, "alexander")


@pytest.mark.parametrize("n", range(2, 9))
def test_gradings_jit_matches_reference_staircase(n):
    _assert_exhaustive_agreement(staircase_grid(n))


@pytest.mark.parametrize("name", _roster_params())
def test_gradings_jit_matches_reference_roster(name):
    if name is None:
        pytest.skip("KnotInfo backend unavailable")
    _assert_exhaustive_agreement(GridDiagram.from_knotinfo(name))


@pytest.mark.heavy
@pytest.mark.parametrize("n", (9, 10))
def test_gradings_jit_matches_reference_staircase_large(n):
    _assert_exhaustive_agreement(staircase_grid(n))
