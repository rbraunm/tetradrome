# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

from __future__ import annotations

import math

import pytest

from tetradrome.engines.floer.grid import GridDiagram, staircase_grid
from tetradrome.engines.floer.generation import _unrank
from tetradrome.engines.floer.differential import differential, filtered_differential
from tetradrome.engines.floer.differential_jit import (
    HAVE_NUMPY,
    differential_block,
    filtered_differential_block,
)

pytestmark = pytest.mark.skipif(not HAVE_NUMPY, reason="the jit differential tier needs numpy")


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


def _hat(grid):
    return (lambda states: differential_block(states, grid.O, grid.X)), differential


def _filtered(grid):
    return (lambda states: filtered_differential_block(states, grid.O)), filtered_differential


def _assert_exhaustive_agreement(grid, flavour=_hat):
    import numpy as np

    block, reference = flavour(grid)
    n = grid.n
    total = math.factorial(n)
    states = np.array([_unrank(k, n) for k in range(total)], dtype=np.int64)
    out_pairs, out_counts = block(states)
    assert out_counts.shape == (total,)
    for index in range(total):
        sigma = tuple(int(value) for value in states[index])
        reconstructed = {}
        for slot in range(int(out_counts[index])):
            code = int(out_pairs[index, slot])
            i, j = divmod(code, n)
            target = list(sigma)
            target[i], target[j] = sigma[j], sigma[i]
            reconstructed[tuple(target)] = 1
        assert reconstructed == reference(grid, sigma), (n, sigma)


@pytest.mark.parametrize("n", range(2, 9))
def test_differential_jit_matches_reference_staircase(n):
    _assert_exhaustive_agreement(staircase_grid(n))


@pytest.mark.parametrize("name", _roster_params())
def test_differential_jit_matches_reference_roster(name):
    if name is None:
        pytest.skip("KnotInfo backend unavailable")
    _assert_exhaustive_agreement(GridDiagram.from_knotinfo(name))


@pytest.mark.parametrize("n", range(2, 9))
def test_filtered_differential_jit_matches_reference_staircase(n):
    _assert_exhaustive_agreement(staircase_grid(n), _filtered)


@pytest.mark.parametrize("name", _roster_params())
def test_filtered_differential_jit_matches_reference_roster(name):
    if name is None:
        pytest.skip("KnotInfo backend unavailable")
    _assert_exhaustive_agreement(GridDiagram.from_knotinfo(name), _filtered)


@pytest.mark.heavy
@pytest.mark.parametrize("n", (9, 10))
def test_differential_jit_matches_reference_staircase_large(n):
    _assert_exhaustive_agreement(staircase_grid(n))
