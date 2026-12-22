# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

from collections import defaultdict

import pytest

from tetradrome.algebra import dense_reduction_bytes, max_grading_bytes, predict_size
from tetradrome.engines.floer import (
    GridDiagram,
    grading_histogram,
    grid_complexes,
    grid_poincare,
    hfk_hat,
    hfk_hat_many,
    staircase_grid,
    tau,
    tau_many,
)
from tetradrome.engines.floer.generation import grading_histogram_reference

AGREEMENT_KNOTS = ["3_1", "4_1", "5_2"]


@pytest.mark.parametrize("name", AGREEMENT_KNOTS)
def test_backends_agree_with_reference(name):
    grid = GridDiagram.from_knotinfo(name)
    reference = grid_poincare(grid, backend="reference")
    assert grid_poincare(grid, backend="bitint") == reference


@pytest.mark.parametrize("name", AGREEMENT_KNOTS)
def test_scheduled_histogram_matches_serial_walk(name):
    grid = GridDiagram.from_knotinfo(name)
    assert grading_histogram(grid) == grading_histogram_reference(grid)


def test_staircase_grid_is_valid_and_trivial():
    grid = staircase_grid(5)
    assert grid.n == 5
    assert sorted(grid.O) == list(range(5)) and sorted(grid.X) == list(range(5))
    assert hfk_hat(grid) == {(0, 0): 1}


@pytest.mark.parametrize("name", AGREEMENT_KNOTS)
def test_histogram_cost_matches_built_complex_cost(name):
    grid = GridDiagram.from_knotinfo(name)
    complexes = grid_complexes(grid)
    histogram = grading_histogram(grid)

    by_alexander = defaultdict(dict)
    for (a_grading, degree), count in histogram.items():
        by_alexander[a_grading][degree] = count
    assert set(by_alexander) == set(complexes)
    for a_grading, cx in complexes.items():
        assert by_alexander[a_grading] == {n: cx.dim(n) for n in cx.degrees()}

    built = sum(predict_size(cx).packed_peak_bytes for cx in complexes.values())
    assert dense_reduction_bytes(histogram) == built
    assert max_grading_bytes(histogram) == max(
        predict_size(cx).packed_peak_bytes for cx in complexes.values()
    )


def test_many_knots_in_one_graph_match_one_knot_at_a_time():
    grids = {name: GridDiagram.from_knotinfo(name) for name in AGREEMENT_KNOTS}
    assert hfk_hat_many(grids) == ({name: hfk_hat(grid) for name, grid in grids.items()}, {})
    assert tau_many(grids) == ({name: tau(grid) for name, grid in grids.items()}, {})


def test_many_knots_reuse_given_histograms():
    grids = {name: GridDiagram.from_knotinfo(name) for name in AGREEMENT_KNOTS}
    histograms = {name: grading_histogram(grid) for name, grid in grids.items()}
    assert tau_many(grids, histograms=histograms) == tau_many(grids)
