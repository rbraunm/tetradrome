# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

from collections import defaultdict

import pytest

from tetradrome.algebra import f2_rank, pack_columns
from tetradrome.backends import knotinfo_backend as ki
from tetradrome.engines.floer import filtered_differential, maslov, tau
from tetradrome.engines.floer.generation import grading_histogram_reference
from tetradrome.engines.floer.grid import GridDiagram
from tetradrome.engines.floer.scheduling import tau_graph
from tetradrome.engines.floer.tau import tau_reference
from tetradrome.scheduler import Scheduler, detect_machine


def test_tau_matches_knotinfo(floer_knot, floer_tau):
    name, _ = floer_knot
    values, failures = floer_tau
    assert name not in failures, failures.get(name)
    assert values[name] == ki.known_answer(name, "ozsvath_szabo_tau")


@pytest.mark.parametrize("name", ["3_1", "4_1", "5_1", "5_2", "6_1", "8_19"])
def test_scheduled_tau_matches_serial_reference(name):
    grid = GridDiagram.from_knotinfo(name)
    assert tau(grid) == tau_reference(grid)


def test_tau_graph_reports_the_reference_ranks():
    # Small slices, so that the merge across slices is exercised.
    grid = GridDiagram.from_knotinfo("3_1")
    by_maslov = defaultdict(list)
    for state in grid.generators():
        by_maslov[maslov(grid, state)].append(state)
    c0, c_minus, c1 = by_maslov[0], by_maslov[-1], by_maslov[1]
    minus_index = {state: i for i, state in enumerate(c_minus)}
    zero_index = {state: i for i, state in enumerate(c0)}
    d0 = [frozenset(minus_index[y] for y in filtered_differential(grid, s)) for s in c0]
    d1 = [frozenset(zero_index[y] for y in filtered_differential(grid, s)) for s in c1]

    graph, assemble_key = tau_graph(grid, grading_histogram_reference(grid), slice_states=16)
    report = Scheduler(detect_machine()).run(graph)
    assert report.failures == []
    assert report.results[assemble_key] == (
        len(c0), f2_rank(pack_columns(d0)), f2_rank(pack_columns(d1)), tau_reference(grid))


def test_tau_sign_tracks_chirality():
    trefoil = GridDiagram.from_knotinfo("3_1")
    mirror = GridDiagram(list(reversed(trefoil.O)), list(reversed(trefoil.X)))
    assert tau(trefoil) == -tau(mirror)
    assert tau(trefoil) != 0
