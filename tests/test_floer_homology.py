# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

from collections import defaultdict

import pytest

from tetradrome.backends import knotinfo_backend as ki
from tetradrome.engines.floer import differential, seifert_genus
from tetradrome.engines.floer.grid import GridDiagram
from tetradrome.engines.floer.gradings import alexander, maslov

STRUCTURAL_KNOTS = ["3_1", "4_1"]


@pytest.mark.parametrize("name", STRUCTURAL_KNOTS)
def test_differential_grades_and_squares_to_zero(name):
    grid = GridDiagram.from_knotinfo(name)
    for state in grid.generators():
        m, a = maslov(grid, state), alexander(grid, state)
        composite = defaultdict(int)
        for y in differential(grid, state):
            assert maslov(grid, y) == m - 1
            assert alexander(grid, y) == a
            for z in differential(grid, y):
                composite[z] += 1
        assert all(count % 2 == 0 for count in composite.values())


def test_hfk_and_genus_match_knotinfo(floer_knot, floer_hfk):
    name, _ = floer_knot
    ranks, failures = floer_hfk
    assert name not in failures, failures.get(name)
    assert ranks[name] == ki.hfk_ranks(name)
    assert max(a for _m, a in ranks[name]) == int(ki.lookup(name)["three_genus"])


def test_seifert_genus_reads_top_grading():
    assert seifert_genus(GridDiagram.from_knotinfo("4_1")) == 1
