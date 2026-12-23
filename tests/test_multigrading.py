# SPDX-License-Identifier: Apache-2.0

import itertools
from fractions import Fraction

import pytest

from tetradrome import knots
from tetradrome.diagrams.reduction import reduced
from tetradrome.engines.floer.grid_construction import built
from tetradrome.engines.floer.gradings import (
    _row_components,
    alexander,
    alexander_multi,
    maslov,
)


def _grid(braid):
    return built(reduced(knots.link_from_braid(braid).pd_code))


@pytest.mark.parametrize("braid", [[1, 1], [1, 1, 1, 1], [1, 1, 2, 2], [1, 1, 1, 1, 1, 1]])
def test_the_alexander_multigrading_sums_to_the_collapsed_grading(braid):
    grid = _grid(braid)
    for sigma in grid.generators():
        assert sum(alexander_multi(grid, sigma)) == alexander(grid, sigma)


def _laurent_mul(a, b):
    out: dict = {}
    for e1, c1 in a.items():
        for e2, c2 in b.items():
            key = tuple(x + y for x, y in zip(e1, e2))
            out[key] = out.get(key, 0) + c1 * c2
    return {k: v for k, v in out.items() if v}


def _canonical(poly):
    if not poly:
        return frozenset()
    n = len(next(iter(poly)))
    low = tuple(min(k[i] for k in poly) for i in range(n))
    shifted = {tuple(a - b for a, b in zip(k, low)): v for k, v in poly.items()}
    if shifted[max(shifted)] < 0:
        shifted = {k: -v for k, v in shifted.items()}
    return frozenset(shifted.items())


def _orientation_forms(poly):
    if not poly:
        return {frozenset()}
    n = len(next(iter(poly)))
    forms = set()
    for perm in itertools.permutations(range(n)):
        for signs in itertools.product((1, -1), repeat=n):
            forms.add(_canonical({tuple(signs[i] * k[perm[i]] for i in range(n)): v
                                  for k, v in poly.items()}))
    return forms


@pytest.mark.parametrize("braid", [[1, 1], [1, 1, 1, 1], [1, 1, 2, 2], [1, 1, 1, 1, 1, 1]])
def test_the_multigraded_euler_characteristic_is_the_multivariable_alexander(braid):
    # The fully blocked grid's multi-graded Euler characteristic is the multivariable Alexander
    # polynomial times one (1 - t_i^-1)^(n_i - 1) (t_i^1/2 - t_i^-1/2) factor per component (the
    # extra basepoints), up to the orientation the grid and the Wirtinger presentation each choose.
    link = knots.link_from_braid(braid)
    grid = built(reduced(link.pd_code))
    component, components = _row_components(grid)
    counts = [sum(1 for r in range(grid.n) if component[r] == i) for i in range(components)]
    euler: dict = {}
    for sigma in grid.generators():
        key = tuple(int(2 * a) for a in alexander_multi(grid, sigma))   # double to stay integral
        euler[key] = euler.get(key, 0) + (-1 if maslov(grid, sigma) % 2 else 1)
    euler = {k: v for k, v in euler.items() if v}
    expected = {tuple(2 * e for e in exps): c
                for exps, c in knots.multivariable_alexander(link).items()}
    for i in range(components):
        unit = lambda e, c: (tuple(e if j == i else 0 for j in range(components)), c)
        expected = _laurent_mul(expected, dict([unit(1, 1), unit(-1, -1)]))
        for _ in range(counts[i] - 1):
            expected = _laurent_mul(expected, dict([unit(0, 1), unit(-2, -1)]))
    assert _canonical(euler) in _orientation_forms(expected)
