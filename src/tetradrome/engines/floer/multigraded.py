# SPDX-License-Identifier: Apache-2.0

"""Multi-graded link knot Floer homology HFK-hat from a grid (TET-23).

The fully blocked grid homology, graded by (Maslov, A_1, ..., A_l) with one Alexander grading per
component, is the link's HFK-hat tensored with one two-dimensional factor V_i per extra O marker on
component i. Dividing those factors out, as the collapsed engine does with a single V, recovers
HFK-hat. Its graded Euler characteristic is the multivariable Alexander polynomial.
"""
from __future__ import annotations

from collections import defaultdict

from ...algebra.reduce_f2_packed import pack_columns
from ...algebra.reduce_reference import f2_rank
from ...errors import UnvalidatedResult
from .differential import differential
from .gradings import _row_components, alexander_multi, maslov
from .homology import _divide_by_V_once


def multigraded_grid_homology(grid) -> dict:
    """``{(Maslov, A_1, ..., A_l): rank}`` of the fully blocked grid complex."""
    states = list(grid.generators())
    grading = {s: (maslov(grid, s), alexander_multi(grid, s)) for s in states}
    by_alexander: dict = defaultdict(list)
    for s in states:
        by_alexander[grading[s][1]].append(s)
    result: dict = {}
    for alexander, members in by_alexander.items():
        by_maslov: dict = defaultdict(list)
        place: dict = {}
        for s in members:
            place[s] = len(by_maslov[grading[s][0]])
            by_maslov[grading[s][0]].append(s)
        rank: dict = {}
        for m, sources in by_maslov.items():
            columns = [[place[t] for t in differential(grid, s) if grading.get(t) == (m - 1, alexander)]
                       for s in sources]
            rank[m] = f2_rank(pack_columns(columns)) if any(columns) else 0
        for m, sources in by_maslov.items():
            homology = len(sources) - rank.get(m, 0) - rank.get(m + 1, 0)
            if homology:
                result[(m, *alexander)] = homology
    return result


def _slice_dimension(key: tuple, component: int) -> tuple:
    """A key's (Maslov, A_component) pair and the remaining Alexander gradings, for slicing."""
    maslov_grading, *alexander = key
    return (maslov_grading, alexander[component]), tuple(alexander[:component] + alexander[component + 1:])


def _rejoin(maslov_grading, alexander_component, rest: tuple, component: int) -> tuple:
    alexander = list(rest)
    alexander.insert(component, alexander_component)
    return (maslov_grading, *alexander)


def _divide_by_one_v(poincare: dict, component: int) -> dict:
    """Divide ``poincare`` by one factor ``1 + q^-1 t_component^-1``, slice by slice in the other
    components, reusing the collapsed single-variable division on each (Maslov, A_component) plane."""
    planes: dict = defaultdict(dict)
    for key, value in poincare.items():
        pair, rest = _slice_dimension(key, component)
        planes[rest][pair] = value
    out: dict = {}
    for rest, plane in planes.items():
        for (maslov_grading, alexander_component), value in _divide_by_V_once(plane).items():
            out[_rejoin(maslov_grading, alexander_component, rest, component)] = value
    return out


def _tensor_one_v(poincare: dict, component: int) -> dict:
    out: dict = defaultdict(int)
    for key, value in poincare.items():
        out[key] += value
        lowered = list(key)
        lowered[0] -= 1
        lowered[1 + component] -= 1
        out[tuple(lowered)] += value
    return {key: value for key, value in out.items() if value}


def multigraded_hfk(grid) -> dict:
    """Link HFK-hat ``{(Maslov, A_1, ..., A_l): rank}``; the junk-factor division is checked by
    rebuilding the grid homology from it."""
    component, components = _row_components(grid)
    counts = [sum(1 for r in range(grid.n) if component[r] == i) for i in range(components)]
    grid_homology = multigraded_grid_homology(grid)
    quotient = grid_homology
    for i in range(components):
        for _ in range(counts[i] - 1):
            quotient = _divide_by_one_v(quotient, i)
    quotient = {key: value for key, value in quotient.items() if value}
    rebuilt = quotient
    for i in range(components):
        for _ in range(counts[i] - 1):
            rebuilt = _tensor_one_v(rebuilt, i)
    if any(value < 0 for value in quotient.values()) or rebuilt != grid_homology:
        raise UnvalidatedResult(
            "the grid homology did not factor as link HFK-hat (x) the per-component V factors.")
    return quotient
