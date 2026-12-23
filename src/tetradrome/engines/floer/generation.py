# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Builds the F2 complex of each Alexander grading from a grid."""
from __future__ import annotations

import math
from collections import defaultdict, namedtuple

from ...algebra import GradedComplex
from ...errors import BackendUnavailable
from .differential import differential
from .differential_jit import (
    HAVE_NUMPY,
    differential_block,
    filtered_differential_block,
    target_ranks_block,
    unrank_block,
)
from .gradings import alexander, maslov, real_alexander
from .gradings_jit import maslov_alexander_block
from .grid import GridDiagram

# Columns indexed by offset in the slice; generator ``start + offset``.
_GenerationSlice = namedtuple("_GenerationSlice", "start maslov alexander targetRanks counts")


# Maslov 0 and 1 carry ranks and filtered targets, Maslov 0 its Alexander gradings too, and Maslov -1
# only the ranks that index the rows Maslov 0 maps into.
_TauSlice = namedtuple(
    "_TauSlice",
    "start minusRanks zeroRanks zeroAlexander zeroTargets zeroCounts oneRanks oneTargets oneCounts")


def _unrank(index: int, n: int) -> tuple:
    """The lexicographically index-th permutation of range(n) (factorial number system)."""
    available = list(range(n))
    perm = []
    for place in range(n - 1, -1, -1):
        factorial = math.factorial(place)
        choice, index = divmod(index, factorial)
        perm.append(available.pop(choice))
    return tuple(perm)


def _rank(perm) -> int:
    """The lexicographic rank of a permutation: a generator's name."""
    n = len(perm)
    available = list(range(n))
    index = 0
    for position in range(n):
        choice = available.index(perm[position])
        index += choice * math.factorial(n - 1 - position)
        available.pop(choice)
    return index


def grid_complexes(grid) -> dict:
    """``{A: GradedComplex}``, graded by minus Maslov: the serial reference."""
    by_alexander: dict = defaultdict(list)
    for state in grid.generators():
        by_alexander[alexander(grid, state)].append(state)

    complexes: dict = {}
    for a_grading, group in by_alexander.items():
        degree = {state: -maslov(grid, state) for state in group}
        position: dict = {}
        dims: dict = defaultdict(int)
        for state in group:
            position[state] = dims[degree[state]]
            dims[degree[state]] += 1
        columns = {d: [None] * dims[d] for d in dims}
        for state in group:
            d = degree[state]
            columns[d][position[state]] = frozenset(
                position[y] for y in differential(grid, state) if degree.get(y) == d + 1
            )
        complexes[a_grading] = GradedComplex(dict(dims), columns)
    return complexes


def _generate_slice(args):
    """One lexicographic slice of the generators, their gradings and targets."""
    o_markers, x_markers, start, stop = args
    if not HAVE_NUMPY:
        raise BackendUnavailable(
            "the scheduled generation path requires numpy (pip install the 'jit' or 'accel' "
            "extra); for a pure-Python complex without numpy use grid_complexes."
        )
    import numpy as np

    grid = GridDiagram(o_markers, x_markers)
    if start >= stop:
        empty = np.empty(0, dtype=np.int64)
        return _GenerationSlice(start, empty, empty, np.empty((0, 0), dtype=np.int64), empty)
    states = unrank_block(start, stop, grid.n)
    # The grading array is twice the Alexander grading; _slice_run groups against 2 * grading.
    maslov_values, twice_alexander = maslov_alexander_block(states, grid.O, grid.X)
    out_pairs, out_counts = differential_block(states, grid.O, grid.X)
    target_ranks = target_ranks_block(states, out_pairs, out_counts)
    return _GenerationSlice(start, maslov_values, twice_alexander, target_ranks, out_counts)


def _tau_slice(args):
    """One slice of what tau needs."""
    o_markers, x_markers, start, stop = args
    if not HAVE_NUMPY:
        raise BackendUnavailable(
            "the scheduled tau path requires numpy (pip install the 'jit' or 'accel' extra); for "
            "a pure-Python tau without numpy use tau_reference."
        )
    import numpy as np

    grid = GridDiagram(o_markers, x_markers)
    states = unrank_block(start, stop, grid.n)
    maslov_values, twice_alexander = maslov_alexander_block(states, grid.O, grid.X)
    # tau is the Alexander level that carries the surviving class, so levels are the real grading;
    # tau applies to knots only, whose grading is integral, so halving the doubled value is exact.
    alexander_values = twice_alexander // 2
    ranks = np.arange(start, stop, dtype=np.int64)

    def columns(degree):
        chosen = np.nonzero(maslov_values == degree)[0]
        block = states[chosen]
        pairs, counts = filtered_differential_block(block, grid.O)
        targets = target_ranks_block(block, pairs, counts)
        valid = np.arange(targets.shape[1]) < counts[:, None]
        return chosen, targets[valid], counts

    zero, zero_targets, zero_counts = columns(0)
    one, one_targets, one_counts = columns(1)
    return _TauSlice(start, ranks[maslov_values == -1],
                     ranks[zero], alexander_values[zero], zero_targets, zero_counts,
                     ranks[one], one_targets, one_counts)


def _grading_slice(args):
    """Generators per (Alexander, minus Maslov) in a slice, in pure Python."""
    o_markers, x_markers, start, stop = args
    grid = GridDiagram(o_markers, x_markers)
    hist: dict = defaultdict(int)
    for k in range(start, stop):
        state = _unrank(k, grid.n)
        hist[(alexander(grid, state), -maslov(grid, state))] += 1
    return dict(hist)


def _histogram_slice(args):
    """Generators per (Alexander, minus Maslov) in a slice."""
    o_markers, x_markers, start, stop = args
    if not HAVE_NUMPY:
        raise BackendUnavailable(
            "the scheduled grading histogram requires numpy (pip install the 'jit' or 'accel' "
            "extra); for a pure-Python count without numpy use grading_histogram_reference."
        )
    import numpy as np

    if start >= stop:
        return {}
    grid = GridDiagram(o_markers, x_markers)
    states = unrank_block(start, stop, grid.n)
    maslov_values, twice_alexander = maslov_alexander_block(states, grid.O, grid.X)
    gradings, counts = np.unique(
        np.stack((twice_alexander, -maslov_values), axis=1), axis=0, return_counts=True)
    return {(real_alexander(int(twice)), int(degree)): int(count)
            for (twice, degree), count in zip(gradings, counts)}


def grading_histogram_reference(grid) -> dict:
    """Generators per (Alexander, minus Maslov): the serial reference."""
    return _grading_slice((grid.O, grid.X, 0, math.factorial(grid.n)))
