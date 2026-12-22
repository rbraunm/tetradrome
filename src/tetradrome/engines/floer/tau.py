# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""tau from the Alexander filtration on grid homology."""
from __future__ import annotations

from collections import defaultdict

from ...algebra import f2_kernel, f2_rank, pack_columns
from ...errors import UnvalidatedResult
from .differential import filtered_differential
from .gradings import alexander, maslov
from ...scheduler import run_many, run_to_result
from .homology import grading_histogram, grading_histogram_many
from .scheduling import tau_graph, tau_jobs


def tau(grid, *, mem_cap_bytes: int | None = None, vram_cap_bytes: int | None = None) -> int:
    """tau of the knot ``grid`` presents."""
    histogram = grading_histogram(grid, mem_cap_bytes=mem_cap_bytes, vram_cap_bytes=vram_cap_bytes)
    graph, assemble_key = tau_graph(grid, histogram)
    return _tau_from_assembly(run_to_result(
        graph, assemble_key, mem_cap_bytes=mem_cap_bytes, vram_cap_bytes=vram_cap_bytes))


def tau_many(grids: dict, *, histograms: dict | None = None, mem_cap_bytes: int | None = None,
             vram_cap_bytes: int | None = None) -> tuple[dict, dict]:
    """``({name: tau}, {name: why it failed})`` in one run per stage."""
    histograms = dict(histograms or {})
    counted, failures = grading_histogram_many(
        {name: grid for name, grid in grids.items() if name not in histograms},
        mem_cap_bytes=mem_cap_bytes, vram_cap_bytes=vram_cap_bytes)
    histograms.update(counted)
    assembled, failed = run_many(
        {name: tau_jobs(grid, histograms[name])
         for name, grid in grids.items() if name in histograms},
        what="tau", mem_cap_bytes=mem_cap_bytes, vram_cap_bytes=vram_cap_bytes)
    failures.update(failed)
    values = {}
    for name, assembly in assembled.items():
        try:
            values[name] = _tau_from_assembly(assembly)
        except UnvalidatedResult as error:
            failures[name] = str(error)
    return values, failures


def _tau_from_assembly(assembly) -> int:
    generators, rank_d0, rank_d1, level = assembly
    h0_dim = generators - rank_d0 - rank_d1
    if h0_dim != 1:
        raise UnvalidatedResult(
            f"filtered grid homology has dim H_0 = {h0_dim}, expected 1 for a knot."
        )
    if level is None:
        raise UnvalidatedResult("no Alexander level carried the surviving class; tau undefined.")
    return level


def tau_reference(grid) -> int:
    """tau by a serial pure-Python walk."""
    by_maslov: dict = defaultdict(list)
    for state in grid.generators():
        by_maslov[maslov(grid, state)].append(state)
    c0, c_minus, c1 = by_maslov[0], by_maslov[-1], by_maslov[1]

    minus_index = {state: i for i, state in enumerate(c_minus)}
    zero_index = {state: i for i, state in enumerate(c0)}

    d0 = [
        frozenset(minus_index[y] for y in filtered_differential(grid, s) if y in minus_index)
        for s in c0
    ]
    d1 = [
        frozenset(zero_index[y] for y in filtered_differential(grid, s) if y in zero_index)
        for s in c1
    ]
    rank_d1 = f2_rank(pack_columns(d1))

    h0_dim = len(c0) - f2_rank(pack_columns(d0)) - rank_d1
    if h0_dim != 1:
        raise UnvalidatedResult(
            f"filtered grid homology has dim H_0 = {h0_dim}, expected 1 for a knot."
        )

    alexander_of = [alexander(grid, s) for s in c0]
    for level in sorted(set(alexander_of)):
        below = [k for k in range(len(c0)) if alexander_of[k] <= level]
        cycles = [
            frozenset(below[p] for p in relation)
            for relation in f2_kernel([d0[k] for k in below])
        ]
        if f2_rank(pack_columns(d1 + cycles)) > rank_d1:
            return level
    raise UnvalidatedResult("no Alexander level carried the surviving class; tau undefined.")
