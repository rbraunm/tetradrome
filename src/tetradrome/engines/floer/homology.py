# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""HFK-hat and the genus from grid homology."""
from __future__ import annotations

from collections import defaultdict

from ...errors import UnvalidatedResult
from ...scheduler import run_many, run_to_result
from .scheduling import (
    histogram_graph,
    histogram_jobs,
    reduction_graph,
    whole_knot_graph,
    whole_knot_jobs,
)


def reduce_complexes(complexes: dict, *, backend: str = "bitint",
                     mem_cap_bytes: int | None = None, vram_cap_bytes: int | None = None) -> dict:
    """``{(Maslov, Alexander): dimension}`` of ``{A: GradedComplex}``."""
    graph, assemble_key = reduction_graph(complexes, backend=backend)
    return run_to_result(graph, assemble_key,
                          mem_cap_bytes=mem_cap_bytes, vram_cap_bytes=vram_cap_bytes)


def grading_histogram(grid, *, mem_cap_bytes: int | None = None,
                      vram_cap_bytes: int | None = None) -> dict:
    """Generators per (Alexander, minus Maslov)."""
    graph, merge_key = histogram_graph(grid)
    return run_to_result(graph, merge_key,
                          mem_cap_bytes=mem_cap_bytes, vram_cap_bytes=vram_cap_bytes)


def grid_poincare(grid, *, backend: str = "bitint",
                  mem_cap_bytes: int | None = None, vram_cap_bytes: int | None = None) -> dict:
    """Grid homology as ``{(Maslov, Alexander): dimension}``."""
    histogram = grading_histogram(grid, mem_cap_bytes=mem_cap_bytes, vram_cap_bytes=vram_cap_bytes)
    graph, assemble_key = whole_knot_graph(grid, histogram, backend=backend)
    return run_to_result(graph, assemble_key,
                          mem_cap_bytes=mem_cap_bytes, vram_cap_bytes=vram_cap_bytes)


def _divide_by_V_once(p: dict) -> dict:
    """Divide by 1 + q^-1 t^-1, from the top corner down."""
    if not p:
        return {}
    maslov_range = range(min(m for m, _ in p), max(m for m, _ in p) + 1)
    low_a, high_a = min(a for _, a in p), max(a for _, a in p)
    # Alexander gradings step by one but can be half-integers for an even-component link.
    alex_range = [low_a + step for step in range(int(high_a - low_a) + 1)]
    quotient: dict = {}
    cells = [(m, a) for m in maslov_range for a in alex_range]
    for cell in sorted(cells, key=lambda c: c[0] + c[1], reverse=True):
        value = p.get(cell, 0) - quotient.get((cell[0] + 1, cell[1] + 1), 0)
        if value:
            quotient[cell] = value
    return quotient


def _tensor_V(h: dict, power: int) -> dict:
    p = dict(h)
    for _ in range(power):
        nxt: dict = defaultdict(int)
        for (m, a), c in p.items():
            nxt[(m, a)] += c
            nxt[(m - 1, a - 1)] += c
        p = {key: value for key, value in nxt.items() if value}
    return p


def hfk_hat(grid, *, backend: str = "bitint",
            mem_cap_bytes: int | None = None, vram_cap_bytes: int | None = None) -> dict:
    """HFK-hat as ``{(Maslov, Alexander): rank}``; the division is checked by rebuilding."""
    return _hfk_from_poincare(grid, grid_poincare(
        grid, backend=backend, mem_cap_bytes=mem_cap_bytes, vram_cap_bytes=vram_cap_bytes))


def _hfk_from_poincare(grid, grid_homology: dict) -> dict:
    # The fully blocked grid homology is HFK-hat tensor V^{n-l} (one V per extra basepoint, l the
    # number of link components; n-1 for a knot). Dividing the V factors out recovers HFK-hat.
    power = grid.n - grid.components
    quotient = grid_homology
    for _ in range(power):
        quotient = _divide_by_V_once(quotient)
    quotient = {key: value for key, value in quotient.items() if value}
    if any(value < 0 for value in quotient.values()) or _tensor_V(quotient, power) != grid_homology:
        raise UnvalidatedResult(
            "grid homology did not factor as HFK-hat (x) V^{n-l}; the V-factor division failed."
        )
    return quotient


def grading_histogram_many(grids: dict, *, mem_cap_bytes: int | None = None,
                           vram_cap_bytes: int | None = None) -> tuple[dict, dict]:
    """``({name: histogram}, {name: why it failed})`` in one run."""
    return run_many({name: histogram_jobs(grid) for name, grid in grids.items()},
                    what="grading histogram",
                    mem_cap_bytes=mem_cap_bytes, vram_cap_bytes=vram_cap_bytes)


def hfk_hat_many(grids: dict, *, backend: str = "bitint", histograms: dict | None = None,
                 mem_cap_bytes: int | None = None,
                 vram_cap_bytes: int | None = None) -> tuple[dict, dict]:
    """``({name: ranks}, {name: why it failed})`` in one run per stage."""
    histograms = dict(histograms or {})
    counted, failures = grading_histogram_many(
        {name: grid for name, grid in grids.items() if name not in histograms},
        mem_cap_bytes=mem_cap_bytes, vram_cap_bytes=vram_cap_bytes)
    histograms.update(counted)
    poincare, failed = run_many(
        {name: whole_knot_jobs(grid, histograms[name], backend=backend)
         for name, grid in grids.items() if name in histograms},
        what="grid homology", mem_cap_bytes=mem_cap_bytes, vram_cap_bytes=vram_cap_bytes)
    failures.update(failed)
    ranks = {}
    for name, grid_homology in poincare.items():
        try:
            ranks[name] = _hfk_from_poincare(grids[name], grid_homology)
        except UnvalidatedResult as error:
            failures[name] = str(error)
    return ranks, failures
