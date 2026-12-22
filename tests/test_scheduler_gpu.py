# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

import pytest
from collections import defaultdict

from tetradrome.algebra import available_f2_backends, f2_homology
from tetradrome.algebra.gpu import usable_cupy
from tetradrome.engines.floer.generation import grid_complexes
from tetradrome.engines.floer.grid import staircase_grid
from tetradrome.engines.floer.scheduling import reduction_graph
from tetradrome.scheduler import Placement, Scheduler, detect_machine

pytestmark = pytest.mark.skipif(not usable_cupy(), reason="no usable CUDA device / cupy")


def _packed_gpu_available() -> bool:
    return any(name == "packed-gpu" and ok for name, ok, _note in available_f2_backends())


def _assembled_oracle(complexes):
    poincare = defaultdict(int)
    for alexander, cx in complexes.items():
        for degree, dimension in f2_homology(cx, "bitint").items():
            poincare[(-degree, alexander)] += dimension
    return {key: value for key, value in poincare.items() if value}


def test_gpu_warm_path_matches_oracle():
    # Every reduction in the one warm worker: safe on a desktop GPU.
    assert _packed_gpu_available(), "cupy is usable but packed-gpu is not listed as a backend"
    complexes = grid_complexes(staircase_grid(7))
    graph, assemble_key = reduction_graph(complexes, backend="auto")
    report = Scheduler(detect_machine(), vram_fraction=1.0).run(graph)
    assert not report.failures, report.failures
    assert report.results[assemble_key] == _assembled_oracle(complexes)
    assert report.calibration.rate(Placement.GPU) is not None


def test_gpu_fresh_path_matches_oracle():
    # Two reductions only: a full grid of fresh contexts hangs a desktop.
    assert _packed_gpu_available(), "cupy is usable but packed-gpu is not listed as a backend"
    complexes = grid_complexes(staircase_grid(7))
    pair = dict(list(complexes.items())[:2])
    graph, assemble_key = reduction_graph(pair, backend="auto")
    report = Scheduler(detect_machine(), vram_fraction=0.0).run(graph)
    assert not report.failures, report.failures
    assert report.results[assemble_key] == _assembled_oracle(pair)
