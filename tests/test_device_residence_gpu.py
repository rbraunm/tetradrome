# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm
import pytest

from tetradrome.algebra.gpu import usable_cupy
from tetradrome.scheduler import (
    ComputePath,
    Job,
    JobGraph,
    Placement,
    Scheduler,
    detect_machine,
)

pytestmark = pytest.mark.skipif(usable_cupy() is None, reason="needs cupy and a usable CUDA GPU")

_N = 1 << 20


def _gpu_path(vram_bytes):
    return ComputePath(Placement.GPU, cores=1, ram_bytes=1 << 20, vram_bytes=vram_bytes)


def make_resident_array(inputs, deps):
    import cupy as cp
    return cp.arange(_N, dtype=cp.uint64)


def sum_on_device(inputs, deps):
    (resident,) = deps.values()
    return int(resident.sum().get())


def test_real_device_resident_array_is_read_on_device():
    producer = Job(key="src", run=make_resident_array, inputs={}, paths=(_gpu_path(8 << 20),),
                   cost=1000, device_resident=True)
    consumer = Job(key="c", run=sum_on_device, inputs={}, paths=(_gpu_path(8 << 20),),
                   cost=1000, dependencies={"src"})
    report = Scheduler(detect_machine(), context_vram_reserve=0).run(JobGraph([producer, consumer]))
    assert report.failures == []
    assert report.device_count == 1
    assert "src" not in report.results
    assert report.results["c"] == _N * (_N - 1) // 2
