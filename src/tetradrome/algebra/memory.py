# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Predicted memory and work of a reduction, from dimensions alone."""
from __future__ import annotations

import dataclasses
from collections import defaultdict
from collections.abc import Mapping

from . import gpu

_DEFAULT_GPU_MIN_BYTES = 32 * 2**20


@dataclasses.dataclass(frozen=True)
class ComplexSize:
    degrees: tuple[int, ...]
    dims: dict[int, int]                 # dim C^n
    total_generators: int
    largest_map: tuple[int, int, int]    # (degree n, cols = dim C^n, rows = dim C^{n+1})
    packed_peak_bytes: int               # full matrix + pivots, heaviest grading (uint64)


@dataclasses.dataclass(frozen=True)
class Routing:
    backend: str
    reason: str
    predicted_bytes: int
    fits_gpu: bool


def dense_block_bytes(cols: int, rows: int) -> int:
    """Bytes of a packed ``cols`` by ``rows`` block and its pivots."""
    if cols == 0 or rows == 0:
        return 0
    nwords = (rows + 63) // 64
    return (cols + min(cols, rows)) * nwords * 8


def dense_block_ops(cols: int, rows: int) -> int:
    """Word XORs to reduce a packed ``cols`` by ``rows`` block."""
    if cols == 0 or rows == 0:
        return 0
    nwords = (rows + 63) // 64
    return cols * min(cols, rows) * nwords


def grading_peak_bytes(degree_dims: Mapping[int, int]) -> int:
    """The largest packed block of a grading with dimensions ``{degree: dim}``."""
    peak = 0
    for n, cols in degree_dims.items():
        block = dense_block_bytes(cols, degree_dims.get(n + 1, 0))
        if block > peak:
            peak = block
    return peak


# What a worker holds before the matrix, measured near-empty: 6 MiB for the pure-Python tiers,
# 20 MiB once numpy and Numba are loaded. Rounded up.
_REDUCE_FORK_BASE_BYTES = {
    "reference": 10 * 2**20,
    "bitint": 10 * 2**20,
    "jit": 40 * 2**20,
    "packed-cpu": 40 * 2**20,
    "packed-gpu": 40 * 2**20,
}
_DEFAULT_REDUCE_FORK_BASE_BYTES = 40 * 2**20

# The packed tiers hold the whole matrix and its pivots; the pure-Python ones only the pivots,
# measured at 0.2 of the packed peak.
_REDUCE_WORKING_FRACTION = {
    "reference": 0.5,
    "bitint": 0.5,
    "jit": 1.0,
    "packed-cpu": 1.0,
    "packed-gpu": 1.0,
}
_DEFAULT_REDUCE_WORKING_FRACTION = 1.0


def reduce_host_bytes(packed_peak: int, backend: str) -> int:
    """RAM a reduction worker needs for a grading whose packed peak is ``packed_peak``."""
    base = _REDUCE_FORK_BASE_BYTES.get(backend, _DEFAULT_REDUCE_FORK_BASE_BYTES)
    fraction = _REDUCE_WORKING_FRACTION.get(backend, _DEFAULT_REDUCE_WORKING_FRACTION)
    return base + int(packed_peak * fraction)


def predict_size(cx) -> ComplexSize:
    """Exact size facts for a GradedComplex, including the packed reduction peak."""
    degrees = tuple(cx.degrees())
    dims = {n: cx.dim(n) for n in degrees}
    total = sum(dims.values())
    peak = 0
    largest = (0, 0, 0)
    for n in degrees:
        block = dense_block_bytes(dims[n], cx.dim(n + 1))
        if block > peak:
            peak, largest = block, (n, dims[n], cx.dim(n + 1))
    return ComplexSize(degrees, dims, total, largest, peak)


def predict_cost(cx) -> int:
    """Word XORs to reduce a complex."""
    return sum(dense_block_ops(cx.dim(n), cx.dim(n + 1)) for n in cx.degrees())


def grading_cost_ops(degree_dims: Mapping[int, int]) -> int:
    """Word XORs to reduce a grading with dimensions ``{degree: dim}``."""
    return sum(dense_block_ops(cols, degree_dims.get(n + 1, 0)) for n, cols in degree_dims.items())


def route_backend(
    cx_or_size,
    available,
    *,
    gpu_cfg: gpu.GpuConfig | None = None,
    prefer_gpu: bool = True,
    gpu_min_bytes: int = _DEFAULT_GPU_MIN_BYTES,
    ram_budget_bytes: int | None = None,
) -> Routing:
    """Choose an F2 backend for one complex."""
    size = cx_or_size if isinstance(cx_or_size, ComplexSize) else predict_size(cx_or_size)
    avail = {name: ok for name, ok, _ in available}
    if gpu_cfg is None:
        gpu_cfg = gpu.gpu_config()
    pb = size.packed_peak_bytes

    if ram_budget_bytes is not None and pb > ram_budget_bytes:
        raise MemoryError(
            f"predicted packed peak {pb} bytes exceeds RAM budget {ram_budget_bytes} -- "
            "infeasible for this backend; reduce the problem or raise the budget."
        )

    vram_bytes = (gpu_cfg.vram_budget_mib or 0) * 2**20
    fits_gpu = bool(gpu_cfg.enabled and gpu_cfg.vram_budget_mib and pb <= vram_bytes)
    worth_gpu = pb >= gpu_min_bytes

    if prefer_gpu and avail.get("packed-gpu") and fits_gpu and worth_gpu:
        return Routing("packed-gpu",
                       f"fits VRAM budget ({pb >> 20} MiB <= {gpu_cfg.vram_budget_mib} MiB) "
                       f"and above the {gpu_min_bytes >> 20} MiB GPU threshold", pb, True)

    cpu = "bitint" if avail.get("bitint") else "reference"
    if gpu_cfg.enabled and not worth_gpu:
        reason = f"below the {gpu_min_bytes >> 20} MiB GPU threshold -- CPU is faster"
    elif gpu_cfg.enabled and not fits_gpu:
        reason = f"exceeds VRAM budget ({pb >> 20} MiB > {gpu_cfg.vram_budget_mib} MiB)"
    else:
        reason = "no usable GPU tier" if cpu == "bitint" else "reference floor"
    return Routing(cpu, reason, pb, fits_gpu)


def _grading_peaks(histogram: Mapping) -> list:
    """Peak bytes per grading, from counts keyed by ``(grading, degree)``."""
    by_grading: dict = defaultdict(dict)
    for (grading, degree), count in histogram.items():
        by_grading[grading][degree] = count
    return [grading_peak_bytes(degrees) for degrees in by_grading.values()]


def dense_reduction_bytes(histogram: Mapping) -> int:
    """Peak bytes with every grading reduced at once."""
    return sum(_grading_peaks(histogram))


def max_grading_bytes(histogram: Mapping) -> int:
    """Peak bytes of the heaviest grading: the least budget that can finish."""
    return max(_grading_peaks(histogram), default=0)
