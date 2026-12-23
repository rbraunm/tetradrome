# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""A knot's grid calculations as scheduler jobs."""
from __future__ import annotations

import math
from array import array
from collections import defaultdict

from ...algebra import (
    GradedComplex,
    available_f2_backends,
    best_available_backend,
    dense_block_bytes,
    dense_block_ops,
    f2_homology,
    f2_kernel_escape,
    f2_rank,
    predict_cost,
    predict_size,
    rank_backend,
    reduce_host_bytes,
)
from ...algebra.reduce_f2_sparse import HAVE_SPARSE, f2_kernel_escape_sparse, f2_rank_sparse
from ...errors import TetradromeError
from ...scheduler import ComputePath, Job, JobGraph, Placement, Shard
from .generation import _generate_slice, _histogram_slice, _tau_slice
from .grid import GridDiagram

_REDUCE = "reduce"
_ASSEMBLE = "assemble"
_SLICE = "gen_slice"
_MERGE = "gen_merge"
_COLLECT = "gen_collect"
_RANK = "rank"
_HISTOGRAM_SLICE = "hist_slice"
_HISTOGRAM_MERGE = "hist_merge"
_TAU_SLICE = "tau_slice"
_TAU_MERGE = "tau_merge"
_TAU_RANK = "tau_rank"
_TAU_LEVELS = "tau_levels"
_TAU_ASSEMBLE = "tau_assemble"

# Bytes per record, measured; the scheduler warns when a job exceeds its price.
_SLICE_STATES = 32768
_GEN_RECORD_BASE = 256
_GEN_RECORD_PER_N = 128
# Interpreter pages a worker dirties, measured on a loaded machine at up to 76 MB private against a
# 9 MB working set.
_FORK_BASE_BYTES = 80 * 2**20
# A histogram slice builds no differential, so it takes far more states than a generation slice.
_HISTOGRAM_SLICE_STATES = 65536
_HISTOGRAM_STATE_BASE = 64
_HISTOGRAM_STATE_PER_N = 8
# A tau slice builds the differential for Maslov 0 and 1 only.
_TAU_SLICE_STATES = 16384
# Bytes per column of the set-based reducer, measured at just over 1 KiB; the compiled one holds less.
_TAU_COLUMN_BYTES = 1152


# At least this many slices, to spread over the CPUs, and no slice so small that handing it to a worker
# costs more than a tenth of running it.
_SLICES_LEAST = 64
_SLICE_STATES_LEAST = 1024


def _slice_size(total: int, most: int) -> int:
    return max(_SLICE_STATES_LEAST, min(most, total // _SLICES_LEAST))


def _worker_or_inline(working_bytes: int) -> tuple:
    """Worker first, so that a job with nothing measured goes to one."""
    return (ComputePath(Placement.CPU_PINNED, cores=1, ram_bytes=_FORK_BASE_BYTES + working_bytes),
            ComputePath(Placement.INLINE, cores=1, ram_bytes=working_bytes))


def _reduce_run(inputs, deps):
    return f2_homology(inputs["complex"], inputs["backend"])


def _assemble_run(inputs, deps):
    poincare: dict = defaultdict(int)
    for key, homology in deps.items():
        alexander = key[1]
        for degree, dimension in homology.items():
            poincare[(-degree, alexander)] += dimension
    return {key: value for key, value in poincare.items() if value}


def _reduction_paths(peak: int, backend: str) -> tuple:
    # `peak` prices the packed matrix; the reducer that runs may hold less. The GPU's dense matrix is a
    # byte per bit.
    if backend == "packed-gpu":
        return (ComputePath(Placement.GPU, cores=1,
                            ram_bytes=reduce_host_bytes(peak, "packed-gpu"),
                            vram_bytes=max(peak, 1)),)
    if backend != "auto":
        return (ComputePath(Placement.CPU_PINNED, cores=1,
                            ram_bytes=reduce_host_bytes(peak, backend)),
                ComputePath(Placement.INLINE, cores=1,
                            ram_bytes=reduce_host_bytes(peak, backend)))
    available = {name: ok for name, ok, _ in available_f2_backends()}
    paths = []
    if available.get("packed-gpu"):
        paths.append(ComputePath(Placement.GPU, cores=1,
                                 ram_bytes=reduce_host_bytes(peak, "packed-gpu"),
                                 vram_bytes=max(peak, 1)))
    paths.append(ComputePath(Placement.CPU_PINNED, cores=1,
                             ram_bytes=reduce_host_bytes(peak, "bitint")))
    return tuple(paths)


def reduction_jobs(complexes: dict, *, backend: str) -> tuple:
    """One reduction per grading and their assembly, as ``(jobs, assemble_key)``."""
    jobs = []
    reduce_keys = []
    for alexander, cx in complexes.items():
        key = (_REDUCE, alexander)
        jobs.append(Job(
            key=key, run=_reduce_run, kind=f"f2.reduce.{backend}",
            inputs={"complex": cx, "backend": backend},
            paths=_reduction_paths(predict_size(cx).packed_peak_bytes, backend),
            cost=predict_cost(cx),
        ))
        reduce_keys.append(key)
    assemble_key = (_ASSEMBLE,)
    jobs.append(Job(
        key=assemble_key, run=_assemble_run, inputs={},
        paths=(ComputePath(Placement.INLINE, cores=1, ram_bytes=0),),
        dependencies=reduce_keys,
    ))
    return jobs, assemble_key


def reduction_graph(complexes: dict, *, backend: str):
    jobs, assemble_key = reduction_jobs(complexes, backend=backend)
    return JobGraph(jobs), assemble_key


def _slice_run(inputs, deps):
    """Per Alexander grading, a slice's ``(ranks, maslov, counts, targets)`` in rank order."""
    import numpy as np

    o_markers, x_markers, start, stop, gradings = inputs
    generated = _generate_slice((o_markers, x_markers, start, stop))
    ranks = generated.start + np.arange(generated.maslov.shape[0], dtype=np.int64)
    valid = np.arange(generated.targetRanks.shape[1]) < generated.counts[:, None]
    parts = {}
    for alexander in gradings:
        # generated.alexander is twice the grading; 2 * alexander is its integer match, half or not.
        members = generated.alexander == int(2 * alexander)
        parts[alexander] = (ranks[members], generated.maslov[members], generated.counts[members],
                            generated.targetRanks[members][valid[members]])
    return parts


def _index_array(values):
    # One memcpy into GradedComplex's 4-byte CSC typecode (its width is asserted at import there).
    import numpy as np

    buffer = array("i")
    buffer.frombytes(np.ascontiguousarray(values, dtype=np.int32).tobytes())
    return buffer


def _grading_merge_run(inputs, deps):
    """One grading's boundary maps, ``{degree: (indices, indptr)}``, from its share of slices."""
    import numpy as np

    parts = sorted((part for part in deps.values() if part[0].shape[0]),
                   key=lambda part: int(part[0][0]))
    ranks, maslov, counts, targets = (
        np.concatenate([part[index] for part in parts]) if parts else np.empty(0, dtype=np.int64)
        for index in range(4))
    degree = -maslov
    source_degree = np.repeat(degree, counts)
    maps = {}
    for d in inputs["degrees"]:
        in_degree = degree == d
        rows = ranks[degree == d + 1]                        # ascending: a target's row is its index
        if (int(in_degree.sum()), rows.shape[0]) != (inputs["dims"][d], inputs["dims"][d + 1]):
            raise TetradromeError(
                f"generated {int(in_degree.sum())} and {rows.shape[0]} generators in degrees {d} "
                f"and {d + 1}; the grading histogram counted {inputs['dims'][d]} and "
                f"{inputs['dims'][d + 1]}")
        entries = targets[source_degree == d]
        positions = np.searchsorted(rows, entries)
        found = positions < rows.shape[0]
        found[found] = rows[positions[found]] == entries[found]
        if not found.all():
            raise TetradromeError(
                f"{int((~found).sum())} differential target(s) out of degree {d} are not "
                f"generators of degree {d + 1} in the same Alexander grading")
        column_counts = counts[in_degree]
        column_of = np.repeat(np.arange(column_counts.shape[0]), column_counts)
        positions = positions[np.lexsort((positions, column_of))]
        indptr = np.empty(column_counts.shape[0] + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(column_counts, out=indptr[1:])
        maps[d] = (_index_array(positions), _index_array(indptr))
    return maps


def _collect_run(inputs, deps):
    # A map with no entries is left out, as GradedComplex stores it.
    by_grading: dict = defaultdict(dict)
    for shard, (indices, indptr) in deps.items():
        if len(indices):
            by_grading[shard.producer[1]][shard.key] = (indices, indptr)
    return {alexander: GradedComplex.from_csc(dims, by_grading[alexander])
            for alexander, dims in inputs["dims"].items()}


def _grouped_rank_run(inputs, deps):
    """One grading's boundary-map ranks, ``{degree: rank}``, reduced together in a single job."""
    backend = best_available_backend() if inputs["backend"] == "auto" else inputs["backend"]
    compute_rank = rank_backend(backend)
    rows = inputs["rows"]   # {degree: number of rows in that boundary map}
    boundary = {shard.key: value for shard, value in deps.items()}
    return {degree: compute_rank(boundary[degree], rows[degree]) for degree in rows}


def _rank_assemble_run(inputs, deps):
    """``{(Maslov, Alexander): dimension}`` from the maps' ranks and the chain dimensions."""
    rank = {}
    for key, per_degree in deps.items():
        alexander = key[1]
        for degree, value in per_degree.items():
            rank[(alexander, degree)] = value
    poincare = {}
    for (alexander, degree), dimension in inputs["dims"].items():
        betti = (dimension - rank.get((alexander, degree), 0)
                 - rank.get((alexander, degree - 1), 0))
        if betti < 0:
            raise RuntimeError(f"negative Betti number at Alexander grading {alexander}, degree "
                               f"{degree}: the boundary maps are not a complex.")
        if betti:
            poincare[(-degree, alexander)] = betti
    return poincare


def _record_bytes(n: int) -> int:
    return _GEN_RECORD_BASE + _GEN_RECORD_PER_N * n


def _histogram_slice_run(inputs, deps):
    return _histogram_slice(inputs)


def _histogram_merge_run(inputs, deps):
    histogram: dict = defaultdict(int)
    for counts in deps.values():
        for grading, count in counts.items():
            histogram[grading] += count
    return dict(histogram)


def histogram_graph(grid, *, slice_states: int | None = None):
    jobs, merge_key = histogram_jobs(grid, slice_states=slice_states)
    return JobGraph(jobs), merge_key


def histogram_jobs(grid, *, slice_states: int | None = None) -> tuple:
    """Jobs counting generators per grading, and the merge's key."""
    total = math.factorial(grid.n)
    slice_states = slice_states or _slice_size(total, _HISTOGRAM_SLICE_STATES)
    slice_count = max(1, math.ceil(total / slice_states))
    state_bytes = _HISTOGRAM_STATE_BASE + _HISTOGRAM_STATE_PER_N * grid.n
    jobs = []
    slice_keys = []
    for w in range(slice_count):
        start = total * w // slice_count
        stop = total * (w + 1) // slice_count
        key = (_HISTOGRAM_SLICE, w)
        jobs.append(Job(
            key=key, run=_histogram_slice_run, kind="floer.histogram_slice",
            inputs=(grid.O, grid.X, start, stop),
            paths=_worker_or_inline((stop - start) * state_bytes),
            cost=float(stop - start),
        ))
        slice_keys.append(key)
    merge_key = (_HISTOGRAM_MERGE,)
    jobs.append(Job(
        key=merge_key, run=_histogram_merge_run, inputs={},
        paths=(ComputePath(Placement.INLINE, cores=1, ram_bytes=0),),
        dependencies=slice_keys,
    ))
    return jobs, merge_key


def _dims_by_grading(histogram: dict) -> dict:
    by_grading: dict = defaultdict(dict)
    for (alexander, degree), count in histogram.items():
        by_grading[alexander][degree] = count
    return dict(by_grading)


def generation_jobs(grid, histogram: dict, *, slice_states: int | None = None) -> tuple:
    """``(jobs, {alexander: (merge_key, degrees)})``: slices, and a merge per grading."""
    by_grading = _dims_by_grading(histogram)
    degrees_of = {alexander: tuple(d for d in sorted(dims) if dims.get(d + 1))
                  for alexander, dims in by_grading.items()}
    gradings = tuple(sorted(alexander for alexander, degrees in degrees_of.items() if degrees))
    total = math.factorial(grid.n)
    slice_states = slice_states or _slice_size(total, _SLICE_STATES)
    slice_count = max(1, math.ceil(total / slice_states))
    record = _record_bytes(grid.n)
    jobs = []
    slice_keys = []
    for w in range(slice_count):
        start = total * w // slice_count
        stop = total * (w + 1) // slice_count
        key = (_SLICE, w)
        jobs.append(Job(
            key=key, run=_slice_run, kind="floer.generation_slice",
            inputs=(grid.O, grid.X, start, stop, gradings),
            paths=_worker_or_inline((stop - start) * record),
            cost=float(stop - start), shards=frozenset(gradings),
        ))
        slice_keys.append(key)
    maps = {}
    for alexander in gradings:
        dims = by_grading[alexander]
        members = sum(dims.values())
        merge_key = (_MERGE, alexander)
        jobs.append(Job(
            key=merge_key, run=_grading_merge_run, kind="floer.generation_merge",
            inputs={"degrees": degrees_of[alexander], "dims": dims},
            # Every slice's records and the maps built from them are held at once.
            paths=_worker_or_inline(2 * members * record),
            dependencies={Shard(key, alexander) for key in slice_keys},
            cost=float(members), shards=frozenset(degrees_of[alexander]),
        ))
        maps[alexander] = (merge_key, degrees_of[alexander])
    return jobs, maps


def generation_graph(grid, histogram: dict, *, slice_states: int | None = None):
    """A graph whose result equals ``grid_complexes(grid)``."""
    jobs, maps = generation_jobs(grid, histogram, slice_states=slice_states)
    collect_key = (_COLLECT,)
    jobs.append(Job(
        key=collect_key, run=_collect_run, inputs={"dims": _dims_by_grading(histogram)},
        paths=(ComputePath(Placement.INLINE, cores=1, ram_bytes=0),),
        dependencies={Shard(merge_key, degree)
                      for merge_key, degrees in maps.values() for degree in degrees},
    ))
    return JobGraph(jobs), collect_key


def _tau_slice_run(inputs, deps):
    return _tau_slice(inputs)


def _tau_merge_run(inputs, deps):
    # Rows and columns by position in rank order, as in the reference's matrices.
    import numpy as np

    slices = sorted(deps.values(), key=lambda piece: piece.start)

    def joined(field):
        return np.concatenate([getattr(piece, field) for piece in slices])

    def csc(targets, counts, row_ranks, rows):
        positions = np.searchsorted(row_ranks, targets)
        inside = positions < row_ranks.shape[0]
        if not inside.all() or not np.array_equal(row_ranks[positions], targets):
            raise TetradromeError(
                f"a filtered-differential target is not a Maslov {rows} generator; the filtered "
                f"differential must lower Maslov by exactly one.")
        indptr = np.zeros(counts.shape[0] + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        return (array("i", positions.astype(np.int32).tobytes()),
                array("i", indptr.astype(np.int32).tobytes()))

    zero_ranks = joined("zeroRanks")
    return {
        "d0": csc(joined("zeroTargets"), joined("zeroCounts"), joined("minusRanks"), -1),
        "d1": csc(joined("oneTargets"), joined("oneCounts"), zero_ranks, 0),
        "alexander": array("i", joined("zeroAlexander").astype(np.int32).tobytes()),
    }


def _tau_rank_run(inputs, deps):
    (csc,) = deps.values()
    return f2_rank_sparse(csc) if HAVE_SPARSE else f2_rank(csc)


def _csc_columns(csc):
    indices, indptr = csc
    return [frozenset(indices[indptr[k]:indptr[k + 1]]) for k in range(len(indptr) - 1)]


def _tau_levels_run(inputs, deps):
    # The first level whose cycles are not all boundaries.
    merge_key = (_TAU_MERGE,)
    d0, levels, d1 = (deps[Shard(merge_key, name)] for name in ("d0", "alexander", "d1"))
    if HAVE_SPARSE:
        return f2_kernel_escape_sparse(d0, levels, d1)
    return f2_kernel_escape(_csc_columns(d0), levels, _csc_columns(d1))


def _tau_assemble_run(inputs, deps):
    level, rank_d1 = deps[(_TAU_LEVELS,)]
    return len(deps[Shard((_TAU_MERGE,), "alexander")]), deps[(_TAU_RANK,)], rank_d1, level


def tau_graph(grid, histogram: dict, *, slice_states: int | None = None):
    jobs, assemble_key = tau_jobs(grid, histogram, slice_states=slice_states)
    return JobGraph(jobs), assemble_key


def tau_jobs(grid, histogram: dict, *, slice_states: int | None = None) -> tuple:
    """The jobs for tau; the result is ``(Maslov-0 count, rank d0, rank d1, level)``."""
    total = math.factorial(grid.n)
    slice_states = slice_states or _slice_size(total, _TAU_SLICE_STATES)
    slice_count = max(1, math.ceil(total / slice_states))
    record = _record_bytes(grid.n)
    count = {maslov: sum(generators for (_, degree), generators in histogram.items()
                         if degree == -maslov) for maslov in (-1, 0, 1)}
    jobs = []
    slice_keys = []
    for w in range(slice_count):
        start = total * w // slice_count
        stop = total * (w + 1) // slice_count
        key = (_TAU_SLICE, w)
        jobs.append(Job(
            key=key, run=_tau_slice_run, kind="floer.tau_slice",
            inputs=(grid.O, grid.X, start, stop),
            paths=_worker_or_inline((stop - start) * record),
            cost=float(stop - start),
        ))
        slice_keys.append(key)

    def serial(key, run, columns, dependencies, shards=None):
        return Job(
            key=key, run=run, inputs={}, kind=f"floer.{key[0]}",
            paths=_worker_or_inline(columns * _TAU_COLUMN_BYTES),
            dependencies=dependencies, cost=float(columns), shards=shards,
        )

    merge_key = (_TAU_MERGE,)
    shard = {name: Shard(merge_key, name) for name in ("d0", "d1", "alexander")}
    columns = count[0] + count[1]
    jobs.append(Job(
        key=merge_key, run=_tau_merge_run, inputs={}, kind="floer.tau_merge",
        paths=_worker_or_inline(2 * (columns + count[-1]) * record),
        dependencies=slice_keys, cost=float(columns), shards=frozenset(shard),
    ))
    jobs.append(serial((_TAU_RANK,), _tau_rank_run, count[0], {shard["d0"]}))
    jobs.append(serial((_TAU_LEVELS,), _tau_levels_run, 2 * (2 * count[0] + count[1]),
                       {shard["d0"], shard["d1"], shard["alexander"]}))
    assemble_key = (_TAU_ASSEMBLE,)
    jobs.append(Job(
        key=assemble_key, run=_tau_assemble_run, inputs={},
        paths=(ComputePath(Placement.INLINE, cores=1, ram_bytes=0),),
        dependencies={shard["alexander"], (_TAU_RANK,), (_TAU_LEVELS,)},
    ))
    return jobs, assemble_key


# The largest that runs in seconds. A real knot: the unknot's complexes reduce far faster.
_BENCHMARK_KNOT = "6_2"


def benchmark(run) -> None:
    """The histogram, HFK-hat and tau of one grid, for ``tetradrome.calibrate``."""
    grid = GridDiagram.from_knotinfo(_BENCHMARK_KNOT)
    histogram = run(*histogram_graph(grid))
    run(*whole_knot_graph(grid, histogram))
    run(*tau_graph(grid, histogram))


def whole_knot_graph(grid, histogram: dict, *, backend: str = "bitint"):
    jobs, assemble_key = whole_knot_jobs(grid, histogram, backend=backend)
    return JobGraph(jobs), assemble_key


def whole_knot_jobs(grid, histogram: dict, *, backend: str = "bitint") -> tuple:
    """The jobs from a grid to its homology, as ``(jobs, assemble_key)``."""
    jobs, maps = generation_jobs(grid, histogram)
    by_grading = _dims_by_grading(histogram)
    rank_keys = []
    for alexander, (merge_key, degrees) in maps.items():
        dims = by_grading[alexander]
        # One job a grading reduces all its boundary maps, so the scheduler's per-job overhead is
        # paid once a grading instead of once a map; sequential reductions peak at the largest map.
        key = (_RANK, alexander)
        jobs.append(Job(
            key=key, run=_grouped_rank_run,
            inputs={"backend": backend, "rows": {degree: dims[degree + 1] for degree in degrees}},
            kind=f"f2.reduce.{backend}",
            paths=_reduction_paths(max(dense_block_bytes(dims[d], dims[d + 1]) for d in degrees),
                                   backend),
            cost=float(sum(dense_block_ops(dims[d], dims[d + 1]) for d in degrees)),
            dependencies={Shard(merge_key, degree) for degree in degrees},
        ))
        rank_keys.append(key)
    assemble_key = (_ASSEMBLE,)
    jobs.append(Job(
        key=assemble_key, run=_rank_assemble_run, inputs={"dims": dict(histogram)},
        paths=(ComputePath(Placement.INLINE, cores=1, ram_bytes=0),),
        dependencies=rank_keys,
    ))
    return jobs, assemble_key
