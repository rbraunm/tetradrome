# SPDX-License-Identifier: Apache-2.0

"""Measures what each kind of job costs on this machine: ``python -m tetradrome.calibrate``."""
from __future__ import annotations

import contextlib
import importlib
import logging
import math
import os
import statistics
import sys
import time
from collections import defaultdict

from .scheduler import (
    Calibration,
    ComputePath,
    Job,
    JobGraph,
    Placement,
    Scheduler,
    Shard,
    WorkerPool,
    calibration_store,
    detect_machine,
)
from .scheduler.executor import _start_context
from .scheduler.hostplatform import for_host

logger = logging.getLogger(__name__)

_DISPATCH_SAMPLES = 8
_HANDOVER_JOBS = 64
# Other work on the machine can only slow a pass down, so the fastest of a few is the estimate.
_PASSES = 3
# Long enough that two workers released together stay on the core together.
_SHARED_SECONDS = 0.25
_SHARED_REPEATS_MOST = 10000


def _nothing(inputs, deps):
    return None


def _engines():
    """Each engine's ``benchmark(run)``, which calls ``run(graph, key)`` for its calculations."""
    return tuple(importlib.import_module(module).benchmark
                 for module in ("tetradrome.invariants.calculations",
                                "tetradrome.engines.floer.scheduling"))


def fit(points) -> tuple:
    """``(fixed, per_unit)`` seconds of least relative error over ``(cost, seconds)`` pairs."""
    weight = [1.0 / max(seconds, 1e-9) ** 2 for _, seconds in points]
    total = sum(weight)
    cost_sum = sum(w * cost for w, (cost, _) in zip(weight, points))
    time_sum = sum(w * seconds for w, (_, seconds) in zip(weight, points))
    spread = total * sum(w * cost * cost for w, (cost, _) in zip(weight, points)) - cost_sum ** 2
    if spread > 1e-9 * cost_sum ** 2:
        per_unit = (total * sum(w * cost * seconds for w, (cost, seconds) in zip(weight, points))
                    - cost_sum * time_sum) / spread
        fixed = (time_sum - per_unit * cost_sum) / total
        if per_unit >= 0 and fixed >= 0:
            return fixed, per_unit
    return 0.0, sum(seconds for _, seconds in points) / sum(cost for cost, _ in points)


def fit_model(points) -> tuple:
    """``(fixed, per_unit, exponent)`` of least relative error over ``(cost, seconds)`` pairs.

    Chooses between the linear model ``fixed + per_unit * cost`` and a power law
    ``per_unit * cost ** exponent``. A kind that scales linearly keeps exponent 1, so its prediction
    is unchanged; a kind that speeds up or slows down with size gets the exponent that fits it best.
    """
    fixed, per_unit = fit(points)

    def relative_error(predict) -> float:
        return sum(((predict(cost) - seconds) / seconds) ** 2
                   for cost, seconds in points if seconds > 0)

    best = (fixed, per_unit, 1.0)
    best_error = relative_error(lambda cost: fixed + per_unit * cost)
    usable = [(cost, seconds) for cost, seconds in points if cost > 0 and seconds > 0]
    if len(usable) >= 2:
        count = len(usable)
        log_cost = [math.log(cost) for cost, _ in usable]
        log_seconds = [math.log(seconds) for _, seconds in usable]
        mean_x = sum(log_cost) / count
        mean_y = sum(log_seconds) / count
        spread = sum((x - mean_x) ** 2 for x in log_cost)
        if spread > 1e-12:
            exponent = sum((x - mean_x) * (y - mean_y)
                           for x, y in zip(log_cost, log_seconds)) / spread
            scale = math.exp(mean_y - exponent * mean_x)
            if exponent > 0 and scale > 0:
                power_error = relative_error(lambda cost: scale * cost ** exponent)
                if power_error < best_error:
                    best = (0.0, scale, exponent)
    return best


def _work_rates(machine, worker, pool) -> dict:
    """``(fixed, per_unit)`` seconds of every kind, from each job's fastest time."""
    fastest: dict = defaultdict(dict)
    for _ in range(_PASSES):
        graphs = iter(range(10 ** 9))

        def run(graph, key):
            which = next(graphs)
            report = Scheduler(machine, calibration=Calibration(), pool=pool,
                               **worker).run(graph)
            if report.infeasible:
                raise report.infeasible[0]
            if report.failures:
                raise RuntimeError(f"benchmark calculation failed: {report.failures[0][2]}")
            for job_key, job_seconds in report.timings.items():
                job = graph.get(job_key)
                if job.cost > 0:
                    seen = fastest[job.kind].get((which, job_key), (0.0, job_seconds))[1]
                    fastest[job.kind][(which, job_key)] = (float(job.cost), min(seen, job_seconds))
            return report.results[key]

        for benchmark in _engines():
            benchmark(run)
    return {kind: fit_model(list(points.values())) for kind, points in fastest.items()}


def _samples() -> dict:
    """The costliest benchmark job of each kind, as ``(cost, run, inputs, deps)``."""
    samples: dict = {}

    def run(graph, key):
        results: dict = {}
        while len(results) < len(graph):
            for job in graph.ready(results):
                deps = {dep: (results[dep.producer][dep.key] if isinstance(dep, Shard)
                              else results[dep])
                        for dep in job.dependencies}
                if job.cost > samples.get(job.kind, (0.0,))[0]:
                    samples[job.kind] = (job.cost, job.run, job.inputs, deps)
                results[job.key] = job.run(job.inputs, deps)
        return results[key]

    for benchmark in _engines():
        benchmark(run)
    return samples


def _repeat_main(run, inputs, deps, cpu, repeats, barrier, done):
    try:
        for_host().pin({cpu})
        barrier.wait(timeout=120)
        started = time.perf_counter()
        for _ in range(repeats):
            run(inputs, deps)
        done.put((time.perf_counter() - started) / repeats)
    except Exception as error:
        done.put(repr(error))


def _seconds_on(cpus, run, inputs, deps, repeats) -> float:
    """Mean seconds of a job when workers pinned to each of ``cpus`` run it together."""
    context = _start_context()
    barrier = context.Barrier(len(cpus))
    done = context.Queue()
    workers = [context.Process(target=_repeat_main,
                               args=(run, inputs, deps, cpu, repeats, barrier, done))
               for cpu in cpus]
    for process in workers:
        process.start()
    try:
        reported = [done.get(timeout=600) for _ in workers]
    finally:
        for process in workers:
            process.join()
    failed = [item for item in reported if isinstance(item, str)]
    if failed:
        raise RuntimeError(f"shared-core benchmark worker failed: {failed[0]}")
    return statistics.mean(reported)


def _sibling_factors(machine, rates) -> list:
    """Per kind, its time with both threads of a core running it over its time alone."""
    pair = next((sorted(core)[:2] for node in machine.nodes for core in node.physical_cores
                 if len(core) >= 2), None)
    if pair is None:
        return []
    factors = []
    for kind, (cost, run, inputs, deps) in sorted(_samples().items()):
        fixed, per_unit, exponent = rates[kind]
        predicted = fixed + per_unit * cost ** exponent
        repeats = min(max(1, math.ceil(_SHARED_SECONDS / max(predicted, 1e-9))),
                      _SHARED_REPEATS_MOST)
        alone = _seconds_on(pair[:1], run, inputs, deps, repeats)
        shared = _seconds_on(pair, run, inputs, deps, repeats)
        factors.append({"kind": kind, "factor": shared / alone})
    return factors


def _dispatch_seconds(machine, placement, worker) -> tuple:
    """``(start, dispatch)``: seconds to start a worker, and to hand a waiting one a job."""
    jobs = [Job(key=("dispatch", index), run=_nothing, inputs={},
                paths=(ComputePath(placement, cores=1, ram_bytes=1),),
                dependencies=[("dispatch", index - 1)] if index else [])
            for index in range(_DISPATCH_SAMPLES + 1)]
    report = Scheduler(machine, calibration=Calibration(), **worker).run(JobGraph(jobs))
    if report.failures or report.infeasible:
        raise RuntimeError(f"dispatch benchmark failed on {placement.value}: "
                           f"{report.failures or report.infeasible}")
    first, *later = (report.overheads[job.key] for job in jobs)
    dispatch = statistics.median(later)
    return max(first - dispatch, 0.0), dispatch


def _handover_seconds(machine, placement, worker, pool) -> float:
    """The scheduler's own CPU seconds per job over a burst of empty jobs."""
    jobs = [Job(key=("handover", index), run=_nothing, inputs={},
                paths=(ComputePath(placement, cores=1, ram_bytes=1),))
            for index in range(_HANDOVER_JOBS)]
    for _ in range(2):
        started = time.process_time()
        report = Scheduler(machine, calibration=Calibration(), pool=pool,
                           **worker).run(JobGraph(jobs))
        spent = time.process_time() - started
        if report.failures or report.infeasible:
            raise RuntimeError(f"hand-over benchmark failed on {placement.value}: "
                               f"{report.failures or report.infeasible}")
    return spent / len(jobs)


def measure(machine) -> dict:
    """Run the benchmark on ``machine`` and return its figures, in the stored form."""
    ram_baseline, context_vram = Scheduler(machine).worker_overhead()
    worker = {"worker_ram_baseline": ram_baseline, "context_vram_reserve": context_vram}
    placements = (Placement.CPU_PINNED, Placement.CPU_UNPINNED)
    # The dispatch measurement makes its own pool, since it times a worker's start.
    pool = WorkerPool()
    try:
        rates = _work_rates(machine, worker, pool)
        handover = {placement: _handover_seconds(machine, placement, worker, pool)
                    for placement in placements}
    finally:
        pool.close()
    dispatch = {placement: _dispatch_seconds(machine, placement, worker)
                for placement in placements}
    return {
        "rates": [{"kind": kind, "device": "cpu", "seconds_fixed": rates[kind][0],
                   "seconds_per_unit": rates[kind][1], "seconds_exponent": rates[kind][2]}
                  for kind in sorted(rates)],
        "sibling": _sibling_factors(machine, rates),
        "overheads": [{"placement": placement.name, "seconds": seconds,
                       "scheduler_seconds": handover[placement]}
                      for placement, (_, seconds) in dispatch.items()],
        "worker": {"ram_baseline": ram_baseline, "context_vram": context_vram,
                   "start_seconds": dispatch[Placement.CPU_PINNED][0]},
    }


# Above this one-minute load average per core, other work is already using the cores the benchmark
# wants, so its figures (especially the shared-core sibling factors) come out skewed.
_BUSY_LOAD_PER_CORE = 0.5


def _load_per_core(machine) -> float | None:
    """The one-minute load average divided by the cores, or None where it cannot be read."""
    try:
        one_minute = os.getloadavg()[0]
    except (OSError, AttributeError):  # getloadavg is POSIX-only
        return None
    cores = sum(len(node.cores) for node in machine.nodes)
    return one_minute / cores if cores else None


@contextlib.contextmanager
def _measuring_lock(directory):
    """Hold an exclusive lock while measuring, so two processes that both find no figures do not
    both run the benchmark and slow each other; the waiter reads the first one's result instead.

    POSIX only: the race is on the Linux compute host, where parallel runs share a store. Closing
    the descriptor drops the lock, so the OS releases it even if the holder dies -- it never goes
    stale. Elsewhere this is a no-op.
    """
    if os.name != "posix":
        yield
        return
    import fcntl

    directory.mkdir(parents=True, exist_ok=True)
    handle = os.open(str(directory / "calibration.lock"), os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        os.close(handle)


def ensure(calibration: Calibration, machine) -> dict:
    """Give ``calibration`` this machine's figures, measuring them first if none are current."""
    directory = calibration_store.store_directory()
    figures, why_not = calibration_store.read(machine, directory)
    if figures is None:
        with _measuring_lock(directory):
            # Another process may have measured while this one waited for the lock.
            figures, why_not = calibration_store.read(machine, directory)
            if figures is None:
                logger.warning("Measuring how fast this machine runs each kind of job, because "
                               "%s. This is done once and kept; `python -m tetradrome.calibrate` "
                               "repeats it.", why_not)
                load = _load_per_core(machine)
                if load is not None and load > _BUSY_LOAD_PER_CORE:
                    logger.warning("the machine is under load (one-minute average %.2f per core); "
                                   "these figures may be skewed. Re-run "
                                   "`python -m tetradrome.calibrate` when it is idle.", load)
                started = time.perf_counter()
                figures = measure(machine)
                path = calibration_store.write(machine, directory, figures)
                logger.warning("Measured in %.0f s; figures kept in %s",
                               time.perf_counter() - started, path)
                logger.info("%s", describe(figures))
    calibration.fix(figures)
    return figures


def describe(figures: dict) -> str:
    calibration = Calibration()
    calibration.fix(figures)
    factor = {entry["kind"]: entry["factor"] for entry in figures["sibling"]}
    lines = []
    for entry in figures["rates"]:
        line = (f"  {entry['kind']:<36} {entry['seconds_fixed'] * 1000:.2f} ms + "
                f"{entry['seconds_per_unit']:.3g} s per unit on {entry['device']}")
        if entry["kind"] in factor:
            use = "used" if calibration.shares(entry["kind"]) else "not used"
            line += f"; x{factor[entry['kind']]:.2f} sharing a core, second thread {use}"
        lines.append(line)
    lines += [f"  dispatch to {entry['placement']:<24} {entry['seconds'] * 1000:.1f} ms, of which "
              f"the scheduler's own {entry['scheduler_seconds'] * 1000:.2f} ms"
              for entry in figures["overheads"]]
    lines.append(f"  starting a worker                    "
                 f"{figures['worker']['start_seconds'] * 1000:.1f} ms")
    worker = figures["worker"]
    lines.append(f"  fresh worker RAM baseline            {worker['ram_baseline']} bytes")
    lines.append(f"  GPU context VRAM                     {worker['context_vram']} bytes")
    return "\n".join(lines)


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    machine = detect_machine()
    print(machine.describe())
    started = time.perf_counter()
    figures = measure(machine)
    path = calibration_store.write(machine, calibration_store.store_directory(), figures)
    print(f"measured in {time.perf_counter() - started:.0f} s; kept in {path}")
    print(describe(figures))
    return 0


if __name__ == "__main__":
    # Jobs name their functions by module, and a worker cannot import "__main__".
    from tetradrome.calibrate import main as _main
    sys.exit(_main())
