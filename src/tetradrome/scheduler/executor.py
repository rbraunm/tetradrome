# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Runs a JobGraph to completion, placing each job on the machine."""
from __future__ import annotations

import dataclasses
import enum
import heapq
import itertools
import logging
import multiprocessing
import os
import pickle
import queue
import shutil
import sys
import tempfile
import threading
import time
import traceback
from typing import NamedTuple

from ..errors import TetradromeError
from .graph import JobGraph
from .hostplatform import for_host
from .accelerator import detect_accelerator
from .inventory import Machine
from .job import Placement, Shard
from .ledger import Allocation, Ledger
from .placement import Outcome, job_feasibility, plan_placement
from .routing import Calibration, Execution, route_execution

logger = logging.getLogger(__name__)

_GRACE_SECONDS = 2.0
# A larger result goes to the run's store and only its location is reported.
_MESSAGE_BYTES = 64 * 1024
_STORE_PREFIX = "tetradrome-results-"
_POOLED = (Placement.CPU_PINNED, Placement.CPU_UNPINNED)

# Per process and machine, not per run: the probe costs a process start.
_OVERHEAD_PROBED: dict = {}

# Imported once by the forkserver, so workers fork with them warm; the prewarm module also binds the
# compiled kernels.
_FORKSERVER_PRELOAD = [
    "numpy",
    "tetradrome.algebra",
    "tetradrome.engines.floer.scheduling",
    "tetradrome.engines.floer.prewarm",
    "tetradrome.scheduler.executor",
]


def _start_context():
    """forkserver where the OS can fork, so workers start warm; spawn on Windows."""
    if sys.platform == "win32":
        return multiprocessing.get_context("spawn")
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(_FORKSERVER_PRELOAD)
    return context


class Held(NamedTuple):
    """A result as pickled bytes (``data``) or the file holding them (``location``)."""
    size: int
    data: bytes | None = None
    location: str | None = None
    consume: bool = False


class DeviceRef(NamedTuple):
    """A dependency that lives in the warm worker's device memory under ``key``."""
    key: object


class DeviceHandle(NamedTuple):
    """Names a result left in a warm worker's VRAM under ``key``."""
    key: object
    nbytes: int


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = ctypes.c_void_p
        query_limited_information = 0x1000
        handle = kernel32.OpenProcess(query_limited_information, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
        kernel32.CloseHandle(ctypes.c_void_p(handle))
        still_active = 259
        return code.value == still_active
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _new_store(root: str | None) -> str:
    """A fresh directory for a run's results; removes those of processes that are gone."""
    if root is None:
        root = ("/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)
                else tempfile.gettempdir())
    for name in os.listdir(root):
        owner = name[len(_STORE_PREFIX):].split("-", 1)[0]
        if name.startswith(_STORE_PREFIX) and owner.isdigit() and not _pid_alive(int(owner)):
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)
    return tempfile.mkdtemp(prefix=f"{_STORE_PREFIX}{os.getpid()}-", dir=root)


def _publish(value, store, name: str) -> Held:
    """Serialize one result, or one shard of one, where it was computed."""
    data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    if len(data) <= _MESSAGE_BYTES:
        return Held(len(data), data=data)
    location = os.path.join(store() if callable(store) else store, name)
    with open(location, "wb") as stored:
        stored.write(data)
    return Held(len(data), location=location)


def _publish_result(key, result, shards, store, token: str):
    """What a finished job posts: one Held, or for a partitioned job one per declared shard."""
    if shards is None:
        return _publish(result, store, token)
    if not isinstance(result, dict) or set(result) != set(shards):
        raise TetradromeError(
            f"partitioned job {key!r} must return exactly its declared shards {set(shards)}; got "
            f"{set(result) if isinstance(result, dict) else type(result).__name__}")
    return {shard_key: _publish(part, store, f"{token}.{index}")
            for index, (shard_key, part) in enumerate(result.items())}


def _fetch(held: Held):
    """The value behind a Held."""
    if held.data is not None:
        return pickle.loads(held.data)
    with open(held.location, "rb") as stored:
        value = pickle.load(stored)
    if held.consume:
        os.remove(held.location)
    return value


def _resolve_deps(deps):
    """A job's dependencies as values: each Held is read here, in the process that runs the job."""
    return {dep_key: (_fetch(value) if isinstance(value, Held) else value)
            for dep_key, value in deps.items()}


def _worker_main(key, run, inputs, deps, cores, gpu_index, result_queue, platform,
                 shards, store, token, tag):
    """One job in its own process. The reported time covers ``run`` alone."""
    try:
        platform.pin(cores)
        if gpu_index is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""  # a CPU worker must not take a GPU
        deps = _resolve_deps(deps)
        t0 = time.perf_counter()
        result = run(inputs, deps)
        compute_time = time.perf_counter() - t0
        posted = _publish_result(key, result, shards, store, token)
    except Exception:
        result_queue.put((tag, key, "error", traceback.format_exc(), 0.0))
        return
    result_queue.put((tag, key, "ok", posted, compute_time))


def _overhead_probe_main(result_queue, platform, accelerator, session_setup):
    """Measures what the heaviest worker holds before it does any work."""
    import importlib
    importlib.import_module("numpy")
    importlib.import_module("tetradrome.algebra")
    context_vram = 0
    try:
        if accelerator is not None and session_setup is not None:
            free_before = accelerator.free_vram_bytes()
            session_setup()  # as a GPU worker does
            free_after = accelerator.free_vram_bytes()
            context_vram = max(free_before - free_after, 0)
        ram_baseline = platform.private_bytes(os.getpid())
    except Exception:
        result_queue.put(None)
        return
    if ram_baseline is None:
        result_queue.put(None)
        return
    result_queue.put((ram_baseline, context_vram))


def _pool_worker_main(job_queue, result_queue, platform):
    """A long-lived CPU worker."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # a CPU worker must not take a GPU
    while True:
        try:
            item = job_queue.get()
        except EOFError:
            return  # the scheduler's process is gone
        if item is None:
            return
        tag, key, run, inputs, deps, cores, shards, store, token = item
        del item
        try:
            platform.pin(cores)
            deps = _resolve_deps(deps)
            t0 = time.perf_counter()
            result = run(inputs, deps)
            compute_time = time.perf_counter() - t0
            report = (key, "ok", _publish_result(key, result, shards, store, token), compute_time)
        except Exception:
            report = (key, "error", traceback.format_exc(), 0.0)
        run = inputs = deps = result = None
        result_queue.put((tag,) + report + (platform.private_bytes(os.getpid()),))
        del report


class PoolWorker:
    def __init__(self, ctx, result_queue, platform):
        self.retained = 0  # its private bytes after its last job
        self._job_queue = ctx.Queue()
        # A daemon, so that a worker kept between runs ends with the process that keeps it.
        self._proc = ctx.Process(target=_pool_worker_main, daemon=True,
                                 args=(self._job_queue, result_queue, platform))
        self._proc.start()

    @property
    def pid(self):
        return self._proc.pid

    @property
    def exitcode(self):
        return self._proc.exitcode

    def is_alive(self) -> bool:
        return self._proc.is_alive()

    def dispatch(self, tag, key, run, inputs, deps, cores, shards, store, token) -> None:
        self._job_queue.put((tag, key, run, inputs, deps, cores, shards, store, token))

    def retire(self) -> None:
        self._job_queue.put(None)

    def terminate(self) -> None:
        self._proc.terminate()

    def kill(self) -> None:
        self._proc.kill()

    def join(self, timeout=None) -> None:
        self._proc.join(timeout)


class WorkerPool:
    """The long-lived CPU workers and the queue their results come back on."""

    def __init__(self):
        self.idle: list = []  # last used last
        self.workers: list = []
        self._ctx = None
        self._platform = None
        self._results = None
        self._tags = itertools.count(1)

    def open(self, ctx, platform) -> int:
        """Ready the pool for a run and give that run's tag."""
        self._ctx, self._platform = ctx, platform
        return next(self._tags)

    def results(self):
        if self._results is None:
            self._results = self._ctx.Queue()
        return self._results

    def take(self) -> PoolWorker:
        while self.idle and not self.idle[-1].is_alive():
            self.workers.remove(self.idle.pop())  # it died while idle
        if self.idle:
            return self.idle.pop()
        worker = PoolWorker(self._ctx, self.results(), self._platform)
        self.workers.append(worker)
        return worker

    def give_back(self, worker, retained, limit: int) -> None:
        """Return a worker: kept idle, or retired when it holds more than ``limit``."""
        if retained is None or retained > limit:
            self.drop(worker)
            worker.retire()
        else:
            worker.retained = retained
            self.idle.append(worker)

    def drop(self, worker) -> None:
        if worker in self.workers:
            self.workers.remove(worker)

    def trim(self, budget: int) -> None:
        """Retire idle workers, heaviest first, until the rest hold at most ``budget``."""
        self.idle.sort(key=lambda worker: worker.retained, reverse=True)  # lightest last
        while self.idle and sum(worker.retained for worker in self.idle) > budget:
            worker = self.idle.pop(0)
            self.drop(worker)
            worker.retire()

    def close(self) -> None:
        for worker in self.workers:
            worker.retire()
        for worker in self.workers:
            worker.join(timeout=_GRACE_SECONDS)
            if worker.is_alive():
                worker.kill()
                worker.join()
        self.workers.clear()
        self.idle.clear()
        if self._results is not None:
            self._results.close()
            self._results.join_thread()
            self._results = None


def _augment_for_admission(paths, *, worker_shared, ram_baseline, context_vram, gpu_budget,
                           predicted_gpu_time, context_overhead, vram_fraction, time_multiple):
    """The job with a fresh worker's own memory added to each path's footprint."""
    fresh_ram = 0 if worker_shared else ram_baseline
    gpu_execution = None
    augmented = []
    for path in paths:
        if path.placement is Placement.GPU:
            if gpu_budget is None:
                augmented.append(path)
                continue
            gpu_execution = route_execution(
                predicted_vram=path.vram_bytes, vram_budget=gpu_budget,
                predicted_time=predicted_gpu_time, context_overhead=context_overhead,
                vram_fraction=vram_fraction, time_multiple=time_multiple)
            if gpu_execution is Execution.FRESH:
                augmented.append(dataclasses.replace(
                    path, ram_bytes=path.ram_bytes + fresh_ram,
                    vram_bytes=path.vram_bytes + context_vram))
            else:
                augmented.append(path)  # shares the standing worker
        elif path.placement is Placement.INLINE:
            augmented.append(path)
        else:
            augmented.append(dataclasses.replace(path, ram_bytes=path.ram_bytes + fresh_ram))
    return tuple(augmented), gpu_execution


def _warm_worker_main(cores, gpu_index, job_queue, result_queue, setup, between, platform):
    """A standing worker: set up a session once, then run jobs one at a time until None."""
    platform.pin(cores)
    if gpu_index is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    if setup is not None:
        setup()
    device_resident: dict = {}  # key -> buffer kept on the device
    while True:
        item = job_queue.get()
        if item is None:
            return
        if item[0] == "free":  # its last reader is done
            device_resident.pop(item[1], None)
            continue
        _, tag, key, run, inputs, deps, keep, shards, store, token = item
        try:
            deps = _resolve_deps(deps)
            deps = {dep_key: (device_resident[value.key] if isinstance(value, DeviceRef) else value)
                    for dep_key, value in deps.items()}
            t0 = time.perf_counter()
            result = run(inputs, deps)
            elapsed = time.perf_counter() - t0
            if keep:
                device_resident[key] = result
                result_queue.put((tag, key, "ok", DeviceHandle(key, result.nbytes), elapsed))
            else:
                result_queue.put((tag, key, "ok",
                                  _publish_result(key, result, shards, store, token), elapsed))
        except Exception:
            result_queue.put((tag, key, "error", traceback.format_exc(), 0.0))
        finally:
            if between is not None:
                between()


class WarmWorker:
    """A handle to one persistent serial worker, one per GPU, that holds a session across jobs."""

    def __init__(self, ctx, cores, gpu_index, result_queue, setup=None, between=None,
                 platform=None):
        self._job_queue = ctx.Queue()
        self._proc = ctx.Process(target=_warm_worker_main, args=(
            cores, gpu_index, self._job_queue, result_queue, setup, between, platform))
        self._proc.start()

    @property
    def pid(self):
        return self._proc.pid

    def dispatch(self, tag, key, run, inputs, deps, shards, store, token,
                 keep_on_device=False) -> None:
        self._job_queue.put(("job", tag, key, run, inputs, deps, keep_on_device, shards, store,
                             token))

    def free_device(self, key) -> None:
        # Queued after the last reader's job on a serial queue, so the read ends before the free.
        self._job_queue.put(("free", key))

    def alive(self) -> bool:
        return self._proc.is_alive()

    def shutdown(self) -> None:
        self._job_queue.put(None)
        self._proc.join(timeout=_GRACE_SECONDS)
        if self._proc.is_alive():
            self._proc.kill()
            self._proc.join()


class _Sampler(threading.Thread):
    """Posts each running worker's private memory to the scheduler's loop."""

    def __init__(self, snapshot, sink: queue.Queue, interval: float, stop: threading.Event,
                 platform):
        super().__init__(daemon=True)
        self._snapshot = snapshot
        self._sink = sink
        self._interval = interval
        self._stopping = stop
        self._platform = platform

    def run(self) -> None:
        while not self._stopping.is_set():
            for key, pid in self._snapshot().items():
                private = self._platform.private_bytes(pid)
                if private is not None:
                    self._sink.put((key, private))
            self._stopping.wait(self._interval)


class Residence(enum.Enum):
    """Where a resident blob physically lives."""
    HOST_PRIVATE = "host_private"  # an input, or a small result's bytes
    STORED = "stored"  # in the run's result store, written by the worker
    DISK = "disk"  # written to disk under memory pressure
    DEVICE = "device"  # in a warm worker's VRAM


class Kind(enum.Enum):
    """What a resident blob is, which fixes how its lifetime ends."""
    OUTPUT = "output"  # freed when its last dependent is dispatched
    INPUT = "input"  # freed when its own job is dispatched


@dataclasses.dataclass
class Resident:
    """One resident blob -- a held result or a detached static input -- tracked uniformly."""
    kind: Kind
    residence: Residence
    size: int
    payload: object = None
    location: str | None = None
    consumers: int = 0
    fanout: int = 0
    reading: int = 0
    gpu_index: int | None = None

    @property
    def by_reference(self) -> bool:
        """Whether consumers read it while they run, so it must outlive their dispatch."""
        return self.residence is Residence.DEVICE or (self.location is not None
                                                      and self.fanout > 1)


@dataclasses.dataclass
class RunReport:
    """What a run produced, what failed, and what each job took."""
    results: dict
    failures: list          # (component frozenset, failed_key, error_text)
    cancelled: frozenset
    infeasible: tuple = ()
    spilled_bytes: int = 0
    spill_count: int = 0
    stored_count: int = 0
    stored_bytes: int = 0
    device_count: int = 0
    device_bytes: int = 0
    timings: dict = dataclasses.field(default_factory=dict)
    # key -> seconds beyond the job's own run: being handed over and reaped
    overheads: dict = dataclasses.field(default_factory=dict)
    calibration: "Calibration | None" = None
    # key -> the Placed it ran on
    placed: dict = dataclasses.field(default_factory=dict)


class Scheduler:
    def __init__(self, machine: Machine, margin: float = 0.03,
                 sample_interval: float = 0.5, numba_cache_dir: str | None = None,
                 context_overhead: float = float("inf"), vram_fraction: float = 0.5,
                 time_multiple: float = 10.0, context_vram_reserve: int | None = None,
                 warm_setup=None, warm_between=None,
                 spill_dir: str | None = None, spill_floor_bytes: int = 16 * 1024 * 1024,
                 spill_budget_bytes: int = 4 * 1024 * 1024 * 1024,
                 result_dir: str | None = None,
                 calibration: Calibration | None = None, on_complete=None,
                 worker_ram_baseline: int | None = None,
                 worker_start_seconds: float | None = None,
                 pool_retire_bytes: int = 128 * 1024 * 1024,
                 pool: "WorkerPool | None" = None):
        self.machine = machine
        self.pool = pool
        # None leaves a worker's start out of the planner's estimate.
        self.worker_start_seconds = worker_start_seconds
        # A worker holding more than this after a job is retired, so what a large job leaves behind is not
        # charged to every later one.
        self.pool_retire_bytes = pool_retire_bytes
        self.worker_ram_baseline = worker_ram_baseline
        # Called with each job's key as it completes, in the scheduler's process.
        self.on_complete = on_complete
        self.calibration = calibration
        self.margin = margin
        self.sample_interval = sample_interval
        self.numba_cache_dir = numba_cache_dir
        # context_overhead is infinite until measured on a device, which leaves the choice to VRAM alone.
        self.context_overhead = context_overhead
        self.vram_fraction = vram_fraction
        self.time_multiple = time_multiple
        self.context_vram_reserve = context_vram_reserve
        self.warm_setup = warm_setup
        self.warm_between = warm_between
        # Only results above the floor are spilled, so small ones never thrash through disk.
        self.spill_dir = spill_dir
        self.spill_floor_bytes = spill_floor_bytes
        self.spill_budget_bytes = spill_budget_bytes
        # None: /dev/shm where there is one.
        self.result_dir = result_dir

    def _measure_overhead(self, ctx, platform, accelerator, session_setup):
        """``(RAM baseline, context VRAM)`` of a fresh worker, from one probe."""
        worker_shared = platform.worker_memory_shared()
        explicit_context = self.context_vram_reserve is not None
        measure_context = (accelerator is not None and bool(self.machine.gpus)
                           and session_setup is not None and not explicit_context)
        measure_ram = not worker_shared and self.worker_ram_baseline is None
        if not measure_ram and not measure_context:
            return (0 if worker_shared else self.worker_ram_baseline,
                    self.context_vram_reserve if explicit_context else 0)
        probed = (platform.name, type(accelerator).__name__, measure_context)
        if probed in _OVERHEAD_PROBED:
            probe_ram, probe_context = _OVERHEAD_PROBED[probed]
            return (0 if worker_shared else (probe_ram if measure_ram else self.worker_ram_baseline),
                    self.context_vram_reserve if explicit_context
                    else (probe_context if measure_context else 0))

        probe_queue = ctx.Queue()
        proc = ctx.Process(target=_overhead_probe_main,
                           args=(probe_queue, platform, accelerator, session_setup))
        proc.start()
        try:
            measured = probe_queue.get(timeout=120)
        finally:
            proc.join()
        if measured is None:
            raise TetradromeError(
                "overhead probe failed; cannot size the per-worker RAM baseline and context "
                "VRAM this platform and device need.")
        probe_ram, probe_context = measured
        _OVERHEAD_PROBED[probed] = measured
        ram_baseline = 0 if worker_shared else (probe_ram if measure_ram
                                                else self.worker_ram_baseline)
        if explicit_context:
            context_vram = self.context_vram_reserve
        elif measure_context:
            context_vram = probe_context
        else:
            context_vram = 0
        return ram_baseline, context_vram

    def worker_overhead(self) -> tuple:
        """``(RAM baseline, context VRAM)`` as a run charges them."""
        accelerator = detect_accelerator() if self.machine.gpus else None
        warm_setup = self.warm_setup
        if accelerator is not None and warm_setup is None:
            warm_setup = accelerator.session_setup()
        return self._measure_overhead(_start_context(), for_host(), accelerator, warm_setup)

    def run(self, graph: JobGraph) -> RunReport:
        if self.numba_cache_dir:
            os.environ["NUMBA_CACHE_DIR"] = self.numba_cache_dir
        platform = for_host()
        logger.info("host platform: %s", platform.name)
        ctx = _start_context()
        # Set up at the first worker job, so a run of inline jobs pays for none of it.
        worker_side = {"sampler": None}
        pool = self.pool if self.pool is not None else WorkerPool()
        tag = pool.open(ctx, platform)
        stop = threading.Event()
        sample_queue: queue.Queue = queue.Queue()
        ledger = Ledger(self.machine)

        accelerator = detect_accelerator() if self.machine.gpus else None
        warm_setup = self.warm_setup
        warm_between = self.warm_between
        if accelerator is not None:
            if warm_setup is None:
                warm_setup = accelerator.session_setup()
            if warm_between is None:
                warm_between = accelerator.session_between()

        ram_baseline, context_vram = self._measure_overhead(ctx, platform, accelerator, warm_setup)
        worker_shared = platform.worker_memory_shared()
        if ram_baseline:
            logger.info("per-worker RAM baseline (spawn, charged per fresh worker): %d bytes",
                        ram_baseline)
        if context_vram:
            logger.info("CUDA context VRAM (charged per GPU process): %d bytes", context_vram)
        gpu_budget = self.machine.gpus[0].vram_bytes if self.machine.gpus else None

        running: dict = {}              # key -> the PoolWorker or one-job Process running it
        overheads: dict = {}            # key -> dispatch seconds beyond the job's own run
        warm_running: dict = {}         # key -> gpu_index, jobs dispatched to a warm worker
        inline_running: set = set()  # the inline job running now
        warm_workers: dict = {}         # gpu_index -> WarmWorker, started lazily
        running_pids: dict = {}  # shared with the sampler, under the lock
        pids_lock = threading.Lock()
        declared_ram: dict = {}         # key -> declared peak, for warnings and the summary
        peak_actual: dict = {}          # key -> max sampled private bytes
        over_warned: set = set()
        output_over_warned: set = set()
        # Held results and detached inputs, by (kind, key).
        resident: dict = {}
        spill_state = {"dir": None, "count": 0, "total_bytes": 0, "disk_used": 0}
        stored_state = {"dir": None, "count": 0, "bytes": 0}
        device_state = {"count": 0, "bytes": 0}
        placement_of: dict = {}         # key -> the placement it ran on, for calibration
        placed_of: dict = {}            # key -> the Placed it was launched on, for the report
        launched_at: dict = {}          # key -> when its worker was started, for dispatch overhead
        calibration = self.calibration if self.calibration is not None else Calibration()
        timings: dict = {}              # key -> measured run seconds, for cost calibration
        completed: set = set()
        cancelled: set = set()
        failures: list = []
        # Ready jobs as a heap ordered by position in the graph; ``waiting`` holds those not started.
        position = {job.key: index for index, job in enumerate(graph.jobs())}
        unmet = {key: len(graph.producers(key)) for key in position}
        waiting: set = {key for key, count in unmet.items() if count == 0}
        ready_heap: list = [(position[key], key) for key in waiting]
        heapq.heapify(ready_heap)
        admit_window = max(64, 4 * self.machine.total_cores)
        # Quick producers of many calculations could fill memory with results until no consumer fits. So while
        # anything runs, a job is admitted only if the largest footprint of every started component, and of its
        # own, would still fit.
        component_of: dict = {}
        peak_ram: list = []             # per component: its largest job's footprint
        unfinished: list = []           # per component: jobs neither completed nor cancelled
        footprint_of: dict = {}         # key -> the least RAM any of its paths needs
        consumer_count: dict = {}       # result or shard -> how many jobs consume it
        for job in graph.jobs():
            footprint_of[job.key] = min(path.ram_bytes for path in job.paths)
            for dep in job.dependencies:
                consumer_count[dep] = consumer_count.get(dep, 0) + 1
        for job in graph.jobs():
            if job.key not in component_of:
                members = graph.component(job.key)
                component_of.update((member, len(peak_ram)) for member in members)
                peak_ram.append(max(footprint_of[member] for member in members))
                unfinished.append(len(members))
        started: set = set()            # components with a job started and jobs still to finish
        leaves_more: dict = {}          # running key -> declared output beyond its footprint

        def lacks_headroom(job) -> bool:
            footprint = footprint_of[job.key]
            need = max(footprint, job.output_bytes)
            if need == 0 or not (running or warm_running):
                return False
            own = component_of[job.key]
            reserve = max((peak_ram[index] for index in started if index != own), default=0)
            if footprint < peak_ram[own]:
                reserve = max(reserve, peak_ram[own])
            return (ledger.global_committed_ram() + sum(leaves_more.values()) + need + reserve
                    > self.machine.mem_cap_bytes)

        def settle(key) -> None:
            own = component_of[key]
            unfinished[own] -= 1
            if unfinished[own] == 0:
                started.discard(own)
        # Predicted seconds of the longest chain from each job to the end; the longest starts first.
        tail: dict = {}
        order = [key for key, count in unmet.items() if count == 0]
        pending = dict(unmet)
        for key in order:  # grows while walked
            for child in graph.dependents(key):
                pending[child] -= 1
                if pending[child] == 0:
                    order.append(child)
        for key in reversed(order):
            job = graph.get(key)
            own = calibration.predicted_time(float(job.cost), job.paths[0].placement, job.kind)
            tail[key] = (own or 0.0) + max((tail[child] for child in graph.dependents(key)),
                                           default=0.0)

        # The jobs no longer pin their inputs, so each is freed when its job is dispatched.
        inputs_store = graph.detach_inputs()
        for input_key, input_data in inputs_store.items():
            size = len(pickle.dumps(input_data))
            resident[(Kind.INPUT, input_key)] = Resident(
                kind=Kind.INPUT, residence=Residence.HOST_PRIVATE, size=size, payload=input_data)
            ledger.add(Allocation(
                job_key=("__input__", input_key), placement=Placement.CPU_UNPINNED,
                cores=frozenset(), declared_ram=size, node_index=None))
        del inputs_store

        def store() -> str:
            if stored_state["dir"] is None:
                stored_state["dir"] = _new_store(self.result_dir)
            return stored_state["dir"]

        def result_queue():
            if worker_side["sampler"] is None:
                worker_side["sampler"] = _Sampler(snapshot, sample_queue, self.sample_interval,
                                                  stop, platform)
                worker_side["sampler"].start()
            return pool.results()

        def is_running(key) -> bool:
            return key in running or key in warm_running or key in inline_running

        def snapshot() -> dict:
            with pids_lock:
                return dict(running_pids)

        def ensure_warm(gpu_index):
            worker = warm_workers.get(gpu_index)
            if worker is not None:
                return worker
            gpu = next(g for g in self.machine.gpus if g.index == gpu_index)
            node = gpu.numa_node if gpu.numa_node is not None else self.machine.nodes[0].index
            cores = next((n.cores for n in self.machine.nodes if n.index == node),
                         self.machine.nodes[0].cores)
            worker = WarmWorker(ctx, cores, gpu_index, result_queue(),
                                warm_setup, warm_between, platform)
            warm_workers[gpu_index] = worker
            if context_vram > 0 or ram_baseline > 0:
                # The warm worker's context and import baseline are reserved once; its jobs charge only their own.
                ledger.add(Allocation(
                    job_key=("__warm_context__", gpu_index), placement=Placement.GPU,
                    cores=frozenset(), declared_ram=ram_baseline, node_index=node,
                    gpu_index=gpu_index, declared_vram=context_vram))
            return worker

        def release_resident(table_key, handed_over=False) -> None:
            # A handed-over file is deleted by its only consumer after reading.
            entry = resident.pop(table_key, None)
            if entry is None:
                return
            kind, key = table_key
            if entry.residence is Residence.DEVICE:
                ledger.discard(("__output__", key))
                worker = warm_workers.get(entry.gpu_index)
                if worker is not None:
                    worker.free_device(key)
                return
            if entry.residence is Residence.DISK:
                spill_state["disk_used"] -= entry.size
            else:
                ledger.discard(("__input__" if kind is Kind.INPUT else "__output__", key))
            if entry.location is not None and not handed_over:
                os.remove(entry.location)

        def _load_dep(dep):
            entry = resident[(Kind.OUTPUT, dep)]
            if entry.residence is Residence.DEVICE:
                return DeviceRef(dep)
            if entry.location is None:
                return Held(entry.size, data=entry.payload)
            return Held(entry.size, location=entry.location, consume=not entry.by_reference)

        def _load_input(key):
            entry = resident[(Kind.INPUT, key)]
            if entry.residence is Residence.DISK:
                with open(entry.location, "rb") as f:
                    return pickle.load(f)
            return entry.payload

        def launch(job, placed, gpu_execution) -> None:
            placement = placed.path.placement
            warm = placement is Placement.GPU and gpu_execution is Execution.WARM
            # Device residence only helps when every consumer runs in the same warm worker; otherwise the result
            # still comes back, by way of the host.
            keep_on_device = job.device_resident and warm and all(
                path.placement is Placement.GPU
                for consumer in graph.dependents(job.key)
                for path in graph.get(consumer).paths)
            if job.device_resident and not keep_on_device:
                why = "it routed fresh rather than warm" if not warm else "a consumer is not GPU-only"
                logger.warning("device-resident job %r: %s, so its result is host-resident this run "
                               "(device residency skipped)", job.key, why)
            if not warm and placement is Placement.GPU and any(
                    resident[(Kind.OUTPUT, dep)].residence is Residence.DEVICE
                    for dep in job.dependencies):
                logger.warning("job %r reads a device-resident result but routed fresh; running it "
                               "warm to read the buffer in-context, which serializes it on the GPU",
                               job.key)
                warm = True
            deps = {dep: _load_dep(dep) for dep in job.dependencies}
            job_inputs = _load_input(job.key)
            token = f"{position[job.key]:08d}"
            # The footprint of a fresh worker includes its overhead; a warm one's is the bare working set.
            ledger.add(Allocation(
                job_key=job.key, placement=placement, cores=placed.cores,
                declared_ram=placed.path.ram_bytes, node_index=placed.node_index,
                gpu_index=placed.gpu_index, declared_vram=placed.path.vram_bytes,
                kind=job.kind,
            ))
            declared_ram[job.key] = placed.path.ram_bytes
            placement_of[job.key] = placement
            placed_of[job.key] = placed
            waiting.discard(job.key)
            started.add(component_of[job.key])
            if job.output_bytes > placed.path.ram_bytes:
                leaves_more[job.key] = job.output_bytes - placed.path.ram_bytes
            inline_outcome = None
            if placement is Placement.INLINE:
                inline_running.add(job.key)
                try:
                    values = _resolve_deps(deps)
                    t0 = time.perf_counter()
                    result = job.run(job_inputs, values)
                    elapsed = time.perf_counter() - t0
                    inline_outcome = (job.key, "ok",
                                      _publish_result(job.key, result, job.shards, store, token),
                                      elapsed)
                except Exception:
                    inline_outcome = (job.key, "error", traceback.format_exc(), 0.0)
            elif warm:
                # Not sampled: a warm job's memory cannot be told from its worker's.
                ensure_warm(placed.gpu_index).dispatch(
                    tag, job.key, job.run, job_inputs, deps, job.shards, store(), token,
                    keep_on_device=keep_on_device)
                warm_running[job.key] = placed.gpu_index
            elif placement in _POOLED:
                result_queue()
                worker = pool.take()
                held_before[job.key] = worker.retained
                launched_at[job.key] = time.perf_counter()
                worker.dispatch(tag, job.key, job.run, job_inputs, deps, placed.cores,
                                job.shards, store(), token)
                running[job.key] = worker
                with pids_lock:
                    running_pids[job.key] = worker.pid
            else:
                proc = ctx.Process(target=_worker_main, args=(
                    job.key, job.run, job_inputs, deps,
                    placed.cores, placed.gpu_index, result_queue(), platform,
                    job.shards, store(), token, tag,
                ))
                launched_at[job.key] = time.perf_counter()
                proc.start()
                running[job.key] = proc
                with pids_lock:
                    running_pids[job.key] = proc.pid
            if placed.note:
                logger.info("job %r degraded: %s", job.key, placed.note)
            release_resident((Kind.INPUT, job.key))
            # A dependency read by reference is read during the run, so it is released when its readers finish.
            for dep in job.dependencies:
                entry = resident[(Kind.OUTPUT, dep)]
                if entry.by_reference:
                    entry.reading += 1
                    continue
                entry.consumers -= 1
                if entry.consumers == 0:
                    release_resident((Kind.OUTPUT, dep), handed_over=entry.location is not None)
            if inline_outcome is not None:
                reap_one(inline_outcome)

        def forget_warm(key) -> None:
            # A stray result that arrives afterwards is ignored by reap_one.
            leaves_more.pop(key, None)
            warm_running.pop(key, None)
            ledger.remove(key)

        def stop_worker(key) -> None:
            launched_at.pop(key, None)
            leaves_more.pop(key, None)
            proc = running.pop(key)
            with pids_lock:
                running_pids.pop(key, None)
            ledger.remove(key)
            if held_before.pop(key, None) is not None:
                pool.drop(proc)
                charge_pool()
            proc.terminate()
            proc.join(timeout=_GRACE_SECONDS)
            if proc.is_alive():
                proc.kill()
                proc.join()

        def poison(failed_key, error_text) -> None:
            component = graph.component(failed_key)
            for member in component:
                if member in running:
                    stop_worker(member)
                elif member in warm_running:
                    forget_warm(member)  # other components use the shared worker
                release_resident((Kind.OUTPUT, member))
                release_resident((Kind.INPUT, member))
                waiting.discard(member)
                member_shards = graph.get(member).shards
                if member_shards is not None:
                    for shard_key in member_shards:
                        release_resident((Kind.OUTPUT, Shard(member, shard_key)))
                if member not in cancelled:
                    if member not in completed:
                        settle(member)
                    cancelled.add(member)
                completed.discard(member)
            failures.append((component, failed_key, error_text))
            logger.error("job %r failed; abandoning its component (%d job(s)): %s",
                         failed_key, len(component), error_text.strip().splitlines()[-1])

        held_before: dict = {}  # what the pool worker held before the job

        def charge_pool() -> None:
            # What workers hold between jobs is charged to the pool and taken off what each job is seen to use.
            ledger.discard(("__pool__",))
            kept = sum(worker.retained for worker in pool.workers)
            if kept:
                ledger.add(Allocation(
                    job_key=("__pool__",), placement=Placement.CPU_UNPINNED, cores=frozenset(),
                    declared_ram=kept, node_index=None))

        charge_pool()

        def drain_samples() -> bool:
            got = False
            while True:
                try:
                    key, private = sample_queue.get_nowait()
                except queue.Empty:
                    break
                got = True
                if key not in running:
                    continue
                private = max(private - held_before.get(key, 0), 0)
                peak_actual[key] = max(peak_actual.get(key, 0), private)
                ledger.set_actual(key, private)
                if private > declared_ram[key] and key not in over_warned:
                    over_warned.add(key)
                    logger.warning("job %r exceeded predicted memory: predicted %d, private %d",
                                   key, declared_ram[key], private)
            return got

        def hold(ref, held, fanout, declared=0) -> int:
            size = max(declared, held.size)
            ledger.add(Allocation(
                job_key=("__output__", ref), placement=Placement.CPU_UNPINNED,
                cores=frozenset(), declared_ram=size, node_index=None))
            resident[(Kind.OUTPUT, ref)] = Resident(
                kind=Kind.OUTPUT,
                residence=Residence.HOST_PRIVATE if held.location is None else Residence.STORED,
                size=size, payload=held.data, location=held.location,
                consumers=fanout, fanout=fanout)
            if held.location is not None:
                stored_state["count"] += 1
                stored_state["bytes"] += held.size
            return held.size

        def reap_one(item) -> None:
            key, status, payload, compute_time, *retained = item
            if not is_running(key):
                return  # from a job already reaped or killed
            leaves_more.pop(key, None)
            gpu_completed = None
            if key in running:
                proc = running.pop(key)
                with pids_lock:
                    running_pids.pop(key, None)
                ledger.remove(key)
                if not isinstance(proc, PoolWorker):
                    proc.join()
                else:
                    del held_before[key]
                    pool.give_back(proc, retained[0] if retained else None,
                                   self.pool_retire_bytes)
                    charge_pool()
                turnaround = time.perf_counter() - launched_at.pop(key)
                if status == "ok":
                    overheads[key] = max(turnaround - compute_time, 0.0)
                    calibration.observe_overhead(placement_of[key], overheads[key])
                logger.debug("job %r done: predicted %d, peak private %d",
                             key, declared_ram[key], peak_actual.get(key, 0))
            elif key in inline_running:
                inline_running.discard(key)
                ledger.remove(key)
                logger.debug("job %r done (inline)", key)
            else:
                gpu_completed = warm_running.pop(key)
                ledger.remove(key)
                logger.debug("job %r done (warm)", key)
            if status == "ok":
                completed.add(key)
                settle(key)
                for child in graph.dependents(key):
                    unmet[child] -= 1
                    if unmet[child] == 0 and child not in cancelled:
                        waiting.add(child)
                        heapq.heappush(ready_heap, (position[child], child))
                if self.on_complete is not None:
                    self.on_complete(key)
                timings[key] = compute_time
                calibration.observe(float(graph.get(key).cost), placement_of[key], compute_time,
                                    graph.get(key).kind)
                declared_out = graph.get(key).output_bytes
                job_shards = graph.get(key).shards
                if isinstance(payload, DeviceHandle):
                    fanout = len(graph.dependents(key))
                    ledger.add(Allocation(
                        job_key=("__output__", key), placement=Placement.GPU, cores=frozenset(),
                        declared_ram=0, gpu_index=gpu_completed, declared_vram=payload.nbytes))
                    resident[(Kind.OUTPUT, key)] = Resident(
                        kind=Kind.OUTPUT, residence=Residence.DEVICE, size=payload.nbytes,
                        consumers=fanout, gpu_index=gpu_completed)
                    device_state["count"] += 1
                    device_state["bytes"] += payload.nbytes
                    logger.info("result %r resident in VRAM on gpu %s (%d bytes), %d consumer(s)",
                                key, gpu_completed, payload.nbytes, fanout)
                elif job_shards is None:
                    measured_out = hold(key, payload, consumer_count.get(key, 0), declared_out)
                else:
                    measured_out = 0
                    for shard_key, held in payload.items():
                        shard = Shard(key, shard_key)
                        measured_out += hold(shard, held, consumer_count.get(shard, 0))
                if declared_out and measured_out > declared_out and key not in output_over_warned:
                    output_over_warned.add(key)
                    logger.warning("job %r output exceeded declared budget: declared %d, actual %d",
                                   key, declared_out, measured_out)
                for dep in graph.get(key).dependencies:
                    entry = resident.get((Kind.OUTPUT, dep))
                    if entry is not None and entry.by_reference:
                        entry.reading -= 1
                        entry.consumers -= 1
                        if entry.consumers == 0:
                            release_resident((Kind.OUTPUT, dep))
                logger.debug("job %r runtime %.4fs vs predicted cost %g",
                             key, compute_time, float(graph.get(key).cost))
            else:
                poison(key, payload)

        def reap(block) -> bool:
            if worker_side["sampler"] is None:
                return False
            results = pool.results()
            got = False
            timeout = self.sample_interval if block else None
            while True:
                try:
                    message = results.get(timeout=timeout) if timeout else results.get_nowait()
                except queue.Empty:
                    break
                timeout = None  # block for the first message only
                if message[0] == tag:  # from a job an earlier run stopped
                    reap_one(message[1:])
                    got = True
            return got

        def reap_lost() -> bool:
            # A worker killed for memory, or unable to load its job, posts nothing and would be waited on forever.
            lost = [key for key, proc in running.items() if proc.exitcode is not None]
            dead_warm = [gpu_index for gpu_index, worker in warm_workers.items()
                         if not worker.alive()]
            if not lost and not dead_warm:
                return False
            reap(block=False)  # a result posted just before the exit is still queued
            for key in lost:
                if key in running:
                    reap_one((key, "error",
                              f"the worker for job {key!r} exited with code "
                              f"{running[key].exitcode} without reporting a result", 0.0))
            for gpu_index in dead_warm:
                for key in [k for k, index in warm_running.items() if index == gpu_index]:
                    reap_one((key, "error",
                              f"the warm worker on GPU {gpu_index} exited while running job "
                              f"{key!r}", 0.0))
                del warm_workers[gpu_index]
                ledger.discard(("__warm_context__", gpu_index))
            return True

        views: dict = {}
        shape_of: dict = {}

        def admission_view(job):
            view = views.get(job.key)
            if view is None:
                predicted = calibration.predicted_time(float(job.cost), Placement.GPU, job.kind)
                aug_paths, gpu_execution = _augment_for_admission(
                    job.paths, worker_shared=worker_shared, ram_baseline=ram_baseline,
                    context_vram=context_vram, gpu_budget=gpu_budget,
                    predicted_gpu_time=predicted, context_overhead=self.context_overhead,
                    vram_fraction=self.vram_fraction, time_multiple=self.time_multiple)
                view = (dataclasses.replace(job, paths=aug_paths), gpu_execution)
                if not any(path.placement is Placement.GPU for path in job.paths):
                    views[job.key] = view
            return view

        def admit() -> bool:
            did = False
            held: list = []
            while ready_heap and len(held) < admit_window:
                entry = heapq.heappop(ready_heap)
                if entry[1] not in waiting:
                    continue
                held.append(entry)
            held.sort(key=lambda entry: (-tail[entry[1]], entry[0]))
            # Admitting only takes CPUs, so a job with the same needs is not tried again in this pass.
            cpu_short: set = set()
            for entry in held:
                job = graph.get(entry[1])
                if job.key not in waiting:
                    continue  # abandoned by a failure earlier in this pass
                shape = shape_of.get(job.key)
                if shape is None:
                    shape = shape_of[job.key] = (
                        tuple((path.placement, path.cores) for path in job.paths),
                        calibration.shares(job.kind))
                if shape in cpu_short or lacks_headroom(job):
                    heapq.heappush(ready_heap, entry)
                    continue
                aug_job, gpu_execution = admission_view(job)

                def estimate(path, job=job):
                    if total > 1:
                        # Other jobs wait on this loop, so a hand-over costs the loop's own time, not the worker's.
                        dispatch = calibration.handover(path.placement)
                    else:
                        # A job that is the whole graph waits out the hand-over and any worker start.
                        dispatch = calibration.overhead(path.placement)
                        if (dispatch is not None and self.worker_start_seconds is not None
                                and path.placement in _POOLED and not pool.idle):
                            dispatch += self.worker_start_seconds
                    return (calibration.predicted_time(float(job.cost), path.placement, job.kind),
                            dispatch)

                decision = plan_placement(self.machine, ledger, aug_job, self.margin, estimate,
                                          calibration.shares)
                if decision.outcome is Outcome.ADMIT:
                    launch(job, decision.placed, gpu_execution)
                    did = True
                else:
                    if decision.short_of_cpus:
                        cpu_short.add(shape)
                    heapq.heappush(ready_heap, entry)
            return did

        def _spill_dir() -> str:
            if spill_state["dir"] is None:
                spill_state["dir"] = tempfile.mkdtemp(prefix="tetradrome-spill-",
                                                      dir=self.spill_dir)
            return spill_state["dir"]

        def spill_to_make_room() -> bool:
            candidates = sorted(
                ((tablekey, entry) for tablekey, entry in resident.items()
                 if entry.residence in (Residence.HOST_PRIVATE, Residence.STORED)
                 and entry.reading == 0 and entry.size >= self.spill_floor_bytes),
                key=lambda item: item[1].size, reverse=True)
            for tablekey, entry in candidates:
                if spill_state["disk_used"] + entry.size > self.spill_budget_bytes:
                    continue
                kind, key = tablekey
                path = os.path.join(_spill_dir(), f"{spill_state['count']:06d}.pkl")
                if entry.residence is Residence.STORED:
                    shutil.move(entry.location, path)
                else:
                    with open(path, "wb") as f:
                        if kind is Kind.OUTPUT:
                            f.write(entry.payload)
                        else:
                            pickle.dump(entry.payload, f)
                charge = "__input__" if kind is Kind.INPUT else "__output__"
                ledger.remove((charge, key))
                entry.residence = Residence.DISK
                entry.location = path
                entry.payload = None
                spill_state["disk_used"] += entry.size
                spill_state["total_bytes"] += entry.size
                spill_state["count"] += 1
                if spill_state["count"] == 1:
                    logger.warning("memory pressure: spilling %s to disk (degraded path); first "
                                   "spill %r, %d bytes", kind.value, key, entry.size)
                return True
            return False

        # Checked against the footprints the loop places against, so the two cannot disagree.
        infeasible: list = []
        for job in graph.jobs():
            error = job_feasibility(self.machine, admission_view(job)[0], self.margin)
            if error is not None:
                infeasible.append(error)
        for error in infeasible:
            cancelled |= graph.component(error.job_key)
        waiting -= cancelled
        if infeasible:
            logger.warning("pre-flight: %d job(s) infeasible, abandoning their lineage: %s",
                           len(infeasible), ", ".join(repr(e.job_key) for e in infeasible))

        total = len(graph)
        final_results: dict = {}
        try:
            while len(completed) + len(cancelled) < total:
                progressed = drain_samples()
                progressed = reap(block=False) or progressed
                progressed = admit() or progressed
                if progressed:
                    continue
                if running or warm_running:
                    if not reap(block=True):
                        reap_lost()
                elif spill_to_make_room():
                    continue
                else:
                    remaining = [job.key for job in graph.jobs()
                                 if job.key not in completed and job.key not in cancelled]
                    raise TetradromeError(
                        "scheduler stalled with nothing running and nothing left to spill "
                        f"(RAM full and disk budget exhausted); remaining: {remaining}")
            # Read before the stores below are removed.
            for (kind, key), entry in resident.items():
                if kind is Kind.OUTPUT and entry.residence is not Residence.DEVICE:
                    final_results[key] = _fetch(Held(entry.size, data=entry.payload,
                                                     location=entry.location))
        finally:
            stop.set()
            if worker_side["sampler"] is not None:
                worker_side["sampler"].join(timeout=1.0)
            for key in list(running):
                stop_worker(key)
            for gpu_index, worker in warm_workers.items():
                if context_vram > 0 or ram_baseline > 0:
                    ledger.remove(("__warm_context__", gpu_index))
                worker.shutdown()
            if self.pool is None:
                pool.close()
            else:
                pool.trim(int(self.margin * self.machine.mem_cap_bytes) // 2)
            for directory in (stored_state["dir"], spill_state["dir"]):
                if directory is not None:
                    shutil.rmtree(directory, ignore_errors=True)
        return RunReport(results=final_results, failures=failures,
                         cancelled=frozenset(cancelled), infeasible=tuple(infeasible),
                         spilled_bytes=spill_state["total_bytes"],
                         spill_count=spill_state["count"],
                         stored_count=stored_state["count"],
                         stored_bytes=stored_state["bytes"],
                         device_count=device_state["count"],
                         device_bytes=device_state["bytes"],
                         timings=timings, overheads=overheads, calibration=calibration,
                         placed={key: placed_of[key] for key in timings})
