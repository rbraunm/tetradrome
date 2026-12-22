# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Jobs and their compute paths: the unit of work the scheduler runs."""
from __future__ import annotations

import dataclasses
import enum
from collections.abc import Callable, Hashable


class Placement(enum.Enum):
    """Where a compute path runs."""
    GPU = "gpu"  # with host cores and RAM to feed it
    CPU_PINNED = "cpu_pinned"  # bound to one NUMA node
    CPU_UNPINNED = "cpu_unpinned"  # may span nodes
    INLINE = "inline"  # the scheduler's own process


@dataclasses.dataclass(frozen=True)
class ComputePath:
    """One way a job can run: where, and what it costs there."""
    placement: Placement
    cores: int
    ram_bytes: int
    vram_bytes: int = 0

    def __post_init__(self):
        if self.cores < 1:
            raise ValueError(f"a compute path needs at least one core (got {self.cores})")
        if self.ram_bytes < 0:
            raise ValueError(f"ram_bytes must be non-negative (got {self.ram_bytes})")
        if self.vram_bytes < 0:
            raise ValueError(f"vram_bytes must be non-negative (got {self.vram_bytes})")
        if self.placement is Placement.GPU and self.vram_bytes <= 0:
            raise ValueError("a GPU path must declare positive vram_bytes")
        if self.placement is not Placement.GPU and self.vram_bytes != 0:
            raise ValueError("only a GPU path may declare vram_bytes")
        if self.placement is Placement.INLINE and self.cores != 1:
            raise ValueError("an inline path runs on the scheduler's one thread (cores must be 1)")


@dataclasses.dataclass(frozen=True)
class Shard:
    """A reference to one shard of a partitioned job's output."""
    producer: Hashable
    key: Hashable


@dataclasses.dataclass(frozen=True)
class Job:
    """A unit of work: identity, the callable + inputs, its compute paths, its dependencies."""
    key: Hashable
    run: Callable
    inputs: object
    paths: tuple[ComputePath, ...]
    dependencies: frozenset = dataclasses.field(default_factory=frozenset)
    cost: float = 0.0
    kind: str = ""
    output_bytes: int = 0
    shards: frozenset | None = None
    device_resident: bool = False

    def __post_init__(self):
        object.__setattr__(self, "paths", tuple(self.paths))
        object.__setattr__(self, "dependencies", frozenset(self.dependencies))
        if self.shards is not None:
            object.__setattr__(self, "shards", frozenset(self.shards))
            if not self.shards:
                raise ValueError(f"job {self.key!r} declares partitioned output with no shards")
        if not self.paths:
            raise ValueError(f"job {self.key!r} declares no compute paths")
        if not callable(self.run):
            raise ValueError(f"job {self.key!r} run is not callable")
        if self.device_resident:
            if self.shards is not None:
                raise ValueError(f"job {self.key!r} cannot be both device-resident and partitioned")
            if any(path.placement is not Placement.GPU for path in self.paths):
                raise ValueError(
                    f"job {self.key!r} is device-resident but has a non-GPU path; a device-resident "
                    f"result is produced on the device, so every path must be a GPU path")


class _Unscoped:
    """A scoped job's callable, given its dependencies under their original keys. Picklable."""

    def __init__(self, run: Callable):
        self.run = run

    def __call__(self, inputs, deps):
        return self.run(inputs, {_unscoped(dep): value for dep, value in deps.items()})


def _unscoped(dep):
    return Shard(dep.producer[1], dep.key) if isinstance(dep, Shard) else dep[1]


def scoped(jobs, scope: Hashable) -> list:
    """The same jobs under keys ``(scope, key)``, so copies of a graph can share one."""
    renamed = []
    for job in jobs:
        dependencies = frozenset(
            Shard((scope, dep.producer), dep.key) if isinstance(dep, Shard) else (scope, dep)
            for dep in job.dependencies)
        renamed.append(dataclasses.replace(
            job, key=(scope, job.key), run=_Unscoped(job.run), dependencies=dependencies))
    return renamed
