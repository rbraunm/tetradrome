# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The resource ledger: what is committed right now, and what is free."""
from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict

from .inventory import Machine
from .job import Placement


@dataclasses.dataclass
class Allocation:
    """A running job's hold on resources."""
    job_key: object
    placement: Placement
    cores: frozenset
    declared_ram: int
    node_index: int | None = None
    gpu_index: int | None = None
    declared_vram: int = 0
    actual_ram: int = 0
    actual_vram: int = 0
    kind: str = ""

    @property
    def charged_ram(self) -> int:
        return max(self.declared_ram, self.actual_ram)

    @property
    def charged_vram(self) -> int:
        return max(self.declared_vram, self.actual_vram)


class Ledger:
    """Live accounting against a fixed machine."""

    def __init__(self, machine: Machine):
        self.machine = machine
        self._nodes = {node.index: node for node in machine.nodes}
        self._gpus = {gpu.index: gpu for gpu in machine.gpus}
        self._allocs: dict = {}
        self._ram = 0
        self._ram_by_node: dict = defaultdict(int)
        self._vram_by_gpu: dict = defaultdict(int)
        self._core_holders: Counter = Counter()
        self._kind_on: dict = {}        # CPU -> the kind of the job holding it


    def _charge(self, alloc: Allocation, sign: int) -> None:
        self._ram += sign * alloc.charged_ram
        self._ram_by_node[alloc.node_index] += sign * alloc.charged_ram
        self._vram_by_gpu[alloc.gpu_index] += sign * alloc.charged_vram
        for core in alloc.cores:
            self._core_holders[core] += sign
            if sign > 0:
                self._kind_on[core] = alloc.kind
            if not self._core_holders[core]:
                del self._core_holders[core]
                del self._kind_on[core]

    def add(self, alloc: Allocation) -> None:
        if alloc.job_key in self._allocs:
            raise ValueError(f"job {alloc.job_key!r} is already allocated")
        self._allocs[alloc.job_key] = alloc
        self._charge(alloc, +1)

    def remove(self, job_key) -> Allocation:
        alloc = self._allocs.pop(job_key)
        self._charge(alloc, -1)
        return alloc

    def discard(self, job_key) -> None:
        """Remove an allocation if present, no error if it is not."""
        if job_key in self._allocs:
            self.remove(job_key)

    def set_actual(self, job_key, ram_bytes: int, vram_bytes: int = 0) -> None:
        alloc = self._allocs[job_key]
        self._charge(alloc, -1)
        alloc.actual_ram = ram_bytes
        alloc.actual_vram = vram_bytes
        self._charge(alloc, +1)

    def allocations(self) -> tuple:
        return tuple(self._allocs.values())


    def free_cores(self, node_index: int) -> frozenset:
        return self._nodes[node_index].cores - self._core_holders.keys()

    def kinds_on(self, cpus) -> frozenset:
        """The kinds of the jobs holding any of ``cpus``."""
        return frozenset(self._kind_on[cpu] for cpu in cpus if cpu in self._kind_on)

    def free_cores_all(self) -> frozenset:
        free: set = set()
        for node in self._nodes.values():
            free |= (node.cores - self._core_holders.keys())
        return frozenset(free)


    def committed_ram_node(self, node_index: int) -> int:
        return self._ram_by_node[node_index]

    def free_ram_node(self, node_index: int) -> int:
        return self._nodes[node_index].ram_bytes - self.committed_ram_node(node_index)

    def global_committed_ram(self) -> int:
        return self._ram

    def global_free_ram(self) -> int:
        return self.machine.mem_cap_bytes - self.global_committed_ram()


    def committed_vram(self, gpu_index: int) -> int:
        return self._vram_by_gpu[gpu_index]

    def free_vram(self, gpu_index: int) -> int:
        return self._gpus[gpu_index].vram_bytes - self.committed_vram(gpu_index)
