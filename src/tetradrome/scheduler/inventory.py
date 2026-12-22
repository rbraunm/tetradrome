# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""What a machine has: cores and RAM per NUMA node, GPUs, and its memory ceiling."""
from __future__ import annotations

import dataclasses

@dataclasses.dataclass(frozen=True)
class NumaNode:
    """One node's CPUs and RAM; ``physical`` groups the CPUs into cores."""
    index: int
    cores: frozenset[int]
    ram_bytes: int
    physical: tuple[frozenset[int], ...] = ()

    def __post_init__(self):
        if self.physical and sorted(cpu for core in self.physical for cpu in core) != sorted(
                self.cores):
            raise ValueError(f"node {self.index}: physical cores {self.physical} do not "
                             f"partition its CPUs {sorted(self.cores)}")

    @property
    def physical_cores(self) -> tuple[frozenset[int], ...]:
        return self.physical or tuple(frozenset({cpu}) for cpu in sorted(self.cores))


@dataclasses.dataclass(frozen=True)
class GPU:
    index: int
    vram_bytes: int
    numa_node: int | None = None


@dataclasses.dataclass(frozen=True)
class Machine:
    """The schedulable inventory of one box."""
    nodes: tuple[NumaNode, ...]
    gpus: tuple[GPU, ...]
    mem_cap_bytes: int

    @property
    def total_cores(self) -> int:
        return sum(len(node.cores) for node in self.nodes)

    @property
    def total_node_ram_bytes(self) -> int:
        return sum(node.ram_bytes for node in self.nodes)

    def describe(self) -> str:
        lines = [f"machine: {len(self.nodes)} NUMA node(s), {self.total_cores} CPUs, "
                 f"memory ceiling {self.mem_cap_bytes >> 30} GiB"]
        for node in self.nodes:
            lines.append(f"  node {node.index}: {len(node.cores)} CPUs on "
                         f"{len(node.physical_cores)} physical cores, {node.ram_bytes >> 30} GiB")
        for g in self.gpus:
            where = f"node {g.numa_node}" if g.numa_node is not None else "node unknown"
            lines.append(f"  gpu {g.index}: {g.vram_bytes >> 30} GiB VRAM, {where}")
        return "\n".join(lines)


def detect_machine() -> "Machine":
    from .hostplatform import for_host
    from .accelerator import detect_accelerator
    platform = for_host()
    nodes = platform.nodes()
    physical_total = sum(node.ram_bytes for node in nodes)
    accelerator = detect_accelerator()
    gpus = accelerator.detect_devices() if accelerator is not None else ()
    return Machine(nodes=nodes, gpus=gpus,
                   mem_cap_bytes=platform.mem_cap_bytes(physical_total))
