# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""What the scheduler needs from a GPU vendor."""
from __future__ import annotations

import abc
import os
import shutil

from .inventory import GPU


class Accelerator(abc.ABC):
    @property
    @abc.abstractmethod
    def name(self) -> str:
        """A short identifier for logs, e.g. 'nvidia-cuda'."""

    @abc.abstractmethod
    def detect_devices(self) -> tuple[GPU, ...]:
        """The usable devices on this box with their VRAM, empty if none are usable."""

    @abc.abstractmethod
    def free_vram_bytes(self, device_index: int = 0) -> int:
        """Free VRAM of a device, read without creating a context on it."""

    @abc.abstractmethod
    def session_setup(self):
        """A picklable callable that sets up a worker's device session, or None."""

    @abc.abstractmethod
    def session_between(self):
        """The callable that releases per-job device resources between jobs, or None."""


class NvidiaCudaAccelerator(Accelerator):
    """NVIDIA CUDA devices, driven through cupy."""

    @property
    def name(self) -> str:
        return "nvidia-cuda"

    def detect_devices(self) -> tuple[GPU, ...]:
        from ..algebra import gpu

        info = gpu.detect_gpu()
        if not info.device_usable:
            return ()
        return tuple(
            GPU(index=i, vram_bytes=(dev.memory_total_mib or 0) * 1024 * 1024, numa_node=None)
            for i, dev in enumerate(info.devices))

    def free_vram_bytes(self, device_index: int = 0) -> int:
        # nvidia-smi reads free memory without a CUDA context, so it can bracket the creation of one.
        import subprocess

        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
             f"--id={device_index}"],
            capture_output=True, text=True, check=True)
        return int(result.stdout.strip().splitlines()[0]) * 1024 * 1024     # MiB -> bytes

    def session_setup(self):
        return gpu_session_setup

    def session_between(self):
        return gpu_session_between


# At module level so that they pickle to a spawned worker.

def _cupy():
    import cupy
    return cupy


def gpu_session_setup() -> None:
    """Create the CUDA context before the first job, so that job's time is its own."""
    cupy = _cupy()
    cupy.cuda.Device().use()
    warm = cupy.zeros(1, dtype=cupy.uint64)
    warm += 1  # creates the context
    cupy.cuda.Stream.null.synchronize()


def gpu_session_between() -> None:
    """Free cupy's memory pools and keep the context."""
    cupy = _cupy()
    cupy.get_default_memory_pool().free_all_blocks()
    cupy.get_default_pinned_memory_pool().free_all_blocks()


def _rocm_present() -> bool:
    """Whether an AMD ROCm runtime looks installed."""
    return bool(shutil.which("rocminfo") or shutil.which("rocm-smi")
                or os.path.isdir("/opt/rocm"))


def detect_accelerator() -> Accelerator | None:
    """The accelerator for whatever runtime is present, or None for CPU-only."""
    from ..algebra import gpu

    if gpu.detect_gpu().device_usable:
        return NvidiaCudaAccelerator()
    if _rocm_present():
        raise NotImplementedError(
            "an AMD ROCm runtime is present but no Accelerator supports it yet; implement an "
            "AmdRocmAccelerator and add a branch in detect_accelerator().")
    return None
