# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""What the scheduler needs from an operating system."""
from __future__ import annotations

import abc
import functools
import logging
import os
import sys

from .inventory import NumaNode

_NODE_ROOT = "/sys/devices/system/node"
_CGROUP_MAX = (
    "/sys/fs/cgroup/memory.max",                       # cgroup v2
    "/sys/fs/cgroup/memory/memory.limit_in_bytes",     # cgroup v1
)
_MEMINFO = "/proc/meminfo"
_CPU_ROOT = "/sys/devices/system/cpu"


def parse_cpulist(text: str) -> frozenset[int]:
    """A Linux cpulist like '0-3,8,12-13' -> the set of CPU ids."""
    text = text.strip()
    if not text:
        return frozenset()
    cores: set[int] = set()
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            cores.update(range(int(lo), int(hi) + 1))
        else:
            cores.add(int(part))
    return frozenset(cores)


def parse_node_meminfo_total(text: str) -> int:
    for line in text.splitlines():
        if "MemTotal:" in line:
            return int(line.split("MemTotal:")[1].split()[0]) * 1024
    raise ValueError("no MemTotal line in node meminfo")


def parse_meminfo_total(text: str) -> int:
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split(":")[1].split()[0]) * 1024
    raise ValueError("no MemTotal line in /proc/meminfo")


def parse_cgroup_limit(cgroup_text: str) -> int | None:
    """The limit in bytes, or None for v2's 'max'; v1's sentinel exceeds any RAM."""
    cgroup_text = cgroup_text.strip()
    if cgroup_text == "max":
        return None
    return int(cgroup_text)


def tightest_ceiling(physical_total_bytes: int, meminfo_total_bytes: int,
                     cgroup_limit_bytes: int | None) -> int:
    """The smallest real memory limit.

    In a container lxcfs caps /proc/meminfo but not the per-node figures in /sys, which are the
    host's.
"""
    candidates = [physical_total_bytes, meminfo_total_bytes]
    if cgroup_limit_bytes is not None:
        candidates.append(cgroup_limit_bytes)
    return min(candidates)


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def group_siblings(siblings_of: dict) -> tuple:
    """Physical cores from each CPU's hyperthread siblings, lowest CPU first."""
    seen: set = set()
    physical = []
    for cpu in sorted(siblings_of):
        if cpu not in seen:
            seen |= siblings_of[cpu]
            physical.append(frozenset(siblings_of[cpu]))
    return tuple(physical)


def _physical_cores(cores: frozenset[int]) -> tuple:
    """``cores`` grouped into physical cores."""
    siblings_of = {}
    for cpu in cores:
        path = f"{_CPU_ROOT}/cpu{cpu}/topology/thread_siblings_list"
        siblings_of[cpu] = (parse_cpulist(_read(path)) & cores if os.path.exists(path)
                            else frozenset({cpu}))
    return group_siblings(siblings_of)


def _allowed_cpus() -> frozenset[int]:
    """The cores this process may actually run on (honours cpuset / taskset)."""
    return frozenset(os.sched_getaffinity(0))


def detect_nodes() -> tuple[NumaNode, ...]:
    """Per-node cores (intersected with our CPU affinity) and RAM, from /sys."""
    allowed = _allowed_cpus()
    nodes: list[NumaNode] = []
    if os.path.isdir(_NODE_ROOT):
        for name in sorted(os.listdir(_NODE_ROOT)):
            if not name.startswith("node") or not name[4:].isdigit():
                continue
            node_dir = os.path.join(_NODE_ROOT, name)
            cores = parse_cpulist(_read(os.path.join(node_dir, "cpulist"))) & allowed
            if not cores:
                continue
            ram = parse_node_meminfo_total(_read(os.path.join(node_dir, "meminfo")))
            nodes.append(NumaNode(index=int(name[4:]), cores=cores, ram_bytes=ram,
                                  physical=_physical_cores(cores)))
    if nodes:
        return tuple(nodes)
    return (NumaNode(index=0, cores=allowed, ram_bytes=parse_meminfo_total(_read(_MEMINFO)),
                     physical=_physical_cores(allowed)),)


def detect_mem_ceiling(physical_total_bytes: int) -> int:
    meminfo_total = parse_meminfo_total(_read(_MEMINFO))
    cgroup_limit = None
    for path in _CGROUP_MAX:
        if os.path.exists(path):
            cgroup_limit = parse_cgroup_limit(_read(path))
            break
    return tightest_ceiling(physical_total_bytes, meminfo_total, cgroup_limit)


class HostPlatform(abc.ABC):
    @property
    @abc.abstractmethod
    def name(self) -> str:
        pass

    @abc.abstractmethod
    def nodes(self) -> tuple[NumaNode, ...]:
        pass

    @abc.abstractmethod
    def mem_cap_bytes(self, physical_total_bytes: int) -> int:
        """The limit on total resident memory."""

    @abc.abstractmethod
    def pin(self, cores) -> None:
        """Bind the calling process to ``cores``."""

    @abc.abstractmethod
    def private_bytes(self, pid: int) -> int | None:
        """The private resident bytes of a process, or None if it is gone or unreadable."""

    @abc.abstractmethod
    def worker_memory_shared(self) -> bool:
        """Whether workers share the parent's imports instead of paying for their own."""


class UbuntuHostPlatform(HostPlatform):
    @property
    def name(self) -> str:
        return "ubuntu"

    def nodes(self) -> tuple[NumaNode, ...]:
        return detect_nodes()

    def mem_cap_bytes(self, physical_total_bytes: int) -> int:
        return detect_mem_ceiling(physical_total_bytes)

    def pin(self, cores) -> None:
        os.sched_setaffinity(0, set(cores))

    def private_bytes(self, pid: int) -> int | None:
        # Forked workers share the parent's pages, so resident size would count them once per worker.
        private = 0
        try:
            with open(f"/proc/{pid}/smaps_rollup") as handle:
                for line in handle:
                    if line.startswith("Private_Clean:") or line.startswith("Private_Dirty:"):
                        private += int(line.split()[1]) * 1024     # the field is in kB
        except (FileNotFoundError, ProcessLookupError, ValueError, IndexError):
            return None
        return private

    def worker_memory_shared(self) -> bool:
        return True


class DebianHostPlatform(UbuntuHostPlatform):
    """Debian on the Ubuntu shim."""

    _warned = False

    def __init__(self) -> None:
        if not DebianHostPlatform._warned:
            DebianHostPlatform._warned = True
            logging.getLogger(__name__).warning(
                "running Debian on the Ubuntu host-platform shim: behavior should match but is "
                "unverified on Debian. Please open an issue for anything that misbehaves so a "
                "real Debian platform can be built out.")

    @property
    def name(self) -> str:
        return "debian"


class WindowsHostPlatform(HostPlatform):
    """Windows through kernel32 and psapi; raises on several NUMA nodes."""

    @property
    def name(self) -> str:
        return "windows"

    def _allowed_cores(self) -> frozenset[int]:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.GetProcessAffinityMask.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        k32.GetProcessAffinityMask.restype = wintypes.BOOL
        process_mask = ctypes.c_size_t()
        system_mask = ctypes.c_size_t()
        if not k32.GetProcessAffinityMask(k32.GetCurrentProcess(),
                                          ctypes.byref(process_mask), ctypes.byref(system_mask)):
            raise OSError("GetProcessAffinityMask failed")
        mask = process_mask.value
        return frozenset(i for i in range(mask.bit_length()) if mask & (1 << i))

    def _physical_cores(self, allowed: frozenset[int]) -> tuple:
        import ctypes
        from ctypes import wintypes

        class SYSTEM_LOGICAL_PROCESSOR_INFORMATION(ctypes.Structure):
            _fields_ = [("ProcessorMask", ctypes.c_size_t), ("Relationship", ctypes.c_int),
                        ("Detail", ctypes.c_ulonglong * 2)]

        k32 = ctypes.windll.kernel32
        length = wintypes.DWORD(0)
        k32.GetLogicalProcessorInformation(None, ctypes.byref(length))
        entries = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION
                   * (length.value // ctypes.sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION)))()
        if not k32.GetLogicalProcessorInformation(entries, ctypes.byref(length)):
            raise OSError("GetLogicalProcessorInformation failed")
        relation_processor_core = 0
        siblings_of = {}
        for entry in entries:
            if entry.Relationship == relation_processor_core:
                mask = entry.ProcessorMask
                core = frozenset(i for i in range(mask.bit_length()) if mask & (1 << i)) & allowed
                siblings_of.update((cpu, core) for cpu in core)
        if frozenset(siblings_of) != allowed:
            # More than 64 logical processors are split into groups this call does not see.
            raise NotImplementedError(
                f"Windows reported cores for CPUs {sorted(siblings_of)}, not the allowed "
                f"{sorted(allowed)}; processor groups are not implemented yet.")
        return group_siblings(siblings_of)

    def _total_physical_bytes(self) -> int:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                        ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                        ("ullTotalPageFile", ctypes.c_uint64),
                        ("ullAvailPageFile", ctypes.c_uint64),
                        ("ullTotalVirtual", ctypes.c_uint64),
                        ("ullAvailVirtual", ctypes.c_uint64),
                        ("ullAvailExtendedVirtual", ctypes.c_uint64)]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return int(status.ullTotalPhys)

    def nodes(self) -> tuple[NumaNode, ...]:
        import ctypes
        from ctypes import wintypes
        highest = wintypes.ULONG()
        if not ctypes.windll.kernel32.GetNumaHighestNodeNumber(ctypes.byref(highest)):
            raise OSError("GetNumaHighestNodeNumber failed")
        if highest.value > 0:
            # Windows has no simple call for a node's RAM, and dividing the total by nodes would be a guess.
            raise NotImplementedError(
                f"multi-NUMA Windows detection is not implemented yet (highest node "
                f"{highest.value}); it needs a multi-socket Windows host to build against.")
        allowed = self._allowed_cores()
        return (NumaNode(index=0, cores=allowed, ram_bytes=self._total_physical_bytes(),
                         physical=self._physical_cores(allowed)),)

    def mem_cap_bytes(self, physical_total_bytes: int) -> int:
        # A job object's memory limit is not read.
        return physical_total_bytes

    def pin(self, cores) -> None:
        import ctypes
        from ctypes import wintypes
        cores = set(cores)
        if any(c >= 64 for c in cores):
            # SetProcessAffinityMask covers one group; past 64 processors only locality is lost.
            return
        mask = 0
        for c in cores:
            mask |= (1 << c)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = wintypes.BOOL
        if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.c_size_t(mask)):
            raise OSError("SetProcessAffinityMask failed")

    def private_bytes(self, pid: int) -> int | None:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                        ("PrivateUsage", ctypes.c_size_t)]

        process_query_limited_information = 0x1000
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = k32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            return None
        try:
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters),
                                              ctypes.sizeof(counters)):
                return None
            return int(counters.PrivateUsage)
        finally:
            k32.CloseHandle(handle)

    def worker_memory_shared(self) -> bool:
        return False


def _os_release_ids() -> tuple[str, str]:
    """(ID, ID_LIKE) from /etc/os-release, or empty strings if it is absent."""
    ids: dict[str, str] = {}
    try:
        with open("/etc/os-release") as handle:
            for line in handle:
                if "=" in line:
                    key, value = line.rstrip("\n").split("=", 1)
                    ids[key] = value.strip().strip('"')
    except FileNotFoundError:
        return ("", "")
    return (ids.get("ID", ""), ids.get("ID_LIKE", ""))


@functools.lru_cache(maxsize=None)
def for_host() -> HostPlatform:
    """The host platform for the OS we are running on, decided once per process."""
    if sys.platform == "win32":
        return WindowsHostPlatform()
    distro_id, id_like = _os_release_ids()
    if distro_id == "ubuntu":
        return UbuntuHostPlatform()
    if distro_id == "debian" or "debian" in id_like.split():
        return DebianHostPlatform()
    raise RuntimeError(
        f"unsupported host platform (os-release ID={distro_id!r}, ID_LIKE={id_like!r}); add a "
        f"HostPlatform subclass and a branch in for_host().")

