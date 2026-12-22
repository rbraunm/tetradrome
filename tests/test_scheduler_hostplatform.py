# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

import pytest

from tetradrome.scheduler.hostplatform import (
    DebianHostPlatform,
    UbuntuHostPlatform,
    WindowsHostPlatform,
    for_host,
    parse_cgroup_limit,
    group_siblings,
    parse_cpulist,
    parse_meminfo_total,
    parse_node_meminfo_total,
    tightest_ceiling,
)


def test_parse_cpulist_ranges_and_singletons():
    assert parse_cpulist("0-3,8,12-13") == frozenset({0, 1, 2, 3, 8, 12, 13})


def test_parse_cpulist_single():
    assert parse_cpulist("5") == frozenset({5})


def test_parse_cpulist_empty():
    assert parse_cpulist("") == frozenset()
    assert parse_cpulist("  \n") == frozenset()


def test_parse_cpulist_dedupes_overlap():
    assert parse_cpulist("0-2,1-3") == frozenset({0, 1, 2, 3})


def test_parse_node_meminfo_total():
    text = "Node 0 MemTotal:       16384 kB\nNode 0 MemFree:        4096 kB\n"
    assert parse_node_meminfo_total(text) == 16384 * 1024


def test_parse_node_meminfo_total_missing_raises():
    with pytest.raises(ValueError):
        parse_node_meminfo_total("Node 0 MemFree: 4096 kB\n")


def test_parse_meminfo_total():
    assert parse_meminfo_total("MemTotal:  32768 kB\nMemFree: 1024 kB\n") == 32768 * 1024


def test_parse_cgroup_limit_real_value():
    assert parse_cgroup_limit("200\n") == 200


def test_parse_cgroup_limit_max_is_none():
    assert parse_cgroup_limit("max\n") is None


def test_tightest_ceiling_container_cap_binds():
    # In a container /sys shows the host's 300; /proc/meminfo shows the 200 cap.
    assert tightest_ceiling(physical_total_bytes=300, meminfo_total_bytes=200,
                            cgroup_limit_bytes=200) == 200


def test_tightest_ceiling_meminfo_binds_without_cgroup():
    assert tightest_ceiling(physical_total_bytes=300, meminfo_total_bytes=200,
                            cgroup_limit_bytes=None) == 200


def test_tightest_ceiling_bare_metal_is_physical():
    assert tightest_ceiling(physical_total_bytes=300, meminfo_total_bytes=300,
                            cgroup_limit_bytes=None) == 300


def test_tightest_ceiling_cgroup_sentinel_dropped_by_min():
    # cgroup v1's 'unlimited' is a number far above physical RAM.
    assert tightest_ceiling(physical_total_bytes=300, meminfo_total_bytes=300,
                            cgroup_limit_bytes=9223372036854771712) == 300


def test_for_host_picks_the_right_platform():
    import sys
    platform = for_host()
    if sys.platform == "win32":
        assert isinstance(platform, WindowsHostPlatform)
    else:
        assert isinstance(platform, UbuntuHostPlatform)
        assert platform.name in ("ubuntu", "debian")


def test_windows_platform_constructs_and_names_itself_anywhere():
    assert WindowsHostPlatform().name == "windows"


def test_windows_platform_primitives_on_windows():
    import os
    import sys
    if sys.platform != "win32":
        pytest.skip("windows primitives run on windows")
    platform = WindowsHostPlatform()
    nodes = platform.nodes()
    assert len(nodes) >= 1
    assert all(node.cores for node in nodes)
    assert platform.mem_cap_bytes(sum(n.ram_bytes for n in nodes)) > 0
    assert platform.private_bytes(os.getpid()) > 0
    assert platform.private_bytes(2 ** 31) is None
    platform.pin(nodes[0].cores)


def test_debian_is_the_ubuntu_shim_but_names_itself_debian():
    platform = DebianHostPlatform()
    assert isinstance(platform, UbuntuHostPlatform)
    assert platform.name == "debian"
    assert UbuntuHostPlatform().name == "ubuntu"


def test_ubuntu_platform_topology_and_primitives():
    import os
    import sys
    if sys.platform == "win32":
        pytest.skip("ubuntu platform test runs on linux")
    platform = UbuntuHostPlatform()
    nodes = platform.nodes()
    assert len(nodes) >= 1
    assert all(node.cores for node in nodes)
    assert platform.mem_cap_bytes(sum(n.ram_bytes for n in nodes)) > 0
    assert platform.private_bytes(os.getpid()) > 0
    assert platform.private_bytes(2 ** 31) is None
    platform.pin(os.sched_getaffinity(0))


def test_group_siblings_pairs_hyperthreads_lowest_cpu_first():
    siblings_of = {28: frozenset({28, 72}), 72: frozenset({28, 72}),
                   30: frozenset({30, 74}), 74: frozenset({30, 74}), 5: frozenset({5})}
    assert group_siblings(siblings_of) == (
        frozenset({5}), frozenset({28, 72}), frozenset({30, 74}))
