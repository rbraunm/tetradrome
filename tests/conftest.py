# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

from __future__ import annotations

import os
import tempfile

import pytest


@pytest.fixture(scope="session", autouse=True)
def _scheduler_calibration_store():
    """Keep the suite's benchmark figures apart from the user's."""
    previous = os.environ.get("TETRADROME_CACHE_DIR")
    os.environ["TETRADROME_CACHE_DIR"] = os.path.join(tempfile.gettempdir(),
                                                      "tetradrome-test-calibration")
    yield
    if previous is None:
        del os.environ["TETRADROME_CACHE_DIR"]
    else:
        os.environ["TETRADROME_CACHE_DIR"] = previous


def pytest_addoption(parser):
    parser.addoption(
        "--heavy",
        action="store_true",
        default=False,
        help="run heavy tiers that need real compute (labradorite/local), not the "
        "ephemeral sandbox: @pytest.mark.heavy tests, and the wider validation rosters.",
    )


# Below this the heavy tier would crawl on one CPU at a time.
_MIN_HEAVY_CORES = 4


def _core_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "heavy: needs real compute (labradorite/local); skipped unless --heavy is passed.",
    )
    if _heavy(config) and _core_count() < _MIN_HEAVY_CORES:
        raise pytest.UsageError(
            f"--heavy needs real parallel compute (>= {_MIN_HEAVY_CORES} cores); this "
            f"environment has {_core_count()}. Run it on labradorite or a capable local box."
        )


def _heavy(config) -> bool:
    return bool(config.getoption("--heavy"))


def pytest_collection_modifyitems(config, items):
    if _heavy(config):
        return
    skip = pytest.mark.skip(reason="heavy tier; pass --heavy to run (labradorite/local)")
    for item in items:
        if "heavy" in item.keywords:
            item.add_marker(skip)


# Imported when tests are collected, so collecting needs no KnotInfo.

_FLOER_MAX_N = {"default": 8, "heavy": 10}


def pytest_generate_tests(metafunc):
    if "floer_knot" not in metafunc.fixturenames:
        return
    from tetradrome.engines.floer import floer_roster
    from tetradrome.errors import BackendUnavailable

    max_n = _FLOER_MAX_N["heavy" if _heavy(metafunc.config) else "default"]
    try:
        roster = floer_roster(max_n)
    except BackendUnavailable:
        metafunc.parametrize(
            "floer_knot",
            [pytest.param(None, marks=pytest.mark.skip(reason="KnotInfo backend unavailable"))],
        )
        return
    metafunc.parametrize(
        "floer_knot", roster, ids=[f"{name}_n{n}" for name, n in roster]
    )


# Computed as one batch through the scheduler, so the knots share the machine.

def _selected_grids(request, fixture_name: str) -> dict:
    from tetradrome.engines.floer.grid import GridDiagram

    names = []
    for item in request.session.items:
        if fixture_name not in getattr(item, "fixturenames", ()):
            continue
        knot = getattr(item, "callspec", None) and item.callspec.params.get("floer_knot")
        if knot and knot[0] not in names:
            names.append(knot[0])
    return {name: GridDiagram.from_knotinfo(name) for name in names}


@pytest.fixture(scope="session")
def floer_hfk(request):
    """``(ranks by knot, failure text by knot)`` for the roster knots under test."""
    from tetradrome.engines.floer import hfk_hat_many

    return hfk_hat_many(_selected_grids(request, "floer_hfk"))


@pytest.fixture(scope="session")
def floer_tau(request):
    """``(tau by knot, failure text by knot)`` for the roster knots under test."""
    from tetradrome.engines.floer import tau_many

    return tau_many(_selected_grids(request, "floer_tau"))
