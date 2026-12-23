# SPDX-License-Identifier: Apache-2.0

import logging

import pytest

from tetradrome import calibrate
from tetradrome.scheduler import Calibration, Placement, calibration_store, detect_machine

# A kind missing here runs without a figure.
_KINDS = [
    "f2.reduce.bitint",
    "floer.generation_merge",
    "floer.generation_slice",
    "floer.histogram_slice",
    "floer.tau_levels",
    "floer.tau_merge",
    "floer.tau_rank",
    "floer.tau_slice",
    "invariant.alexander_polynomial",
    "invariant.alexander_polynomial_by_braid",
    "invariant.arf_invariant",
    "invariant.arf_invariant_by_braid",
    "invariant.bar_natan_scan_q",
    "invariant.bordered_complex",
    "invariant.bordered_hfk_hat",
    "invariant.bracket_scan",
    "invariant.conway_polynomial",
    "invariant.conway_polynomial_by_braid",
    "invariant.determinant",
    "invariant.determinant_by_braid",
    "invariant.homfly_scan",
    "invariant.kauffman_bracket",
    "invariant.kauffman_scan",
    "invariant.khovanov_cube_f2",
    "invariant.khovanov_cube_q",
    "invariant.khovanov_cube_z",
    "invariant.khovanov_scan_f2",
    "invariant.khovanov_scan_q",
    "invariant.khovanov_scan_z",
    "invariant.lee_quantum_filtration",
    "invariant.odd_khovanov_cube_z",
    "invariant.reduced_khovanov_cube_f2",
    "invariant.reduced_khovanov_cube_q",
    "invariant.reduced_khovanov_cube_z",
    "invariant.reduced_khovanov_scan_f2",
    "invariant.reduced_khovanov_scan_q",
    "invariant.reduced_khovanov_scan_z",
    "invariant.signature",
    "invariant.signature_by_braid",
    "invariant.signature_function",
    "invariant.signature_function_by_braid",
    "invariant.torsion_numbers",
    "invariant.torsion_numbers_by_braid",
]


@pytest.fixture(scope="module")
def machine():
    return detect_machine()


@pytest.fixture(scope="module")
def first_use(machine, tmp_path_factory):
    """One first use against an empty store: (directory, calibration, figures, log records)."""
    directory = tmp_path_factory.mktemp("first-use")
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    patch = pytest.MonkeyPatch()
    patch.setenv("TETRADROME_CACHE_DIR", str(directory))
    logging.getLogger("tetradrome.calibrate").addHandler(handler)
    try:
        calibration = Calibration()
        figures = calibrate.ensure(calibration, machine)
    finally:
        logging.getLogger("tetradrome.calibrate").removeHandler(handler)
        patch.undo()
    return directory, calibration, figures, records


def test_first_use_measures_every_kind_on_the_cpu(first_use):
    _, _, figures, _ = first_use
    assert [(entry["kind"], entry["device"]) for entry in figures["rates"]] == [
        (kind, "cpu") for kind in _KINDS]
    assert all(entry["seconds_per_unit"] >= 0 and entry["seconds_fixed"] >= 0
               and entry["seconds_per_unit"] + entry["seconds_fixed"] > 0
               for entry in figures["rates"])


def test_first_use_measures_each_worker_placement(first_use):
    _, _, figures, _ = first_use
    assert [entry["placement"] for entry in figures["overheads"]] == ["CPU_PINNED", "CPU_UNPINNED"]
    assert all(entry["seconds"] > 0 for entry in figures["overheads"])
    assert all(0 < entry["scheduler_seconds"] < entry["seconds"] for entry in figures["overheads"])


def test_fit_recovers_a_fixed_part_and_a_rate():
    points = [(cost, 0.002 + 0.0005 * cost) for cost in (1.0, 10.0, 100.0, 1000.0)]
    fixed, per_unit = calibrate.fit(points)
    assert fixed == pytest.approx(0.002)
    assert per_unit == pytest.approx(0.0005)


def test_fit_of_one_size_of_job_has_no_fixed_part():
    assert calibrate.fit([(4.0, 2.0), (4.0, 6.0)]) == (0.0, 1.0)


def test_fit_that_would_go_negative_falls_back_to_the_overall_rate():
    # Time falls as cost rises: no line with both parts non-negative describes it.
    assert calibrate.fit([(1.0, 3.0), (3.0, 1.0)]) == (0.0, 1.0)


def test_first_use_measures_starting_a_worker_apart_from_dispatching_to_one(first_use):
    _, _, figures, _ = first_use
    assert sorted(figures["worker"]) == ["context_vram", "ram_baseline", "start_seconds"]
    assert figures["worker"]["start_seconds"] > figures["overheads"][0]["seconds"]


def test_first_use_measures_sharing_a_core_for_every_kind_where_cores_have_two_threads(
        first_use, machine):
    _, _, figures, _ = first_use
    paired = any(len(core) >= 2 for node in machine.nodes for core in node.physical_cores)
    assert [entry["kind"] for entry in figures["sibling"]] == (_KINDS if paired else [])
    assert all(entry["factor"] > 0.5 for entry in figures["sibling"])


def test_first_use_says_it_is_measuring_and_why(first_use):
    _, _, _, records = first_use
    notices = [record.getMessage() for record in records if record.levelno == logging.WARNING]
    # A third notice, that the machine is under load, may ride along when it is; the first use must
    # still say it is measuring and why, and that it measured.
    measuring = [notice for notice in notices if "this machine has not been measured yet" in notice]
    assert measuring and "python -m tetradrome.calibrate" in measuring[0]
    assert any("Measured in" in notice for notice in notices)


def test_first_use_keeps_its_figures_and_plans_with_them(first_use, machine):
    directory, calibration, figures, _ = first_use
    assert calibration_store.read(machine, directory) == (figures, "")
    entry = next(entry for entry in figures["rates"] if entry["kind"] == "floer.generation_slice")
    assert calibration.predicted_time(1000.0, Placement.CPU_PINNED, "floer.generation_slice") == (
        entry["seconds_fixed"] + 1000.0 * entry["seconds_per_unit"])
    assert calibration.overhead(Placement.CPU_PINNED) == figures["overheads"][0]["seconds"]


def test_later_use_loads_without_measuring(first_use, machine, monkeypatch, caplog):
    directory, _, figures, _ = first_use
    monkeypatch.setenv("TETRADROME_CACHE_DIR", str(directory))
    with caplog.at_level(logging.INFO, logger="tetradrome.calibrate"):
        assert calibrate.ensure(Calibration(), machine) == figures
    assert caplog.records == []


from tetradrome.scheduler import Machine, NumaNode


def _four_core_machine():
    return Machine(nodes=(NumaNode(0, frozenset({0, 1, 2, 3}), 1 << 30),), gpus=(),
                   mem_cap_bytes=1 << 30)


def test_load_per_core_divides_the_one_minute_average_by_the_cores(monkeypatch):
    monkeypatch.setattr(calibrate.os, "getloadavg", lambda: (8.0, 4.0, 2.0), raising=False)
    assert calibrate._load_per_core(_four_core_machine()) == 2.0


def test_load_per_core_is_none_where_the_average_cannot_be_read(monkeypatch):
    def unavailable():
        raise OSError("not supported")
    monkeypatch.setattr(calibrate.os, "getloadavg", unavailable, raising=False)
    assert calibrate._load_per_core(_four_core_machine()) is None


import os
import threading
import time


@pytest.mark.skipif(os.name != "posix", reason="the measuring lock is POSIX only")
def test_the_measuring_lock_serializes_two_holders(tmp_path):
    events = []

    def hold(tag):
        with calibrate._measuring_lock(tmp_path):
            events.append(("enter", tag, time.perf_counter()))
            time.sleep(0.3)
            events.append(("exit", tag, time.perf_counter()))

    first = threading.Thread(target=hold, args=("a",))
    second = threading.Thread(target=hold, args=("b",))
    first.start()
    time.sleep(0.05)   # let the first thread take the lock before the second tries
    second.start()
    first.join()
    second.join()
    kinds = [kind for kind, _, _ in sorted(events, key=lambda event: event[2])]
    assert kinds == ["enter", "exit", "enter", "exit"]   # the critical sections do not overlap


def test_fit_model_keeps_a_linear_kind_linear():
    points = [(cost, 0.1 + 0.5 * cost) for cost in (1, 5, 10, 20)]
    fixed, per_unit, exponent = calibrate.fit_model(points)
    assert exponent == 1.0 and round(per_unit, 6) == 0.5 and round(fixed, 6) == 0.1


def test_fit_model_finds_a_superlinear_exponent():
    points = [(cost, 0.5 * cost ** 1.5) for cost in (1, 4, 9, 16, 25)]
    fixed, per_unit, exponent = calibrate.fit_model(points)
    assert abs(exponent - 1.5) < 0.02 and fixed == 0.0 and abs(per_unit - 0.5) < 0.02


def test_predicted_time_uses_the_cost_exponent():
    cal = Calibration()
    cal.fix({"sibling": [], "overheads": [],
             "rates": [{"kind": "p", "device": "cpu", "seconds_fixed": 0.0,
                        "seconds_per_unit": 0.5, "seconds_exponent": 1.5}]})
    assert cal.predicted_time(4, Placement.CPU_PINNED, "p") == 0.5 * 4 ** 1.5


def test_predicted_time_without_an_exponent_is_linear():
    # figures from before the exponent existed read as linear, unchanged.
    cal = Calibration()
    cal.fix({"sibling": [], "overheads": [],
             "rates": [{"kind": "k", "device": "cpu", "seconds_fixed": 0.1,
                        "seconds_per_unit": 0.5}]})
    assert cal.predicted_time(10, Placement.CPU_PINNED, "k") == 0.1 + 0.5 * 10
