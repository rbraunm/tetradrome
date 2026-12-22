# SPDX-License-Identifier: Apache-2.0

"""What computes each invariant: the calculation to run and what to read from its result."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from operator import itemgetter
from typing import Any

from ..backends import knotinfo_backend
from ..diagrams import NormalizedDiagram, build
from ..diagrams.braiding import braid_from_pd
from ..diagrams.morse import MorseSource, morse_diagram
from ..diagrams.reduction import reduced
from ..engines import bordered, floer, khovanov
from ..engines.floer import grid_store
from ..engines.khovanov import scan
from ..scheduler import ComputePath, Job, JobGraph, Placement
from . import jones, seifert
from .signature_function import signature_function

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Plan:
    """How one invariant of one knot is calculated."""

    invariant: str
    method: str
    inputs: str
    # The calculation: one job, or a function that schedules graphs of its own.
    job: Job | None = None
    run: Callable[[], Any] | None = None
    # The value, from the calculation's result.
    read: Callable[[Any], Any] | None = None
    d_squared: str = "not_applicable"
    libraries: tuple[str, ...] = ()
    presentation: Any = None
    engine_choice: str | None = None


def _itself(result):
    return result


def _genus(ranks: dict) -> int:
    # HFK detects the genus.
    return max(alexander for _, alexander in ranks)


def _fibered(ranks: dict) -> bool:
    # HFK detects fibred knots: rank one in the top Alexander grading.
    top = _genus(ranks)
    return sum(rank for (_, alexander), rank in ranks.items() if alexander == top) == 1


def _width(groups: dict) -> int:
    """The number of diagonals q - 2 h that carry homology, torsion included."""
    diagonals = {q - 2 * h for h, q in groups}
    return (max(diagonals) - min(diagonals)) // 2 + 1


_SEIFERT = {
    "determinant": seifert.determinant,
    "signature": seifert.signature,
    "alexander_polynomial": seifert.alexander_polynomial,
    "conway_polynomial": seifert.conway_polynomial,
    "arf_invariant": seifert.arf_invariant,
    "signature_function": signature_function,
}
# calculation: (function of the PD code, bytes per resolution state). The bytes are measured on
# knots of 8 to 10 crossings; over Q the entries are fractions.
_CUBE = {
    "kauffman_bracket": (jones.jones_polynomial, 2048),
    "khovanov_cube_f2": (khovanov.khovanov_homology, 2048),
    "khovanov_cube_q": (khovanov.khovanov_homology_q, 40 * 1024),
    "lee_quantum_filtration": (khovanov.rasmussen_s, 40 * 1024),
}
# calculation: (function of the Morse presentation, growth, bytes per unit), a unit being
# growth^width summed over the levels. Measured on knots of 9 to 13 crossings.
_MORSE = {
    "bordered_hfk_hat": (bordered.hfk_hat, 2, 7 * 1024),
    "bordered_complex": (bordered.complex_invariants, 2, 6 * 1024),
    "khovanov_scan_f2": (partial(scan.khovanov_ranks, characteristic=2), 3 ** 0.5, 4 * 1024),
    "khovanov_scan_q": (partial(scan.khovanov_ranks, characteristic=None), 3 ** 0.5, 4 * 1024),
    "khovanov_scan_z": (scan.integral_khovanov, 3 ** 0.5, 4 * 1024),
    "reduced_khovanov_scan_f2": (
        partial(scan.khovanov_ranks, characteristic=2, reduced=True), 3 ** 0.5, 4 * 1024),
    "reduced_khovanov_scan_q": (
        partial(scan.khovanov_ranks, characteristic=None, reduced=True), 3 ** 0.5, 4 * 1024),
    "reduced_khovanov_scan_z": (
        partial(scan.integral_khovanov, reduced=True), 3 ** 0.5, 4 * 1024),
    "bar_natan_scan_q": (partial(scan.rasmussen_s, characteristic=None), 3 ** 0.5, 4 * 1024),
}
_GRID = {"grid_hfk_hat": floer.hfk_hat, "grid_filtered_tau": floer.tau}

# invariant: {engine: (calculation, method, reading)}, the default engine first.
_ENGINES = {
    "knot_floer_homology": {"bordered": ("bordered_hfk_hat", "bordered_hfk_hat", _itself),
                            "grid": ("grid_hfk_hat", "grid_hfk_hat", _itself)},
    "three_genus": {"bordered": ("bordered_hfk_hat", "bordered_hfk_genus", _genus),
                    "grid": ("grid_hfk_hat", "grid_hfk_genus", _genus)},
    "fibered": {"bordered": ("bordered_hfk_hat", "bordered_hfk_fibered", _fibered),
                "grid": ("grid_hfk_hat", "grid_hfk_fibered", _fibered)},
    "ozsvath_szabo_tau": {
        "bordered": ("bordered_complex", "bordered_complex_tau", itemgetter("tau")),
        "grid": ("grid_filtered_tau", "grid_filtered_tau", _itself)},
    "nu": {"bordered": ("bordered_complex", "bordered_complex_nu", itemgetter("nu"))},
    "epsilon": {"bordered": ("bordered_complex", "bordered_complex_epsilon",
                             itemgetter("epsilon"))},
    "l_space_knot": {"bordered": ("bordered_complex", "bordered_complex_l_space",
                                  itemgetter("l_space"))},
    "khovanov_homology": {"scan": ("khovanov_scan_f2", "khovanov_scan_f2", _itself),
                          "cube": ("khovanov_cube_f2", "khovanov_cube_f2", _itself)},
    "rational_khovanov_homology": {"scan": ("khovanov_scan_q", "khovanov_scan_q", _itself),
                                   "cube": ("khovanov_cube_q", "khovanov_cube_q", _itself)},
    "integral_khovanov_homology": {"scan": ("khovanov_scan_z", "khovanov_scan_z", _itself)},
    "khovanov_width": {"scan": ("khovanov_scan_z", "khovanov_scan_z_width", _width)},
    "reduced_khovanov_homology": {
        "scan": ("reduced_khovanov_scan_f2", "reduced_khovanov_scan_f2", _itself)},
    "reduced_rational_khovanov_homology": {
        "scan": ("reduced_khovanov_scan_q", "reduced_khovanov_scan_q", _itself)},
    "reduced_integral_khovanov_homology": {
        "scan": ("reduced_khovanov_scan_z", "reduced_khovanov_scan_z", _itself)},
    "rasmussen_s": {"scan": ("bar_natan_scan_q", "bar_natan_scan_q", _itself),
                    "cube": ("lee_quantum_filtration", "lee_quantum_filtration", _itself)},
    "jones_polynomial": {"cube": ("kauffman_bracket", "kauffman_bracket", _itself)},
}
ENGINES = ("auto", *dict.fromkeys(engine for engines in _ENGINES.values() for engine in engines))

# What a pre-warmed worker holds before the calculation, as measured.
_WORKER_BASE_BYTES = 26 * 2**20
_SEIFERT_ENTRY_BYTES = 256


def _seifert_run(inputs, deps):
    invariant, pd_code, braid = inputs
    word = braid_from_pd(pd_code) if braid is None else braid
    return _SEIFERT[invariant](seifert.nonsingular(seifert.seifert_matrix_from_braid(word)))


def _cube_run(inputs, deps):
    calculation, pd_code = inputs
    return _CUBE[calculation][0](pd_code)


def _morse_run(inputs, deps):
    calculation, morse = inputs
    return _MORSE[calculation][0](morse)


def _job(name: str, run, inputs, cost: float, working_bytes: int) -> Job:
    """One calculation as a job that can run in this process or in a worker."""
    return Job(
        key=(name,), run=run, inputs=inputs, kind=f"invariant.{name}", cost=cost,
        paths=(ComputePath(Placement.INLINE, cores=1, ram_bytes=working_bytes),
               ComputePath(Placement.CPU_PINNED, cores=1,
                           ram_bytes=_WORKER_BASE_BYTES + working_bytes)),
    )


def _seifert_job(invariant: str, knot: NormalizedDiagram) -> Job:
    # Braiding a diagram about doubles its crossings, and the Seifert matrix is no wider.
    size = len(knot.braid) if knot.braid is not None else 2 * len(knot.pd_code)
    return _job(invariant, _seifert_run, (invariant, knot.pd_code, knot.braid),
                cost=float(size ** 3), working_bytes=size * size * _SEIFERT_ENTRY_BYTES)


def _cube_job(calculation: str, pd_code) -> Job:
    states = 2 ** len(pd_code)
    return _job(calculation, _cube_run, (calculation, pd_code),
                cost=float(states), working_bytes=states * _CUBE[calculation][1])


def _morse_job(calculation: str, morse) -> Job:
    _, growth, unit_bytes = _MORSE[calculation]
    units = sum(growth ** width for width in morse.widths())
    return _job(calculation, _morse_run, (calculation, morse),
                cost=units, working_bytes=int(units * unit_bytes))


# Six crossings: between the smallest table knots and those whose cube takes most of a second.
_BENCHMARK_KNOT = "6_2"


def benchmark(run) -> None:
    """Every one-job calculation on one knot, for ``tetradrome.calibrate``."""
    knot = build.from_name(_BENCHMARK_KNOT)
    morse = morse_diagram(reduced(knot.pd_code))
    jobs = [_seifert_job(invariant, knot) for invariant in _SEIFERT]
    jobs += [_cube_job(calculation, knot.pd_code) for calculation in _CUBE]
    jobs += [_morse_job(calculation, morse) for calculation in _MORSE]
    for job in jobs:
        run(JobGraph([job]), job.key)


def supported() -> list[str]:
    """Every invariant name compute() accepts."""
    return sorted([*_SEIFERT, *_ENGINES])


def _numerical_libraries() -> tuple[str, ...]:
    from ..engines.floer.differential_jit import HAVE_NUMBA

    return ("numpy", "numba") if HAVE_NUMBA else ("numpy",)


def _engine_for(invariant: str, engine: str) -> str:
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}.")
    engines = list(_ENGINES.get(invariant, ()))
    if engine == "auto":
        return engines[0] if engines else "auto"
    if engine not in engines:
        have = ", ".join(engines) if engines else "the Seifert form alone"
        raise ValueError(f"the {engine} engine does not compute {invariant}; it comes from: {have}.")
    return engine


def plan(knot: NormalizedDiagram, invariant: str, engine: str = "auto") -> Plan:
    if invariant not in supported():
        raise ValueError(f"compute does not support {invariant!r}; supported: {supported()}")
    chosen = _engine_for(invariant, engine)
    diagram_input = "braid_word" if knot.source_notation == "braid_word" else "pd_code"

    if invariant in _SEIFERT:
        return Plan(invariant, "seifert_form_from_braid", diagram_input,
                    job=_seifert_job(invariant, knot), read=_itself)

    calculation, method, read = _ENGINES[invariant][chosen]
    choice = None
    if len(_ENGINES[invariant]) > 1:
        choice = "automatic" if engine == "auto" else "named"
    if calculation in _CUBE:
        return Plan(invariant, method, diagram_input, job=_cube_job(calculation, knot.pd_code),
                    read=read, engine_choice=choice,
                    d_squared="not_applicable" if calculation == "kauffman_bracket" else "pass")
    if calculation in _MORSE:
        diagram = reduced(knot.pd_code)
        morse = morse_diagram(diagram)
        return Plan(invariant, method, diagram_input, job=_morse_job(calculation, morse),
                    read=read, d_squared="pass", presentation=MorseSource(diagram, morse),
                    engine_choice=choice)
    located = grid_store.knot_grid(knot.pd_code)
    _warn_if_larger_than_known(knot, invariant, located)
    return Plan(invariant, method, diagram_input, run=lambda: _GRID[calculation](located.grid),
                read=read, libraries=_numerical_libraries(), presentation=located,
                engine_choice=choice)


def _warn_if_larger_than_known(knot, invariant, located) -> None:
    if knot.identity is None:
        return
    smallest_known = len(knotinfo_backend.grid_notation(knot.identity)) // 2
    if located.size > smallest_known:
        logger.warning(
            "%s: the grid built for %s has %d rows; KnotInfo records one of %d, so this "
            "calculation does more work than the knot needs.",
            invariant, knot.identity, located.size, smallest_known)
