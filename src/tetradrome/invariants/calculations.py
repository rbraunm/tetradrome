# SPDX-License-Identifier: Apache-2.0

"""What computes each invariant: the calculation to run and what to read from its result."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from math import comb, factorial
from operator import itemgetter
from typing import Any

from ..backends import knotinfo_backend
from ..diagrams import NormalizedDiagram, build
from ..diagrams.braiding import braid_from_pd
from ..diagrams.links import component_count
from ..diagrams.morse import MorseSource, morse_diagram
from ..diagrams.reduction import reduced
from ..errors import TetradromeError
from ..engines import bordered, floer, khovanov
from ..engines.floer import grid_store
from ..engines.khovanov import odd, scan
from ..scheduler import ComputePath, Job, JobGraph, Placement, run_to_result
from . import jones, link_form, seifert, skein_polynomials
from .branched_covers import torsion_numbers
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
    "torsion_numbers": torsion_numbers,
}
# calculation: (function of the PD code, bytes per resolution state). The bytes are measured on
# knots of 8 to 10 crossings; over Q the entries are fractions.
_CUBE = {
    "kauffman_bracket": (jones.jones_polynomial, 2048),
    "khovanov_cube_f2": (khovanov.khovanov_homology, 2048),
    "khovanov_cube_q": (khovanov.khovanov_homology_q, 40 * 1024),
    "khovanov_cube_z": (khovanov.khovanov_homology_z, 40 * 1024),
    "reduced_khovanov_cube_f2": (khovanov.reduced_khovanov_homology, 2048),
    "reduced_khovanov_cube_q": (khovanov.reduced_khovanov_homology_q, 40 * 1024),
    "reduced_khovanov_cube_z": (khovanov.reduced_khovanov_homology_z, 40 * 1024),
    "lee_quantum_filtration": (khovanov.rasmussen_s, 40 * 1024),
    "odd_khovanov_cube_z": (odd.reduced_odd_khovanov, 16 * 1024),
}


def _strands(width: int) -> float:
    return 2.0 ** width


def _matchings(width: int) -> float:
    return 3.0 ** (width / 2)


# The number of pairings a skein scan keeps at a level; engines.skein says which.
def _planar_pairings(width: int) -> int:
    return comb(width, width // 2) // (width // 2 + 1)


def _oriented_pairings(width: int) -> int:
    return factorial(width // 2)


def _pairings(width: int) -> int:
    return factorial(width) // (2 ** (width // 2) * factorial(width // 2))


# calculation: (function of the Morse presentation, units at a level of some width, bytes per
# unit). Measured on knots of 9 to 13 crossings.
_MORSE = {
    "bordered_hfk_hat": (bordered.hfk_hat, _strands, 7 * 1024),
    "bordered_complex": (bordered.complex_invariants, _strands, 6 * 1024),
    "khovanov_scan_f2": (partial(scan.khovanov_ranks, characteristic=2), _matchings, 4 * 1024),
    "khovanov_scan_q": (partial(scan.khovanov_ranks, characteristic=None), _matchings, 4 * 1024),
    "khovanov_scan_z": (scan.integral_khovanov, _matchings, 4 * 1024),
    "reduced_khovanov_scan_f2": (
        partial(scan.khovanov_ranks, characteristic=2, reduced=True), _matchings, 4 * 1024),
    "reduced_khovanov_scan_q": (
        partial(scan.khovanov_ranks, characteristic=None, reduced=True), _matchings, 4 * 1024),
    "reduced_khovanov_scan_z": (
        partial(scan.integral_khovanov, reduced=True), _matchings, 4 * 1024),
    "bar_natan_scan_q": (partial(scan.rasmussen_s, characteristic=None), _matchings, 4 * 1024),
    "bracket_scan": (jones.jones_by_scan, _planar_pairings, 4 * 1024),
    "homfly_scan": (skein_polynomials.homfly_polynomial, _oriented_pairings, 8 * 1024),
    "kauffman_scan": (skein_polynomials.kauffman_polynomial, _pairings, 8 * 1024),
}
# The polynomials: no chain complex, so no d^2 to check.
_POLYNOMIAL = {"kauffman_bracket", "bracket_scan", "homfly_scan", "kauffman_scan"}
_GRID = {"grid_hfk_hat": floer.hfk_hat, "grid_filtered_tau": floer.tau}
# A link's determinant and signature from the braid-closure Seifert matrix (its V - V^T is not
# unimodular, so the knot path's reduction does not apply).
_LINK_FORM = {"determinant": link_form.determinant, "signature": link_form.signature}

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
    "integral_khovanov_homology": {"scan": ("khovanov_scan_z", "khovanov_scan_z", _itself),
                                   "cube": ("khovanov_cube_z", "khovanov_cube_z", _itself)},
    "khovanov_width": {"scan": ("khovanov_scan_z", "khovanov_scan_z_width", _width)},
    "reduced_khovanov_homology": {
        "scan": ("reduced_khovanov_scan_f2", "reduced_khovanov_scan_f2", _itself),
        "cube": ("reduced_khovanov_cube_f2", "reduced_khovanov_cube_f2", _itself)},
    "reduced_rational_khovanov_homology": {
        "scan": ("reduced_khovanov_scan_q", "reduced_khovanov_scan_q", _itself),
        "cube": ("reduced_khovanov_cube_q", "reduced_khovanov_cube_q", _itself)},
    "reduced_integral_khovanov_homology": {
        "scan": ("reduced_khovanov_scan_z", "reduced_khovanov_scan_z", _itself),
        "cube": ("reduced_khovanov_cube_z", "reduced_khovanov_cube_z", _itself)},
    "reduced_integral_odd_khovanov_homology": {
        "cube": ("odd_khovanov_cube_z", "odd_khovanov_cube_z", _itself)},
    "rasmussen_s": {"scan": ("bar_natan_scan_q", "bar_natan_scan_q", _itself),
                    "cube": ("lee_quantum_filtration", "lee_quantum_filtration", _itself)},
    "jones_polynomial": {"scan": ("bracket_scan", "bracket_scan", _itself),
                         "cube": ("kauffman_bracket", "kauffman_bracket", _itself)},
    "homfly_polynomial": {"scan": ("homfly_scan", "homfly_scan", _itself)},
    "kauffman_polynomial": {"scan": ("kauffman_scan", "kauffman_scan", _itself)},
    "q_polynomial": {"scan": ("kauffman_scan", "kauffman_scan_q",
                              skein_polynomials.q_from_kauffman)},
    **{invariant: {"diagram": (invariant, "seifert_form", _itself),
                   "braid": (f"{invariant}_by_braid", "seifert_form_by_braid", _itself)}
       for invariant in _SEIFERT},
}
ENGINES = ("auto", *dict.fromkeys(engine for engines in _ENGINES.values() for engine in engines))

# Invariants whose cube engine computes the genuine link invariant, so a link routes to it when
# auto would otherwise pick the knot-only scan engine. Knot-only invariants (rasmussen_s and the
# Floer family) are absent: on a link they refuse rather than return a meaningless value.
_LINK_CAPABLE_CUBE = {"khovanov_homology", "rational_khovanov_homology", "jones_polynomial",
                      "integral_khovanov_homology", "reduced_khovanov_homology",
                      "reduced_rational_khovanov_homology", "reduced_integral_khovanov_homology"}

# What a pre-warmed worker holds before the calculation, as measured.
_WORKER_BASE_BYTES = 26 * 2**20
_SEIFERT_ENTRY_BYTES = 256


def _seifert_run(inputs, deps):
    invariant, pd_code, by_braid = inputs
    if by_braid:
        matrix = seifert.seifert_matrix_from_braid(braid_from_pd(pd_code))
    else:
        matrix = seifert.seifert_matrix_from_pd(reduced(pd_code))
    return _SEIFERT[invariant](seifert.nonsingular(matrix))


def _link_form_run(inputs, deps):
    invariant, pd_code, braid = inputs
    word = braid if braid is not None else braid_from_pd(pd_code)
    return _LINK_FORM[invariant](word)


def _link_form_job(invariant: str, pd_code, braid) -> Job:
    size = max(len(pd_code), 1)
    return _job(f"{invariant}_link", _link_form_run, (invariant, pd_code, braid),
                cost=float(size ** 3), working_bytes=size * size * _SEIFERT_ENTRY_BYTES)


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


def _seifert_job(calculation: str, pd_code) -> Job:
    invariant = calculation.removesuffix("_by_braid")
    by_braid = calculation != invariant
    # The matrix is narrower than the diagram has crossings; braiding about doubles those.
    size = len(pd_code) * (2 if by_braid else 1)
    return _job(calculation, _seifert_run, (invariant, pd_code, by_braid),
                cost=float(size ** 3), working_bytes=size * size * _SEIFERT_ENTRY_BYTES)


def _cube_job(calculation: str, pd_code) -> Job:
    states = 2 ** len(pd_code)
    return _job(calculation, _cube_run, (calculation, pd_code),
                cost=float(states), working_bytes=states * _CUBE[calculation][1])


def _grid_source_run(inputs, deps):
    pd_code = inputs
    return grid_store.knot_grid(pd_code)


def _grid_source_job(pd_code) -> Job:
    """Building a knot's Floer grid, as a scheduled job rather than caller-side work."""
    size = len(pd_code)
    return _job("grid_source", _grid_source_run, pd_code,
                cost=float(size ** 2), working_bytes=(size + 1) * (size + 1) * _SEIFERT_ENTRY_BYTES)


def _morse_job(calculation: str, morse) -> Job:
    _, growth, unit_bytes = _MORSE[calculation]
    units = sum(map(growth, morse.widths()))
    return _job(calculation, _morse_run, (calculation, morse),
                cost=units, working_bytes=int(units * unit_bytes))


# Six crossings: between the smallest table knots and those whose cube takes most of a second.
_BENCHMARK_KNOT = "6_2"


def _seifert_calculations() -> list[str]:
    return [invariant + route for invariant in _SEIFERT for route in ("", "_by_braid")]


def benchmark(run) -> None:
    """Every one-job calculation on one knot, for ``tetradrome.calibrate``."""
    knot = build.from_name(_BENCHMARK_KNOT)
    morse = morse_diagram(reduced(knot.pd_code))
    jobs = [_seifert_job(calculation, knot.pd_code) for calculation in _seifert_calculations()]
    jobs += [_cube_job(calculation, knot.pd_code) for calculation in _CUBE]
    jobs += [_morse_job(calculation, morse) for calculation in _MORSE]
    for job in jobs:
        run(JobGraph([job]), job.key)


def supported() -> list[str]:
    """Every invariant name compute() accepts."""
    return sorted(_ENGINES)


def _numerical_libraries() -> tuple[str, ...]:
    from ..engines.floer.differential_jit import HAVE_NUMBA

    return ("numpy", "numba") if HAVE_NUMBA else ("numpy",)


def _d_squared(calculation: str) -> str:
    return "not_applicable" if calculation in _POLYNOMIAL else "pass"


def _engine_for(invariant: str, engine: str) -> str:
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}.")
    engines = list(_ENGINES[invariant])
    if engine == "auto":
        return engines[0]
    if engine not in engines:
        raise ValueError(f"the {engine} engine does not compute {invariant}; it comes from: "
                         f"{', '.join(engines)}.")
    return engine


def plan(knot: NormalizedDiagram, invariant: str, engine: str = "auto") -> Plan:
    if invariant not in supported():
        raise ValueError(f"compute does not support {invariant!r}; supported: {supported()}")
    chosen = _engine_for(invariant, engine)
    if invariant in _LINK_FORM and component_count(knot.pd_code) > 1:
        # A link's determinant and signature come from the braid-closure Seifert matrix; link_form
        # reads them from the full symmetrized form, since the knot path's unimodular reduction of
        # V - V^T does not hold for a link. The braid is the one the link was given as, or one
        # Vogel's algorithm builds from its diagram. The signature is of the diagram's own
        # orientation, which need not be the one a table names.
        return Plan(invariant, "link_seifert_form",
                    "braid_word" if knot.braid is not None else "pd_code",
                    job=_link_form_job(invariant, reduced(knot.pd_code), knot.braid), read=_itself)
    if invariant in _SEIFERT and component_count(knot.pd_code) > 1:
        # The remaining Seifert-form invariants are read from the knot Seifert matrix, built from the
        # one-component labelling; they are not defined here for a link. Its multivariable Alexander
        # polynomial is multivariable_alexander, and its determinant and signature compute does give.
        raise TetradromeError(
            f"{invariant} of a link is not computed on the compute surface: the Seifert-form engine "
            f"is knot-only. Use multivariable_alexander for a link's Alexander polynomial; its "
            f"determinant and signature compute does give a link.")
    if (engine == "auto" and chosen == "scan" and invariant in _LINK_CAPABLE_CUBE
            and component_count(knot.pd_code) > 1):
        chosen = "cube"   # the scan engine orients one component; a link goes through the cube
    if (engine == "auto" and invariant == "knot_floer_homology"
            and component_count(knot.pd_code) > 1):
        chosen = "grid"   # the bordered engine is knot-only; a link's HFK-hat comes from the grid
    diagram_input = "braid_word" if knot.source_notation == "braid_word" else "pd_code"

    calculation, method, read = _ENGINES[invariant][chosen]
    choice = None
    if len(_ENGINES[invariant]) > 1:
        choice = "automatic" if engine == "auto" else "named"
    if invariant in _SEIFERT:
        return Plan(invariant, method, diagram_input, job=_seifert_job(calculation, knot.pd_code),
                    read=read, engine_choice=choice)
    if calculation in _CUBE:
        return Plan(invariant, method, diagram_input, job=_cube_job(calculation, knot.pd_code),
                    read=read, engine_choice=choice,
                    d_squared=_d_squared(calculation))
    if calculation in _MORSE:
        diagram = reduced(knot.pd_code)
        morse = morse_diagram(diagram)
        return Plan(invariant, method, diagram_input, job=_morse_job(calculation, morse),
                    read=read, d_squared=_d_squared(calculation),
                    presentation=MorseSource(diagram, morse),
                    engine_choice=choice)
    grid_job = _grid_source_job(knot.pd_code)
    located = run_to_result(JobGraph([grid_job]), grid_job.key)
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
