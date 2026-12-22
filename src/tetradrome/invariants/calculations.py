# SPDX-License-Identifier: Apache-2.0

"""What computes each invariant: the calculation to run and what to read from its result."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from operator import itemgetter
from typing import Any

from ..backends import knotinfo_backend
from ..diagrams import NormalizedDiagram, build
from ..diagrams.morse import morse_diagram
from ..diagrams.reduction import reduced
from ..engines import bordered, floer, khovanov
from ..engines.floer import grid_store
from ..errors import UnknownKnot
from ..scheduler import ComputePath, Job, JobGraph, Placement
from . import jones, seifert

logger = logging.getLogger(__name__)

ENGINES = ("auto", "grid", "bordered")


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


_SEIFERT = {
    "determinant": seifert.determinant,
    "signature": seifert.signature,
    "alexander_polynomial": seifert.alexander_polynomial,
}
_CUBE = {
    "jones_polynomial": (jones.jones_polynomial, "kauffman_bracket", "not_applicable"),
    "khovanov_homology": (khovanov.khovanov_homology, "khovanov_cube_f2", "pass"),
    "rational_khovanov_homology": (khovanov.khovanov_homology_q, "khovanov_cube_q", "pass"),
    "rasmussen_s": (khovanov.rasmussen_s, "lee_quantum_filtration", "pass"),
}
# invariant: (what the job computes, method, reading)
_BORDERED = {
    "knot_floer_homology": (bordered.hfk_hat, "bordered_hfk_hat", _itself),
    "three_genus": (bordered.hfk_hat, "bordered_hfk_genus", _genus),
    "fibered": (bordered.hfk_hat, "bordered_hfk_fibered", _fibered),
    "ozsvath_szabo_tau": (bordered.complex_invariants, "bordered_complex_tau", itemgetter("tau")),
    "nu": (bordered.complex_invariants, "bordered_complex_nu", itemgetter("nu")),
    "epsilon": (bordered.complex_invariants, "bordered_complex_epsilon", itemgetter("epsilon")),
    "l_space_knot": (bordered.complex_invariants, "bordered_complex_l_space",
                     itemgetter("l_space")),
}
_GRID = {
    "knot_floer_homology": (floer.hfk_hat, "grid_hfk_hat", _itself),
    "three_genus": (floer.hfk_hat, "grid_hfk_genus", _genus),
    "fibered": (floer.hfk_hat, "grid_hfk_fibered", _fibered),
    "ozsvath_szabo_tau": (floer.tau, "grid_filtered_tau", _itself),
}

# What a pre-warmed worker holds before the calculation, as measured.
_WORKER_BASE_BYTES = 26 * 2**20
# Bytes per resolution state, measured on knots of 8 to 10 crossings; over Q the entries are
# fractions.
_CUBE_STATE_BYTES = {
    "jones_polynomial": 2048,
    "khovanov_homology": 2048,
    "rational_khovanov_homology": 40 * 1024,
    "rasmussen_s": 40 * 1024,
}
_SEIFERT_ENTRY_BYTES = 256
# Bytes per unit of 2^width, measured on knots of 9 to 12 crossings.
_BORDERED_UNIT_BYTES = {bordered.hfk_hat: 6 * 1024, bordered.complex_invariants: 6 * 1024}


def _seifert_run(inputs, deps):
    invariant, braid = inputs
    return _SEIFERT[invariant](seifert.seifert_matrix_from_braid(braid))


def _cube_run(inputs, deps):
    invariant, pd_code = inputs
    return _CUBE[invariant][0](pd_code)


def _bordered_run(inputs, deps):
    compute, morse = inputs
    return compute(morse)


def _job(name: str, run, inputs, cost: float, working_bytes: int) -> Job:
    """One calculation as a job that can run in this process or in a worker."""
    return Job(
        key=(name,), run=run, inputs=inputs, kind=f"invariant.{name}", cost=cost,
        paths=(ComputePath(Placement.INLINE, cores=1, ram_bytes=working_bytes),
               ComputePath(Placement.CPU_PINNED, cores=1,
                           ram_bytes=_WORKER_BASE_BYTES + working_bytes)),
    )


def _seifert_job(invariant: str, braid) -> Job:
    strands = max((abs(generator) for generator in braid), default=0) + 1
    size = len(braid) + strands  # the Seifert matrix is at most this wide
    return _job(invariant, _seifert_run, (invariant, tuple(braid)),
                cost=float(size ** 3), working_bytes=size * size * _SEIFERT_ENTRY_BYTES)


def _cube_job(invariant: str, pd_code) -> Job:
    states = 2 ** len(pd_code)
    return _job(invariant, _cube_run, (invariant, pd_code),
                cost=float(states), working_bytes=states * _CUBE_STATE_BYTES[invariant])


def _bordered_job(compute, morse) -> Job:
    units = sum(2 ** width for width in morse.widths())
    return _job(f"bordered_{compute.__name__}", _bordered_run, (compute, morse),
                cost=float(units), working_bytes=units * _BORDERED_UNIT_BYTES[compute])


# Six crossings: between the smallest table knots and those whose cube takes most of a second.
_BENCHMARK_KNOT = "6_2"


def benchmark(run) -> None:
    """Every Seifert, cube and bordered calculation on one knot, for ``tetradrome.calibrate``."""
    knot = build.from_name(_BENCHMARK_KNOT)
    braid = knotinfo_backend.braid_word(knot.identity)
    morse = morse_diagram(reduced(knot.pd_code))
    jobs = [_seifert_job(invariant, braid) for invariant in _SEIFERT]
    jobs += [_cube_job(invariant, knot.pd_code) for invariant in _CUBE]
    jobs += [_bordered_job(compute, morse) for compute in _BORDERED_UNIT_BYTES]
    for job in jobs:
        run(JobGraph([job]), job.key)


def supported() -> list[str]:
    """Every invariant name compute() accepts."""
    return sorted(_SEIFERT) + sorted(_CUBE) + sorted(_BORDERED)


def _numerical_libraries() -> tuple[str, ...]:
    from ..engines.floer.differential_jit import HAVE_NUMBA

    return ("numpy", "numba") if HAVE_NUMBA else ("numpy",)


def plan(knot: NormalizedDiagram, invariant: str, engine: str = "auto") -> Plan:
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}.")
    if invariant not in supported():
        raise ValueError(f"compute does not support {invariant!r}; supported: {supported()}")
    if engine != "auto" and invariant not in _BORDERED:
        raise ValueError(f"{invariant} has one engine; engine={engine!r} applies to the Floer "
                         f"invariants {sorted(_BORDERED)}.")
    diagram_input = "braid_word" if knot.source_notation == "braid_word" else "pd_code"

    if invariant in _SEIFERT:
        if knot.braid is not None:
            braid, inputs = knot.braid, "braid_word"
        elif knot.identity is not None:
            braid, inputs = knotinfo_backend.braid_word(knot.identity), "knotinfo:braid_notation"
        else:
            raise UnknownKnot(
                f"{invariant} needs a braid word (from_braid) or a KnotInfo identity.")
        return Plan(invariant, "seifert_form_from_braid", inputs,
                    job=_seifert_job(invariant, braid), read=_itself)

    if invariant in _CUBE:
        _, method, d_squared = _CUBE[invariant]
        return Plan(invariant, method, diagram_input, job=_cube_job(invariant, knot.pd_code),
                    read=_itself, d_squared=d_squared)

    choice = "automatic" if engine == "auto" else "named"
    if engine != "grid":
        compute, method, read = _BORDERED[invariant]
        diagram = reduced(knot.pd_code)
        morse = morse_diagram(diagram)
        return Plan(invariant, method, diagram_input, job=_bordered_job(compute, morse),
                    read=read, d_squared="pass",
                    presentation=bordered.MorseSource(diagram, morse), engine_choice=choice)

    if invariant not in _GRID:
        raise ValueError(f"the grid engine does not compute {invariant}; it gives "
                         f"{sorted(_GRID)}. Leave engine='auto' or name engine='bordered'.")
    compute, method, read = _GRID[invariant]
    located = grid_store.knot_grid(knot.pd_code)
    _warn_if_larger_than_known(knot, invariant, located)
    return Plan(invariant, method, diagram_input, run=lambda: compute(located.grid), read=read,
                libraries=_numerical_libraries(), presentation=located, engine_choice=choice)


def _warn_if_larger_than_known(knot, invariant, located) -> None:
    if knot.identity is None:
        return
    smallest_known = len(knotinfo_backend.grid_notation(knot.identity)) // 2
    if located.size > smallest_known:
        logger.warning(
            "%s: the grid built for %s has %d rows; KnotInfo records one of %d, so this "
            "calculation does more work than the knot needs.",
            invariant, knot.identity, located.size, smallest_known)
