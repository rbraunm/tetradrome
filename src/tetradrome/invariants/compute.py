# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Compute an invariant, validate it, and return it with its provenance."""
from __future__ import annotations

import logging
from typing import Literal

from .._version import __version__
from ..backends import knotinfo_backend, registry
from ..diagrams import NormalizedDiagram, build
from ..diagrams.braid_closure import pd_from_braid
from ..diagrams.morse import morse_diagram
from ..diagrams.reduction import reduced
from ..engines import bordered, floer, khovanov
from ..engines.floer import grid_store
from ..errors import UnknownKnot, UnvalidatedResult
from ..scheduler import ComputePath, Job, JobGraph, Placement, recording, run_to_result
from . import jones, seifert
from .schema import InvariantResult, Provenance, ValidationStatus, ValidatorRecord

logger = logging.getLogger(__name__)

_VALIDATE_MODES = ("strict", "soft", "off")

_SEIFERT_INVARIANTS = {
    "determinant": seifert.determinant,
    "signature": seifert.signature,
    "alexander_polynomial": seifert.alexander_polynomial,
}
_PD_INVARIANTS = {
    "jones_polynomial": (jones.jones_polynomial, "kauffman_bracket"),
    "khovanov_homology": (khovanov.khovanov_homology, "khovanov_cube_f2"),
    "rational_khovanov_homology": (khovanov.khovanov_homology_q, "khovanov_cube_q"),
    "rasmussen_s": (khovanov.rasmussen_s, "lee_quantum_filtration"),
}
_RUNS_D_SQUARED = {"khovanov_homology", "rational_khovanov_homology", "rasmussen_s"}
# Their own checks (the V-factor division rebuilt, dim H_0 = 1) are not d^2 checks, so
# d_squared_check stays not_applicable.
_FLOER_INVARIANTS = {
    "knot_floer_homology": (floer.hfk_hat, "grid_hfk_hat"),
    "ozsvath_szabo_tau": (floer.tau, "grid_filtered_tau"),
    "three_genus": (floer.seifert_genus, "grid_hfk_genus"),
}


def _hfk_itself(ranks: dict) -> dict:
    return ranks


def _genus_from_hfk(ranks: dict) -> int:
    # HFK detects the genus.
    return max(alexander for _, alexander in ranks)


_BORDERED_INVARIANTS = {
    "knot_floer_homology": ("bordered_hfk_hat", _hfk_itself),
    "three_genus": ("bordered_hfk_genus", _genus_from_hfk),
}
_ENGINES = ("auto", "grid", "bordered")


# What a pre-warmed worker holds before the calculation, as measured.
_WORKER_BASE_BYTES = 16 * 2**20
# Bytes per resolution state, measured on ten-crossing knots; over Q the entries are fractions.
_CUBE_STATE_BYTES = {
    "jones_polynomial": 2048,
    "khovanov_homology": 2048,
    "rational_khovanov_homology": 56 * 1024,
    "rasmussen_s": 56 * 1024,
}
_SEIFERT_ENTRY_BYTES = 256
# Bytes per unit of 2^width, measured at 3 to 5 KiB on knots of 9 to 12 crossings.
_BORDERED_UNIT_BYTES = 6 * 1024


def _seifert_run(inputs, deps):
    invariant, braid = inputs
    return _SEIFERT_INVARIANTS[invariant](seifert.seifert_matrix_from_braid(braid))


def _pd_run(inputs, deps):
    invariant, pd_code = inputs
    return _PD_INVARIANTS[invariant][0](pd_code)


def _bordered_run(inputs, deps):
    return bordered.hfk_hat(inputs)


def _job(invariant: str, run, inputs, cost: float, working_bytes: int) -> Job:
    """One calculation as a job that can run in this process or in a worker."""
    return Job(
        key=(invariant,), run=run, inputs=inputs, kind=f"invariant.{invariant}", cost=cost,
        paths=(ComputePath(Placement.INLINE, cores=1, ram_bytes=working_bytes),
               ComputePath(Placement.CPU_PINNED, cores=1,
                           ram_bytes=_WORKER_BASE_BYTES + working_bytes)),
    )


def _seifert_job(invariant: str, braid) -> Job:
    strands = max((abs(generator) for generator in braid), default=0) + 1
    size = len(braid) + strands                      # the Seifert matrix is at most this wide
    return _job(invariant, _seifert_run, (invariant, tuple(braid)),
                cost=float(size ** 3), working_bytes=size * size * _SEIFERT_ENTRY_BYTES)


def _pd_job(invariant: str, pd_code) -> Job:
    states = 2 ** len(pd_code)
    return _job(invariant, _pd_run, (invariant, pd_code),
                cost=float(states), working_bytes=states * _CUBE_STATE_BYTES[invariant])


def _bordered_job(morse) -> Job:
    units = sum(2 ** width for width in morse.widths())
    return _job("bordered_hfk_hat", _bordered_run, morse, cost=float(units),
                working_bytes=units * _BORDERED_UNIT_BYTES)


def _scheduled(job: Job):
    return run_to_result(JobGraph([job]), job.key)


_BENCHMARK_KNOT = "6_2"


def benchmark(run) -> None:
    """Every Seifert, cube and bordered invariant of one knot, for ``tetradrome.calibrate``."""
    knot = build.from_name(_BENCHMARK_KNOT)
    braid = knotinfo_backend.braid_word(knot.identity)
    jobs = [_seifert_job(invariant, braid) for invariant in _SEIFERT_INVARIANTS]
    jobs += [_pd_job(invariant, knot.pd_code) for invariant in _PD_INVARIANTS]
    jobs.append(_bordered_job(morse_diagram(reduced(knot.pd_code))))
    for job in jobs:
        run(JobGraph([job]), job.key)


def _supported() -> list[str]:
    """Every invariant name compute() accepts."""
    return sorted(_SEIFERT_INVARIANTS) + sorted(_PD_INVARIANTS) + sorted(_FLOER_INVARIANTS)


def _library_versions(used: tuple[str, ...] = ()) -> tuple[tuple[str, str], ...]:
    """The interpreter's version and that of each library the calculation used."""
    import platform
    from importlib.metadata import version as _packageVersion

    versions: list[tuple[str, str]] = [("python", platform.python_version())]
    for name in used:
        versions.append((name, _packageVersion(name)))
    return tuple(versions)


def _floer_libraries() -> tuple[str, ...]:
    from ..engines.floer.differential_jit import HAVE_NUMBA

    return ("numpy", "numba") if HAVE_NUMBA else ("numpy",)


def _computed_oracle_gap(invariant, not_installed, could_not_check):
    """Why no computed oracle checked this result."""
    parts = []
    if not_installed:
        parts.append(
            f"{', '.join(not_installed)} not installed (run scripts/install_oracles.sh)"
        )
    if could_not_check:
        parts.append(f"{', '.join(could_not_check)} could not cross-check this input")
    unwired = registry.unwired_oracles(invariant)
    if unwired:
        parts.append(f"{', '.join(unwired)} not yet wired")
    return "; ".join(parts)


def _finalize(knot, invariant, value, method, inputs, fallback_label, validate, computation,
              d_squared="not_applicable", libraries: tuple[str, ...] = (), presentation=None,
              engine_choice=None):
    """Validate a value and attach its verdicts and provenance."""
    records: list[ValidatorRecord] = []
    known_values: dict[str, object] = {}
    not_installed: list[str] = []
    could_not_check: list[str] = []

    if validate != "off":
        for validator in registry.wired_validators(invariant):
            if not validator.is_available():
                not_installed.append(validator.name)
                continue
            version = registry.flat_version(validator)
            known = validator.known_value(knot, invariant)
            if known is None:
                records.append(ValidatorRecord(validator.name, version, "not_run"))
                could_not_check.append(validator.name)
                continue
            known_values[validator.name] = known
            records.append(
                ValidatorRecord(validator.name, version, "pass" if value == known else "fail")
            )

        oracle = (
            knotinfo_backend.known_answer(knot.identity, invariant)
            if knot.identity is not None
            else None
        )
        if oracle is not None:
            if invariant == "alexander_polynomial":
                oracle = seifert.canonical_alexander(oracle)
            elif invariant == "jones_polynomial":
                oracle = jones.canonical_laurent(*oracle)
            known_values["knotinfo"] = oracle
            records.append(
                ValidatorRecord(
                    "knotinfo", knotinfo_backend.version(), "pass" if value == oracle else "fail"
                )
            )

    result = InvariantResult(
        knot=knot.identity or fallback_label,
        invariant=invariant,
        value=value,
        provenance=Provenance(
            backend="tetradrome-native",
            backend_version=__version__,
            method=method,
            inputs=inputs,
            library_versions=_library_versions(libraries),
            presentation=presentation,
            engine_choice=engine_choice,
            computation=computation,
        ),
        validation=ValidationStatus(validators=tuple(records), d_squared_check=d_squared),
    )

    if validate == "off":
        return result

    if result.validation.has_disagreement:
        disagreeing = next(v for v in records if v.verdict == "fail")
        raise UnvalidatedResult(
            f"{invariant} for {result.knot}: computed {value!r} disagrees with "
            f"{disagreeing.oracle} {disagreeing.version} oracle "
            f"{known_values[disagreeing.oracle]!r}."
        )

    if any(v.verdict == "pass" and v.oracle != "knotinfo" for v in records):
        return result

    knotinfo_passed = result.validation.verdict("knotinfo") == "pass"
    if not registry.computed_oracle_exists(invariant):
        if knotinfo_passed:
            return result
        raise UnvalidatedResult(
            f"{invariant} for {result.knot}: no validator passed "
            f"(validators={tuple(records)})."
        )

    gap = _computed_oracle_gap(invariant, not_installed, could_not_check)
    if validate == "strict":
        raise UnvalidatedResult(
            f"{invariant} for {result.knot}: strict validation requires a computed "
            f"oracle; {gap}."
        )
    if knotinfo_passed:
        logger.info(
            "%s for %s: soft validation passed on KnotInfo only; strict would have "
            "raised (%s).",
            invariant, result.knot, gap,
        )
        return result
    raise UnvalidatedResult(
        f"{invariant} for {result.knot}: no computed oracle ran ({gap}) and KnotInfo "
        f"has no value for it."
    )


def compute(
    knot: NormalizedDiagram,
    invariant: str,
    validate: Literal["strict", "soft", "off"] = "strict",
    engine: Literal["auto", "grid", "bordered"] = "auto",
) -> InvariantResult:
    """The invariant of a knot, validated and with its provenance.

    ``validate`` is "strict", "soft" or "off". ``engine`` applies to the Floer invariants: "auto"
    takes the bordered engine wherever it computes the invariant, "grid" runs on any knot, and
    "bordered" raises for an invariant it does not compute.
"""
    if validate not in _VALIDATE_MODES:
        raise ValueError(
            f"validate must be one of {_VALIDATE_MODES}, got {validate!r}; the boolean "
            f"form is gone (True -> 'strict', False -> 'off')."
        )
    if engine not in _ENGINES:
        raise ValueError(f"engine must be one of {_ENGINES}, got {engine!r}.")
    if engine != "auto" and invariant not in _FLOER_INVARIANTS:
        raise ValueError(f"{invariant} has one engine; engine={engine!r} applies to the Floer "
                         f"invariants {sorted(_FLOER_INVARIANTS)}.")
    with recording() as recorder:
        calculated = _calculated(knot, invariant, engine)
    return _finalize(knot, invariant, validate=validate, computation=recorder.record(),
                     **calculated)


def _calculated(knot: NormalizedDiagram, invariant: str, engine: str) -> dict:
    """The value and how it was reached, as ``_finalize``'s keyword arguments."""
    if invariant in _SEIFERT_INVARIANTS:
        if knot.braid is not None:
            braid = list(knot.braid)
            inputs = "braid_word"
        elif knot.identity is not None:
            braid = knotinfo_backend.braid_word(knot.identity)
            inputs = "knotinfo:braid_notation"
        else:
            raise UnknownKnot(
                "Invariant computation needs a braid word (from_braid) or a KnotInfo identity."
            )
        return {"value": _scheduled(_seifert_job(invariant, braid)),
                "method": "seifert_form_from_braid", "inputs": inputs,
                "fallback_label": "(braid word)"}

    if invariant in _PD_INVARIANTS:
        if not knot.pd_code:
            raise UnknownKnot(
                f"{invariant} needs a PD diagram (from_name or from_pd); "
                "this knot is braid-presented."
            )
        _, method = _PD_INVARIANTS[invariant]
        return {"value": _scheduled(_pd_job(invariant, knot.pd_code)), "method": method,
                "inputs": "pd_code", "fallback_label": "(pd)",
                "d_squared": "pass" if invariant in _RUNS_D_SQUARED else "not_applicable"}

    if invariant in _FLOER_INVARIANTS:
        if knot.pd_code:
            pd, inputs, fallback_label = knot.pd_code, "pd_code", "(pd)"
        else:
            pd, inputs, fallback_label = pd_from_braid(knot.braid), "braid_word", "(braid word)"
        choice = "automatic" if engine == "auto" else "named"
        if engine == "bordered" and invariant not in _BORDERED_INVARIANTS:
            raise ValueError(f"the bordered engine does not compute {invariant}; it gives "
                             f"{sorted(_BORDERED_INVARIANTS)}. Leave engine='auto' or name "
                             f"engine='grid'.")
        if engine == "bordered" or (engine == "auto" and invariant in _BORDERED_INVARIANTS):
            diagram = reduced(pd)
            morse = morse_diagram(diagram)
            method, read = _BORDERED_INVARIANTS[invariant]
            return {"value": read(_scheduled(_bordered_job(morse))), "method": method,
                    "inputs": inputs, "fallback_label": fallback_label,
                    "presentation": bordered.MorseSource(diagram, morse),
                    "engine_choice": choice}
        located = grid_store.knot_grid(pd)
        if knot.identity is not None:
            smallest_known = len(knotinfo_backend.grid_notation(knot.identity)) // 2
            if located.size > smallest_known:
                logger.warning(
                    "%s: the grid built for %s has %d rows; KnotInfo records one of %d, so this "
                    "calculation does more work than the knot needs.",
                    invariant, knot.identity, located.size, smallest_known)
        func, method = _FLOER_INVARIANTS[invariant]
        return {"value": func(located.grid), "method": method, "inputs": inputs,
                "fallback_label": fallback_label, "libraries": _floer_libraries(),
                "presentation": located, "engine_choice": choice}

    raise ValueError(f"compute does not support {invariant!r}; supported: {_supported()}")
