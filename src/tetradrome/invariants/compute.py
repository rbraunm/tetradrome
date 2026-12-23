# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Compute invariants, validate them, and return them with their provenance."""
from __future__ import annotations

import logging
from dataclasses import replace
from typing import Literal

from .._version import __version__
from ..backends import knotinfo_backend, registry
from ..diagrams import NormalizedDiagram
from ..errors import TetradromeError, UnvalidatedResult
from ..scheduler import JobGraph, recording, run_many, run_to_result, run_to_results
from ..scheduler.job import ComputePath, Job, Placement
from . import jones, seifert
from .calculations import ENGINES, Plan, plan, supported

# An oracle call shells out to an external tool; its own process holds the working set, so the job
# that waits on it needs little memory of its own.
_ORACLE_RAM_BYTES = 64 * 1024 * 1024


def list_supported() -> dict:
    """Every invariant compute() accepts, each with the engines that compute it."""
    from .calculations import _ENGINES

    return {name: tuple(_ENGINES[name]) for name in supported()}
from .schema import InvariantResult, Provenance, ValidationStatus, ValidatorRecord

logger = logging.getLogger(__name__)

_VALIDATE_MODES = ("strict", "soft", "off")

# Invariants a link has but no wired oracle checks for one: the native value is returned with a
# plain mark that no external oracle saw it, rather than refused under strict.
_LINK_NATIVE_ONLY = {
    "knot_floer_homology": "a link's knot Floer homology is computed and checked natively only",
    "determinant": "a link's determinant is computed from its braid-closure Seifert matrix; no "
                   "external oracle for a link is wired here",
    "signature": "a link's signature is computed from its braid-closure Seifert matrix, for the "
                 "diagram's own orientation; no external oracle for a link is wired here",
}

ValidateMode = Literal["strict", "soft", "off"]
Engine = Literal["auto", "bordered", "grid", "scan", "cube", "diagram", "braid"]


def compute(
    knot: NormalizedDiagram,
    invariant: str,
    validate: ValidateMode = "strict",
    engine: Engine = "auto",
    oracles: tuple[str, ...] | None = None,
) -> InvariantResult:
    """The invariant of a knot, validated and with its provenance.

    ``validate`` is "strict", "soft" or "off". ``engine`` names one: "bordered" (the default) or
    "grid" for the Floer invariants, "scan" (the default) or "cube" for the Khovanov family,
    "diagram" (the default) or "braid" for the Seifert form. One that does not compute the
    invariant raises. ``oracles`` names the computed oracles to ask, by default every wired one: a
    large diagram is beyond some of them.
    """
    _check_mode(validate)
    _check_oracles(oracles)
    with recording() as recorder:
        planned = plan(knot, invariant, engine)
        precomputed: dict = {}
        if planned.job is None:
            result = planned.run()   # the grid engine schedules its own graphs
        else:
            beside = ([v for v in _available_validators(invariant, oracles)[0]
                       if registry.runs_before_the_value(v, invariant)]
                      if validate != "off" else [])
            jobs = [planned.job] + [_known_value_job(v.name, knot, invariant) for v in beside]
            results = run_to_results(JobGraph(jobs),
                                     [planned.job.key] + [("known", v.name) for v in beside])
            result = results[planned.job.key]
            precomputed = {v.name: results[("known", v.name)] for v in beside}
        computation = recorder.record(_not_oracle_key)
    return _finalize(knot, planned, planned.read(result), computation, validate, oracles,
                     precomputed)


def compute_all(
    knot: NormalizedDiagram,
    invariants=None,
    validate: ValidateMode = "strict",
    oracles: tuple[str, ...] | None = None,
) -> dict[str, InvariantResult]:
    """Several invariants of one knot, by default all of them, as one scheduler run.

    Invariants read from the same calculation share it. Any failure raises.
    """
    _check_mode(validate)
    _check_oracles(oracles)
    plans = [plan(knot, name) for name in (supported() if invariants is None else invariants)]
    jobs = {planned.job.key[0]: planned.job for planned in plans}
    with recording() as recorder:
        results, failures = run_many({name: ([job], job.key) for name, job in jobs.items()},
                                     what="compute_all")
    if failures:
        name, reason = next(iter(failures.items()))
        raise TetradromeError(f"{name}: {reason}")
    finalized = {}
    for planned in plans:
        name = planned.job.key[0]
        computation = recorder.record(lambda key, name=name: key[0] == name)
        finalized[planned.invariant] = _finalize(
            knot, planned, planned.read(results[name]), computation, validate, oracles)
    return finalized


def compute_many(
    knots,
    invariants=None,
    validate: ValidateMode = "strict",
    oracles: tuple[str, ...] | None = None,
) -> list[dict[str, InvariantResult]]:
    """Several invariants of several knots, as one scheduler run that shares the whole machine.

    Returns one dict per knot, aligned with ``knots``. Within a knot, invariants from the same
    calculation share it; across knots nothing is shared, since the diagrams differ.
    """
    _check_mode(validate)
    _check_oracles(oracles)
    names = supported() if invariants is None else list(invariants)
    plans = [[plan(knot, name) for name in names] for knot in knots]
    parts = {}
    for index, knot_plans in enumerate(plans):
        for planned in knot_plans:
            scope = (index, planned.job.key[0])
            if scope not in parts:
                parts[scope] = ([planned.job], planned.job.key)
    with recording() as recorder:
        results, failures = run_many(parts, what="compute_many")
    if failures:
        scope, reason = next(iter(failures.items()))
        raise TetradromeError(f"knot {scope[0]} {scope[1]}: {reason}")
    answers = []
    for index, (knot, knot_plans) in enumerate(zip(knots, plans)):
        finalized = {}
        for planned in knot_plans:
            scope = (index, planned.job.key[0])
            computation = recorder.record(lambda key, scope=scope: key[0] == scope)
            finalized[planned.invariant] = _finalize(
                knot, planned, planned.read(results[scope]), computation, validate, oracles)
        answers.append(finalized)
    return answers


def _check_mode(validate) -> None:
    if validate not in _VALIDATE_MODES:
        raise ValueError(
            f"validate must be one of {_VALIDATE_MODES}, got {validate!r}; the boolean "
            f"form is gone (True -> 'strict', False -> 'off')."
        )


def _check_oracles(oracles) -> None:
    unknown = set(oracles or ()) - set(registry.wired_names())
    if unknown:
        raise ValueError(f"no wired oracle is called {', '.join(sorted(unknown))}; there are: "
                         f"{', '.join(registry.wired_names())}.")


def _library_versions(used: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    """The interpreter's version and that of each library the calculation used."""
    import platform
    from importlib.metadata import version as _packageVersion

    return (("python", platform.python_version()),
            *((name, _packageVersion(name)) for name in used))


def _computed_oracle_gap(invariant, not_installed, could_not_check, not_asked):
    """Why no computed oracle checked this result."""
    parts = []
    if not_installed:
        parts.append(
            f"{', '.join(not_installed)} not installed (run scripts/install_oracles.sh)"
        )
    if could_not_check:
        parts.append(f"{', '.join(could_not_check)} could not cross-check this input")
    if not_asked:
        parts.append(f"{', '.join(not_asked)} not among the oracles asked")
    unwired = registry.unwired_oracles(invariant)
    if unwired:
        parts.append(f"{', '.join(unwired)} not yet wired")
    return "; ".join(parts)


def _not_oracle_key(key) -> bool:
    """Keep a job out of the native computation's provenance when it is an oracle run beside it."""
    return not (isinstance(key, tuple) and key and key[0] in ("known", "oracle"))


def _available_validators(invariant: str, oracles):
    """The wired validators to ask -- available, and named if ``oracles`` is set -- and the names
    left out (not asked, not installed), for the provenance gap."""
    available, not_asked, not_installed = [], [], []
    for validator in registry.wired_validators(invariant):
        if oracles is not None and validator.name not in oracles:
            not_asked.append(validator.name)
        elif not validator.is_available():
            not_installed.append(validator.name)
        else:
            available.append(validator)
    return available, not_asked, not_installed


def _known_value_run(inputs, deps):
    name, knot, invariant = inputs
    return registry.known_value_and_version(name, knot, invariant)


def _known_value_job(name: str, knot, invariant: str) -> Job:
    """An oracle's answer computed beside the calculation, before the native value is known.

    It runs inline, in the scheduler's own process, so it overlaps the native calculation in its
    worker and still sees the wired validators as configured here -- a worker reimports the registry
    and would miss any wired at runtime. Its work is an external process or released-GIL C either
    way, so a worker of its own would buy nothing.
    """
    return Job(
        key=("known", name), run=_known_value_run, inputs=(name, knot, invariant),
        kind=f"oracle.{name}", cost=1.0,
        paths=(ComputePath(Placement.INLINE, cores=1, ram_bytes=_ORACLE_RAM_BYTES),),
    )


def _verdict_run(inputs, deps):
    name, knot, invariant, value = inputs
    return registry.verdict_and_version(name, knot, invariant, value)


def _verdict_job(name: str, knot, invariant: str, value) -> Job:
    return Job(
        key=("oracle", name), run=_verdict_run, inputs=(name, knot, invariant, value),
        kind=f"oracle.{name}", cost=1.0,
        paths=(ComputePath(Placement.CPU_UNPINNED, cores=1, ram_bytes=_ORACLE_RAM_BYTES),
               ComputePath(Placement.INLINE, cores=1, ram_bytes=_ORACLE_RAM_BYTES)),
    )


def _run_verdicts(validators, knot, invariant: str, value, precomputed: dict) -> dict:
    """``{name: (verdict, known, version)}`` for each validator.

    A validator whose answer was computed beside the calculation (in ``precomputed``) is only
    compared to the value here; the rest run now -- one in this process, several as scheduler jobs
    so a slow oracle waits beside the others rather than after them.
    """
    out, pending = {}, []
    for validator in validators:
        if validator.name in precomputed:
            known, version = precomputed[validator.name]
            verdict = ("not_run" if known is None
                       else ("pass" if registry.values_agree(knot, invariant, value, known)
                             else "fail"))
            out[validator.name] = (verdict, known, version)
        else:
            pending.append(validator)
    if len(pending) == 1:
        name = pending[0].name
        out[name] = registry.verdict_and_version(name, knot, invariant, value)
    elif pending:
        parts = {v.name: ([_verdict_job(v.name, knot, invariant, value)], ("oracle", v.name))
                 for v in pending}
        values, failures = run_many(parts, what=f"validate {invariant}")
        if failures:
            name, reason = next(iter(failures.items()))
            raise UnvalidatedResult(f"the {name} oracle for {invariant} could not run: {reason}")
        out.update(values)
    return out


def _finalize(knot, planned: Plan, value, computation, validate, oracles,
              precomputed: dict | None = None) -> InvariantResult:
    """Validate a value and attach its verdicts and provenance.

    ``precomputed`` is ``{name: (known, version)}`` for oracles already run beside the calculation,
    so they are only compared here, not run again.
    """
    invariant = planned.invariant
    records: list[ValidatorRecord] = []
    known_values: dict[str, object] = {}
    not_installed: list[str] = []
    could_not_check: list[str] = []
    not_asked: list[str] = []

    if validate != "off":
        available, not_asked, not_installed = _available_validators(invariant, oracles)
        verdicts = _run_verdicts(available, knot, invariant, value, precomputed or {})
        for validator in available:
            verdict, known, version = verdicts[validator.name]
            records.append(ValidatorRecord(validator.name, version, verdict))
            if verdict == "not_run":
                could_not_check.append(validator.name)
            else:
                known_values[validator.name] = known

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
        knot=knot.shown_as,
        invariant=invariant,
        value=value,
        provenance=Provenance(
            backend="tetradrome-native",
            backend_version=__version__,
            method=planned.method,
            inputs=planned.inputs,
            library_versions=_library_versions(planned.libraries),
            presentation=planned.presentation,
            engine_choice=planned.engine_choice,
            computation=computation,
        ),
        validation=ValidationStatus(validators=tuple(records),
                                    d_squared_check=planned.d_squared),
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

    from ..diagrams.links import component_count
    if invariant in _LINK_NATIVE_ONLY and component_count(knot.pd_code) > 1:
        # Every wired oracle is knot-only for these and declined the link, so the native value is
        # returned marked plainly as not externally cross-checked rather than refused.
        note = ValidatorRecord("(no external oracle)", _LINK_NATIVE_ONLY[invariant], "not_run")
        return replace(result, validation=ValidationStatus(
            validators=result.validation.validators + (note,),
            d_squared_check=result.validation.d_squared_check))

    knotinfo_passed = result.validation.verdict("knotinfo") == "pass"
    if not registry.computed_oracle_exists(invariant):
        if knotinfo_passed:
            return result
        raise UnvalidatedResult(
            f"{invariant} for {result.knot}: no validator passed "
            f"(validators={tuple(records)})."
        )

    gap = _computed_oracle_gap(invariant, not_installed, could_not_check, not_asked)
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
