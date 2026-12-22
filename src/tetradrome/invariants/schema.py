# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The result of a calculation, how it was produced, and what validated it."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Provenance:
    """How a result was produced."""

    backend: str  # e.g. "tetradrome-native"
    backend_version: str
    method: str  # e.g. "seifert_form"
    inputs: str  # e.g. "knotinfo:seifert_matrix"
    library_versions: tuple[tuple[str, str], ...] = ()  # (name, version), e.g. (("python", "3.12.3"),)
    # What the engine ran on: a grid_store.GridSource or a morse.MorseSource, else None.
    presentation: Any = None
    # "automatic" or "named", for an invariant with more than one engine.
    engine_choice: str | None = None
    # A scheduler.ComputationRecord.
    computation: Any = None


@dataclass(frozen=True)
class ValidatorRecord:
    oracle: str  # "knotinfo", "regina", "knot_floer_homology", ...
    version: str
    verdict: str  # pass | fail | not_run


@dataclass(frozen=True)
class ValidationStatus:
    validators: tuple[ValidatorRecord, ...] = ()
    d_squared_check: str = "not_applicable"  # pass | fail | not_applicable

    @property
    def is_validated(self) -> bool:
        return any(v.verdict == "pass" for v in self.validators)

    @property
    def has_disagreement(self) -> bool:
        return any(v.verdict == "fail" for v in self.validators)

    def verdict(self, oracle: str) -> str:
        """This oracle's verdict (pass | fail | not_run); not_run if it was not consulted."""
        return next((v.verdict for v in self.validators if v.oracle == oracle), "not_run")


@dataclass(frozen=True)
class InvariantResult:
    """A computed invariant with full provenance and validation status."""

    knot: str | None
    invariant: str
    value: Any
    provenance: Provenance
    validation: ValidationStatus
    raw: Any = None
