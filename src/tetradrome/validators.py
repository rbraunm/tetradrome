# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Which validators this host can run, and what each one checks.

Validators confirm or contradict a native value; they never produce the answer. This surface
reports which are installed here (``available``), what every wired one covers (``capabilities``),
and demands a named one, failing loudly when it is absent (``require``).
"""
from __future__ import annotations

from .backends import registry
from .errors import BackendUnavailable


def available() -> tuple[str, ...]:
    """The wired validators installed and runnable on this host, by name."""
    return tuple(validator.name for validator in registry.wired() if validator.is_available())


def capabilities() -> dict:
    """Each wired validator and what it covers, whether or not it is installed here.

    ``{name: {"available": bool, "invariants": (invariant, ...)}}``.
    """
    return {validator.name: {"available": validator.is_available(),
                             "invariants": tuple(sorted(validator.covered_invariants))}
            for validator in registry.wired()}


def require(name: str):
    """The named validator, when it is wired and installed here; otherwise raise.

    ``KeyError`` when no validator is wired under the name; ``BackendUnavailable`` when one is
    wired but not installed on this host.
    """
    validator = registry.validator_named(name)
    if not validator.is_available():
        raise BackendUnavailable(
            f"the {name!r} validator is wired but not installed here; "
            "run scripts/install_oracles.sh")
    return validator
