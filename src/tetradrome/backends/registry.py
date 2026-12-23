# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Which computed oracles exist for each invariant, and which are wired as validators."""
from __future__ import annotations

from typing import Any, Protocol

from .hfk_adapter import HFKValidator
from .javakh_adapter import JavaKhValidator
from .khoca_adapter import KhocaValidator
from .khoho_adapter import KhoHoValidator
from .knotjob_adapter import KnotJobValidator
from .knotkit_adapter import KnotkitValidator
from .regina_adapter import ReginaValidator
from .sage_adapter import SageValidator
from .ykh_adapter import YkhValidator
from .yui_hfk_adapter import YuiHfkValidator


class Validator(Protocol):
    """Confirms or contradicts a native value; never produces one."""

    name: str
    covered_invariants: set[str]

    def is_available(self) -> bool: ...
    def version_info(self) -> dict: ...
    def known_value(self, knot, invariant: str) -> Any | None: ...


def validator_named(name: str) -> Validator:
    """The wired validator with this name."""
    for validator in _WIRED:
        if validator.name == name:
            return validator
    raise KeyError(f"no wired validator is called {name!r}")


def runs_before_the_value(validator: Validator, invariant: str) -> bool:
    """Whether a validator computes its answer without the native value in hand, so its oracle can
    run beside the calculation rather than after it. A value-testing validator cannot."""
    return invariant not in getattr(validator, "tested_invariants", ())


def known_value_and_version(name: str, knot, invariant: str) -> tuple[Any, str]:
    """``(what the named validator computes for this invariant, its version)``, run on its own.

    For a validator that produces an answer; the comparison to the native value is made later, so
    this can run as a scheduler job beside the calculation.
    """
    validator = validator_named(name)
    return validator.known_value(knot, invariant), flat_version(validator)


def verdict_and_version(name: str, knot, invariant: str, value) -> tuple[str, Any, str]:
    """``(verdict, what the validator says, its version)`` for the named validator.

    A standalone, picklable call so a validator's verdict can run as a scheduler job beside the
    others and the calculation, rather than one after another in the caller.
    """
    validator = validator_named(name)
    verdict_value, known = verdict(validator, knot, invariant, value)
    return verdict_value, known, flat_version(validator)


# A link's orientation is a free choice, and an oracle may make it differently from the native
# diagram by reversing some subset S of the components. That reverses every crossing between S and
# its complement, so it moves these invariants by an amount fixed by the cut linking number
# s = sum over a in S, b not in S of lk(a, b): the Jones polynomial by t^(-3 s) (its coefficients
# unchanged), the Khovanov homology by the grading shift (-2 s, -6 s), and the signature by +-2 s.
# Only shifts some subset explains are accepted, so a genuinely wrong offset still fails.
_LINK_UP_TO_POWER = {"jones_polynomial"}
_LINK_UP_TO_GRADING_SHIFT = {
    "khovanov_homology", "rational_khovanov_homology", "integral_khovanov_homology",
    "reduced_khovanov_homology", "reduced_rational_khovanov_homology",
    "reduced_integral_khovanov_homology",
}


def _cut_linking_numbers(knot) -> set:
    """Every cut linking number ``sum_{a in S, b not in S} lk(a, b)`` over subsets S of components,
    with its negation (reversing S or keeping it is the same freedom), so 0 is always present."""
    from ..diagrams.links import linking_matrix

    linking = linking_matrix(knot.pd_code)
    n = len(linking)
    sums = set()
    for mask in range(1 << n):
        inside = [i for i in range(n) if mask & (1 << i)]
        outside = [i for i in range(n) if not mask & (1 << i)]
        sums.add(sum(linking[a][b] for a in inside for b in outside))
    return sums | {-s for s in sums}


def _agree_up_to_a_power(value, known, cuts) -> bool:
    """Two ``(low, coefficients)`` Jones polynomials: same coefficients, and the power apart is the
    ``-3 s`` that reversing some components fixes."""
    if not value or not known or tuple(value[1]) != tuple(known[1]):
        return False
    shift = known[0] - value[0]
    return any(3 * s == shift for s in cuts)


def _agree_up_to_a_grading_shift(value, known, cuts) -> bool:
    """Two ``{(h, q): group}`` homologies one ``(-2 s, -6 s)`` translation apart for a cut ``s``."""
    if not value or not known or len(value) != len(known):
        return value == known
    low_value, low_known = min(value), min(known)
    dh, dq = low_known[0] - low_value[0], low_known[1] - low_value[1]
    if not any(2 * s == dh and 6 * s == dq for s in cuts):
        return False
    return {(h + dh, q + dq): group for (h, q), group in value.items()} == known


def values_agree(knot, invariant: str, value, known) -> bool:
    """Whether a native value and an oracle's agree, allowing a link's orientation freedom."""
    if value is None or known is None:
        return value == known
    from ..diagrams.links import component_count

    if component_count(knot.pd_code) > 1:
        cuts = _cut_linking_numbers(knot)
        if invariant in _LINK_UP_TO_POWER:
            return _agree_up_to_a_power(value, known, cuts)
        if invariant in _LINK_UP_TO_GRADING_SHIFT:
            return _agree_up_to_a_grading_shift(value, known, cuts)
        if invariant == "signature":
            return (isinstance(value, int) and isinstance(known, int)
                    and any(2 * s == known - value for s in cuts))
    return value == known


def verdict(validator: Validator, knot, invariant: str, value) -> tuple[str, Any]:
    """``("pass" | "fail" | "not_run", what the validator says)``.

    A validator that can test a value but not state it lists the invariant in
    ``tested_invariants``; its ``contradiction(knot, invariant, value)`` is None when it agrees.
    """
    if invariant in getattr(validator, "tested_invariants", ()):
        contradiction = validator.contradiction(knot, invariant, value)
        return ("pass", value) if contradiction is None else ("fail", contradiction)
    known = validator.known_value(knot, invariant)
    if known is None:
        return "not_run", None
    return ("pass" if values_agree(knot, invariant, value, known) else "fail"), known


_WIRED: tuple[Validator, ...] = (
    HFKValidator(), ReginaValidator(), KnotJobValidator(), SageValidator(), KhocaValidator(),
    KnotkitValidator(), JavaKhValidator(), YuiHfkValidator(), KhoHoValidator(),
    YkhValidator(),
)

# Oracles known to compute an invariant and left out of strict, which runs every wired one. Delete an
# entry when its oracle is wired.
_UNWIRED: dict[str, tuple[str, ...]] = {
    "khovanov_homology": ("knotkit", "khtpp"),
    "rational_khovanov_homology": ("knotkit",),
    "khovanov_width": ("khoca",),
    "reduced_khovanov_homology": ("knotkit", "khtpp"),
    "reduced_rational_khovanov_homology": ("knotkit",),
}


def wired_names() -> tuple[str, ...]:
    return tuple(v.name for v in _WIRED)


def wired() -> tuple[Validator, ...]:
    """Every wired validator, in registry order."""
    return _WIRED


def wired_validators(invariant: str) -> tuple[Validator, ...]:
    """The wired validators whose ``covered_invariants`` include ``invariant``."""
    return tuple(v for v in _WIRED if invariant in v.covered_invariants)


def unwired_oracles(invariant: str) -> tuple[str, ...]:
    """Computed oracles known to exist for ``invariant`` that no validator wires yet."""
    return _UNWIRED.get(invariant, ())


def computed_oracle_exists(invariant: str) -> bool:
    """Whether a computed oracle for ``invariant`` exists anywhere, wired or not."""
    return bool(wired_validators(invariant)) or bool(unwired_oracles(invariant))


def flat_version(validator: Validator) -> str:
    """``version_info()`` flattened to the single string a ValidatorRecord carries."""
    return ", ".join(
        f"{name} {version}" for name, version in sorted(validator.version_info().items())
    )
