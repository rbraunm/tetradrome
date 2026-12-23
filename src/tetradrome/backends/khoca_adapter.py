# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Khoca as a validator: Khovanov, reduced and unreduced, over Z, Q and F2."""
from __future__ import annotations

from ..diagrams.links import component_count

# invariant: (coefficient ring, whether reduced)
_COVERED = {
    "integral_khovanov_homology": (0, False),
    "rational_khovanov_homology": (1, False),
    "khovanov_homology": (2, False),
    "reduced_integral_khovanov_homology": (0, True),
    "reduced_rational_khovanov_homology": (1, True),
    "reduced_khovanov_homology": (2, True),
}


def _groups(rows, ring: int) -> dict:
    """``{(h, q): dimension}``, or ``{(h, q): (free rank, torsion orders)}`` over the integers.

    Khoca computes homology, so its h is negated, which moves torsion up one degree.
    """
    counts: dict = {}
    for t, q, order, multiplicity in rows:
        if order and ring:
            raise ValueError(f"field coefficient ring {ring} produced a torsion row "
                             f"{(t, q, order, multiplicity)}")
        key = (1 - t if order else -t, q, order)
        counts[key] = counts.get(key, 0) + multiplicity
    if any(count < 0 for count in counts.values()):
        raise ValueError(f"negative aggregate rank in khoca output: {counts}")
    groups: dict = {}
    for (h, q, order), count in counts.items():
        if count:
            free, orders = groups.get((h, q), (0, ()))
            groups[h, q] = ((free, tuple(sorted(orders + (order,) * count))) if order
                            else (free + count, orders))
    if not groups:
        raise ValueError("empty Khovanov homology from khoca (never zero for a knot)")
    return groups if ring == 0 else {key: free for key, (free, _) in groups.items()}


def raw_khoca(knot, ring: int) -> list:
    """One khoca call on the knot's PD; returns the raw ``[reduced, unreduced]`` pair."""
    import khoca

    pd = [list(crossing) for crossing in knot.pd_code]
    return khoca.InteractiveCalculator(coefficient_ring=ring)(pd)


class KhocaValidator:
    name = "khoca"
    covered_invariants = set(_COVERED)

    def is_available(self) -> bool:
        try:
            import khoca  # noqa: F401
        except ImportError:
            return False
        return True

    def version_info(self) -> dict:
        import importlib.metadata

        try:
            return {"khoca": importlib.metadata.version("khoca")}
        except importlib.metadata.PackageNotFoundError:
            return {"khoca": "absent"}

    def known_value(self, knot, invariant: str):
        """Khoca's value, or None when it cannot check this input."""
        if invariant not in _COVERED or not knot.pd_code:
            return None
        if component_count(knot.pd_code) > 1:
            return None   # khoca 1.5 orients a link's Khovanov homology unlike the native convention
        ring, reduced = _COVERED[invariant]
        return _groups(raw_khoca(knot, ring)[0 if reduced else 1], ring)
