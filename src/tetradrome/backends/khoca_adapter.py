# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Khoca as a validator: Khovanov over F2 and Q. Its quantum grading is negated, not mirrored."""
from __future__ import annotations

_COVERED = {"khovanov_homology", "rational_khovanov_homology"}

_RING_FOR_INVARIANT = {
    "khovanov_homology": 2,          # F_2
    "rational_khovanov_homology": 1,  # Q
}


def _unreduced_groups(out, ring: int) -> dict[tuple[int, int], int]:
    """The unreduced half of ``[reduced, unreduced]`` as {(h, q): dim}."""
    groups: dict[tuple[int, int], int] = {}
    for t, q, torsion_order, multiplicity in out[1]:
        if torsion_order != 0:
            raise ValueError(
                f"field coefficient ring {ring} produced a torsion row "
                f"{(t, q, torsion_order, multiplicity)}"
            )
        key = (t, -q)
        groups[key] = groups.get(key, 0) + multiplicity
    groups = {key: rank for key, rank in groups.items() if rank}
    if any(rank < 0 for rank in groups.values()):
        raise ValueError(f"negative aggregate rank in khoca output: {groups}")
    if not groups:
        raise ValueError("empty Khovanov homology from khoca (never zero for a knot)")
    return groups


def raw_khoca(knot, ring: int) -> list:
    """One khoca call on the knot's PD; returns the raw ``[reduced, unreduced]`` pair."""
    import khoca

    pd = [list(crossing) for crossing in knot.pd_code]
    return khoca.InteractiveCalculator(coefficient_ring=ring)(pd)


class KhocaValidator:
    name = "khoca"
    covered_invariants = _COVERED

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
        ring = _RING_FOR_INVARIANT[invariant]
        return _unreduced_groups(raw_khoca(knot, ring), ring)
