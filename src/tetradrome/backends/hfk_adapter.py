# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Szabo's HFK calculator as a validator."""
from __future__ import annotations

from typing import Any

_KFH_SCALAR = {
    "ozsvath_szabo_tau": "tau",
    "three_genus": "seifert_genus",
    "fibered": "fibered",
    "nu": "nu",
    "epsilon": "epsilon",
    "l_space_knot": "L_space_knot",
}
_COVERED = {"knot_floer_homology"} | set(_KFH_SCALAR)


class HFKValidator:
    name = "knot_floer_homology"
    covered_invariants = _COVERED

    def is_available(self) -> bool:
        try:
            import knot_floer_homology  # noqa: F401
        except ImportError:
            return False
        return True

    def version_info(self) -> dict:
        from importlib.metadata import PackageNotFoundError
        from importlib.metadata import version as _packageVersion

        try:
            return {"knot_floer_homology": _packageVersion("knot_floer_homology")}
        except PackageNotFoundError:
            return {"knot_floer_homology": "absent"}

    def known_value(self, knot, invariant: str) -> Any | None:
        """kfh's value, or None when it cannot check this input."""
        if invariant not in _COVERED or not knot.pd_code:
            return None
        from ..diagrams.links import component_count
        if component_count(knot.pd_code) > 1:
            return None   # knot_floer_homology computes only knot projections, not links
        out = raw_hfk(knot)
        if invariant == "knot_floer_homology":
            # kfh keys ranks (Alexander, Maslov).
            return {
                (maslov, alexander): rank
                for (alexander, maslov), rank in out["ranks"].items()
            }
        return out[_KFH_SCALAR[invariant]]


def raw_hfk(knot) -> dict:
    """kfh's own output for the knot's PD."""
    import knot_floer_homology as kfh

    return kfh.pd_to_hfk([list(crossing) for crossing in knot.pd_code])
