# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The KnotInfo validation roster for the grid-Floer engine."""
from __future__ import annotations

import ast

from ...backends import knotinfo_backend as ki

_REQUIRED = (
    "grid_notation",
    "hfk_polynomial_vector",
    "ozsvath_szabo_tau_invariant",
    "three_genus",
)


def _blank(value) -> bool:
    return value is None or str(value).strip() in ("", "does not exist")


def floer_roster(max_n: int) -> list[tuple[str, int]]:
    """``(name, n)`` of the validated knots of grid number at most ``max_n``."""
    out: list[tuple[str, int]] = []
    for row in ki.rows():
        if any(_blank(row.get(col)) for col in _REQUIRED):
            continue
        try:
            n = len(ast.literal_eval(row["grid_notation"])) // 2
        except (ValueError, SyntaxError):
            continue
        if n <= max_n:
            out.append((row["name"], n))
    out.sort(key=lambda item: (item[1], item[0]))
    return out
