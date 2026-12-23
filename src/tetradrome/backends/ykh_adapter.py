# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""ykh (Taketo Sano's yui, MIT) as a Khovanov homology oracle.

``ykh kh -t <ring> [-r] <pd>`` prints the Khovanov homology as a table of groups, quantum degree j
down the rows and homological degree i across the columns; over a field each entry is a rank. Its
gradings match this project's directly, verified on 3_1, 4_1 and 5_1 (unreduced and reduced, over Q
and F2). The link is given as its PD code, so no KnotInfo data download is needed.
"""
from __future__ import annotations

import os
import shutil
import subprocess

_COVERED = {
    "khovanov_homology", "rational_khovanov_homology",
    "reduced_khovanov_homology", "reduced_rational_khovanov_homology",
}
_RING = {
    "khovanov_homology": "F2", "rational_khovanov_homology": "Q",
    "reduced_khovanov_homology": "F2", "reduced_rational_khovanov_homology": "Q",
}
_REDUCED = {"reduced_khovanov_homology", "reduced_rational_khovanov_homology"}


def _ykh() -> str:
    return os.environ.get("YKH", "ykh")


def _pd_argument(pd_code) -> str:
    return "[" + ",".join("[" + ",".join(str(arc) for arc in crossing) + "]"
                          for crossing in pd_code) + "]"


def _cell_rank(cell: str) -> int:
    """The rank a table cell carries over a field: ``.`` is zero, ``Q``/``F2`` one, ``Q^k`` k."""
    if cell == ".":
        return 0
    return int(cell.split("^")[1]) if "^" in cell else 1


def _parse_table(text: str) -> dict:
    """``{(i, j): rank}`` from ykh's table over a field; zero cells are dropped."""
    groups = {}
    columns = None
    for line in text.splitlines():
        tokens = line.split()
        if not tokens:
            continue
        if columns is None:
            if tokens[0].startswith("j"):   # the "j\i <i0> <i1> ..." header row
                columns = [int(token) for token in tokens[1:]]
            continue
        row = int(tokens[0])
        for column, cell in zip(columns, tokens[1:]):
            rank = _cell_rank(cell)
            if rank:
                groups[(column, row)] = rank
    return groups


def _run(knot, invariant: str) -> dict:
    command = [_ykh(), "kh", "-t", _RING[invariant]]
    if invariant in _REDUCED:
        command.append("-r")
    command.append(_pd_argument(knot.pd_code))
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    return _parse_table(done.stdout)


class YkhValidator:
    """ykh (yui) as a validator of the Khovanov homologies over Q and F2, reduced and unreduced."""

    name = "ykh"
    covered_invariants = _COVERED

    def is_available(self) -> bool:
        return shutil.which(_ykh()) is not None

    def version_info(self) -> dict:
        if not self.is_available():
            return {"ykh": "absent"}
        done = subprocess.run([_ykh(), "--version"], capture_output=True, text=True)
        return {"ykh": (done.stdout or done.stderr).strip() or "unknown"}

    def known_value(self, knot, invariant: str):
        if invariant not in _COVERED or not knot.pd_code:
            return None
        return _run(knot, invariant)
