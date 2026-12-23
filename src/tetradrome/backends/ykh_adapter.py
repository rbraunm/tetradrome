# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""ykh (Taketo Sano's yui, MIT) as a Khovanov homology oracle.

``ykh kh -t <ring> [-r] -f tex <pd>`` prints the Khovanov homology as a LaTeX table of groups,
quantum degree j down the rows and homological degree i across the columns; over a field each entry
is a rank (its superscript). The LaTeX form is read rather than the unicode one, whose rank
superscript and field-name subscript are easy to confuse. The gradings match this project's
directly, verified on knots and links (3_1, 4_1, 5_1, 7_4, 6_2, the Hopf link). The link is given as
its PD code, so no KnotInfo data download is needed.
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
    """The rank a LaTeX table cell carries over a field: ``.`` is zero, ``\\mathbb{Q}`` one, and a
    ``^{k}`` superscript gives k. The field name's own subscript (``\\mathbb{F}_2``) is not a rank."""
    cell = cell.strip().strip("$").strip()
    if cell in (".", ""):
        return 0
    return int(cell.split("^{")[1].rstrip("}")) if "^{" in cell else 1


def _parse_table(text: str) -> dict:
    """``{(i, j): rank}`` from ykh's LaTeX table over a field; zero cells are dropped.

    Each body row is ``$j$ & $cell_0$ & ... \\\\``; the header row carries ``\\backslash`` and the
    homological degrees. The LaTeX form is parsed rather than the unicode one so a rank superscript
    is never confused with a field-name subscript.
    """
    groups = {}
    columns = None
    for line in text.splitlines():
        if "&" not in line:
            continue
        fields = line.strip().rstrip("\\").strip().split("&")
        head = fields[0].strip().strip("$").strip()
        cells = fields[1:]
        if columns is None:
            if "backslash" in head:   # the "j \backslash i" header
                columns = [int(cell.strip().strip("$")) for cell in cells]
            continue
        try:
            row = int(head)
        except ValueError:
            continue
        for column, cell in zip(columns, cells):
            rank = _cell_rank(cell)
            if rank:
                groups[(column, row)] = rank
    return groups


def _run(knot, invariant: str) -> dict:
    command = [_ykh(), "kh", "-t", _RING[invariant], "-f", "tex"]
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
