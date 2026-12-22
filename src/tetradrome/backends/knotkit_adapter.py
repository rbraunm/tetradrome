# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""knotkit as a validator: Rasmussen s over Q."""
from __future__ import annotations

import os
import re
import shutil
import subprocess

_COVERED = {"rasmussen_s"}
# It packs a resolution into 32 bits and aborts on a larger diagram.
_MOST_CROSSINGS = 32
_S_LINE = re.compile(r"^s\(.*\) = (-?\d+)$")


def _oracle_home() -> str:
    return os.environ.get("ORACLE_HOME", "/opt/oracles")


def _bracket(knot) -> str:
    return "PD[" + ",".join("X[%d,%d,%d,%d]" % tuple(c) for c in knot.pd_code) + "]"


def raw_knotkit_s(knot) -> str:
    """One ``kk s -f Q`` run on the knot's PD; returns its stdout."""
    return subprocess.run(
        ["kk", "s", "-f", "Q", _bracket(knot)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def parse_s(text: str) -> int:
    """s from ``kk s`` output."""
    matches = (_S_LINE.match(line.strip()) for line in text.splitlines())
    values = [int(match.group(1)) for match in matches if match]
    if len(values) != 1:
        raise ValueError(f"expected one s line in kk output, found {len(values)}: {text[:80]!r}")
    return values[0]


class KnotkitValidator:
    name = "knotkit"
    covered_invariants = _COVERED

    def is_available(self) -> bool:
        return shutil.which("kk") is not None

    def version_info(self) -> dict:
        done = subprocess.run(
            ["git", "-C", os.path.join(_oracle_home(), "knotkit"), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
        )
        sha = done.stdout.strip()
        return {"knotkit": f"git:{sha}" if done.returncode == 0 and sha else "absent"}

    def known_value(self, knot, invariant: str):
        """knotkit's value, or None when it cannot check this input."""
        if invariant not in _COVERED or not 0 < len(knot.pd_code) <= _MOST_CROSSINGS:
            return None
        return parse_s(raw_knotkit_s(knot))
