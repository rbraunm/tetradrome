# SPDX-License-Identifier: Apache-2.0

"""JavaKh as a validator: Khovanov over Z and Q, over F2 by universal coefficients, and its width."""
from __future__ import annotations

import os
import re
import shutil
import subprocess

from . import khovanov_groups

_FROM_INTEGRAL = {
    "integral_khovanov_homology": dict,
    "khovanov_homology": khovanov_groups.over_f2,
    "khovanov_width": khovanov_groups.width,
}
_COVERED = {"rational_khovanov_homology", *_FROM_INTEGRAL}
# Over Q a term has no Z[...]; over Z that lists the orders, 0 being a free summand.
_TERM = re.compile(r"(?:(\d+)\*)?q\^(-?\d+)\*t\^(-?\d+)(?:\*Z\[([\d,]+)\])?")


def _prime_powers(order: int) -> list:
    powers, prime = [], 2
    while order > 1:
        power = 1
        while order % prime == 0:
            order, power = order // prime, power * prime
        if power > 1:
            powers.append(power)
        prime += 1
    return powers


def parse_groups(text: str) -> dict:
    """``{(h, q): (free rank, torsion orders)}`` from JavaKh's one line of output."""
    groups: dict = {}
    for term in text.strip().strip('"').strip().split(" + "):
        match = _TERM.fullmatch(term.strip())
        if match is None:
            raise ValueError(f"unparseable javakh term {term!r}")
        times, q, h, orders = match.groups()
        free, torsion = groups.get((int(h), int(q)), (0, ()))
        for order in (int(entry) for entry in (orders or "0").split(",")):
            if order == 0:
                free += int(times or 1)
            else:
                torsion += tuple(_prime_powers(order)) * int(times or 1)
        groups[int(h), int(q)] = (free, tuple(sorted(torsion)))
    return groups


def raw_javakh(knot, flag: str) -> str:
    """One run on the knot's PD; ``flag`` is ``-Q`` or ``-Z``."""
    bracket = "PD[" + ",".join("X[%d,%d,%d,%d]" % tuple(c) for c in knot.pd_code) + "]"
    return subprocess.run(["javakh", flag], input=bracket + "\n", check=True, capture_output=True,
                          text=True).stdout


class JavaKhValidator:
    name = "javakh"
    covered_invariants = _COVERED

    def is_available(self) -> bool:
        return shutil.which("javakh") is not None

    def version_info(self) -> dict:
        home = os.path.join(os.environ.get("ORACLE_HOME", "/opt/oracles"), "javakh")
        done = subprocess.run(["git", "-C", home, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True)
        sha = done.stdout.strip()
        return {"javakh": f"git:{sha}" if done.returncode == 0 and sha else "absent"}

    def known_value(self, knot, invariant: str):
        """JavaKh's value, or None when it cannot check this input."""
        if invariant not in _COVERED or not knot.pd_code:
            return None
        if invariant in _FROM_INTEGRAL:
            return _FROM_INTEGRAL[invariant](parse_groups(raw_javakh(knot, "-Z")))
        return khovanov_groups.over_q(parse_groups(raw_javakh(knot, "-Q")))
