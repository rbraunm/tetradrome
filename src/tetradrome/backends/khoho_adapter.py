# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""KhoHo as a validator: rational Khovanov homology from its KhPol_Q, over PARI/gp."""
from __future__ import annotations

import ast
import os
import shutil
import subprocess

_COVERED = {"rational_khovanov_homology"}

# gp expands KhPol_Q into [h, q, rank] rows, because it prints fractions and factored terms.
_PROGRAM = """D = init_diagr([%s], "tetradrome");
P = KhPol_Q(D);
Nu = numerator(P); De = denominator(P);
a = poldegree(De, q); b = poldegree(De, t);
L = List();
for (i = 0, poldegree(Nu, t), c = polcoeff(Nu, i, t); if (c != 0, for (j = 0, poldegree(c, q), m = polcoeff(c, j, q); if (m != 0, listput(L, [i - b, j - a, m])))));
print("KHOHO_ROWS ", Vec(L));
"""


def _groups(text: str) -> dict:
    """The one ``KHOHO_ROWS [[h, q, rank], ...]`` line of a run -> ``{(h, q): rank}``."""
    lines = [line for line in text.splitlines() if line.startswith("KHOHO_ROWS ")]
    if len(lines) != 1:
        raise ValueError(f"expected one KHOHO_ROWS line in khoho output, found {len(lines)}")
    groups: dict = {}
    for h, q, rank in ast.literal_eval(lines[0].split(" ", 1)[1]):
        if rank <= 0:
            raise ValueError(f"non-positive KhoHo rank {rank} at {(h, q)}")
        groups[h, q] = groups.get((h, q), 0) + rank
    if not groups:
        raise ValueError("empty Khovanov homology from KhoHo (never zero for a knot)")
    return groups


def raw_khoho(knot) -> str:
    """One KhoHo (gp) run on the knot's PD; the program is read on stdin."""
    matrix = ";".join(",".join(str(x) for x in crossing) for crossing in knot.pd_code)
    return subprocess.run(["khoho"], input=_PROGRAM % matrix, check=True, capture_output=True,
                          text=True).stdout


class KhoHoValidator:
    name = "khoho"
    covered_invariants = _COVERED

    def is_available(self) -> bool:
        return shutil.which("khoho") is not None

    def version_info(self) -> dict:
        home = os.path.join(os.environ.get("ORACLE_HOME", "/opt/oracles"), "khoho")
        done = subprocess.run(["git", "-C", home, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True)
        sha = done.stdout.strip()
        return {"khoho": f"git:{sha}" if done.returncode == 0 and sha else "absent"}

    def known_value(self, knot, invariant: str):
        """KhoHo's value, or None when it cannot check this input."""
        if invariant not in _COVERED or not knot.pd_code:
            return None
        return _groups(raw_khoho(knot))
