# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""KhoHo as a validator: Khovanov homology over Z (with torsion), over Q and F2, and its width.

KhoHo gives the free ranks as KhPol_Q and the torsion as KhPol_T, a polynomial whose extra
variables mark torsion of order above two (see its source). Knot Khovanov torsion is almost always
Z/2; when KhoHo reports a higher order this adapter cannot place, it declines the integral family
(returns None) rather than guess -- the rational family needs no torsion and is always answered.
"""
from __future__ import annotations

import ast
import os
import shutil
import subprocess

from ..diagrams.links import component_count
from . import khovanov_groups

_COVERED = {
    "rational_khovanov_homology", "integral_khovanov_homology", "khovanov_homology",
    "khovanov_width",
}

# gp expands a Khovanov polynomial into [h, q, coefficient] rows -- it prints fractions and factored
# terms otherwise. KhPol_Q is in (q, t); KhPol_T is in (Q, t) plus a variable per torsion order over
# two, which is what "higher" counts, so its own rows are trusted only when higher is zero.
_PROGRAM = """D = init_diagr([%s], "tetradrome");
expand(P, V) = {my(Nu = numerator(P), De = denominator(P), a = poldegree(De, V), b = poldegree(De, t), L = List()); for (i = 0, poldegree(Nu, t), c = polcoeff(Nu, i, t); if (c != 0, for (j = 0, poldegree(c, V), m = polcoeff(c, j, V); if (m != 0, listput(L, [i - b, j - a, m]))))); Vec(L);};
Pq = KhPol_Q(D);
Pt = KhPol_T(D);
print("KHFREE ", expand(Pq, q));
higher = if (Pt == 0, 0, #select(v -> (v != Q) && (v != t), variables(Pt)));
print("KHHIGHER ", higher);
print("KHTORS ", if (Pt == 0 || higher != 0, [], expand(Pt, Q)));
"""


def _rows(text: str, label: str) -> list:
    """The one ``LABEL [[h, q, n], ...]`` line of a run, as a list of ``[h, q, n]``."""
    lines = [line for line in text.splitlines() if line.startswith(label + " ")]
    if len(lines) != 1:
        raise ValueError(f"expected one {label} line in khoho output, found {len(lines)}")
    return ast.literal_eval(lines[0].split(" ", 1)[1])


def _flag(text: str, label: str) -> int:
    lines = [line for line in text.splitlines() if line.startswith(label + " ")]
    if len(lines) != 1:
        raise ValueError(f"expected one {label} line in khoho output, found {len(lines)}")
    return int(lines[0].split(" ", 1)[1].strip())


def _free(free_rows) -> dict:
    """``{(h, q): rank}`` free part, raising on a non-positive or empty rank."""
    groups: dict = {}
    for h, q, rank in free_rows:
        if rank <= 0:
            raise ValueError(f"non-positive KhoHo free rank {rank} at {(h, q)}")
        groups[h, q] = groups.get((h, q), 0) + rank
    if not groups:
        raise ValueError("empty Khovanov homology from KhoHo (never zero for a knot)")
    return groups


def _integral(text: str) -> dict | None:
    """``{(h, q): (free rank, torsion orders)}``, or None when KhoHo reports torsion over order two."""
    if _flag(text, "KHHIGHER"):
        return None
    groups = {key: (rank, ()) for key, rank in _free(_rows(text, "KHFREE")).items()}
    for h, q, count in _rows(text, "KHTORS"):
        if count <= 0:
            raise ValueError(f"non-positive KhoHo torsion count {count} at {(h, q)}")
        free, orders = groups.get((h, q), (0, ()))
        groups[h, q] = (free, orders + (2,) * count)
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
        if component_count(knot.pd_code) > 1:
            return None   # KhoHo orients a link's Khovanov homology unlike the native convention
        text = raw_khoho(knot)
        if invariant == "rational_khovanov_homology":
            return _free(_rows(text, "KHFREE"))
        integral = _integral(text)
        if integral is None:
            return None
        if invariant == "integral_khovanov_homology":
            return integral
        if invariant == "khovanov_width":
            return khovanov_groups.width(integral)
        return khovanov_groups.over_f2(integral)
