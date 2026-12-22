# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""KnotJob as a validator: integral Khovanov and what follows from it, and Rasmussen s."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile

_COVERED = {
    "khovanov_homology", "rational_khovanov_homology", "integral_khovanov_homology",
    "reduced_khovanov_homology", "reduced_rational_khovanov_homology",
    "reduced_integral_khovanov_homology", "khovanov_width", "rasmussen_s",
}
_JAR_RELATIVE_PATH = "knotjob/KnotJob/KnotJob.jar"


def _oracle_home() -> str:
    return os.environ.get("ORACLE_HOME", "/opt/oracles")


def _bracket_pd(knot) -> str:
    """Tetradrome's PD as the ``PD[X[...],...]`` bracket string KnotJob reads."""
    return "PD[" + ",".join(
        "X[%d,%d,%d,%d]" % tuple(crossing) for crossing in knot.pd_code
    ) + "]"


def _field_after_colon(text: str, marker: str) -> str | None:
    """Text after ``:`` on the first line containing ``marker``, or None."""
    for line in text.splitlines():
        if marker in line:
            return line.split(":", 1)[1].strip()
    return None


def _groups(text: str, heading: str) -> dict:
    """``{(h, q): (free rank, torsion orders)}`` of the homology under ``heading``."""
    torsion_line = re.compile(r"^Torsion of order (\d+)\s*:\s*(.*)$")
    groups: dict = {}
    inside = found = False
    for line in (raw.strip() for raw in text.splitlines()):
        match = torsion_line.match(line)
        if match and inside:
            for key, count in _parse_khovanov(match.group(2)).items():
                free, orders = groups.get(key, (0, ()))
                groups[key] = (free, tuple(sorted(orders + (int(match.group(1)),) * count)))
        elif "Homology" in line:
            inside = line.startswith(heading)
            if inside:
                found = True
                for key, count in _parse_khovanov(line.split(":", 1)[1]).items():
                    groups[key] = (count, ())
    if not found:
        raise ValueError(f"no {heading!r} line in knotjob output")
    return groups


def _over_q(groups: dict) -> dict:
    return {key: free for key, (free, _) in groups.items() if free}


def _over_f2(groups: dict) -> dict:
    """By universal coefficients: Z/2^k gives a class at its degree and one below."""
    ranks: dict = {}
    for (h, q), (free, orders) in groups.items():
        even = sum(1 for order in orders if order % 2 == 0)
        ranks[h, q] = ranks.get((h, q), 0) + free + even
        ranks[h - 1, q] = ranks.get((h - 1, q), 0) + even
    return {key: rank for key, rank in ranks.items() if rank}


def _monomial(term: str) -> tuple[tuple[int, int], int]:
    """A ``c t^h q^q`` monomial as ((h, q), coefficient)."""
    term = term.replace("*", "").strip()
    leading = re.match(r"[+-]?\d+", term)
    coefficient = int(leading.group(0)) if leading else 1
    t_part = re.search(r"t(\^-?\d+)?", term)
    h = 0 if t_part is None else (int(t_part.group(1)[1:]) if t_part.group(1) else 1)
    q_part = re.search(r"q(\^-?\d+)?", term)
    q = 0 if q_part is None else (int(q_part.group(1)[1:]) if q_part.group(1) else 1)
    return (h, q), coefficient


def _parse_khovanov(text: str) -> dict[tuple[int, int], int]:
    """Sum of Khovanov monomials in t, q -> {(h, q): rank}, zeros dropped."""
    cleaned = text.replace("(", "").replace(")", "").replace(" ", "")
    groups: dict[tuple[int, int], int] = {}
    for term in cleaned.split("+"):
        if not term:
            continue
        key, coefficient = _monomial(term)
        groups[key] = groups.get(key, 0) + coefficient
    groups = {key: rank for key, rank in groups.items() if rank}
    if not groups:
        raise ValueError(f"empty or unparseable Khovanov polynomial: {text!r}")
    return groups


def raw_knotjob(knot) -> str:
    """One ``knotjob -kb0 -s0`` run on the knot's PD; returns the output file's text."""
    bracket = _bracket_pd(knot)
    with tempfile.TemporaryDirectory() as work:
        with open(os.path.join(work, "knot.txt"), "w") as handle:
            handle.write(bracket + "\n")
        subprocess.run(
            ["knotjob", "knot.txt", "-kb0", "-s0"],
            cwd=work, check=True, capture_output=True, text=True,
        )
        out_path = os.path.join(work, "knot.txt_s0_kb0")
        if not os.path.exists(out_path):
            raise RuntimeError("knotjob wrote no knot.txt_s0_kb0 output file")
        with open(out_path) as handle:
            return handle.read()


class KnotJobValidator:
    name = "knotjob"
    covered_invariants = _COVERED

    def is_available(self) -> bool:
        return shutil.which("knotjob") is not None

    def version_info(self) -> dict:
        import hashlib

        path = os.path.join(_oracle_home(), _JAR_RELATIVE_PATH)
        try:
            with open(path, "rb") as handle:
                digest = hashlib.sha256(handle.read()).hexdigest()[:12]
            return {"knotjob": f"sha256:{digest}"}
        except OSError:
            return {"knotjob": "absent"}

    def known_value(self, knot, invariant: str):
        """KnotJob's value, or None when it cannot check this input."""
        if invariant not in _COVERED or not knot.pd_code:
            return None
        text = raw_knotjob(knot)
        if invariant == "rasmussen_s":
            s_text = _field_after_colon(text, "S-Invariant mod 0")
            if s_text is None:
                raise ValueError("no s-invariant line in knotjob output")
            return int(s_text)
        reduced = invariant.startswith("reduced")
        groups = _groups(text, "Integral reduced" if reduced else "Integral unreduced")
        if invariant == "khovanov_width":
            diagonals = {q - 2 * h for h, q in groups}
            return (max(diagonals) - min(diagonals)) // 2 + 1
        if "integral" in invariant:
            return groups
        return _over_q(groups) if "rational" in invariant else _over_f2(groups)
