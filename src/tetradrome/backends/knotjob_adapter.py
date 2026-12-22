# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""KnotJob as a validator: Khovanov over F2 and Q (mirrored) and Rasmussen s (negated)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile

_COVERED = {"khovanov_homology", "rational_khovanov_homology", "rasmussen_s"}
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


def _unreduced_even_torsion(text: str) -> dict[tuple[int, int], int]:
    """Even torsion of the unreduced homology; the reduced section has its own."""
    torsion_line = re.compile(r"^Torsion of order (\d+)\s*:\s*(.*)$")
    merged: dict[tuple[int, int], int] = {}
    in_unreduced = False
    for line in (raw.strip() for raw in text.splitlines()):
        match = torsion_line.match(line)
        if match:
            if in_unreduced and int(match.group(1)) % 2 == 0:
                for key, count in _parse_khovanov(match.group(2)).items():
                    merged[key] = merged.get(key, 0) + count
        elif "Homology" in line:
            in_unreduced = line.startswith("Integral unreduced Khovanov Homology")
    return merged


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


def _f2_from_integral(free, torsion) -> dict[tuple[int, int], int]:
    """F2 dimensions from integral free ranks and even torsion."""
    f2 = dict(free)
    for (h, q), count in torsion.items():
        f2[(h, q)] = f2.get((h, q), 0) + count
        f2[(h - 1, q)] = f2.get((h - 1, q), 0) + count
    return {key: rank for key, rank in f2.items() if rank}


def _mirror(groups) -> dict[tuple[int, int], int]:
    return {(-h, -q): rank for (h, q), rank in groups.items()}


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
            return -int(s_text)
        free_text = _field_after_colon(text, "Integral unreduced Khovanov Homology")
        if free_text is None:
            raise ValueError("no integral Khovanov line in knotjob output")
        free = _parse_khovanov(free_text)
        if invariant == "rational_khovanov_homology":
            return _mirror(free)
        return _mirror(_f2_from_integral(free, _unreduced_even_torsion(text)))
