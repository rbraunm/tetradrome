# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""SageMath as a validator: the classical invariants, Khovanov over F2 and Q."""
from __future__ import annotations

import ast
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction
from math import floor

_COVERED = {
    "signature", "determinant", "alexander_polynomial", "arf_invariant", "jones_polynomial",
    "signature_function", "rational_khovanov_homology", "khovanov_homology", "homfly_polynomial",
}
_TESTED = {"signature_function"}

# Read off SageMath 9.5 by scripts/verify_sage_conventions.py; run it again after any upgrade.
_VERIFIED_VERDICTS: dict[str, str] = {
    "signature": "NEGATED",
    "determinant": "DIRECT",
    "alexander_polynomial": "CANONICAL",
    "arf_invariant": "DIRECT",
    "jones_polynomial": "NEGATED_EXPONENTS",
    "homfly_polynomial": "MIRRORED",
    "rational_khovanov_homology": "MIRRORED",
    "khovanov_homology": "MIRRORED",
}


# One print per field, composed per request, so a signature check never waits for Khovanov.
_TAG_LINES = {
    "JONES": (
        "J = L.jones_polynomial()\n"
        'print("JONES", {int(e): int(c) for c, e in J.coefficients()})'
    ),
    "HOMFLY": (
        'P = L.homfly_polynomial(normalization="vz")\n'
        'print("HOMFLY", {(int(v), int(z)): int(c) for (v, z), c in P.dict().items()})'
    ),
    "ALEXANDER": (
        "A = L.alexander_polynomial()\n"
        'print("ALEXANDER", {int(k): int(v) for k, v in A.dict().items()})'
    ),
    "SIGNATURE": 'print("SIGNATURE", int(L.signature()))',
    "DETERMINANT": 'print("DETERMINANT", int(L.determinant()))',
    "ARF": 'print("ARF", int(Knot(L.pd_code()).arf_invariant()))',
    "KHOVANOV": (
        "K = L.khovanov_homology()\n"
        "kh = {}\n"
        "for q in K:\n"
        "    for h in K[q]:\n"
        "        inv = tuple(int(x) for x in K[q][h].invariants())\n"
        "        if inv:\n"
        "            kh[(int(h), int(q))] = inv\n"
        'print("KHOVANOV", kh)'
    ),
}

_NEEDED_TAGS = {
    "signature": ("SIGNATURE",),
    "determinant": ("DETERMINANT",),
    "alexander_polynomial": ("ALEXANDER",),
    "arf_invariant": ("ARF",),
    "jones_polynomial": ("JONES",),
    "homfly_polynomial": ("HOMFLY",),
    "rational_khovanov_homology": ("KHOVANOV",),
    "khovanov_homology": ("KHOVANOV",),
}


def sage_fields(knot, tags) -> dict:
    """One sage run on the knot's PD computing exactly ``tags`` -> {tag: parsed value}."""
    return _run(knot, {tag: _TAG_LINES[tag] for tag in tags})


def _run(knot, lines: dict) -> dict:
    pd = repr([list(crossing) for crossing in knot.pd_code])
    script = "L = Link(%s)\n%s\n" % (pd, "\n".join(lines.values()))
    tags = tuple(lines)
    with tempfile.TemporaryDirectory() as work:
        path = os.path.join(work, "compute.sage")
        with open(path, "w") as handle:
            handle.write(script)
        proc = subprocess.run(["sage", path], check=True, capture_output=True, text=True)
    fields = {}
    for line in proc.stdout.splitlines():
        for tag in tags:
            if line.startswith(tag + " "):
                fields[tag] = ast.literal_eval(line[len(tag) + 1:])
    missing = [tag for tag in tags if tag not in fields]
    if missing:
        raise ValueError("sage output missing %s" % ", ".join(missing))
    return fields


def _canonical_jones(poly: dict[int, int]):
    from ..invariants import jones

    low, high = min(poly), max(poly)
    return jones.canonical_laurent(low, [poly.get(e, 0) for e in range(low, high + 1)])


def _canonical_alexander(poly: dict[int, int]):
    from ..invariants import seifert

    low, high = min(poly), max(poly)
    return seifert.canonical_alexander([poly.get(e, 0) for e in range(low, high + 1)])


def _free_and_torsion(cells):
    """Free ranks and even-torsion counts from invariant factors."""
    free, torsion = {}, {}
    for key, factors in cells.items():
        rank = sum(1 for x in factors if x == 0)
        even = sum(1 for x in factors if x != 0 and x % 2 == 0)
        if rank:
            free[key] = rank
        if even:
            torsion[key] = even
    return free, torsion


def _f2_from_integral(free, torsion):
    f2 = dict(free)
    for (h, q), count in torsion.items():
        f2[(h, q)] = f2.get((h, q), 0) + count
        f2[(h - 1, q)] = f2.get((h - 1, q), 0) + count
    return {key: rank for key, rank in f2.items() if rank}


def _mirror_groups(groups):
    return {(-h, -q): rank for (h, q), rank in groups.items()}


_TRANSFORMS = {
    ("signature", "DIRECT"): lambda f: f["SIGNATURE"],
    ("signature", "NEGATED"): lambda f: -f["SIGNATURE"],
    ("determinant", "DIRECT"): lambda f: f["DETERMINANT"],
    ("arf_invariant", "DIRECT"): lambda f: f["ARF"],
    ("alexander_polynomial", "CANONICAL"): lambda f: _canonical_alexander(f["ALEXANDER"]),
    ("jones_polynomial", "DIRECT"): lambda f: _canonical_jones(f["JONES"]),
    ("jones_polynomial", "NEGATED_EXPONENTS"): lambda f: _canonical_jones(
        {-e: c for e, c in f["JONES"].items()}
    ),
    ("homfly_polynomial", "DIRECT"): lambda f: f["HOMFLY"],
    ("homfly_polynomial", "MIRRORED"): lambda f: {
        (-v, z): -c if z % 2 else c for (v, z), c in f["HOMFLY"].items()},
    ("rational_khovanov_homology", "DIRECT"): lambda f: _free_and_torsion(f["KHOVANOV"])[0],
    ("rational_khovanov_homology", "MIRRORED"): lambda f: _mirror_groups(
        _free_and_torsion(f["KHOVANOV"])[0]
    ),
    ("khovanov_homology", "DIRECT"): lambda f: _f2_from_integral(
        *_free_and_torsion(f["KHOVANOV"])
    ),
    ("khovanov_homology", "MIRRORED"): lambda f: _mirror_groups(
        _f2_from_integral(*_free_and_torsion(f["KHOVANOV"]))
    ),
}


def candidate_labels(invariant: str) -> tuple[str, ...]:
    """The verdict labels the probe tests for ``invariant``, from the transform table."""
    return tuple(label for (name, label) in _TRANSFORMS if name == invariant)


def _between(low, high):
    """The fraction of least denominator strictly between two numbers."""
    denominator = 1
    while True:
        numerator = floor(low * denominator) + 1
        if numerator < high * denominator:
            return Fraction(numerator, denominator)
        denominator += 1


class SageValidator:
    name = "sage"
    covered_invariants = _COVERED
    tested_invariants = _TESTED

    def is_available(self) -> bool:
        return shutil.which("sage") is not None

    def version_info(self) -> dict:
        if not self.is_available():
            return {"sage": "absent"}
        proc = subprocess.run(["sage", "--version"], capture_output=True, text=True)
        line = (proc.stdout or proc.stderr).strip().splitlines()[0]
        return {"sage": line.split(",", 1)[0].strip()}

    def known_value(self, knot, invariant: str):
        """Sage's value, or None when it cannot check this input."""
        if invariant not in _COVERED - _TESTED or not knot.pd_code:
            return None
        if invariant == "signature":
            from ..diagrams.links import component_count

            if component_count(knot.pd_code) > 1:
                # A link's signature depends on the orientation of each component, which Sage reads
                # from the diagram while the native value is of the braid closure's own orientation;
                # the two need not agree, so Sage does not cross-check a link's signature.
                return None
        label = _VERIFIED_VERDICTS[invariant]
        fields = sage_fields(knot, _NEEDED_TAGS[invariant])
        return _TRANSFORMS[(invariant, label)](fields)

    def contradiction(self, knot, invariant: str, value):
        """The signature function sampled once between breaks, where it differs; else None."""
        angles = [Fraction(0), *(Fraction(point.angle) for point in value), Fraction(1)]
        expected = [0, *(point.after for point in value)]
        # The angles are rounded, so keep clear of them: 1/6 is a break written 0.1666666667.
        margin = Fraction(1, 10 ** 8)
        samples = [_between(low + margin, high - margin) for low, high in zip(angles, angles[1:])]
        points = ", ".join(f"pi*I*{at.numerator}/{at.denominator}" for at in samples)
        fields = _run(knot, {"OMEGA": f'print("OMEGA", [int(L.omega_signature(exp(x))) '
                                      f'for x in [{points}]])'})
        found = [-signature for signature in fields["OMEGA"]]
        return None if found == expected else dict(zip(map(str, samples), found))
