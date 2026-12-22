# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The KnotInfo table: tabulated diagrams, and tabulated answers that validate."""
from __future__ import annotations

import ast
import re
from decimal import Decimal

from ..errors import BackendUnavailable, UnknownKnot

_TABLE: list[dict] | None = None
_BY_NAME: dict[str, dict] | None = None

# KnotInfo's nu is not here: it lists nu = tau where epsilon = -1, and nu is tau + 1 there.
_INTEGER_COLUMN = {
    "determinant": "determinant",
    "signature": "signature",
    "arf_invariant": "arf_invariant",
    "rasmussen_s": "rasmussen_invariant",
    "ozsvath_szabo_tau": "ozsvath_szabo_tau_invariant",
    "three_genus": "three_genus",
    "epsilon": "epsilon",
}
_YES_NO_COLUMN = {
    "fibered": ("fibered", {"Y": True, "N": False}),
    "l_space_knot": ("l_space", {"Yes": True, "No": False}),
}

# e.g. "11n34" -> ("11n", "34");  "10_124" already has the underscore.
_ALPHA_FORM = re.compile(r"^(\d+[a-zA-Z])(\d+)$")


def _blank(raw) -> bool:
    return raw is None or str(raw).strip() in ("", "does not exist")


def _khovanov_integral_vector(name: str):
    """Unreduced integral Khovanov as [torsion, multiplicity, i, j] rows, or None."""
    raw = lookup(name).get("khovanov_unreduced_integral_vector")
    if _blank(raw):
        return None
    return ast.literal_eval(str(raw))


def _khovanov_free_ranks(name: str):
    """Rational (torsion-free) unreduced Khovanov: dim_Q Kh^{i,j} = the free summands."""
    vec = _khovanov_integral_vector(name)
    if vec is None:
        return None
    out: dict[tuple[int, int], int] = {}
    for torsion, mult, i, j in vec:
        if torsion == 0:
            out[(i, j)] = out.get((i, j), 0) + mult
    return out


def _khovanov_mod2(name: str):
    """Over F2: free rank, plus 2-torsion at (i, j) and at (i + 1, j)."""
    vec = _khovanov_integral_vector(name)
    if vec is None:
        return None
    free: dict[tuple[int, int], int] = {}
    tor2: dict[tuple[int, int], int] = {}
    for torsion, mult, i, j in vec:
        if torsion == 0:
            free[(i, j)] = free.get((i, j), 0) + mult
        elif torsion % 2 == 0:
            tor2[(i, j)] = tor2.get((i, j), 0) + mult
    out: dict[tuple[int, int], int] = {}
    for (i, j) in set(free) | set(tor2) | {(i - 1, j) for (i, j) in tor2}:
        d = free.get((i, j), 0) + tor2.get((i, j), 0) + tor2.get((i + 1, j), 0)
        if d:
            out[(i, j)] = d
    return out


def _load():
    global _TABLE, _BY_NAME
    if _BY_NAME is not None:
        return
    try:
        import database_knotinfo
    except ImportError as exc:
        raise BackendUnavailable(
            "KnotInfo backend needs 'database_knotinfo' (a core dependency; "
            "reinstall with 'pip install -e .' or 'pip install database_knotinfo')."
        ) from exc
    rows = [
        r
        for r in database_knotinfo.link_list()
        if isinstance(r, dict) and r.get("name") and r.get("name") != "Name"
    ]
    _TABLE = rows
    _BY_NAME = {r["name"]: r for r in rows}


def normalize_name(name: str) -> str:
    """Map a knot name onto KnotInfo's spelling."""
    n = name.strip()
    if n.startswith("K"):
        n = n[1:]
    if "_" in n:
        return n
    m = _ALPHA_FORM.match(n)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    return n


def version() -> str:
    from importlib.metadata import version as _packageVersion

    return _packageVersion("database_knotinfo")


def rows() -> list[dict]:
    """All KnotInfo rows (read-only); loads the table on first use."""
    _load()
    assert _TABLE is not None
    return _TABLE


def lookup(name: str) -> dict:
    """Return the KnotInfo row for a knot, or raise UnknownKnot."""
    _load()
    key = normalize_name(name)
    assert _BY_NAME is not None
    row = _BY_NAME.get(key)
    if row is None:
        raise UnknownKnot(f"{name!r} (normalized {key!r}) is not in KnotInfo.")
    return row


def pd_notation(name: str) -> list:
    """Parse a knot's PD code from KnotInfo into a nested list of ints."""
    raw = lookup(name).get("pd_notation")
    if not raw:
        raise UnknownKnot(f"{name!r} has no pd_notation in KnotInfo.")
    return ast.literal_eval(raw)


def grid_notation(name: str) -> list[list[int]]:
    """A knot's grid as 2n [row, column] markers, 1-based."""
    raw = lookup(name).get("grid_notation")
    if not raw:
        raise UnknownKnot(f"{name!r} has no grid_notation in KnotInfo.")
    return ast.literal_eval(raw)


def hfk_ranks(name: str) -> dict[tuple[int, int], int]:
    """HFK-hat as ``{(Maslov, Alexander): rank}``; the stored order is rank, Alexander, Maslov."""
    raw = lookup(name).get("hfk_polynomial_vector")
    if not raw:
        raise UnknownKnot(f"{name!r} has no hfk_polynomial_vector in KnotInfo.")
    out: dict[tuple[int, int], int] = {}
    for triple in str(raw).strip().strip("[]").split(";"):
        rank, alexander_grading, maslov_grading = (int(v) for v in triple.split(","))
        out[(maslov_grading, alexander_grading)] = rank
    return out


def braid_word(name: str) -> list[int]:
    """Parse a knot's braid word from KnotInfo into a list of nonzero ints."""
    raw = lookup(name).get("braid_notation")
    if not raw:
        raise UnknownKnot(f"{name!r} has no braid_notation in KnotInfo.")
    s = str(raw).strip().replace("{", "[").replace("}", "]").replace(";", ",")
    value = ast.literal_eval(s)
    while isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list) or any(isinstance(v, list) for v in value):
        raise UnknownKnot(f"{name!r} braid_notation is not a flat word: {raw!r}")
    return [int(v) for v in value]


def known_answer(name: str, invariant: str):
    """KnotInfo's stored value for `invariant`, or None if not available."""
    if invariant == "alexander_polynomial":
        raw = lookup(name).get("alexander_polynomial_vector")
        if raw is None or str(raw).strip() in ("", "does not exist"):
            return None
        vec = ast.literal_eval(str(raw))
        return tuple(int(c) for c in vec[2:])  # vec = [low_exp, high_exp, c_low, ...]

    if invariant == "conway_polynomial":
        raw = lookup(name).get("conway_polynomial_vector")
        return None if _blank(raw) else tuple(ast.literal_eval(str(raw))[2:])

    if invariant == "signature_function":
        from ..invariants.signature_function import SignatureBreak

        raw = lookup(name).get("signature_function")
        if _blank(raw):
            return None
        listed = ast.literal_eval(str(raw))
        return tuple(SignatureBreak(Decimal(str(angle)).quantize(Decimal("1e-10")), *around, nullity)
                     for angle, around, nullity in ([] if listed == [0] else listed))

    if invariant == "jones_polynomial":
        raw = lookup(name).get("jones_polynomial_vector")
        if raw is None or str(raw).strip() in ("", "does not exist"):
            return None
        vec = ast.literal_eval(str(raw))
        return (int(vec[0]), tuple(int(c) for c in vec[2:]))

    if invariant == "khovanov_homology":
        return _khovanov_mod2(name)

    if invariant == "rational_khovanov_homology":
        return _khovanov_free_ranks(name)

    if invariant == "knot_floer_homology":
        try:
            return hfk_ranks(name)
        except UnknownKnot:
            return None

    if invariant in _YES_NO_COLUMN:
        column, meaning = _YES_NO_COLUMN[invariant]
        raw = lookup(name).get(column)
        return None if _blank(raw) else meaning[str(raw).strip()]
    if invariant in _INTEGER_COLUMN:
        raw = lookup(name).get(_INTEGER_COLUMN[invariant])
        return None if _blank(raw) else int(str(raw).strip())
    return None
