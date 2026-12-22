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


_KHOVANOV_COLUMN = {
    "integral_khovanov_homology": "khovanov_unreduced_integral_vector",
    "reduced_integral_khovanov_homology": "khovanov_reduced_integral_vector",
    "reduced_integral_odd_khovanov_homology": "khovanov_odd_integral_vector",
    "reduced_khovanov_homology": "khovanov_reduced_mod2_vector",
    "reduced_rational_khovanov_homology": "khovanov_reduced_rational_vector",
}


# column, and what one step of its exponents is
_SKEIN_COLUMN = {"homfly_polynomial": ("homfly_polynomial_vector", 2),
                 "kauffman_polynomial": ("kauffman_polynomial_vector", 1)}


def _skein_polynomial(vector, step: int) -> dict:
    """``[low, high, [low, high, coefficients...], ...]`` as ``{(v or a, z): coefficient}``."""
    low, _, *rows = vector
    return dict(sorted(((step * (first + k), step * (low + power)), c)
                       for power, (first, _, *coefficients) in enumerate(rows)
                       for k, c in enumerate(coefficients) if c))


def _ascending(text: str) -> tuple[int, tuple[int, ...]]:
    """A polynomial in x written out, as (lowest exponent, coefficients)."""
    powers: dict = {}
    for sign, size, variable, power in re.findall(r"([+-]?)(\d*)\*?(x?)(?:\^(\d+))?",
                                                  text.replace(" ", "")):
        if size or variable:
            exponent = int(power) if power else len(variable)
            powers[exponent] = int(f"{sign}{size or 1}")
    low, high = min(powers), max(powers)
    return low, tuple(powers.get(exponent, 0) for exponent in range(low, high + 1))


def _khovanov_rows(name: str, invariant: str):
    """The stored [torsion order, multiplicity, i, j] rows, or None."""
    raw = lookup(name).get(_KHOVANOV_COLUMN[invariant])
    return None if _blank(raw) else ast.literal_eval(str(raw))


def _khovanov_groups(rows) -> dict:
    """``{(i, j): (free rank, torsion orders)}``."""
    groups: dict = {}
    for order, times, i, j in rows:
        free, torsion = groups.get((i, j), (0, ()))
        groups[i, j] = ((free + times, torsion) if order == 0
                        else (free, tuple(sorted(torsion + (order,) * times))))
    return groups


def _khovanov_answer(name: str, invariant: str):
    """The unreduced theories over a field follow from the integral one."""
    if invariant in _KHOVANOV_COLUMN:
        rows = _khovanov_rows(name, invariant)
        if rows is None:
            return None
        if "integral" in invariant:
            return _khovanov_groups(rows)
        return {(i, j): times for _, times, i, j in rows}
    rows = _khovanov_rows(name, "integral_khovanov_homology")
    if rows is None:
        return None
    ranks: dict = {}
    for order, times, i, j in rows:
        if order == 0:
            ranks[i, j] = ranks.get((i, j), 0) + times
        elif invariant == "khovanov_homology" and order % 2 == 0:
            ranks[i, j] = ranks.get((i, j), 0) + times
            ranks[i - 1, j] = ranks.get((i - 1, j), 0) + times
    return ranks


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

    if invariant == "torsion_numbers":
        raw = lookup(name).get(invariant)
        if _blank(raw):
            return None
        # KnotInfo writes [1] for a homology sphere.
        return {sheets: tuple(order for order in orders if order != 1)
                for sheets, orders in ast.literal_eval(str(raw))}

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

    if invariant in _SKEIN_COLUMN:
        column, step = _SKEIN_COLUMN[invariant]
        raw = lookup(name).get(column)
        return None if _blank(raw) else _skein_polynomial(ast.literal_eval(str(raw)), step)
    if invariant == "q_polynomial":
        raw = lookup(name).get(invariant)
        return None if _blank(raw) else _ascending(str(raw))

    if invariant in _KHOVANOV_COLUMN or invariant in ("khovanov_homology",
                                                      "rational_khovanov_homology"):
        return _khovanov_answer(name, invariant)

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
