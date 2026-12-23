# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Regina as a validator: Alexander and what follows from it, Jones and HOMFLY."""
from __future__ import annotations

import re

_COVERED = {"determinant", "alexander_polynomial", "conway_polynomial", "arf_invariant",
            "jones_polynomial", "homfly_polynomial"}


_TWO_VARIABLE_TERM = re.compile(r"([+-]?)(\d*)(x(?:\^(-?\d+))?)?(y(?:\^(-?\d+))?)?")


def _split_laurent_terms(text: str) -> list[str]:
    """Signed terms; a ``+`` or ``-`` right after ``^`` belongs to the exponent."""
    text = text.replace(" ", "")
    terms: list[str] = []
    current = ""
    for index, character in enumerate(text):
        if character in "+-" and index > 0 and text[index - 1] != "^":
            terms.append(current)
            current = character
        else:
            current += character
    if current:
        terms.append(current)
    return terms


def _parse_laurent(text: str, variable: str) -> dict[int, int]:
    """``[sign][coeff]var[^exp]`` terms -> {exponent: coefficient}, zeros dropped."""
    poly: dict[int, int] = {}
    for term in _split_laurent_terms(text):
        if not term or term in "+-":
            continue
        term = term.replace("*", "")
        sign = 1
        if term[:1] == "+":
            term = term[1:]
        elif term[:1] == "-":
            sign, term = -1, term[1:]
        if variable in term:
            left, _, right = term.partition(variable)
            coefficient = int(left) if left else 1
            exponent = int(right[1:]) if right.startswith("^") else 1
        else:
            exponent, coefficient = 0, int(term)
        poly[exponent] = poly.get(exponent, 0) + sign * coefficient
    poly = {exponent: c for exponent, c in poly.items() if c}
    if not poly:
        raise ValueError(f"empty or unparseable Laurent polynomial: {text!r}")
    return poly


def parse_two_variables(text: str) -> dict[tuple[int, int], int]:
    """``[sign] [coeff] [x^i] [y^j]`` terms -> {(i, j): coefficient}."""
    poly: dict = {}
    for term in _split_laurent_terms(text):
        match = _TWO_VARIABLE_TERM.fullmatch(term)
        if match is None:
            raise ValueError(f"unparseable term {term!r} in {text!r}")
        sign, size, x, x_power, y, y_power = match.groups()
        power = (int(x_power or 1) if x else 0, int(y_power or 1) if y else 0)
        poly[power] = poly.get(power, 0) + int(f"{sign}{size or 1}")
    return poly


def _ascending_coefficients(poly: dict[int, int]) -> tuple[int, list[int]]:
    """{exponent: coefficient} -> (lowest exponent, dense ascending coefficient list)."""
    low, high = min(poly), max(poly)
    return low, [poly.get(exponent, 0) for exponent in range(low, high + 1)]


def _jones_over_t(x_poly: dict[int, int]) -> tuple:
    """A Jones polynomial in Regina's ``x = t^(1/2)`` as ``(lowest t-exponent, dense coefficients)``.

    A knot's x-exponents are even (whole powers of t); an even-component link's are odd (the
    half-integer powers Jones genuinely has there). Either way the terms are spaced by whole powers
    of t, with a ``Fraction`` low when they are half-integers and an ``int`` when whole -- the form
    the native Jones polynomial uses.
    """
    from fractions import Fraction

    by_t: dict = {}
    for exponent, coefficient in x_poly.items():
        t_exponent = Fraction(exponent, 2)
        by_t[t_exponent] = by_t.get(t_exponent, 0) + coefficient
    by_t = {exponent: c for exponent, c in by_t.items() if c}
    low, high = min(by_t), max(by_t)
    span = high - low
    if span.denominator != 1:
        raise ValueError(f"regina Jones terms are not spaced by whole powers of t (span {span}).")
    coefficients = [by_t.get(low + step, 0) for step in range(int(span) + 1)]
    return (int(low) if low.denominator == 1 else low, coefficients)


class ReginaValidator:
    name = "regina"
    covered_invariants = _COVERED

    def is_available(self) -> bool:
        try:
            import regina  # noqa: F401
        except ImportError:
            return False
        return True

    def version_info(self) -> dict:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return {"regina": version("regina")}
        except PackageNotFoundError:
            return {"regina": "absent"}

    def known_value(self, knot, invariant: str):
        """Regina's value, or None when it cannot check this input."""
        if invariant not in _COVERED or not knot.pd_code:
            return None
        from ..diagrams.links import component_count

        is_link = component_count(knot.pd_code) > 1
        import regina

        link = regina.Link.fromPD([list(crossing) for crossing in knot.pd_code])
        if invariant == "jones_polynomial":
            from ..invariants import jones

            x_poly = _parse_laurent(str(link.jones()), "x")
            if not is_link and any(exponent % 2 for exponent in x_poly):
                raise ValueError(
                    f"unexpected regina Jones (x = t^1/2 must have even exponents for a knot): "
                    f"{str(link.jones())!r}"
                )
            # A link's Jones differs from the native one only by the power of t its orientation
            # fixes; the registry's link comparison checks the coefficients up to that power.
            return jones.canonical_laurent(*_jones_over_t(x_poly))
        if is_link:
            # Regina's HOMFLY of a link is for its own orientation (the native value, if any, is of
            # another), and it computes the Alexander polynomial only for a one-component link.
            return None
        if invariant == "homfly_polynomial":
            # Regina's alpha is 1 / v.
            return dict(sorted(((-alpha, z), c) for (alpha, z), c in
                               parse_two_variables(str(link.homflyAZ())).items()))

        alexander = _parse_laurent(str(link.alexander()), "x")
        if invariant == "determinant":
            return abs(sum(c * (-1) ** exponent for exponent, c in alexander.items()))
        from ..invariants import seifert

        _, coefficients = _ascending_coefficients(alexander)
        canonical = seifert.canonical_alexander(coefficients)
        if invariant == "alexander_polynomial":
            return canonical
        conway = seifert.conway_from_alexander(canonical)
        if invariant == "conway_polynomial":
            return conway
        return conway[1] % 2 if len(conway) > 1 else 0
