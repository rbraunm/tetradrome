# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Regina as a validator: Alexander and what follows from it, and Jones (exponents doubled)."""
from __future__ import annotations

_COVERED = {"determinant", "alexander_polynomial", "conway_polynomial", "arf_invariant",
            "jones_polynomial"}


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


def _ascending_coefficients(poly: dict[int, int]) -> tuple[int, list[int]]:
    """{exponent: coefficient} -> (lowest exponent, dense ascending coefficient list)."""
    low, high = min(poly), max(poly)
    return low, [poly.get(exponent, 0) for exponent in range(low, high + 1)]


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
        import regina

        link = regina.Link.fromPD([list(crossing) for crossing in knot.pd_code])
        if invariant == "jones_polynomial":
            from ..invariants import jones

            x_poly = _parse_laurent(str(link.jones()), "x")
            if any(exponent % 2 for exponent in x_poly):
                raise ValueError(
                    f"unexpected regina Jones (x = t^1/2 must have even exponents): "
                    f"{str(link.jones())!r}"
                )
            t_poly = {exponent // 2: c for exponent, c in x_poly.items()}
            return jones.canonical_laurent(*_ascending_coefficients(t_poly))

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
