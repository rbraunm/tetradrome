# SPDX-License-Identifier: Apache-2.0

"""d-invariants of large surgeries on a knot (Ozsvath-Szabo).

For N >= 2 g(K) - 1 the correction terms of N-surgery are
``d(S^3_N(K), i) = d(L(N, 1), i) - 2 V_{min(|i|, N - |i|)}`` where the V_i are the knot's local
h-invariants. V_i comes from the knot's local class: for an L-space knot it is the i-th torsion
coefficient of the Alexander polynomial; for a thin knot CFK is a tau-staircase plus acyclic boxes
(Petkova), so V_i = max(0, ceil((tau - i) / 2)). A knot that is neither needs the full knot Floer
complex (the V_k / G0 calculator), which is not built here.
"""
from __future__ import annotations

import math
from fractions import Fraction

from ..errors import TetradromeError
from ..invariants.seifert import canonical_alexander


def torsion_coefficients(alexander) -> list:
    """``[t_0, t_1, ...]`` down to the last nonzero one, from the Alexander polynomial.

    ``t_i = sum_{j >= 1} j * a_{i+j}`` where ``Delta = a_0 + sum_{i>0} a_i (t^i + t^-i)``.
    """
    coefficients = canonical_alexander(alexander)
    span = len(coefficients) - 1
    if span % 2:
        raise TetradromeError("the Alexander polynomial is not symmetric of even span.")
    genus = span // 2
    symmetric = {i - genus: coefficients[i] for i in range(len(coefficients))}
    a = {abs(k): v for k, v in symmetric.items()}
    result = []
    for i in range(genus + 1):
        result.append(sum(j * a.get(i + j, 0) for j in range(1, genus - i + 1)))
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def lens_space_d(n: int, i: int) -> Fraction:
    """``d(L(n, 1), i)`` for 0 <= i < n (Ozsvath-Szabo): (2 i - n)^2 / (4 n) - 1 / 4."""
    if not 0 <= i < n:
        raise TetradromeError(f"the spin-c label {i} is out of range for L({n}, 1).")
    return Fraction((2 * i - n) ** 2, 4 * n) - Fraction(1, 4)


def l_space_v_invariants(alexander) -> list:
    """The local h-invariants V_i of an L-space knot: its torsion coefficients."""
    values = torsion_coefficients(alexander)
    if any(later > earlier for earlier, later in zip(values, values[1:])) or values[-1] < 0:
        raise TetradromeError("the torsion coefficients are not a nonincreasing nonnegative "
                              "sequence: not an L-space knot.")
    return values


def thin_v_invariants(tau: int) -> list:
    """The local h-invariants V_i of a thin knot: ``V_i = max(0, ceil((tau - i) / 2))``.

    A thin knot's CFK is a tau-staircase (as for the torus knot T(2, 2 tau + 1) when tau > 0, or
    its mirror when tau < 0) plus boxes that do not change the tower, so its V_i are the staircase's.
    """
    if tau <= 0:
        return [0]
    return [math.ceil((tau - i) / 2) for i in range(tau)]


def _is_hfk_thin(ranks: dict) -> bool:
    """Whether knot Floer homology sits on one diagonal (delta = Alexander - Maslov constant)."""
    diagonals = {alexander - maslov for (maslov, alexander), rank in ranks.items() if rank}
    return len(diagonals) == 1


def _local_h_invariants(knot, validate: str) -> list:
    """``[V_0, V_1, ...]`` from the knot's local class: L-space torsion coefficients, else thin."""
    from ..invariants import compute

    if compute(knot, "l_space_knot", validate=validate).value:
        alexander = compute(knot, "alexander_polynomial", validate=validate).value
        return l_space_v_invariants(alexander)
    ranks = compute(knot, "knot_floer_homology", validate=validate).value
    if _is_hfk_thin(ranks):
        tau = compute(knot, "ozsvath_szabo_tau", validate=validate).value
        return thin_v_invariants(tau)
    raise TetradromeError(
        "large_surgery_d_invariants handles L-space and thin knots; this knot is neither, so its "
        "V_i need the full knot Floer complex (the V_k / G0 calculator), which is not built here.")


def large_surgery_d_invariants(knot, n: int, validate: str = "strict") -> dict:
    """``{i: d(S^3_n(K), i)}`` for an L-space or thin knot and ``n`` a large positive surgery.

    ``n`` must be at least ``2 g(K) - 1`` (the large-surgery range).
    """
    from ..invariants import compute

    genus = compute(knot, "three_genus", validate=validate).value
    if n < 2 * genus - 1 or n <= 0:
        raise TetradromeError(f"n = {n} is not a large surgery; it must be at least 2g - 1 = "
                              f"{2 * genus - 1} and positive.")
    v = _local_h_invariants(knot, validate)

    def value_at(i: int) -> int:
        return v[i] if i < len(v) else 0

    result = {}
    for i in range(n):
        reduced = min(i, n - i)
        result[i] = lens_space_d(n, i) - 2 * value_at(reduced)
    return result
