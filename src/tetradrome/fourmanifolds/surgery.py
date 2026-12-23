# SPDX-License-Identifier: Apache-2.0

"""d-invariants of surgeries on a knot (Ozsvath-Szabo; Ni-Wu for all nonzero rational surgeries).

The correction terms of positive integer N-surgery are
``d(S^3_N(K), i) = d(L(N, 1), i) - 2 V_{min(|i|, N - |i|)}`` where the V_i are the knot's local
h-invariants, certified from the bordered knot Floer complex (``KnotComplex.local_h_invariants``):
each V_s is the even-degree candidate of H(A-hat_s) pinned by exact constraints, and a knot whose
V_i the UV=0 complex cannot determine raises. On an L-space knot V_i equals the i-th torsion
coefficient of the Alexander polynomial; on a thin knot V_i = max(0, ceil((tau - i) / 2)) (Petkova);
those closed forms cross-check the general computation.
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


def lens_space_d_general(p: int, q: int, i: int) -> Fraction:
    """``d(L(p, q), i)`` by the Ozsvath-Szabo recursion, L(p, q) being p/q-surgery on the unknot.

    ``d(L(p, q), i) = -1/4 + (2i + 1 - p - q)^2 / (4 p q) - d(L(q, p mod q), i mod q)``, with
    ``d(L(1, 0), 0) = 0``; L(p, q) depends on q only modulo p. For q = 1 this is ``lens_space_d``.
    """
    q %= p
    if p == 1:
        return Fraction(0)
    return (-Fraction(1, 4) + Fraction((2 * i + 1 - p - q) ** 2, 4 * p * q)
            - lens_space_d_general(q, p % q, i % q))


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


def local_h_invariants(knot) -> list:
    """``[V_0, V_1, ...]`` of a knot, certified from its bordered knot Floer complex.

    General: each V_s is pinned among the even-degree candidates of H(A-hat_s) by exact constraints
    (``KnotComplex.local_h_invariants``), raising for a knot the UV=0 complex does not determine.
    The closed forms ``l_space_v_invariants`` and ``thin_v_invariants`` reproduce it on those classes.
    """
    from ..diagrams.morse import morse_diagram
    from ..engines.bordered.knot import knot_complex

    return knot_complex(morse_diagram(knot.pd_code)).local_h_invariants()


def nu_plus(v: list) -> int:
    """``nu^+ = min{ s >= 0 : V_s = 0 }`` from a local h-invariant sequence (Hom-Wu, Rasmussen)."""
    return 0 if v == [0] else len(v)


def surgery_d_invariants(knot, slope) -> dict:
    """``{i: d(S^3_{p/q}(K), i)}`` for every nonzero rational surgery slope ``p/q`` (Ni-Wu).

    For ``p/q > 0`` and ``0 <= i <= p - 1``:
    ``d(S^3_{p/q}(K), i) = d(L(p, q), i) - 2 max(V_{floor(i/q)}, V_{floor((p+q-1-i)/q)})``; the V_i
    are non-increasing, so the max is V at the smaller index. For ``q = 1`` this is the integer
    formula ``lens_space_d(p, i) - 2 V_{min(i, p-i)}`` (Ozsvath-Szabo large surgery, extended by
    Ni-Wu to all positive surgeries). For ``p/q < 0``: ``S^3_{p/q}(K) = -S^3_{-p/q}(mirror K)`` and
    d-invariants negate under orientation reversal. 0-surgery is not a rational homology sphere and
    is refused. The V_i are certified from the bordered knot Floer complex; it raises for a knot
    whose V_i the UV=0 complex cannot determine.
    """
    slope = Fraction(slope)
    p, q = slope.numerator, slope.denominator
    if p == 0:
        raise TetradromeError("0-surgery is not a rational homology sphere; its correction terms "
                              "are not defined. Give a nonzero surgery slope.")
    if p < 0:
        from ..diagrams import constructions, from_pd

        mirror = from_pd(constructions.mirror(knot.pd_code))
        return {i: -value for i, value in surgery_d_invariants(mirror, Fraction(-p, q)).items()}
    v = local_h_invariants(knot)

    def value_at(k: int) -> int:
        return v[k] if k < len(v) else 0

    return {i: lens_space_d_general(p, q, i) - 2 * value_at(min(i // q, (p + q - 1 - i) // q))
            for i in range(p)}


def large_surgery_d_invariants(knot, n: int, validate: str = "strict") -> dict:
    """``{i: d(S^3_n(K), i)}`` for ``n`` in the large-surgery range ``n >= 2 g(K) - 1``.

    The Ozsvath-Szabo large-surgery theorem: a named special case of ``surgery_d_invariants``, which
    gives the same correction terms for every positive surgery.
    """
    from ..invariants import compute

    genus = compute(knot, "three_genus", validate=validate).value
    if n < 2 * genus - 1 or n <= 0:
        raise TetradromeError(f"n = {n} is not a large surgery; it must be at least 2g - 1 = "
                              f"{2 * genus - 1} and positive.")
    return surgery_d_invariants(knot, n)
