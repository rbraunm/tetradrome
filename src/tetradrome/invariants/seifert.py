# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Seifert matrices of braid closures and what they determine, in exact arithmetic."""
from __future__ import annotations

from fractions import Fraction

Matrix = list[list[int]]


def seifert_matrix_from_braid(braid) -> Matrix:
    """Seifert matrix of the canonical surface of a braid closure (Collins 2007)."""
    x = [int(v) for v in braid]
    if any(v == 0 for v in x):
        raise ValueError("Braid word entries must be nonzero.")
    n = len(x)

    # h[i]: the next crossing after i at the same braid position, or None.
    h: list[int | None] = [None] * n
    for i in range(n):
        for j in range(i + 1, n):
            if abs(x[j]) == abs(x[i]):
                h[i] = j
                break

    gens = [i for i in range(n) if h[i] is not None]
    g = len(gens)
    m = [[0] * g for _ in range(g)]

    # Each generator runs through crossings i and h[i].
    for a, i in enumerate(gens):
        si, sj = x[i], x[h[i]]  # type: ignore[index]
        if (si > 0) != (sj > 0):
            m[a][a] = 0
        elif si > 0:
            m[a][a] = -1
        else:
            m[a][a] = 1

    # Collins's five cases, with i < j.
    for a in range(g):
        for b in range(a + 1, g):
            i, j = gens[a], gens[b]
            hi, hj = h[i], h[j]
            if hi > hj:
                mij = mji = 0
            elif hi < j:
                mij = mji = 0
            elif hi == j:
                if x[j] > 0:
                    mij, mji = 0, 1
                else:
                    mij, mji = -1, 0
            else:
                d = abs(x[i]) - abs(x[j])
                if abs(d) > 1:
                    mij = mji = 0
                elif d == -1:
                    mij, mji = 1, 0
                elif d == 1:
                    mij, mji = 0, -1
                else:
                    mij = mji = 0
            m[a][b], m[b][a] = mij, mji

    return m


def _symmetrize(v: Matrix) -> Matrix:
    n = len(v)
    return [[v[i][j] + v[j][i] for j in range(n)] for i in range(n)]


def integer_determinant(m: Matrix) -> int:
    """Exact determinant of an integer matrix via the Bareiss algorithm."""
    n = len(m)
    a = [row[:] for row in m]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if a[k][k] == 0:
            swap = next((i for i in range(k + 1, n) if a[i][k] != 0), None)
            if swap is None:
                return 0
            a[k], a[swap] = a[swap], a[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                a[i][j] = (a[i][j] * a[k][k] - a[i][k] * a[k][j]) // prev
        prev = a[k][k]
    return sign * a[n - 1][n - 1]


def _signature_symmetric(s: Matrix) -> int:
    """Signature of a symmetric integer matrix by exact congruence."""
    n = len(s)
    a = [[Fraction(s[i][j]) for j in range(n)] for i in range(n)]
    pos = neg = 0
    k = 0
    while k < n:
        if a[k][k] == 0:
            piv = next((i for i in range(k + 1, n) if a[i][i] != 0), None)
            if piv is not None:
                a[k], a[piv] = a[piv], a[k]
                for r in range(n):
                    a[r][k], a[r][piv] = a[r][piv], a[r][k]
            else:
                j = next((j for j in range(k + 1, n) if a[k][j] != 0), None)
                if j is None:
                    k += 1
                    continue
                for c in range(n):
                    a[k][c] += a[j][c]
                for r in range(n):
                    a[r][k] += a[r][j]
        pivot = a[k][k]
        if pivot > 0:
            pos += 1
        else:
            neg += 1
        for i in range(k + 1, n):
            if a[i][k] != 0:
                f = a[i][k] / pivot
                for c in range(n):
                    a[i][c] -= f * a[k][c]
                for r in range(n):
                    a[r][i] -= f * a[r][k]
        k += 1
    return pos - neg


def determinant(seifert: Matrix) -> int:
    """|det(V + V^T)|."""
    return abs(integer_determinant(_symmetrize(seifert)))


def signature(seifert: Matrix) -> int:
    """The signature of V + V^T."""
    return _signature_symmetric(_symmetrize(seifert))


def _lagrange_coeffs(xs: list[int], ys: list[int]) -> list[Fraction]:
    """Monomial coefficients (ascending, exact) of the polynomial through (xs, ys)."""
    n = len(xs)
    out = [Fraction(0)] * n
    for k in range(n):
        basis = [Fraction(1)]
        denom = Fraction(1)
        for m in range(n):
            if m == k:
                continue
            shifted = [Fraction(0)] * (len(basis) + 1)
            for i, c in enumerate(basis):
                shifted[i] += -xs[m] * c
                shifted[i + 1] += c
            basis = shifted
            denom *= xs[k] - xs[m]
        for i, c in enumerate(basis):
            out[i] += ys[k] * c / denom
    return out


def canonical_alexander(coeffs) -> tuple[int, ...]:
    """Canonical representative of a Laurent Alexander polynomial."""
    c = [int(v) for v in coeffs]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    lo = 0
    while lo < len(c) and c[lo] == 0:
        lo += 1
    c = c[lo:] or [0]
    if c[0] < 0:
        c = [-v for v in c]
    return tuple(c)


def alexander_polynomial(seifert: Matrix) -> tuple[int, ...]:
    """det(V - t V^T) up to a unit, by exact interpolation."""
    v = seifert
    n = len(v)
    if n == 0:
        return (1,)
    xs = list(range(n + 1))
    ys = [
        integer_determinant([[v[i][j] - x * v[j][i] for j in range(n)] for i in range(n)])
        for x in xs
    ]
    coeffs = []
    for c in _lagrange_coeffs(xs, ys):
        if c.denominator != 1:
            raise ArithmeticError(f"non-integer Alexander coefficient {c}")
        coeffs.append(int(c))
    return canonical_alexander(coeffs)
