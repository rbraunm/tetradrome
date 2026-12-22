# SPDX-License-Identifier: Apache-2.0

"""Exact integer matrices, as lists of rows: normal forms, determinant, signature."""
from __future__ import annotations

from fractions import Fraction

Matrix = list[list[int]]


def identity(size: int) -> Matrix:
    return [[int(row == column) for column in range(size)] for row in range(size)]


def transpose(a: Matrix) -> Matrix:
    return [list(column) for column in zip(*a)]


def product(a: Matrix, b: Matrix) -> Matrix:
    columns = transpose(b)
    return [[sum(x * y for x, y in zip(row, column) if x and y) for column in columns]
            for row in a]


def hermite(a: Matrix) -> tuple[Matrix, Matrix]:
    """``(h, u)`` with u unimodular, u a = h in Hermite form and its zero rows last."""
    rows = [list(row) for row in a]
    size = len(rows)
    width = len(rows[0]) if rows else 0
    transform = identity(size)

    def subtract(target, source, times):
        rows[target] = [x - times * y for x, y in zip(rows[target], rows[source])]
        transform[target] = [x - times * y for x, y in zip(transform[target], transform[source])]

    top = 0
    for column in range(width):
        while True:
            holding = [row for row in range(top, size) if rows[row][column]]
            if not holding:
                break
            least = min(holding, key=lambda row: abs(rows[row][column]))
            for row in holding:
                if row != least:
                    subtract(row, least, rows[row][column] // rows[least][column])
            if len(holding) == 1:
                rows[top], rows[least] = rows[least], rows[top]
                transform[top], transform[least] = transform[least], transform[top]
                if rows[top][column] < 0:
                    rows[top] = [-x for x in rows[top]]
                    transform[top] = [-x for x in transform[top]]
                for row in range(top):
                    subtract(row, top, rows[row][column] // rows[top][column])
                top += 1
                break
        if top == size:
            break
    return rows, transform


def kernel(a: Matrix) -> Matrix:
    """A basis, as rows, of the integer vectors x with a x = 0."""
    form, transform = hermite(transpose(a))
    return [vector for row, vector in zip(form, transform) if not any(row)]


def smith_diagonal(a: Matrix) -> list[int]:
    """The nonzero invariant factors, each dividing the next."""
    rows = [list(row) for row in a if any(row)]
    factors = []
    while rows:
        rows = [row for row in hermite(rows)[0] if any(row)]
        rows = [row for row in hermite(transpose(rows))[0] if any(row)]
        if all(sum(1 for x in row if x) == 1 for row in rows):
            factors = [next(x for x in row if x) for row in rows]
            break
    # A diagonal form; each pair (x, y) becomes (gcd, lcm).
    from math import gcd

    for i in range(len(factors)):
        for j in range(i + 1, len(factors)):
            common = gcd(factors[i], factors[j])
            factors[i], factors[j] = common, factors[i] * factors[j] // common
    return factors


def determinant(m: Matrix) -> int:
    """By Bareiss's fraction-free elimination."""
    n = len(m)
    if not n:
        return 1
    a = [row[:] for row in m]
    sign = 1
    previous = 1
    for k in range(n - 1):
        if a[k][k] == 0:
            swap = next((i for i in range(k + 1, n) if a[i][k] != 0), None)
            if swap is None:
                return 0
            a[k], a[swap] = a[swap], a[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                a[i][j] = (a[i][j] * a[k][k] - a[i][k] * a[k][j]) // previous
        previous = a[k][k]
    return sign * a[n - 1][n - 1]


def signature(s: Matrix) -> int:
    """Signature of a symmetric matrix, by exact congruence."""
    n = len(s)
    a = [[Fraction(x) for x in row] for row in s]
    total = 0
    for k in range(n):
        if a[k][k] == 0:
            swap = next((i for i in range(k + 1, n) if a[i][i] != 0), None)
            if swap is not None:
                a[k], a[swap] = a[swap], a[k]
                for row in a:
                    row[k], row[swap] = row[swap], row[k]
            else:
                partner = next((j for j in range(k + 1, n) if a[k][j] != 0), None)
                if partner is None:
                    continue
                a[k] = [x + y for x, y in zip(a[k], a[partner])]
                for row in a:
                    row[k] += row[partner]
        pivot = a[k][k]
        total += 1 if pivot > 0 else -1
        for i in range(k + 1, n):
            if a[i][k]:
                factor = a[i][k] / pivot
                a[i] = [x - factor * y for x, y in zip(a[i], a[k])]
        for i in range(k + 1, n):
            a[k][i] = Fraction(0)
    return total
