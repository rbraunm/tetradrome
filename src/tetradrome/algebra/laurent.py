# SPDX-License-Identifier: Apache-2.0

"""Multivariate Laurent polynomials over the integers, as ``{exponent tuple: coefficient}``."""
from __future__ import annotations

Monomial = tuple
Laurent = dict


def zero() -> Laurent:
    return {}


def constant(value: int, variables: int) -> Laurent:
    return {(0,) * variables: value} if value else {}


def variable(index: int, variables: int) -> Laurent:
    exponent = [0] * variables
    exponent[index] = 1
    return {tuple(exponent): 1}


def add(*polynomials: Laurent) -> Laurent:
    total: dict = {}
    for p in polynomials:
        for monomial, coefficient in p.items():
            total[monomial] = total.get(monomial, 0) + coefficient
    return {m: c for m, c in total.items() if c}



def multiply(p: Laurent, q: Laurent) -> Laurent:
    total: dict = {}
    for m, c in p.items():
        for n, d in q.items():
            key = tuple(a + b for a, b in zip(m, n))
            total[key] = total.get(key, 0) + c * d
    return {m: c for m, c in total.items() if c}


def negate(p: Laurent) -> Laurent:
    return {m: -c for m, c in p.items()}


def determinant(matrix) -> Laurent:
    """Exact determinant of a square matrix of Laurent polynomials, by cofactor expansion."""
    size = len(matrix)
    if size == 0:
        return {(): 1}
    variables = len(next(iter(matrix[0][0]), ())) if matrix[0][0] else (
        len(next((m for row in matrix for cell in row for m in cell), ())))
    return _determinant(matrix, variables)


def _determinant(matrix, variables: int) -> Laurent:
    size = len(matrix)
    if size == 1:
        return dict(matrix[0][0])
    if size == 2:
        return add(multiply(matrix[0][0], matrix[1][1]),
                   negate(multiply(matrix[0][1], matrix[1][0])))
    # Expand along the row with the most zero entries, to prune the recursion.
    row = min(range(size), key=lambda r: sum(1 for cell in matrix[r] if cell))
    total: dict = {}
    for column, cell in enumerate(matrix[row]):
        if not cell:
            continue
        minor = [[matrix[r][c] for c in range(size) if c != column]
                 for r in range(size) if r != row]
        cofactor = multiply(cell, _determinant(minor, variables))
        total = add(total, cofactor if (row + column) % 2 == 0 else negate(cofactor))
    return total


def normalized(p: Laurent) -> Laurent:
    """A canonical representative up to a unit: shifted to start at exponent 0 in each variable,
    with a positive leading coefficient under the exponent-then-coefficient order."""
    p = {m: c for m, c in p.items() if c}
    if not p:
        return {}
    variables = len(next(iter(p)))
    low = tuple(min(m[i] for m in p) for i in range(variables))
    shifted = {tuple(e - l for e, l in zip(m, low)): c for m, c in p.items()}
    leading = max(shifted)
    if shifted[leading] < 0:
        shifted = {m: -c for m, c in shifted.items()}
    return shifted



def divide_by_variable_minus_one(p: Laurent, index: int) -> Laurent:
    """Exact quotient ``p / (t_index - 1)``; raises if the division leaves a remainder."""
    if not p:
        return {}
    variables = len(next(iter(p)))
    # Work in the index variable: collect coefficients by its exponent, divide the univariate
    # polynomial by (t - 1) after clearing negative powers, then restore the shift.
    low = min(m[index] for m in p)
    columns: dict = {}
    for m, c in p.items():
        rest = m[:index] + (0,) + m[index + 1:]
        columns.setdefault(rest, {})[m[index] - low] = c
    quotient: dict = {}
    for rest, uni in columns.items():
        degree = max(uni)
        working = dict(uni)
        for power in range(degree, 0, -1):
            lead = working.get(power, 0)
            if lead:
                shifted = list(rest)
                shifted[index] += power - 1 + low
                quotient[tuple(shifted)] = quotient.get(tuple(shifted), 0) + lead
                working[power] = working.get(power, 0) - lead
                working[power - 1] = working.get(power - 1, 0) + lead
        if working.get(0, 0):
            raise ValueError("not divisible by the variable minus one.")
    return {m: c for m, c in quotient.items() if c}
