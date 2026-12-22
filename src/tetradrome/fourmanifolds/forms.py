# SPDX-License-Identifier: Apache-2.0

"""Integral symmetric bilinear forms, as intersection forms of 4-manifolds."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from itertools import product as every
from math import isqrt

from ..algebra import integer_matrices
from ..algebra.integer_matrices import Matrix, hermite, identity, transpose
from ..errors import TetradromeError

E8 = tuple(tuple(2 if i == j else -1 if {i, j} in ({0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6},
                                                   {4, 7}) else 0 for j in range(8))
           for i in range(8))


class IntegralForm:
    """A symmetric integer matrix, seen as a form on Z^rank."""

    def __init__(self, matrix):
        self.matrix: Matrix = [[int(x) for x in row] for row in matrix]
        if any(len(row) != len(self.matrix) for row in self.matrix) or (
                self.matrix != transpose(self.matrix)):
            raise ValueError("an intersection form is a symmetric square matrix.")

    def __call__(self, x, y):
        return sum(a * sum(m * b for m, b in zip(row, y)) for a, row in zip(x, self.matrix))

    def __neg__(self) -> IntegralForm:
        return IntegralForm([[-x for x in row] for row in self.matrix])

    def __add__(self, other: IntegralForm) -> IntegralForm:
        """The orthogonal sum."""
        return IntegralForm([row + [0] * other.rank for row in self.matrix]
                            + [[0] * self.rank + row for row in other.matrix])

    @property
    def rank(self) -> int:
        return len(self.matrix)

    @cached_property
    def determinant(self) -> int:
        return integer_matrices.determinant(self.matrix)

    @cached_property
    def signature(self) -> int:
        return integer_matrices.signature(self.matrix)

    @property
    def is_even(self) -> bool:
        return all(self.matrix[k][k] % 2 == 0 for k in range(self.rank))

    @property
    def is_positive_definite(self) -> bool:
        return self.signature == self.rank

    @property
    def is_negative_definite(self) -> bool:
        return self.signature == -self.rank

    @property
    def is_definite(self) -> bool:
        return abs(self.signature) == self.rank

    @property
    def is_unimodular(self) -> bool:
        return abs(self.determinant) == 1

    @property
    def is_diagonalizable_over_Z(self) -> bool:
        """Whether a unimodular definite form has an orthonormal integer basis -- is isometric to
        the standard form <+-1>^rank. Donaldson's theorem makes this the test a smooth closed
        definite 4-manifold's intersection form must pass."""
        if not (self.is_definite and self.is_unimodular):
            raise TetradromeError(
                "diagonalizability over Z is read here only for a unimodular definite form, where "
                "it means isometry to the standard form.")
        positive = self if self.is_positive_definite else -self
        return positive.is_isometric_to(standard(self.rank))

    def discriminant_group(self) -> tuple[int, ...]:
        """The orders of the cokernel's cyclic summands, each dividing the next, 0 for infinite."""
        factors = integer_matrices.smith_diagonal(self.matrix)
        return tuple(f for f in factors if f != 1) + (0,) * (self.rank - len(factors))

    @cached_property
    def _inverse(self) -> list:
        """The inverse, as ``(adjugate, determinant)`` would give it, in fractions."""
        size = self.rank
        rows = [[Fraction(x) for x in row] + [Fraction(int(i == j)) for j in range(size)]
                for i, row in enumerate(self.matrix)]
        for column in range(size):
            pivot = next((r for r in range(column, size) if rows[r][column]), None)
            if pivot is None:
                raise TetradromeError("a degenerate form has no inverse.")
            rows[column], rows[pivot] = rows[pivot], rows[column]
            lead = rows[column][column]
            rows[column] = [x / lead for x in rows[column]]
            for r in range(size):
                if r != column and rows[r][column]:
                    factor = rows[r][column]
                    rows[r] = [x - factor * y for x, y in zip(rows[r], rows[column])]
        return [row[size:] for row in rows]

    def dual_square(self, covector) -> Fraction:
        """The square of a covector in the dual form."""
        return sum(a * sum(m * b for m, b in zip(row, covector))
                   for a, row in zip(covector, self._inverse))

    @cached_property
    def _diagonalized(self) -> tuple[list, list]:
        """``Q(x) = sum d_i (x_i + sum over j > i of u_ij x_j)^2``."""
        a = [[Fraction(x) for x in row] for row in self.matrix]
        size = self.rank
        diagonal, upper = [], [[Fraction(0)] * size for _ in range(size)]
        for i in range(size):
            if a[i][i] <= 0:
                raise TetradromeError("the form is not positive definite.")
            diagonal.append(a[i][i])
            for j in range(i + 1, size):
                upper[i][j] = a[i][j] / a[i][i]
            for j in range(i + 1, size):
                for k in range(i + 1, size):
                    a[j][k] -= a[i][j] * a[i][k] / a[i][i]
        return diagonal, upper

    def nearest(self, center) -> Fraction:
        """The least Q(x + center) over integer x, for a positive definite form (Fincke-Pohst)."""
        diagonal, upper = self._diagonalized
        size = self.rank
        x = [0] * size
        best = None

        def search(i, spent):
            nonlocal best
            if i < 0:
                best = spent
                return
            shift = center[i] + sum(upper[i][j] * (x[j] + center[j]) for j in range(i + 1, size))
            middle = round(-shift)
            # Integers in order of distance from -shift, until one costs too much.
            side = 1 if -shift >= middle else -1
            for step in range(2 ** 62):
                value = middle + (side if step % 2 else -side) * ((step + 1) // 2)
                cost = spent + diagonal[i] * (value + shift) ** 2
                if best is not None and cost >= best:
                    return
                x[i] = value
                search(i - 1, cost)

        search(size - 1, Fraction(0))
        return best

    def embedding(self, rank: int):
        """Integer vectors in Z^rank with these products, or None: the form as a sublattice of the
        standard positive definite one."""
        if not self.is_positive_definite:
            raise TetradromeError("the form is not positive definite.")
        order = sorted(range(self.rank), key=lambda k: self.matrix[k][k])
        found: list = []

        def vectors(norm, products, used):
            """Vectors with these products, whose first uses of new axes are sorted and positive."""
            vector = [0] * rank

            def fill(axis, left):
                if axis == used:
                    if any(sum(a * b for a, b in zip(vector, other)) != p
                           for other, p in zip(found, products)):
                        return
                    yield from fresh(axis, left, isqrt(left))
                    return
                for value in range(-isqrt(left), isqrt(left) + 1):
                    vector[axis] = value
                    yield from fill(axis + 1, left - value * value)
                vector[axis] = 0

            def fresh(axis, left, most):
                if left == 0:
                    yield list(vector), axis
                    return
                if axis == rank:
                    return
                for value in range(min(most, isqrt(left)), 0, -1):
                    vector[axis] = value
                    yield from fresh(axis + 1, left - value * value, value)
                vector[axis] = 0

            yield from fill(0, norm)

        def place(count, used):
            if count == len(order):
                return True
            row = self.matrix[order[count]]
            products = [row[other] for other in order[:count]]
            for vector, axes in vectors(row[order[count]], products, used):
                found.append(vector)
                if place(count + 1, axes):
                    return True
                found.pop()
            return False

        if not place(0, 0):
            return None
        return [found[order.index(k)] for k in range(self.rank)]

    def discriminant_form(self) -> dict:
        """The linking form on the cokernel: ``{(class i, class j): Q^-1(i, j) mod 1}``.

        Classes are the covectors of ``cokernel_classes``; the value is a fraction in [0, 1).
        """
        if self.determinant == 0:
            raise TetradromeError("a degenerate form has no finite discriminant form.")
        classes = self.cokernel_classes()
        form = {}
        for i, one in enumerate(classes):
            for j, other in enumerate(classes):
                value = sum(a * sum(m * b for m, b in zip(row, other))
                            for a, row in zip(one, self._inverse))
                form[(i, j)] = value - value.numerator // value.denominator
        return form

    @cached_property
    def _vectors_by_norm(self) -> dict:
        """Short lattice vectors grouped by square length, up to the largest diagonal entry."""
        if not self.is_positive_definite:
            raise TetradromeError("only a positive definite form has finitely many short vectors.")
        limit = max((self.matrix[k][k] for k in range(self.rank)), default=0)
        diagonal, upper = self._diagonalized
        import math

        found: dict = {}
        vector = [0] * self.rank

        def search(i, left):
            if i < 0:
                found.setdefault(limit - left, []).append(tuple(vector))
                return
            shift = sum(upper[i][j] * vector[j] for j in range(i + 1, self.rank))
            span = math.isqrt(int(left / diagonal[i])) + 1
            for value in range(math.floor(-shift) - span, math.ceil(-shift) + span + 1):
                cost = diagonal[i] * (value + shift) ** 2
                if cost <= left:
                    vector[i] = value
                    search(i - 1, left - cost)
            vector[i] = 0

        search(self.rank - 1, Fraction(limit))
        return found

    def is_isometric_to(self, other: IntegralForm) -> bool:
        """Whether a change of basis carries this positive definite form onto ``other``."""
        if (self.rank != other.rank or self.determinant != other.determinant
                or self.signature != other.signature or self.is_even != other.is_even
                or self.discriminant_group() != other.discriminant_group()):
            return False
        target = [[other.matrix[i][j] for j in range(other.rank)] for i in range(other.rank)]
        candidates = other._vectors_by_norm
        chosen: list = []

        def place(count):
            if count == self.rank:
                return True
            wanted = self.matrix[count][count]
            for vector in candidates.get(wanted, ()):
                if all(sum(a * sum(m * b for m, b in zip(row, vector))
                           for a, row in zip(earlier, target)) == self.matrix[count][index]
                       for index, earlier in enumerate(chosen)):
                    chosen.append(vector)
                    if place(count + 1):
                        return True
                    chosen.pop()
            return False

        return place(0)

    def cokernel_classes(self) -> list:
        """A covector for each element of Z^rank modulo the form's image, 0 first."""
        if self.determinant == 0:
            raise TetradromeError("a degenerate form has an infinite cokernel.")
        form = self._hermite
        return [list(entries) for entries in every(*(range(form[k][k]) for k in range(self.rank)))]

    def reduce(self, covector) -> tuple:
        """The representative ``cokernel_classes`` lists for a covector's class."""
        form = self._hermite
        vector = list(covector)
        for k in range(self.rank):
            times = vector[k] // form[k][k]
            if times:
                vector = [x - times * y for x, y in zip(vector, form[k])]
        return tuple(vector)

    @cached_property
    def _hermite(self) -> Matrix:
        return hermite(self.matrix)[0]


def standard(rank: int) -> IntegralForm:
    return IntegralForm(identity(rank))


@dataclass(frozen=True)
class RealizationObstruction:
    """Whether a theorem forbids a form as a smooth closed 4-manifold's intersection form."""

    forbids: bool
    theorem: str


def donaldson_obstruction(form: IntegralForm) -> RealizationObstruction:
    """Donaldson: a smooth closed 4-manifold with a definite intersection form has a diagonal one.

    So a definite unimodular form that is not diagonalizable over Z bounds no such manifold.
    """
    forbids = form.is_definite and form.is_unimodular and not form.is_diagonalizable_over_Z
    return RealizationObstruction(
        forbids,
        "a definite unimodular form of a smooth closed 4-manifold is diagonalizable over Z "
        "(Donaldson)")


def rokhlin_obstruction(form: IntegralForm) -> RealizationObstruction:
    """Rokhlin: an even unimodular form of a smooth closed spin 4-manifold has signature a multiple
    of 16, so an even unimodular form whose signature is not forbids one."""
    return RealizationObstruction(
        form.is_even and form.is_unimodular and form.signature % 16 != 0,
        "an even unimodular form of a smooth closed spin 4-manifold has signature divisible by 16 "
        "(Rokhlin)")
