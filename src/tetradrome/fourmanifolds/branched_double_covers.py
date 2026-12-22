# SPDX-License-Identifier: Apache-2.0

"""The branched double cover of an alternating knot, by its Goeritz form.

An alternating diagram's checkerboard surfaces give definite 4-manifolds that the double cover
bounds, and these are sharp: the form alone gives the d-invariants (Ozsvath and Szabo,
arXiv:math/0309170).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isqrt

from ..diagrams.model import PDCode
from ..diagrams.oriented import OrientedDiagram
from ..errors import TetradromeError
from .forms import IntegralForm


def is_alternating(pd: PDCode) -> bool:
    """Whether the diagram is: each arc leaves an underpass for an overpass or the reverse."""
    if not pd:
        return True
    diagram = OrientedDiagram.from_pd(pd)
    return all((diagram.tail[arc][1] == 2) != (diagram.head[arc][1] == 0) for arc in diagram.tail)


def goeritz_forms(pd: PDCode) -> tuple[IntegralForm, IntegralForm]:
    """The positive definite forms of a reduced alternating diagram's two checkerboard graphs.

    Minus the first is the form of a 4-manifold with boundary the knot's branched double cover; the
    second does the same for the mirror image.
    """
    if not is_alternating(pd):
        raise ValueError("the diagram is not alternating.")
    if not pd:
        return IntegralForm([]), IntegralForm([])
    diagram = OrientedDiagram.from_pd(pd)
    # The face at a corner lies to the left of the arc that leaves the crossing along its first side.
    corners = []
    for index, crossing in enumerate(diagram.crossings):
        corners.append([diagram.face_on[arc, diagram.tail[arc] == (index, position)]
                        for position, arc in enumerate(crossing)])
    forms = []
    for first in (1, 0):
        edges = [(corner[first], corner[first + 2]) for corner in corners]
        faces = sorted({face for edge in edges for face in edge})
        place = {face: k for k, face in enumerate(faces)}
        laplacian = [[0] * len(faces) for _ in faces]
        for one, other in edges:
            if one == other:
                raise ValueError("the diagram has a nugatory crossing: reduce it first.")
            i, j = place[one], place[other]
            laplacian[i][i] += 1
            laplacian[j][j] += 1
            laplacian[i][j] -= 1
            laplacian[j][i] -= 1
        # Any one vertex may be left out.
        forms.append(IntegralForm([row[1:] for row in laplacian[1:]]))
    if len(diagram.faces) != forms[0].rank + forms[1].rank + 2:
        raise TetradromeError("the checkerboard colouring did not use each face once.")
    return forms[0], forms[1]


@dataclass(frozen=True)
class DInvariants:
    """d(Sigma(K), t + h) for the spin structure t and h in the first homology."""

    form: IntegralForm
    values: dict  # each class of ``form.reduce`` -> d

    @property
    def at_spin_structure(self) -> Fraction:
        return self.values[self.form.reduce([0] * self.form.rank)]

    def vanishing_metabolizer(self):
        """A subgroup H with |H|^2 = |H_1| on which d is 0, or None.

        If the knot is slice its double cover bounds a rational ball, and the classes that extend
        over it are such a subgroup.
        """
        order = len(self.values)
        size = isqrt(order)
        if size * size != order:
            return None
        zero = self.form.reduce([0] * self.form.rank)
        vanishing = {h for h, d in self.values.items() if d == 0}
        if zero not in vanishing:
            return None

        def plus(one, other):
            return self.form.reduce([a + b for a, b in zip(one, other)])

        def generated(group, element):
            """The subgroup that ``element`` adds to ``group``, or None once it leaves the zeros."""
            larger, coset = set(group), element
            while coset not in group:
                translate = {plus(h, coset) for h in group}
                if not translate <= vanishing:
                    return None
                larger |= translate
                coset = plus(coset, element)
            return frozenset(larger)

        seen, waiting = set(), [frozenset([zero])]
        while waiting:
            group = waiting.pop()
            if len(group) == size:
                return group
            for element in vanishing - group:
                larger = generated(group, element)
                if larger and size % len(larger) == 0 and larger not in seen:
                    seen.add(larger)
                    waiting.append(larger)
        return None


def d_invariants(pd: PDCode, by_mirror: bool | None = None) -> DInvariants:
    """Of the branched double cover of a reduced alternating diagram's knot.

    The mirror image's form gives the negatives, so either form will do; by default the smaller.
    """
    own, mirrored = goeritz_forms(pd)
    if by_mirror is None:
        by_mirror = mirrored.rank < own.rank
    form, sign = (mirrored, -1) if by_mirror else (own, 1)
    rank = form.rank
    # The spin structure: the characteristic covector G x, unique up to twice the form's image.
    diagonal = [form.matrix[k][k] % 2 for k in range(rank)]
    solution = _solved_modulo_two(form.matrix, diagonal)
    spin = [sum(m * x for m, x in zip(row, solution)) for row in form.matrix]
    values = {}
    for h in form.cokernel_classes():
        covector = [a + 2 * b for a, b in zip(spin, h)]
        # The greatest -(covector + 2 G x)^2 is -4 times the least square of x + G^-1 covector / 2.
        center = [sum(m * c for m, c in zip(row, covector)) / 2 for row in form._inverse]
        values[form.reduce(h)] = sign * (rank - 4 * form.nearest(center)) / Fraction(4)
    return DInvariants(form, values)


def _solved_modulo_two(matrix, target) -> list:
    size = len(matrix)
    rows = [[x % 2 for x in row] + [t % 2] for row, t in zip(matrix, target)]
    for column in range(size):
        pivot = next((r for r in range(column, size) if rows[r][column]), None)
        if pivot is None:
            raise TetradromeError("the determinant is even: not the double cover of a knot.")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for r in range(size):
            if r != column and rows[r][column]:
                rows[r] = [x ^ y for x, y in zip(rows[r], rows[column])]
    return [row[-1] for row in rows]


def first_homology(pd: PDCode) -> tuple[int, ...]:
    """H_1 of the knot's branched double cover: the orders of its cyclic summands, each dividing
    the next. Its order is the knot's determinant. The diagram must be reduced alternating."""
    own, _ = goeritz_forms(pd)
    return own.discriminant_group()


def linking_form(pd: PDCode) -> dict:
    """The linking form on H_1 of the knot's branched double cover, ``{(i, j): value in [0, 1)}``
    over the cokernel classes of the Goeritz form. The diagram must be reduced alternating."""
    own, _ = goeritz_forms(pd)
    return own.discriminant_form()
