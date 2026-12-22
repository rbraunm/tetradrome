# SPDX-License-Identifier: Apache-2.0

"""Framed links and Kirby moves: the handle calculus of a 4-manifold's 2-handles.

A framed link's linking matrix (framings on the diagonal, linking numbers off it) is the
intersection form of the 4-manifold built by attaching a 2-handle along each component. Kirby's
moves do not change that manifold: a handle slide is a change of basis of the second homology, so
the form changes by congruence; a blow-up adds a +-1-framed unknot, an orthogonal summand (+-1).
"""
from __future__ import annotations

from dataclasses import dataclass

from ..errors import TetradromeError
from .forms import IntegralForm


@dataclass(frozen=True)
class FramedLink:
    """Integer framings and the symmetric linking matrix of a framed link."""

    linking: tuple  # the full symmetric matrix: framings on the diagonal, linking numbers off it

    def __post_init__(self):
        matrix = [list(row) for row in self.linking]
        size = len(matrix)
        if any(len(row) != size for row in matrix):
            raise TetradromeError("the linking matrix is not square.")
        if any(matrix[i][j] != matrix[j][i] for i in range(size) for j in range(size)):
            raise TetradromeError("the linking matrix is not symmetric.")

    @classmethod
    def from_diagram(cls, knot, framings) -> FramedLink:
        """From a link diagram and a framing per component (the linking numbers come from it)."""
        from ..diagrams.links import component_count, linking_numbers

        count = component_count(knot.pd_code)
        if len(framings) != count:
            raise TetradromeError(f"{count} components need {count} framings, got {len(framings)}.")
        matrix = [[0] * count for _ in range(count)]
        for i in range(count):
            matrix[i][i] = int(framings[i])
        for (i, j), value in linking_numbers(knot.pd_code).items():
            matrix[i][j] = matrix[j][i] = value
        return cls(tuple(tuple(row) for row in matrix))

    @property
    def components(self) -> int:
        return len(self.linking)

    @property
    def intersection_form(self) -> IntegralForm:
        return IntegralForm([list(row) for row in self.linking])

    def handle_slide(self, mover: int, over: int) -> FramedLink:
        """Slide the handle ``mover`` over ``over``: the homology basis change e_mover += e_over."""
        if mover == over:
            raise TetradromeError("a handle cannot be slid over itself.")
        q = [list(row) for row in self.linking]
        size = len(q)
        # New e_mover = old e_mover + e_over; the form is E Q E^T with E the elementary matrix.
        for k in range(size):
            q[mover][k] += self.linking[over][k]
        for k in range(size):
            q[k][mover] += q[k][over] if k != mover else 0
        q[mover][mover] = self.linking[mover][mover] + 2 * self.linking[mover][over] + \
            self.linking[over][over]
        return FramedLink(tuple(tuple(row) for row in q))

    def blow_up(self, sign: int) -> FramedLink:
        """Add a +-1-framed unknot, unlinked: an orthogonal ``(sign)`` summand."""
        if sign not in (1, -1):
            raise TetradromeError("a blow-up adds a +-1-framed unknot.")
        size = len(self.linking)
        rows = [list(row) + [0] for row in self.linking] + [[0] * size + [sign]]
        return FramedLink(tuple(tuple(row) for row in rows))

    def blow_down(self, component: int) -> FramedLink:
        """Blow down a +-1-framed component: the others' framings and linkings change by Kirby."""
        framing = self.linking[component][component]
        if framing not in (1, -1):
            raise TetradromeError("only a +-1-framed component can be blown down.")
        kept = [k for k in range(len(self.linking)) if k != component]
        v = [self.linking[k][component] for k in kept]
        rows = []
        for a, ka in enumerate(kept):
            rows.append(tuple(self.linking[ka][kb] - framing * v[a] * v[b]
                              for b, kb in enumerate(kept)))
        return FramedLink(tuple(rows))
