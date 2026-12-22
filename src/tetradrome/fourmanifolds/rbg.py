# SPDX-License-Identifier: Apache-2.0

"""RBG links (Manolescu-Piccirillo, arXiv:2102.04391).

An RBG link R u B u G is an integrally framed 3-component link whose surgery recovers S^3 two ways:
surgering R u G gives S^3 (carrying B to a knot K_B), surgering R u B gives S^3 (carrying G to K_G),
and S^3_0(K_B) is homeomorphic to S^3_0(K_G). The defining condition is H_1 of the full surgery = Z
(Definition 1.1). This module holds the framed link and checks that condition; extracting K_B and
K_G is diagram surgery built on the Rolfsen-twist primitive.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..algebra.integer_matrices import determinant, smith_diagonal
from ..errors import TetradromeError
from .kirby import FramedLink

_R, _B, _G = 0, 1, 2


@dataclass(frozen=True)
class RBGLink:
    """A framed 3-component link, components ordered (R, B, G); its symmetric linking matrix carries
    the framings on the diagonal and the linking numbers off it."""

    linking: tuple

    def __post_init__(self):
        if len(self.linking) != 3 or any(len(row) != 3 for row in self.linking):
            raise TetradromeError("an RBG link has a 3x3 linking matrix for (R, B, G).")
        FramedLink(self.linking)  # squareness and symmetry

    @property
    def framed_link(self) -> FramedLink:
        return FramedLink(self.linking)

    def _submatrix(self, keep) -> list:
        return [[self.linking[i][j] for j in keep] for i in keep]

    def recovers_sphere(self, surgered) -> bool:
        """Whether surgery on the two ``surgered`` components alone gives an integer homology sphere
        (the linking submatrix has determinant +-1 -- necessary for the S^3 identification)."""
        return abs(determinant(self._submatrix(tuple(surgered)))) == 1

    def first_homology_is_Z(self) -> bool:
        """Whether H_1(S^3_{r,b,g}(R u B u G)) = Z (Definition 1.1).

        H_1 = Z^3 / linking = Z^(3 - rank) + torsion; it is Z exactly when the linking matrix has
        rank 2 (one free summand) and every invariant factor is a unit (no torsion). Smith_diagonal
        returns the rank-many nonzero invariant factors.
        """
        factors = smith_diagonal([list(row) for row in self.linking])
        return len(factors) == 2 and all(abs(factor) == 1 for factor in factors)

    def is_rbg_link(self) -> bool:
        """The full Definition 1.1 condition: H_1 = Z, and both R u G and R u B surger to a
        homology sphere (so psi_B, psi_G can carry B, G to knots in S^3)."""
        return (self.first_homology_is_Z()
                and self.recovers_sphere((_R, _G))
                and self.recovers_sphere((_R, _B)))


def _apply_event(names: list, event: tuple) -> None:
    kind = event[0]
    if kind == "cup":
        names[event[1]:event[1]] = [event[2]] * 2
    elif kind == "cap":
        del names[event[1]:event[1] + 2]
    else:  # a crossing swaps the two strand names
        i = event[1]
        names[i], names[i + 1] = names[i + 1], names[i]


def surgered_knot_pd(below: list, above: list, low: int, high: int, removed: int, r: int):
    """The PD code of the knot a special-RBG surgery carries the woven component to.

    The diagram draws one 0-framed component as a flat band (a disk crossing the strands from
    ``low`` to ``high``) and the other as the events ``below`` and ``above`` it, each
    ``("cup", at, name)``, ``("cap", at)`` or ``("x", at, sign)``; R is the single strand at index
    ``removed``. Surgering R by ``r`` and the band by 0 carries the woven component to a knot: R is
    widened to n = (high - low) parallel copies, the band is cut and regrued across them, and r full
    twists are run through the copies. A B-flat diagram gives K_G = psi_G(G); the same function on
    the dual G-flat diagram gives K_B = psi_B(B).
    """
    from ..diagrams.plat import PlatBuilder

    left, right = removed - low, high - removed
    n = left + right
    width = {"R": n, "G": 1}
    names: list = []
    builder = PlatBuilder()

    def start(position: int) -> int:
        return sum(width[name] for name in names[:position])

    events = [("cup", 0, "R"), *below, ("disk",), *above, ("cap", 0)]
    for event in events:
        kind = event[0]
        if kind == "cup":
            at = start(event[1])
            for copy in range(width[event[2]]):
                builder.cup(at + copy)
            _apply_event(names, event)
        elif kind == "cap":
            at, wide = start(event[1]), width[names[event[1]]]
            for copy in range(wide - 1, -1, -1):
                builder.cap(at + copy)
            _apply_event(names, event)
        elif kind == "x":
            at = start(event[1])
            wide, other = width[names[event[1]]], width[names[event[1] + 1]]
            for over in range(wide - 1, -1, -1):
                for under in range(other):
                    builder.cross(at + over + under, event[2])
            _apply_event(names, event)
        else:  # the disk: cut the band across R's copies, regrue it, and twist R by r
            at = start(low)
            for i in range(left):
                builder.cap(at + left - 1 - i)
            for i in range(right):
                builder.cap(at + right - 1 - i)
            for i in range(left):
                builder.cup(at + i)
            for i in range(right):
                builder.cup(at + 2 * left + i)
            first = start(removed)
            for _ in range(abs(r) * n):
                for i in range(n - 1):
                    builder.cross(first + i, 1 if r > 0 else -1)
    return builder.pd()


def rbg_link_pd(below: list, above: list, low: int, high: int):
    """The PD code of the whole RBG link R u B u G from a B-flat strand diagram.

    R is the flat strand (cupped and capped at 0), B is the band drawn across the strands from
    ``low`` to ``high`` at the disk, and G is the woven component built by ``below`` and ``above``.
    The surgered knots K_G and K_B come from ``surgered_knot_pd``; this returns the link itself, for
    its linking matrix and for checking it is an RBG link (Definition 1.1).
    """
    from ..diagrams.plat import PlatBuilder

    builder = PlatBuilder()
    for event in [("cup", 0, "R"), *below, ("disk",), *above, ("cap", 0)]:
        kind = event[0]
        if kind == "cup":
            builder.cup(event[1])
        elif kind == "cap":
            builder.cap(event[1])
        elif kind == "x":
            builder.cross(event[1], event[2])
        else:  # the band B: cup at low, pass over the strands to high and back under, cap at low
            builder.cup(low)
            for at in range(low, high + 1):
                builder.cross(at + 1, 1)
            for at in range(high, low - 1, -1):
                builder.cross(at + 1, 1)
            builder.cap(low)
    return builder.link_pd()
