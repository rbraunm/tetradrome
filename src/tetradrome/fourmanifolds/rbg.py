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
