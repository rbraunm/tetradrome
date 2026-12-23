# SPDX-License-Identifier: Apache-2.0

"""The first Steenrod square Sq^1 on Khovanov homology over F2 (Lipshitz-Sarkar, arXiv:1204.5776).

Sq^1 is the cohomology operation Kh^{i,j} -> Kh^{i+1,j} equal to the mod-2 Bockstein. It is the
explicit cube formula of Definition 2.5: on a cocycle, the coefficient of each target is the parity
of the equal-sign pairs of a boundary matching, which the answer does not depend on. Its rank in each
bidegree is the number of order-2 torsion summands one homological grading up in the integral Khovanov
homology.
"""
from __future__ import annotations

from collections import defaultdict

from ...algebra.reduce_reference import f2_kernel
from ...diagrams.model import PDCode
from .differential import _edge_targets, _enumerate_generators


class _Span:
    """An F2 vector space spanned by sets of integers, in row echelon form keyed by the top index."""

    def __init__(self):
        self.pivots: dict[int, frozenset[int]] = {}

    def residue(self, vector) -> frozenset[int]:
        current = set(vector)
        while current:
            lead = max(current)
            pivot = self.pivots.get(lead)
            if pivot is None:
                return frozenset(current)
            current ^= pivot
        return frozenset()

    def add(self, vector) -> bool:
        residue = self.residue(vector)
        if residue:
            self.pivots[max(residue)] = residue
            return True
        return False

    @property
    def rank(self) -> int:
        return len(self.pivots)


class SteenrodCube:
    """The Khovanov cube of ``pd`` with the sign cochain and differential the Sq^1 formula needs."""

    def __init__(self, pd: PDCode):
        resolved, gens = _enumerate_generators(pd)
        self.n = len(pd)
        self.by_grading: dict[tuple[int, int], list] = defaultdict(list)
        self.state: dict = {}
        self.delta: dict = {}   # generator -> list of (target generator, flipped crossing)
        labeling_of: dict = {}
        for i, j, state, labeling, key in gens:
            self.by_grading[(i, j)].append(key)
            self.state[key] = state
            labeling_of[key] = labeling
        for keys in self.by_grading.values():
            for key in keys:
                self.delta[key] = [((s2, frozenset(lab2.items())), c) for c, s2, lab2
                                   in _edge_targets(self.state[key], labeling_of[key], resolved)]

    def sign(self, state, crossing: int) -> int:
        """The Lipshitz-Sarkar sign 1-cochain on the edge flipping ``crossing``: sum of lower bits."""
        return sum(state[:crossing]) & 1

    def boundaries(self, i: int, j: int) -> _Span:
        """The boundary subspace of Kh^{i,j}: images of the differential from (i - 1, j)."""
        index = {key: k for k, key in enumerate(self.by_grading.get((i, j), []))}
        span = _Span()
        for key in self.by_grading.get((i - 1, j), []):
            span.add(frozenset(index[z] for z, _c in self.delta[key]))
        return span

    def cocycle_basis(self, i: int, j: int) -> list[frozenset]:
        """Cocycles representing a basis of Kh^{i,j} (independent mod boundaries)."""
        source = self.by_grading.get((i, j), [])
        target = {key: k for k, key in enumerate(self.by_grading.get((i + 1, j), []))}
        columns = [frozenset(target[z] for z, _c in self.delta[key]) for key in source]
        classes = _Span()
        classes.pivots.update(self.boundaries(i, j).pivots)
        basis = []
        for combo in f2_kernel(columns):
            if classes.add(frozenset(combo)):
                basis.append(frozenset(source[k] for k in combo))
        return basis


def sq1(cube: SteenrodCube, cocycle) -> frozenset:
    """Sq^1 of a cocycle (a set of generators in one (i, j)), as a cocycle in (i + 1, j)."""
    signs: dict = defaultdict(list)
    for y in cocycle:
        state = cube.state[y]
        for z, crossing in cube.delta[y]:
            signs[z].append(cube.sign(state, crossing))
    result: set = set()
    for z, edge_signs in signs.items():
        zeros = edge_signs.count(0)
        ones = len(edge_signs) - zeros
        if (zeros // 2 + ones // 2) & 1:   # parity of the equal-sign boundary-matching pairs
            result ^= {z}
    return frozenset(result)


def sq1_ranks(pd: PDCode) -> dict:
    """``{(i, j): rank of Sq^1: Kh^{i,j} -> Kh^{i+1,j}}`` over F2, nonzero entries only."""
    cube = SteenrodCube(pd)
    ranks: dict = {}
    for (i, j) in sorted(cube.by_grading):
        basis = cube.cocycle_basis(i, j)
        if not basis:
            continue
        target = {key: k for k, key in enumerate(cube.by_grading.get((i + 1, j), []))}
        # Rank the images in the quotient Kh^{i+1,j}: reduce each against one span seeded with the
        # boundaries (reducing images separately then counting would miss images differing by one).
        image = _Span()
        image.pivots.update(cube.boundaries(i + 1, j).pivots)
        seeded = image.rank
        for cocycle in basis:
            image.add(frozenset(target[z] for z in sq1(cube, cocycle)))
        rank = image.rank - seeded
        if rank:
            ranks[(i, j)] = rank
    return ranks
