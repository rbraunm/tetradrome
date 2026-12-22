# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Enhanced states of the cube and their (i, j) gradings."""
from __future__ import annotations

import itertools
from collections import Counter

from ..cube import resolve, states
from ...diagrams import OrientedDiagram
from ...diagrams.model import PDCode


def crossing_counts(pd: PDCode) -> tuple[int, int]:
    """(n_plus, n_minus): positive and negative crossing counts, from the orientation.

    A knot's PD is read directly; a link's, which does not meet the knot labelling convention, is
    oriented by walking its components.
    """
    try:
        signs = OrientedDiagram.from_pd(pd).signs
    except ValueError:
        signs = OrientedDiagram.from_link(pd).signs
    return signs.count(1), signs.count(-1)


def enhanced_generators(pd: PDCode):
    """Yield (state, circles, labels) for every enhanced generator of the cube."""
    for state in states(len(pd)):
        circles = resolve(pd, state)
        for labels in itertools.product((1, -1), repeat=len(circles)):
            yield state, circles, labels


def grading(state, labels, n_plus: int, n_minus: int) -> tuple[int, int]:
    """The (i, j) bidegree of one enhanced generator."""
    s = sum(state)
    i = s - n_minus
    j = sum(labels) + s + n_plus - 2 * n_minus
    return i, j


def chain_dimensions(pd: PDCode) -> dict[tuple[int, int], int]:
    """Dimensions of the unreduced Khovanov chain groups: {(i, j): dim C^{i,j}}."""
    n_plus, n_minus = crossing_counts(pd)
    dims: Counter[tuple[int, int]] = Counter()
    for state, _circles, labels in enhanced_generators(pd):
        dims[grading(state, labels, n_plus, n_minus)] += 1
    return dict(dims)


def unreduced_size(pd: PDCode) -> int:
    """Generators of the unreduced complex, counted from the diagram without building it."""
    return sum(1 << len(resolve(pd, state)) for state in states(len(pd)))
