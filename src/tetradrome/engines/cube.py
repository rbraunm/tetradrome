# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The cube of resolutions: the circles each 0/1 choice at the crossings leaves."""
from __future__ import annotations

from ..diagrams.model import PDCode

State = tuple[int, ...]


def _smoothing_pairs(crossing: tuple[int, int, int, int], bit: int):
    a, b, c, d = crossing
    if bit == 0:
        return (b, c), (d, a)  # A-smoothing
    return (a, b), (c, d)      # B-smoothing


def resolve(pd: PDCode, state) -> tuple[frozenset[int], ...]:
    """The circles of one fully-smoothed state, each as a frozenset of arc labels."""
    if len(state) != len(pd):
        raise ValueError(f"state has {len(state)} bits but the diagram has {len(pd)} crossings.")

    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(x: int, y: int) -> None:
        parent[find(x)] = find(y)

    labels: set[int] = set()
    for crossing in pd:
        labels.update(crossing)
    for label in labels:
        parent.setdefault(label, label)

    for crossing, bit in zip(pd, state):
        (p, q), (r, s) = _smoothing_pairs(crossing, bit)
        union(p, q)
        union(r, s)

    groups: dict[int, set[int]] = {}
    for label in labels:
        groups.setdefault(find(label), set()).add(label)
    return tuple(frozenset(g) for g in groups.values())


def circle_count(pd: PDCode, state) -> int:
    return len(resolve(pd, state))


def states(n: int):
    """Iterate every 0/1 state of an n-crossing diagram, low crossing index first."""
    for s in range(1 << n):
        yield tuple((s >> i) & 1 for i in range(n))
