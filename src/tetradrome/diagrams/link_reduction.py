# SPDX-License-Identifier: Apache-2.0

"""Canonical labelling and reduction of a diagram with any number of components.

A component's arcs are numbered consecutively along it, the components one after another, and the
whole numbering is made least over every choice of where each component starts, which way it runs,
and the order of the components. Kinks and nugatory crossings are removed first.
"""
from __future__ import annotations

from itertools import permutations, product

from .leveling import slots
from .model import PDCode
from .reduction import _components, _other_end, _remove_kink, _remove_nugatory, _slots


def _component_slots(crossings) -> list:
    """For each component, every (crossing, position) slot its arcs occupy.

    A start slot is one a strand enters and runs forward from, so both ends of each arc appear,
    giving both directions; the components come in the order of their least arc.
    """
    ends = _slots(crossings)
    arc_component: dict = {}
    number = 0
    for first in sorted(ends):
        if first in arc_component:
            continue
        index, position = ends[first][0]
        start = (index, position)
        while True:
            arc_component[crossings[index][position]] = number
            index, position = _other_end(ends, crossings, index, (position + 2) % 4)
            if (index, position) == start:
                break
        number += 1
    found: list = [[] for _ in range(number)]
    for index, crossing in enumerate(crossings):
        for position, arc in enumerate(crossing):
            found[arc_component[arc]].append((index, position))
    return found


def _labelled(crossings, ends, order) -> PDCode:
    """Label every component from the given entry slots, in order, and read each crossing off."""
    label_of: dict = {}
    understrand_entry: dict = {}
    met: dict = {}
    label = 0
    for start in order:
        index, position = start
        while True:
            met.setdefault(index, None)
            if position % 2 == 0:
                understrand_entry[index] = position
            leaving = (index, (position + 2) % 4)
            label += 1
            arriving = _other_end(ends, crossings, *leaving)
            label_of[leaving] = label_of[arriving] = label
            index, position = arriving
            if (index, position) == start:
                break
    return tuple(tuple(label_of[(index, (understrand_entry[index] + step) % 4)]
                       for step in range(4)) for index in met)


def canonical(pd: PDCode) -> PDCode:
    """The least labelling over every start, direction and component order."""
    crossings = [list(crossing) for crossing in pd]
    ends = _slots(crossings)
    components = _component_slots(crossings)
    best = None
    for permutation in permutations(components):
        for starts in product(*permutation):
            code = _labelled(crossings, ends, starts)
            if best is None or code < best:
                best = code
    return best if best is not None else ()


def reduced_link(pd: PDCode) -> PDCode:
    """A link diagram without kinks or nugatory crossings, in its canonical labelling."""
    crossings = [list(crossing) for crossing in canonical(pd)]
    while _remove_kink(crossings) or _remove_nugatory(crossings):
        pass
    return canonical(crossings) if crossings else ()
