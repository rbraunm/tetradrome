# SPDX-License-Identifier: Apache-2.0

"""The PD code of a braid's closure; ``+j`` crosses the strand at j over the one at j + 1."""
from __future__ import annotations

from .model import PDCode
from .reduction import relabellings


def braid_permutation(word) -> list:
    """The permutation a braid word induces on its strands, as ``image[i]`` for strand ``i``."""
    generators = [int(g) for g in word]
    if any(g == 0 for g in generators):
        raise ValueError("a braid word has no zero generators.")
    width = (max((abs(g) for g in generators), default=0)) + 1
    image = list(range(width))
    for g in generators:
        a = abs(g) - 1
        image[a], image[a + 1] = image[a + 1], image[a]
    return image


def _closure_crossings(word) -> list:
    word = [int(generator) for generator in word]
    if not word or any(generator == 0 for generator in word):
        raise ValueError("a braid word is a nonempty list of nonzero generators.")
    strands = max(abs(generator) for generator in word) + 1
    bottom = list(range(1, strands + 1))
    current = list(bottom)
    fresh = strands
    crossings = []
    for generator in word:
        left = abs(generator) - 1
        left_in, right_in = current[left], current[left + 1]
        left_out, right_out = fresh + 1, fresh + 2
        fresh += 2
        # Counterclockwise: lower left, lower right, upper right, upper left.
        if generator > 0:
            crossings.append([right_in, right_out, left_out, left_in])
        else:
            crossings.append([left_in, right_in, right_out, left_out])
        current[left], current[left + 1] = left_out, right_out
    closing = dict(zip(current, bottom))
    return [[closing.get(label, label) for label in crossing] for crossing in crossings], bottom


def pd_from_braid(word) -> PDCode:
    """The closure of the braid ``word`` as a PD code; the closure must be a knot."""
    crossings, bottom = _closure_crossings(word)
    curves = len({_component(crossings, label) for label in bottom})
    if curves != 1:
        raise ValueError(f"the braid's closure is a {curves}-component link, not a knot.")
    return relabellings(crossings)[0]


def link_pd_from_braid(word) -> PDCode:
    """The closure of the braid ``word`` as a PD code, with any number of components."""
    from .link_reduction import canonical

    crossings, _ = _closure_crossings(word)
    return canonical(tuple(tuple(c) for c in crossings)) if crossings else ()


def _component(crossings, label) -> int:
    """The least label on the closed curve through arc ``label``."""
    ends: dict = {}
    for index, crossing in enumerate(crossings):
        for position, arc in enumerate(crossing):
            ends.setdefault(arc, []).append((index, position))
    if label not in ends:
        return label
    seen = {label}
    index, position = ends[label][0]
    while True:
        arc = crossings[index][(position + 2) % 4]
        if arc in seen:
            return min(seen)
        seen.add(arc)
        first, second = ends[arc]
        index, position = second if first == (index, (position + 2) % 4) else first
