# SPDX-License-Identifier: Apache-2.0

"""The PD code of a braid's closure; ``+j`` crosses the strand at j over the one at j + 1."""
from __future__ import annotations

from .model import PDCode
from .reduction import relabellings


def pd_from_braid(word) -> PDCode:
    """The closure of the braid ``word`` as a PD code."""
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
    crossings = [[closing.get(label, label) for label in crossing] for crossing in crossings]
    curves = len({_component(crossings, label) for label in bottom})
    if curves != 1:
        raise ValueError(f"the braid's closure is a {curves}-component link, not a knot.")
    return relabellings(crossings)[0]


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
