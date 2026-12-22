# SPDX-License-Identifier: Apache-2.0

"""What a single diagram certifies: adequacy, its Turaev genus, and positivity.

A diagram is one witness. It can certify that a knot is adequate or positive, or bound its Turaev
genus from above, but a diagram that is not adequate (or not positive) leaves the knot's own
property open: another diagram might have it. Each result says which it is.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..engines.cube import circle_count
from .model import PDCode
from .oriented import OrientedDiagram

_ALL_A: tuple = ()
_ALL_B: tuple = ()


@dataclass(frozen=True)
class Witness:
    """A diagram property that holds for the knot when the diagram has it."""

    holds: bool
    certifies: bool  # whether the diagram having it settles the knot's property
    detail: str

    @property
    def for_the_knot(self) -> bool | None:
        """True when the knot has the property, None when this diagram leaves it open."""
        return True if self.holds else (False if self.certifies else None)


def _state_loops(pd: PDCode, bit: int) -> int:
    return circle_count(pd, (bit,) * len(pd))


def _adequate_on(pd: PDCode, bit: int) -> bool:
    """Whether flipping any one crossing from the all-``bit`` state merges two of its loops."""
    loops = _state_loops(pd, bit)
    for crossing in range(len(pd)):
        state = [bit] * len(pd)
        state[crossing] = 1 - bit
        if circle_count(pd, tuple(state)) != loops - 1:
            return False
    return True


def adequacy(pd: PDCode) -> Witness:
    """A diagram is adequate when no crossing touches one loop twice in either all-one state."""
    if not pd:
        return Witness(True, True, "the crossingless diagram is adequate.")
    a, b = _adequate_on(pd, 0), _adequate_on(pd, 1)
    both = a and b
    where = "both states" if both else "the all-A state" if a else "the all-B state" if b else "neither state"
    return Witness(both, False, f"adequate in {where}.")


def turaev_genus_bound(pd: PDCode) -> int:
    """(c - s_A - s_B + 2) / 2 for the diagram: an upper bound on the knot's Turaev genus."""
    if not pd:
        return 0
    return (len(pd) - _state_loops(pd, 0) - _state_loops(pd, 1) + 2) // 2


def positivity(pd: PDCode) -> Witness:
    """A diagram is positive when every crossing is."""
    if not pd:
        return Witness(True, True, "the unknot is positive.")
    signs = OrientedDiagram.from_pd(pd).signs
    positive = all(sign > 0 for sign in signs)
    negative = all(sign < 0 for sign in signs)
    detail = ("every crossing is positive." if positive else
              "every crossing is negative (the mirror image is positive)." if negative else
              f"{signs.count(1)} of {len(signs)} crossings are positive.")
    return Witness(positive, False, detail)
