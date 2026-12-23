# SPDX-License-Identifier: Apache-2.0

"""What a single diagram certifies: adequacy, its Turaev genus, and positivity.

A diagram is one witness. It can certify that a knot is adequate or positive, or bound its Turaev
genus from above, but a diagram that is not adequate (or not positive) leaves the knot's own
property open: another diagram might have it. Each result says which it is.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..engines.cube import circle_count
from .braiding import braid_from_pd
from .codes import gauss_code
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


def positive_braid(pd: PDCode) -> Witness:
    """A diagram's braid word is positive when every generator is, which certifies a positive-braid knot."""
    if not pd:
        return Witness(True, True, "the unknot closes the empty positive braid.")
    word = braid_from_pd(pd)
    holds = bool(word) and all(generator > 0 for generator in word)
    return Witness(holds, False, "a braid word for this diagram is positive." if holds
                   else "the braid word for this diagram has a negative generator.")


def strongly_quasipositive(pd: PDCode) -> Witness:
    """A positive diagram or braid witnesses strong quasipositivity (positive links are, Rudolph)."""
    if not pd:
        return Witness(True, True, "the unknot is strongly quasipositive.")
    holds = positivity(pd).holds or positive_braid(pd).holds
    return Witness(holds, False,
                   "a positive diagram or braid witnesses it (positive links are strongly "
                   "quasipositive, Rudolph)." if holds
                   else "no positive diagram or braid witnesses this knot.")


def quasipositive(pd: PDCode) -> Witness:
    """A strongly quasipositive knot is quasipositive."""
    if not pd:
        return Witness(True, True, "the unknot is quasipositive.")
    holds = strongly_quasipositive(pd).holds
    return Witness(holds, False, "strongly quasipositive, hence quasipositive." if holds
                   else "no strong-quasipositivity witness, so quasipositivity stays open.")


def _alternates(code: tuple[int, ...]) -> bool:
    """Whether a Gauss code's over/under signs alternate cyclically -- an alternating diagram."""
    return bool(code) and all((code[i] > 0) != (code[(i + 1) % len(code)] > 0)
                              for i in range(len(code)))


def _one_switch_from_alternating(code: tuple[int, ...]) -> bool:
    """Whether flipping one crossing's two Gauss entries gives an alternating code."""
    return any(_alternates(tuple(-entry if abs(entry) == name else entry for entry in code))
               for name in {abs(entry) for entry in code})


def quasi_alternating(pd: PDCode) -> Witness:
    """An alternating diagram certifies a quasi-alternating knot."""
    if not pd:
        return Witness(True, True, "the unknot is quasi-alternating.")
    holds = _alternates(gauss_code(pd)[0])
    return Witness(holds, False,
                   "this diagram is alternating (alternating links are quasi-alternating)." if holds
                   else "this diagram is not alternating.")


def almost_alternating(pd: PDCode) -> Witness:
    """One crossing switch from alternating, but not alternating, witnesses an almost-alternating knot.

    The witness is usually not a minimal diagram, so a reduced diagram seldom has it -- one of the
    properties a single diagram rarely decides.
    """
    code = gauss_code(pd)[0] if pd else ()
    holds = bool(code) and not _alternates(code) and _one_switch_from_alternating(code)
    return Witness(holds, False,
                   "this diagram is one crossing switch from alternating and not alternating." if holds
                   else "this diagram is alternating or more than one switch from it.")
