# SPDX-License-Identifier: Apache-2.0

"""HFK-hat and the complex over F2[U, V]/(UV) from a Morse presentation."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ...algebra.reduce_reference import homology
from ...diagrams.model import PDCode
from ...diagrams.morse import MorseDiagram
from ...errors import TetradromeError
from .algebra import Algebra, CurvedAlgebra
from .cancellation import cancelled
from .crossing import CrossingBimodule
from .curved_minimum import CurvedMinimumBimodule, curved_minimum_weight_budget
from .knot_complex import KnotComplex
from .maximum import MaximumBimodule
from .minimum import MinimumBimodule, minimum_weight_budget
from .rotation import RotatedBimodule, rotated_algebra
from .tensor import box
from .terminal import hat_complexes
from .type_d import TypeD


@dataclass(frozen=True)
class MorseSource:
    """The reduced diagram and Morse presentation a result was computed from."""

    diagram: PDCode
    morse: MorseDiagram

    @property
    def widest(self) -> int:
        return max(self.morse.widths())


def _step(bimodule, typed: TypeD, cancel: bool) -> TypeD:
    typed = box(bimodule, typed)
    if cancel:
        typed = cancelled(typed)
    typed.check()
    return typed


def _minimum_1603(algebra: Algebra, typed: TypeD):
    return MinimumBimodule(algebra, minimum_weight_budget(typed))


def _minimum_curved(algebra: CurvedAlgebra, typed: TypeD):
    return CurvedMinimumBimodule(algebra, curved_minimum_weight_budget(typed))


def _minimum(typed: TypeD, strand: int, cancel: bool, cup) -> TypeD:
    last = typed.algebra.strands - 2
    if strand <= last - strand:
        for crossing in range(strand - 1, -1, -1):
            for strands in (crossing, crossing + 1):
                typed = _step(CrossingBimodule(typed.algebra, strands, True), typed, cancel)
        return _step(cup(typed.algebra, typed), typed, cancel)
    for crossing in range(strand, last):
        for strands in (crossing + 1, crossing):
            typed = _step(CrossingBimodule(typed.algebra, strands, True), typed, cancel)
    inner = cup(rotated_algebra(typed.algebra), typed)
    return _step(RotatedBimodule(inner, typed.algebra), typed, cancel)


def _descend(morse: MorseDiagram, upward: list, cancel: bool, top: Algebra, cup) -> TypeD:
    pieces = morse.pieces
    widths = morse.widths()
    if pieces[0] != ("min", 0) or pieces[-1] != ("max", 0) or 0 in widths[1:-1]:
        raise TetradromeError("the presentation is not one knot between one global minimum and "
                              "one global maximum.")
    if [len(level) for level in upward] != widths:
        raise TetradromeError("the orientation does not match the presentation's levels.")
    typed = TypeD(top)
    typed.add_generator(0, 0, 0)
    for level in range(len(pieces) - 1, 0, -1):
        kind, at = pieces[level][0], pieces[level][1]
        if kind == "max":
            typed = _step(MaximumBimodule(typed.algebra, at, upward[level][at]), typed, cancel)
        elif kind == "min":
            typed = _minimum(typed, at, cancel, cup)
        else:
            typed = _step(CrossingBimodule(typed.algebra, at, positive=pieces[level][2]),
                          typed, cancel)
        expected = frozenset(s for s, up in enumerate(upward[level]) if up)
        if typed.algebra.upward != expected:
            raise TetradromeError(f"below piece {level} the strands pointing up are "
                                  f"{sorted(typed.algebra.upward)}, not {sorted(expected)}.")
    return typed


def type_d_above_minimum(morse: MorseDiagram, upward: list, *, cancel: bool = True) -> TypeD:
    """The type D structure above the global minimum; ``upward`` orients each level's strands."""
    return _descend(morse, upward, cancel, Algebra(0, 0, frozenset()), _minimum_1603)


def curved_type_d_above_minimum(morse: MorseDiagram, upward: list, *,
                                cancel: bool = True) -> TypeD:
    """The curved form: arXiv:1707.00597, Proposition 8.2."""
    return _descend(morse, upward, cancel, CurvedAlgebra(0, 0, frozenset(), ()), _minimum_curved)


def homology_of(typed: TypeD) -> dict:
    """HFK-hat from the type D structure above the global minimum."""
    ranks: dict = defaultdict(int)
    for alexander, complex_ in hat_complexes(typed).items():
        for degree, rank in homology(complex_).items():
            ranks[(-degree, alexander)] += rank
    return dict(ranks)


def hfk_hat(morse: MorseDiagram, *, cancel: bool = True) -> dict:
    """HFK-hat of the knot ``morse`` draws, ``{(maslov, alexander): rank}``."""
    return homology_of(type_d_above_minimum(morse, morse.directions(), cancel=cancel))


def knot_complex(morse: MorseDiagram, *, cancel: bool = True) -> KnotComplex:
    """The knot Floer complex over F2[U, V]/(UV) of the knot ``morse`` draws."""
    return KnotComplex.from_type_d(
        curved_type_d_above_minimum(morse, morse.directions(), cancel=cancel))


def complex_invariants(morse: MorseDiagram) -> dict:
    """What the complex over F2[U, V]/(UV) determines beyond HFK-hat."""
    complex_ = knot_complex(morse)
    return {"tau": complex_.tau(), "nu": complex_.nu(), "epsilon": complex_.epsilon(),
            "l_space": complex_.is_l_space_knot()}
