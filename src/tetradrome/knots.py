# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Knots to compute with: from a table, from a code, and from other knots."""
from .diagrams import (
    NormalizedDiagram,
    constructions,
    from_braid,
    from_dt,
    from_gauss,
    from_name,
    from_pd,
)
from .diagrams.braiding import braid_from_pd
from .diagrams.codes import dt_code as _dt_code
from .diagrams.codes import gauss_code as _gauss_code

__all__ = ["NormalizedDiagram", "braid_word", "cable", "connected_sum", "dt_code", "from_braid",
           "from_dt", "from_gauss", "from_name", "from_pd", "gauss_code", "mirror",
           "whitehead_double"]


def braid_word(knot: NormalizedDiagram) -> tuple[int, ...]:
    """A braid whose closure is the knot: the one it was given as, or one made from its diagram."""
    return knot.braid if knot.braid is not None else braid_from_pd(knot.pd_code)


def gauss_code(knot: NormalizedDiagram) -> tuple[tuple[int, ...], dict]:
    """The diagram's Gauss code and its crossing signs, as ``from_gauss`` takes them."""
    return _gauss_code(knot.pd_code)


def dt_code(knot: NormalizedDiagram) -> tuple[int, ...]:
    return _dt_code(knot.pd_code)


def _made(pd_code, description: str) -> NormalizedDiagram:
    return NormalizedDiagram(pd_code=pd_code, source_notation="construction",
                             description=description)


def mirror(knot: NormalizedDiagram) -> NormalizedDiagram:
    return _made(constructions.mirror(knot.pd_code), f"mirror of {knot.shown_as}")


def connected_sum(first: NormalizedDiagram, second: NormalizedDiagram) -> NormalizedDiagram:
    """The sum of two knots as their diagrams orient them."""
    return _made(constructions.connected_sum(first.pd_code, second.pd_code),
                 f"{first.shown_as} # {second.shown_as}")


def cable(knot: NormalizedDiagram, strands: int, twists: int) -> NormalizedDiagram:
    """The (strands, twists) cable, counted from the 0-framing."""
    return _made(constructions.cable(knot.pd_code, strands, twists),
                 f"({strands}, {twists}) cable of {knot.shown_as}")


def whitehead_double(knot: NormalizedDiagram, twists: int,
                     positive_clasp: bool = True) -> NormalizedDiagram:
    """The Whitehead double whose band has framing ``twists``."""
    return _made(constructions.whitehead_double(knot.pd_code, twists, positive_clasp),
                 f"{'positive' if positive_clasp else 'negative'} {twists}-twisted Whitehead double "
                 f"of {knot.shown_as}")
