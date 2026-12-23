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
from .diagrams.braid_closure import link_pd_from_braid as _link_pd_from_braid
from .diagrams.braiding import braid_from_pd
from .diagrams.codes import dt_code as _dt_code
from .diagrams.codes import gauss_code as _gauss_code
from .diagrams import links as _links
from .diagrams.predicates import Witness
from .diagrams.predicates import adequacy as _adequacy
from .diagrams.predicates import almost_alternating as _almost_alternating
from .diagrams.predicates import positive_braid as _positive_braid
from .diagrams.predicates import positivity as _positivity
from .diagrams.predicates import quasi_alternating as _quasi_alternating
from .diagrams.predicates import quasipositive as _quasipositive
from .diagrams.predicates import strongly_quasipositive as _strongly_quasipositive
from .diagrams.predicates import turaev_genus_bound as _turaev_genus_bound
from .diagrams.reduction import reduced as _reduced

__all__ = [
    "NormalizedDiagram", "Witness", "adequacy", "almost_alternating", "braid_word", "cable", "components", "connected_sum", "dt_code", "from_braid", "from_dt", "from_gauss", "from_name", "from_pd", "gauss_code", "lee_homology", "link_from_braid", "linking_matrix", "linking_numbers", "mirror", "multivariable_alexander", "multivariable_knot_floer_homology", "nakanishi_lower_bound", "normalize", "phi", "positive_braid", "positivity", "quasi_alternating", "quasipositive", "strongly_quasipositive", "turaev_genus_bound", "upsilon", "whitehead_double",
]


def normalize(knot: NormalizedDiagram) -> NormalizedDiagram:
    """The knot's canonical reduced diagram, rebuilt from its reduced PD code."""
    return from_pd(_reduced(knot.pd_code))


def braid_word(knot: NormalizedDiagram) -> tuple[int, ...]:
    """A braid whose closure is the knot: the one it was given as, or one made from its diagram."""
    return knot.braid if knot.braid is not None else braid_from_pd(knot.pd_code)


def _diagram(knot: NormalizedDiagram):
    return _reduced(knot.pd_code) if knot.pd_code else ()


def components(knot: NormalizedDiagram) -> int:
    """How many components the diagram has; 1 for a knot."""
    return _links.component_count(knot.pd_code)


def linking_numbers(knot: NormalizedDiagram) -> dict:
    """``{(i, j): lk}`` between the components, under the diagram's own orientation."""
    return _links.linking_numbers(knot.pd_code)


def linking_matrix(knot: NormalizedDiagram) -> list:
    """The symmetric linking matrix; the diagonal is zero."""
    return _links.linking_matrix(knot.pd_code)


def multivariable_alexander(knot: NormalizedDiagram) -> dict:
    """The multivariable Alexander polynomial, one variable per component, up to a unit.

    ``{(exponent tuple): coefficient}``; for a knot it is the one-variable Alexander polynomial.
    """
    from .invariants.multivariable_alexander import multivariable_alexander as _mva

    return _mva(knot.pd_code)


def multivariable_knot_floer_homology(knot: NormalizedDiagram) -> dict:
    """Link knot Floer homology HFK-hat with one Alexander grading per component, from the grid.

    ``{(Maslov, A_1, ..., A_l): rank}``; summing the Alexander gradings gives the collapsed
    ``knot_floer_homology``, and it is the one-variable HFK-hat for a knot.
    """
    from .engines.floer.grid_store import knot_grid
    from .engines.floer.multigraded import multigraded_hfk

    return multigraded_hfk(knot_grid(knot.pd_code).grid)


def nakanishi_lower_bound(knot: NormalizedDiagram) -> int:
    """A lower bound on the Nakanishi index of the knot, from its Alexander module over Q[t, 1/t]."""
    from .diagrams.reduction import reduced
    from .invariants import seifert

    return seifert.nakanishi_lower_bound(seifert.seifert_matrix_from_pd(reduced(knot.pd_code)))


def phi(knot: NormalizedDiagram) -> dict:
    """The DHST phi_j concordance homomorphisms as ``{j: phi_j}``, from the knot's standard complex."""
    from .invariants.phi import phi as _phi

    return _phi(knot, validate="off")


def upsilon(knot: NormalizedDiagram, t) -> "Fraction":
    """The Ozsvath-Stipsicz-Szabo Upsilon invariant at ``t`` in [0, 2], by grid homology.

    Feasible for small grids only; raises for a grid too large.
    """
    from fractions import Fraction

    from .engines.floer.grid_store import knot_grid
    from .engines.floer.tmodified import upsilon_at

    return upsilon_at(knot_grid(knot.pd_code).grid, Fraction(t))


def lee_homology(knot: NormalizedDiagram) -> dict:
    """The rational Lee homology ``{i: dim}``; its total dimension is 2 to the component count."""
    from .engines.khovanov.lee import lee_dimension_check

    return lee_dimension_check(knot.pd_code, components(knot))


def link_from_braid(braid) -> NormalizedDiagram:
    """A link (one or more components) given by a braid word, by its closure."""
    word = tuple(int(generator) for generator in braid)
    return NormalizedDiagram(pd_code=_link_pd_from_braid(word), source_notation="braid_word",
                             braid=word)


def adequacy(knot: NormalizedDiagram) -> Witness:
    """Whether the knot's reduced diagram is adequate; an adequate one certifies the knot is."""
    return _adequacy(_diagram(knot))


def positivity(knot: NormalizedDiagram) -> Witness:
    """Whether the reduced diagram has only positive crossings, which certifies a positive knot."""
    return _positivity(_diagram(knot))


def turaev_genus_bound(knot: NormalizedDiagram) -> int:
    """An upper bound on the knot's Turaev genus, from its reduced diagram."""
    return _turaev_genus_bound(_diagram(knot))


def positive_braid(knot: NormalizedDiagram) -> Witness:
    """Whether a braid word for the reduced diagram is positive, certifying a positive-braid knot."""
    return _positive_braid(_diagram(knot))


def strongly_quasipositive(knot: NormalizedDiagram) -> Witness:
    """Whether the reduced diagram witnesses strong quasipositivity (a positive diagram or braid)."""
    return _strongly_quasipositive(_diagram(knot))


def quasipositive(knot: NormalizedDiagram) -> Witness:
    """Whether the reduced diagram witnesses quasipositivity (via strong quasipositivity)."""
    return _quasipositive(_diagram(knot))


def quasi_alternating(knot: NormalizedDiagram) -> Witness:
    """Whether the reduced diagram is alternating, which certifies a quasi-alternating knot."""
    return _quasi_alternating(_diagram(knot))


def almost_alternating(knot: NormalizedDiagram) -> Witness:
    """Whether the reduced diagram is one crossing switch from alternating (not itself alternating)."""
    return _almost_alternating(_diagram(knot))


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
