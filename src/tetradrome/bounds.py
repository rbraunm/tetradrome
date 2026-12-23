# SPDX-License-Identifier: Apache-2.0

"""Numbers of a knot that no calculation here gives, held between bounds that one does."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from fractions import Fraction

from . import invariants
from .backends import knotinfo_backend
from .diagrams import NormalizedDiagram, OrientedDiagram
from .diagrams.reduction import reduced
from .engines import cube
from .errors import TetradromeError
from .fourmanifolds.forms import IntegralForm
from .invariants import seifert


@dataclass(frozen=True)
class Bound:
    value: int
    theorem: str  # the inequality, and whose it is
    results: tuple = field(default=(), repr=False, compare=False)  # the InvariantResults it is from


@dataclass(frozen=True)
class Bounded:
    """A number at least every bound in ``below`` and at most every one in ``above``."""

    knot: str
    quantity: str
    below: tuple[Bound, ...]
    above: tuple[Bound, ...]
    # KnotInfo's value: shown beside the bounds, never as one.
    tabulated: int | None

    @property
    def least(self) -> int | None:
        return max((bound.value for bound in self.below), default=None)

    @property
    def greatest(self) -> int | None:
        return min((bound.value for bound in self.above), default=None)

    @property
    def settled(self) -> bool:
        return self.least is not None and self.least == self.greatest


def _bounded(knot, quantity, below, above, tabulated) -> Bounded:
    found = Bounded(knot.shown_as, quantity, tuple(below), tuple(above), tabulated)
    least, greatest = found.least, found.greatest
    if least is not None and greatest is not None and least > greatest:
        raise TetradromeError(f"{found.knot}: {quantity} is at least {least} and at most {greatest}.")
    if tabulated is not None and ((least is not None and least > tabulated)
                                  or (greatest is not None and greatest < tabulated)):
        raise TetradromeError(f"{found.knot}: {quantity} is between {least} and {greatest} by these "
                              f"bounds and {tabulated} in KnotInfo.")
    return found


def _column(knot: NormalizedDiagram, name: str) -> str | None:
    if knot.identity is None:
        return None
    return str(knotinfo_backend.lookup(knot.identity).get(name) or "").strip() or None


def _integer(raw: str | None) -> int | None:
    value = None if raw is None else ast.literal_eval(raw)
    return value if isinstance(value, int) else None


def braid_index(knot: NormalizedDiagram, validate: str = "strict") -> Bounded:
    homfly = invariants.compute(knot, "homfly_polynomial", validate=validate)
    powers = [v for v, _ in homfly.value]
    diagram = reduced(knot.pd_code)
    circles = OrientedDiagram.from_pd(diagram).seifert_circles if diagram else 1
    return _bounded(
        knot, "braid index",
        [Bound((max(powers) - min(powers)) // 2 + 1,
               "the v-breadth of HOMFLY is at most 2 (b - 1) (Morton, Franks-Williams)", (homfly,))],
        [Bound(circles, "b is at most the Seifert circles of a diagram (Yamada)")],
        _integer(_column(knot, "braid_index")))


def thurston_bennequin(knot: NormalizedDiagram, validate: str = "strict") -> Bounded:
    """The greatest Thurston-Bennequin number of a Legendrian representative."""
    results = invariants.compute_all(
        knot, ["homfly_polynomial", "kauffman_polynomial", "integral_khovanov_homology"],
        validate=validate)
    homfly, kauffman, khovanov = results.values()
    raw = _column(knot, "thurston_bennequin_number")
    # KnotInfo lists the knot's number and its mirror image's, as [1][-6].
    listed = re.fullmatch(r"\[(-?\d+)\]\[(-?\d+)\]", raw) if raw else None
    return _bounded(
        knot, "maximal Thurston-Bennequin number", [],
        [Bound(min(v for v, _ in homfly.value) - 1,
               "tb is less than the least v-degree of HOMFLY (Franks-Williams, Morton)", (homfly,)),
         Bound(-max(a for a, _ in kauffman.value) - 1,
               "tb is less than minus the greatest a-degree of Kauffman's F (Rudolph, Tabachnikov)",
               (kauffman,)),
         Bound(min(j - i for i, j in khovanov.value),
               "tb is at most the least j - i that carries Khovanov homology (Ng)", (khovanov,))],
        int(listed.group(1)) if listed else None)


def turaev_genus(knot: NormalizedDiagram) -> Bounded:
    """The Turaev genus: the genus of the knot's Turaev surface, between 0 and this diagram's value.

    A connected diagram D has Turaev-surface genus (c - s_A - s_B + 2) / 2, with s_A and s_B the
    numbers of circles in its all-A and all-B Kauffman states; the knot's Turaev genus is the least
    such over all diagrams, so this diagram gives an upper bound (tight for an adequate diagram, and
    zero exactly for an alternating knot). It needs no oracle, only the diagram.
    """
    diagram = reduced(knot.pd_code)
    crossings = len(diagram)
    if crossings == 0:
        above = [Bound(0, "the unknot bounds a disk, so its Turaev surface is a sphere")]
    else:
        circles_a = cube.circle_count(diagram, (0,) * crossings)
        circles_b = cube.circle_count(diagram, (1,) * crossings)
        above = [Bound((crossings - circles_a - circles_b + 2) // 2,
                       "g_T(K) is at most a diagram's Turaev-surface genus (c - s_A - s_B + 2) / 2 "
                       "(Turaev)")]
    return _bounded(
        knot, "Turaev genus",
        [Bound(0, "the Turaev genus is non-negative")],
        above,
        _integer(_column(knot, "turaev_genus")))


def unknotting_number(knot: NormalizedDiagram, validate: str = "strict") -> Bounded:
    """Lower bounds on the unknotting number from the signature and the Rasmussen s-invariant."""
    results = invariants.compute_all(knot, ["signature", "rasmussen_s"], validate=validate)
    signature, s = results["signature"].value, results["rasmussen_s"].value
    below = [Bound((abs(signature) + 1) // 2,
                   "|sigma| <= 2 u, so u >= ceil(|sigma| / 2) (a crossing change moves sigma by at "
                   "most 2)", (results["signature"],))]
    if s:
        below.append(Bound((abs(s) + 1) // 2,
                           "|s| <= 2 u (Rasmussen: a crossing change moves s by at most 2)",
                           (results["rasmussen_s"],)))
    if _double_branched_cover_forbids_unknotting_one(knot.pd_code):
        below.append(Bound(2,
                           "the double branched cover rules out one crossing change: u = 1 would "
                           "make it half-integer surgery on a knot, whose first homology is cyclic "
                           "of order det with a generator of self-linking +-2/det (Montesinos, "
                           "Lickorish)"))
    return _bounded(knot, "unknotting number", below, [],
                    _integer(_column(knot, "unknotting_number")))


def _double_branched_cover_forbids_unknotting_one(pd_code) -> bool:
    """Whether the double branched cover rules out unknotting number one (Montesinos-Lickorish).

    u = 1 makes Sigma_2(K) half-integer surgery on a knot, forcing H_1 (the cokernel of the
    symmetrized Seifert matrix V + V^T) to be cyclic of order det(K) and its linking form to have a
    generator of self-linking +-2/det. A knot whose double cover fails either has u >= 2. det(K) is
    odd for a knot, so 2/det has denominator exactly det and only a generator carries it.
    """
    diagram = reduced(pd_code)
    if not diagram:
        return False
    matrix = seifert.seifert_matrix_from_pd(diagram)
    symmetrized = [[matrix[i][j] + matrix[j][i] for j in range(len(matrix))]
                   for i in range(len(matrix))]
    form = IntegralForm(symmetrized)
    if len([factor for factor in form.discriminant_group() if factor not in (0, 1)]) > 1:
        return True   # H_1 is not cyclic
    order = abs(form.determinant)
    if order <= 1:
        return False
    linking = form.discriminant_form()
    self_linkings = {linking[(index, index)] for index in range(len(form.cokernel_classes()))}
    return not ({Fraction(2, order) % 1, Fraction(-2, order) % 1} & self_linkings)


def arc_index(knot: NormalizedDiagram, validate: str = "strict") -> Bounded:
    kauffman = invariants.compute(knot, "kauffman_polynomial", validate=validate)
    powers = [a for a, _ in kauffman.value]
    crossings = len(reduced(knot.pd_code))
    return _bounded(
        knot, "arc index",
        [Bound(max(powers) - min(powers) + 2,
               "the a-breadth of Kauffman's F is at most the arc index less 2 (Morton-Beltrami)",
               (kauffman,))],
        [Bound(crossings + 2, "the arc index is at most the crossings of a diagram and 2 "
                              "(Bae-Park)")],
        _integer(_column(knot, "arc_index")))


def _four_genus(knot: NormalizedDiagram, category: str, column: str, validate: str) -> Bounded:
    return _genus_below_obstructions(knot, category, f"{category} four-genus", column, validate)


def _genus_below_obstructions(knot, category: str, quantity: str, column: str,
                              validate: str) -> Bounded:
    """A genus between the concordance obstructions below and the Seifert genus above.

    The 4-genus and the concordance genus both sit here: a concordance-class representative's
    Seifert surface pushed into the 4-ball shows g_4 <= g_c, and both are at most the Seifert genus.
    """
    from .concordance import obstruction_profile

    profile = obstruction_profile(knot, validate)
    obstructions = ([o for o in profile.obstructions if o.category == "topological"]
                    if category == "topological" else profile.obstructions)
    below = [Bound(o.four_genus_at_least, o.theorem, o.results)
             for o in obstructions if o.four_genus_at_least > 0]
    seifert = invariants.compute(knot, "three_genus", validate=validate)
    above = [Bound(seifert.value, "the genus is at most the Seifert genus", (seifert,))]
    return _bounded(knot, quantity, below, above, _integer(_column(knot, column)))


def smooth_four_genus(knot: NormalizedDiagram, validate: str = "strict") -> Bounded:
    """The smooth 4-genus, between the concordance obstructions below and the Seifert genus above.

    A locally flat surface may be rougher than a smooth one, so every obstruction -- smooth or
    topological -- bounds it below."""
    return _four_genus(knot, "smooth", "smooth_four_genus", validate)


def topological_four_genus(knot: NormalizedDiagram, validate: str = "strict") -> Bounded:
    """The topological 4-genus, bounded below by the topological obstructions (signature, the
    Levine-Tristram signatures, Fox-Milnor, Arf) and above by the Seifert genus."""
    return _four_genus(knot, "topological", "topological_four_genus", validate)


def smooth_concordance_genus(knot: NormalizedDiagram, validate: str = "strict") -> Bounded:
    """The smooth concordance genus: g_4 <= g_c <= g_3, so the 4-genus obstructions bound it below
    and the Seifert genus above."""
    return _genus_below_obstructions(knot, "smooth", "smooth concordance genus",
                                     "smooth_concordance_genus", validate)


def topological_concordance_genus(knot: NormalizedDiagram, validate: str = "strict") -> Bounded:
    """The topological concordance genus, between the topological obstructions and the Seifert
    genus."""
    return _genus_below_obstructions(knot, "topological", "topological concordance genus",
                                     "topological_concordance_genus", validate)
