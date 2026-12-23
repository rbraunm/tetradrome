# SPDX-License-Identifier: Apache-2.0

"""Numbers of a knot that no calculation here gives, held between bounds that one does."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil

from . import invariants
from .backends import knotinfo_backend
from .diagrams import NormalizedDiagram, OrientedDiagram, from_pd
from .diagrams.reduction import reduced
from .errors import TetradromeError
from .fourmanifolds.branched_double_covers import is_alternating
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
    if raw is None:
        return None
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return None   # a tabulation that is not a plain literal (e.g. "1 or 2"): no cross-check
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


def _is_two_bridge_torus(alexander) -> bool:
    """A (2,p) torus knot's Alexander polynomial is (1, -1, 1, -1, ..., 1): all pm 1, alternating."""
    return (len(alexander) >= 3 and all(abs(c) == 1 for c in alexander)
            and all(alexander[i] == -alexander[i + 1] for i in range(len(alexander) - 1)))


def _crosscap_bounds(knot, alexander, jones_value, diagram_genus, tabulated, alternating,
                     sources=()) -> Bounded:
    """The crosscap bounds from already-computed invariants. ``jones_value`` is the ``(low, coeffs)``
    Jones polynomial for an alternating non-torus knot, else None (its bounds are then omitted).

    A (2,p) torus knot is alternating, so the crosscap-one special case requires it; some
    non-alternating knots share its all-pm-1 Alexander polynomial without being torus (e.g. 10_132).
    """
    if alternating and _is_two_bridge_torus(alexander):
        witness = "the (2,p) torus knots are the only knots of crosscap number one (a Mobius band)"
        return _bounded(knot, "crosscap number", [Bound(1, witness)], [Bound(1, witness)], tabulated)
    below = [Bound(1, "a nontrivial knot bounds no disk, so its crosscap number is at least one")]
    above = [Bound(2 * diagram_genus + 1,
                   "a genus-g Seifert surface gives a non-orientable spanning surface of first "
                   "Betti number 2g + 1 (Clark)")]
    if jones_value is not None:
        _, coefficients = jones_value
        twist = abs(coefficients[1]) + abs(coefficients[-2])
        span = len(coefficients) - 1
        below.append(Bound(ceil(twist / 3) + 1,
                           "the second and penultimate Jones coefficients bound the crosscap number "
                           "below (Kalfagianni-Lee)", sources))
        above.append(Bound(min(twist + 1, span // 2),
                           "the second and penultimate Jones coefficients bound it above "
                           "(Kalfagianni-Lee)", sources))
    return _bounded(knot, "crosscap number", below, above, tabulated)


def crossing_number(knot: NormalizedDiagram, validate: str = "strict") -> Bounded:
    """The minimal crossing number, between the Jones span below and a diagram's crossings above.

    Kauffman, Murasugi and Thistlethwaite: the span of the Jones polynomial is at most the crossing
    number, with equality for an alternating knot -- so a reduced alternating diagram is minimal and
    the two bounds meet. Any diagram's crossing count is an upper bound.
    """
    diagram = reduced(knot.pd_code)
    jones = invariants.compute(knot, "jones_polynomial", validate=validate)
    _, coefficients = jones.value
    span = len(coefficients) - 1
    below = [Bound(span, "the span of the Jones polynomial is at most the crossing number, with "
                   "equality for an alternating knot (Kauffman-Murasugi-Thistlethwaite)", (jones,))]
    above = [Bound(len(diagram),
                   "a diagram's crossing count is an upper bound on the crossing number")]
    return _bounded(knot, "crossing number", below, above, _integer(_column(knot, "crossing_number")))


def crosscap_number(knot: NormalizedDiagram, validate: str = "strict") -> Bounded:
    """The crosscap number (non-orientable genus), held between the bounds a diagram and the Jones
    polynomial give.

    The (2,p) torus knots are the only knots of crosscap number one (they bound a Mobius band). For
    an alternating non-torus knot, Kalfagianni and Lee (arXiv:1408.4493) bound it two-sidedly by the
    second and penultimate coefficients of the Jones polynomial, often exactly. Every knot has
    Clark's upper bound 2g + 1 from a Seifert surface, taken here from the diagram's genus.
    """
    diagram = reduced(knot.pd_code)
    tabulated = _integer(_column(knot, "crosscap_number"))
    computed = invariants.compute_all(knot, ["alexander_polynomial", "jones_polynomial"], validate)
    alexander = computed["alexander_polynomial"].value
    alternating = is_alternating(diagram)
    jones_value = (computed["jones_polynomial"].value
                   if alternating and not _is_two_bridge_torus(alexander) else None)
    diagram_genus = OrientedDiagram.from_pd(diagram).genus if diagram else 0
    return _crosscap_bounds(knot, alexander, jones_value, diagram_genus, tabulated, alternating,
                            (computed["jones_polynomial"],))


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
    diagram = reduced(knot.pd_code)
    nakanishi = (seifert.nakanishi_lower_bound(seifert.seifert_matrix_from_pd(diagram))
                 if diagram else 0)
    if nakanishi > 0:
        below.append(Bound(nakanishi,
                           "the Alexander module needs at most u generators, so the Nakanishi index "
                           "is at most the unknotting number; bounded below here over Q[t, 1/t]"))
    return _bounded(knot, "unknotting number", below, [],
                    _integer(_column(knot, "unknotting_number")))


def algebraic_unknotting_number(knot: NormalizedDiagram, validate: str = "strict") -> Bounded:
    """Lower bounds on the algebraic unknotting number from the signature and the Nakanishi index.

    The algebraic unknotting number u_a is at most the unknotting number, and an algebraic
    unknotting operation moves the signature by at most two and adds at most one Alexander-module
    generator, so u_a >= ceil(|sigma| / 2) and u_a >= the Nakanishi index. The Montesinos
    obstruction is geometric -- it bounds u, not u_a -- so it is not used here.
    """
    signature = invariants.compute(knot, "signature", validate=validate)
    below = [Bound((abs(signature.value) + 1) // 2,
                   "the signature moves by at most 2 under an algebraic unknotting operation, so "
                   "u_a >= ceil(|sigma| / 2)", (signature,))]
    diagram = reduced(knot.pd_code)
    nakanishi = (seifert.nakanishi_lower_bound(seifert.seifert_matrix_from_pd(diagram))
                 if diagram else 0)
    if nakanishi > 0:
        below.append(Bound(nakanishi,
                           "the Alexander module needs at most u_a generators, so the Nakanishi "
                           "index is at most the algebraic unknotting number"))
    return _bounded(knot, "algebraic unknotting number", below, [],
                    _integer(_column(knot, "unknotting_number_algebraic")))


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


@dataclass(frozen=True)
class UnknottingOneCertificate:
    """Whether a crossing of the knot's diagram, when changed, is the unknot (so the knot has
    unknotting number one). Sound and one-sided: a crossing certifies u = 1; none found is
    inconclusive, since an unknotting crossing may live only in another diagram."""

    knot: str
    crossing: int | None   # the index in the reduced diagram whose change is the unknot, or None
    certified: bool        # True when this diagram certifies u = 1
    witness: str


def _change_crossing(diagram, index: int):
    """The diagram with crossing ``index`` changed (over and under swapped), by the mirror's own
    sign-dependent rotation applied to that one crossing."""
    signs = OrientedDiagram.from_pd(diagram).signs
    crossings = list(diagram)
    crossing = crossings[index]
    crossings[index] = (crossing[3:] + crossing[:3] if signs[index] > 0
                        else crossing[1:] + crossing[:1])
    return tuple(crossings)


def unknotting_one_certificate(knot: NormalizedDiagram,
                               validate: str = "strict") -> UnknottingOneCertificate:
    """Search the knot's diagram for a crossing whose change gives the unknot, certifying u = 1.

    The Kronheimer-Mrowka theorem makes this sound: the reduced Khovanov homology of a knot has
    rank one over Q if and only if the knot is the unknot. So a crossing change whose result either
    reduces to no crossings or has reduced rational Khovanov homology of rank one is an unknotting
    crossing, and the knot's unknotting number is one. Finding none is inconclusive -- an unknotting
    crossing can live only in a diagram other than this one -- never a proof that u > 1.
    """
    diagram = reduced(knot.pd_code)
    for index in range(len(diagram)):
        changed = reduced(_change_crossing(diagram, index))
        if not changed:
            return UnknottingOneCertificate(knot.shown_as, index, True,
                                            "the crossing change reduces to the unknot")
        reduced_khovanov = invariants.compute(from_pd(changed),
                                              "reduced_rational_khovanov_homology", validate=validate)
        if sum(reduced_khovanov.value.values()) == 1:
            return UnknottingOneCertificate(
                knot.shown_as, index, True,
                "the crossing change has reduced Khovanov homology of rank one, so it is the unknot "
                "(Kronheimer-Mrowka)")
    return UnknottingOneCertificate(knot.shown_as, None, False,
                                    "no crossing of this diagram is an unknotting crossing")


def _phi(v_invariants) -> int:
    """min over m >= 0 of ``m + 2 V_m``, with ``V_m = 0`` beyond the list (Golla-Marengon's phi)."""
    return min(m + 2 * (v_invariants[m] if m < len(v_invariants) else 0)
               for m in range(len(v_invariants) + 1))


def _golla_marengon_bound(knot: NormalizedDiagram, signature: int, validate: str):
    """The Golla-Marengon lower bound on the non-orientable 4-genus, or None if the V_i are not
    determined.

    gamma_4(K) >= sigma(K)/2 - min_m (m + 2 V_m(mirror K)) (arXiv:1607.08117), strengthening
    Batson. gamma_4 is mirror-invariant, so the bound is taken over the knot and its mirror and the
    larger kept. The signature is even for a knot, so sigma/2 is an integer.
    """
    from .diagrams import constructions
    from .fourmanifolds import surgery

    mirror = from_pd(constructions.mirror(knot.pd_code))
    try:
        v_knot = surgery.local_h_invariants(knot)
        v_mirror = surgery.local_h_invariants(mirror)
    except TetradromeError:
        return None
    return max(signature // 2 - _phi(v_mirror), (-signature) // 2 - _phi(v_knot))


def _four_d_crosscap(knot: NormalizedDiagram, category: str, column: str, validate: str) -> Bounded:
    from .concordance import obstruction_profile

    profile = obstruction_profile(knot, validate)
    obstructions = ([o for o in profile.obstructions if o.category == "topological"]
                    if category == "topological" else profile.obstructions)
    below = []
    if any(o.obstructs for o in obstructions):
        below.append(Bound(1, "a non-slice knot bounds no disk, so its non-orientable 4-genus is "
                              "at least one"))
    if category == "smooth":
        signature = invariants.compute(knot, "signature", validate=validate)
        bound = _golla_marengon_bound(knot, signature.value, validate)
        if bound is not None and bound > 0:
            below.append(Bound(int(bound),
                               "the non-orientable 4-genus is at least sigma/2 - min_m (m + 2 V_m) "
                               "over the knot and its mirror (Golla-Marengon, strengthening "
                               "Batson)", (signature,)))
    crosscap = crosscap_number(knot, validate)
    above = ([Bound(crosscap.greatest, "the non-orientable 4-genus is at most the 3-dimensional "
                    "crosscap number")] if crosscap.greatest is not None else [])
    return _bounded(knot, f"{category} 4d crosscap number", below, above,
                    _integer(_column(knot, column)))


def smooth_4d_crosscap_number(knot: NormalizedDiagram, validate: str = "strict") -> Bounded:
    """The smooth non-orientable 4-genus, bounded below by non-sliceness and the Golla-Marengon
    correction-term bound, above by the 3-dimensional crosscap number."""
    return _four_d_crosscap(knot, "smooth", "smooth_4d_crosscap_number", validate)


def topological_4d_crosscap_number(knot: NormalizedDiagram, validate: str = "strict") -> Bounded:
    """The topological non-orientable 4-genus: at least one when a topological obstruction shows the
    knot is not slice, at most the 3-dimensional crosscap number. The correction-term bound is
    smooth, so it is not used here."""
    return _four_d_crosscap(knot, "topological", "topological_4d_crosscap_number", validate)


def double_slice_genus(knot: NormalizedDiagram, validate: str = "strict") -> Bounded:
    """The smooth double-slice genus, at least twice the smooth 4-genus.

    A knot's cross-section of an unknotted genus-g surface in the 4-sphere splits that surface into
    two pieces, one in each 4-ball, each bounding the knot, so their genera sum to the double-slice
    genus and each is at least the 4-genus: g_ds >= 2 g_4. The 4-genus obstructions (signature, the
    Levine-Tristram signatures, Fox-Milnor, Arf, Rasmussen s, tau) thus bound it below, doubled.
    """
    from .concordance import obstruction_profile

    profile = obstruction_profile(knot, validate)
    below = [Bound(2 * o.four_genus_at_least,
                   "the double-slice genus is at least twice the 4-genus; " + o.theorem, o.results)
             for o in profile.obstructions if o.four_genus_at_least > 0]
    return _bounded(knot, "double-slice genus", below, [],
                    _integer(_column(knot, "double_slice_genus")))
