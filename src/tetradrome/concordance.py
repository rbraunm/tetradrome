# SPDX-License-Identifier: Apache-2.0

"""What a knot's invariants say about the surfaces it can bound in the 4-ball.

A nonzero obstruction shows that a knot is not slice. That every one vanishes shows nothing.
"""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from typing import Any

from . import invariants
from .algebra.factoring import factored
from .backends import knotinfo_backend
from .diagrams import NormalizedDiagram
from .diagrams.reduction import reduced
from .errors import TetradromeError
from .fourmanifolds.branched_double_covers import d_invariants, goeritz_forms, is_alternating

_USED = ("alexander_polynomial", "arf_invariant", "signature", "signature_function", "rasmussen_s",
         "ozsvath_szabo_tau", "nu", "epsilon")


@dataclass(frozen=True)
class Obstruction:
    """One condition a slice knot meets, and whether this knot meets it."""

    name: str
    category: str  # "topological" | "smooth": the sliceness it is a condition for
    value: Any
    obstructs: bool
    four_genus_at_least: int  # in the same category
    theorem: str  # what a slice knot satisfies, and whose result that is
    # The InvariantResults it is read from; empty for one read from the diagram.
    results: tuple = field(repr=False)


@dataclass(frozen=True)
class ObstructionProfile:
    knot: str
    obstructions: tuple[Obstruction, ...]
    # KnotInfo's 4-genera as (least, greatest), or None: shown beside the bounds, never as one.
    tabulated_topological: tuple[int, int] | None
    tabulated_smooth: tuple[int, int] | None

    @property
    def topological_four_genus_at_least(self) -> int:
        return max(o.four_genus_at_least for o in self.obstructions
                   if o.category == "topological")

    @property
    def smooth_four_genus_at_least(self) -> int:
        """A locally flat surface may be rougher than a smooth one, so both kinds count."""
        return max(o.four_genus_at_least for o in self.obstructions)

    @property
    def all_vanish(self) -> bool:
        return not any(o.obstructs for o in self.obstructions)


def satisfies_fox_milnor(alexander) -> bool:
    """Whether the polynomial is f(t) f(1/t) up to a unit."""
    def reciprocal(factor):
        turned = factor[::-1]
        return turned if turned[-1] > 0 else [-c for c in turned]

    # Other factors come in reciprocal pairs, because the polynomial is symmetric.
    return all(times % 2 == 0 for factor, times in factored(alexander)
               if reciprocal(factor) == factor)


def _tabulated(knot: NormalizedDiagram, column: str):
    if knot.identity is None:
        return None
    raw = str(knotinfo_backend.lookup(knot.identity).get(column) or "").strip()
    if not raw:
        return None
    value = ast.literal_eval(raw)
    return (value, value) if isinstance(value, int) else (min(value), max(value))


def obstruction_profile(knot: NormalizedDiagram, validate: str = "strict") -> ObstructionProfile:
    """Every obstruction Tetradrome computes, from validated invariants."""
    results = invariants.compute_all(knot, _USED, validate=validate)
    value = {name: result.value for name, result in results.items()}
    s, tau, nu, epsilon = (value[name] for name in ("rasmussen_s", "ozsvath_szabo_tau", "nu",
                                                    "epsilon"))
    # nu(-K) = tau(-K) + 1 exactly when epsilon(-K) = -1.
    mirror_nu = -tau + (epsilon == 1)
    tristram = max((abs(point.after) for point in value["signature_function"]), default=0) // 2
    square = satisfies_fox_milnor(value["alexander_polynomial"])

    def entry(name, category, shown, obstructs, bound, theorem, *used):
        return Obstruction(name, category, shown, obstructs, bound, theorem,
                           tuple(results[u] for u in used))

    obstructions = (
        entry("fox_milnor", "topological", square, not square, int(not square),
              "the Alexander polynomial of a slice knot is f(t) f(1/t) (Fox-Milnor)",
              "alexander_polynomial"),
        entry("arf_invariant", "topological", value["arf_invariant"], value["arf_invariant"] != 0,
              value["arf_invariant"], "a slice knot has Arf invariant 0 (Robertello)",
              "arf_invariant"),
        entry("signature_function", "topological", 2 * tristram, tristram > 0, tristram,
              "|sigma(w)| <= 2 g_4 away from the roots of the Alexander polynomial "
              "(Murasugi, Levine, Tristram)", "signature_function"),
        entry("rasmussen_s", "smooth", s, s != 0, abs(s) // 2, "|s| <= 2 g_4 (Rasmussen)",
              "rasmussen_s"),
        entry("ozsvath_szabo_tau", "smooth", tau, tau != 0, abs(tau),
              "|tau| <= g_4 (Ozsvath-Szabo)", "ozsvath_szabo_tau"),
        entry("nu", "smooth", (nu, mirror_nu), max(nu, mirror_nu) > 0, max(nu, mirror_nu, 0),
              "nu(K) <= g_4 and nu(-K) <= g_4 (Ozsvath-Szabo)", "nu", "ozsvath_szabo_tau",
              "epsilon"),
        entry("epsilon", "smooth", epsilon, epsilon != 0, int(epsilon != 0),
              "a slice knot has epsilon 0 (Hom)", "epsilon"),
    )
    try:
        from .diagrams.morse import morse_diagram
        from .engines.bordered.knot import knot_complex
        from .fourmanifolds.surgery import nu_plus
        complex_ = knot_complex(morse_diagram(knot.pd_code))
        here, mirror = (nu_plus(complex_.local_h_invariants()),
                        nu_plus(complex_.dual().local_h_invariants()))
        bound = max(here, mirror)
        obstructions += (
            entry("nu_plus", "smooth", (here, mirror), bound > 0, bound,
                  "nu+(K) <= g_4 and nu+(-K) <= g_4 (Hom-Wu, Rasmussen)"),)
    except TetradromeError:
        pass  # the UV=0 complex does not determine V_s for this knot; skip the nu+ bound
    diagram = reduced(knot.pd_code)
    if is_alternating(diagram):
        cover = d_invariants(diagram)
        if 4 * cover.at_spin_structure != -value["signature"]:
            raise TetradromeError(f"{knot.shown_as}: the double cover's d-invariant at its spin "
                                  f"structure is {cover.at_spin_structure}, not minus a quarter of "
                                  f"the signature.")
        extends = cover.vanishing_metabolizer() is not None
        embeds = all(form.embedding(form.rank) is not None for form in goeritz_forms(diagram))
        obstructions += (
            entry("d_invariants", "smooth", extends, not extends, int(not extends),
                  "d vanishes on a subgroup of square-root order in H_1 of a slice knot's double "
                  "branched cover (Ozsvath-Szabo)"),
            entry("goeritz_lattice", "smooth", embeds, not embeds, int(not embeds),
                  "both Goeritz lattices of a slice alternating knot embed in Z^n of the same rank "
                  "(Donaldson)"))
    profile = ObstructionProfile(
        results["rasmussen_s"].knot, obstructions,
        _tabulated(knot, "topological_four_genus"), _tabulated(knot, "smooth_four_genus"))
    for bound, tabulated, kind in (
            (profile.topological_four_genus_at_least, profile.tabulated_topological, "topological"),
            (profile.smooth_four_genus_at_least, profile.tabulated_smooth, "smooth")):
        if tabulated is not None and bound > tabulated[1]:
            raise TetradromeError(f"{profile.knot}: the {kind} 4-genus is at least {bound} by these "
                                  f"invariants and at most {tabulated[1]} in KnotInfo.")
    return profile


@dataclass(frozen=True)
class SlicenessVerdict:
    """What the obstructions say about a knot's sliceness: they can rule it out, never confirm it."""

    knot: str
    topologically_slice: bool | None   # False when an obstruction fires, None when none does
    smoothly_slice: bool | None
    obstructed_by: tuple[str, ...]     # the obstructions that fired


def slice_status(knot: NormalizedDiagram, validate: str = "strict") -> SlicenessVerdict:
    """The obstruction profile as a verdict: not slice where an obstruction fires, undetermined
    where none does. A topological obstruction rules out smooth sliceness too, so every fired
    obstruction bears on the smooth verdict and the topological ones also on the topological."""
    profile = obstruction_profile(knot, validate)
    fired = [o for o in profile.obstructions if o.obstructs]
    topological = [o.name for o in fired if o.category == "topological"]
    return SlicenessVerdict(
        profile.knot,
        topologically_slice=False if topological else None,
        smoothly_slice=False if fired else None,
        obstructed_by=tuple(o.name for o in fired))


def _is_symmetric(factor: list[int]) -> bool:
    """Whether an irreducible Alexander factor is symmetric, i.e. g(t) = +- t^deg g(1/t)."""
    return factor == factor[::-1] or factor == [-c for c in factor[::-1]]


def _at_minus_one(factor: list[int]) -> int:
    return sum(c * (-1) ** i for i, c in enumerate(factor))


def _prime_exponents(number: int) -> dict[int, int]:
    """The prime factorization of ``|number|`` as ``{prime: exponent}``."""
    number, exponents, divisor = abs(number), {}, 2
    while divisor * divisor <= number:
        while number % divisor == 0:
            exponents[divisor] = exponents.get(divisor, 0) + 1
            number //= divisor
        divisor += 1
    if number > 1:
        exponents[number] = exponents.get(number, 0) + 1
    return exponents


def algebraic_concordance_order(knot: NormalizedDiagram, validate: str = "strict"):
    """The order of the knot's class in Levine's algebraic concordance group: 1, 2, 4, or infinity.

    Livingston's algorithm (arXiv:0806.3068) from the Seifert form: infinite order is seen by a
    nonzero Levine-Tristram signature; a finite class has order 1 unless the Alexander polynomial has
    a symmetric irreducible factor of odd exponent, in which case it is 2 or 4; it is 4 when a prime
    p = 3 (mod 4) divides the determinant to an odd power, and 2 when no such prime divides g(-1) for
    any odd-exponent symmetric factor g. The one case this does not settle -- an odd-exponent
    symmetric factor with p = 3 (mod 4) dividing g(-1), but no such prime to an odd power in the
    determinant -- is genuinely 2-or-4 and needs a p-adic Witt computation; that case raises rather
    than guess. Returns ``math.inf`` for infinite order and an ``int`` otherwise.
    """
    results = invariants.compute_all(
        knot, ["signature", "signature_function", "alexander_polynomial", "determinant"], validate)
    return _algebraic_order(
        knot.shown_as, results["signature"].value, results["signature_function"].value,
        results["alexander_polynomial"].value, results["determinant"].value)


def _algebraic_order(shown, signature, signature_breaks, alexander, determinant):
    """The algebraic concordance order from the computed invariants; raises on the 2-or-4 case."""
    # Infinite order is seen by a nonzero Tristram-Levine signature on an arc between roots; the
    # value exactly at a root (point.at) is of the degenerate form there and is not that signature.
    if signature != 0 or any(point.before or point.after for point in signature_breaks):
        return math.inf
    symmetric_odd = [factor for factor, exponent in factored(list(alexander))
                     if exponent % 2 == 1 and _is_symmetric(factor)]
    if not symmetric_odd:
        return 1
    determinant_primes = _prime_exponents(determinant)
    if any(prime % 4 == 3 and exponent % 2 == 1 for prime, exponent in determinant_primes.items()):
        return 4
    order_four_primes = {prime for factor in symmetric_odd
                         for prime in _prime_exponents(_at_minus_one(factor)) if prime % 4 == 3}
    if not order_four_primes:
        return 2
    raise TetradromeError(
        f"{shown}: the algebraic concordance order is 2 or 4; telling them apart needs a p-adic "
        f"Witt computation at {sorted(order_four_primes)}, which is not implemented.")


@dataclass(frozen=True)
class ConcordanceOrder:
    """A lower bound on a knot's order in the concordance group, from its algebraic order.

    Both the smooth and the topological concordance groups map onto Levine's algebraic concordance
    group, so the order of a knot is a multiple of its algebraic concordance order and infinite
    whenever that is. ``at_least`` is that lower bound (an int, or ``math.inf``); ``infinite`` marks
    the order settled as infinite. A finite algebraic order never pins the concordance order down --
    a knot with finite algebraic order can still have infinite concordance order.
    """

    knot: str
    category: str  # "smooth" | "topological"
    at_least: Any  # an int, or math.inf
    infinite: bool
    source: str
    tabulated: Any  # KnotInfo's value: an int, math.inf, (lo, hi), or None -- shown, never a value


def _tabulated_order(knot: NormalizedDiagram, column: str):
    if knot.identity is None:
        return None
    raw = str(knotinfo_backend.lookup(knot.identity).get(column) or "").strip()
    if not raw:
        return None
    if raw == "infty":
        return math.inf
    if raw.startswith("["):
        low, high = (part.strip() for part in raw.strip("[]").split(","))
        point = lambda text: math.inf if text == "infty" else int(text)
        return (point(low), point(high))
    return int(raw)


def _check_order(shown: str, category: str, at_least, infinite: bool, tabulated) -> None:
    """Fail loud when the algebraic lower bound contradicts KnotInfo's concordance order."""
    if tabulated is None:
        return
    upper = tabulated[1] if isinstance(tabulated, tuple) else tabulated
    if infinite:
        if upper != math.inf:
            raise TetradromeError(f"{shown}: the {category} concordance order is infinite by the "
                                  f"algebraic order but {tabulated} in KnotInfo.")
        return
    if at_least > upper:
        raise TetradromeError(f"{shown}: the {category} concordance order is at least {at_least} by "
                              f"the algebraic order but at most {upper} in KnotInfo.")
    if not isinstance(tabulated, tuple) and upper != math.inf and upper % at_least != 0:
        raise TetradromeError(f"{shown}: the {category} concordance order is a multiple of "
                              f"{at_least} by the algebraic order but KnotInfo lists {upper}.")


def concordance_order(knot: NormalizedDiagram, category: str = "smooth",
                      validate: str = "strict") -> ConcordanceOrder:
    """A lower bound on the knot's order in the smooth or topological concordance group.

    From the algebraic concordance order (Levine): the concordance order is a multiple of it, hence
    at least it, and infinite whenever it is. Reports the bound, its source, and KnotInfo's
    tabulated order side by side; never returns a bound as the order.
    """
    if category not in ("smooth", "topological"):
        raise ValueError(f"category must be 'smooth' or 'topological', not {category!r}")
    try:
        algebraic = algebraic_concordance_order(knot, validate)
    except TetradromeError:
        algebraic = 2  # the one unsettled case is algebraic order 2 or 4, so the order is >= 2
    infinite = algebraic == math.inf
    tabulated = _tabulated_order(knot, f"{category}_concordance_order")
    _check_order(knot.shown_as, category, algebraic, infinite, tabulated)
    source = ("the concordance order is a multiple of the algebraic concordance order (Levine), "
              "hence at least it and infinite whenever it is")
    return ConcordanceOrder(knot.shown_as, category, algebraic, infinite, source, tabulated)
