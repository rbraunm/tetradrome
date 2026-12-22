# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The rows of BENCHMARKS.md: every invariant shown, and what it is checked against."""
from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class Group:
    key: str
    title: str
    oracle: str
    blurb: str


@dataclasses.dataclass(frozen=True)
class Invariant:
    name: str  # compute()'s name where it has one
    label: str
    group: str
    math: str
    inputs: str
    outputs: str
    knotinfo: str
    tetra: tuple | None


GROUPS = [
    Group(
        "kfh",
        "knot Floer homology -- vs Szabo's HFK Calculator (`knot_floer_homology`)",
        "knot_floer_homology (Szabo HFKcalc, GPLv2+, binary wheel)",
        "Tetradrome computes these natively with two engines (Apache-2.0, auditable): its own "
        "bordered-algebra engine, written from Ozsvath and Szabo's papers and timed here, and the "
        "grid engine (multi-core/optional-GPU, every tier checked to reproduce the reference), "
        "which any knot can be sent to by name. Both must give the same ranks. `knot_floer_homology` wraps Szabo's compiled-C HFKcalc, which runs the "
        "bordered-algebra algorithm too, and is a validator only, never a compute backend.",
    ),
    Group(
        "knotjob",
        "Khovanov-family homology -- vs KnotJob / Khoca / JavaKh / KhoHo / knotkit / kht++",
        "KnotJob (Schutz, Java); Khoca (C++/Python); JavaKh (Java); KhoHo (PARI/gp); "
        "knotkit (C++); kht++ (C++, fed KnotInfo braid words)",
        "Computed natively by scanning the diagram (Bar-Natan), with the cube of resolutions as the "
        "independent reference. KnotInfo's "
        "Khovanov columns are themselves KnotJob output. Pure Python and one schema vs Java / "
        "Mathematica; reproducible across the acceleration tiers.",
    ),
    Group(
        "sage",
        "Classical & polynomial invariants -- vs SageMath / Regina",
        "SageMath knot tools (provisioned on CT 250 only); Regina; (Spherogram's are Sage-gated)",
        "Computed natively from a Seifert matrix or a state sum. KnotInfo tabulates the "
        "values; SageMath and Regina are the live computational peers (Spherogram under plain "
        "pip is diagram-only). Pure Python, no Sage runtime required.",
    ),
    Group(
        "khoca",
        "Khovanov-Rozansky / sl(N) -- vs KnotJob (sl(3))",
        "KnotJob (sl(3) from the PD); Khoca only for bipartite matched diagrams",
        "Not computed natively. KnotJob computes sl(3) homology from the PD. Khoca's general sl(N) needs a "
        "bipartite knot given as a matched diagram -- fed a PD it returns nonsense rather than "
        "an error -- so it is not measured here.",
    ),
    Group(
        "snappy",
        "Hyperbolic & geometric -- vs SnapPy / SnapPea",
        "SnapPy / SnapPea (the geometric oracle)",
        "Not computed natively.",
    ),
]


INVARIANTS = [
    Invariant("hfk", "HFK-hat (ranks / polynomial)", "kfh",
              "Bordered-algebra knot Floer homology (Ozsvath-Szabo), grid homology by name; "
              "bigraded ranks, Euler char = Alexander.",
              "PD / braid", "bigraded ranks, HFK polynomial", "yes", ("compute", "knot_floer_homology")),
    Invariant("tau", "Ozsvath-Szabo tau", "kfh",
              "tau from the knot Floer complex over F2[U, V]/(UV) (concordance, |tau| <= g4).",
              "PD / braid", "integer", "yes", ("compute", "ozsvath_szabo_tau")),
    Invariant("seifert_genus", "Seifert genus (via HFK)", "kfh",
              "Top Alexander grading with nonzero HFK (HFK detects genus), from the bordered engine.",
              "PD / braid", "integer", "yes", ("compute", "three_genus")),
    Invariant("fibered", "Fibered-ness (via HFK)", "kfh",
              "HFK detects fibredness (Ni): top Alexander grading has rank 1.",
              "PD / braid", "bool", "yes", ("compute", "fibered")),
    Invariant("epsilon", "Hom epsilon", "kfh",
              "epsilon from the complex over F2[U, V]/(UV) (concordance).",
              "PD / braid", "integer in {-1,0,1}", "yes", ("compute", "epsilon")),
    Invariant("nu", "Ozsvath-Szabo nu", "kfh",
              "nu from the complex over F2[U, V]/(UV); KnotInfo's column contradicts its epsilon.",
              "PD / braid", "integer", "partial", ("compute", "nu")),
    Invariant("l_space", "L-space knot predicate", "kfh",
              "Whether some surgery on the knot is an L-space.",
              "PD / braid", "bool", "yes", ("compute", "l_space_knot")),

    Invariant("khovanov_homology", "Khovanov homology (F2)", "knotjob",
              "Unreduced Khovanov over F2; d^2 = 0 checked.",
              "PD", "bigraded Betti numbers", "yes", ("compute", "khovanov_homology")),
    Invariant("rational_khovanov_homology", "Khovanov homology (Q)", "knotjob",
              "Unreduced Khovanov over Q, in exact arithmetic.",
              "PD", "bigraded Betti numbers", "yes",
              ("compute", "rational_khovanov_homology")),
    Invariant("rasmussen_s", "Rasmussen s", "knotjob",
              "s over Q from reduced Bar-Natan homology (|s|/2 <= g4).",
              "PD", "even integer", "yes", ("compute", "rasmussen_s")),
    Invariant("khovanov_integral", "Khovanov homology (Z, torsion)", "knotjob",
              "Integral Khovanov including torsion.",
              "PD", "bigraded groups + torsion", "yes",
              ("compute", "integral_khovanov_homology")),
    Invariant("khovanov_reduced", "Khovanov homology (reduced)", "knotjob",
              "Basepoint-reduced Khovanov over Z.",
              "PD", "bigraded groups", "yes",
              ("compute", "reduced_integral_khovanov_homology")),
    Invariant("khovanov_odd", "Odd Khovanov homology", "knotjob",
              "Reduced odd Khovanov over Z (Ozsvath-Rasmussen-Szabo), over the cube.",
              "PD", "bigraded groups", "yes",
              ("compute", "reduced_integral_odd_khovanov_homology")),
    Invariant("khovanov_width", "Homological width", "knotjob",
              "Width of (integral) Khovanov homology.",
              "PD", "integer", "no",
              ("compute", "khovanov_width")),

    Invariant("jones_polynomial", "Jones polynomial", "sage",
              "Kauffman bracket, scanned over crossingless pairings.",
              "PD", "Laurent polynomial", "yes", ("compute", "jones_polynomial")),
    Invariant("determinant", "Determinant", "sage",
              "|Delta(-1)| from the Seifert form.",
              "braid / PD", "integer", "yes", ("compute", "determinant")),
    Invariant("signature", "Signature", "sage",
              "Signature of V + V^T (Seifert form).",
              "braid / PD", "integer", "yes", ("compute", "signature")),
    Invariant("alexander_polynomial", "Alexander polynomial", "sage",
              "Canonical Alexander from the Seifert form.",
              "braid / PD", "Laurent polynomial", "yes",
              ("compute", "alexander_polynomial")),
    Invariant("conway_polynomial", "Conway polynomial", "sage",
              "Alexander in the Conway variable z = t^.5 - t^-.5.",
              "braid / PD", "polynomial in z^2", "yes", ("compute", "conway_polynomial")),
    Invariant("homfly_polynomial", "HOMFLY-PT polynomial", "sage",
              "Scanned over stacks of arcs, one for each oriented pairing.",
              "PD", "two-variable polynomial", "yes", ("compute", "homfly_polynomial")),
    Invariant("kauffman_polynomial", "Kauffman polynomial", "sage",
              "Scanned over stacks of arcs, one for each pairing; Q is its value at a = 1.",
              "PD", "two-variable polynomial", "yes", ("compute", "kauffman_polynomial")),
    Invariant("signature_function", "Levine-Tristram signature function", "sage",
              "Signature of (1-w)V + (1-wbar)V^T for w on the unit circle.",
              "braid / PD", "step function on S^1", "yes",
              ("compute", "signature_function")),
    Invariant("torsion_numbers", "Homology of the cyclic branched covers", "sage",
              "Smith form of G^n - (G - 1)^n, G = V (V - V^T)^-1, for 2 to 9 sheets.",
              "braid / PD", "abelian groups", "yes", ("compute", "torsion_numbers")),
    Invariant("arf_invariant", "Arf invariant", "sage",
              "The z^2 coefficient of the Conway polynomial mod 2, checked against Delta(-1) mod 8.",
              "braid / PD", "bit", "yes", ("compute", "arf_invariant")),
    Invariant("sl_n_homology", "sl(N) / Khovanov-Rozansky homology", "khoca",
              "Categorified sl(N) invariant (HOMFLY-homology family).",
              "PD", "triply-graded groups", "no", None),

    Invariant("hyperbolic_volume", "Hyperbolic volume", "snappy",
              "Volume of the complement via an ideal triangulation solved to high precision.",
              "PD / triangulation", "real", "yes", None),
    Invariant("chern_simons", "Chern-Simons invariant", "snappy",
              "Chern-Simons of the hyperbolic structure.",
              "PD / triangulation", "real mod 1", "yes", None),
]


def groups_in_order():
    return list(GROUPS)


def invariants_for(group_key):
    return [inv for inv in INVARIANTS if inv.group == group_key]
