# SPDX-License-Identifier: Apache-2.0

"""Results as Markdown, each number with how it was computed and what checked it."""
from __future__ import annotations

from .concordance import ObstructionProfile
from .invariants import InvariantResult


def _checked_by(result: InvariantResult) -> str:
    passed = [f"{record.oracle} {record.version.removeprefix(record.oracle + ' ')}"
              for record in result.validation.validators if record.verdict == "pass"]
    return ", ".join(passed) or "nothing"


def _seconds(result: InvariantResult) -> str:
    return f"{sum(job.seconds for job in result.provenance.computation.jobs):.2f} s"


def results_table(results) -> str:
    """One row per result: value, method, checks, time."""
    lines = ["| Invariant | Value | Method | Agrees with | Time |", "|---|---|---|---|---|"]
    lines += [f"| `{r.invariant}` | {_shown(r.value)} | `{r.provenance.method}` | "
              f"{_checked_by(r)} | {_seconds(r)} |" for r in results]
    return "\n".join(lines)


def _shown(value) -> str:
    text = str(value).replace("|", "\\|")
    return text if len(text) <= 60 else text[:57] + "..."


def profile_table(profile: ObstructionProfile) -> str:
    lines = ["| Condition a slice knot meets | Kind | Value | Obstructs |", "|---|---|---|---|"]
    lines += [f"| {o.theorem.replace('|', chr(92) + '|')} | {o.category} | {_shown(o.value)} | "
              f"{'**yes**' if o.obstructs else 'no'} |" for o in profile.obstructions]
    return "\n".join(lines)


def profile_conclusion(profile: ObstructionProfile) -> str:
    topological = profile.topological_four_genus_at_least
    smooth = profile.smooth_four_genus_at_least
    if topological:
        verdict = (f"{profile.knot} is not slice, smoothly or topologically: its topological "
                   f"4-genus is at least {topological} and its smooth 4-genus at least {smooth}.")
    elif smooth:
        verdict = (f"{profile.knot} is not smoothly slice: its smooth 4-genus is at least "
                   f"{smooth}. No topological obstruction was found.")
    else:
        verdict = (f"Every obstruction computed here vanishes for {profile.knot}. That does not "
                   f"show that it is slice.")
    return verdict


def four_genus_report(profile: ObstructionProfile) -> str:
    """The smooth and topological 4-genus, each bounded below by its obstructions.

    Every obstruction that carries a bound is listed with its value and the theorem behind it; the
    bound is their maximum, and KnotInfo's tabulated range stands beside it, never as the value.
    """
    lines = []
    for category, tabulated in (("topological", profile.tabulated_topological),
                                ("smooth", profile.tabulated_smooth)):
        contributors = [o for o in profile.obstructions
                        if (o.category == category or category == "smooth") and o.four_genus_at_least]
        bound = max((o.four_genus_at_least for o in contributors), default=0)
        lines.append(f"### {category.capitalize()} 4-genus")
        lines.append(f"At least **{bound}**." + (
            f" KnotInfo records {tabulated[0]}" + (f" to {tabulated[1]}" if tabulated[1] != tabulated[0] else "")
            + "." if tabulated is not None else " KnotInfo has no value."))
        if contributors:
            lines.append("")
            lines.append("| Obstruction | Bound | Theorem |")
            lines.append("|---|---|---|")
            lines += [f"| `{o.name}` | {o.four_genus_at_least} | {o.theorem.replace(chr(124), chr(92) + chr(124))} |"
                      for o in sorted(contributors, key=lambda o: -o.four_genus_at_least)]
        lines.append("")
    return "\n".join(lines).rstrip()


# Invariants grouped for the report, in the order each group is shown.
_GROUPS = (
    ("Classical", ("determinant", "signature", "signature_function", "alexander_polynomial",
                   "conway_polynomial", "arf_invariant")),
    ("Polynomials", ("jones_polynomial", "homfly_polynomial", "kauffman_polynomial",
                     "q_polynomial")),
    ("Knot Floer", ("knot_floer_homology", "three_genus", "fibered", "ozsvath_szabo_tau", "nu",
                    "epsilon", "l_space_knot")),
    ("Khovanov", ("khovanov_homology", "rational_khovanov_homology", "integral_khovanov_homology",
                  "reduced_khovanov_homology", "reduced_rational_khovanov_homology",
                  "reduced_integral_khovanov_homology", "reduced_integral_odd_khovanov_homology",
                  "khovanov_width", "rasmussen_s")),
    ("Covers", ("torsion_numbers",)),
)


def knot_report(knot, validate: str = "strict") -> str:
    """Every invariant Tetradrome computes for a knot, grouped, with how each was checked.

    Runs one scheduler pass (``compute_all``) and lays the results out with their methods, the
    oracles that agreed, and the times, then the concordance obstructions and the 4-genus bounds.
    """
    from . import invariants
    from .concordance import obstruction_profile

    results = invariants.compute_all(knot, validate=validate)
    name = next(iter(results.values())).knot
    lines = [f"# {name}", ""]
    for title, names in _GROUPS:
        present = [results[n] for n in names if n in results]
        if present:
            lines += [f"## {title}", "", results_table(present), ""]
    profile = obstruction_profile(knot, validate=validate)
    lines += ["## Sliceness obstructions", "", profile_table(profile), "",
              profile_conclusion(profile), "", four_genus_report(profile), "",
              f"Computed with {environment(next(iter(results.values())))}."]
    return "\n".join(lines)


def environment(result: InvariantResult) -> str:
    """The software and machine behind a result."""
    provenance = result.provenance
    versions = ", ".join(f"{name} {version}" for name, version in provenance.library_versions)
    return (f"{provenance.backend} {provenance.backend_version}, source digest "
            f"`{provenance.computation.source[:16]}`; {versions}")
