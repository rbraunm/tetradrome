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


def environment(result: InvariantResult) -> str:
    """The software and machine behind a result."""
    provenance = result.provenance
    versions = ", ".join(f"{name} {version}" for name, version in provenance.library_versions)
    return (f"{provenance.backend} {provenance.backend_version}, source digest "
            f"`{provenance.computation.source[:16]}`; {versions}")
