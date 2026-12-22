# SPDX-License-Identifier: Apache-2.0

"""The Conway knot is not slice, recomputed: ``python -m tetradrome.conway``.

The argument is Piccirillo's (arXiv:1808.02923). What is computed here and what is cited is said in
the report it writes.
"""
from __future__ import annotations

import argparse
import sys

from . import catalog, invariants, knots
from .concordance import obstruction_profile
from .errors import TetradromeError
from .reports import environment, profile_conclusion, profile_table, results_table

_SIBLING = "piccirillo_conway_sibling"


def _khovanov_as_published(ranks: dict) -> None:
    published = {(h, q): rank for h, row in catalog.PICCIRILLO_KHOVANOV.items()
                 for q, rank in row.items()}
    if ranks != published:
        raise TetradromeError("the rational Khovanov homology of the sibling's diagram is not the "
                              "one published for K'.")


def report(validate: str = "strict") -> str:
    conway, kinoshita = knots.from_name("11n_34"), knots.from_name("11n_42")
    sibling = catalog.get(_SIBLING)
    profiles = [obstruction_profile(knot, validate) for knot in (conway, kinoshita)]
    if not all(profile.all_vanish for profile in profiles):
        raise TetradromeError("an obstruction does not vanish for the Conway knot or its mutant.")
    computed = invariants.compute_all(sibling, ["alexander_polynomial", "rational_khovanov_homology",
                                                "rasmussen_s"], validate=validate)
    _khovanov_as_published(computed["rational_khovanov_homology"].value)
    s = computed["rasmussen_s"].value
    if s == 0:
        raise TetradromeError("s vanishes for the sibling, so the argument does not close.")
    source = catalog.entry(_SIBLING).source

    return f"""# The Conway knot is not smoothly slice

The argument is Lisa Piccirillo's (*The Conway knot is not slice*, Annals of Mathematics 191, 2020,
arXiv:1808.02923). This report recomputes its numbers.

## 1. The invariants of the Conway knot itself say nothing

{profile_table(profiles[0])}

{profile_conclusion(profiles[0])}

Its mutant, the Kinoshita-Terasaka knot 11n_42, is slice, and has the same profile:
{profile_conclusion(profiles[1])}

## 2. A knot K' with the same 0-trace

**Cited, not computed:** K' and the Conway knot have diffeomorphic 0-traces (Piccirillo,
Proposition 2.1).

The diagram of K' used here has {len(sibling.pd_code)} crossings. {source}

## 3. K' is not smoothly slice

{results_table(computed.values())}

Its rational Khovanov homology has rank {sum(computed["rational_khovanov_homology"].value.values())}
and equals the published one in every bidegree. s(K') = {s}, and a slice knot has s = 0 (Rasmussen).

## 4. So the Conway knot is not smoothly slice

**Cited:** a knot is smoothly slice exactly when its 0-trace embeds smoothly in the 4-sphere (the
trace embedding lemma). K' has the same trace as the Conway knot and is not slice, so neither is the
Conway knot.

## What this rests on

| Step | Strength |
|---|---|
| Every obstruction in section 1 vanishes | computation |
| K' and the Conway knot share a trace | theorem, cited |
| s(K') = {s} | computation |
| s obstructs sliceness | theorem, cited |
| Trace embedding lemma | theorem, cited |

Computed with {environment(computed["rasmussen_s"])}.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute the numbers in Piccirillo's proof that "
                                                 "the Conway knot is not slice.")
    parser.add_argument("--validate", choices=("strict", "soft", "off"), default="strict")
    parser.add_argument("--out", help="write the report here instead of printing it")
    arguments = parser.parse_args()
    text = report(arguments.validate)
    if arguments.out:
        with open(arguments.out, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    # Jobs name their functions by module, and a worker cannot import "__main__".
    from tetradrome.conway import main as importable

    importable()
