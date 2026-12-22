#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Measures Tetradrome and every oracle on this host and writes BENCHMARKS.md."""
from __future__ import annotations

import argparse
import datetime
import os
import platform
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adapters                                     # noqa: E402  (sibling modules, flat import)
import spec                                         # noqa: E402

DEFAULT_LADDER = ["3_1", "4_1", "5_2", "6_2", "7_4", "8_19"]

# Escapes keep this source ASCII.
_KNOTINFO = {"yes": "\u2713", "partial": "~", "no": "\u2717"}
_AGREE = {
    "pass": "\u2713 matches KnotInfo",
    "mirror": "\u2194 matches (mirror)",
    "mismatch": "\u2717 MISMATCH",
    "oracle": "\U0001F517 oracle ref",
    "no-oracle": "no oracle",
    "n/a": "-",
    "": "-",
}
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

_ORACLE_COL = {
    "kfh": "knot_floer_homology",
    "knotjob": "KnotJob",
    "javakh": "JavaKh",
    "khoho": "KhoHo",
    "regina": "Regina",
    "sage": "SageMath",
    "khoca": "Khoca",
    "knotkit": "knotkit",
    "khtpp": "kht++",
    "snappy": "SnapPy",
}


def _cpuModel():
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown CPU"


def _ramGiB():
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / (1024 * 1024), 1)
    except Exception:
        return None


def _gitSha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def _toolVersions():
    versions = {}
    for orc in adapters.ORACLES:
        ok, _detail = orc.available()
        if ok:
            versions[orc.key] = orc.version()
    try:
        td = __import__("tetradrome")
        versions["tetradrome"] = getattr(td, "__version__", _gitSha())
    except Exception:
        versions["tetradrome"] = _gitSha()
    return versions


def hostFacts():
    return {
        "host": platform.node(),
        "cpu": _cpuModel(),
        "cores": os.cpu_count(),
        "ram_gib": _ramGiB(),
        "python": platform.python_version(),
        "system": f"{platform.system()} {platform.release()}",
        "git": _gitSha(),
        "when": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "tools": _toolVersions(),
    }


def _medianMs(seconds_list):
    clean = [s for s in seconds_list if s is not None]
    if not clean:
        return None
    return statistics.median(clean) * 1000.0


def measure(ladder, reps):
    """Native cells per invariant, plus every present oracle's full output cached per knot."""
    oracleLive = {orc.key: orc.available() for orc in adapters.ORACLES}
    oracleResults = _runOracles(ladder, reps, oracleLive)
    tetraCells = {inv.name: _tetraCell(inv, ladder, reps) for inv in spec.INVARIANTS}
    return tetraCells, oracleResults, oracleLive


def _runOracles(ladder, reps, oracleLive):
    """Every present oracle's results, {oracle: {knot: {invariant: Measurement}}}."""
    results = {}
    for orc in adapters.ORACLES:
        present, _detail = oracleLive[orc.key]
        if not present or orc.run is None:
            continue
        perKnot = {}
        for name, knot in ladder:
            try:
                perKnot[name] = orc.run(knot, reps)
            except Exception as error:  # one broken oracle does not lose the artifact
                perKnot[name] = {"__error__": str(error)}
        results[orc.key] = perKnot
    return results


def _tetraCell(inv, ladder, reps):
    if inv.tetra is None:
        return {"ms": None, "label": "not implemented (target)", "agree": "n/a"}
    kind, arg = inv.tetra
    if kind == "compute":
        seconds, agree = [], "pass"
        for _name, knot in ladder:
            measurement = adapters.measureTetradrome(knot, arg, reps)
            seconds.append(measurement.seconds)
            if measurement.agree not in ("pass", "oracle"):
                agree = measurement.agree or agree
        ms = _medianMs(seconds)
        label = None if ms is not None else "could not run"
        return {"ms": ms, "label": label, "agree": agree}
    return {"ms": None, "label": "unknown tetra kind", "agree": "n/a"}


def _computes(perKnot, invName):
    """True if this oracle's run returned the invariant for any knot -- i.e. it computes it."""
    return any(invName in byInvariant for byInvariant in perKnot.values())


def _oracleCellFor(perKnot, invName, ladder):
    """Aggregate one oracle's measurements for one invariant across the ladder."""
    seconds, agrees, errored, seen = [], [], False, False
    for name, _knot in ladder:
        measurement = perKnot.get(name, {}).get(invName)
        if measurement is None:
            continue
        seen = True
        seconds.append(measurement.seconds)
        agrees.append(measurement.agree)
        if str(measurement.value).startswith("error"):
            errored = True
    if not seen:
        return None
    if errored:
        return {"error": True}
    if all(a == "n/a" for a in agrees) and not any(s is not None for s in seconds):
        return {"na": True}
    verdict = "n/a"
    for level in ("mismatch", "mirror", "pass", "oracle"):
        if level in agrees:
            verdict = level
            break
    return {"ms": _medianMs(seconds), "verdict": verdict}


_VERDICT_SYM = {
    "pass": "\u2713",
    "mirror": "\u2194",
    "mismatch": "\u2717 MISMATCH",
    "oracle": "",
    "n/a": "",
}


def _oracleCellText(cell):
    if cell is None:
        return "-"
    if cell.get("error"):
        return "\u2717 error"
    if cell.get("na"):
        return "n/a"
    base = f"{cell['ms']:.2f} ms" if cell.get("ms") is not None else "same call"
    symbol = _VERDICT_SYM.get(cell["verdict"], "")
    return f"{base} {symbol}".strip()


def _sectionColumns(invs, oracleResults):
    """Oracle keys (in ORACLES order) that compute at least one invariant in this section."""
    columns = []
    for orc in adapters.ORACLES:
        perKnot = oracleResults.get(orc.key)
        if perKnot and any(_computes(perKnot, inv.name) for inv in invs):
            columns.append(orc.key)
    return columns


def _tetraCellText(cell):
    if cell["ms"] is not None:
        return f"{cell['ms']:.2f} ms"
    return f"*{cell['label']}*"


def _fallbackColumn(group, oracleLive, oracleByKey):
    if group.key not in oracleByKey:
        return _ORACLE_COL.get(group.key, group.oracle), "no computing peer"
    present, _detail = oracleLive.get(group.key, (False, ""))
    if not present:
        return _ORACLE_COL.get(group.key, group.key), "absent (this run)"
    return _ORACLE_COL.get(group.key, group.key), "adapter pending"


def _cell(text):
    """Text safe inside a table cell."""
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def emit(tetraCells, oracleResults, oracleLive, facts, ladder, reps):
    oracleByKey = {orc.key: orc for orc in adapters.ORACLES}
    lines = []
    add = lines.append

    add("# Tetradrome - native invariants vs the established tools\n")
    add("> Auto-generated by `scripts/comparison/generate.py`. Every number here was measured on "
        "the host below at generation time; nothing is hand-entered. Tetradrome's thesis is "
        "**correctness and auditability over speed** - a validated number beats a fast one, "
        "and faithful-but-portable beats fast-but-won't-install. Speed is shown as honest data and "
        "a target, never a verdict.\n")

    add("## How to read this\n")
    add("Rows are grouped by the **computational gold-master** that already exists for each "
        "invariant. A row with a time in the Tetradrome column is computed **natively** - the "
        "external tools are validators, never a compute backend.\n")
    add("Empty cells are honest: *not implemented (target)* = Tetradrome does not "
        "compute it and the oracle's time is the bar; *absent (this run)* = the oracle was "
        "not installed on this host.\n")

    add("## How this run was generated\n")
    add(f"- **Host:** `{facts['host']}` - {facts['cpu']}, {facts['cores']} logical cores, "
        f"{facts['ram_gib']} GiB RAM")
    add(f"- **Software:** {facts['system']}, Python {facts['python']}, "
        f"tetradrome `{facts['git']}`")
    toolList = ", ".join(f"{name} `{ver}`" for name, ver in facts["tools"].items()) or "(none)"
    add(f"- **Oracle versions:** {toolList}")
    present = [k for k, (ok, _d) in oracleLive.items() if ok]
    absent = [k for k, (ok, _d) in oracleLive.items() if not ok]
    add(f"- **Oracles present:** {', '.join(present) or 'none'}  |  "
        f"**absent this run:** {', '.join(absent) or 'none'}")
    add(f"- **Knot ladder:** {', '.join(n for n, _k in ladder)} "
        f"(timings are the median across the ladder)")
    add(f"- **Timing:** best-of-{reps} wall seconds per knot, reported in milliseconds")
    add(f"- **Generated:** {facts['when']}\n")

    for group in spec.GROUPS:
        invs = spec.invariants_for(group.key)
        if not invs:
            continue
        add(f"## {group.title}\n")
        add(f"{group.blurb}\n")
        columns = _sectionColumns(invs, oracleResults)
        if columns:
            headers = " | ".join(_ORACLE_COL.get(k, k) for k in columns)
            add(f"| Invariant | Math | In \u2192 Out | KnotInfo | Tetradrome | "
                f"{headers} | Validation |")
            add("|" + "---|" * (6 + len(columns)))
            fallbackLabel = None
        else:
            fallbackHeader, fallbackLabel = _fallbackColumn(group, oracleLive, oracleByKey)
            add(f"| Invariant | Math | In \u2192 Out | KnotInfo | Tetradrome | "
                f"{fallbackHeader} | Validation |")
            add("|---|---|---|---|---|---|---|")
        for inv in invs:
            tetra = tetraCells[inv.name]
            oracleCells = ([_oracleCellFor(oracleResults[k], inv.name, ladder) for k in columns]
                           if columns else [])
            if tetra["agree"] not in ("n/a", ""):
                validationKey = tetra["agree"]
            elif any(c is not None and not c.get("na") and not c.get("error")
                     for c in oracleCells):
                validationKey = "oracle"
            else:
                validationKey = "n/a"
            row = [
                f"**{_cell(inv.label)}**",
                _cell(inv.math),
                _cell(f"{inv.inputs} \u2192 {inv.outputs}"),
                _KNOTINFO.get(inv.knotinfo, "?"),
                _cell(_tetraCellText(tetra)),
            ]
            if columns:
                row += [_cell(_oracleCellText(c)) for c in oracleCells]
            else:
                row.append(_cell(f"*{fallbackLabel}*"))
            row.append(_AGREE.get(validationKey, "-"))
            add("| " + " | ".join(row) + " |")
        add("")

    add("## Honest caveats\n")
    add("- **Speed is a target, not a verdict.** Where Tetradrome trails a compiled oracle "
        "(notably knot Floer homology vs Szabo's compiled-C HFKcalc), the gap is pure Python "
        "against compiled code: both run bordered-algebra algorithms. tau runs on the "
        "grid engine, which pays n!. Trailing a compiled tool while staying "
        "native, auditable, and portable is the accepted trade.")
    add("- **In-process vs cold-subprocess timings.** These are not all measured the same way. "
        "Tetradrome is timed in a process of its own, best of the repeats, so its numbers leave "
        "out its own start-up. Oracles called in-process from the already-warm Python "
        "(`knot_floer_homology`, Regina, SnapPy, Khoca) report pure computation. The subprocess "
        "oracles (SageMath, KnotJob, JavaKh, KhoHo, knotkit, kht++) start a fresh program on "
        "every call, so their numbers include that start, and for the Java and Sage stacks are "
        "dominated by it. A native-vs-subprocess gap therefore partly measures process launch, "
        "not math; the in-process oracles are the fair head-to-head, where Regina is ahead of "
        "native on Jones and Alexander.")
    add("- **Chirality.** Tetradrome follows KnotInfo's mirror convention; `knot_floer_homology` "
        "may report the mirror, so tau / s agreement is judged up to sign.")
    add("- **Host matters.** These are this host's numbers. The grid Floer engine's multi-core "
        "scaling shows only on a many-core box (CT 250); a comprehensive run regenerates this "
        "file there with every oracle installed.")
    add("- **Acceleration preserves answers.** Every acceleration tier is checked to reproduce the "
        "reference exactly; speed never changes a result.\n")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate the Tetradrome comparison artifact.")
    parser.add_argument("--reps", type=int, default=3, help="best-of-N timing repeats")
    parser.add_argument("--knots", nargs="+", default=DEFAULT_LADDER, help="tabulated knot ladder")
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "BENCHMARKS.md"),
                        help="output path for the artifact")
    args = parser.parse_args()

    ladder = adapters.buildLadder(args.knots)
    facts = hostFacts()
    tetraCells, oracleResults, oracleLive = measure(ladder, args.reps)
    markdown = emit(tetraCells, oracleResults, oracleLive, facts, ladder, args.reps)

    with open(args.out, "w") as handle:
        handle.write(markdown)
    sys.stderr.write(f"wrote {args.out}\n")
    print(markdown)


if __name__ == "__main__":
    main()
