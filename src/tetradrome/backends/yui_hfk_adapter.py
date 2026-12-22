# SPDX-License-Identifier: Apache-2.0

"""yui-hfk (Taketo Sano, MIT) as an oracle for Upsilon and the surgery d-invariants.

Its ``yhf`` command reads a grid diagram as the JSON ``[O sequence, X sequence]`` from a data
directory and prints the invariants. We write the native grid's own sequences, so the comparison
checks the two implementations on the same diagram.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction


def is_available() -> bool:
    return shutil.which(_binary()) is not None


def _binary() -> str:
    return os.environ.get("YHF", "yhf")


def version_info() -> dict:
    if not is_available():
        return {"yui_hfk": "absent"}
    done = subprocess.run([_binary(), "--version"], capture_output=True, text=True)
    return {"yui_hfk": (done.stdout or done.stderr).strip() or "unknown"}


def _run_grid(grid, tail) -> str:
    with tempfile.TemporaryDirectory() as data:
        diagrams = os.path.join(data, "grid_diagrams")
        os.makedirs(diagrams)
        with open(os.path.join(diagrams, "knot.json"), "w") as handle:
            json.dump([list(grid.O), list(grid.X)], handle)
        environment = {**os.environ, "YUI_DATA_DIR": data}
        return subprocess.run([_binary(), *tail], check=True,
                              capture_output=True, text=True, env=environment).stdout


def _run(grid, command: str, extra=()) -> str:
    return _run_grid(grid, [command, *extra, "knot"])


def upsilon_breakpoints(grid) -> list:
    """Upsilon as ``[(t, value)]`` breakpoints of the piecewise-linear function, from yhf."""
    text = _run(grid, "upsilon")
    inside = text[text.index("[") + 1:text.rindex("]")]
    points = []
    for pair in inside.split("), ("):
        t_text, value_text = pair.strip("()").split(",")
        points.append((Fraction(t_text.strip()), Fraction(value_text.strip())))
    return points


def upsilon_at(grid, t) -> Fraction:
    """yhf's Upsilon value at ``t``, by linear interpolation between its breakpoints."""
    t = Fraction(t)
    points = upsilon_breakpoints(grid)
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if t0 <= t <= t1:
            return v0 + (v1 - v0) * (t - t0) / (t1 - t0)
    raise ValueError(f"t = {t} is outside the Upsilon breakpoints.")


def d_invariants(grid, slope) -> dict:
    """yhf's d-invariants of ``slope``-surgery on the grid's knot, as ``{spin_c: value}``."""
    text = _run_grid(grid, ["d", "knot", str(slope)])
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if ":" not in line:
            continue
        index_text, value_text = line.split(":", 1)
        values[int(index_text)] = Fraction(value_text.strip())
    return values


def tau(grid) -> int:
    """yhf's Ozsvath-Szabo tau of the grid's knot."""
    return int(_run_grid(grid, ["tau", "knot"]).strip())


def hfk_ranks(grid) -> dict:
    """yhf's HFK-hat ranks ``{(maslov, alexander): rank}`` of the grid's knot.

    yhf prints a table with Alexander down the rows and Maslov across the columns, a dot for zero.
    """
    text = _run_grid(grid, ["hfk", "knot"])
    lines = [line for line in text.splitlines() if line.strip()]
    header, *rows = lines
    maslov_columns = [int(token) for token in header.split()[1:]]
    ranks = {}
    for row in rows:
        tokens = row.split()
        alexander = int(tokens[0])
        for maslov, entry in zip(maslov_columns, tokens[1:]):
            if entry != ".":
                ranks[(maslov, alexander)] = int(entry)
    return ranks


class YuiHfkValidator:
    """yui-hfk as a validator of tau, from the native grid (small grids only; n! generators)."""

    name = "yui_hfk"
    covered_invariants = {"ozsvath_szabo_tau"}

    def is_available(self) -> bool:
        return is_available()

    def version_info(self) -> dict:
        return version_info()

    def known_value(self, knot, invariant: str):
        from math import factorial

        from ..engines.floer.grid_store import knot_grid
        from ..engines.floer.tmodified import _MAX_STATES

        if invariant not in self.covered_invariants or not knot.pd_code:
            return None
        grid = knot_grid(knot.pd_code).grid
        if factorial(grid.n) > _MAX_STATES:
            return None
        return tau(grid)
