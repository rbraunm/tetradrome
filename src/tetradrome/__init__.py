# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Tetradrome: invariants of knots for smooth 4-dimensional topology."""
import importlib

from ._version import __version__
from . import invariants, knots

__all__ = ["invariants", "knots", "concordance", "bounds", "catalog", "validators", "traces",
           "export", "__version__"]

# The public surface names in SPEC.md are flat (traces.trace, concordance.slice_status,
# export.build). These modules live deeper or load the scheduler, so they are bound lazily: the
# name resolves on first access, and `import tetradrome` stays light.
_LAZY = {
    "concordance": "tetradrome.concordance",
    "bounds": "tetradrome.bounds",
    "catalog": "tetradrome.catalog",
    "validators": "tetradrome.validators",
    "traces": "tetradrome.fourmanifolds.traces",
    "export": "tetradrome.invariants.export",
}


def __getattr__(name):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return importlib.import_module(target)


def __dir__():
    return sorted(__all__)
