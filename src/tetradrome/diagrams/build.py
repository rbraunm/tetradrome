# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

from __future__ import annotations

from ..backends import knotinfo_backend
from . import pd
from .braid_closure import pd_from_braid
from .codes import pd_from_dt, pd_from_gauss
from .model import NormalizedDiagram


def from_name(name: str) -> NormalizedDiagram:
    """Normalize a tabulated knot given by name (e.g. 'K11n34', '4_1')."""
    identity = knotinfo_backend.normalize_name(name)
    pd_code = pd.normalize(knotinfo_backend.pd_notation(identity))
    return NormalizedDiagram(pd_code=pd_code, source_notation="name", identity=identity)


def from_pd(pd_code, identity: str | None = None) -> NormalizedDiagram:
    """Normalize a knot given by raw PD code."""
    return NormalizedDiagram(
        pd_code=pd.normalize(pd_code), source_notation="pd", identity=identity
    )


def from_gauss(code, signs=None, first_positive: bool | None = None,
               identity: str | None = None) -> NormalizedDiagram:
    """Normalize a knot given by a Gauss code, +k over crossing k and -k under it.

    ``signs`` is ``{k: 1 or -1}``. Without it the code fits a knot and its mirror image alike, and
    ``first_positive`` says which is meant.
    """
    return NormalizedDiagram(pd_code=pd_from_gauss(code, signs, first_positive),
                             source_notation="gauss", identity=identity)


def from_dt(code, first_positive: bool, identity: str | None = None) -> NormalizedDiagram:
    """Normalize a knot given by a Dowker-Thistlethwaite code, as KnotInfo and SnapPy write it.

    The code fits a knot and its mirror image alike; ``first_positive`` says which is meant, by the
    sign of the crossing labelled 1.
    """
    return NormalizedDiagram(pd_code=pd_from_dt(code, first_positive), source_notation="dt",
                             identity=identity)


def from_braid(braid, identity: str | None = None) -> NormalizedDiagram:
    """Normalize a knot given by a braid word (e.g. [1, 1, 1] for the trefoil)."""
    word = tuple(int(generator) for generator in braid)
    canonical = (
        knotinfo_backend.normalize_name(identity) if identity is not None else None
    )
    return NormalizedDiagram(
        pd_code=pd_from_braid(word),
        source_notation="braid_word",
        identity=canonical,
        braid=word,
    )
