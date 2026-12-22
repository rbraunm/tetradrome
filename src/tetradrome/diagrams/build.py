# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

from __future__ import annotations

from ..backends import knotinfo_backend
from . import pd
from .braid_closure import pd_from_braid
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
