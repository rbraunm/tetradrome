# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

from .diagrams import NormalizedDiagram, from_braid, from_name, from_pd
from .diagrams.braiding import braid_from_pd

__all__ = ["NormalizedDiagram", "braid_word", "from_braid", "from_name", "from_pd"]


def braid_word(knot: NormalizedDiagram) -> tuple[int, ...]:
    """A braid whose closure is the knot: the one it was given as, or one made from its diagram."""
    return knot.braid if knot.braid is not None else braid_from_pd(knot.pd_code)
