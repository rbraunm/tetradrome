# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The one representation of a knot that everything downstream consumes."""
from __future__ import annotations

from dataclasses import dataclass

PDCode = tuple[tuple[int, int, int, int], ...]


@dataclass(frozen=True)
class NormalizedDiagram:
    """A knot's PD code, the braid it was given as if it was, and how it was obtained."""

    pd_code: PDCode
    source_notation: str  # how it entered: "name", "pd", "braid_word"
    identity: str | None = None
    braid: tuple[int, ...] | None = None

    @property
    def crossing_number(self) -> int:
        """Number of crossings in the PD diagram."""
        return len(self.pd_code)
