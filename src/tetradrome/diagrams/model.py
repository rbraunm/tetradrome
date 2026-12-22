# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The one representation of a knot that everything downstream consumes."""
from __future__ import annotations

from dataclasses import dataclass

PDCode = tuple[tuple[int, int, int, int], ...]


@dataclass(frozen=True)
class NormalizedDiagram:
    """A PD code, a braid word, or both, and how it was obtained."""

    pd_code: PDCode
    source_notation: str  # how it entered: "name", "pd", "braid_word"
    identity: str | None = None
    braid: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not self.pd_code and self.braid is None:
            raise ValueError("A diagram needs at least a PD code or a braid word.")

    @property
    def crossing_number(self) -> int:
        """Number of crossings in the PD diagram."""
        if not self.pd_code:
            raise ValueError(
                "crossing_number needs a PD diagram; this knot is braid-presented."
            )
        return len(self.pd_code)
