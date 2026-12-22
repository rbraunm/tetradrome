# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""What is measured about the handlers, and whether a GPU job runs warm or fresh."""
from __future__ import annotations

import enum

from .job import Placement


class Execution(enum.Enum):
    """How a GPU job runs: in the warm held-context worker, or in a fresh process."""
    WARM = "warm"
    FRESH = "fresh"


def _device(placement) -> str:
    """Which code does the work."""
    return "gpu" if placement is Placement.GPU else "cpu"


class Calibration:
    """What is known about the handlers: benchmark figures, and an EWMA for anything unmeasured."""

    def __init__(self, alpha: float = 0.3):
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = alpha
        self._rate: dict = {}        # (kind, device) -> seconds per cost unit
        self._flat: dict = {}        # (kind, device) -> seconds a job takes whatever its cost
        self._exponent: dict = {}    # (kind, device) -> cost exponent, 1 where time is linear
        self._overhead: dict = {}    # placement -> dispatch seconds
        self._handover: dict = {}    # placement -> the scheduler's own seconds per job handed over
        self._sibling: dict = {}     # kind -> time per unit sharing a core, over time alone
        self._fixed: set = set()     # (table name, key) of benchmark figures

    def _blend(self, name: str, table: dict, key, observed: float) -> None:
        if (name, key) in self._fixed:
            return
        previous = table.get(key)
        table[key] = (observed if previous is None
                      else self.alpha * observed + (1.0 - self.alpha) * previous)

    def fix(self, figures: dict) -> None:
        """Set the benchmark's ``rates``, ``overheads`` and ``sibling`` factors as final."""
        for entry in figures["sibling"]:
            self._sibling[entry["kind"]] = float(entry["factor"])
        for entry in figures["rates"]:
            key = (entry["kind"], entry["device"])
            self._rate[key] = float(entry["seconds_per_unit"])
            self._flat[key] = float(entry["seconds_fixed"])
            self._exponent[key] = float(entry.get("seconds_exponent", 1.0))
            self._fixed.add(("rate", key))
        for entry in figures["overheads"]:
            placement = Placement[entry["placement"]]
            self._overhead[placement] = float(entry["seconds"])
            self._handover[placement] = float(entry["scheduler_seconds"])
            self._fixed.add(("overhead", placement))

    def rate(self, placement, kind: str = ""):
        """Seconds per cost unit for a kind on a device, or None if unmeasured."""
        return self._rate.get((kind, _device(placement)))

    def predicted_time(self, cost: float, placement, kind: str = ""):
        """Seconds a job should take, or None if its kind has no rate there."""
        rate = self.rate(placement, kind)
        if rate is None:
            return None
        key = (kind, _device(placement))
        return self._flat.get(key, 0.0) + rate * cost ** self._exponent.get(key, 1.0)

    def observe(self, cost: float, placement, seconds: float, kind: str = "") -> None:
        """Fold a completed job's measured run time into the rate for its kind and device."""
        if cost <= 0:
            return
        self._blend("rate", self._rate, (kind, _device(placement)), seconds / cost)

    def shares(self, kind: str) -> bool:
        """Whether two jobs of a kind on one core do more than one alone."""
        factor = self._sibling.get(kind)
        return factor is not None and factor < 2.0

    def overhead(self, placement):
        """Dispatch seconds of a placement; 0.0 inline, None while unmeasured."""
        if placement is Placement.INLINE:
            return 0.0
        return self._overhead.get(placement)

    def handover(self, placement):
        """The scheduler's own seconds to hand over a job; the whole dispatch if unmeasured."""
        if placement is Placement.INLINE:
            return 0.0
        return self._handover.get(placement, self._overhead.get(placement))

    def observe_overhead(self, placement, seconds: float) -> None:
        """Fold one job's measured dispatch-and-reap time into the placement's overhead."""
        self._blend("overhead", self._overhead, placement, seconds)


def route_execution(predicted_vram: int, vram_budget: int, predicted_time,
                    context_overhead: float, *,
                    vram_fraction: float = 0.5, time_multiple: float = 10.0) -> Execution:
    """Decide whether a GPU job runs fresh or in the warm worker."""
    if vram_budget <= 0:
        raise ValueError(f"vram_budget must be positive, got {vram_budget}")
    if predicted_vram >= vram_fraction * vram_budget:
        return Execution.FRESH
    if predicted_time is not None and predicted_time >= time_multiple * context_overhead:
        return Execution.FRESH
    return Execution.WARM
