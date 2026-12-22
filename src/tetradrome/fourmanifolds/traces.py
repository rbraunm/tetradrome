# SPDX-License-Identifier: Apache-2.0

"""The trace of a knot: B^4 with one 2-handle along the knot.

X_n(K) is B^4 with a 2-handle attached along K at framing n. Its intersection form is (n), its
boundary is n-surgery on K, and nu and |epsilon| depend only on it (Hayden-Piccirillo and others,
arXiv:2608.09734), while s does not: two knots with the same trace can have different s, which is
Piccirillo's proof that the Conway knot is not slice.
"""
from __future__ import annotations

from dataclasses import dataclass

from .. import invariants
from ..diagrams import NormalizedDiagram
from ..errors import TetradromeError
from .forms import IntegralForm

_INVARIANTS = ("nu", "epsilon", "ozsvath_szabo_tau")


@dataclass(frozen=True)
class KnotTrace:
    knot: NormalizedDiagram
    framing: int

    @property
    def intersection_form(self) -> IntegralForm:
        return IntegralForm([[self.framing]])

    @property
    def boundary(self) -> str:
        return f"{self.framing}-surgery on {self.knot.shown_as}"

    @property
    def handles(self) -> str:
        return (f"one 0-handle and one 2-handle along {self.knot.shown_as} at framing "
                f"{self.framing}")


def trace_invariants(trace: KnotTrace, validate: str = "strict") -> dict:
    """The invariants of the knot that its trace alone fixes: nu, |epsilon|, and the 0-trace's tau.

    tau is a trace invariant only at framing 0, where it is the Heegaard Floer d-invariant of the
    boundary; nu and |epsilon| are trace invariants at every framing.
    """
    results = invariants.compute_all(trace.knot, _INVARIANTS, validate=validate)
    values = {name: result.value for name, result in results.items()}
    found = {"nu": values["nu"], "abs_epsilon": abs(values["epsilon"])}
    if trace.framing == 0:
        found["tau"] = values["ozsvath_szabo_tau"]
    return found


def share_a_trace(one: KnotTrace, other: KnotTrace, validate: str = "strict") -> None:
    """Raise unless two traces agree on every invariant a shared trace forces them to share."""
    if one.framing != other.framing:
        raise TetradromeError(f"traces of different framings ({one.framing}, {other.framing}) are "
                              f"not comparable.")
    mine, theirs = (trace_invariants(trace, validate) for trace in (one, other))
    if mine != theirs:
        raise TetradromeError(
            f"{one.knot.shown_as} and {other.knot.shown_as} cannot share a {one.framing}-trace: "
            f"their trace invariants differ, {mine} against {theirs}.")


def trace(knot: NormalizedDiagram, framing: int = 0) -> KnotTrace:
    """The trace X_framing(knot): B^4 with one framing-framed 2-handle along the knot."""
    return KnotTrace(knot, framing)


def same_trace(one: NormalizedDiagram, other: NormalizedDiagram, framing: int = 0,
               validate: str = "strict") -> bool:
    """Whether two knots agree on every invariant a shared ``framing``-trace forces them to share.

    True does not prove the traces are diffeomorphic; a difference proves they are not."""
    mine, theirs = (trace_invariants(KnotTrace(knot, framing), validate) for knot in (one, other))
    return mine == theirs
