# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Graded cochain complexes over Q."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction


def _add_scaled(acc: dict[int, Fraction], scalar: Fraction, col: Mapping[int, Fraction]) -> None:
    """In-place acc += scalar * col over Q, dropping entries that cancel to zero."""
    for r, c in col.items():
        v = acc.get(r, Fraction(0)) + scalar * c
        if v == 0:
            acc.pop(r, None)
        else:
            acc[r] = v


class RationalComplex:
    """A finite cochain complex of Q vector spaces, graded by homological degree."""

    def __init__(
        self,
        dims: Mapping[int, int],
        maps: Mapping[int, Sequence[Mapping[int, object]]],
    ) -> None:
        clean_dims: dict[int, int] = {}
        for n, d in dims.items():
            d = int(d)
            if d < 0:
                raise ValueError(f"C^{n} has negative dimension {d}.")
            if d:
                clean_dims[n] = d
        self._dims: dict[int, int] = clean_dims

        clean_maps: dict[int, tuple[dict[int, Fraction], ...]] = {}
        for n, cols in maps.items():
            cols = list(cols)
            src, tgt = self.dim(n), self.dim(n + 1)
            if len(cols) != src:
                raise ValueError(
                    f"d^{n} has {len(cols)} columns but C^{n} has dimension {src}."
                )
            built: list[dict[int, Fraction]] = []
            for j, col in enumerate(cols):
                column: dict[int, Fraction] = {}
                for r, c in dict(col).items():
                    r, c = int(r), Fraction(c)
                    if c == 0:
                        continue
                    if not 0 <= r < tgt:
                        raise ValueError(
                            f"d^{n} column {j} references row {r}, but C^{n+1} has "
                            f"dimension {tgt}."
                        )
                    column[r] = c
                built.append(column)
            if any(built):
                clean_maps[n] = tuple(built)
        self._maps: dict[int, tuple[dict[int, Fraction], ...]] = clean_maps

    def dim(self, n: int) -> int:
        """Dimension of C^n (0 if the degree is absent)."""
        return self._dims.get(n, 0)

    def degrees(self) -> list[int]:
        """Homological degrees with a non-zero chain group, ascending."""
        return sorted(self._dims)

    def differential(self, n: int) -> tuple[dict[int, Fraction], ...]:
        """Columns of d^n as {row: coefficient}; ``dim(n)`` of them, empty where the map is zero."""
        if n in self._maps:
            return self._maps[n]
        return tuple({} for _ in range(self.dim(n)))

    def total_dim(self) -> int:
        return sum(self._dims.values())

    def verify_d_squared(self) -> None:
        """Check d^(n+1) . d^n = 0 over Q at every degree; raise on the first violation."""
        for n in self._dims:
            if n + 1 not in self._maps:
                continue
            dn1 = self._maps[n + 1]
            for j, col in enumerate(self.differential(n)):
                acc: dict[int, Fraction] = {}
                for r, c in col.items():
                    _add_scaled(acc, c, dn1[r])
                if acc:
                    raise RuntimeError(
                        f"d^2 != 0: (d^{n+1} . d^{n}) applied to basis element {j} of "
                        f"C^{n} is non-zero {dict(sorted(acc.items()))} in C^{n+2}."
                    )
