# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""Graded cochain complexes over F2, their maps stored by column in CSC form."""
from __future__ import annotations

from array import array
from collections.abc import Iterable, Mapping, Sequence

_INDEX_TYPECODE = "i"      # 4-byte signed int: row indices and column offsets


def _clean_dims(dims: Mapping[int, int]) -> dict[int, int]:
    clean: dict[int, int] = {}
    for n, d in dims.items():
        d = int(d)
        if d < 0:
            raise ValueError(f"C^{n} has negative dimension {d}.")
        if d:
            clean[n] = d
    return clean


class GradedComplex:
    """A finite cochain complex of F2 vector spaces, graded by homological degree."""

    def __init__(
        self,
        dims: Mapping[int, int],
        maps: Mapping[int, Sequence[Iterable[int]]],
    ) -> None:
        self._dims = _clean_dims(dims)
        self._indices: dict[int, array] = {}
        self._indptr: dict[int, array] = {}
        for n, cols in maps.items():
            cols = list(cols)
            src, tgt = self.dim(n), self.dim(n + 1)
            if len(cols) != src:
                raise ValueError(
                    f"d^{n} has {len(cols)} columns but C^{n} has dimension {src}."
                )
            indices = array(_INDEX_TYPECODE)
            indptr = array(_INDEX_TYPECODE, [0])
            for j, col in enumerate(cols):
                rows: set[int] = set()
                for r in col:
                    r = int(r)
                    if not 0 <= r < tgt:
                        raise ValueError(
                            f"d^{n} column {j} references row {r}, but C^{n+1} has "
                            f"dimension {tgt}."
                        )
                    rows.add(r)
                indices.extend(sorted(rows))
                indptr.append(len(indices))
            if len(indices):
                self._indices[n] = indices
                self._indptr[n] = indptr

    @classmethod
    def from_csc(
        cls,
        dims: Mapping[int, int],
        csc: Mapping[int, tuple[Iterable[int], Iterable[int]]],
    ) -> "GradedComplex":
        """Build from per-degree CSC buffers ``{n: (indices, indptr)}``."""
        self = cls.__new__(cls)
        self._dims = _clean_dims(dims)
        self._indices = {}
        self._indptr = {}
        for n, (indices, indptr) in csc.items():
            indices = indices if isinstance(indices, array) else array(_INDEX_TYPECODE, indices)
            indptr = indptr if isinstance(indptr, array) else array(_INDEX_TYPECODE, indptr)
            src, tgt = self.dim(n), self.dim(n + 1)
            if len(indptr) != src + 1:
                raise ValueError(
                    f"d^{n}: indptr length {len(indptr)} != dim(C^{n}) + 1 = {src + 1}."
                )
            if indptr[0] != 0 or indptr[-1] != len(indices):
                raise ValueError(
                    f"d^{n}: indptr ends [{indptr[0]}, {indptr[-1]}] inconsistent with "
                    f"{len(indices)} stored entries."
                )
            for j in range(src):
                if indptr[j + 1] < indptr[j]:
                    raise ValueError(f"d^{n}: indptr decreases at column {j}.")
            if tgt == 0 and len(indices):
                raise ValueError(f"d^{n} has entries but C^{n+1} has dimension 0.")
            if len(indices):
                self._indices[n] = indices
                self._indptr[n] = indptr
        return self

    def dim(self, n: int) -> int:
        """Dimension of C^n (0 if the degree is absent)."""
        return self._dims.get(n, 0)

    def degrees(self) -> list[int]:
        """Homological degrees with a non-zero chain group, ascending."""
        return sorted(self._dims)

    def differential(self, n: int) -> tuple[array, array]:
        """d^n as ``(indices, indptr)``: column j is ``indices[indptr[j]:indptr[j+1]]``."""
        if n in self._indices:
            return self._indices[n], self._indptr[n]
        return array(_INDEX_TYPECODE), array(_INDEX_TYPECODE, [0]) * (self.dim(n) + 1)

    def nnz(self, n: int) -> int:
        return len(self._indices[n]) if n in self._indices else 0

    def total_dim(self) -> int:
        return sum(self._dims.values())

    def verify_d_squared(self) -> None:
        """Check d^(n+1) . d^n = 0 over F2 at every degree; raise on the first violation."""
        for n in self._dims:
            if n not in self._indices or n + 1 not in self._indices:
                continue
            idx0, ptr0 = self._indices[n], self._indptr[n]
            idx1, ptr1 = self._indices[n + 1], self._indptr[n + 1]
            for j in range(len(ptr0) - 1):
                acc: set[int] = set()
                for r in idx0[ptr0[j]:ptr0[j + 1]]:
                    acc.symmetric_difference_update(idx1[ptr1[r]:ptr1[r + 1]])
                if acc:
                    raise RuntimeError(
                        f"d^2 != 0: (d^{n+1} . d^{n}) applied to basis element {j} of "
                        f"C^{n} is non-zero {sorted(acc)} in C^{n+2}."
                    )
