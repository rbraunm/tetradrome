# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

"""The F2 reducers and which of them this machine can run."""
from __future__ import annotations

from .gpu import usable_cupy
from .reduce_f2_jit import HAVE_NUMBA, f2_rank_jit
from .reduce_f2_packed import f2_rank_bitint, f2_rank_dense, f2_rank_words
from .reduce_reference import f2_rank

BACKENDS = ("reference", "bitint", "jit", "packed-cpu", "packed-gpu")


def _numpy():
    try:
        import numpy

        return numpy
    except ImportError:
        return None


def _cupy_if_gpu():
    """cupy iff a CUDA device is usable, via the shared detector in gpu.py."""
    return usable_cupy()


def available_f2_backends() -> list[tuple[str, bool, str]]:
    """Ordered ``(name, available, note)`` for every known backend."""
    np = _numpy()
    cp = _cupy_if_gpu()
    return [
        ("reference", True, "pure-Python set reducer (the floor)"),
        ("bitint", True, "pure-Python int bit-vectors"),
        ("jit", np is not None,
         ("numba-compiled packed reducer" if HAVE_NUMBA else
          "numpy packed reducer (uncompiled; pip install numba to accelerate)")
         if np is not None else "needs numpy (+ numba to accelerate)"),
        ("packed-cpu", np is not None,
         "numpy uint64 word arrays" if np is not None else "needs numpy"),
        ("packed-gpu", cp is not None,
         "cupy dense vectorized kernel on GPU" if cp is not None else "needs cupy + CUDA GPU"),
    ]


def rank_backend(name: str):
    """The ``(columns, nrows) -> rank`` callable for `name`; raises when it is unavailable."""
    if name == "reference":
        return lambda columns, nrows=0: f2_rank(columns)
    if name == "bitint":
        return lambda columns, nrows=0: f2_rank_bitint(columns)
    if name == "jit":
        if _numpy() is None:
            raise RuntimeError("jit backend needs numpy (pip install numpy; numba to accelerate).")
        return lambda columns, nrows=0: f2_rank_jit(columns, nrows)
    if name == "packed-cpu":
        np = _numpy()
        if np is None:
            raise RuntimeError("packed-cpu backend needs numpy (pip install numpy).")
        return lambda columns, nrows=0: f2_rank_words(columns, nrows, np)
    if name == "packed-gpu":
        cp = _cupy_if_gpu()
        if cp is None:
            raise RuntimeError("packed-gpu backend needs cupy and a CUDA GPU.")
        return lambda columns, nrows=0: f2_rank_dense(columns, nrows, cp)
    raise ValueError(f"unknown F2 backend {name!r}; choose from {BACKENDS}.")


def best_available_backend() -> str:
    """Fastest-capable backend present: packed-gpu > jit > bitint."""
    avail = {name: ok for name, ok, _ in available_f2_backends()}
    for name in ("packed-gpu", "jit", "bitint"):
        if avail.get(name) and (name != "jit" or HAVE_NUMBA):
            return name
    return "bitint"


def f2_homology(cx, backend: str = "bitint") -> dict[int, int]:
    """F2 homology of a GradedComplex via the chosen rank backend."""
    if backend == "auto":
        backend = best_available_backend()
    rank_fn = rank_backend(backend)
    ranks = {n: rank_fn(cx.differential(n), cx.dim(n + 1)) for n in cx.degrees()}
    result: dict[int, int] = {}
    for n in cx.degrees():
        h = cx.dim(n) - ranks.get(n, 0) - ranks.get(n - 1, 0)
        if h < 0:
            raise RuntimeError(
                f"negative Betti number at degree {n}: input is not a valid complex."
            )
        if h:
            result[n] = h
    return result
