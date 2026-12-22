# SPDX-License-Identifier: Apache-2.0

"""Binds the compiled kernels, so that forked workers inherit them."""
from __future__ import annotations

from .differential_jit import (
    HAVE_NUMBA,
    HAVE_NUMPY,
    differential_block,
    target_ranks_block,
    unrank_block,
)
from .gradings_jit import maslov_alexander_block
from ...algebra.reduce_f2_sparse import HAVE_SPARSE, f2_kernel_escape_sparse, f2_rank_sparse

if HAVE_NUMPY and HAVE_NUMBA:
    _states = unrank_block(0, 2, 2)
    _o_markers, _x_markers = (0, 1), (1, 0)
    maslov_alexander_block(_states, _o_markers, _x_markers)
    _pairs, _counts = differential_block(_states, _o_markers, _x_markers)
    target_ranks_block(_states, _pairs, _counts)

if HAVE_SPARSE:
    from array import array

    _one_column = (array("i", [0]), array("i", [0, 1]))
    f2_rank_sparse(_one_column)
    f2_kernel_escape_sparse(_one_column, [0], _one_column)
