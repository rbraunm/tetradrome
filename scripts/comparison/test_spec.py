# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec  # noqa: E402

from tetradrome.invariants import supported  # noqa: E402


def test_benchmark_rows_cover_exactly_the_native_invariants():
    native_rows = [row.tetra[1] for row in spec.INVARIANTS if row.tetra is not None]
    assert len(native_rows) == len(set(native_rows))
    # Measured on the integral row and on Kauffman's, which give them.
    folded = {"reduced_khovanov_homology", "reduced_rational_khovanov_homology", "q_polynomial"}
    assert sorted(native_rows) == sorted(set(supported()) - folded)
