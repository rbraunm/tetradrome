# SPDX-License-Identifier: Apache-2.0

"""DHST standard complexes and the phi_j concordance homomorphisms (arXiv:1902.03333).

Every knot Floer complex over F2[U, V]/(UV) is locally equivalent to a unique standard complex
C(a_1, ..., a_n) (Theorem 1.3). phi_j is the signed count of its length-j horizontal arrows
(Definition 7.1). This module builds a standard complex from its sequence and reads phi_j off it;
finding the sequence of a given complex is done by local maps in this package.
"""
from __future__ import annotations

from .knot_complex import KnotComplex


def build_standard(sequence) -> KnotComplex:
    """The standard complex C(a_1, ..., a_n) of a sequence of nonzero integers (Definition 4.3).

    For ``i`` odd the generators x_{i-1}, x_i are joined by a U^|a_i| arrow, for ``i`` even by a
    V^|a_i| arrow; ``a_i > 0`` points x_i -> x_{i-1} and ``a_i < 0`` points x_{i-1} -> x_i. Gradings
    propagate from x_0 = (0, 0) by the knot-complex arrow rule.
    """
    gradings: list = [None] * (len(sequence) + 1)
    gradings[0] = (0, 0)
    arrows = []
    for i, a in enumerate(sequence, start=1):
        if a == 0:
            raise ValueError("a standard complex sequence has only nonzero entries.")
        length = abs(a)
        u, v = (length, 0) if i % 2 else (0, length)
        source, target = (i, i - 1) if a > 0 else (i - 1, i)
        if gradings[source] is not None:
            maslov, alexander = gradings[source]
            gradings[target] = (maslov - 1 + 2 * u, alexander + u - v)
        else:
            maslov, alexander = gradings[target]
            gradings[source] = (maslov + 1 - 2 * u, alexander - u + v)
        arrows.append((source, target, u, v))
    return KnotComplex(tuple(gradings), tuple(arrows))


def phi_from_sequence(sequence) -> dict:
    """phi_j of a standard complex (Definition 7.1): the signed count of length-j U (odd) arrows."""
    phi: dict = {}
    for i, a in enumerate(sequence, start=1):
        if i % 2:
            phi[abs(a)] = phi.get(abs(a), 0) + (1 if a > 0 else -1)
    return {length: count for length, count in phi.items() if count}
