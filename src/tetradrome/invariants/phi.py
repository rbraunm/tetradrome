# SPDX-License-Identifier: Apache-2.0

"""The phi_j concordance homomorphisms (Dai-Hom-Stoffregen-Truong, arXiv:1902.03333).

phi_j counts, with sign, the length-j horizontal arrows of the standard representative of the knot
Floer complex over F[U,V]/(UV). Two closed forms are implemented: on a homologically thin knot
phi_1 = tau and phi_j = 0 otherwise (Proposition 1.4), and on an L-space knot phi_j is read from the
Alexander polynomial (Proposition 1.5). The general computation from the complex is separate.
"""
from __future__ import annotations

from .seifert import canonical_alexander


def phi_from_lspace_alexander(coefficients) -> dict:
    """phi_j of an L-space knot from its Alexander polynomial (DHST Proposition 1.5).

    ``coefficients`` is the canonical Alexander polynomial (ascending, constant term first). For an
    L-space knot it alternates +-1 at a decreasing exponent sequence ``b``; with
    ``c_i = b_{2i-2} - b_{2i-1}``, phi_j is the number of ``c_i`` equal to ``j``.
    """
    coefficients = canonical_alexander(coefficients)
    terms = [(exponent, value) for exponent, value in enumerate(coefficients) if value]
    exponents = [exponent for exponent, _ in terms]
    signs = [value for _, value in terms]
    # L-space: coefficients are +-1 and alternate in sign along the exponents.
    if any(abs(value) != 1 for value in signs) or any(
            a == b for a, b in zip(signs, signs[1:])):
        raise ValueError("not an L-space knot's Alexander polynomial (coefficients are not "
                         "alternating units).")
    descending = exponents[::-1]
    if len(descending) % 2 == 0:
        raise ValueError("an L-space knot's Alexander polynomial has an odd number of terms.")
    lengths = [descending[2 * i] - descending[2 * i + 1] for i in range(len(descending) // 2)]
    phi: dict = {}
    for length in lengths:
        phi[length] = phi.get(length, 0) + 1
    return phi


def phi_thin(tau: int) -> dict:
    """phi_j of a homologically thin knot (DHST Proposition 1.4): phi_1 = tau, else 0."""
    return {1: tau} if tau else {}


def phi(knot, validate: str = "strict") -> dict:
    """phi_j of a knot, as ``{j: phi_j}`` (zeros dropped), for L-space and thin knots.

    L-space knots use Proposition 1.5 (from the Alexander polynomial); homologically thin knots use
    Proposition 1.4 (phi_1 = tau). A general knot needs the standard-complex reduction, not built.
    """
    from . import compute
    from ..errors import TetradromeError

    floer = compute(knot, "knot_floer_homology", validate=validate).value
    thin = len({maslov - alexander for maslov, alexander in floer}) == 1
    tau = compute(knot, "ozsvath_szabo_tau", validate=validate).value
    l_space = compute(knot, "l_space_knot", validate=validate).value
    if l_space:
        alexander = compute(knot, "alexander_polynomial", validate=validate).value
        try:
            return phi_from_lspace_alexander(alexander)
        except ValueError:
            # The mirror of an L-space knot is an L-space knot with the reversed staircase.
            mirror = phi_from_lspace_alexander(alexander[::-1])
            return mirror
    if thin:
        return phi_thin(tau)
    raise TetradromeError(
        "phi_j for this knot needs the standard-complex reduction of the knot Floer complex, "
        "which is not built; only L-space and homologically thin knots are handled.")
