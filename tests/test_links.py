# SPDX-License-Identifier: Apache-2.0

import itertools
import re

import pytest

import database_knotinfo
from tetradrome import knots
from tetradrome.diagrams import links, pd
from tetradrome.diagrams.oriented import OrientedDiagram


def _proper_links():
    rows = [r for r in database_knotinfo.link_list(proper_links=True)
            if isinstance(r, dict) and r.get("pd_notation_vector") and r.get("name") != "Name"]
    return rows


def _pd(vector: str):
    numbers = [int(x) for x in re.findall(r"-?\d+", vector)]
    return pd.normalize(tuple(tuple(numbers[i:i + 4]) for i in range(0, len(numbers), 4)))


def _linkinfo_matrix(text: str):
    return [[int(x) for x in re.findall(r"-?\d+", row)]
            for row in re.findall(r"\{([^{}]*)\}", text)]


def _off_diagonal(matrix):
    return sorted(abs(matrix[i][j]) for i in range(len(matrix)) for j in range(i + 1, len(matrix)))


ROWS = _proper_links()
SAMPLE = ROWS[::90]


@pytest.mark.parametrize("row", SAMPLE, ids=[r["name"] for r in SAMPLE])
def test_components_and_absolute_linking_numbers_match_linkinfo(row):
    diagram = _pd(row["pd_notation_vector"])
    assert links.component_count(diagram) == int(row["components"])
    assert _off_diagonal(links.linking_matrix(diagram)) == _off_diagonal(
        _linkinfo_matrix(row["linking_matrix"]))


def test_the_whole_table_agrees_on_components_and_absolute_linking():
    """A full sweep: component count and linking-number magnitudes, which do not need orientation."""
    checked = 0
    for row in ROWS:
        try:
            diagram = _pd(row["pd_notation_vector"])
        except ValueError:
            continue
        checked += 1
        assert links.component_count(diagram) == int(row["components"])
        assert _off_diagonal(links.linking_matrix(diagram)) == _off_diagonal(
            _linkinfo_matrix(row["linking_matrix"]))
    assert checked > 4000


def test_the_hopf_links_have_linking_number_plus_or_minus_one():
    positive = _pd("{{4,2,3,1},{2,4,1,3}}")
    negative = _pd("{{4,1,3,2},{2,3,1,4}}")
    assert links.component_count(positive) == 2
    assert abs(links.linking_numbers(positive)[(0, 1)]) == 1
    # The two orientations/mirrors differ in sign.
    assert links.linking_numbers(positive)[(0, 1)] == -links.linking_numbers(negative)[(0, 1)]


def test_a_split_union_has_linking_number_zero():
    # Two unknots sharing no crossing: a disjoint 2-crossing diagram of two separate kinks.
    diagram = pd.normalize(((1, 2, 2, 1), (3, 4, 4, 3)))
    assert links.component_count(diagram) == 2
    assert links.linking_numbers(diagram) == {}
    assert links.linking_matrix(diagram) == [[0, 0], [0, 0]]


def test_on_a_knot_the_link_signs_are_the_oriented_diagram_s():
    for name in ("3_1", "8_19", "10_124"):
        diagram = knots.from_name(name).pd_code
        assert links.crossing_signs(diagram) == OrientedDiagram.from_pd(diagram).signs
        assert knots.components(knots.from_name(name)) == 1
        assert knots.linking_numbers(knots.from_name(name)) == {}


def test_knots_surface_reaches_the_link_functions():
    # L5a1{0}, a two-component link from LinkInfo.
    row = next(r for r in ROWS if r["name"] == "L5a1{0}")
    link = knots.from_pd(_pd(row["pd_notation_vector"]))
    assert knots.components(link) == 2
    matrix = knots.linking_matrix(link)
    assert _off_diagonal(matrix) == _off_diagonal(_linkinfo_matrix(row["linking_matrix"]))


def test_from_link_matches_from_pd_on_knots():
    """The link orientation reproduces the knot engine's Seifert circles and faces on knots."""
    from tetradrome.diagrams.oriented import OrientedDiagram

    def circle_partition(od):
        groups = {}
        for arc, representative in od.circle.items():
            groups.setdefault(representative, set()).add(arc)
        return frozenset(frozenset(members) for members in groups.values())

    for name in ("3_1", "4_1", "5_2", "8_19", "10_124", "11n_34"):
        diagram = knots.from_name(name).pd_code
        by_pd = OrientedDiagram.from_pd(diagram)
        by_link = OrientedDiagram.from_link(diagram)
        assert by_link.signs == by_pd.signs
        assert by_link.writhe == by_pd.writhe
        assert by_link.seifert_circles == by_pd.seifert_circles
        assert circle_partition(by_link) == circle_partition(by_pd)
        assert frozenset(frozenset(f) for f in by_link.faces) == frozenset(
            frozenset(f) for f in by_pd.faces)


@pytest.mark.parametrize("row", SAMPLE, ids=[r["name"] for r in SAMPLE])
def test_the_seifert_surface_of_a_link_has_nonnegative_genus(row):
    from tetradrome.diagrams.oriented import OrientedDiagram

    diagram = _pd(row["pd_notation_vector"])
    oriented = OrientedDiagram.from_link(diagram)
    # The connected Seifert surface: 2 genus = crossings - circles + components; even and >= 0.
    doubled = len(diagram) - oriented.seifert_circles + links.component_count(diagram)
    assert doubled >= 0 and doubled % 2 == 0
    assert len(oriented.faces) == len(diagram) + 2


def test_khovanov_homology_of_the_hopf_link_is_computed_through_the_cube():
    from tetradrome.invariants import compute
    hopf = knots.link_from_braid([1, 1])
    khovanov = compute(hopf, "khovanov_homology", validate="off")
    # the positive Hopf link's unreduced Khovanov homology: four generators, one per bidegree
    assert khovanov.value == {(0, 0): 1, (0, 2): 1, (2, 4): 1, (2, 6): 1}
    assert khovanov.provenance.engine_choice == "automatic"   # auto routed the link to the cube
    rational = compute(hopf, "rational_khovanov_homology", validate="off")
    assert sum(rational.value.values()) == 4


def test_the_jones_polynomial_of_the_hopf_link_has_half_integer_powers():
    from fractions import Fraction
    from tetradrome.invariants import compute
    hopf = knots.link_from_braid([1, 1])
    jones = compute(hopf, "jones_polynomial", validate="off")
    # the positive Hopf link: V = -t^(1/2) - t^(5/2), lowest power a half-integer
    assert jones.value == (Fraction(1, 2), (-1, 0, -1))
    assert jones.provenance.engine_choice == "automatic"   # auto routed the link to the cube


def test_a_knot_only_invariant_refuses_a_link():
    from tetradrome.errors import TetradromeError
    from tetradrome.invariants import compute
    hopf = knots.link_from_braid([1, 1])
    # the Rasmussen s and tau are knot invariants; each refuses a link rather than return a
    # meaningless value.
    for invariant in ("rasmussen_s", "ozsvath_szabo_tau"):
        with pytest.raises(TetradromeError):
            compute(hopf, invariant, validate="off")


@pytest.mark.parametrize("invariant", ["alexander_polynomial", "conway_polynomial",
                                       "arf_invariant", "signature_function"])
def test_a_knot_only_seifert_form_invariant_refuses_a_link_clearly(invariant):
    # The Seifert-form engine builds the knot Seifert matrix from the one-component labelling and
    # reduces V - V^T as unimodular; neither holds for a link, so it would otherwise crash deep in
    # the diagram code. Compute refuses with a clear message instead. The determinant and signature,
    # which link_form reads from the full symmetrized form, are the exceptions -- compute gives them.
    from tetradrome.errors import TetradromeError
    from tetradrome.invariants import compute
    hopf = knots.link_from_braid([1, 1])
    with pytest.raises(TetradromeError, match="link"):
        compute(hopf, invariant, validate="off")


def test_a_links_determinant_and_signature_compute_through_link_form():
    from tetradrome.invariants import compute
    hopf = knots.link_from_braid([-1, -1])
    determinant = compute(hopf, "determinant", validate="strict")
    assert determinant.value == 2
    # The determinant does not depend on orientation, so an oracle that computes a link's (Sage)
    # validates it; where none is wired it is returned marked. Either way it is never refused.
    marked = any(v.oracle == "(no external oracle)" for v in determinant.validation.validators)
    assert determinant.validation.is_validated or marked
    # The signature depends on orientation, but reversing components moves it only by +-2 times a
    # cut linking number, so an oracle that computes a link's (Sage) validates it through that
    # correction; where none is wired it is returned marked. Either way it is never refused.
    signature = compute(hopf, "signature", validate="strict")
    assert signature.value == 1
    marked_signature = any(v.oracle == "(no external oracle)" for v in signature.validation.validators)
    assert signature.validation.is_validated or marked_signature


_DETERMINANT_SAMPLE = [r for r in ROWS[::250] if r.get("determinant") not in (None, "")]


@pytest.mark.parametrize("row", _DETERMINANT_SAMPLE, ids=[r["name"] for r in _DETERMINANT_SAMPLE])
def test_a_links_determinant_matches_linkinfo_through_compute(row):
    # The determinant does not depend on orientation, so the value Vogel's braid of the diagram
    # gives, through link_form, equals the tabulated one exactly.
    from tetradrome.invariants import compute
    link = knots.from_pd(_pd(row["pd_notation_vector"]))
    assert compute(link, "determinant", validate="off").value == int(row["determinant"])


@pytest.mark.parametrize("name", ["khoca", "javakh", "khoho"])
def test_convention_mismatched_oracles_decline_link_khovanov(name):
    # these oracles orient a link's Khovanov homology unlike the native convention, so they return
    # None for a link rather than a shifted value that would raise a false strict-mode disagreement
    from tetradrome.backends import registry
    validator = registry.validator_named(name)
    if not validator.is_available():
        pytest.skip(f"{name} is not installed on this host")
    hopf = knots.link_from_braid([1, 1])
    assert validator.known_value(hopf, "khovanov_homology") is None


@pytest.mark.parametrize("invariant", ["homfly_polynomial", "determinant"])
def test_regina_declines_a_link_for_its_knot_only_invariants(invariant):
    # Regina's HOMFLY of a link is for its own orientation, and it computes the Alexander polynomial
    # -- the determinant's source -- only for one component, so it declines both for a link rather
    # than raise a false disagreement or crash on the precondition. (Its Jones it does give: the
    # registry compares a link's up to the power of t orientation fixes -- the next test.)
    from tetradrome.backends import registry
    validator = registry.validator_named("regina")
    if not validator.is_available():
        pytest.skip("regina is not installed on this host")
    hopf = knots.link_from_braid([1, 1])
    assert validator.known_value(hopf, invariant) is None


def test_regina_gives_a_links_jones_polynomial_with_its_own_orientation():
    # Regina computes a link's Jones (with half-integer powers); it is the native coefficients up to
    # the power of t the orientation fixes, which the registry comparison allows.
    from tetradrome.backends import registry
    from tetradrome.invariants import compute
    validator = registry.validator_named("regina")
    if not validator.is_available():
        pytest.skip("regina is not installed on this host")
    hopf = knots.link_from_braid([1, 1])
    regina_jones = validator.known_value(hopf, "jones_polynomial")
    native_jones = compute(hopf, "jones_polynomial", validate="off").value
    assert regina_jones is not None
    assert tuple(regina_jones[1]) == tuple(native_jones[1])   # same coefficients, up to the power


def test_regina_still_validates_a_knot_jones_polynomial():
    # The link decline must not touch the knot path: Regina agrees with the native trefoil Jones.
    from tetradrome.backends import registry
    from tetradrome.invariants import compute
    validator = registry.validator_named("regina")
    if not validator.is_available():
        pytest.skip("regina is not installed on this host")
    trefoil = knots.from_name("3_1")
    assert validator.known_value(trefoil, "jones_polynomial") == compute(
        trefoil, "jones_polynomial", validate="off").value


def test_the_link_comparison_only_accepts_linking_permitted_shifts():
    # The Hopf link has linking number +-1, so a reversal can only shift its Jones by t^(-3*(+-1)).
    from fractions import Fraction
    from tetradrome.backends import registry
    hopf = knots.link_from_braid([1, 1])
    coefficients = (-1, 0, -1)
    # Same coefficients, shifted by a power a reversal permits (3 = 3*1): accepted.
    assert registry.values_agree(hopf, "jones_polynomial",
                                 (Fraction(1, 2), coefficients), (Fraction(7, 2), coefficients))
    # Same coefficients, shifted by a power no reversal gives (1 is not 3 times a cut): rejected.
    assert not registry.values_agree(hopf, "jones_polynomial",
                                     (Fraction(1, 2), coefficients), (Fraction(3, 2), coefficients))
    # Different coefficients are never excused by orientation.
    assert not registry.values_agree(hopf, "jones_polynomial",
                                     (Fraction(1, 2), coefficients), (Fraction(1, 2), (-1, 0, -2)))
    # Khovanov: the (-2s, -6s) ratio must hold; (-4, -12) is s=2 (absent for the Hopf) -- but a
    # non-ratio shift like (-2, -2) is rejected outright.
    native = {(0, 0): 1, (2, 4): 1}
    assert not registry.values_agree(hopf, "integral_khovanov_homology",
                                     native, {(-2, -2): 1, (0, 2): 1})


def test_a_links_jones_and_khovanov_validate_up_to_orientation():
    from tetradrome.invariants import compute
    # L4a1{0}: the native diagram orients it opposite to the oracles, so its Jones and Khovanov
    # homology differ from theirs by the power of t and the grading shift that orientation fixes.
    # The registry compares a link up to exactly that freedom, so strict validates rather than
    # raising a false disagreement; the returned values are the native diagram's own, unchanged.
    row = next(r for r in ROWS if r["name"] == "L4a1{0}")
    link = knots.from_pd(_pd(row["pd_notation_vector"]))
    jones = compute(link, "jones_polynomial", validate="strict")
    assert jones.validation.is_validated
    khovanov = compute(link, "integral_khovanov_homology", validate="strict")
    assert khovanov.validation.is_validated


@pytest.mark.parametrize("name", ["ykh", "knotjob", "sage"])
def test_matching_oracles_validate_link_khovanov(name):
    # these agree with the native link Khovanov convention, so they validate a link
    from tetradrome.backends import registry
    from tetradrome.invariants import compute
    validator = registry.validator_named(name)
    if not validator.is_available():
        pytest.skip(f"{name} is not installed on this host")
    hopf = knots.link_from_braid([1, 1])
    native = compute(hopf, "khovanov_homology", validate="off").value
    assert validator.known_value(hopf, "khovanov_homology") == native


def test_integral_khovanov_of_a_link_computes_through_the_cube():
    from tetradrome.invariants import compute
    hopf = knots.link_from_braid([1, 1])
    result = compute(hopf, "integral_khovanov_homology", validate="off")
    # free rank one in each of the Hopf link's four Khovanov bidegrees, no torsion
    assert result.value == {(0, 0): (1, ()), (0, 2): (1, ()), (2, 4): (1, ()), (2, 6): (1, ())}
    assert result.provenance.engine_choice == "automatic"   # auto routed the link to the cube


@pytest.mark.parametrize("name", ["3_1", "4_1", "8_19", "6_2"])
def test_integral_khovanov_cube_agrees_with_the_scan_engine_on_knots(name):
    # the cube is an acceleration tier of the scan engine; it must reproduce it exactly, torsion and
    # all (8_19 and 6_2 carry 2-torsion)
    from tetradrome.invariants import compute
    knot = knots.from_name(name)
    scan = compute(knot, "integral_khovanov_homology", validate="off", engine="scan").value
    cube = compute(knot, "integral_khovanov_homology", validate="off", engine="cube").value
    assert scan == cube


@pytest.mark.parametrize("name", ["3_1", "4_1", "8_19", "6_2"])
@pytest.mark.parametrize("family", ["reduced_khovanov_homology", "reduced_rational_khovanov_homology",
                                    "reduced_integral_khovanov_homology"])
def test_reduced_khovanov_cube_agrees_with_the_scan_engine_on_knots(name, family):
    from tetradrome.invariants import compute
    knot = knots.from_name(name)
    scan = compute(knot, family, validate="off", engine="scan").value
    cube = compute(knot, family, validate="off", engine="cube").value
    assert scan == cube


def test_reduced_khovanov_of_a_link_computes_through_the_cube():
    from tetradrome.invariants import compute
    hopf = knots.link_from_braid([1, 1])
    for family in ("reduced_khovanov_homology", "reduced_rational_khovanov_homology"):
        result = compute(hopf, family, validate="off")
        assert result.value == {(0, 1): 1, (2, 5): 1}   # matches ykh's reduced Khovanov of the Hopf link
        assert result.provenance.engine_choice == "automatic"
    integral = compute(hopf, "reduced_integral_khovanov_homology", validate="off")
    assert integral.value == {(0, 1): (1, ()), (2, 5): (1, ())}


def _parse_multivariable(text: str, components: int) -> dict:
    """LinkInfo's multivariable Alexander string (variables t1..tn) as {exponent-tuple: coeff}."""
    text = text.replace(" ", "")
    out: dict = {}
    for term in re.split(r"(?<!\^)(?=[+-])", text):
        if not term:
            continue
        head = re.match(r"[+-]?\d*", term)
        coefficient = 1 if head.group(0) in ("", "+") else (
            -1 if head.group(0) == "-" else int(head.group(0)))
        exponents = [0] * components
        for variable, power in re.findall(r"t(\d+)(?:\^(-?\d+))?", term[head.end():].lstrip("*")):
            exponents[int(variable) - 1] += int(power) if power else 1
        out[tuple(exponents)] = out.get(tuple(exponents), 0) + coefficient
    return {e: c for e, c in out.items() if c}


def _canonical_up_to_a_unit(poly: dict) -> frozenset:
    """A representative modulo multiplication by a unit +-t1^a1...tn^an: shifted to start at 0 in
    each variable, with a positive leading coefficient."""
    if not poly:
        return frozenset()
    variables = len(next(iter(poly)))
    low = tuple(min(m[i] for m in poly) for i in range(variables))
    shifted = {tuple(e - l for e, l in zip(m, low)): c for m, c in poly.items()}
    if shifted[max(shifted)] < 0:
        shifted = {m: -c for m, c in shifted.items()}
    return frozenset(shifted.items())


def _alexander_forms(poly: dict) -> set:
    """Every canonical form of the multivariable Alexander polynomial under the conventions that
    leave the link's type unchanged: the variables may be permuted (LinkInfo numbers the components
    its own way) and each may be inverted (a component's orientation is a choice, which sends its
    variable to its inverse up to a unit)."""
    if not poly:
        return {frozenset()}
    variables = len(next(iter(poly)))
    forms = set()
    for permutation in itertools.permutations(range(variables)):
        for signs in itertools.product((1, -1), repeat=variables):
            forms.add(_canonical_up_to_a_unit(
                {tuple(signs[i] * m[permutation[i]] for i in range(variables)): c
                 for m, c in poly.items()}))
    return forms


def _multivariable_agrees(diagram, linkinfo_text: str) -> bool:
    components = links.component_count(diagram)
    ours = _canonical_up_to_a_unit(knots.multivariable_alexander(knots.from_pd(diagram)))
    return ours in _alexander_forms(_parse_multivariable(linkinfo_text, components))


MULTIVARIABLE_SAMPLE = [r for r in SAMPLE if r.get("multivariable_alexander")]


@pytest.mark.parametrize("row", MULTIVARIABLE_SAMPLE, ids=[r["name"] for r in MULTIVARIABLE_SAMPLE])
def test_the_multivariable_alexander_polynomial_matches_linkinfo(row):
    assert _multivariable_agrees(_pd(row["pd_notation_vector"]), row["multivariable_alexander"])


def test_the_whole_table_agrees_on_the_multivariable_alexander_polynomial():
    """Every proper link LinkInfo tabulates: our Fox-calculus multivariable Alexander polynomial
    equals the tabulated one, up to the unit, component numbering and per-component orientation that
    the polynomial is only defined against."""
    checked = 0
    for row in ROWS:
        if not row.get("multivariable_alexander"):
            continue
        try:
            diagram = _pd(row["pd_notation_vector"])
        except ValueError:
            continue
        checked += 1
        assert _multivariable_agrees(diagram, row["multivariable_alexander"]), row["name"]
    assert checked > 4000


def test_a_two_variable_alexander_polynomial_of_a_small_link_is_the_tabulated_one():
    # L5a1{0}'s polynomial (the Whitehead link) is 1 - t1 - t2 + t1*t2, and our orientation and
    # component numbering already agree with LinkInfo's, so it matches with no transform.
    l5a1 = _pd(next(r for r in ROWS if r["name"] == "L5a1{0}")["pd_notation_vector"])
    assert _canonical_up_to_a_unit(knots.multivariable_alexander(knots.from_pd(l5a1))) == \
        _canonical_up_to_a_unit(_parse_multivariable("1-t1-t2 +t1*t2", 2))


def test_the_orientation_convention_genuinely_moves_the_two_variable_polynomial():
    # L4a1{0} (the (2,4) torus link) is -t1 - t2 in LinkInfo, but the orientation our diagram gives
    # its second component is the opposite one, which inverts that variable: our t1 + t1*t2 equals
    # the tabulated -t1 - t2 only after sending t2 to 1/t2. So the orientation group is needed, not
    # decoration -- the direct comparison fails and the group comparison passes.
    l4a1 = _pd(next(r for r in ROWS if r["name"] == "L4a1{0}")["pd_notation_vector"])
    ours = _canonical_up_to_a_unit(knots.multivariable_alexander(knots.from_pd(l4a1)))
    tabulated = _parse_multivariable("-t1-t2", 2)
    assert ours != _canonical_up_to_a_unit(tabulated)
    assert ours in _alexander_forms(tabulated)


def _laurent_mul(a, b):
    result: dict = {}
    for e1, c1 in a.items():
        for e2, c2 in b.items():
            result[e1 + e2] = result.get(e1 + e2, 0) + c1 * c2
    return {e: c for e, c in result.items() if c}


def _laurent_shift_to_zero(poly):
    poly = {e: c for e, c in poly.items() if c}
    low = min(poly)
    return {e - low: c for e, c in poly.items()}


@pytest.mark.parametrize("braid,components", [
    ([1, 1], 2), ([1, 1, 2, 2], 3), ([1, 1, 1, 1], 2), ([1, 1, 1, 1, 1, 1], 2)])
def test_link_grid_euler_characteristic_matches_the_multivariable_alexander(braid, components):
    # The collapsed (n - l) Alexander grading is validated by the grid's graded Euler characteristic
    # reproducing +-(1 - t^-1)^(n-l) (t^(1/2) - t^(-1/2))^l Delta_multi(t, ..., t). Exponents are
    # doubled so half-integers stay integral.
    from fractions import Fraction
    from tetradrome.diagrams.reduction import reduced
    from tetradrome.engines.floer import alexander_euler_characteristic
    from tetradrome.engines.floer.grid_construction import built
    link = knots.link_from_braid(braid)
    grid = built(reduced(link.pd_code))
    assert grid.components == components
    chi = {int(2 * Fraction(a)): c for a, c in alexander_euler_characteristic(grid).items()}
    specialized: dict = {}
    for exponents, coefficient in knots.multivariable_alexander(link).items():
        key = 2 * sum(exponents)
        specialized[key] = specialized.get(key, 0) + coefficient
    expected = {0: 1}
    for _ in range(grid.n - components):
        expected = _laurent_mul(expected, {0: 1, -2: -1})          # (1 - t^-1)
    for _ in range(components):
        expected = _laurent_mul(expected, {1: 1, -1: -1})          # (t^(1/2) - t^(-1/2))
    expected = _laurent_mul(expected, specialized)
    left, right = _laurent_shift_to_zero(chi), _laurent_shift_to_zero(expected)
    assert left == right or left == {e: -c for e, c in right.items()}


def test_link_knot_floer_homology_is_marked_externally_unchecked():
    # No program computes a link's knot Floer homology, so it is returned (even under strict) with a
    # plain mark that no external oracle checked it -- it rests on the grid's native V-factor check.
    from tetradrome.invariants import compute
    hopf = knots.link_from_braid([1, 1])
    result = compute(hopf, "knot_floer_homology", validate="strict")
    # Symmetric under (Maslov, A) -> (Maslov - 2A, -A), as a link's HFK-hat must be.
    assert result.value == {(0, 1): 1, (-1, 0): 2, (-2, -1): 1}
    assert not result.validation.is_validated
    assert any(v.oracle == "(no external oracle)" for v in result.validation.validators)


@pytest.mark.parametrize("braid", [[1, 1], [1, 1, 1, 1], [1, 1, 2, 2]])
def test_multivariable_link_knot_floer_collapses_to_the_public_value(braid):
    # The per-component link HFK sums its Alexander gradings back to the collapsed knot_floer_homology
    # compute returns, on the same grid.
    from collections import defaultdict
    from tetradrome.invariants import compute
    link = knots.link_from_braid(braid)
    multi = knots.multivariable_knot_floer_homology(link)
    collapsed: dict = defaultdict(int)
    for key, rank in multi.items():
        collapsed[(key[0], sum(key[1:]))] += rank
    assert {key: value for key, value in collapsed.items() if value} == compute(
        link, "knot_floer_homology", validate="off").value


@pytest.mark.parametrize("braid", [[1, 1], [1, 1, 1, 1], [1, 1, 1, 1, 1, 1], [1, 1, 2, 2]])
def test_alternating_link_knot_floer_is_thin_and_matches_the_alexander(braid):
    # Ozsvath-Szabo: a non-split alternating link has thin knot Floer homology, determined by the
    # Alexander polynomial. Each braid here closes to an alternating link.
    from fractions import Fraction
    from tetradrome.invariants import compute
    link = knots.link_from_braid(braid)
    components = knots.components(link)
    hfk = compute(link, "knot_floer_homology", validate="off").value
    diagonals = {Fraction(a) - maslov for (maslov, a), rank in hfk.items() if rank}
    assert len(diagonals) == 1               # thin: one delta = Alexander - Maslov diagonal
    ranks: dict = {}
    for (_maslov, a), rank in hfk.items():
        ranks[Fraction(a)] = ranks.get(Fraction(a), 0) + rank
    chi = {0: 1}
    for _ in range(components):
        chi = _laurent_mul(chi, {1: 1, -1: -1})   # (t^(1/2) - t^(-1/2))
    specialized: dict = {}
    for exponents, coefficient in knots.multivariable_alexander(link).items():
        key = 2 * sum(exponents)
        specialized[key] = specialized.get(key, 0) + coefficient
    chi = _laurent_mul(chi, specialized)
    abs_alexander = {Fraction(e, 2): abs(c) for e, c in chi.items() if c}
    assert _laurent_shift_to_zero(ranks) == _laurent_shift_to_zero(abs_alexander)
