# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm

import logging
import shutil

import pytest

from tetradrome import invariants, knots
from tetradrome.backends import registry
from tetradrome.errors import UnvalidatedResult

REGINA_COVERED = ["determinant", "alexander_polynomial", "jones_polynomial"]
KNOTJOB_COVERED = ["khovanov_homology", "rational_khovanov_homology", "rasmussen_s"]


@pytest.mark.parametrize("invariant", REGINA_COVERED)
def test_regina_covered_invariants_pass_under_strict(invariant):
    result = invariants.compute(knots.from_name("3_1"), invariant)
    assert result.validation.verdict("regina") == "pass"
    assert result.validation.verdict("knotinfo") == "pass"
    assert result.validation.is_validated


@pytest.mark.parametrize("invariant", KNOTJOB_COVERED)
def test_knotjob_covered_invariants_pass_under_strict(invariant):
    result = invariants.compute(knots.from_name("3_1"), invariant)
    assert result.validation.verdict("knotjob") == "pass"
    assert result.validation.verdict("knotinfo") == "pass"
    assert result.validation.is_validated


@pytest.mark.skipif(shutil.which("sage") is not None,
                    reason="pins the sage-less host's strict diagnosis")
def test_signature_strict_names_missing_sage_off_ct250():
    with pytest.raises(UnvalidatedResult, match="sage not installed"):
        invariants.compute(knots.from_name("3_1"), "signature")


@pytest.mark.skipif(shutil.which("sage") is not None,
                    reason="on a sage host, signature passes on sage with no fallback")
def test_soft_falls_back_to_knotinfo_with_info_message(caplog):
    k = knots.from_name("3_1")
    with caplog.at_level(logging.INFO, logger="tetradrome.invariants.compute"):
        result = invariants.compute(k, "signature", validate="soft")
    assert result.value == -2
    assert result.validation.verdict("knotinfo") == "pass"
    assert result.validation.is_validated
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "strict would have raised" in m and "sage not installed" in m for m in messages
    )


def test_soft_still_raises_offtable_with_nothing_to_validate(monkeypatch):
    # Soft tolerates a computed oracle's absence, but something must still validate:
    # an off-table braid has no KnotInfo value either.
    _wire(monkeypatch, _StubValidator(available=False))
    with pytest.raises(UnvalidatedResult, match="KnotInfo has no value"):
        invariants.compute(knots.from_braid([1] * 15), "determinant", validate="soft")


def test_off_skips_all_validators_but_keeps_full_provenance():
    result = invariants.compute(knots.from_name("3_1"), "determinant", validate="off")
    assert result.value == 3
    assert result.validation.validators == ()
    assert not result.validation.is_validated
    assert result.validation.verdict("knotinfo") == "not_run"
    assert result.provenance.backend == "tetradrome-native"
    assert result.provenance.method == "seifert_form"
    assert dict(result.provenance.library_versions)["python"]


@pytest.mark.parametrize("bad", [True, False, "STRICT", "on", None, 1])
def test_validate_mode_guard_rejects_non_modes(bad):
    with pytest.raises(ValueError, match="strict"):
        invariants.compute(knots.from_name("3_1"), "determinant", validate=bad)


class _StubValidator:
    """A registry-shaped double for an external oracle."""

    name = "stub_oracle"
    covered_invariants = {"determinant"}

    def __init__(self, value=None, available=True):
        self._value = value
        self._available = available

    def is_available(self):
        return self._available

    def version_info(self):
        return {"stub_oracle": "9.9"}

    def known_value(self, knot, invariant):
        return self._value


def _wire(monkeypatch, stub):
    monkeypatch.setattr(registry, "_WIRED", (stub,))


def test_strict_passes_when_a_computed_oracle_agrees(monkeypatch):
    _wire(monkeypatch, _StubValidator(value=3))
    result = invariants.compute(knots.from_name("3_1"), "determinant")
    assert result.validation.verdict("stub_oracle") == "pass"
    assert result.validation.verdict("knotinfo") == "pass"
    assert result.validation.is_validated
    stub_record = next(
        v for v in result.validation.validators if v.oracle == "stub_oracle"
    )
    assert stub_record.version == "stub_oracle 9.9"


@pytest.mark.parametrize("mode", ["strict", "soft"])
def test_disagreeing_computed_oracle_raises_in_strict_and_soft(monkeypatch, mode):
    _wire(monkeypatch, _StubValidator(value=4))
    with pytest.raises(UnvalidatedResult, match="disagrees with stub_oracle"):
        invariants.compute(knots.from_name("3_1"), "determinant", validate=mode)


def test_strict_names_the_provisioning_gap_when_oracle_not_installed(monkeypatch):
    _wire(monkeypatch, _StubValidator(available=False))
    with pytest.raises(UnvalidatedResult) as excinfo:
        invariants.compute(knots.from_name("3_1"), "determinant")
    message = str(excinfo.value)
    assert "stub_oracle not installed" in message
    assert "install_oracles.sh" in message


def test_strict_raises_when_installed_oracle_cannot_check_this_input(monkeypatch):
    _wire(monkeypatch, _StubValidator(value=None))
    with pytest.raises(
        UnvalidatedResult, match="stub_oracle could not cross-check this input"
    ):
        invariants.compute(knots.from_name("3_1"), "determinant")


def test_soft_distinguishes_not_installed_in_its_info_message(monkeypatch, caplog):
    _wire(monkeypatch, _StubValidator(available=False))
    with caplog.at_level(logging.INFO, logger="tetradrome.invariants.compute"):
        result = invariants.compute(knots.from_name("3_1"), "determinant", validate="soft")
    assert result.validation.is_validated
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "stub_oracle not installed" in m and "strict would have raised" in m
        for m in messages
    )


def test_not_run_verdict_is_recorded_for_an_oracle_that_cannot_check(monkeypatch):
    _wire(monkeypatch, _StubValidator(value=None))
    result = invariants.compute(
        knots.from_name("3_1"), "determinant", validate="soft"
    )
    assert result.validation.verdict("stub_oracle") == "not_run"
    assert result.validation.verdict("knotinfo") == "pass"


def test_registry_reports_kfh_wired_for_the_floer_invariants():
    floer = ("knot_floer_homology", "ozsvath_szabo_tau", "three_genus", "fibered", "nu",
             "epsilon", "l_space_knot")
    for invariant in floer:
        assert "knot_floer_homology" in [v.name for v in registry.wired_validators(invariant)]
        assert registry.unwired_oracles(invariant) == ()
        assert registry.computed_oracle_exists(invariant)
    # yui-hfk rides along only as a second validator for tau, nowhere else.
    assert "yui_hfk" in [v.name for v in registry.wired_validators("ozsvath_szabo_tau")]
    for invariant in (name for name in floer if name != "ozsvath_szabo_tau"):
        assert "yui_hfk" not in [v.name for v in registry.wired_validators(invariant)]


def test_registry_reports_regina_wired_for_the_classical_three():
    for invariant in REGINA_COVERED:
        assert "regina" in [v.name for v in registry.wired_validators(invariant)]
        assert registry.unwired_oracles(invariant) == ()


def test_registry_reports_knotjob_wired_for_the_homological_three():
    for invariant in KNOTJOB_COVERED:
        assert "knotjob" in [v.name for v in registry.wired_validators(invariant)]
        assert "knotjob" not in registry.unwired_oracles(invariant)


def test_unwired_map_is_exactly_the_known_remaining_oracles():
    """Exact pin on the unwired map."""
    assert registry._UNWIRED == {
        "khovanov_homology": ("knotkit", "khtpp"),
        "rational_khovanov_homology": ("knotkit",),
        "khovanov_width": ("khoca",),
        "reduced_khovanov_homology": ("knotkit", "khtpp"),
        "reduced_rational_khovanov_homology": ("knotkit",),
    }


def test_registry_reports_nothing_for_an_unknown_invariant():
    assert registry.wired_validators("no_such_invariant") == ()
    assert registry.unwired_oracles("no_such_invariant") == ()
    assert not registry.computed_oracle_exists("no_such_invariant")


def test_only_the_oracles_named_are_asked(monkeypatch):
    class Costly(_StubValidator):
        name = "costly_oracle"

        def known_value(self, knot, invariant):
            raise AssertionError("asked although it was not named")

    monkeypatch.setattr(registry, "_WIRED", (_StubValidator(value=3), Costly()))
    knot = knots.from_name("3_1")
    result = invariants.compute(knot, "determinant", oracles=("stub_oracle",))
    assert [v.oracle for v in result.validation.validators] == ["stub_oracle", "knotinfo"]
    together = invariants.compute_all(knot, ["determinant"], oracles=("stub_oracle",))
    assert together["determinant"].validation == result.validation
    with pytest.raises(UnvalidatedResult, match="stub_oracle, costly_oracle not among the oracles"):
        invariants.compute(knot, "determinant", oracles=())
    with pytest.raises(ValueError, match="no wired oracle is called costly; there are: stub_oracle"):
        invariants.compute(knot, "determinant", oracles=("costly",))
