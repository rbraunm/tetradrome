# SPDX-License-Identifier: Apache-2.0

import pytest

from tetradrome import validators
from tetradrome.backends import registry
from tetradrome.errors import BackendUnavailable


def test_capabilities_covers_every_wired_validator_with_its_invariants():
    caps = validators.capabilities()
    assert set(caps) == set(registry.wired_names())
    # each entry reports availability and the invariants it can check
    for name, entry in caps.items():
        assert set(entry) == {"available", "invariants"}
        assert isinstance(entry["available"], bool)
        assert entry["invariants"] == tuple(sorted(registry.validator_named(name).covered_invariants))


def test_available_is_exactly_the_wired_validators_installed_here():
    expected = tuple(name for name in registry.wired_names()
                     if registry.validator_named(name).is_available())
    assert validators.available() == expected
    # availability is a subset of what capabilities lists
    assert set(validators.available()) <= set(validators.capabilities())


def test_require_returns_an_installed_validator():
    installed = validators.available()
    if not installed:
        pytest.skip("no validators installed on this host")
    validator = validators.require(installed[0])
    assert validator.name == installed[0]
    assert validator.is_available()


def test_require_raises_keyerror_for_an_unwired_name():
    with pytest.raises(KeyError):
        validators.require("no_such_validator")


def test_require_raises_backend_unavailable_for_a_wired_but_absent_validator():
    absent = [name for name in registry.wired_names()
              if not registry.validator_named(name).is_available()]
    if not absent:
        pytest.skip("every wired validator is installed on this host")
    with pytest.raises(BackendUnavailable):
        validators.require(absent[0])
