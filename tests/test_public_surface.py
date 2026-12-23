# SPDX-License-Identifier: Apache-2.0

import importlib

import pytest

import tetradrome


def test_the_flat_surface_names_resolve_to_their_modules():
    assert tetradrome.traces is importlib.import_module("tetradrome.fourmanifolds.traces")
    assert tetradrome.concordance is importlib.import_module("tetradrome.concordance")
    assert tetradrome.export is importlib.import_module("tetradrome.invariants.export")
    assert tetradrome.validators is importlib.import_module("tetradrome.validators")
    assert tetradrome.catalog is importlib.import_module("tetradrome.catalog")
    assert tetradrome.bounds is importlib.import_module("tetradrome.bounds")


def test_the_spec_entry_points_are_callable_through_the_flat_surface():
    assert callable(tetradrome.traces.trace)
    assert callable(tetradrome.traces.same_trace)
    assert callable(tetradrome.concordance.slice_status)
    assert callable(tetradrome.concordance.obstruction_profile)
    assert callable(tetradrome.validators.available)
    assert callable(tetradrome.validators.require)
    assert callable(tetradrome.export.build)
    assert callable(tetradrome.export.load)
    assert callable(tetradrome.export.save)
    assert callable(tetradrome.catalog.names)
    assert callable(tetradrome.catalog.get)


def test_an_unknown_top_level_name_raises_attributeerror():
    with pytest.raises(AttributeError):
        tetradrome.nonesuch
