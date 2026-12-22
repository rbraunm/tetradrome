# SPDX-License-Identifier: Apache-2.0

"""A result as a JSON-serializable record, so a computation can be archived and audited."""
from __future__ import annotations

import json
from fractions import Fraction

from .schema import InvariantResult


def _plain(value):
    """A JSON-safe form of an invariant value, keeping its structure.

    Tuples become lists; a dict keyed by tuples (a bigraded group) becomes a list of
    ``[key, value]`` pairs; fractions become ``[numerator, denominator]``.
    """
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return [[_plain(key), _plain(entry)] for key, entry in value.items()]
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return str(value)


def _computation(record) -> dict | None:
    if record is None:
        return None
    return {
        "source": record.source,
        "machine": record.machine,
        "jobs": [{"kind": job.kind, "placement": job.placement, "seconds": job.seconds,
                  "cpus": list(job.cpus), "node": job.node, "gpu": job.gpu}
                 for job in record.jobs],
    }


def result_to_dict(result: InvariantResult) -> dict:
    """A result, its value, how it was produced and what validated it, as plain data."""
    provenance = result.provenance
    presentation = provenance.presentation
    return {
        "knot": result.knot,
        "invariant": result.invariant,
        "value": _plain(result.value),
        "provenance": {
            "backend": provenance.backend,
            "backend_version": provenance.backend_version,
            "method": provenance.method,
            "inputs": provenance.inputs,
            "engine_choice": provenance.engine_choice,
            "library_versions": [list(pair) for pair in provenance.library_versions],
            "presentation": None if presentation is None else type(presentation).__name__,
            "computation": _computation(provenance.computation),
        },
        "validation": {
            "d_squared_check": result.validation.d_squared_check,
            "validators": [{"oracle": record.oracle, "version": record.version,
                            "verdict": record.verdict}
                           for record in result.validation.validators],
        },
    }


def result_to_json(result: InvariantResult, *, indent: int | None = 2) -> str:
    """The record of ``result_to_dict`` as a JSON string."""
    return json.dumps(result_to_dict(result), indent=indent, sort_keys=True)
