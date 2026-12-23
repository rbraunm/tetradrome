# SPDX-License-Identifier: Apache-2.0

"""A result as a JSON-serializable record, so a computation can be archived and audited.

``build`` and ``save`` gather such records for many knots into a roster -- the reproducible run.
"""
from __future__ import annotations

import copy
import hashlib
import json
import platform
from dataclasses import dataclass
from fractions import Fraction

from .schema import InvariantResult

_ROSTER_INVARIANTS = ("determinant", "signature", "arf_invariant", "alexander_polynomial",
                      "jones_polynomial", "rasmussen_s")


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


@dataclass(frozen=True)
class RosterExport:
    """Every chosen invariant of every chosen knot, each as a ``result_to_dict`` record.

    ``content_hash`` is a SHA-256 over the roster's content (its mode, invariants and records,
    not the host it ran on), so a saved roster is verified on load.
    """

    validate: str
    invariants: tuple[str, ...]
    knots: tuple  # each a {"name": str, "invariants": {name: result_to_dict record}}
    content_hash: str


def _canonical_knots(knots):
    """The knot records with per-run telemetry (timing, placement, host) dropped.

    The content hash identifies the mathematics -- values, backends and versions, methods and
    validation verdicts -- not where or how fast a given run computed it, so two runs of the same
    math agree and only a change to the math moves the hash.
    """
    rows = []
    for row in knots:
        invariants = {}
        for name, record in row["invariants"].items():
            record = copy.deepcopy(record)
            provenance = record.get("provenance")
            if isinstance(provenance, dict):
                provenance["computation"] = None
            invariants[name] = record
        rows.append({"name": row["name"], "invariants": invariants})
    return rows


def _content_hash(validate: str, invariants, knots) -> str:
    payload = json.dumps({"validate": validate, "invariants": list(invariants),
                          "knots": _canonical_knots(knots)}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build(names=None, invariants=None, validate: str = "strict") -> RosterExport:
    """The roster of ``invariants`` for each knot in ``names`` (the curated catalog if None)."""
    from .. import catalog, knots
    from .compute import compute_all

    chosen = tuple(invariants) if invariants is not None else _ROSTER_INVARIANTS
    wanted = list(catalog.names() if names is None else names)
    rows = []
    for name in wanted:
        knot = catalog.get(name) if name in catalog.names() else knots.from_name(name)
        results = compute_all(knot, list(chosen), validate)
        rows.append({"name": name,
                     "invariants": {invariant: result_to_dict(results[invariant])
                                    for invariant in chosen}})
    return RosterExport(validate, chosen, tuple(rows), _content_hash(validate, chosen, rows))


def save(roster: RosterExport, path) -> None:
    """Write the roster to ``path`` as JSON, carrying its content hash."""
    document = {
        "validate": roster.validate,
        "environment": {"python": platform.python_version()},
        "invariants": list(roster.invariants),
        "knots": list(roster.knots),
        "content_hash": roster.content_hash,
    }
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(document, handle, indent=2)
        handle.write("\n")


def load(path) -> RosterExport:
    """Read a roster from ``path``, raising when its stored content hash does not match the content."""
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    validate = document["validate"]
    invariants = tuple(document["invariants"])
    knots = tuple(document["knots"])
    recomputed = _content_hash(validate, invariants, knots)
    stored = document.get("content_hash")
    if stored != recomputed:
        raise ValueError(
            f"roster content hash mismatch: file says {stored!r}, content hashes to {recomputed!r}")
    return RosterExport(validate, invariants, knots, stored)
