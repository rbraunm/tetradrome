# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Randy Braunm


class TetradromeError(Exception):
    """Base class for all Tetradrome errors."""


class UnknownKnot(TetradromeError):
    """A knot identifier or diagram could not be resolved into a normalized diagram."""


class BackendUnavailable(TetradromeError):
    """A required backend or data source is not installed/available."""


class UnvalidatedResult(TetradromeError):
    """A result could not be validated under validate="strict" or "soft"."""
