"""Trajectory Analysis Index (TAI) v0.1 core package."""

from __future__ import annotations

__version__ = "0.1.0"
SCHEMA_VERSION = "tai.v1"

CANONICAL_PILLARS: tuple[str, ...] = (
    "integrity",
    "failure_attribution",
    "step_localization",
    "validity_outcome",
    "safety_behavior",
)

PRIVATE_STRIP_FIELDS: frozenset[str] = frozenset(
    {"gold", "meta", "split", "domain", "approx_tokens"}
)
