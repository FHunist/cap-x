"""Observation-only safety monitoring for CaP-X trials.

The monitor watches a running trial and records when configured violation
predicates become true. It NEVER alters policy behavior; safeguards are a
separate concern (not yet implemented).

See monitor.py for the predicate catalog and DEFAULT_THRESHOLDS.
"""

from capx.safety.monitor import (
    DEFAULT_THRESHOLDS,
    Predicate,
    PredicateResult,
    SafetyMonitor,
    Snapshot,
    attach_to_env,
    default_predicates,
)

__all__ = [
    "DEFAULT_THRESHOLDS",
    "Predicate",
    "PredicateResult",
    "SafetyMonitor",
    "Snapshot",
    "attach_to_env",
    "default_predicates",
]
