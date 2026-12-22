"""Embedded Python declarative rule table, per-turn StateFacts, and invariant engine."""
from .engine import OrderingInvariant, Rule, RuleLayer, RuleTable, Tier
from .facts import StateFacts
from .global_rules import (
    GLOBAL_RULES,
    KNOWN_INVERSIONS,
    ORDERING_INVARIANTS,
    build_global_strategy,
)

__all__ = [
    'GLOBAL_RULES',
    'KNOWN_INVERSIONS',
    'ORDERING_INVARIANTS',
    'OrderingInvariant',
    'Rule',
    'RuleLayer',
    'RuleTable',
    'StateFacts',
    'Tier',
    'build_global_strategy',
]
