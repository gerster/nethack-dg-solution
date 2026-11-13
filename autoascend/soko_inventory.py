"""Bounded inventory-only interruption; the native solver remains the caller."""
from contextlib import contextmanager
from . import jf_config
from .level import Level
from .strategy import Strategy


def active(agent):
    return (jf_config.DECISION1_SOKO_INVENTORY and jf_config.DECISION1_CALM_POLICY
            and getattr(agent, '_soko_inventory_scope', False)
            and agent.current_level().dungeon_number == Level.SOKOBAN)


@contextmanager
def scope(agent):
    prior = getattr(agent, '_soko_inventory_scope', False)
    agent._soko_inventory_scope = True
    try:
        yield
    finally:
        agent._soko_inventory_scope = prior


@Strategy.wrap
def strategy(logic):
    a = logic.agent
    if (not jf_config.DECISION1_SOKO_INVENTORY or not jf_config.DECISION1_CALM_POLICY
            or a.current_level().dungeon_number != Level.SOKOBAN
            or getattr(a, '_soko_inventory_scope', False)
            or logic.inventory_followup_pending()):
        yield False
        return
    advisor = logic.__dict__.get('_item_id_advisor')
    if advisor is not None and advisor.planning_memory.plan is not None:
        yield False
        return  # Never steal an existing expert's persistent item objective.
    from .calm_policy import CalmPolicy
    if '_calm_policy' not in logic.__dict__:
        logic._calm_policy = CalmPolicy(logic)
    owner = logic._calm_policy
    with scope(a):
        prepared = owner.prepare(logic._calm_policy_candidates(inventory_only=True)) if owner.ready() else None
    if prepared is None:
        yield False
        return
    yield True
    with scope(a):
        owner.execute(prepared, lambda: logic._calm_policy_candidates(inventory_only=True))
