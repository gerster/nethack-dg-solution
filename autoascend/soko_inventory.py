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
            or getattr(a, '_soko_inventory_scope', False)):
        yield False
        return
    advisor = logic.__dict__.get('_item_id_advisor')
    from .calm_policy import CalmPolicy
    if '_calm_policy' not in logic.__dict__:
        logic._calm_policy = CalmPolicy(logic)
    owner = logic._calm_policy
    if advisor is not None and (logic.inventory_followup_pending()
                                or advisor.planning_memory.plan is not None):
        # Resume the existing broker lifecycle, including observation, exact
        # rebind, cadence/backoff and stronger-expert routing. A new shared
        # choice must not replace or strand the pending inventory objective.
        with scope(a):
            continuation = logic.item_id_advisor_step(_owned_soko=True)
            admitted = owner.ready() and continuation.check_condition()
        if not admitted:
            yield False
            return
        yield True
        with scope(a):
            continuation.run(return_condition=True)
        return
    if jf_config.DECISION1_SOKO_ARMOR_CHECKPOINT:
        from .calm_armor_expert import checkpoint
        with scope(a):
            review=checkpoint(logic)
            admitted=review.check_condition()
        if admitted:
            yield True
            with scope(a):
                review.run()
            return
    with scope(a):
        prepared = owner.prepare(logic._calm_policy_candidates(inventory_only=True)) if owner.ready() else None
    if prepared is None:
        yield False
        return
    yield True
    with scope(a):
        owner.execute(prepared, lambda: logic._calm_policy_candidates(inventory_only=True))
