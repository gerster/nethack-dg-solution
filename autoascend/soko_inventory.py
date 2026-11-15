"""Bounded inventory-only interruption; the native solver remains the caller."""
from contextlib import contextmanager
import json
import time
from . import jf_config
from .level import Level
from .strategy import Strategy
from .decision1_transport import Decision1Transport, Decision1TransportError
from .deepseek_advisor import DeepSeekError


@contextmanager
def optional_service(logic, owner):
    """An inventory-provider failure must not unwind the native solver stack.

    Inventory review is optional at this boundary. Preserve the solver, expose
    the failure, and back off this service only. Never catch parser/native
    execution errors or substitute a different strategic model.
    """
    transport = getattr(owner, 'transport', None)
    recovery = transport.recover_transient if isinstance(transport, Decision1Transport) else None
    if recovery is not None:
        transport.recover_transient = False
    try:
        yield
    except (Decision1TransportError, DeepSeekError) as error:
        metadata = getattr(error, 'metadata', {})
        status = metadata.get('http_status')
        logic._soko_inventory_service_retry_at = time.monotonic() + 30.
        if status in (401, 402, 403, 404):
            logic._soko_inventory_service_paused = status
        owner.failed = False  # Retain ownership without a permanent failure latch.
        owner.last_turn = int(logic.agent.blstats.time)
        owner.last_result = dict(status='inventory_provider_deferred_native_solver_retained',
                                 http_status=status, turn=owner.last_turn)
        logic.agent.log('SOKO_INVENTORY service_deferred '+json.dumps(dict(
            error_type=type(error).__name__, http_status=status,
            provider_status=metadata.get('status'), solver_stack_retained=True,
            paused_for_game=status in (401, 402, 403, 404))))
    finally:
        if recovery is not None:
            transport.recover_transient = recovery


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
            or getattr(logic, '_soko_inventory_service_paused', None) is not None
            or time.monotonic() < getattr(logic, '_soko_inventory_service_retry_at', 0.)):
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
        with scope(a), optional_service(logic, owner):
            continuation.run(return_condition=True)
        return
    if jf_config.DECISION1_SOKO_ARMOR_CHECKPOINT:
        from .calm_armor_expert import checkpoint
        with scope(a):
            review=checkpoint(logic)
            admitted=review.check_condition()
        if admitted:
            yield True
            with scope(a), optional_service(logic, owner):
                review.run()
            return
    with scope(a):
        prepared = owner.prepare(logic._calm_policy_candidates(inventory_only=True)) if owner.ready() else None
    if prepared is None:
        yield False
        return
    yield True
    with scope(a), optional_service(logic, owner):
        owner.execute(prepared, lambda: logic._calm_policy_candidates(inventory_only=True))
