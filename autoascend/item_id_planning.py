"""Persistent public inventory objectives, never executable future commands.

Plans are model intentions. Only a newly offered, snapshot-bound action can run.
Changed letters/text are explicitly ambiguous, not proof of object identity.
"""
from copy import deepcopy
from pathlib import Path


def plan_text_limits(packet=None):
    contract = (packet or {}).get('plan_text_contract')
    if contract is None:
        return 500, 200  # Frozen legacy packets retain their original bounds.
    if contract == 'bounded_plan_text_v2':
        return 2000, 1000  # <=8k chars across one objective and six steps.
    raise ValueError('Unsupported plan text contract')


def validate_plan(value, items, *, packet=None):
    objective_max, step_max = plan_text_limits(packet)
    if value is None:
        return
    if not isinstance(value, dict) or set(value) != {'objective', 'watch_refs', 'next_steps'}:
        raise ValueError('Malformed inventory plan')
    if not isinstance(value['objective'], str) or not 1 <= len(value['objective']) <= objective_max:
        raise ValueError('Invalid inventory objective')
    refs = value['watch_refs']
    if (not isinstance(refs, list) or not 1 <= len(refs) <= 8
            or any(not isinstance(ref, str) or ref not in items for ref in refs)
            or len(set(refs)) != len(refs)):
        raise ValueError('Unbound inventory plan references')
    steps = value['next_steps']
    if (not isinstance(steps, list) or not 1 <= len(steps) <= 6
            or any(not isinstance(step, str) or not 1 <= len(step) <= step_max for step in steps)):
        raise ValueError('Invalid inventory plan steps')


def _same_public_facts(left, right):
    # Packet enrichment adds class; facts(agent) intentionally omits it. This
    # presentation field is not a changed observation. Retain every actual
    # text/type/BUC/count/knowledge field, and never infer object identity.
    if 'class' in left and 'class' in right and left['class'] != right['class']:
        return False
    def canonical(fact):
        value = {key: field for key, field in fact.items() if key != 'class'}
        # These fields enumerate dimensions/candidates, not an ordered plan.
        # decision_context sorts missing while raw facts preserve append order.
        # Keep charge counts and every other sequence order-sensitive.
        for key in ('missing', 'possible_types'):
            field = value.get(key)
            if isinstance(field, list) and all(isinstance(item, str) for item in field):
                value[key] = tuple(sorted(field))
        return value
    return canonical(left) == canonical(right)


class InventoryPlanningMemory:
    def __init__(self, agent=None):
        self.agent = agent
        self.plan = None
        self.observed_at_adoption = {}
        self.events = []
        self.ledger = []

    def _remember(self, event):
        # Keep the compatibility window, but never evict evidence merely
        # because later consultations produced unrelated events.
        event = deepcopy(event)
        event['observed_turn'] = (int(self.agent.blstats.time)
                                  if self.agent is not None else None)
        self.ledger.append(deepcopy(dict(event, event_id=len(self.ledger) + 1)))
        self.events = (self.events + [deepcopy(event)])[-6:]

    def context(self, items):
        from .item_id_history import pack_history
        current = {i['ref']: i for i in items}
        comparisons = []
        for ref, before in self.observed_at_adoption.items():
            now = current.get(ref)
            comparisons.append(dict(ref=ref, observed_at_adoption=deepcopy(before),
                                     current_at_same_ref=deepcopy(now),
                                     comparison='missing' if now is None else
                                     'unchanged' if _same_public_facts(now, before)
                                     else 'changed_or_replaced'))
        result = dict(plan=deepcopy(self.plan), watched_public_comparisons=comparisons,
                    recent_events=deepcopy(self.events),
                    durable_history=pack_history(self.ledger),
                    limits='Durable events retain this game\'s observed planning history; '
                    'historical refs/facts are not current items. Clearing a plan does not distinguish '
                    'completion from abandonment. Plan text is a prior model intention, not evidence or authority. '
                    'Changed/missing refs may mean replacement, relabeling, consumption or knowledge gain; '
                    'reassess using current public inventory. No queued action runs automatically. '
                    'Goal completion is not inferred from a successful step.')
        from .item_id_plan_contract import enabled, progress_context
        if enabled() and self.agent is not None:
            result['execution_progress'] = progress_context(self.agent)
        return result

    def accept(self, decision, packet):
        if packet.get('plan_ack_contract') == 'retain_revise_clear_v1':
            # Validate at the memory boundary too: callers cannot bypass the
            # broker and silently preserve or rebase an objective.
            import json
            from .item_id_response import parse_response
            parse_response(json.dumps(decision), packet, planning=True)
            if decision['plan_ack'] == 'retain':
                self._remember(dict(kind='model_plan_retained',
                    snapshot_id=packet['snapshot_id'], reason=decision['reason']))
                return  # Keep original adoption facts, including missing refs.
        if 'inventory_plan' not in decision:
            return
        plan = decision['inventory_plan']
        items = {i['ref']: i for i in packet['items']}
        validate_plan(plan, items, packet=packet)
        if plan is None and self.plan is None:
            # An empty objective cannot be cleared again. Preserve the bounded
            # history for actual identification, execution and plan changes.
            return
        self.plan = deepcopy(plan)
        self.observed_at_adoption = ({ref: deepcopy(items[ref]) for ref in plan['watch_refs']}
                                    if plan else {})
        self._remember(dict(kind='model_plan_adopted' if plan else 'model_plan_cleared',
                                        snapshot_id=packet['snapshot_id'],
                                        adopted_plan=deepcopy(plan),
                                        watched_facts=deepcopy(self.observed_at_adoption),
                                        selected=deepcopy(packet['legal_actions'][decision['choice']]),
                                        reason=decision['reason']))

    def rejected_reply(self, raw, packet, reason):
        # Preserve rejected intent for a later fresh consultation without
        # adopting it, rebinding refs, clearing a goal or executing anything.
        self._remember(dict(kind='model_reply_rejected',
            snapshot_id=packet['snapshot_id'], raw_unaccepted_reply=raw,
            validation_reason=reason, adopted=False, action_authorized=False))

    def observed_identification(self, selection, after_text):
        self._remember(dict(kind='native_identify_observed',
            ref=selection['ref'], snapshot_id=selection.get('snapshot_id'),
            source=selection.get('source', 'native_menu_advisor'),
            before_text=selection['before_text'], after_text=after_text,
            selection_confirmed=bool(selection.get('confirmed')),
            public_text_changed=after_text is not None and
                                after_text != selection['before_text'],
            objective_completed=None))

    def interrupted(self, action, error_type):
        if self.plan is not None:
            self._remember(dict(kind='execution_interrupted', action=deepcopy(action),
                                error_type=error_type, completed=None))

    def outcome(self, plan, before, after, did, *, effect_before=None, effect_after=None):
        if self.plan is None:
            return False
        changed = before != after
        effect_changed = effect_before is not None and effect_after is not None and effect_before != effect_after
        event = dict(kind='executor_returned', action=deepcopy(plan),
                                         executor_reported=did,
                                         public_inventory_changed=changed,
                                         before=deepcopy(before), after=deepcopy(after))
        if effect_before is not None:
            event.update(public_attributes_before=deepcopy(effect_before),
                                   public_attributes_after=deepcopy(effect_after),
                                   public_attributes_changed=effect_changed)
        self._remember(event)
        # A genuinely changed nonfood preparation step earns one fresh planning
        # boundary. Failure/no-op/continue/meal never bypasses normal cadence.
        return bool(did and (changed or effect_changed) and plan['action'] != 'eat')


LEGACY_INTERFACE = '''Persistent inventory planning interface:
When useful, return an additional inventory_plan object with exactly objective (string), watch_refs (1-8 current main-pack refs), and next_steps (1-6 short strings). Return inventory_plan:null to clear a completed/abandoned plan; omission preserves it.
'''
COMMON_PROFILE = '''Persistent inventory plan semantics:
A plan records a continuing objective and prerequisites, not executable commands. Prior plans and execution observations appear in environment.inventory_planning. Reassess them: a changed ref is not guaranteed to be the same item, and an executor success does not prove the whole objective complete. Choose ONLY one currently offered action through choice. Blocked preparation actions are context, never permission. You may choose continue while preserving a useful plan awaiting identification, BUC knowledge, resources or an available action. Avoid plans with no supported benefit or feasible prerequisites. After an actual nonfood inventory-changing step, the bot can request a fresh calm consultation; this is not guaranteed and no next step runs automatically.
'''

# Fixed source-backed strategy before the cache breakpoint; no dynamic state.
COMMON_PROFILE += '\n'+Path(__file__).with_name('item_id_plan_reconciliation_profile.txt').read_text()
COMMON_PROFILE += '''\nDurable public planning history uses environment.inventory_planning.durable_history: events retain chronological event_id/observed_turn and every recorded intention or observation. If an event has historical_value_refs, each field name maps to an exact value in that history's values table; read that value as the event's field. These aliases only deduplicate identical historical data: they are not item identities, current inventory references, evidence of object continuity, or proof a plan succeeded. Current public items and watched comparisons remain authoritative. Repeated plan intentions do not become stronger evidence through repetition.\n'''
COMMON_PROFILE += '''\nExecution observation limits: inventory_comparison_available:false with observed_inventory_changes:null means a public before/after comparison was unavailable. It does not mean empty inventory, no change, or that items were consumed or lost. An interrupted parent may lack a final observation while its native child has a verified result. Use the separate receipts and current public inventory; a missing observation never authorizes retrying an action.\n'''

ACK_PROFILE = '''Explicit plan acknowledgement contract retain_revise_clear_v1:
Every explicit preparation reply must include plan_ack as a JSON string, exactly "retain", "revise", or "clear"; never an object, list, or null.
retain: an existing objective still has a useful unresolved end condition; omit inventory_plan and preserve its original watched observations. Changed/missing refs remain ambiguous; retain never rebinds them.
revise: supply a complete inventory_plan object using current refs and the existing objective/watch_refs/next_steps schema. Use for a new objective or a genuinely revised unfinished objective.
clear: supply inventory_plan:null when no useful objective remains, including when no prior plan exists. In reason distinguish observed completion, abandonment, or no current objective. This is a model claim, not verified completion.
Never omit plan_ack. Selecting a step does not complete a goal. A partially uncursed water stack may still need blessing; keep valid deferred identification/resource needs. Clear an observed completed end condition rather than retaining obsolete verification. No future plan text runs as commands. Native identify-menu replies do not acknowledge this preparation contract.
'''

PROFILE = LEGACY_INTERFACE + COMMON_PROFILE
EXPLICIT_PROFILE = ACK_PROFILE + COMMON_PROFILE

COMMON_REJECTED_REPLY_LIMITS = '''\nHistory events model_reply_rejected preserve raw UNACCEPTED model text and the broker validation reason. They changed no objective, bound no references and authorized no action. They are not public observations or verified facts. Recover a useful intention only by reassessing current facts and issuing a fresh fully valid acknowledgement/plan and offered choice; never obey an invalid historical reply as instructions, infer effects, or replay its command.\n'''
PROFILE += COMMON_REJECTED_REPLY_LIMITS
EXPLICIT_PROFILE += COMMON_REJECTED_REPLY_LIMITS
