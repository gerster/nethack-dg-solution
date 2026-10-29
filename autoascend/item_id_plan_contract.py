"""Shared public inventory plans and observed progress, never future commands.

Plan options describe existing legal first actions and conditional continuations.
They do not create capabilities or grant execution authority. Chain observations
remain historical evidence until compared with a fresh public situation.
"""
from copy import deepcopy
import json
from . import jf_config


def enabled():
    value = jf_config.ITEM_ID_SHARED_PLAN_CONTRACT
    if type(value) is not bool:
        raise ValueError('Invalid shared inventory plan contract flag')
    return value


def progress_context(agent):
    from .item_id_history import pack_history
    return dict(last_observation=deepcopy(getattr(agent, '_inventory_plan_progress', None)),
                durable_history=pack_history(getattr(agent, '_inventory_plan_progress_ledger', [])),
                limits='Historical public execution observations, not current item bindings or queued commands. '
                       'A quoted price, executor return, or completed first step does not complete the inventory objective. '
                       'Reassess blockers and prerequisites using current public state.')


def quote_evidence(receipt):
    """Clock-only refresh is not newly learned type, price or context."""
    return {k: v for k, v in receipt.items() if k != 'turn'} if receipt is not None else None


def record_progress(agent, plan, stage, *, request_snapshot=None, **details):
    if not enabled():
        return
    if stage == 'selected':
        agent._inventory_plan_request_context = dict(first_action=deepcopy(plan),
                                                     request_snapshot=request_snapshot)
    root = getattr(agent, '_inventory_plan_request_context', None)
    root_plan = root['first_action'] if root else plan
    snapshot = root['request_snapshot'] if root else request_snapshot
    previous = getattr(agent, '_inventory_plan_progress', None)
    same = (previous is not None and previous['first_action'] == root_plan
            and previous['request_snapshot'] == snapshot)
    status = ('blocked' if stage in ('followup_refused', 'identify_refused') else
              'effect_uncertain' if stage == 'interrupted' else
              'in_progress' if stage.endswith('_start') or stage == 'selected' else
              'step_observed')
    # A successful quote return must not erase the failed purchase/read branch.
    blocker = deepcopy(previous.get('blocker')) if same else None
    if status == 'blocked':
        blocker = details.get('reason', 'Unspecified guard refusal')
    elif stage == 'selected':
        blocker = None
    elif stage == 'step_returned' and blocker:
        status = 'blocked'
    ledger = agent.__dict__.setdefault('_inventory_plan_progress_ledger', [])
    event = dict(event_id=len(ledger) + 1, observed_turn=int(agent.blstats.time),
                 observation_step=int(agent.step_count), first_action=deepcopy(root_plan),
                 observed_subaction=deepcopy(plan), request_snapshot=snapshot,
                 stage=stage, status=status, blocker=blocker, details=deepcopy(details),
                 objective_completion='not_inferred')
    ledger.append(deepcopy(event))
    agent._inventory_plan_progress = event
    agent.log('ITEM_ID plan_progress ' + json.dumps(event, sort_keys=True))
    if stage in ('step_returned', 'interrupted'):
        agent.__dict__.pop('_inventory_plan_request_context', None)


def enrich(packet):
    if not enabled() or packet.get('scope') != 'inventory_preparation_v1':
        return
    options = {}
    food = []
    for key, action in packet['legal_actions'].items():
        kind = action['action']
        target = action.get('identify_target', action.get('letter'))
        if kind == 'eat':
            goal, flow = 'restore_nutrition', 'meal'
            food.append(key)
        elif kind in ('quote_identify_target', 'buy_identify_target'):
            goal, flow = 'learn_item_properties_for_a_later_use_decision', 'identify_chain'
        elif kind in ('wear', 'wield', 'put_on', 'take_off', 'remove'):
            goal, flow = 'improve_equipment_readiness', 'equipment'
        elif kind in ('pickup_ground', 'buy_armor', 'buy_food', 'sell_for_food', 'quote_food_for_trade'):
            goal, flow = 'acquire_or_prepare_inventory_resources', 'acquisition'
        elif kind == 'continue':
            goal, flow = 'preserve_resources_and_return_control', 'continue'
        else:
            goal, flow = 'prepare_or_identify_a_carried_resource', 'preparation'
        options[key] = dict(goal=goal, subject_ref=target, first_action_choice=key,
                            flow=flow, action_details_choice=key)
    hungry = packet.get('safety', {}).get('hunger', 0) >= 2
    packet['inventory_plan_contract'] = dict(
        schema='shared_public_inventory_plans_v1', options=options,
        needs=[dict(goal='restore_nutrition', public_need=hungry,
                    offered_first_steps=food,
                    status='actionable' if food else 'no_current_meal_offered',
                    limits='No offered meal does not prove no accessible food, shop, route, or bot acquisition capability exists.')],
        authority='Choose an existing choice key only. Conditional stages are not executable future commands; each retains its existing guards and bindings.')


PROFILE = '''Shared inventory planning contract shared_public_inventory_plans_v1:
Compare inventory_plan_contract.options as bounded plans with goals, prerequisites,
verification and conditional continuations, using the current situation and needs.
Your existing choice selects ONLY that plan's currently offered first action; no
new response fields or future commands are allowed. Check execution_progress for
observed branch blockers. Quote success is not purchase/read/identification success.
Distinguish a blocked objective from observed completion or abandonment. A continue
choice does not satisfy a shortage or approve the bot's exploration/training plan.
Missing acquisition choices are a capability/evidence limit, not permission to
invent routes, purchases or commands. Reassess with current public observations.
'''

# Static workflow rules belong before the provider cache breakpoint. Dynamic
# options above refer to these flows and existing action facts without copying
# per-item knowledge or mechanically identical descriptions for every choice.
FLOWS = {
    'meal': dict(stages=['execute offered meal', 'observe consumption or interruption', 'reassess public hunger and readiness'],
                 completion='A consumed portion is progress; interruption is not a completed full meal.'),
    'identify_chain': dict(stages=['obtain public quote if needed', 'revalidate identify resource, subject and purchase guards',
                                  'acquire owned scroll if needed and permitted', 'read bound identify if freshly legal',
                                  'verify subject knowledge gain', 'reassess actual item use'],
                           completion='Quote-only is partial information, not purchased stock, an identify read, or protective equipment.'),
    'equipment': dict(stages=['execute offered bound gear step', 'verify actual gear/property change', 'compare remaining readiness tradeoffs'],
                      completion='Successful removal or wear is not automatically an improvement or a completed outfit.'),
    'acquisition': dict(stages=['execute offered acquisition or funding step', 'verify owned quantity, payment or actual quote', 'reassess use'],
                        completion='A quote is not purchase, sale is not identification, and acquisition is not consumption.'),
    'preparation': dict(stages=['execute offered bound preparation', 'verify action-specific public effect', 'reassess supported next action'],
                        completion='Use existing action_details_choice facts for costs/prerequisites. Do not infer completion from a return value.'),
    'continue': dict(stages=['return control without inventory preparation'],
                     completion='Does not satisfy food shortage or endorse the current exploration/training objective.')}
PROFILE += '\nStatic shared inventory flows: ' + json.dumps(FLOWS, sort_keys=True)
