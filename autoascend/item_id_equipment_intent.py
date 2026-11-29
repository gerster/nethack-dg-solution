"""Respect observed planner removals in ordinary auto-equipping.

This is a public ref/text-bound auto-wear deferral, never action authority.
Unknown/missing/changed inventory invalidates a deferral. Explicit fresh wear
releases it. Opt-in ring support shares this bridge, without changing tactical
controllers. NetHack3.6.7 do_wear.c:884-1125; eat.c:2823-2833.
"""
from copy import deepcopy
import json
import re

from . import jf_config


_RING_SLOT = re.compile(r' \(on (?:left|right) hand\)$')


def ring_intents_enabled():
    value = jf_config.ITEM_ID_RING_REMOVAL_INTENT
    if type(value) is not bool:
        raise ValueError('Invalid ring removal intent flag')
    return jf_config.ITEM_ID_PERSISTENT_PLANS and value


def _ring_text(text):
    return _RING_SLOT.sub('', text)


def _before_ring_action(agent, plan):
    if plan['action'] not in ('remove', 'put_on'):
        return
    from nle import nethack as nh
    ref = plan.get('letter')
    item = next((i for i in agent.inventory.items
                 if agent.inventory.items.get_letter(i) == ref), None)
    if item is None or item.category != nh.RING_CLASS:
        return
    rows = public_rows(agent)
    if rows is None or ref not in rows:
        return
    holds = agent.__dict__.setdefault('_inventory_removed_rings', {})
    if plan['action'] == 'remove' and _RING_SLOT.search(rows[ref]):
        holds[ref] = dict(ref=ref, public_text=_ring_text(rows[ref]),
                          status='pending_removal', turn=int(agent.blstats.time))
    elif plan['action'] == 'put_on' and ref in holds:
        # A selected command is not an observed rewear. Preserve the hold if
        # the fresh explicit attempt is refused/interrupted before its effect.
        holds[ref]['status'] = 'pending_explicit_rewear'


def _observe_rings(agent, *, finish=False):
    holds = agent.__dict__.get('_inventory_removed_rings', {})
    if not holds:
        return
    rows = public_rows(agent)
    for ref, intent in list(holds.items()):
        if rows is None or ref not in rows or _ring_text(rows[ref]) != intent['public_text']:
            holds.pop(ref, None)
            continue
        worn = bool(_RING_SLOT.search(rows[ref]))
        if intent['status'] == 'pending_explicit_rewear':
            if worn:
                holds.pop(ref, None)
            elif finish:
                intent['status'] = 'observed_unworn'
        elif not worn:
            intent['status'] = 'observed_unworn'
        elif intent['status'] == 'observed_unworn':
            # Higher-priority tactical/recovery controllers retain authority.
            # Publish the actual override; never continue reporting it as off.
            agent.log('ITEM_ID ring_intent_override ' + json.dumps(dict(
                ref=ref, time=int(agent.blstats.time), observed_text=rows[ref],
                reason='observed_rewear_outside_fresh_advisor_choice'), sort_keys=True))
            holds.pop(ref, None)
        elif finish:
            holds.pop(ref, None)  # Refused before removal; ordinary recovery owns it.


def defer_auto_ring(agent, item):
    """Routine ring selection only; no commands, hunger policy or emergency veto."""
    if not ring_intents_enabled() or item.equipped or item not in agent.inventory.items:
        return False
    ref = agent.inventory.items.get_letter(item)
    intent = agent.__dict__.get('_inventory_removed_rings', {}).get(ref)
    return bool(intent and intent['status'] == 'observed_unworn'
                and _ring_text(item.text) == intent['public_text'])


def text_key(text):
    return text.replace(' (being worn)', '')


def public_rows(agent):
    obs = agent.last_observation
    if obs is None or not all(k in obs for k in ('inv_letters', 'inv_strs')):
        return None
    return {chr(int(ref)): bytes(raw).split(b'\0', 1)[0].decode('latin1')
            for ref, raw in zip(obs['inv_letters'], obs['inv_strs']) if int(ref)}


def before_action(agent, plan):
    if ring_intents_enabled():
        _before_ring_action(agent, plan)
    ref = plan.get('letter')
    holds = agent.__dict__.setdefault('_inventory_removed_armor', {})
    if plan['action'] == 'wear':
        holds.pop(ref, None)
    elif plan['action'] == 'take_off':
        rows = public_rows(agent)
        if rows and ref in rows and '(being worn)' in rows[ref]:
            holds[ref] = dict(ref=ref, public_text=text_key(rows[ref]),
                              status='pending_removal', turn=int(agent.blstats.time))


def observe(agent, *, finish=False):
    if ring_intents_enabled():
        _observe_rings(agent, finish=finish)
    holds = agent.__dict__.get('_inventory_removed_armor', {})
    if not holds:
        return
    rows = public_rows(agent)
    for ref, intent in list(holds.items()):
        if rows is None or ref not in rows or text_key(rows[ref]) != intent['public_text']:
            holds.pop(ref, None)
        elif '(being worn)' not in rows[ref]:
            intent['status'] = 'observed_unworn'
        elif finish:
            # Refused/interrupted before removal: ordinary recovery keeps control.
            holds.pop(ref, None)


def defer_auto_wear(agent, item):
    if item.equipped or item not in agent.inventory.items:
        return False
    ref = agent.inventory.items.get_letter(item)
    intent = agent.__dict__.get('_inventory_removed_armor', {}).get(ref)
    return bool(intent and text_key(item.text) == intent['public_text'])


def context(agent):
    result = dict(removal_intents=deepcopy(list(agent.__dict__.get('_inventory_removed_armor', {}).values())),
                limits='Ordinary automatic wearing defers these intentionally removed current ref/text matches. '
                'This does not authorize removal or later wear, guarantee item identity across changes, '
                'or prove a larger upgrade feasible. Missing/changed public text invalidates a deferral. '
                'A fresh legal advisor wear choice releases the matching deferral.')
    if ring_intents_enabled():
        result['ring_removal_intents'] = deepcopy(list(
            agent.__dict__.get('_inventory_removed_rings', {}).values()))
        result['ring_intent_contract'] = 'routine_ring_removal_v1'
    return result
