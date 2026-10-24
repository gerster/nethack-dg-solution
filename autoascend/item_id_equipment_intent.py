"""Respect a planner's observed armor removal in ordinary auto-equipping.

This is a public ref/text-bound auto-wear deferral, never action authority.
Unknown/missing/changed inventory invalidates a deferral. Explicit fresh wear
releases it. Only the persistent-planning experiment uses this bridge.
"""
from copy import deepcopy


def text_key(text):
    return text.replace(' (being worn)', '')


def public_rows(agent):
    obs = agent.last_observation
    if obs is None or not all(k in obs for k in ('inv_letters', 'inv_strs')):
        return None
    return {chr(int(ref)): bytes(raw).split(b'\0', 1)[0].decode('latin1')
            for ref, raw in zip(obs['inv_letters'], obs['inv_strs']) if int(ref)}


def before_action(agent, plan):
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
    holds = agent.__dict__.get('_inventory_removed_armor', {})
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
    return dict(removal_intents=deepcopy(list(agent.__dict__.get('_inventory_removed_armor', {}).values())),
                limits='Ordinary automatic wearing defers these intentionally removed current ref/text matches. '
                'This does not authorize removal or later wear, guarantee item identity across changes, '
                'or prove a larger upgrade feasible. Missing/changed public text invalidates a deferral. '
                'A fresh legal advisor wear choice releases the matching deferral.')
