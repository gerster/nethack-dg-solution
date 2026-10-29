"""Versioned cached mechanics registry + public action bindings, no action ranking.

A coverage gap is explicit. Never fill an unknown effect with a guessed rule.
"""
import json
from functools import lru_cache
from pathlib import Path

_REGISTRY = json.loads(Path(__file__).with_name('item_id_mechanics_registry.json').read_text())


def cached_rules(native_menu=False):
    from .item_id_conditional_context import enabled
    from . import jf_config
    return _cached_rules(native_menu, enabled(), jf_config.ITEM_ID_SHOP_FOOD_BUY is True,
                         jf_config.SHARED_ARMOR_POLICY is True, jf_config.ITEM_ID_SHOP_ARMOR_BUY is True)


@lru_cache(maxsize=16)
def _cached_rules(native_menu, conditional_branches, food_buy=False, shared_armor=False, armor_buy=False):
    registry = (_REGISTRY if not native_menu else dict(_REGISTRY, rules={
        'select_identify_target': _REGISTRY['rules']['select_identify_target']}))
    if not food_buy and not native_menu:
        registry = dict(registry, rules={k:v for k,v in registry['rules'].items()if k!='buy_food'})
    if not armor_buy and not native_menu:
        registry = dict(registry, rules={k:v for k,v in registry['rules'].items()if k!='buy_armor'})
    if shared_armor and not native_menu:
        wear = dict(registry['rules']['wear'], prerequisites=
                    'Exact offered public armor transition and access guards, shared with ordinary wearing. '
                    'Known noncursed armor or an explicitly permitted bounded unknown-armor risk; '
                    'unknown BUC/enchantment stay unknown. See shared_armor_transition.')
        registry = dict(registry, rules=dict(registry['rules'], wear=wear))
    if conditional_branches and not native_menu:
        from .item_id_conditional_context import QUOTE_IDENTIFY_RULE
        registry = dict(registry, rules=dict(registry['rules'], quote_identify_target=QUOTE_IDENTIFY_RULE))
    return ('Source-backed action mechanics registry (keys in decision_context.actions[].mechanics):\n'
            + json.dumps(registry, sort_keys=True, separators=(',', ':')))


def binding(action, items):
    family = action['action']
    keys = [family]
    gaps = []
    if family in ('read', 'quaff'):
        # identify_target is the subject to learn about, never the read resource.
        name = items.get(action.get('letter'), {}).get('known_type')
        keys.append(f'{family}:{name}')
    for key in keys:
        if key not in _REGISTRY['rules']:
            gaps.append(key)
    return {'registry_version': _REGISTRY['version'],
            'rule_keys': [key for key in keys if key in _REGISTRY['rules']],
            'uncovered_rule_keys': gaps,
            'bound_item_refs': {role: action[role] for role in
                ('letter', 'identify_target', 'target', 'paper', 'water', 'replace')
                if action.get(role) in items}}


def enrich(packet):
    items = {i['ref']: i for i in packet['items']}
    rows = packet['decision_context']['actions']
    for key, action in packet['legal_actions'].items():
        rows[key]['mechanics'] = binding(action, items)
        if action['action'] == 'apply_unicorn_horn':
            hp, maximum = packet['safety'].get('hp'), packet['safety'].get('hpmax')
            if type(hp) is int and type(maximum) is int and maximum > 0:
                rows[key]['public_eligibility'] = {
                    'source': 'bot_contract:_calm+item_id_horn.candidates',
                    'current_hitpoints': hp, 'maximum_hitpoints': maximum,
                    'minimum_hitpoints_from_calm_guard': (maximum + 1) // 2,
                    'full_hitpoints_required': False,
                    'eligible_hunger_states': [0, 1],
                    'other_guards_still_apply': True}
    return packet
