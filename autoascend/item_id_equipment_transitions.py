"""Public incremental armor effects; no equipment ranking or new commands.

NetHack3.6.7 hack.c:3082-3097 counts all carried armor, worn or not.
haiku_items.py's wear backend removes/re-equips layers without dropping them.
MC ranges reuse supplied armor-removal counterfactuals, not hidden properties.
"""
from . import jf_config


def enabled():
    value = jf_config.ITEM_ID_EQUIPMENT_TRANSITION_CONTEXT
    if type(value) is not bool:
        raise ValueError('Invalid equipment transition context flag')
    return value


def _mc_range(value):
    if (not isinstance(value, list) or len(value) != 2
            or any(type(v) is not int or not 0 <= v <= 3 for v in value)
            or value[0] > value[1]):
        return None
    return list(value)


def enrich(packet):
    if not enabled():
        return
    items = {i['ref']: i for i in packet.get('items', [])}
    comparisons = packet.get('environment', {}).get('inventory_preparation', {}).get('public_armor_comparisons', [])
    rows = packet.get('decision_context', {}).get('actions', {})
    for key, action in packet.get('legal_actions', {}).items():
        if action.get('action') != 'wear' or key not in rows:
            continue
        ref = action.get('letter')
        if not isinstance(ref, str) or len(ref) != 1 or items.get(ref, {}).get('class') != 'armor':
            continue  # Bag extraction changes the carrying situation separately.
        matches = [r for r in comparisons if r.get('ref') == ref]
        if len(matches) != 1:
            continue
        replacement = matches[0]
        old_ref = replacement.get('replaces_ref')
        if (replacement.get('worn') is not False or replacement.get('replacement_unknown') is not False
                or not isinstance(old_ref, str) or len(old_ref) != 1 or old_ref == ref
                or items.get(old_ref, {}).get('class') != 'armor'):
            continue
        old_matches = [r for r in comparisons if r.get('ref') == old_ref]
        if (len(old_matches) != 1 or old_matches[0].get('worn') is not True
                or type(replacement.get('slot')) is not int
                or old_matches[0].get('slot') != replacement.get('slot')):
            continue
        incumbent = old_matches[0]
        removal = incumbent.get('removal_effect')
        if not isinstance(removal, dict):
            removal = {}
        before_mc = _mc_range(removal.get('armor_only_mc_range_before'))
        other_mc = _mc_range(removal.get('armor_only_mc_range_after'))
        new_mc = replacement.get('armor_mc')
        after_mc = ([max(v, new_mc) for v in other_mc]
                    if other_mc is not None and type(new_mc) is int and 0 <= new_mc <= 3
                    else None)
        rows[key]['equipment_transition'] = {
            'schema': 'public_armor_swap_effect_v1',
            'incumbent_ref': old_ref, 'replacement_ref': ref,
            'carried_refs_before': [old_ref, ref],
            'carried_refs_after_success': [old_ref, ref],
            'worn_ref_before': old_ref, 'worn_ref_after_success': ref,
            'inventory_refs_dropped_by_this_action': [],
            'carried_mass_delta_from_equipping_alone': 0,
            'ac_delta_if_equipped': replacement.get('ac_delta_if_worn'),
            'ac_estimate_assumes_plus_zero': replacement.get('ac_estimate_assumes_plus_zero'),
            'replacement_enchantment': replacement.get('enchantment'),
            'armor_only_mc_range_before': before_mc,
            'armor_only_mc_range_after_success': after_mc,
            # mhitu.c:963-978,1053-1096 gates selected contact effects;
            # mcastu.c:317-328 uses Antimagic, not armor MC, for spells.
            # This is scope, not a total defense estimate or armor ranking.
            'magic_cancellation_scope': {
                'selected_contact_special_effects': True,
                'general_physical_damage_reduction': False,
                'general_spell_damage_reduction': False,
                'equivalent_to_magic_resistance': False,
                'equivalent_to_reflection': False,
                'total_effective_mc_supplied': False,
            },
            'carrying_capacity_change': None,
        }
