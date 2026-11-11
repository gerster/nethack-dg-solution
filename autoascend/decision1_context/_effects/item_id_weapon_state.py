"""Bind preparation to the player-public weapon slot, not weapon ownership.

NetHack3.6.7 objnam.c:1203-1235 distinguishes wielded inventory from carried
and alternate/quivered items. Native player-public slots supply the same fact.
No commands, weapon ranking, extra observations, or execution permissions.
"""
from . import jf_config


def enabled():
    value = jf_config.ITEM_ID_WEAPON_STATE_CONTEXT
    if type(value) is not bool:
        raise ValueError('Invalid weapon state context flag')
    return value


def _native_state(packet):
    native = packet.get('environment', {}).get('native_inventory')
    unknown = dict(status='unknown', active_weapon_ref=None, active_weapon=None)
    if (not isinstance(native, dict) or native.get('source') != 'native_player_public_v1'
            or native.get('available') is False
            or not isinstance(native.get('items'), list)
            or not isinstance(native.get('session'), str) or not native['session']
            or any(type(native.get(k)) is not int or native[k] < 1 for k in ('revision', 'sequence'))):
        return unknown, {}
    items = {}
    slots = {'weapon', 'alternate_weapon', 'quiver', 'body', 'cloak', 'helmet',
             'shield', 'gloves', 'boots', 'shirt', 'amulet', 'left_ring', 'right_ring', 'eyewear'}
    for item in native['items']:
        if (not isinstance(item, dict) or not isinstance(item.get('ref'), str)
                or len(item['ref']) != 1 or item['ref'] in items
                or not isinstance(item.get('slots'), list)
                or any(not isinstance(slot, str) or slot not in slots for slot in item['slots'])
                or len(item['slots']) != len(set(item['slots']))
                or not isinstance(item.get('display'), str)):
            return unknown, {}
        items[item['ref']] = item
    wielded = [i for i in items.values() if 'weapon' in i['slots']]
    if len(wielded) > 1:
        return unknown, {}
    active = wielded[0] if wielded else None
    return dict(status='wielding' if active else 'empty',
                active_weapon_ref=active['ref'] if active else None,
                active_weapon=dict(ref=active['ref'], text=active['display']) if active else None), items


def enrich(packet):
    if not enabled():
        return
    actions = packet.get('legal_actions', {})
    if not any(a.get('action') == 'wield' for a in actions.values()):
        return
    state, native_items = _native_state(packet)
    state.update(schema='public_active_weapon_v1', source='fresh_supplied_native_public_slots',
                 limits='Empty means no active weapon slot in this supplied snapshot; unknown is not empty. '
                        'Carried, designated main weapon, alternate weapon and quiver do not establish wielding. '
                        'This describes the present, not a future guarantee or a weapon ranking.')
    packet.setdefault('decision_context', {})['active_weapon_state'] = state
    rows = packet['decision_context'].get('actions', {})
    for key, action in actions.items():
        if action.get('action') != 'wield' or key not in rows:
            continue
        ref = action.get('letter')
        known = state['status'] != 'unknown' and ref in native_items
        current = state['active_weapon_ref'] == ref if known else None
        rows[key]['weapon_transition'] = dict(
            schema='public_wield_transition_v1', target_ref=ref,
            target_currently_wielded=current,
            target_public_slots_before=list(native_items[ref]['slots']) if known else None,
            active_weapon_status_before=state['status'],
            active_weapon_ref_before=state['active_weapon_ref'],
            active_weapon_ref_after_success=ref,
            changes_active_weapon_if_successful=not current if known else None,
            limits='Conditional on a successful fresh legal wield; no pickup/drop, damage estimate, '
                   'combat command, automatic choice or execution receipt. Verify actual slot afterward.')
