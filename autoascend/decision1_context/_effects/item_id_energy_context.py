"""Exact gain-energy branches from public status. NetHack3.6.7 potion.c1079-1108.

No expected utility, inferred BUC, casting need or action authority.
"""

def gain_energy_effect(item, status):
    if item.get('class') != 'potion' or item.get('known_type') != 'gain energy':
        return None
    buc = item.get('public_buc')
    if buc not in (None, 'blessed', 'uncursed', 'cursed'):
        return None
    energy, maximum = status.get('energy'), status.get('max_energy')
    if type(energy) is not int or type(maximum) is not int or not 0 <= energy <= maximum:
        return None
    branches = {}
    for b in (('blessed', 'uncursed', 'cursed') if buc is None else (buc,)):
        dice = {'blessed': 3, 'uncursed': 2, 'cursed': 1}[b]
        outcomes = []
        for roll in range(dice, 6 * dice + 1):
            delta = -roll if b == 'cursed' else roll
            newmax = max(0, maximum + delta)
            current = max(0, min(newmax, energy + 3 * delta))
            outcomes.append((newmax, current))
        branches[b] = {
            'resulting_max_energy_bounds': [min(o[0] for o in outcomes), max(o[0] for o in outcomes)],
            'resulting_current_energy_bounds': [min(o[1] for o in outcomes), max(o[1] for o in outcomes)]}
    return {'mechanics_key': 'quaff:gain_energy:3.6.7',
            'public_energy_before': energy, 'public_max_energy_before': maximum,
            'public_buc': buc, 'possible_buc_branches': branches}


def enrich_energy(packet):
    status = packet.get('environment', {}).get('inventory_preparation', {}).get('public_hero_status', {})
    items = {i['ref']: i for i in packet['items']}
    for key, action in packet['legal_actions'].items():
        if action['action'] != 'quaff':
            continue
        effect = gain_energy_effect(items.get(action.get('letter'), {}), status)
        if effect is not None:
            packet['decision_context']['actions'][key]['energy_effect'] = effect
    return packet
