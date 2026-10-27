"""Source-derived healing component at the supplied public HP and BUC.

NetHack 3.6.7 potion.c:993-1010,1162-1175. No ranking or action authority.
"""
from . import jf_config


def _components(name, status):
    sign = {'cursed': -1, 'uncursed': 0, 'blessed': 1}[status]
    if name == 'full healing':
        return 400, 400, 4 + 4 * sign
    low = 6 + 2 * sign
    high = low * (4 if name == 'healing' else 8)
    bonus = ((0 if status == 'cursed' else 1) if name == 'healing' else
             {'cursed': 0, 'uncursed': 2, 'blessed': 5}[status])
    return low, high, bonus


def healing_effect(safety, item):
    if item.get('class') != 'potion':
        return None
    name = item.get('known_type')
    if name not in ('healing', 'extra healing', 'full healing'):
        return None
    hp, maximum = safety.get('hp'), safety.get('hpmax')
    if type(hp) is not int or type(maximum) is not int or not 0 < hp <= maximum:
        return None
    buc = item.get('public_buc')
    if buc not in (None, 'cursed', 'uncursed', 'blessed'):
        return None
    missing = maximum - hp
    outcomes = []
    for status in (('cursed', 'uncursed', 'blessed') if buc is None else (buc,)):
        low, high, bonus = _components(name, status)
        outcomes.append((low > missing, high > missing,
                         bonus if low > missing else 0,
                         bonus if high > missing else 0))
    result = {'public_hp': [hp, maximum], 'missing_hp': missing, 'public_buc': buc,
            'overflow_possible_at_current_hp': any(o[1] for o in outcomes),
            'overflow_guaranteed_at_current_hp': all(o[0] for o in outcomes),
            'healing_component_max_hp_gain_bounds': [min(o[2] for o in outcomes),
                                                     max(o[3] for o in outcomes)]}
    if jf_config.ITEM_ID_HEALING_RESERVE_CONTEXT:
        branches = []
        for status in (('cursed', 'uncursed', 'blessed') if buc is None else (buc,)):
            low, high, bonus = _components(name, status)
            branches.append(dict(
                buc=status, healing_roll_bounds=[low, high],
                current_missing_hp_recovery_bounds=[min(low, missing), min(high, missing)],
                overflow_max_hp_bonus=bonus,
                overflow_at_every_positive_hp_with_current_hpmax=low > maximum - 1))
        result['reserve_comparison'] = dict(
            branches=branches, units_consumed_by_quaff=1,
            future_availability_guaranteed=False,
            limits='Healing component only, same displayed HP pool and maximum. '
                   'Every-positive-HP comparison is a mechanical counterfactual, '
                   'not a prediction of future HP, form, survival or action legality. '
                   'Cures and blessed full-healing level restoration are separate benefits.')
    return result


def add_healing_effects(packet):
    """Change only offered known-healing action rows; preserve other requests."""
    for row in packet.get('decision_context', {}).get('actions', {}).values():
        row.pop('healing_at_current_hp', None)
    items = {i['ref']: i for i in packet['items']}
    for key, action in packet['legal_actions'].items():
        if action['action'] != 'quaff':
            continue
        ref = action.get('letter')
        item = items.get(ref, {})
        effect = healing_effect(packet.get('safety', {}), item)
        if effect is None:
            continue
        context = packet.setdefault('decision_context', {
            'source': 'supplied_player_public_fields_only', 'actions': {}})
        row = context['actions'].setdefault(key, {
            'choice_key': key, 'action': 'quaff', 'inventory_ref': ref,
            'target': dict(item)})
        row['healing_at_current_hp'] = effect
    return packet
