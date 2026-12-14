"""Shared PUBLIC armor transition policy, not a hidden-state optimizer.

NetHack3.6.7 mkobj.c:992-1004; objects.c:341-455; mhitu.c:880-885;
trap.c:1033-1039; do_wear.c:1719-1724,2371-2384.
"""
import os

from . import jf_config, objects as O
from .item import Item


def enabled():
    return jf_config.SHARED_ARMOR_POLICY is True


def _worn(agent):
    return [i for i in agent.inventory.items if i.is_armor() and i.equipped]


def _ac(item):
    return max(item.ac_for_object(obj) for obj in item.objs) if item else 0


def _noncursed(agent, item):
    # Existing public text/category/pet observations; status UNKNOWN is never
    # silently treated as uncursed. No native engine diagnostic reads.
    from .item.consultation import public_buc
    ref = agent.inventory.items.get_letter(item) if item in agent.inventory.items else None
    if public_buc(agent, ref, item) in ('uncursed', 'blessed'):
        return True
    return bool(item.glyphs and (item.glyphs[0], ref) in getattr(agent, '_pet_ok', ()))


def assess(agent, item, incumbent=None):
    """Same legality/value boundary for ordinary selection and advisor wear.

    Permission is not a recommendation. MC/property trades remain advisor
    choices; strong plain unknown armor and a first hard helmet remain usable.
    The incumbent's actual public AC has NO new-item risk surcharge.
    """
    worn = _worn(agent)
    slot = item.objs[0].sub
    if incumbent is None:
        incumbent = next((i for i in worn if i is not item and i.objs[0].sub == slot), None)
    others = [i for i in worn if i is not incumbent and i is not item]
    mc_before = max((max(o.can for o in i.objs) for i in worn), default=0)
    mc_other = max((max(o.can for o in i.objs) for i in others), default=0)
    mc_after_min = max(mc_other, min(o.can for o in item.objs))
    old_ac, new_ac = _ac(incumbent), _ac(item)
    character = agent.character
    getter = getattr(character, 'known_passive_intrinsics', None)
    intrinsic = getter() if callable(getter) else set()
    from .character import Character
    if not callable(getter) and character.role == Character.VALKYRIE:
        intrinsic |= {'cold resistance', 'stealth'}
    powers = {o.power for i in others for o in i.objs if i.is_unambiguous()}
    other_powers = set(powers)
    if incumbent and incumbent.is_unambiguous():
        powers.add(incumbent.object.power)
    # Only public, identified powers count as new. A magical different name
    # alone is not a property (notably duplicate Valkyrie stealth).
    power = item.object.power if item.is_unambiguous() else 0
    duplicate_intrinsic = power == O.STEALTH and 'stealth' in intrinsic
    new_property = bool(power and power not in powers and not duplicate_intrinsic)
    old_power = incumbent.object.power if incumbent and incumbent.is_unambiguous() else 0
    lost_property = bool(old_power and old_power != power and old_power not in other_powers
                         and not (old_power == O.STEALTH and 'stealth' in intrinsic))
    def hard_helmet(i):
        # trap.c:1035 uses is_metallic(uarmh), not magical type or enchantment.
        return bool(i and all(o.sub == O.ARM_HELM and O.IRON <= o.metal <= O.MITHRIL for o in i.objs))
    physical_gain = hard_helmet(item) and not hard_helmet(incumbent)
    noncursed = _noncursed(agent, item)
    uncertain = not noncursed or item.modifier is None
    from . import item_id
    type_risk = item_id.armor_risk(item.objs, False)
    wear_identification = bool(jf_config.ARMOR_WEAR_ID and not item.is_unambiguous()
                               and noncursed and type_risk <= .05
                               and incumbent is None and new_ac <= 0)
    result = dict(schema='shared_public_armor_transition_v1',
                  ac_delta=new_ac-old_ac, ac_estimate_assumes_plus_zero=item.modifier is None,
                  incumbent_ac=old_ac, candidate_ac=new_ac,
                  armor_mc_before=mc_before, armor_mc_after_min=mc_after_min,
                  new_known_property=new_property, new_hard_helmet_protection=physical_gain,
                  known_property_lost=lost_property,
                  requires_strategy_choice=lost_property or mc_after_min < mc_before,
                  safe_empty_slot_wear_identification=wear_identification,
                  candidate_public_noncursed=noncursed, candidate_uncertain=uncertain,
                  covering_changed=slot in (O.ARM_CLOAK, O.ARM_SUIT, O.ARM_SHIRT),
                  refusal=None,
                  limits='Unknown enchantment is estimated at+0, not guaranteed. '
                         'Covering can protect underlying armor; it is not an automatic risk exemption. '
                         'Permission does not prove a beneficial outcome or authorize later commands.')
    def refuse(reason):
        result['refusal'] = reason
        return result
    if item.equipped:
        return refuse('already worn / wielded')
    if item.shop_status in (Item.UNPAID, Item.FOR_SALE):
        return refuse('armor must be owned before wearing')
    if item.status == Item.CURSED:
        return refuse('cursed')
    if type_risk > .05:
        return refuse('armor type has an unsafe harmful-property risk')
    if incumbent and incumbent.status == Item.CURSED:
        return refuse('slot holds cursed armor')
    if character.role == Character.MONK and slot == O.ARM_SUIT:
        return refuse('monk body armor penalty')
    from . import power as gear_power
    if jf_config.KEEP_MAGIC_BOOTS and item.is_unambiguous() and gear_power.never_wear(item):
        return refuse('reserved magical boots')
    items = agent.inventory.items
    main = items.main_hand
    if slot == O.ARM_SHIELD and main and getattr(main.objs[0], 'bi', False):
        return refuse('two-handed weapon blocks shield')
    if main and main.status == Item.CURSED:
        if slot == O.ARM_GLOVES or (slot in (O.ARM_SUIT, O.ARM_SHIRT) and getattr(main.objs[0], 'bi', False)):
            return refuse('welded weapon blocks armor access')
    if slot in (O.ARM_SUIT, O.ARM_SHIRT) and items.cloak and items.cloak.status == Item.CURSED:
        return refuse('a cursed cloak is worn over it')
    if slot == O.ARM_SHIRT and items.suit and items.suit.status == Item.CURSED:
        return refuse('a cursed suit is worn over it')
    if not item.is_unambiguous():
        if not (jf_config.ARMOR_WEAR_ID and noncursed and len({o.sub for o in item.objs}) == 1
                and item_id.armor_risk(item.objs, False) <= .05):
            return refuse('unidentified armor lacks safe public type/BUC evidence')
    elif not noncursed:
        if (jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_MUMMY_WRAP_GUARD_V1) \
                and item.object.name == 'mummy wrapping' and items.suit is None:
            return refuse('un-BUC-tested mummy wrapping with empty suit slot risks permanent body-armor curse lockout for 0 AC')
        if not (os.environ.get('JF_ARMOR_RISK') == '1' and not item.object.mgc):
            return refuse('unknown armor BUC has no supported risk allowance')
    benefit = mc_after_min > mc_before or new_property or physical_gain or wear_identification
    if incumbent and incumbent.modifier is None and uncertain and not benefit:
        return refuse('uncertain armour swap needs known current enchantment')
    # do_wear.c:1547-1585: curse prevents removal, not unknown enchantment.
    # A noncursed plain candidate may still roll worse AC; observe/reassess.
    modest_noncursed = (jf_config.NONCURSED_MODEST_ARMOR is True and noncursed
                        and item.is_unambiguous() and not item.object.mgc)
    minimum_gain = 1 if modest_noncursed else 2
    if uncertain and old_ac-new_ac < minimum_gain and not benefit:
        return refuse(f'uncertain armour swap lacks {minimum_gain} AC or a new MC/property benefit')
    if not uncertain and new_ac >= old_ac and not benefit:
        return refuse('armor has no marginal AC/MC/property benefit over current or empty slot')
    if agent.blstats.carrying_capacity == 0 and new_ac > old_ac and not benefit:
        return refuse('unburdened armor swap loses AC without a new MC/property benefit')
    return result


def blocked_by_cursed_armor(agent, item):
    """Public transition refusal, not a judgment that a future spare is useless."""
    return assess(agent, item)['refusal'] in (
        'slot holds cursed armor',
        'a cursed cloak is worn over it',
        'a cursed suit is worn over it',
    )


def select_armorset(inventory, candidates):
    """Conservative deterministic choice from the same permitted transitions.

    Keep worn gear as the explicit baseline. No removals are requested merely
    because an incumbent is cursed/negative; the recovery controller owns them.
    """
    agent = inventory.agent
    current = {i.objs[0].sub: i for i in _worn(agent)}
    best = [current.get(s) for s in range(O.ARM_NUM)]
    scores = [(-_ac(i), max((o.can for o in i.objs), default=0), 0) if i else (0, 0, 0)
              for i in best]
    for item in candidates:
        if not item.is_armor() or item.equipped:
            continue
        slot = item.objs[0].sub
        transition = assess(agent, item, current.get(slot))
        if transition['refusal']:
            continue
        if transition['requires_strategy_choice']:
            continue  # A fresh advisor choice, not a tuple tie-break, owns this trade.
        score = (-_ac(item), min(o.can for o in item.objs), int(
            transition['new_known_property'] or transition['safe_empty_slot_wear_identification']))
        if score > scores[slot]:
            best[slot], scores[slot] = item, score
    return best, [_ac(i) if i else 0 for i in best]


def enrich_packet(agent, packet):
    if not enabled():
        return
    by_ref = {agent.inventory.items.get_letter(i): i for i in agent.inventory.items}
    for key, action in packet['legal_actions'].items():
        if action['action'] == 'wear' and action.get('letter') in by_ref:
            packet['decision_context']['actions'][key]['shared_armor_transition'] = assess(
                agent, by_ref[action['letter']])
