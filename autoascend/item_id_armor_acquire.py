"""Public single-armor purchase prerequisite, never an automatic wear decision.

Reuse Inventory.pickup/pay_or_drop_unpaid: NetHack3.6.7 pickup.c:1392-1534,
shk.c:1605-1673. Counterfactual wearing uses the ordinary shared armor policy.
"""
import copy
import hashlib
import json
import math
from nle import nethack as nh
from . import equipment_policy, jf_config
from .item import Item
from .item.utils import flatten_items


def _safe(a, executor):
    if not (jf_config.ITEM_ID_SHOP_ARMOR_BUY is True
            and jf_config.ITEM_ID_PREPARATION is True
            and jf_config.ITEM_ID_PROVIDER == 'deepseek'
            and jf_config.ITEM_ID_NATIVE_INVENTORY is True
            and equipment_policy.enabled()):
        return False
    bl, inv = a.blstats, a.inventory
    old = getattr(inv, '_previous_blstats', None)
    here = (*a.current_level().key(), int(bl.y), int(bl.x))
    if (a.in_atom_operation or not executor._calm() or any(a.last_observation['misc'])
            or a.character.prop.blind or a.character.prop.hallu or a.character.prop.polymorph
            or int(a.last_observation['blstats'][nh.NLE_BL_CONDITION]) & nh.BL_MASK_LEV
            or (a.character.teleportitis and not a.character.teleport_control)
            or getattr(a, '_shop_debt', False) or int(bl.carrying_capacity) != 0
            or inv.items.free_slots() <= 0 or old is None
            or (old.dungeon_number, old.level_number, old.y, old.x) != here
            or inv.items_below_me is None or inv.letters_below_me is None
            or any(i.shop_status == Item.UNPAID for i in flatten_items(inv.items))):
        return False
    request = a.env.native_request()
    return bool(request and request.get('kind') == 'command'
                and a.current_level().shop_interior[bl.y, bl.x]
                and inv.unreachable_items_until.get(inv._here(), 0) <= bl.time)


def _rows(a, executor):
    if not _safe(a, executor):
        return []
    bl, inv = a.blstats, a.inventory
    # Same conservative public capacity bound as bounded ground acquisition.
    cap = max(0, min(1000, (int(bl.strength_percentage)+int(bl.constitution))*25+50)-200)
    bound = getattr(a, '_cap_bound', None)
    if bound is not None and bl.time < bound[1]:
        cap = min(cap, int(bound[0]))
    if bl.time < getattr(a, '_squeeze_cap_until', -1):
        cap = min(cap, 550)
    rows = []
    for index, item in enumerate(inv.items_below_me):
        if (not item.is_armor() or not item.is_unambiguous() or item.count != 1
                or item.shop_status != Item.FOR_SALE or not item.price):
            continue
        price = math.ceil(item.price)
        if price <= 0 or price > int(bl.gold) or inv.items.total_weight+item.weight() > cap:
            continue
        owned = copy.copy(item)
        owned.shop_status = Item.NOT_SHOP
        transition = equipment_policy.assess(a, owned)
        if transition['refusal'] is not None:
            continue
        row = dict(index=index, text=item.text, known_type=item.object.name,
                   glyphs=list(map(int, item.glyphs)), count=1, price=price,
                   position=list(map(int, (*a.current_level().key(), bl.y, bl.x))),
                   status=item.status, modifier=item.modifier, weight=int(item.weight()),
                   conditional_owned_transition=transition)
        row['ground_ref'] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        rows.append(row)
    # No public identity strong enough to distinguish identical floor units.
    return [r for r in rows if sum(r['text']==s['text'] and r['glyphs']==s['glyphs'] for s in rows)==1]


def candidates(a, executor):
    return [dict(action='buy_armor', ground_ref=r['ground_ref'], max_price=r['price'])
            for r in _rows(a, executor)]


def context(a, executor):
    return dict(offers=_rows(a, executor), gold_available=int(a.blstats.gold),
                limits='Current-square single-unit purchase only. Permission is not advice to buy. '
                       'After payment, ownership must be verified and wearing reconsidered. '
                       'Unknown BUC/enchantment remain unknown; armor can be cursed or worse than forecast. '
                       'Compare food, other purchases, weight, future upgrades and available identification. '
                       'No selling, travel, automatic wearing or guarantee of later consultation.')


def execute(a, executor, plan):
    if plan not in candidates(a, executor):
        return None
    row = next(r for r in _rows(a, executor) if r['ground_ref']==plan['ground_ref'])
    inv = a.inventory
    target = inv.items_below_me[row['index']]
    # Armor does not stack. Capture all old public inventory addresses so a
    # pre-existing same-type spare cannot masquerade as the purchased unit.
    before = {inv.items.get_letter(i) for i in inv.items}
    gold = int(a.blstats.gold)
    inv.pickup(target, 1)
    inv.pay_or_drop_unpaid(max_total=plan['max_price'])
    inv.items.update(force=True)
    acquired = [i for i in inv.items if inv.items.get_letter(i) not in before
                and i.is_armor() and i.is_unambiguous() and i.object.name==row['known_type']
                and i.shop_status==Item.NOT_SHOP and i.status==row['status']
                and i.modifier==row['modifier'] and sorted(map(int,i.glyphs))==sorted(row['glyphs'])]
    cost = gold-int(a.blstats.gold)
    ok = (len(acquired)==1 and 0 < cost <= plan['max_price']
          and not any(i.shop_status==Item.UNPAID for i in flatten_items(inv.items)))
    return dict(action='buy_armor', stage='armor_owned' if ok else 'purchase_unverified',
                armor_type=row['known_type'], actual_cost=cost, verified_inventory_result=ok,
                owned_ref=inv.items.get_letter(acquired[0]) if ok else None,
                equipment_objective_complete=False, fresh_wear_decision_required=ok)
