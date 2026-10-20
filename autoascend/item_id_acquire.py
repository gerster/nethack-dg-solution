"""Reuse paid identify acquisition and bind its one selected carried target.

Mechanics: NetHack3.6.7 src/read.c:1482-1506; src/shk.c:1233ff.
Existing inventory._identify_purchase_offer/buy_identify own price, food reserve,
public goods, navigation, payment and inventory protocols. No blind purchasing.
"""
import json
from nle import nethack as nh
from .item import Item
from .item.consultation import facts, observation_state


def candidates(a, useful):
    offer = a.inventory._identify_purchase_offer()
    if offer is None:
        return []
    price, y, x, glyph = offer
    public = {f['ref']: f for f in facts(a)}
    result = []
    for item in a.inventory.items:
        ref = a.inventory.items.get_letter(item)
        f = public.get(ref)
        if (ref not in useful or not f or '.' in ref or item.shop_status != Item.NOT_SHOP
                or item.category not in (nh.RING_CLASS, nh.AMULET_CLASS, nh.WAND_CLASS,
                                         nh.POTION_CLASS, nh.SCROLL_CLASS)
                or not (set(f['missing']) - {'buc'}) or f['known_empty']):
            continue
        result.append(dict(action='buy_identify_target', y=int(y), x=int(x),
                           glyph=int(glyph), price=int(price), identify_target=ref))
    return result


def execute(a, plan, executor):
    ref = plan['identify_target']
    before = next((f for f in facts(a) if f['ref'] == ref), None)
    if before is None or plan not in candidates(a, {ref}) or not executor._calm():
        return False
    gold = int(a.blstats.gold)
    def receipt(stage, **kw):
        a.log('ITEM_ID chain ' + json.dumps(dict(stage=stage, plan=plan,
                                               step=int(a.step_count), **kw), sort_keys=True))
    receipt('acquire_start', target_before=before, gold_before=gold)
    purchase = a.inventory.buy_identify()
    if not purchase.check_condition():
        return False
    purchase.run()
    a.inventory.items.update(force=True)
    owned = [i for i in a.inventory.items if i.category == nh.SCROLL_CLASS
             and i.is_unambiguous() and i.object.name == 'identify'
             and i.shop_status == Item.NOT_SHOP]
    from .item.utils import flatten_items
    unpaid = any(i.shop_status == Item.UNPAID for i in flatten_items(a.inventory.items))
    paid = bool(owned) and gold - int(a.blstats.gold) == plan['price'] and not unpaid
    receipt('acquire_result', owned_scrolls=[a.inventory.items.get_letter(i) for i in owned],
            gold_after=int(a.blstats.gold), paid=paid)
    current = next((f for f in facts(a) if f['ref'] == ref), None)
    if not paid or current != before or not executor._calm():
        receipt('identify_refused', reason='ownership, target binding or calm changed')
        return False
    read = dict(action='read', letter=a.inventory.items.get_letter(owned[0]), identify_target=ref)
    legal = executor.executable([read])
    if len(legal) != 1:
        receipt('identify_refused', reason='fresh read preflight refused')
        return False
    executor._deepseek_bound_state = observation_state(a)
    did = executor.execute(legal)
    after = next((f for f in facts(a) if f['ref'] == ref), None)
    gained = bool(did and after and set(after['missing']) < set(before['missing']))
    receipt('identify_result', target_before=before, target_after=after,
            executed=int(did), information_gained=gained)
    return gained
