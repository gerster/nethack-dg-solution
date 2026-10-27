"""Experimental public conditional inventory liquidation for adjacent shop food.

Reuse existing sale/quote/pickup/payment protocols. NetHack3.6.7 shk.c:1623,
3215-3253,3390-3408; objects.c:756-782. No private stock, credit or nutrition.
"""
import copy
import json
import math
import re
from nle import nethack as nh
from . import jf_config
from .haiku_items import HaikuItems
from .item import Item
from .item.references import ItemReference
from .item.consultation import observation_state
from .item.utils import flatten_items


def _gate(a, executor):
    if not (jf_config.ITEM_ID_SHOP_FOOD_TRADE is True and jf_config.ITEM_ID_PREPARATION is True
            and jf_config.ITEM_ID_PROVIDER == 'deepseek' and jf_config.ITEM_ID_NATIVE_INVENTORY is True):
        return False
    if (a.in_atom_operation or not executor._calm() or any(a.last_observation['misc'])
            or a.character.prop.blind or a.character.prop.hallu or a.character.prop.polymorph
            or (a.character.teleportitis and not a.character.teleport_control)
            or getattr(a, '_shop_debt', False)):
        return False
    if any(i.shop_status == Item.UNPAID for i in flatten_items(a.inventory.items)):
        return False
    request = a.env.native_request()
    level, bl = a.current_level(), a.blstats
    return bool(request and request.get('kind') == 'command'
                and level.shop_interior[bl.y, bl.x] and int(bl.hunger_state) < 4
                and a.inventory.carried_nutrition() < 800)


def _squares(a):
    bl, level = a.blstats, a.current_level()
    for y, x in [(int(bl.y), int(bl.x)), *a.neighbors(bl.y, bl.x, shuffle=False)]:
        glyph = int(a.glyphs[y, x])
        # display.h:385-392,427-429 includes monster-body glyphs as objects.
        # This trade only buys BUY_FOOD_NUTRITION stock, never corpses.
        if (level.shop_interior[y, x] and nh.glyph_is_object(glyph)
                and not nh.glyph_is_body(glyph)
                and ord(nh.objclass(nh.glyph_to_obj(glyph)).oc_class) == nh.FOOD_CLASS
                and any(o.name in a.inventory.BUY_FOOD_NUTRITION
                        for o in a.inventory.item_manager.possible_objects_from_glyph(glyph))):
            yield int(y), int(x), glyph


def _offer(a, y, x, glyph):
    bl, level = a.blstats, a.current_level()
    offer = a.inventory.__dict__.get('_shop_food_offers', {}).get((level.key(), y, x))
    if (not offer or offer['glyph'] != glyph or int(a.glyphs[y, x]) != glyph
            or offer['context'] != (int(bl.hunger_state), int(bl.charisma))
            or not 0 <= int(bl.time)-offer['t'] < 100):
        return None
    item = offer['item']
    if (item.shop_status != Item.FOR_SALE or item.status == Item.CURSED or not item.is_unambiguous()
            or item.object.name not in a.inventory.BUY_FOOD_NUTRITION or not item.price):
        return None
    return item


def _assets(a, executor):
    for item in a.inventory.items:
        ref = a.inventory.items.get_letter(item)
        # objects.c:711-719: unique invocation tools are not artifacts.
        # Public known resources only; no equipped gear, containers, artifacts
        # named by the player, food, gold, weapons or unidentified sale guesses.
        if (len(ref) != 1 or item.equipped or not item.is_unambiguous()
                or item.shop_status != Item.NOT_SHOP or item.is_possible_container()
                or item.object.name in ('Bell of Opening', 'Candelabrum of Invocation')
                or item.naming or re.match(r'^the\b', item.text or '', re.I)
                or item.category not in (nh.POTION_CLASS, nh.SCROLL_CLASS, nh.TOOL_CLASS)):
            continue
        # Reuse the existing rescue-resource and missile preservation guard.
        # Strategic resource value otherwise belongs to the advisor, not a
        # hardcoded object-detection/towel sale policy.
        if HaikuItems._refuse(executor, 'put_in', item) is None:
            yield ref, item


def candidates(a, executor):
    if not _gate(a, executor):
        return []
    assets = list(_assets(a, executor))
    result = []
    for y, x, glyph in _squares(a):
        food = _offer(a, y, x, glyph)
        if food is None:
            if not assets:
                continue
            result.append(dict(action='quote_food_for_trade', y=y, x=x, glyph=glyph))
            continue
        ceiling = math.ceil(food.price / max(1, food.count))
        shortfall = ceiling-int(a.blstats.gold)
        if shortfall <= 0:
            if jf_config.ITEM_ID_SHOP_FOOD_BUY is True:
                result.append(dict(action='buy_food', food_y=y, food_x=x,
                                   food_glyph=glyph, max_food_price=ceiling))
            continue
        for ref, _ in assets:
            result.append(dict(action='sell_for_food', letter=ref, food_y=y, food_x=x,
                               food_glyph=glyph, max_food_price=ceiling, min_sale_offer=shortfall))
    return result


def context(a, executor):
    plans = candidates(a, executor)
    offers = []
    for y, x, glyph in _squares(a) if _gate(a, executor) else []:
        food = _offer(a, y, x, glyph)
        if food is not None:
            offers.append(dict(y=y, x=x, glyph=glyph, text=food.text,
                               known_type=food.object.name, count=food.count,
                               unit_price_ceiling=math.ceil(food.price/max(1, food.count)),
                               nominal_full_unit_nutrition=a.inventory.BUY_FOOD_NUTRITION[food.object.name]))
    if jf_config.ITEM_ID_SHOP_FOOD_BUY is True:
        for offer in offers:
            offer['single_unit_affordable'] = offer['unit_price_ceiling'] <= int(a.blstats.gold)
    result = dict(food_offers=offers, quote_targets=[p for p in plans if p['action']=='quote_food_for_trade'],
                gold_available=int(a.blstats.gold),
                sellable_refs=[ref for ref, _ in _assets(a, executor)] if _gate(a, executor) else [],
                conditional_trade_available=any(p['action']=='sell_for_food'for p in plans),
                limits='Actual adjacent quotes only. Sale income unknown until native offer. Sale may succeed while purchase later refuses; nominal food nutrition is not guaranteed intake. Consider lost item utility and keeping reserves. Never assume unknown charges or BUC.')
    if jf_config.ITEM_ID_SHOP_FOOD_BUY is True:
        result['buy_targets'] = [p for p in plans if p['action']=='buy_food']
    return result


def _owned_recovery_match(binding, item):
    # shk.c:3274-3284 / objnam.c:1283: sale refusal leaves owned merchandise marked "no charge".
    # Compare only that public display suffix; preserve every other binding.
    if item.shop_status != Item.NOT_SHOP:
        return False
    candidate = copy.copy(item)
    candidate.text = re.sub(r' \(no charge\)$', '', item.text or '')
    return binding.same_stack_kind(candidate)


def execute(a, executor, plan, snapshot_id):
    if plan not in candidates(a, executor):
        return None
    def receipt(stage, **kw):
        a.log('ITEM_ID food_trade_stage '+json.dumps(dict(snapshot_id=snapshot_id, plan=plan,
                   stage=stage, public_after=observation_state(a), **kw), sort_keys=True))
    inv, level = a.inventory, a.current_level()
    if plan['action'] == 'quote_food_for_trade':
        y, x, glyph = plan['y'], plan['x'], plan['glyph']
        key = (level.key(), y, x, glyph, int(a.blstats.hunger_state), int(a.blstats.charisma))
        ok = inv._inspect_shop_food_offer((y, x, glyph, key))
        receipt('food_quote', information_gained=bool(ok))
        return dict(action=plan['action'], information_gained=bool(ok), verified_inventory_result=None)
    food = _offer(a, plan['food_y'], plan['food_x'], plan['food_glyph'])
    if plan['action'] == 'buy_food':
        return _purchase(a, executor, plan, food.object.name, level, receipt,
                         dict(action='buy_food', stage='purchase_refused', verified_inventory_result=False))
    target = next(i for i in inv.items if inv.items.get_letter(i) == plan['letter'])
    binding = ItemReference.capture(plan['letter'], target)
    count = sum(i.count for i in inv.items if binding.same_stack_kind(i))
    gold = int(a.blstats.gold)
    food = _offer(a, plan['food_y'], plan['food_x'], plan['food_glyph'])
    food_name = food.object.name
    receipt('sale_start', gold_before=gold)
    inv._sell_test(target, accept=True, min_offer=plan['min_sale_offer'])
    inv.items.update(force=True)
    remaining = sum(i.count for i in inv.items if binding.same_stack_kind(i))
    gain = int(a.blstats.gold)-gold
    if gain <= 0:
        inv.get_items_below_me()
        owned = [i for i in inv.items_below_me if _owned_recovery_match(binding, i)]
        if len(owned) == 1 and owned[0].count == 1:
            inv.pickup(owned[0], 1)
            inv.items.update(force=True)
        recovered = sum(i.count for i in inv.items if binding.same_stack_kind(i)) == count
        receipt('sale_refused', item_recovered=recovered, gold_gain=gain)
        return dict(action=plan['action'], stage='sale_refused', item_recovered=recovered,
                    gold_gain=gain, verified_inventory_result=False)
    receipt('sale_result', gold_gain=gain, units_removed=count-remaining)
    result = dict(action=plan['action'], stage='sale_complete_purchase_refused',
                  gold_gain=gain, units_sold=count-remaining, verified_inventory_result=False)
    if (gain < plan['min_sale_offer'] or remaining != count-1 or not _gate(a, executor)
            or a.current_level() is not level):
        result['refusal_reason'] = 'sale_postcondition_or_safety_changed'
        receipt(result['stage'], **{k:v for k,v in result.items()if k!='stage'})
        return result
    return _purchase(a, executor, plan, food_name, level, receipt, result)


def _purchase(a, executor, plan, food_name, level, receipt, result):
    # NetHack3.6.7 shk.c:3390-3408: hunger can change the arrival price.
    # Reuse the proven sale-chain's bounded pickup/payment/ownership checks.
    inv = a.inventory
    def refuse(reason):
        result['refusal_reason'] = reason
        receipt(result['stage'], **{k:v for k,v in result.items() if k != 'stage'})
        return result
    # One already-observed adjacent square; do not dispatch unbounded travel.
    y, x = plan['food_y'], plan['food_x']
    if (int(a.blstats.y), int(a.blstats.x)) != (y, x):
        a.move(y, x)
    if not _gate(a, executor) or a.current_level() is not level or (int(a.blstats.y), int(a.blstats.x)) != (y, x):
        return refuse('arrival_or_safety_changed')
    inv.get_items_below_me()
    foods = [i for i in inv.items_below_me if i.shop_status == Item.FOR_SALE and i.status != Item.CURSED
             and i.is_unambiguous() and i.object.name == food_name
             and plan['food_glyph'] in i.glyphs]
    if len(foods) != 1 or not foods[0].price:
        return refuse('food_quote_unavailable')
    price = math.ceil(foods[0].price/max(1, foods[0].count))
    if price > plan['max_food_price'] or price > int(a.blstats.gold):
        return refuse('current_price_exceeds_bound_or_cash')
    before_food = sum(i.count for i in inv.items if i.is_unambiguous()and i.object.name == food_name and i.shop_status == Item.NOT_SHOP)
    pay_gold = int(a.blstats.gold)
    inv.pickup(foods[0], 1)
    inv.pay_or_drop_unpaid(max_total=plan['max_food_price'])
    inv.items.update(force=True)
    owned_food = sum(i.count for i in inv.items if i.is_unambiguous()and i.object.name == food_name and i.shop_status == Item.NOT_SHOP)
    cost = pay_gold-int(a.blstats.gold)
    ok = (owned_food == before_food+1 and 0 < cost <= plan['max_food_price']
          and not any(i.shop_status == Item.UNPAID for i in flatten_items(inv.items)))
    result.update(stage='food_owned'if ok else'purchase_unverified', actual_food_cost=cost,
                  food_type=food_name, verified_inventory_result=ok)
    receipt(result['stage'], **{k:v for k,v in result.items()if k!='stage'})
    return result
