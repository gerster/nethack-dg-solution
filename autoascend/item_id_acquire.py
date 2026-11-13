"""Reuse paid identify acquisition and bind its one selected carried target.

Mechanics: NetHack3.6.7 src/read.c:1482-1506; src/shk.c:1233ff.
Existing inventory._identify_purchase_offer/buy_identify own price, food reserve,
public goods, navigation, payment and inventory protocols. No blind purchasing.
"""
import json
from nle import nethack as nh
from . import jf_config
from .item import Item
from .item.consultation import facts, observation_state


def candidates(a, useful, executor=None):
    from .item_id_horn import identification_targets
    buc_prerequisites = identification_targets(a, executor) if executor is not None else set()
    offer = a.inventory._identify_purchase_offer()
    public = {f['ref']: f for f in facts(a)}
    result = []
    for item in a.inventory.items:
        ref = a.inventory.items.get_letter(item)
        f = public.get(ref)
        if (ref not in useful or not f or '.' in ref or item.shop_status != Item.NOT_SHOP
                or (item.category not in (nh.RING_CLASS, nh.AMULET_CLASS, nh.WAND_CLASS,
                                          nh.POTION_CLASS, nh.SCROLL_CLASS)
                    and ref not in buc_prerequisites)
                or (not (set(f['missing']) - {'buc'}) and ref not in buc_prerequisites)
                or f['known_empty']):
            continue
        if offer is not None:
            price, y, x, glyph = offer
            result.append(dict(action='buy_identify_target', y=int(y), x=int(x),
                               glyph=int(glyph), price=int(price), identify_target=ref))
        for _, y, x, glyph, _ in (a.inventory.item_id_shop_quote_candidates() if jf_config.ITEM_ID_QUOTE_CHAIN else []):
            possible = a.inventory.item_manager.possible_objects_from_glyph(glyph)
            if any(o.name == 'identify' for o in possible):
                result.append(dict(action='quote_identify_target', y=int(y), x=int(x),
                                   glyph=int(glyph), identify_target=ref))
    return result


def execute(a, plan, executor):
    from .item_id_horn import identification_targets
    ref = plan['identify_target']
    before = next((f for f in facts(a) if f['ref'] == ref), None)
    if before is None or plan not in candidates(a, {ref}, executor) or not executor._calm():
        return False
    buc_prerequisite = ref in identification_targets(a, executor)
    gold = int(a.blstats.gold)
    def receipt(stage, **kw):
        a.log('ITEM_ID chain ' + json.dumps(dict(stage=stage, plan=plan,
                                               step=int(a.step_count), **kw), sort_keys=True))
        from .item_id_plan_contract import record_progress
        record_progress(a, plan, stage, **kw)
    receipt('acquire_start', target_before=before, gold_before=gold)
    purchase = a.inventory._execute_identify_purchase()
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
    if (not paid or current != before or not executor._calm()
            or (buc_prerequisite and ref not in identification_targets(a, executor))):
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


def _binding(a, ref):
    item = next((i for i in a.inventory.items if a.inventory.items.get_letter(i) == ref), None)
    return None if item is None else (item.category, tuple(item.glyphs), item.count, item.shop_status)


def quote_identify(a, plan, executor):
    """Quote first; spend only through a freshly legal known-identify action."""
    from . import item_id_methods as methods
    from .item_id_horn import identification_targets
    ref = plan['identify_target']
    if plan not in candidates(a, {ref}, executor) or not executor._calm():
        return False
    buc_prerequisite = ref in identification_targets(a, executor)
    binding = _binding(a, ref)
    def receipt(stage, **kw):
        a.log('ITEM_ID chain ' + json.dumps(dict(stage=stage, plan=plan,
                                               step=int(a.step_count), **kw), sort_keys=True))
        from .item_id_plan_contract import record_progress
        record_progress(a, plan, stage, **kw)
    quote = {k: plan[k] for k in ('y', 'x', 'glyph')}
    quote['action'] = 'quote_shop_item'
    receipt('quote_start')
    quoted = methods.execute(a, quote)
    receipt('quote_result', information_gained=bool(quoted))
    types = a.inventory.item_manager.possible_objects_from_glyph(plan['glyph'])
    identified_scroll = len(types) == 1 and types[0].name == 'identify'
    if (not quoted or not identified_scroll or _binding(a, ref) != binding or not executor._calm()
            or (buc_prerequisite and ref not in identification_targets(a, executor))):
        receipt('followup_refused', reason='no new identify quote, target binding or calm changed')
        return bool(quoted)
    reads = [p for p in executor._candidate_actions()
             if p['action'] == 'read' and p.get('identify_target') == ref]
    if reads:
        legal = executor.executable([reads[0]])
        if len(legal) == 1:
            executor._deepseek_bound_state = observation_state(a)
            did = executor.execute(legal)
            receipt('owned_identify_result', executed=int(did))
        else:
            receipt('followup_refused', reason='owned identify read preflight refused')
        return bool(quoted)
    buys = [p for p in candidates(a, {ref}, executor) if p['action'] == 'buy_identify_target'
            and all(p[k] == plan[k] for k in ('y', 'x', 'glyph'))]
    if len(buys) == 1:
        did = execute(a, buys[0], executor)
        receipt('purchase_identify_result', information_gained=bool(did))
    else:
        receipt('followup_refused', reason='no matching guarded identify purchase')
    return bool(quoted)
