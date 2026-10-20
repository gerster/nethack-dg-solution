"""Public capability descriptions, never a quote recommendation or executor.

Existing paths: item_id_acquire.quote_execute; inventory._identify_purchase_offer.
No native identity, object IDs, movement, RNG or commands are read/issued here.
"""
from nle import nethack as nh
from .item import Item


def describe(agent, objects):
    owned = []
    for item in agent.inventory.items:
        ref = agent.inventory.items.get_letter(item)
        if (ref and '.' not in ref and item.shop_status == Item.NOT_SHOP
                and len(item.glyphs) == 1):
            owned.append((ref, int(item.glyphs[0]), item.category))
    budget = max(0, int(agent.blstats.gold) - 60)
    result=[]
    for obj in objects:
        glyph=int(obj['glyph'])
        matches=sorted(ref for ref,g,_ in owned if g==glyph)
        scroll_matches=sorted(ref for ref,g,category in owned
                              if g==glyph and category==nh.SCROLL_CLASS)
        could_identify='identify' in obj['possible_types']
        paths=[]
        if matches:paths.append('price_evidence_for_matching_carried_appearance')
        if could_identify and scroll_matches:
            paths.append('try_owned_identify_read_if_quote_reveals_identify')
        if could_identify and budget>0:
            paths.append('try_guarded_identify_purchase_if_quote_reveals_identify')
        result.append({'position_yx':list(obj['position_yx']),
            'glyph':glyph,'matching_owned_refs':matches,
            'matching_owned_scroll_refs':scroll_matches,
            'conditional_followups':paths,
            'identify_purchase_budget_after_food_reserve':budget,
            'other_shop_item_purchase_or_use_supported':False,
            'limits':'Follow-ups remain conditional on a useful quote, fresh target/calm, ownership/read or purchase guards. Budget is necessary, not sufficient, for purchase. An empty path list supplies no current carried-resource or executable purchase/use path; future value is not asserted.'})
    return result
