"""Conditional one-unit funding, not an automatic purchase or identification.

3.6.7 shk.c:2324-2370/3215-3253/3390-3431; existing paid-ID reserve
and safety gate retained. Public local quote only, no distant shop or credit.
"""
import json
from . import jf_config, item_id_food_trade as trade
from .item.references import ItemReference
from .item.consultation import observation_state


def _stock(a, e):
    if not (jf_config.ITEM_ID_ASSET_IDENTIFY is True and jf_config.ITEM_ID_PREPARATION is True
            and jf_config.ITEM_ID_NATIVE_INVENTORY is True and jf_config.ITEM_ID_PROVIDER == 'deepseek'
            and getattr(a.env, 'native_interface_enabled', False)):
        return None
    if (a.in_atom_operation or not e._calm() or any(a.last_observation['misc'])
            or (a.character.teleportitis and not a.character.teleport_control)):
        return None
    request = a.env.native_request()
    if not request or request['kind'] != 'command':return None
    stock = a.inventory._identify_local_stock_offer()
    if stock is None:return None
    price,y,x,glyph = stock
    receipt = a.inventory.__dict__.get('_shop_quotes', {}).get((a.current_level().key(),y,x))
    if not receipt or receipt['context'] != a.inventory.item_id_shop_quote_context():return None
    return stock


def candidates(a, e):
    stock = _stock(a,e)
    if stock is None:return []
    price,y,x,glyph = stock
    needed = int(price)+60-int(a.blstats.gold)
    if needed <= 0:return []  # Already funded: ordinary bound purchase suffices.
    result=[]
    for ref,item in trade._assets(a,e):
        # Generous sale ceiling, not income. Candle wear/water state/shop cash
        # and acceptance can reduce the actual offer; the native floor decides.
        base=getattr(item.object,'cost',None)
        if type(base)is not int or (base+1)//2 < needed:continue
        result.append(dict(action='fund_identify',letter=ref,y=int(y),x=int(x),
                           glyph=int(glyph),price=int(price),min_sale_offer=needed))
    return result


def context(a,e):
    plans=candidates(a,e)
    if not plans:return None
    return dict(available_actions=plans,actual_gold=int(a.blstats.gold),post_purchase_reserve=60,
                purpose='One sale must fund currently quoted local identify stock plus unchanged cash reserve. '
                        'It does not buy/read/identify; a fresh legal buy_identify_target decision must follow.',
                limits='Known sale asset is not necessarily expendable. Only actual native cash offer counts; '
                       'no credit, multiasset accumulation, assumed charges or future stock guarantee. '
                       'Compare an actual unresolved subject and decision enabled before sacrificing a resource.')


def execute(a,e,plan,snapshot):
    if plan not in candidates(a,e):return None
    item=next(i for i in a.inventory.items if a.inventory.items.get_letter(i)==plan['letter'])
    binding=ItemReference.capture(plan['letter'],item)
    before=int(a.blstats.gold);count=sum(i.count for i in a.inventory.items if binding.same_stack_kind(i))
    outcome=dict(action='fund_identify',stage='sale_started',gold_before=before,
                 verified_inventory_result=False,id_acquisition_complete=False,information_gained=False)
    a.inventory._sell_test(item,accept=True,min_offer=plan['min_sale_offer'])
    a.inventory.items.update(force=True)
    gain=int(a.blstats.gold)-before
    remaining=sum(i.count for i in a.inventory.items if binding.same_stack_kind(i))
    if gain<=0:
        a.inventory.get_items_below_me()
        owned=[i for i in a.inventory.items_below_me if trade._owned_recovery_match(binding,i)]
        if len(owned)==1 and owned[0].count==1:
            a.inventory.pickup(owned[0],1);a.inventory.items.update(force=True)
        outcome.update(stage='sale_refused',gold_gain=gain,
                       item_recovered=sum(i.count for i in a.inventory.items if binding.same_stack_kind(i))==count)
    else:
        outcome.update(stage='funding_observed',gold_gain=gain,units_sold=count-remaining,
                       verified_inventory_result=(gain>=plan['min_sale_offer'] and count-remaining==1),
                       actual_gold=int(a.blstats.gold),
                       reserve_after_quoted_purchase=int(a.blstats.gold)-plan['price'])
    # Never infer purchase/identification from cash. Receipt remains useful if
    # safety/stock changes after a real sale and the next action cannot proceed.
    outcome['public_after']=observation_state(a)
    a.log('ITEM_ID identify_funding '+json.dumps(dict(snapshot_id=snapshot,plan=plan,**outcome),sort_keys=True))
    return outcome
