"""Explicit food acquisition stages; model utility, native payment/ownership.

Existing affordability, shop access, teleport, capacity, quote and retry guards
remain. Information is not purchase; pickup is not eating. No hidden state.
"""
import json
import nle.nethack as nh
from . import jf_config as c
from .glyph import Hunger
from .item import Item,flatten_items
from .calm_ownership import recovery_ready
from .strategy import Strategy


def shop_ready(a):
    inv=a.inventory;b=a.blstats;lv=a.current_level()
    return (c.BUY_FOOD and b.gold>0 and b.hunger_state<Hunger.FAINTING
            and lv.shop_interior.any() and not inv._food_shop_busy()
            and inv.carried_nutrition()<c.BUY_FOOD_UNTIL
            and not any(i.shop_status==Item.UNPAID for i in flatten_items(inv.items))
            and not (c.SHOP_GUARD and a.character.teleportitis and not a.character.teleport_control))


def options(logic):
    a=logic.agent;inv=a.inventory;b=a.blstats;lv=a.current_level()
    if not recovery_ready(a):return []
    base=dict(level=list(map(int,lv.key())),position=[int(b.y),int(b.x)],gold=int(b.gold),
              hunger=int(b.hunger_state),charisma=int(b.charisma))
    out=[]
    def add(stage,details,effect):out.append(dict(base,stage=stage,details=details,effect=effect))
    def quote_details(target):
        y,x,glyph,_=target
        return dict(y=int(y),x=int(x),glyph=int(glyph))
    for index,item in enumerate(inv.items_below_me or []):
        if inv._calm_underfoot_food(_index=index) is not None:
            add('collect',dict(index=index,text=item.text,count=int(item.count)),
                'Pick up one unit of this owned floor food under existing capacity/type guards. Compare actual carried supply and weight; acquisition does not prove edibility, eating or hunger relief.')
    if not shop_ready(a):return out
    if c.SHOP_DROPDIG and inv._dig_stash is None and a._carries_digging_tool():
        spot=inv._dig_stash_spot()
        if spot is not None:add('stash_tools',dict(spot=list(map(int,spot))),
            'Existing bounded tool-stash preparation outside a shop that refused digging tools. Costs travel and temporary tool access; food purchase is not guaranteed. Restoring owned tools remains mandatory.')
    if a._carries_digging_tool():return out
    dis=a.bfs();offers=inv._food_for_sale(dis,_all=True)
    for _,y,x,name,price in offers:
        add('buy',dict(y=y,x=x,name=name,max_unit_price=float(price)),
            'Buy one unit of this exact known food, at no more than the shown unit price. Compare nutrition/price, travel, weight, existing food and unknown alternatives. Native executor rechecks arrival quote/cash, payment and ownership. Earlier hunger/Charisma quote is not current purchase authority.')
    if c.SHOP_FOOD_LOOK:
        quote=inv._unvisited_shop_food_target(dis)
        if quote is not None:add('quote',quote_details(quote),'Inspect this bound public top-item offer through the existing quote interface; no purchase or assumed complete pile knowledge.')
        refresh=inv._food_quote_refresh_target(dis)
        if refresh is not None:add('refresh_quote',quote_details(refresh),'Refresh this stale/unaffordable public food quote under current hunger/Charisma. A discount is unknown until observed; no purchase.')
        best=max(offers,key=lambda t:t[0]) if offers else None
        if c.FOOD_SHOP_PREPARE_MEAL:
            survey=inv._food_shop_survey_target(dis,best)
            if survey is not None:add('inspect',dict(y=int(survey[0]),x=int(survey[1]),glyph=int(a.glyphs[survey])),
                'Inspect this specific food square before deciding whether to spend the shopping budget. No purchase promise.')
        if not offers and inv.carried_nutrition()<1500 and b.gold>=20:
            looked=lv.__dict__.get('shop_food_looked',set())
            if len(looked)<30:
                for y,x in zip(*(lv.shop_interior & (lv.item_count>0)).nonzero()):
                    if ((y,x) in looked or dis[y,x]<0 or int(lv.shop_type[y,x]) not in inv._FOOD_SHOPS
                            or lv.__dict__.get('shop_food_retry_after',{}).get((y,x),-1)>b.time):continue
                    if any(i.category==nh.FOOD_CLASS and not i.price for i in (lv.items[y,x] or [])):
                        add('inspect',dict(y=int(y),x=int(x),glyph=int(a.glyphs[y,x])),
                            'Inspect this known unpriced food square through the existing safe lookup/arrival protocol. No automatic purchase follows.')
    # Helpers may nominate the same observation; don't offer duplicate stages.
    unique={json.dumps(p,sort_keys=True):p for p in out}
    return list(unique.values())


@Strategy.wrap
def execute(logic,spec):
    if spec not in options(logic):yield False
    yield True
    if spec not in options(logic):return
    a=logic.agent;inv=a.inventory;d=spec['details']
    from .item.consultation import inventory_snapshot,record_bot_receipt
    before=inventory_snapshot(a)
    if spec['stage']=='collect':
        try:inv.collect_calm_underfoot_food(_index=d['index']).run()
        finally:record_bot_receipt(a,'shared one-unit food acquisition',before,a.message or '')
        return
    outcome=None
    prior=getattr(a,'_haiku_item_transaction',False);a._haiku_item_transaction=True
    try:
        if spec['stage']=='buy':outcome=inv._purchase_food_target((0,d['y'],d['x'],d['name'],d['max_unit_price']),a.current_level(),max_price=d['max_unit_price'])
        elif spec['stage']=='stash_tools':inv._drop_dig_tools(*d['spot'])
        elif spec['stage'] in ('quote','refresh_quote'):
            y,x,glyph=d['y'],d['x'],d['glyph']
            key=(tuple(spec['level']),y,x,glyph,spec['hunger'],spec['charisma'])
            target=(y,x,glyph,key)
            (inv._inspect_shop_food_offer if spec['stage']=='quote' else inv._refresh_food_quote)(target)
        else:inv._look_at_shop_food(d['y'],d['x'])
        if outcome == 'deferred_route_unavailable':
            owner=logic.__dict__.get('_calm_policy')
            if owner is not None:owner.executor_status=outcome
    finally:
        a._haiku_item_transaction=prior
        record_bot_receipt(a,'shared food acquisition '+spec['stage'],before,a.message or '')
        a.log('CALM_ACQUIRE receipt '+json.dumps(dict(choice=spec,status=outcome or 'native_return_or_interruption_ungraded',message=a.message,
              gold_after=int(a.blstats.gold),limits='Native return/public receipt, not proof of buying, ownership, eating or future access.'),sort_keys=True))


def candidates(logic):
    return [('food_acquire_'+str(n),json.dumps(p,sort_keys=True),execute(logic,p)) for n,p in enumerate(options(logic))]
