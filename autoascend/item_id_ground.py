"""Bounded current-square pickup, public cached observations only.

Port Inventory.pickup: hack.c2659-2675; pickup.c505-506,575-583,1392-1534.
No navigation, new observations during preparation, or combat reservation.
"""
import hashlib,json
from nle import nethack as nh
from . import jf_config
from .glyph import G
from .item import Item

THROWABLES=frozenset(('flint stone','dagger','orcish dagger','elven dagger','dart','shuriken'))
FOOD=frozenset(('food ration','cram ration','lembas wafer','C-ration','K-ration','pancake','fortune cookie','slime mold','apple','pear','orange','banana','melon','carrot','cream pie','candy bar'))
def _hash(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def context(a):
    if not (jf_config.ITEM_ID_PREPARATION and jf_config.ITEM_ID_GROUND_PICKUP):return None
    inv=a.inventory;bl=a.blstats;lv=a.current_level();y,x=int(bl.y),int(bl.x)
    old=getattr(inv,'_previous_blstats',None)
    here=[int(v)for v in (*lv.key(),y,x)]
    valid=(old is not None and (int(old.dungeon_number),int(old.level_number),int(old.y),int(old.x))==tuple(here)
           and inv.items_below_me is not None and inv.letters_below_me is not None)
    # Only dry, ordinary ground; no pits, water, levitation, shops or full pack.
    safe=(valid and lv.objects[y,x]in (G.FLOOR|G.STAIR_UP|G.STAIR_DOWN) and not lv.shop[y,x]
          and not int(a.last_observation['blstats'][nh.NLE_BL_CONDITION])&nh.BL_MASK_LEV and not a.character.prop.blind and not a.character.prop.polymorph
          and int(bl.carrying_capacity)==0 and inv.items.free_slots()>0
          and inv.unreachable_items_until.get(inv._here(),0)<=bl.time)
    # A conservative public lower bound reserves both wounded-leg penalties.
    cap=max(0,min(1000,(int(bl.strength_percentage)+int(bl.constitution))*25+50)-200)
    bound=getattr(a,'_cap_bound',None)
    if bound is not None and bl.time<bound[1]:cap=min(cap,int(bound[0]))
    if bl.time<getattr(a,'_squeeze_cap_until',-1):cap=min(cap,550)
    room=max(0,cap-int(inv.items.total_weight))
    rows=[]
    if valid:
        for index,item in enumerate(inv.items_below_me):
            # Unknown gray stones might be loadstones; corpses/containers are outside this contract.
            if not item.is_unambiguous()or item.shop_status!=Item.NOT_SHOP:continue
            name=item.object.name
            if name not in THROWABLES|FOOD:continue
            row=dict(index=index,text=item.text,known_type=name,count=int(item.count),glyphs=list(map(int,item.glyphs)),unit_weight=int(item.unit_weight(with_content=False)))
            row['ground_ref']=_hash(dict(here=here,**row));row['max_count']=min(row['count'],room//max(1,row['unit_weight']))if safe else 0
            rows.append(row)
    return dict(position=here,cache_available=bool(valid),pickup_safe=bool(safe),public_weight_headroom=room,items=rows,limits='Observed current-square cache, not a route or protected combat reserve; only exact offered pickup counts are callable.')
def candidates(a):
    c=context(a)
    if not c or not c['pickup_safe']:return []
    return [dict(action='pickup_ground',ground_ref=i['ground_ref'],count=n)for i in c['items']for n in sorted({1,min(3,i['max_count']),min(10,i['max_count'])})if 0<n<=i['max_count']]
def execute(a,plan):
    if (set(plan)!={'action','ground_ref','count'}or type(plan.get('count'))is not int
            or not 1<=plan['count']<=10 or plan not in candidates(a)):return None
    c=context(a);row=next(i for i in c['items']if i['ground_ref']==plan['ground_ref']);inv=a.inventory;item=inv.items_below_me[row['index']]
    before=sum(int(i.count)for i in inv.items if i.is_unambiguous()and i.object.name==row['known_type'])
    inv.pickup(item,plan['count']);inv.items.update(force=True)
    after=sum(int(i.count)for i in inv.items if i.is_unambiguous()and i.object.name==row['known_type'])
    return dict(action='pickup_ground',item=row['text'],count_requested=plan['count'],count_observed=after-before,verified_inventory_result=after-before==plan['count'])
