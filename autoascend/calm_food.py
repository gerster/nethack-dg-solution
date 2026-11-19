"""Explicit public meals and corpse targets; urgent hunger rescue stays native.

Keep native edibility, reserve, freshness, path and command guards. Decision1
owns meal ordering and calm meal-versus-prayer conservation. Source mechanics:
eat.c:1600-1660,3088-3104,3142-3169; cached KB-FOOD.
"""
import json
import re
import nle.nethack as nh
from . import jf_config as c
from .glyph import Hunger,MON
from .strategy import Strategy
from .calm_ownership import recovery_ready


def corpse_profiles(logic):
    a=logic.agent;b=a.blstats
    out=[]
    if a.corpse_appetite():
        out.append(dict(only_below_me=True))
        out.append(dict(only_below_me=not c.EAT_NEARBY_CORPSES))
        if c.CLAIM_CORPSES and not logic.dive.diving:
            out.append(dict(only_below_me=False,max_dist=c.CLAIM_DIST,max_age=c.CLAIM_MAX_AGE))
        if c.POWER_CORPSES and a.power_corpse_ids():
            out.append(dict(only_below_me=False,max_dist=8,only_ids=a.power_corpse_ids()))
        if c.STALL_EAT and not a._mobile_hostile_adjacent(radius=3):
            out.append(dict(only_below_me=False,max_dist=c.STALL_EAT_DIST))
    if a.prayer_failed and b.hunger_state>=Hunger.HUNGRY:out.append(dict(only_below_me=False))
    if c.DIVE_EAT and logic.dive.diving and not a.prayer_failed and b.hunger_state>=Hunger.HUNGRY and logic.dive.edible_corpse_within(c.DIVE_EAT_RADIUS):
        out.append(dict(only_below_me=False))
    return out


def skill(logic,spec, *, walk_only=False):
    a=logic.agent
    if spec['kind']=='carried':return a.eat_from_inventory(_meal_ref=spec['ref'])
    if spec['kind']=='staple':return a.eat_staple_from_ground(_floor_index=spec['index'])
    target=(tuple(spec['level']),spec['y'],spec['x'],spec['species'],spec['recorded_origin_turn'])
    return a.eat_corpses_from_ground(**spec['profile'],_target=target,walk_only=walk_only)


def options(logic, *, walk_only=False):
    a=logic.agent
    if not recovery_ready(a):return []
    out=[];level=list(map(int,a.current_level().key()))
    for item in a.inventory.items:
        ref=a.inventory.items.get_letter(item)
        if a.eat_from_inventory(_meal_ref=ref).check_condition():
            out.append(dict(kind='carried',ref=ref,text=item.text,count=int(item.count),level=level,
                effect='Eat this admitted carried meal. Compare nutrition, cure reserve, prayer uncertainty and future food access; no Python calm prayer-preference chooses for you. Partly eaten nutrition is unknown.'))
    for index,item in enumerate(a.inventory.items_below_me or []):
        if a.eat_staple_from_ground(_floor_index=index).check_condition():
            out.append(dict(kind='staple',index=index,text=item.text,count=int(item.count),level=level,
                position=[int(a.blstats.y),int(a.blstats.x)],effect='Eat this owned underfoot staple; compare with carried meals rather than automatically preferring the pack.'))
    profiles=corpse_profiles(logic)
    for (y,x),mapping in list(a.current_level().corpses_to_eat.items()):
        for species,born in list(mapping.items()):
            for profile in profiles:
                target=(tuple(level),int(y),int(x),int(species),int(born))
                if not a.eat_corpses_from_ground(**profile,_target=target,walk_only=walk_only).check_condition():continue
                public_profile={k:(sorted(map(int,v)) if k=='only_ids' else v) for k,v in profile.items()}
                out.append(dict(kind='corpse',level=level,y=int(y),x=int(x),species=int(species),
                    name=MON.permonst(species+nh.GLYPH_MON_OFF).mname,
                    recorded_origin_turn=int(born),profile=public_profile,
                    effect='Approach and eat this exact remembered corpse under existing edibility/freshness/path guards. Arrival must confirm it remains present and edible. Travel is not consumption; public age is a record, not hidden native age.'))
                break  # Same target admitted by multiple legacy hooks is one choice.
    if c.DECISION1_CALM_FOOD_VALUE:
        from .calm_food_value import corpse_value, item_value
        for spec in out:
            if spec['kind']=='corpse':spec['public_food_value']=corpse_value(spec,a)
            elif spec['kind']=='staple':spec['public_food_value']=item_value(a.inventory.items_below_me[spec['index']])
            else:spec['public_food_value']=item_value(next(i for i in a.inventory.items if a.inventory.items.get_letter(i)==spec['ref']))
    return out


@Strategy.wrap
def execute(logic,spec, *, walk_only=False):
    if spec not in options(logic,walk_only=walk_only):yield False
    yield True
    if spec not in options(logic,walk_only=walk_only):return
    a=logic.agent
    from .item.consultation import inventory_snapshot,record_bot_receipt
    before=inventory_snapshot(a);prior=getattr(a,'_haiku_item_transaction',False)
    a._haiku_item_transaction=True
    carried_before = sum(i.count for i in a.inventory.items if i.is_corpse() and
                         spec['kind']=='corpse' and i.monster_id==spec['species'])
    followthrough = 'not_needed_or_not_bound'
    try:
        skill(logic,spec,walk_only=walk_only).run()
        if spec['kind']=='corpse' and carried_before==0:
            arrival_message=a.single_message or ''
            a.inventory.items.update(force=True)
            found=[i for i in a.inventory.items if i.is_corpse() and i.monster_id==spec['species']]
            # Arrival autopickup is acquisition, not consumption. Follow only
            # an unambiguous new single stack with its own pickup-letter receipt
            # at the selected public square. Never infer physical identity from
            # a species/count delta alone, or eat an earlier route pickup.
            if (len(found)==1 and found[0].count==1 and found[0].shop_status==found[0].NOT_SHOP
                    and list(map(int,a.current_level().key()))==spec['level']
                    and [int(a.blstats.y),int(a.blstats.x)]==[spec['y'],spec['x']]
                    and re.search(r'(?:^|\n)'+re.escape(a.inventory.items.get_letter(found[0]))+r' - ',arrival_message)
                    and not a.get_visible_monsters() and not a.blstats.prop_mask
                    and not a.reserve_corpse(spec['species'])
                    and a._is_corpse_editable(spec['species'],spec['recorded_origin_turn'])):
                followthrough='bound_arrival_pickup_meal_attempted'
                a.inventory.eat(found[0])
    finally:
        a._haiku_item_transaction=prior
        record_bot_receipt(a,'shared exact '+spec['kind']+' meal',before,a.message or '')
        a.log('CALM_FOOD receipt '+json.dumps(dict(choice=spec,message=a.message,
              turn=int(a.blstats.time),hunger=int(a.blstats.hunger_state),pickup_followthrough=followthrough,
              limits='Native return/public observation, not guaranteed consumption, nutrition or survival benefit.'),sort_keys=True))


def candidates(logic):
    return [('meal_'+str(n),json.dumps(p,sort_keys=True),execute(logic,p)) for n,p in enumerate(options(logic))]
