"""Bound first wand recharge, player-public native interface only.

NetHack3.6.7 read.c:467-520,1531-1542. No legacy/model follow-up.
"""
import re
from nle import nethack as nh
from . import jf_config
from .item import Item
from .item.consultation import facts
from .item.references import ItemReference
from .native_inventory_context import context


def _target_public(item, row):
    # The public native adapter currently omits tool identity/count fields even
    # when its display contains the player's (recharges:ink). Use only that
    # exact bound display, as the existing public item-facts parser does.
    if (item.category == nh.TOOL_CLASS and item.is_unambiguous()
            and item.object.name == 'magic marker' and row['display'] == item.text):
        counts = re.search(r'\((\d+):(-?\d+)\)', row['display'])
        if counts:
            row = dict(row, identity='magic marker',
                       recharges=int(counts[1]), charges=int(counts[2]))
    return row


def candidates(a,e):
    if (jf_config.ITEM_ID_PROVIDER!='deepseek' or jf_config.ITEM_ID_BOUND_CHARGING is not True or jf_config.ITEM_ID_PREPARATION is not True
            or jf_config.ITEM_ID_NATIVE_INVENTORY is not True
            or not getattr(a.env,'native_interface_enabled',False)):
        return []
    public=context(a)
    if public is None:return []
    rows={i['ref']:i for i in public['items']}
    items=a.inventory.items
    targets=[];scrolls=[]
    for item in items:
        ref=items.get_letter(item);row=rows.get(ref)
        if not row or len(ref)!=1 or row['display']!=item.text or item.shop_status in (Item.UNPAID,Item.FOR_SALE):continue
        row = _target_public(item, row)
        # read.c:590-625: a first noncursed recharge restores an empty marker.
        # Keep the existing wand predicate; tools require known noncursed BUC
        # because the subsequent bounded writing route refuses cursed markers.
        supported = (item.category == nh.WAND_CLASS or
                     (item.category == nh.TOOL_CLASS and item.is_unambiguous()
                      and item.object.name == 'magic marker'
                      and row['buc'] in ('uncursed', 'blessed')
                      and row['charges'] == 0))
        if (supported and item.is_unambiguous()
                and e._charging_refusal(item)is None
                and row['identity']==item.object.name and row['recharges']==0
                and type(row['charges'])is int and row['charges']<=0):targets.append(ref)
        if (item.category==nh.SCROLL_CLASS and item.is_unambiguous()and item.object.name=='charging'
                and row['identity']=='charging' and row['buc']in ('uncursed','blessed')
                and e._refuse('read',item)=='no call allowance for required scroll follow-up'):
            scrolls.append(ref)
    return [dict(action='charge',letter=s,target=t)for s in scrolls for t in targets]


def execute(a,e,plan):
    if set(plan)!={'action','letter','target'}or plan not in candidates(a,e):return None
    lookup=lambda ref:next((i for i in a.inventory.items if a.inventory.items.get_letter(i)==ref),None)
    scroll,target=lookup(plan['letter']),lookup(plan['target'])
    scroll_ref=ItemReference.capture(plan['letter'],scroll);target_ref=ItemReference.capture(plan['target'],target)
    before_count=int(scroll.count);before_target=next(f for f in facts(a)if f['ref']==plan['target'])
    from nle.nethack import actions as A
    outcome=dict(action='charge',scroll=plan['letter'],target=plan['target'],before_counts=before_target['counts'],
                 scroll_consumed=None,after_counts=None,verified_inventory_result=False)
    def send(request,key):
        a.env.bind_native_input(request,key);a.step(key)
    def matching_prompt(prefix):
        request=a.env.native_request()
        return request if request['kind']in ('key','question')and request['prompt'].startswith(prefix)else None
    with a.atom_operation():
        request=a.env.native_request()
        if request['kind']!='command' or scroll_ref.resolve(lookup)is None or target_ref.resolve(lookup)is None:return outcome
        send(request,A.Command.READ)
        request=matching_prompt('What do you want to read?')
        if request is None:
            if a.env.native_request()['kind']!='command':send(a.env.native_request(),A.Command.ESC)
            return outcome
        send(request,ord(plan['letter']))
        request=matching_prompt('What do you want to charge?')
        public=context(a);row=next((r for r in public['items']if r['ref']==plan['target']),None)if public else None
        if row is not None:
            row = _target_public(target, row)
        if (request is None or row is None or row['display']!=target.text
                or row['identity']!=target.object.name or row['recharges']!=0
                or type(row['charges'])is not int or row['charges']>0
                or (target.category == nh.TOOL_CLASS
                    and (row['identity'] != 'magic marker' or row['charges'] != 0
                         or row['buc'] not in ('uncursed', 'blessed')))):
            if a.env.native_request()['kind']!='command':send(a.env.native_request(),A.Command.ESC)
            return outcome
        send(request,ord(plan['target']))
        if a.env.native_request()['kind']!='command':return outcome
        a.inventory.items.update(force=True)
        after=next((f for f in facts(a)if f['ref']==plan['target']),None)
        remaining=lookup(plan['letter'])
        outcome['scroll_consumed']=remaining is None or (remaining.is_unambiguous()and remaining.object.name=='charging'and int(remaining.count)==before_count-1)
        outcome['after_counts']=after['counts']if after else None
        outcome['verified_inventory_result']=bool(outcome['scroll_consumed']and after
            and after['known_type']==before_target['known_type']and after['counts']
            and after['counts'][0]==1 and after['counts'][1]>0)
    return outcome
