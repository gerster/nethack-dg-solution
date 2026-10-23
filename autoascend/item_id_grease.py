"""Experimental public, bounded grease preparation; no automatic allocation.

3.6.7 apply.c:2292-2348; do_wear.c:2789-2847;
objclass.h:88-94; trap.c:165-200,291-306.
"""
import copy
import re
from nle import nethack as nh
from nle.nethack import actions as A
from . import jf_config, objects as O
from .item import Item
from .item.consultation import known_empty
from .item.references import ItemReference
from .native_inventory_context import context as native_context


def _hands(a):
    # Public messages can establish a recent risk, never a hidden Glib value.
    history=getattr(a,'_message_history',[])
    seen=getattr(a,'_grease_hand_history_seen',0)
    if seen>len(history):seen=0
    messages=list(history[seen:])
    if not messages and a.message!=getattr(a,'_grease_last_hand_message',None):messages=[a.message]
    a._grease_hand_history_seen=len(history);a._grease_last_hand_message=a.message
    for message in messages:
        m=message.lower();additive=('grease gets all over'in m or ('coat your'in m and 'with grease'in m))
        if additive:
            # apply.c:2326-2337 adds up to15 to existing Glib. Keep a
            # conservative public upper bound across repeated exposures.
            a._grease_hand_safe_after=max(getattr(a,'_grease_hand_safe_after',0),int(a.blstats.time))+16
        elif 'slippery'in m or re.search(r'\bslips? from your\b',m):
            a._grease_hand_safe_after=max(getattr(a,'_grease_hand_safe_after',0),int(a.blstats.time)+16)
    recovery=getattr(a.inventory,'meal_equipment',None)
    if int(a.blstats.time)<max(getattr(a,'_grease_hand_safe_after',0),getattr(recovery,'safe_after',0)):
        return False
    for item in a.inventory.items:
        if item.equipped and ('slippery' in item.text or any(o.name in ('gauntlets of fumbling','fumble boots')for o in item.objs)):
            return False
    return True


def _gate(a,e):
    if not (jf_config.ITEM_ID_GREASE is True and jf_config.ITEM_ID_PREPARATION is True
            and jf_config.ITEM_ID_PROVIDER=='deepseek' and jf_config.ITEM_ID_NATIVE_INVENTORY is True
            and getattr(a.env,'native_interface_enabled',False)):
        return False
    if (a.in_atom_operation or not e._calm() or any(a.last_observation['misc'])
            or a.character.prop.blind or a.character.prop.hallu or a.character.prop.confusion
            or a.character.prop.stun or a.character.prop.polymorph or int(a.blstats.hunger_state)>=3):
        return False
    request=a.env.native_request()
    return bool(request and request['kind']=='command' and _hands(a))


def target_benefits(a,item):
    if (not item.equipped or not item.is_unambiguous() or item.shop_status!=Item.NOT_SHOP
            or item.category not in (nh.ARMOR_CLASS,nh.WEAPON_CLASS)
            or re.search(r'\bgreased\b',item.text or '')):
        return []
    inv=a.inventory.items
    if item is getattr(inv,'suit',None) and getattr(inv,'cloak',None) is not None:return []
    if item is getattr(inv,'shirt',None) and (getattr(inv,'suit',None) is not None or getattr(inv,'cloak',None) is not None):return []
    benefits=[]
    # mhitu.c:830-864: slip protection is distinct from erosion/AC.
    if item is getattr(inv,'helm',None):benefits.append('brain_attack_slip_protection')
    outer=getattr(inv,'cloak',None) or getattr(inv,'suit',None) or getattr(inv,'shirt',None)
    if item is outer and item.object.name!='oilskin cloak':benefits.append('torso_grab_wrap_slip_protection')
    material=getattr(item.object,'metal',None)
    if material in (O.IRON,O.COPPER) and not re.search(r'\b(rustproof|corrodeproof|fixed)\b',item.text or ''):
        damage=max((3 if m[1]=='thoroughly 'else 2 if m[1]=='very 'else 1
                    for m in re.finditer(r'\b(thoroughly |very )?(?:rusty|corroded)\b',item.text or '')),default=0)
        ceiling=min(3,-item.object.ac) if item.category==nh.ARMOR_CLASS else 3
        if damage<ceiling:benefits.append('further_erosion_AC_or_damage_loss_prevention')
    return benefits


def _target(a,item):
    return bool(target_benefits(a,item))


def candidates(a,e):
    if not _gate(a,e):return []
    public=native_context(a)
    if public is None:return []
    rows={r['ref']:r for r in public['items']};cans=[];targets=[]
    for item in a.inventory.items:
        ref=a.inventory.items.get_letter(item);row=rows.get(ref)
        if not row or len(ref)!=1 or row['display']!=item.text:continue
        if _target(a,item):targets.append(ref)
        empty=getattr(a,'_grease_empty_can_refs',{}).get(ref)
        if (item.is_unambiguous() and item.category==nh.TOOL_CLASS and item.object.name=='can of grease'
                and item.shop_status==Item.NOT_SHOP and row['buc']in ('uncursed','blessed')
                and not known_empty(a,item) and not (empty and empty.matches(item))):cans.append(ref)
    return [dict(action='grease',letter=c,target=t)for c in cans for t in targets if c!=t]


def context(a,e):
    plans=candidates(a,e)
    return dict(available_actions=plans,targets=[dict(ref=a.inventory.items.get_letter(i),text=i.text,protection_opportunities=target_benefits(a,i))for i in a.inventory.items if target_benefits(a,i)],application_generation=getattr(a,'_grease_application_generation',0),
                limits='One application to an exact accessible worn item with a sourced protection opportunity. No undressing/travel. Known noncursed can only; unknown charges remain unknown until actual apply prompt. Grease is temporary prevention, not repair or guaranteed survival. Allocation belongs to advisor.')


def execute(a,e,plan):
    if set(plan)!={'action','letter','target'} or plan not in candidates(a,e):return None
    lookup=lambda ref:next((i for i in a.inventory.items if a.inventory.items.get_letter(i)==ref),None)
    can,target=lookup(plan['letter']),lookup(plan['target'])
    cb,tb=ItemReference.capture(plan['letter'],can),ItemReference.capture(plan['target'],target)
    count=int(target.count);level=a.current_level();position=(int(a.blstats.y),int(a.blstats.x))
    outcome=dict(action='grease',letter=plan['letter'],target=plan['target'],stage='not_started',
                 verified_inventory_result=False,charges_before='unknown' if Item.parse_charge_counts(can.uses)is None else Item.parse_charge_counts(can.uses)[1])
    def send(request,key):a.env.bind_native_input(request,key);a.step(key)
    def prompt(prefix):
        r=a.env.native_request()
        return r if r and r['kind']in ('question','key') and r['prompt'].startswith(prefix)else None
    def cancel():
        r=a.env.native_request()
        if r and r['kind']in ('question','key','menu','line'):send(r,A.Command.ESC)
    def run():
        request=a.env.native_request()
        if request['kind']!='command' or cb.resolve(lookup)is None or tb.resolve(lookup)is None:return False
        send(request,A.Command.APPLY)
        request=prompt('What do you want to use or apply?')
        if request is None:outcome['stage']='apply_prompt_refused';cancel();return False
        send(request,ord(plan['letter']))
        request=prompt('What do you want to grease?')
        if request is None:
            outcome['stage']='can_empty_or_unavailable';outcome['message']=a.message
            if 'empty' in (a.message or '').lower():
                a._grease_empty_can_refs=dict(getattr(a,'_grease_empty_can_refs',{}),**{plan['letter']:cb})
                outcome['observed_empty']=True
            cancel();return False
        public=native_context(a);rows={r['ref']:r for r in public['items']}if public else{}
        cr,tr=rows.get(plan['letter']),rows.get(plan['target'])
        if (cr is None or tr is None or cr['display']!=can.text or tr['display']!=target.text
                or cr['buc']not in ('uncursed','blessed') or cb.resolve(lookup)is None or tb.resolve(lookup)is None
                or not _target(a,target)):
            outcome['stage']='target_binding_refused';cancel();return False
        send(request,ord(plan['target']));outcome['stage']='target_sent';return True
    with a.atom_operation():sent=run()
    request=a.env.native_request()
    if request and request['kind']=='command':
        a.inventory.items.update(force=True)
        if (not sent and cb.resolve(lookup)is None and 'slip' in outcome.get('message','').lower()):
            outcome['can_recovered']=False
            if a.current_level() is level and (int(a.blstats.y),int(a.blstats.x))==position:
                a.inventory.get_items_below_me()
                matches=[]
                for item in a.inventory.items_below_me:
                    normalized=copy.copy(item);normalized.text=re.sub(r' \(no charge\)$','',item.text or '')
                    if item.shop_status==Item.NOT_SHOP and cb.same_stack_kind(normalized):matches.append(item)
                if len(matches)==1 and matches[0].count==1:
                    a.inventory.pickup(matches[0],1);a.inventory.items.update(force=True)
                    outcome['can_recovered']=any(cb.same_stack_kind(i)for i in a.inventory.items)
            outcome['stage']='can_dropped_recovered'if outcome['can_recovered']else'can_dropped_recovery_unverified'
        after=lookup(plan['target'])
        if after is not None:
            normalized=copy.copy(after);normalized.text=re.sub(r'\bgreased ', '',after.text or '')
            outcome['verified_inventory_result']=bool(sent and re.search(r'\bgreased\b',after.text or '')
                and int(after.count)==count and tb.matches(normalized) and after.equipped)
        remaining=lookup(plan['letter'])
        counts=Item.parse_charge_counts(remaining.uses)if remaining is not None else None
        outcome['charges_after']=counts[1]if counts is not None else None
        outcome['charges_spent']=1 if outcome['verified_inventory_result']else None
        if outcome['verified_inventory_result']:a._grease_application_generation=getattr(a,'_grease_application_generation',0)+1
        outcome['stage']='greased_owned_target'if outcome['verified_inventory_result']else outcome['stage']
    else:outcome['stage']='control_not_restored'
    return outcome


def identification_useful(a,item):
    empty=getattr(a,'_grease_empty_can_refs',{}).get(a.inventory.items.get_letter(item))
    return bool(jf_config.ITEM_ID_GREASE is True and item.category==nh.TOOL_CLASS
                and item.is_unambiguous() and item.object.name=='can of grease'
                and not known_empty(a,item) and not (empty and empty.matches(item))
                and any(_target(a,t)for t in a.inventory.items))
