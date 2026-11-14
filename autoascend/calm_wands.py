"""Explicit exact-wand inventory experiments; tactical callers stay native.

Reuse native engraving/wish protocols and fixed power.WISH_MENU. Mechanics:
NetHack3.6.7 engrave.c:633-650,655-663,783-798; cached Identification:233-237.
Wish properties: objects.c:378-379,501-502,514-515,566-567,610; attrib.c:1042-1043; cached Wish.
"""
import hashlib
import json
from . import jf_config, power
from .glyph import G
from .item import Item
from .strategy import Strategy
from .item.references import ItemReference
from .item.consultation import public_buc, inventory_snapshot, record_bot_receipt, record_bot_interruption
from .calm_ownership import recovery_ready

RULES = '''Explicit wand experiments: an engraving probe normally spends a charge;
remaining charges are UNKNOWN, and an empty wand can give misleading silence.
Unknown/cursed BUC can mean cursed backfire and destruction. Lightning may
blind; create-monster may create a hostile; wishing grants a wish immediately.
Probe descriptions expose the current possible types, not their probabilities
or hidden identity. An offered full-unknown test is admission, NOT a safe or
valuable recommendation. Compare food/time, escape-charge conservation, existing
engraving, information utility and continue. Ambiguous families stay ambiguous.
Each action binds ONE owned wand and a conditional wish from the existing fixed
menu BEFORE issuing a command. If wishing occurs, that selected text answers it;
no native fallback ranks a different wish. A known-wishing action uses ONE charge,
not a repeat chain. A wish does not promise the item or automatically equip it. Matched public gift
receipts may teach an ordinary requested type through the existing configured parser;
blessing/enchantment remain unverified. Use wand_experiments.last_result to
track what was actually selected and changed, even between advisor consultations.
A raw appearance name can remain unchanged after valid type deduction; distinguish
raw inventory text from receipt public_knowledge_changes. Historical refs may
change; current inventory/offered bindings determine possession, not old receipts.
The fixed wish menu has distinct equipped benefits: gray dragon scale mail
provides magic resistance; silver provides reflection; speed boots provide speed;
the ring provides levitation; the amulet provides life saving when worn; gauntlets
of power provide strength. Compare with existing equipment/properties, access and
needs; a carried duplicate is not an automatic improvement. Levitation can change
movement access. A requested blessing/enchantment/item is not a guaranteed result.
Native prompt completion/safety remains authoritative; reassess afterward.'''


def owns(logic):
    return (jf_config.DECISION1_CALM_WANDS and jf_config.DECISION1_CALM_POLICY
            and logic.__dict__.get('_calm_policy') is not None)


def context(logic):
    return dict(last_result=getattr(logic,'_calm_wand_result',None),
        limits='Public selected transaction and observed inventory changes only. Requested blessing/enchantment and item benefit are not guaranteed. Missing receipt UNKNOWN.')


def _binding(ref, item):
    return hashlib.sha256(repr(ItemReference.capture(ref,item)).encode()).hexdigest()


def options(logic):
    a=logic.agent;inv=a.inventory
    if (not owns(logic) or not recovery_ready(a) or not logic._calm_policy.ready()
            or a.hands_welded()):return []
    lv=a.current_level();y,x=int(a.blstats.y),int(a.blstats.x)
    out=[]
    for item in inv.items:
        if (not item.is_wand() or item.shop_status in (Item.UNPAID,Item.FOR_SALE)
                or len(item.glyphs)!=1 or inv.is_known_empty(item) or item.comment=='EMPT'):continue
        ref=inv.items.get_letter(item)
        if not ref or '.' in ref:continue
        names=sorted(o.name for o in item.objs)
        kind=None
        if (not item.is_unambiguous() and item.glyphs[0] not in inv.item_manager._already_engraved_glyphs
                and inv.items_below_me==[] and not inv.engraving_below_me
                and lv.objects[y,x] in (G.FLOOR|G.STAIR_UP|G.STAIR_DOWN)
                and not lv.shop[y,x] and a.can_engrave()):kind='probe'
        elif item.is_unambiguous() and names==['wishing'] and jf_config.SPARE_WISHES:kind='wish_once'
        if kind is None:continue
        for index,wish in enumerate(power.WISH_MENU):
            out.append(dict(kind=kind,ref=ref,text=item.text,binding=_binding(ref,item),
                level=list(map(int,lv.key())),position=[y,x],possible_types=names,
                public_buc=public_buc(a,ref,item),conditional_wish=wish,wish_index=index,
                effect='One exact native wand experiment/charge; conditional wish bound now. Admission is not a safety/value recommendation; no automatic spare-wish or equipment follow-up.'))
    return out


@Strategy.wrap
def execute(logic,spec):
    if spec not in options(logic):yield False
    yield True
    if spec not in options(logic):return
    a=logic.agent;inv=a.inventory
    item=next(i for i in inv.items if inv.items.get_letter(i)==spec['ref'])
    glyph=item.glyphs[0];before=inventory_snapshot(a)
    before_types={inv.items.get_letter(i):sorted(o.name for o in i.objs) for i in inv.items}
    had_wish=hasattr(a,'wish_text');previous_wish=getattr(a,'wish_text',None)
    previous_transaction=getattr(a,'_haiku_item_transaction',False)
    had_binding=hasattr(a,'_shared_wand_wish_text');previous_binding=getattr(a,'_shared_wand_wish_text',None)
    prior_event=getattr(a,'_shared_wand_observed_wish',None)
    start=a.step_count;turn=int(a.blstats.time);result=None
    status='started';error_type=None;caught=None
    a.wish_text=spec['conditional_wish'];a._shared_wand_wish_text=spec['conditional_wish'];a._haiku_item_transaction=True
    try:
        with a.atom_operation():
            if spec['kind']=='probe':
                types=inv._engrave_single_wand(item)
                if types is not None:
                    im=inv.item_manager;im._glyph_to_possible_wand_types[glyph]=types
                    im._already_engraved_glyphs.add(glyph);im.possible_objects_from_glyph(glyph)
                    result=sorted(o.name for o in types)
            else:
                a.zap(item,None)
                if 'Nothing happens' in (a.message or ''):inv.mark_empty(item)
            inv.items.update(force=True)
        status='native_returned'
    except Exception as error:
        status='native_error';error_type=type(error).__name__;caught=error
        raise
    finally:
        if had_wish:a.wish_text=previous_wish
        else:a.__dict__.pop('wish_text',None)
        if had_binding:a._shared_wand_wish_text=previous_binding
        else:a.__dict__.pop('_shared_wand_wish_text',None)
        a._haiku_item_transaction=previous_transaction
        changes=knowledge=None;target_after=None
        if status=='native_returned':
            after=inventory_snapshot(a)
            priority=lambda ref:(ref in before,ref!=spec['ref'],ref)
            changes=[dict(ref=ref,before=before.get(ref),after=after.get(ref))
                     for ref in sorted(set(before)|set(after),key=priority) if before.get(ref)!=after.get(ref)]
            current=next((i for i in inv.items if inv.items.get_letter(i)==spec['ref'] and list(i.glyphs)==[glyph]),None)
            if current is not None:
                target_after=dict(ref=spec['ref'],text=current.text,known_empty=bool(inv.is_known_empty(current)),
                    limits='Same public ref/appearance on return, not physical UID or proof of a remaining charge.')
            after_types={inv.items.get_letter(i):sorted(o.name for o in i.objs) for i in inv.items}
            knowledge=[dict(ref=ref,before_possible_types=before_types.get(ref),
                            after_possible_types=after_types.get(ref))
                       for ref in sorted(set(before_types)|set(after_types),key=priority)
                       if before_types.get(ref)!=after_types.get(ref)]
        event=getattr(a,'_shared_wand_observed_wish',None)
        observed_wish=event if event is not prior_event else None
        logic._calm_wand_result=dict(kind=spec['kind'],target_ref=spec['ref'],
            wish_prompt_observed=observed_wish is not None,observed_wish_request=observed_wish,
            selected_conditional_wish=spec['conditional_wish'],status=status,error_type=error_type,
            before_turn=turn,after_turn=int(a.blstats.time),public_probe_result=result,
            post_snapshot_available=changes is not None,observed_target_after=target_after,
            observed_inventory_changes=changes[:12] if changes is not None else None,
            changes_truncated=len(changes)>12 if changes is not None else None,
            public_knowledge_changes=knowledge[:12] if knowledge is not None else None,
            knowledge_changes_truncated=len(knowledge)>12 if knowledge is not None else None,
            limits='Matched public wish receipt may teach ordinary requested type via existing parser; no blessing/enchantment/charge or survival inference.')
        if caught is None:record_bot_receipt(a,'shared exact wand '+spec['kind'],before,a.message or '')
        else:record_bot_interruption(a,'shared exact wand '+spec['kind'],before,a.message or '',caught)
        a.log('CALM_WAND receipt '+json.dumps(dict(selected=spec,before_turn=turn,
            after_turn=int(a.blstats.time),native_inputs=a.step_count-start,status=status,error_type=error_type,
            public_probe_result=result,message=a.message,
            limits='Observed native return, not proof of charges, unique identity, successful wish, equipment benefit or survival.'),sort_keys=True))


def candidates(logic):
    return [('wand_'+p['kind']+'_'+p['ref']+'_'+str(p['wish_index']),
             json.dumps(p,sort_keys=True),execute(logic,p)) for p in options(logic)]
