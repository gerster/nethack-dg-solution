"""Source-backed local identification capabilities; PUBLIC evidence only.

Mechanics: engrave.c:633-663,783-798,1159-1166; do.c:269-297;
pager.c:224-252; shk.c buy prices. Reuse existing native protocols/inference.
"""
import os
from nle import nethack as nh
from .glyph import G
from .item import Item
from .item.consultation import public_buc,known_empty
from .item.knowledge_ui import read_public_buc
from . import jf_config


def wand_probe_knowledge(a):
    """Bind public probe memory to current refs; no identity/charge inference."""
    tested = a.inventory.item_manager._already_engraved_glyphs
    rows = []
    for item in a.inventory.items:
        if item.category != nh.WAND_CLASS:
            continue
        ref = a.inventory.items.get_letter(item)
        if not ref:
            continue
        rows.append({'ref': ref, 'appearance_glyphs': list(map(int, item.glyphs)),
                     'previously_engrave_tested': len(item.glyphs) == 1 and item.glyphs[0] in tested,
                     'current_possible_types': sorted({obj.name for obj in item.objs}),
                     'limits': 'Public appearance-level probe memory only; not charge counts or proof of a remaining charge. A prior test can leave multiple possible types.'})
    return rows


def public_appearance_refs(a, glyph):
    """Compare public shuffled glyphs, never object identity.

    NLE win/rl/winrl.cc:77-87,458,473 uses the same appearance mapping.
    None is unavailable/stale; [] is no matching observed main-pack item.
    """
    if a.character.prop.blind or a.character.prop.hallu:
        return None
    observation = getattr(a, '_observation', None)
    if observation is None or not all(k in observation for k in ('inv_letters', 'inv_glyphs', 'inv_strs')):
        return None
    parsed = {a.inventory.items.get_letter(i): i for i in a.inventory.items}
    result = []
    for letter, seen, raw in zip(observation['inv_letters'], observation['inv_glyphs'], observation['inv_strs']):
        if not int(letter):
            continue
        ref = chr(int(letter))
        text = bytes(raw).split(b'\0')[0].decode('latin1')
        if ref not in parsed or parsed[ref].text != text:
            return None
        if int(seen) == int(glyph):
            result.append(ref)
    return sorted(result)


def context(a):
    inv=a.inventory;im=inv.item_manager;lv=a.current_level();y,x=int(a.blstats.y),int(a.blstats.x)
    result = {'level':list(map(int,lv.key())), 'position_yx':[y,x],
            'terrain':int(lv.objects[y,x]),'shop_here':bool(lv.shop[y,x]),
            'engraving':inv.engraving_below_me,
            'ground_clear':inv.items_below_me==[],
            'nearby_shop_objects':[{'position_yx':[y,x],'glyph':glyph,
                'same_public_appearance_inventory_refs':public_appearance_refs(a,glyph),
                'possible_types':sorted(o.name for o in im.possible_objects_from_glyph(glyph))}
                for _,y,x,glyph,_ in inv.item_id_shop_quote_candidates()],
            'appearance_match_limits':'Equality of current player-observed shuffled glyph only, main pack only. Not identity, BUC, charges or enchantment. Null is unavailable/stale, empty list is no matching observed carried appearance.',
            'unavailable_shop_quotes':[dict(value) for key,value in inv.__dict__.get('_shop_quote_unavailable',{}).items()
                if key[0]==lv.key() and value['until']>a.blstats.time],
            'known_shop_quotes':[dict(position_yx=[int(y),int(x)],**value)
                for (level,y,x),value in inv.__dict__.get('_shop_quotes',{}).items() if level==lv.key()],
            'price_ranges':{str(g):list(v)for g,v in im._glyph_to_price_range.items()},
            'tested_wand_appearances':sorted(map(int,im._already_engraved_glyphs)),
            'wand_probe_knowledge':wand_probe_knowledge(a)}
    if jf_config.ITEM_ID_QUOTE_PATH_CONTEXT:
        from .item_id_quote_paths import describe
        result['quote_paths'] = describe(a,result['nearby_shop_objects'])
    return result


def candidates(a):
    """Return only methods executable here; never move or issue commands."""
    inv=a.inventory;lv=a.current_level();y,x=a.blstats.y,a.blstats.x
    if a.character.prop.blind or a.character.prop.hallu or a.character.prop.polymorph:return []
    if a.hands_welded():return []
    result=[];clear=inv.items_below_me==[]
    for item in inv.items:
        ref=inv.items.get_letter(item)
        if not ref or '.'in ref or item.shop_status in (Item.UNPAID,Item.FOR_SALE):continue
        buc=public_buc(a,ref,item)
        if (clear and lv.objects[y,x]in G.ALTAR and buc is None
                and item.category in (nh.WAND_CLASS,nh.RING_CLASS,nh.AMULET_CLASS,nh.ARMOR_CLASS,nh.WEAPON_CLASS,nh.TOOL_CLASS)
                and not item.equipped and not item.is_container() and item.can_be_dropped_from_inventory()
                and inv.items.free_slots()>0):
            result.append({'action':'altar_test','letter':ref})
        names={o.name for o in item.objs}
        if (clear and lv.objects[y,x]in (G.FLOOR | G.STAIR_UP | G.STAIR_DOWN) and not lv.shop[y,x] and not inv.engraving_below_me
                and os.environ.get('JF_ENGRAVE_FIX')=='1' and item.category==nh.WAND_CLASS
                and not item.is_unambiguous() and len(item.glyphs)==1 and not known_empty(a,item)
                and buc in ('uncursed','blessed')
                and not names.intersection({'wishing','create monster','lightning'})
                and item.glyphs[0]not in inv.item_manager._already_engraved_glyphs):
            result.append({'action':'engrave_wand','letter':ref})
    for _,y,x,glyph,_ in inv.item_id_shop_quote_candidates():
        result.append({'action':'quote_shop_item','y':y,'x':x,'glyph':glyph})
    return result


def refresh_buc(a):
    """Cheap public observation only; no model decision and no inferred BUC."""
    lookup=lambda ref:next((i for i in a.inventory.items if a.inventory.items.get_letter(i)==ref),None)
    receipts=[]
    for status in ('uncursed','blessed','cursed'):
        receipts.extend(read_public_buc(a,status,lookup))
    a._item_buc_receipts=tuple(receipts)


def execute(a,plan):
    """One revalidated local method. True means observed information, not issued keys."""
    if plan not in candidates(a):return False
    inv=a.inventory
    if plan['action']=='quote_shop_item':
        return bool(inv.item_id_quote_shop(plan['y'],plan['x'],plan['glyph']))
    item=next(i for i in inv.items if inv.items.get_letter(i)==plan['letter'])
    glyphs=list(item.glyphs);before_names={o.name for o in item.objs};before_buc=public_buc(a,plan['letter'],item)
    with a.atom_operation():
        if plan['action']=='engrave_wand':
            types=inv._engrave_single_wand(item)
            if types is not None:
                im=inv.item_manager;im._glyph_to_possible_wand_types[glyphs[0]]=types
                im._already_engraved_glyphs.add(glyphs[0]);im.possible_objects_from_glyph(glyphs[0])
            inv.items.update(force=True)
            after=[i for i in inv.items if i.glyphs==glyphs]
            return bool(after and {o.name for o in after[0].objs}<before_names)
        if plan['action']=='altar_test':
            count=item.count;category=item.category
            total=sum(i.count for i in inv.items if i.category==category and i.glyphs==glyphs)
            inv.drop([item]);inv.get_items_below_me()
            dropped=[i for i in inv.items_below_me if i.category==category and i.glyphs==glyphs and i.count==count]
            if len(dropped)!=1:
                from .exceptions import AgentPanic
                raise AgentPanic('item-ID altar target not recoverable; no success claimed')
            inv.pickup(dropped);inv.items.update(force=True);inv.get_items_below_me()
            if inv.items_below_me or sum(i.count for i in inv.items if i.category==category and i.glyphs==glyphs)!=total:
                from .exceptions import AgentPanic
                raise AgentPanic('item-ID altar pickup postcondition failed')
            refresh_buc(a)
            after=[i for i in inv.items if i.category==category and i.glyphs==glyphs]
            return before_buc is None and any(public_buc(a,inv.items.get_letter(i),i)is not None for i in after)
    return False
