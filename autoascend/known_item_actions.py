"""Explicit known-item options; Decision1 owns their ordering and utility.

Reuses legacy native primitives, never hidden item identity/charges. Physical
safety limits: wield.c:806-814; read.c:1087-1095. Public effects: potion.c:915-1011,
zap.c:2406-2416. Cached KB-EQUIPMENT/FOOD require resource tradeoffs and receipts.
"""
import hashlib
import json
import nle.nethack as nh
from nle.nethack import actions as A
import numpy as np
from . import jf_config
from .command_protocol import at_command_boundary
from .glyph import G
from .item import Item
from .item.enchantment import armor_enchantment_targets
from .item.references import ItemReference
from .level import Level
from .strategy import Strategy


def references(agent):
    def walk(items, prefix=None):
        for index, item in enumerate(items, 1):
            ref = agent.inventory.items.get_letter(item) if prefix is None else prefix+'.'+str(index)
            yield ref, item
            if item.is_container() and item.content is not None:
                yield from walk(item.content, ref)
    return dict(walk(agent.inventory.items))


def armor_slot(item):
    return getattr(item.objs[0],'sub',None) if getattr(item,'objs',None) else None


def safe(logic, *, owned=False):
    a = logic.agent
    from .soko_inventory import active
    return (jf_config.ITEM_USE and (owned or not getattr(a,'_haiku_item_transaction',False))
            and not a.in_atom_operation and a.last_observation is not None
            and not any(a.last_observation['misc']) and at_command_boundary(a)
            and a.inventory.items._inventory_valid and not a.get_visible_monsters()
            and not a.character.prop.polymorph and not a.character.prop.blind
            and not a.character.prop.hallu and not int(a.blstats.prop_mask)
            and a.blstats.hitpoints >= .75*a.blstats.max_hitpoints
            and (a.current_level().dungeon_number != Level.SOKOBAN or active(a)))


def ring_access(logic, ring, *, putting_on):
    """Public hand/slot constraints, do_wear.c:1901-1959,2331-2341."""
    a = logic.agent
    gloves = getattr(a.inventory.items, 'gloves', None)
    if gloves is not None and gloves.status == Item.CURSED:
        return False
    worn = [i for i in a.inventory.items if i.category == nh.RING_CLASS and i.equipped]
    if putting_on and (len(worn) >= 2 or getattr(logic, '_ring_access_blocked', lambda i: False)(ring)):
        return False
    main = a.inventory.items.main_hand
    if main is not None and main.status == Item.CURSED:
        if bool(getattr(main.objs[0], 'bi', False)):
            return False
        if (putting_on and any('left' in i.text for i in worn)) or (not putting_on and 'right' in ring.text):
            return False
    return True


def proposals(logic):
    if not safe(logic):
        return []
    a = logic.agent
    refs = references(a)
    state = [dict(ref=ref,text=i.text,count=int(i.count),equipped=bool(i.equipped)) for ref,i in refs.items()]
    token = hashlib.sha256(json.dumps(dict(level=list(map(int,a.current_level().key())),
                           position=[int(a.blstats.y),int(a.blstats.x)],items=state),sort_keys=True).encode()).hexdigest()
    out = []
    def add(kind, item, effect, **extra):
        ref = next(ref for ref,i in refs.items() if i is item)
        # Native extraction supports only one container level. Reuse the
        # broker safety check: pickup.c:2105-2122,2565-2573.
        if "." in ref:
            from .haiku_items import HaikuItems
            if ref.count(".") != 1 or not HaikuItems._stash_bag_safe(refs[ref.split(".")[0]]):
                return
        out.append(dict(kind=kind,ref=ref,item_text=item.text,count=int(item.count),known_type=item.object.name,
                        binding=token,effect=effect,**extra))
    if jf_config.REGEN_RING:
        for i in logic._known(nh.RING_CLASS, ('regeneration',)):
            # Do not turn an unknown-BUC ring into a potentially stuck food drain.
            if (i.status not in (Item.UNCURSED, Item.BLESSED) or not getattr(i, 'buc_seen', False)) or not ring_access(logic, i, putting_on=not i.equipped):
                continue
            add('remove' if i.equipped else 'put_on', i,
                'Regeneration provides at least 1 HP recovery per game turn while injured. '
                'A worn regeneration ring adds 1 nutrition drain on odd turns, plus ordinary ring drain '
                '1 per 20 turns. Benefit ends at full HP, drain continues; compare HP, carried food '
                'and future threats. No Python HP threshold chooses this action. '
                'Removal stops this ring source, not other possible regeneration sources.',
                expected_worn=not i.equipped)
    wep = a.inventory.items.main_hand
    for i in logic._known(nh.SCROLL_CLASS,('enchant weapon',)):
        if wep is not None and wep.is_weapon() and (wep.modifier is None or wep.modifier<=5):
            add('read',i,'Enchant the wielded weapon; unknown enchantment/BUC is uncertainty, not guaranteed safety or benefit.',
                target=wep.text,known_modifier=None if wep.modifier is None else int(wep.modifier))
    for i in logic._known(nh.SCROLL_CLASS,('remove curse',)):
        add('read',i,'Remove curse: value depends on actual cursed equipment/punishment and BUC. No need to read when nothing benefits.',
            public_punishment=bool(getattr(a,'_punished',False)))
    for i in logic._known(nh.WAND_CLASS,('speed monster',),wand=True):
        add('zapself',i,'Self-zap grants intrinsic Fast. It does not stack with existing intrinsic Fast; conserve redundant charges. A prior attempt alone does not prove success.',
            prior_speed_flag=bool(getattr(a,'_fast_intrinsic',False)))
    for i in logic._known(nh.SCROLL_CLASS,('magic mapping',)):
        add('read',i,'Map this level. Compare unknown terrain/stairs with conserving the scroll; no fixed depth or waiting threshold is imposed.',
            known_down_stairs=bool(np.isin(a.current_level().objects,list(G.STAIR_DOWN)).any()))
    worn = armor_enchantment_targets(a.inventory.items)
    limit = lambda i: 5 if 'elven' in (i.text or '') else 3
    over = [i for i in worn if i.modifier is not None and i.modifier>limit(i)]
    for i in logic._known(nh.SCROLL_CLASS,('enchant armor',)):
        if worn and not over:
            add('read',i,'Enchant a worn armor target; engine target selection is not a chosen armor slot.',targets=[v.text for v in worn])
        elif over and not getattr(logic,'_known_armor_restore',[]) and len(over)<len(worn) and all(armor_slot(v) is not None and v.status!=Item.CURSED and not(v is a.inventory.items.suit and a.inventory.items.cloak is not None) for v in over):
            add('armor_recipe',i,'Explicit bounded recipe: remove listed over-limit armor, recheck remaining targets, then read once. Costs turns and temporary protection; emergencies interrupt. Restoration remains a recovery obligation.',
                take_off=[ref for ref,v in refs.items() if any(v is x for x in over)],targets=[v.text for v in worn if v not in over])
    for i in logic._known(nh.POTION_CLASS,('gain level','gain ability')):
        add('quaff',i,'Gain level/ability depends on BUC. Unknown BUC is not a promise; cursed gain level can change dungeon level rather than experience.')
    if jf_config.MAXHP_QUAFF:
        for i in logic._known(nh.POTION_CLASS,('healing','extra healing','full healing')):
            add('quaff',i,'Healing can increase max HP through overhealing, depending on BUC, but spends an emergency resource. Compare current HP, future danger and all remaining healing; no Python two-potion reserve rule.')
    return out


@Strategy.wrap
def execute(logic, spec):
    if spec not in proposals(logic):
        yield False
    yield True
    if spec not in proposals(logic):
        return
    a = logic.agent
    refs = references(a)
    item = refs[spec['ref']]
    bound = ItemReference.capture(spec['ref'],item)
    pieces = {ref:ItemReference.capture(ref,refs[ref]) for ref in spec.get('take_off',[])}
    from .item.consultation import inventory_snapshot,record_bot_receipt
    before = inventory_snapshot(a)
    prior = getattr(a,'_haiku_item_transaction',False)
    a._haiku_item_transaction = True
    status = 'not_executed'
    equipment_receipt = None
    if pieces:
        logic._known_armor_restore = [(bound,armor_slot(refs[ref])) for ref,bound in pieces.items()]
    try:
        item = a.inventory.move_to_inventory(item)
        if not (bound.matches(item) or bound.same_stack_kind(item)) or not safe(logic,owned=True):
            status = 'changed_after_extraction_no_use'
            return
        scroll_ref = a.inventory.items.get_letter(item)
        scroll_binding = ItemReference.capture(scroll_ref,item)
        if spec['kind']=='armor_recipe':
            for ref in spec['take_off']:
                piece = pieces[ref].resolve(lambda address: references(a).get(address))
                if not safe(logic,owned=True) or piece is None or not piece.equipped:
                    status = 'interrupted_recipe_no_read'
                    return
                a.inventory.takeoff(piece)
                a.inventory.items.update(force=True)
            targets = armor_enchantment_targets(a.inventory.items)
            if not targets or any(v.modifier is not None and v.modifier>(5 if 'elven' in v.text else 3) for v in targets):
                status = 'unsafe_armor_targets_no_read'
                return
        item = scroll_binding.resolve(lambda address: references(a).get(address))
        if not safe(logic,owned=True) or item is None:
            status = 'unsafe_or_changed_before_use'
            return
        if spec['kind'] in ('read','armor_recipe'):
            letter = a.inventory.items.get_letter(item)
            with a.atom_operation():
                a.step(A.Command.READ)
                if 'What do you want to read?' in (a.single_message or a.message):a.type_text(letter)
                else:a.step(A.Command.ESC)
        elif spec['kind']=='quaff':a.inventory.quaff(item)
        elif spec['kind'] in ('put_on', 'remove'):
            putting_on = spec['kind'] == 'put_on'
            if not ring_access(logic, item, putting_on=putting_on):
                status = 'ring_access_changed_no_input'
                return
            letter = a.inventory.items.get_letter(item)
            worn = [i for i in a.inventory.items if i.category == nh.RING_CLASS and i.equipped]
            main = a.inventory.items.main_hand
            def ring_selection():
                prompt = 'What do you want to put on?' if putting_on else 'What do you want to remove?'
                if prompt not in (a.single_message or ''):
                    return
                yield letter
                if putting_on and 'Which ring-finger' in (a.single_message or ''):
                    welded = main is not None and main.status == Item.CURSED
                    yield 'l' if welded or any('right' in i.text for i in worn) else 'r'
            with a.atom_operation():
                a.step(A.Command.PUTON if putting_on else A.Command.REMOVE, ring_selection())
        else:
            a.zap(item,'.')
            if 'You speed up.' in (a.message or '') or 'quickness feels more natural' in (a.message or ''):
                a._fast_intrinsic = True
        status = 'native_executor_returned_not_utility_proof'
        a.inventory.items.update(force=True)
        if spec['kind'] in ('put_on', 'remove'):
            current = scroll_binding.resolve(lambda address: references(a).get(address))
            equipment_receipt = dict(expected_worn=spec['expected_worn'],
                observed_equipped=None if current is None else bool(current.equipped),
                postcondition_verified=current is not None and bool(current.equipped)==spec['expected_worn'])
    except BaseException:
        status = 'interrupted_native_execution'
        raise
    finally:
        a._haiku_item_transaction = prior
        record_bot_receipt(a,'shared known-item '+spec['known_type'],before,a.message or '')
        a.log('CALM_KNOWN receipt '+json.dumps(dict(choice=spec,status=status,equipment=equipment_receipt,message=a.message,
                  turn=int(a.blstats.time),scope='Public command/inventory receipt; no hidden intrinsic or goal success inferred.'),sort_keys=True))


def reserve_restoration(logic, item):
    """Reserve exact worn gear before native removal; no policy/command here."""
    if not jf_config.DECISION1_CALM_POLICY or not item.equipped:return
    _reserve_worn_armor(logic, item)


def _reserve_worn_armor(logic, item):
    ref = logic.agent.inventory.items.get_letter(item)
    bound = ItemReference.capture(ref,item)
    jobs = list(getattr(logic,'_known_armor_restore',[]))
    if not any(existing==bound for existing,_ in jobs):
        jobs.append((bound,armor_slot(item)))
    logic._known_armor_restore = jobs


def observe_seduced_armor(agent, observation):
    # mhitu.c:2454–2465,2557–2572,2736–2770. The opening message comes
    # before forced removal. Confirm the worn inventory while native More
    # still owns the exchange, then let the existing safe restore run later.
    message = bytes(observation['message']).split(b'\0', 1)[0]
    if not message.startswith((b'You feel very attracted to the incubus.',
                               b'You feel very attracted to the succubus.',
                               b'Someone caresses you...')):
        return
    inventory = agent.inventory.items
    if not inventory._inventory_valid:
        return
    worn = {chr(int(letter)): bytes(text).split(b'\0', 1)[0].decode(errors='replace')
            for letter, text in zip(observation['inv_letters'], observation['inv_strs'])
            if letter and b' (being worn)' in bytes(text)}
    for item in inventory:
        if item.is_armor() and item.equipped and worn.get(inventory.get_letter(item)) == item.text:
            _reserve_worn_armor(agent.global_logic, item)


def restoration_context(logic):
    refs = references(logic.agent)
    out, pending = [], []
    events = list(getattr(logic,'_known_restore_events',[]))
    for bound,slot in getattr(logic,'_known_armor_restore',[]):
        item = bound.resolve(refs.get)
        occupied = [v for v in refs.values() if v.category==nh.ARMOR_CLASS and v.equipped
                    and slot is not None and armor_slot(v)==slot]
        if item is not None and item.equipped:
            events.append(dict(ref=bound.address,expected=bound.text,status='observed_worn_reference'))
        elif occupied:
            events.append(dict(ref=bound.address,expected=bound.text,status='superseded_by_current_worn_slot',
                               current=occupied[0].text,limits='Original identity/protection benefit is not inferred. Do not overwrite the changed loadout.'))
        else:
            pending.append((bound,slot))
            out.append(dict(ref=bound.address,expected=bound.text,
                            status='needs_restore' if item is not None else 'missing_or_changed'))
    logic._known_armor_restore = pending
    logic._known_restore_events = events[-8:]
    return dict(pending=out,recent_dispositions=events[-8:])


@Strategy.wrap
def restore(logic):
    a = logic.agent
    if getattr(a,'_haiku_item_transaction',False) or not safe(logic):
        yield False
    context = restoration_context(logic)
    refs = references(a)
    selected = None
    token = (tuple(map(int,a.current_level().key())),int(a.blstats.y),int(a.blstats.x),int(a.blstats.prop_mask),
             tuple((ref,i.text,int(i.count),bool(i.equipped)) for ref,i in refs.items()))
    if getattr(logic,'_known_restore_token',None)!=token:
        logic._known_restore_token=token
        logic._known_restore_attempted=set()
    from . import objects as O
    priority = {O.ARM_SHIRT:0,O.ARM_SUIT:1,O.ARM_CLOAK:2}
    jobs = sorted(getattr(logic,'_known_armor_restore',[]), key=lambda job:priority.get(job[1],0))
    for bound,expected_slot in jobs:
        item = bound.resolve(refs.get)
        if item is None or item.equipped:
            continue
        if expected_slot in (O.ARM_SHIRT,O.ARM_SUIT) and a.inventory.items.cloak is not None:
            continue
        if expected_slot==O.ARM_SHIRT and a.inventory.items.suit is not None:
            continue
        if any(other is not item and other.category==nh.ARMOR_CLASS and other.equipped
               and armor_slot(other)==expected_slot for other in refs.values()):
            continue  # Never undo a changed equipped loadout to satisfy a stale recipe.
        if (bound.address,bound.text) in logic._known_restore_attempted:
            continue  # Failed unchanged operation is not a zero-input retry loop.
        selected = bound
        break
    if selected is None:
        yield False
    yield True
    item = selected.resolve(references(a).get)
    if item is None or not safe(logic):return
    logic._known_restore_attempted.add((selected.address,selected.text))
    prior = getattr(a,'_haiku_item_transaction',False)
    a._haiku_item_transaction = True
    try:
        a.inventory.wear(item)
        a.inventory.items.update(force=True)
    finally:
        a._haiku_item_transaction = prior
        a.log('CALM_KNOWN restoration '+json.dumps(dict(pending=restoration_context(logic),
              message=a.message,turn=int(a.blstats.time)),sort_keys=True))
