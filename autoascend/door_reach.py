"""Public door access for the solved Sokoban prize approach.

NetHack3.6.7 lock.c:633-669 uses cmd.c:5026-5042 get_adjacent_loc:
explicit OPEN accepts diagonal neighbors, unlike movement into a doorway.
dokick.c:838-846 likewise accepts the chosen adjacent direction.
"""
import json
from nle import nethack as nh
from . import jf_config,utils
from .command_protocol import at_command_boundary
from .glyph import G,Hunger


def zoo_entry_state(agent,door):
    """Fresh existing readiness conditions, only entering the known zoo gate.

    sokoban.des:525-529 (soko1-1) and its soko1-2 counterpart define the
    locked entrance separately from the prize closet doors. No restriction
    on opening closets from inside the zoo or leaving through its entrance.
    """
    if not(jf_config.SOKO_DIAGONAL_DOORS and jf_config.SOKO_ZOO_READY):return None
    level=agent.current_level()
    if level.key()!=(4,1) or utils.any_in(level.objects,G.TRAPS):return None
    logic=getattr(agent,'global_logic',None)
    tag=getattr(logic,'_bh_tags',{}).get((4,1))
    entry={'soko-4a':(16,49),'soko-4b':(15,49)}.get(tag)
    if tuple(door)!=entry or int(agent.blstats.x)<=entry[1]:return None
    bl=agent.blstats;waited=int(getattr(logic,'_zoo_wait',0))
    prayer=bool(agent.is_safe_to_pray(1000))
    health=bl.hitpoints>=0.95*bl.max_hitpoints
    impaired=bool(jf_config.SOKO_ZOO_PREP_V1 and (
        getattr(agent.character.prop,'hallu',False) or getattr(agent.character.prop,'blind',False)
        or getattr(agent.character.prop,'confusion',False) or getattr(agent.character.prop,'stun',False)))
    exception=int(bl.hunger_state)>=Hunger.WEAK or waited>=1500
    return dict(ready=bool((health and prayer and not impaired)or exception),turn=int(bl.time),
                hero=[int(bl.y),int(bl.x)],door=list(entry),hp=int(bl.hitpoints),
                hpmax=int(bl.max_hitpoints),prayer_safe=prayer,
                hunger=int(bl.hunger_state),wait_budget_used=waited,
                original_exception=bool(exception))


def zoo_entry_ready(agent,door):
    state=zoo_entry_state(agent,door)
    return state is None or state['ready']


def _run_zoo_prep_v1(agent):
    from .curse_unlock import item_in_container, read_scroll_safe, try_unlock_cursed_armor
    from .exceptions import AgentPanic
    from .item import Item, flatten_items
    agent._zoo_prep_done = True
    use_bag_fix = bool(jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 and int(getattr(agent.blstats, 'armor_class', 0)) >= 2)
    safe_s41 = bool(jf_config.SOKO_41_SAFE_SURVIVAL_V2)
    try:
        agent.inventory.items.update(force=True)
    except (AgentPanic, AssertionError):
        return
    # 1) Unpack weight-safe buffs/heals (and non-self-bouncing wands strictly when Soft-AC >= 2 or SOKO_41_SAFE_SURVIVAL_V2)
    cur_ac = int(getattr(agent.blstats, 'armor_class', 0))
    soft_ac = bool(cur_ac >= 2) if use_bag_fix else True
    if safe_s41 and not use_bag_fix:
        # Zero-self-bounce only: NEVER unpack fire/lightning/magic missile/digging wands!
        want_wands = {'death', 'cold', 'sleep', 'teleportation', 'striking', 'cancellation', 'slow monster'}
        want_pots = {'full healing', 'extra healing', 'healing', 'speed', 'gain level', 'gain ability'}
        want_scrs = {'scare monster', 'enchant weapon', 'enchant armor', 'remove curse'}
    else:
        want_wands = ({'death', 'cold', 'sleep', 'cancellation', 'slow monster'} if soft_ac else set()) if use_bag_fix else {'death', 'fire', 'cold', 'lightning', 'magic missile', 'striking', 'digging', 'sleep'}
        want_pots = ({'full healing', 'extra healing', 'healing', 'speed', 'gain level', 'gain ability'} if soft_ac else {'gain level', 'full healing', 'extra healing'}) if use_bag_fix else {'full healing', 'extra healing', 'healing', 'speed', 'gain level', 'gain ability'}
        want_scrs = ({'scare monster', 'enchant weapon', 'enchant armor', 'remove curse', 'identify'} if soft_ac else {'enchant weapon', 'enchant armor'}) if use_bag_fix else {'scare monster', 'enchant weapon', 'enchant armor', 'remove curse'}
    cur_wt = int(getattr(agent.inventory.items, 'total_weight', 0) or 0)
    cap_wt = int(getattr(getattr(agent, 'character', None), 'carrying_capacity', 850) or 850)
    unpacked = 0
    for it in list(flatten_items(agent.inventory.items)):
        if unpacked >= 5 or getattr(agent.blstats, 'carrying_capacity', 0) >= 1 or agent.hostile_near(2):
            break
        in_bag = item_in_container(agent, it) if (use_bag_fix or safe_s41 or jf_config.P35_WAVE_A_V1) else (getattr(it, 'container', None) is not None)
        if not in_bag or not it.is_unambiguous() or it.shop_status == Item.UNPAID:
            continue
        it_wt = int(it.weight() or 0) if callable(getattr(it, 'weight', None)) else 0
        if (use_bag_fix or safe_s41 or jf_config.P35_WAVE_A_V1) and cur_wt + it_wt > cap_wt - 50:
            continue
        nm = it.object.name
        ok = (
            (it.category == nh.WAND_CLASS and nm in want_wands
             and not agent.inventory.is_known_empty(it) and it.comment != 'EMPT')
            or (it.category == nh.POTION_CLASS and nm in want_pots and it.status != Item.CURSED)
            or (it.category == nh.SCROLL_CLASS and nm in want_scrs and it.status != Item.CURSED)
            or (use_bag_fix and soft_ac and it.category == nh.POTION_CLASS and nm == 'water' and it.status == Item.BLESSED)
        )
        if not ok:
            continue
        try:
            agent.inventory.move_to_inventory(it)
            cur_wt += it_wt
            unpacked += 1
        except (AgentPanic, AssertionError):
            break
    if unpacked:
        agent.log(f'SOKO_ZOO_PREP_V1 unpacked {unpacked} combat items from bags before opening zoo')
        try:
            agent.inventory.items.update(force=True)
        except (AgentPanic, AssertionError):
            return
    if agent.hostile_near(2) or agent.character.prop.blind or agent.character.prop.confusion:
        return
    # 2) Quaff non-cursed gain level / gain ability (up to 2)
    for _ in range(2):
        if agent.hostile_near(2):
            return
        pot = next((
            i for i in agent.inventory.items
            if i.category == nh.POTION_CLASS and i.is_unambiguous()
            and i.object.name in ('gain level', 'gain ability')
            and i.status != Item.CURSED and i.shop_status != Item.UNPAID
        ), None)
        if pot is None:
            break
        try:
            agent.log(f'SOKO_ZOO_PREP_V1 quaffing {pot.text!r} before zoo')
            agent.inventory.quaff(pot)
            agent.inventory.items.update(force=True)
        except (AgentPanic, AssertionError):
            break
    # 3) Unlock cursed armor & equip carried mithril/plate upgrade (strictly when Soft-AC >= 2, or any AC w/ gain>=3 under SOKO_41_SAFE_SURVIVAL_V2)
    if ((safe_s41 and hasattr(agent.current_level(), 'shop'))
            or ((use_bag_fix or jf_config.SOKO_CURSE_UNLOCK_SAFE_V2) and int(getattr(agent.blstats, 'armor_class', 0)) >= 2)):
        try_unlock_cursed_armor(agent, at_solved_41=True, min_ac_gain=3)
    if any(i.equipped and i.status == Item.CURSED for i in agent.inventory.items):
        rc = next((
            i for i in agent.inventory.items
            if i.category == nh.SCROLL_CLASS and i.is_unambiguous()
            and i.object.name == 'remove curse' and i.status != Item.CURSED
            and i.shop_status != Item.UNPAID
        ), None)
        if rc is not None and not agent.hostile_near(2):
            try:
                agent.log(f'SOKO_ZOO_PREP_V1 reading {rc.text!r} before zoo')
                if use_bag_fix or safe_s41:
                    read_scroll_safe(agent, rc)
                    agent.inventory.wear_best_stuff().run()
                    agent.inventory.items.update(force=True)
                else:
                    agent.inventory.read(rc)
                    agent.inventory.items.update(force=True)
            except (AgentPanic, AssertionError):
                pass
    # 4) Read non-cursed enchant weapon / enchant armor (up to 2 each)
    for scr_name in ('enchant weapon', 'enchant armor'):
        for _ in range(2):
            if agent.hostile_near(2) or agent.character.prop.blind or agent.character.prop.confusion:
                return
            scr = next((
                i for i in agent.inventory.items
                if i.category == nh.SCROLL_CLASS and i.is_unambiguous()
                and i.object.name == scr_name and i.status != Item.CURSED
                and i.shop_status != Item.UNPAID
            ), None)
            if scr is None:
                break
            if scr_name == 'enchant weapon':
                try:
                    agent.wield_best_melee_weapon()
                except (AgentPanic, AssertionError):
                    pass
                mh = agent.inventory.items.main_hand
                if mh is None or (mh.modifier is not None and mh.modifier >= 5):
                    break
            else:
                worn_arm = [i for i in agent.inventory.items if i.is_armor() and i.equipped]
                if not worn_arm:
                    break
                if use_bag_fix and any(
                        i.modifier is not None and i.modifier > (5 if 'elven' in (i.text or '') else 3)
                        for i in worn_arm):
                    break
            try:
                agent.log(f'SOKO_ZOO_PREP_V1 reading {scr.text!r} before zoo')
                if use_bag_fix:
                    if not read_scroll_safe(agent, scr):
                        break
                else:
                    agent.inventory.read(scr)
                    agent.inventory.items.update(force=True)
            except (AgentPanic, AssertionError):
                break
    # 5) Carve permanent Elbereth outside closed zoo gate using digging wand ONLY (preserve fire charges!)
    # Skip when SOKO_ZOO_PERM_ELB_BEHIND_V1 is enabled: perm Elbereth belongs on the corner sanctuary,
    # NOT on (gy, 50) where fight_heur's -100 Elbereth melee penalty would deadlock doorway melee.
    if (not jf_config.SOKO_ZOO_PERM_ELB_BEHIND_V1
            and not agent.hostile_near(2) and not agent.hands_welded() and agent.can_engrave()
            and (agent.inventory.engraving_below_me or '').lower() != 'elbereth'):
        dig_w = next((
            i for i in agent.inventory.items
            if i.is_wand() and i.is_unambiguous() and i.object.name == 'digging'
            and not agent.inventory.is_known_empty(i) and i.comment != 'EMPT'
            and not (i.uses and ':' in i.uses and i.uses.split(':')[1].isdigit()
                     and int(i.uses.split(':')[1]) <= 0)
        ), None)
        if dig_w is not None:
            agent.log(f'SOKO_ZOO_PREP_V1 carving permanent Elbereth outside zoo gate with {dig_w.text!r}')
            prev_dig = jf_config.SOKO_DIG_WAND_ELBERETH_V1
            jf_config.SOKO_DIG_WAND_ELBERETH_V1 = True
            try:
                agent.engrave('Elbereth')
            except (AgentPanic, AssertionError):
                pass
            finally:
                jf_config.SOKO_DIG_WAND_ELBERETH_V1 = prev_dig


def enforce_zoo_entry(agent,door,command):
    state=zoo_entry_state(agent,door)
    if state is None:return
    agent.log('SOKO ZOO entry_guard '+json.dumps(dict(state,command=command),sort_keys=True))
    if not state['ready']:
        from .exceptions import AgentPanic
        raise AgentPanic('Sokoban zoo entry readiness changed; defer door action')
    if (jf_config.SOKO_ZOO_PREP_V1
            and not getattr(agent, '_zoo_prep_done', False)
            and not agent.character.prop.blind
            and not agent.character.prop.polymorph
            and not agent.hostile_near(2)):
        _run_zoo_prep_v1(agent)
    if (jf_config.SOKO_41_WAND_UNLEASH_V1
            and not getattr(agent, '_zoo_wand_unpacked', False)
            and not agent.character.prop.blind
            and not agent.character.prop.polymorph
            and not agent.hostile_near(2)):
        agent._zoo_wand_unpacked = True
        from .curse_unlock import item_in_container
        from .exceptions import AgentPanic
        from .item import Item, flatten_items
        want_w = {'death', 'cold', 'sleep', 'cancellation', 'slow monster'} if jf_config.SOKO_ZOO_PLANNER_V2 else {'death', 'fire', 'cold', 'lightning', 'magic missile', 'sleep'}
        want_p = {'full healing', 'extra healing', 'healing', 'speed'} if jf_config.SOKO_ZOO_PLANNER_V2 else {'full healing', 'extra healing', 'healing'}
        max_unpack = 5 if jf_config.SOKO_ZOO_PLANNER_V2 else 4
        cur_wt2 = int(getattr(agent.inventory.items, 'total_weight', 0) or 0)
        cap_wt2 = int(getattr(getattr(agent, 'character', None), 'carrying_capacity', 850) or 850)
        unpacked = 0
        for it in list(flatten_items(agent.inventory.items)):
            if unpacked >= max_unpack or getattr(agent.blstats, 'carrying_capacity', 0) >= 1 or agent.hostile_near(2):
                break
            in_bag = (
                item_in_container(agent, it)
                if (jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 or jf_config.SOKO_ZOO_PLANNER_V2)
                else (getattr(it, 'container', None) is not None)
            )
            if not in_bag or not it.is_unambiguous() or it.shop_status == Item.UNPAID:
                continue
            it_wt2 = int(it.weight() or 0) if callable(getattr(it, 'weight', None)) else 0
            if cur_wt2 + it_wt2 > cap_wt2 - 50:
                continue
            nm = it.object.name
            ok = (
                (it.category == nh.WAND_CLASS and nm in want_w
                 and not agent.inventory.is_known_empty(it) and it.comment != 'EMPT')
                or (it.category == nh.POTION_CLASS and nm in want_p and it.status != Item.CURSED)
                or (jf_config.SOKO_ZOO_PLANNER_V2 and it.category == nh.SCROLL_CLASS
                    and nm == 'scare monster' and it.status != Item.CURSED)
            )
            if ok:
                try:
                    agent.inventory.move_to_inventory(it)
                    cur_wt2 += it_wt2
                    unpacked += 1
                except (AgentPanic, AssertionError):
                    break
        if unpacked:
            agent.log(f'SOKO_41_WAND_UNLEASH_V1 unpacked {unpacked} wands/heals before zoo')
            try:
                agent.inventory.items.update(force=True)
            except (AgentPanic, AssertionError):
                pass
    if (jf_config.SOKO_ZOO_PERM_ELB_BEHIND_V1
            and not getattr(agent, '_zoo_perm_elb_behind_done', False)
            and not agent.character.prop.blind
            and not agent.character.prop.polymorph
            and not agent.hands_welded()
            and not agent.hostile_near(2)
            and agent.can_engrave()):
        gy, gx = int(door[0]), int(door[1])
        hy, hx = int(agent.blstats.y), int(agent.blstats.x)
        lv = agent.current_level()
        sanct = None
        if hy == gy and hx == gx + 1:
            for cy in (gy - 1, gy + 1):
                if (0 <= cy < lv.walkable.shape[0] and lv.walkable[cy, hx]
                        and not agent.monster_tracker.monster_mask[cy, hx]
                        and lv.objects[cy, hx] not in (G.BOULDER | G.TRAPS | G.DOORS | G.STAIR_UP | G.STAIR_DOWN)):
                    sanct = (cy, hx)
                    break
        if sanct is not None:
            from .item import flatten_items
            all_it = list(flatten_items(agent.inventory.items))
            wand = None
            for wname in ('digging', 'fire'):
                wand = next((
                    i for i in all_it
                    if i.is_wand() and i.is_unambiguous() and i.object.name == wname
                    and not agent.inventory.is_known_empty(i) and i.comment != 'EMPT'
                    and not (i.uses and ':' in i.uses and i.uses.split(':')[1].isdigit()
                             and int(i.uses.split(':')[1]) <= 0)
                ), None)
                if wand is not None:
                    break
            if wand is not None:
                agent._zoo_perm_elb_behind_done = True
                from .curse_unlock import item_in_container
                from .exceptions import AgentPanic
                wand_bagged = (
                    item_in_container(agent, wand)
                    if (jf_config.P35_WAVE_A_V1 or (jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 and int(getattr(agent.blstats, 'armor_class', 0)) >= 2 and wand.object.name == 'digging'))
                    else (getattr(wand, 'container', None) is not None)
                )
                if wand_bagged:
                    try:
                        wand = agent.inventory.move_to_inventory(wand)
                        agent.inventory.items.update(force=True)
                    except (AgentPanic, AssertionError):
                        wand = None
                if wand is not None:
                    try:
                        agent.move(agent.calc_direction(hy, hx, sanct[0], sanct[1]))
                        if (int(agent.blstats.y), int(agent.blstats.x)) == sanct:
                            agent.log(f'SOKO_ZOO_PERM_ELB_BEHIND_V1 burning sanctuary Elbereth at {sanct} with {wand.text!r}')
                            prev_dig = jf_config.SOKO_DIG_WAND_ELBERETH_V1
                            jf_config.SOKO_DIG_WAND_ELBERETH_V1 = True
                            try:
                                agent.engrave('Elbereth')
                                if (agent.inventory.engraving_below_me or '').lower() == 'elbereth':
                                    agent._zoo_sanctuary_pos = sanct
                            finally:
                                jf_config.SOKO_DIG_WAND_ELBERETH_V1 = prev_dig
                            agent.move(agent.calc_direction(sanct[0], sanct[1], hy, hx))
                    except (AgentPanic, AssertionError):
                        pass
                    if (int(agent.blstats.y), int(agent.blstats.x)) != (hy, hx):
                        raise AgentPanic('zoo sanctuary prep shifted hero position; reposition before door')
    if (jf_config.SOKO_ZOO_PERM_ELB_V1
            and not getattr(agent, '_zoo_perm_elb_done', False)
            and not agent.character.prop.blind
            and not agent.character.prop.polymorph
            and not agent.hands_welded()
            and agent.can_engrave()
            and (agent.inventory.engraving_below_me or '').lower() != 'elbereth'):
        from .item import flatten_items
        all_it = list(flatten_items(agent.inventory.items))
        wand = None
        for wname in ('digging', 'fire'):
            wand = next((
                i for i in all_it
                if i.is_wand() and i.is_unambiguous() and i.object.name == wname
                and not agent.inventory.is_known_empty(i) and i.comment != 'EMPT'
                and not (i.uses and ':' in i.uses and i.uses.split(':')[1].isdigit()
                         and int(i.uses.split(':')[1]) <= 0)
            ), None)
            if wand is not None:
                break
        if wand is not None:
            agent._zoo_perm_elb_done = True
            from .curse_unlock import item_in_container
            from .exceptions import AgentPanic
            wand_bagged = (
                item_in_container(agent, wand)
                if (jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 and int(getattr(agent.blstats, 'armor_class', 0)) >= 2 and wand.object.name == 'digging')
                else (getattr(wand, 'container', None) is not None)
            )
            if wand_bagged:
                try:
                    wand = agent.inventory.move_to_inventory(wand)
                    agent.inventory.items.update(force=True)
                except (AgentPanic, AssertionError):
                    wand = None
            if wand is not None:
                agent.log(f'SOKO_ZOO_PERM_ELB_V1 carving permanent Elbereth outside zoo gate with {wand.text!r}')
                prev_dig = jf_config.SOKO_DIG_WAND_ELBERETH_V1
                jf_config.SOKO_DIG_WAND_ELBERETH_V1 = True
                try:
                    agent.engrave('Elbereth')
                except (AgentPanic, AssertionError):
                    pass
                finally:
                    jf_config.SOKO_DIG_WAND_ELBERETH_V1 = prev_dig


def freshly_opened_zoo_gate(agent):
    """Return the clear, cardinal entrance for one immediate movement."""
    # lock.c:719-727 reports the successful open. hack.c:820-832
    # excludes diagonal movement through an intact doorway.
    if (agent.message or '').strip() != 'The door opens.':
        return None
    bl = agent.blstats
    gate = (int(bl.y), int(bl.x) - 1)
    state = zoo_entry_state(agent, gate)
    if (state is None or not state['ready'] or bl.prop_mask
            or bl.hunger_state >= Hunger.WEAK or bl.hitpoints * 20 < bl.max_hitpoints * 19
            or not getattr(agent.env, 'native_interface_enabled', False)
            or not at_command_boundary(agent)
            or agent.glyphs[gate] not in G.DOOR_OPENED or agent.monster_tracker.monster_mask[gate]
            or agent._hurt_recently() or agent.hostile_near(1)):
        return None
    return gate


def diagonal_allowed(agent,level):
    if not jf_config.SOKO_DIAGONAL_DOORS or level.key()!=(4,1):return False
    obs=agent.last_observation
    return (obs is not None and not any(obs['misc'])
            and not int(obs['blstats'][nh.NLE_BL_CONDITION])
            and not utils.any_in(level.objects,G.TRAPS)
            and getattr(agent.env,'native_interface_enabled',False))


def neighbors(agent,level):
    # Preserve the original cardinal ordering and RNG consumption. Additional
    # known door targets are deterministic; never target a diagonal monster.
    y,x=int(agent.blstats.y),int(agent.blstats.x)
    result=list(agent.neighbors(y,x,diagonal=False))
    if diagonal_allowed(agent,level):
        h,w=agent.glyphs.shape
        result.extend((yy,xx)for yy in(y-1,y+1)for xx in(x-1,x+1)
                      if 0<=yy<h and 0<=xx<w and agent.glyphs[yy,xx]in G.DOOR_CLOSED
                      and zoo_entry_ready(agent,(yy,xx)))
    return result
