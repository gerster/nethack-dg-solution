"""Zero-churn container helper, prompt-safe scroll/holy-water execution, and
Strip-to-Cursed armor lockout recovery (NetHack 3.6.7 read.c:2588-2658, potion.c:1225).
"""
from __future__ import annotations

from nle import nethack as nh
from nle.nethack import actions as A

from . import item_id, jf_config, objects as O, power, utils
from .exceptions import AgentChangeStrategy, AgentFinished, AgentPanic
from .glyph import G, Hunger, SS
from .item import Item, flatten_items


def item_in_container(agent, item) -> bool:
    """True when `item` came from flatten_items inside a container rather than top-level pack."""
    return not any(x is item for x in agent.inventory.items)


def ensure_in_main_inventory(agent, item):
    """Move `item` out of a bag/container into top-level inventory if needed."""
    if item is None:
        return None
    if not item_in_container(agent, item):
        return item
    moved = agent.inventory.move_to_inventory(item)
    agent.inventory.items.update(force=True)
    return moved


def _screen_text(agent) -> str:
    obs = getattr(agent, 'last_observation', None)
    if obs is None or 'tty_chars' not in obs:
        return ''
    return '\n'.join(bytes(r).decode('latin-1') for r in obs['tty_chars'])


def read_scroll_safe(agent, scroll, *, prefer_scroll_id: bool = False) -> bool:
    """Prompt-safe scroll reader supporting both known and trial-read scrolls."""
    try:
        scroll = ensure_in_main_inventory(agent, scroll)
    except (AgentPanic, AssertionError):
        return False
    if scroll is None or not any(x is scroll for x in agent.inventory.items):
        return False
    letter = agent.inventory.items.get_letter(scroll)
    if not letter:
        return False

    agent._unbox_now = False
    with agent.atom_operation():
        agent.step(A.Command.READ)
        prompt = (agent.single_message or '') + ' ' + (agent.message or '')
        if 'What do you want to read?' not in prompt:
            agent.step(A.Command.ESC)
            return False
        agent.type_text(letter)
        for _ in range(4):
            msg = agent.message or ''
            scr = _screen_text(agent)
            if 'center the cloud' in msg:
                agent.answer_cloud_prompt()
                break
            if 'genocide' in msg and ('What monster' in msg or 'What class' in msg):
                if jf_config.GENOCIDE_TARGETS:
                    tgt = 'c' if 'What class' in msg else ('soldier ant' if agent.blstats.depth <= 12 else 'minotaur')
                else:
                    tgt = 'raven' if 'What monster' in msg else 'B'
                agent.type_text(tgt)
                agent.step(A.MiscAction.MORE)
                agent.log(f'CURSE_UNLOCK genocide: {tgt}')
                continue
            if ('identify' in msg and 'Choose an item' in msg) or 'What would you like to identify' in scr:
                if prefer_scroll_id:
                    rank = {
                        nh.SCROLL_CLASS: 0,
                        nh.WAND_CLASS: 1,
                        nh.POTION_CLASS: 2,
                        nh.RING_CLASS: 3,
                        nh.AMULET_CLASS: 4,
                    }
                else:
                    rank = {
                        nh.RING_CLASS: 0,
                        nh.WAND_CLASS: 1,
                        nh.AMULET_CLASS: 2,
                        nh.POTION_CLASS: 3,
                        nh.SCROLL_CLASS: 4,
                    }
                cands = sorted(
                    (i for i in agent.inventory.items if i.category in rank and not i.is_unambiguous()),
                    key=lambda i: rank[i.category],
                )
                if cands:
                    pick = cands[0]
                    agent.type_text(agent.inventory.items.get_letter(pick))
                    agent.step(A.MiscAction.MORE)
                    agent.log(f'CURSE_UNLOCK identify picked {pick.text!r}')
                else:
                    agent.step(A.Command.ESC)
                continue
            if 'What do you want to charge' in msg:
                order = ['wishing', 'digging', 'death', 'teleportation', 'striking', 'sleep', 'cold', 'fire', 'lightning']
                wands = [i for i in agent.inventory.items if i.category == nh.WAND_CLASS]
                known = [i for i in wands if i.is_unambiguous()]
                known.sort(key=lambda i: order.index(i.object.name) if i.object.name in order else len(order))
                pick = (known or wands or [None])[0]
                if pick is not None:
                    agent.type_text(agent.inventory.items.get_letter(pick))
                else:
                    agent.step(A.Command.ESC)
                continue
            if 'Where do you want to center' in msg or 'Pick an object' in msg:
                agent.step(A.Command.ESC)
                continue
            break

    result_msg = agent.message or ''
    if jf_config.ITEM_ID_MSGS and not scroll.is_unambiguous():
        item_id.learn(agent, scroll, result_msg)
    if 'ceiling rumbles' in result_msg:
        agent._unbox_now = True
    agent.inventory.items.update(force=True)
    return True


def dip_in_holy_water_safe(agent, target, water) -> bool:
    """Dip a cursed `target` item into a blessed potion of water (holy water)."""
    try:
        if not target.equipped:
            target = ensure_in_main_inventory(agent, target)
        water = ensure_in_main_inventory(agent, water)
    except (AgentPanic, AssertionError):
        return False
    if target is None or water is None:
        return False
    if not any(x is target for x in agent.inventory.items) or not any(x is water for x in agent.inventory.items):
        return False
    if not (water.is_unambiguous() and water.object.name == 'water' and water.status == Item.BLESSED):
        return False
    t_letter = agent.inventory.items.get_letter(target)
    w_letter = agent.inventory.items.get_letter(water)
    if not t_letter or not w_letter:
        return False

    with agent.atom_operation():
        agent.step(A.Command.DIP)
        smsg = (agent.single_message or '') + ' ' + (agent.message or '')
        if 'What do you want to dip?' not in smsg:
            agent.step(A.Command.ESC)
            return False
        agent.type_text(t_letter)
        smsg2 = agent.single_message or ''
        if 'Dip ' in smsg2 and 'into the ' in smsg2:
            agent.type_text('n')
        smsg3 = (agent.single_message or '') + ' ' + (agent.message or '')
        if not ('What do you want to dip ' in smsg3 and ' into?' in smsg3):
            agent.step(A.Command.ESC)
            return False
        agent.type_text(w_letter)

    agent.inventory.items.update(force=True)
    return True


def find_cursed_armor_blocker(agent, min_ac_gain: int = 2):
    """Return (cursed_blocker, best_unworn_upgrade, ac_gain) if cursed worn armor blocks a >= min_ac_gain upgrade."""
    items = agent.inventory.items
    all_items = list(flatten_items(items))
    cloak = items.cloak
    suit = items.suit
    main = items.main_hand

    best = None  # (ac_gain, blocker, cand)
    for cand in all_items:
        if not cand.is_armor() or cand.equipped or not cand.is_unambiguous():
            continue
        if cand.shop_status in (Item.UNPAID, Item.FOR_SALE) or cand.status == Item.CURSED:
            continue
        if jf_config.KEEP_MAGIC_BOOTS and power.never_wear(cand):
            continue
        # Only plain non-magical armor or publicly non-cursed magical armor
        if getattr(cand.object, 'mgc', 0) and not getattr(cand, 'buc_seen', False) and cand.status not in (Item.BLESSED,):
            continue
        slot = cand.object.sub
        if slot == O.ARM_SHIELD and main is not None and getattr(main.objs[0], 'bi', False):
            continue
        incumbent = next((i for i in items if i.is_armor() and i.equipped and i.objs[0].sub == slot), None)
        old_ac = incumbent.get_ac() if incumbent is not None else 0
        new_ac = cand.get_ac()
        ac_gain = old_ac - new_ac
        if ac_gain < min_ac_gain:
            continue

        blocker = None
        if slot in (O.ARM_SUIT, O.ARM_SHIRT) and cloak is not None and cloak.status == Item.CURSED:
            blocker = cloak
        elif slot == O.ARM_SHIRT and suit is not None and suit.status == Item.CURSED:
            blocker = suit
        elif incumbent is not None and incumbent.status == Item.CURSED:
            blocker = incumbent

        if blocker is not None:
            if best is None or ac_gain > best[0]:
                best = (ac_gain, blocker, cand)

    if best is None:
        return None
    ac_gain, blocker, cand = best
    return blocker, cand, ac_gain


def _calm_for_armor_ritual(agent) -> bool:
    bl = agent.blstats
    if (agent.character.prop.polymorph
            or agent.character.prop.blind
            or agent.character.prop.hallu
            or agent.hostile_near(3)
            or bl.hitpoints < 0.70 * max(1, bl.max_hitpoints)
            or bl.hunger_state >= Hunger.WEAK):
        return False
    obs = getattr(agent, 'last_observation', None)
    if obs is not None and 'blstats' in obs:
        cond = int(obs['blstats'][nh.NLE_BL_CONDITION])
        if cond & (nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU | nh.BL_MASK_BLIND):
            return False
    lv = agent.current_level()
    y, x = int(bl.y), int(bl.x)
    if lv.shop[y, x] or lv.shop_interior[y, x]:
        return False
    return True


def _safe_for_unknown_scroll_read(agent, *, allow_fire: bool = True) -> bool:
    bl = agent.blstats
    lv = agent.current_level()
    y0, x0 = int(bl.y), int(bl.x)
    if lv.objects[y0, x0] in G.ALTAR:
        return False
    if agent.get_visible_monsters():
        return False
    if allow_fire:
        mons = utils.isin(agent.glyphs, G.MONS) & ~utils.isin(agent.glyphs, G.PETS)
        mons[y0, x0] = False
        ys, xs = mons.nonzero()
        if any(max(abs(int(y) - y0), abs(int(x) - x0)) <= 8 for y, x in zip(ys, xs)):
            return False
    return True


def _open_room_for_earth(agent) -> bool:
    bl = agent.blstats
    lv = agent.current_level()
    y0, x0 = int(bl.y), int(bl.x)
    if lv.objects[y0, x0] in G.DOORS or lv.objects[y0, x0] not in (SS.S_room, SS.S_darkroom):
        return False
    open_nb = sum(
        1 for yy, xx in agent.neighbors(y0, x0, shuffle=False)
        if lv.walkable[yy, xx] and lv.objects[yy, xx] not in G.DOORS
    )
    return open_nb >= 6


def _strip_noncursed_except(agent, keep_blocker) -> int:
    """Take off all removable non-cursed worn armor layers except `keep_blocker`."""
    removed = 0
    # Respect NetHack takeoff dependencies: cloak -> suit -> shirt -> shield/helm/gloves/boots
    order = ('cloak', 'suit', 'shirt', 'off_hand', 'helm', 'gloves', 'boots')
    for attr in order:
        if agent.hostile_near(2):
            break
        piece = getattr(agent.inventory.items, attr, None)
        if piece is None or piece is keep_blocker or not piece.is_armor() or not piece.equipped:
            continue
        if piece.status == Item.CURSED:
            continue
        if attr == 'suit' and agent.inventory.items.cloak is not None:
            continue
        if attr == 'shirt' and (agent.inventory.items.cloak is not None or agent.inventory.items.suit is not None):
            continue
        if attr == 'gloves' and agent.inventory.items.main_hand is not None and agent.inventory.items.main_hand.status == Item.CURSED:
            continue
        try:
            agent.inventory.takeoff(piece)
            agent.inventory.items.update(force=True)
            removed += 1
        except (AgentPanic, AssertionError):
            agent.inventory.items.update(force=True)
    return removed


def _restore_and_upgrade_armor(agent, target_upgrade=None) -> None:
    """Ensure any newly uncursed blocker is removed, `target_upgrade` goes on, and all best gear is restored."""
    try:
        agent.inventory.items.update(force=True)
        if target_upgrade is not None and item_in_container(agent, target_upgrade):
            extract_ok = True
            if jf_config.P30_CURSE_UNLOCK_WT_GUARD_V1:
                slot = getattr(getattr(target_upgrade, 'object', None), 'sub', None)
                cloak = agent.inventory.items.cloak
                suit = agent.inventory.items.suit
                inc = next((i for i in agent.inventory.items if i.is_armor() and i.equipped and getattr(i.objs[0], 'sub', None) == slot), None)
                still_blocked = (
                    (slot in (O.ARM_SUIT, O.ARM_SHIRT) and cloak is not None and cloak.status == Item.CURSED)
                    or (slot == O.ARM_SHIRT and suit is not None and suit.status == Item.CURSED)
                    or (inc is not None and inc.status == Item.CURSED)
                )
                cur_wt = int(getattr(agent.inventory.items, 'total_weight', 0) or 0)
                cap_wt = int(getattr(getattr(agent, 'character', None), 'carrying_capacity', 850) or 850)
                up_wt = int(target_upgrade.weight() or 0) if callable(getattr(target_upgrade, 'weight', None)) else 0
                if still_blocked or (cur_wt + up_wt > cap_wt - 40):
                    extract_ok = False
            if extract_ok:
                try:
                    target_upgrade = ensure_in_main_inventory(agent, target_upgrade)
                except (AgentPanic, AssertionError):
                    pass
        agent.inventory.wear_best_stuff().run()
        agent.inventory.items.update(force=True)
        # If JF_ARMOR_RISK (+2 unknown-BUC penalty) left the newly unlocked slot worse than target_upgrade,
        # wear target_upgrade explicitly once its blocker is gone or uncursed.
        if (target_upgrade is not None
                and any(x is target_upgrade for x in agent.inventory.items)
                and not target_upgrade.equipped
                and target_upgrade.status != Item.CURSED
                and target_upgrade.is_armor()
                and target_upgrade.is_unambiguous()):
            slot = target_upgrade.object.sub
            inc = next((i for i in agent.inventory.items if i.is_armor() and i.equipped and i.objs[0].sub == slot), None)
            cloak = agent.inventory.items.cloak
            suit = agent.inventory.items.suit
            outer_cursed = (
                (slot in (O.ARM_SUIT, O.ARM_SHIRT) and cloak is not None and cloak.status == Item.CURSED)
                or (slot == O.ARM_SHIRT and suit is not None and suit.status == Item.CURSED)
            )
            old_ac = inc.get_ac() if inc is not None else 0
            if not outer_cursed and (inc is None or inc.status != Item.CURSED) and target_upgrade.get_ac() < old_ac:
                try:
                    if slot in (O.ARM_SUIT, O.ARM_SHIRT) and cloak is not None and cloak.equipped:
                        agent.inventory.takeoff(cloak)
                        agent.inventory.items.update(force=True)
                    if slot == O.ARM_SHIRT and agent.inventory.items.suit is not None and agent.inventory.items.suit.equipped:
                        agent.inventory.takeoff(agent.inventory.items.suit)
                        agent.inventory.items.update(force=True)
                    if inc is not None and inc.equipped:
                        agent.inventory.takeoff(inc)
                        agent.inventory.items.update(force=True)
                    agent.inventory.wear(target_upgrade)
                    agent.inventory.items.update(force=True)
                    agent.inventory.wear_best_stuff().run()
                    agent.inventory.items.update(force=True)
                except (AgentPanic, AssertionError):
                    agent.inventory.items.update(force=True)
    except (AgentChangeStrategy, AgentFinished):
        raise
    except (AgentPanic, AssertionError):
        try:
            agent.inventory.items.update(force=True)
        except Exception:
            pass


def try_unlock_cursed_armor(
    agent,
    *,
    at_solved_41: bool = False,
    min_ac_gain: int = 2,
    allow_medium_scrolls: bool = False,
) -> bool:
    """Execute the zero-churn cursed-armor unlock cascade when carrying a blocked >= min_ac_gain upgrade.

    Cascade:
      1. Holy water (`#dip` cursed blocker into blessed water, including from bags)
      2. Known non-cursed `remove curse` scroll (including from bags)
      3. Known non-cursed `identify` scroll (preferring unknown scrolls to reveal `remove curse`/`enchant armor`)
      4. Strip-to-Cursed Isolation (`read.c:2604, 2643`): strip removable non-cursed armor inside a
         `try ... finally:` block so `some_armor(&youmonst)` targets ONLY the cursed blocker, making
         `enchant armor` (uncurses!), `remove curse` (uncurses!), and `destroy armor` (vaporizes ONLY
         the cursed blocker when `len(worn) == 1`!) all safe Soft-AC unlockers.
    """
    if not _calm_for_armor_ritual(agent):
        return False

    found = find_cursed_armor_blocker(agent, min_ac_gain=min_ac_gain)
    if found is None:
        return False
    blocker, upgrade, ac_gain = found
    cur_ac = int(agent.blstats.armor_class)
    # Zero-churn Soft-AC guard: only act when hero is genuinely Soft-AC (>= 2) or has free Rung 1/2 for >=4 AC.
    if cur_ac <= 1 and ac_gain < 4:
        return False
    allow_unknown_scrolls = bool(allow_medium_scrolls) and ((cur_ac >= 2 and ac_gain >= 4) if not at_solved_41 else (cur_ac >= 2 and ac_gain >= 3))

    acted = False
    for _pass in range(3):
        if not _calm_for_armor_ritual(agent):
            break
        found = find_cursed_armor_blocker(agent, min_ac_gain=min_ac_gain)
        if found is None:
            break
        blocker, upgrade, ac_gain = found
        all_it = list(flatten_items(agent.inventory.items))

        # Rung 1: Holy water #dip
        hw = next((
            i for i in all_it
            if i.category == nh.POTION_CLASS and i.is_unambiguous()
            and i.object.name == 'water' and i.status == Item.BLESSED
            and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
        ), None)
        if hw is not None:
            agent.log(f'CURSE_UNLOCK Rung 1: dipping {blocker.text!r} into {hw.text!r}')
            if dip_in_holy_water_safe(agent, blocker, hw):
                acted = True
                _restore_and_upgrade_armor(agent, upgrade)
                continue

        # Rung 2: Known non-cursed scroll of remove curse
        rc = next((
            i for i in all_it
            if i.category == nh.SCROLL_CLASS and i.is_unambiguous()
            and i.object.name == 'remove curse' and i.status != Item.CURSED
            and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
        ), None)
        if rc is not None:
            agent.log(f'CURSE_UNLOCK Rung 2: reading {rc.text!r}')
            if read_scroll_safe(agent, rc):
                acted = True
                _restore_and_upgrade_armor(agent, upgrade)
                continue

        # Rung 3: Known identify scroll when carrying unknown non-cursed scrolls
        unk_scrolls = [
            i for i in all_it
            if i.category == nh.SCROLL_CLASS and not i.is_unambiguous()
            and 'labeled' in (i.text or '') and 'unlabeled' not in (i.text or '')
            and i.status != Item.CURSED and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
        ]
        if allow_unknown_scrolls and unk_scrolls:
            id_scr = next((
                i for i in all_it
                if i.category == nh.SCROLL_CLASS and i.is_unambiguous()
                and i.object.name == 'identify' and i.status != Item.CURSED
                and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
            ), None)
            if id_scr is not None:
                try:
                    ensure_in_main_inventory(agent, unk_scrolls[0])
                except (AgentPanic, AssertionError):
                    pass
                agent.log(f'CURSE_UNLOCK Rung 3: reading {id_scr.text!r} to identify carried scroll')
                if read_scroll_safe(agent, id_scr, prefer_scroll_id=True):
                    acted = True
                    continue

        # Rung 4: Strip-to-Cursed Isolation (known enchant armor, or safe unknown scrolls)
        known_ea = next((
            i for i in all_it
            if i.category == nh.SCROLL_CLASS and i.is_unambiguous()
            and i.object.name == 'enchant armor' and i.status != Item.CURSED
            and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
            and (blocker.modifier is None or blocker.modifier <= 3)
        ), None)

        tried_labels = getattr(agent, '_curse_unlock_read_labels', None)
        if tried_labels is None:
            tried_labels = set()
            agent._curse_unlock_read_labels = tried_labels

        safe_unk = []
        if known_ea is None and allow_unknown_scrolls and _safe_for_unknown_scroll_read(agent):
            open_earth_ok = _open_room_for_earth(agent)
            for s in unk_scrolls:
                lbl = (s.text or '').split(' labeled ')[-1].split(' (')[0]
                if lbl in tried_labels:
                    continue
                names = {o.name for o in (s.objs or ())}
                if not names:
                    continue
                if names <= item_id.SCROLL_SAFE:
                    safe_unk.append((0, s, lbl, False))
                elif allow_medium_scrolls and names <= (item_id.SCROLL_SAFE | item_id.SCROLL_MEDIUM) and agent.blstats.hitpoints >= 35:
                    # 20..100 zm group: excludes earth/punishment/amnesia/create monster; includes destroy armor
                    safe_unk.append((1, s, lbl, 'destroy armor' in names))
                elif (allow_medium_scrolls and at_solved_41 and ac_gain >= 3 and agent.blstats.hitpoints >= 45
                      and ('earth' not in names or open_earth_ok)
                      and int(getattr(s, 'count', 1)) == 1):
                    # Solved 4:1 pre-zoo last resort when locked out of >= +3 AC mithril/plate
                    safe_unk.append((2, s, lbl, 'destroy armor' in names))
            safe_unk.sort(key=lambda t: t[0])

        if known_ea is None and not safe_unk:
            break

        try:
            _strip_noncursed_except(agent, blocker)
            worn_now = [i for i in agent.inventory.items if i.is_armor() and i.equipped]
            isolated_single = (len(worn_now) == 1 and worn_now[0].status == Item.CURSED)
            chosen = None
            chosen_lbl = None
            if known_ea is not None and worn_now and all(w.status == Item.CURSED for w in worn_now):
                chosen = known_ea
            elif safe_unk:
                for _, s, lbl, has_destroy in safe_unk:
                    if has_destroy and not isolated_single:
                        continue
                    chosen = s
                    chosen_lbl = lbl
                    break
            if chosen is None:
                break
            if chosen_lbl is not None:
                tried_labels.add(chosen_lbl)
            agent.log(
                f'CURSE_UNLOCK Rung 4 Strip-to-Cursed (isolated={isolated_single}, worn={len(worn_now)}): '
                f'reading {chosen.text!r}'
            )
            if read_scroll_safe(agent, chosen, prefer_scroll_id=True):
                acted = True
        finally:
            _restore_and_upgrade_armor(agent, upgrade)

    after = find_cursed_armor_blocker(agent, min_ac_gain=min_ac_gain)
    if acted:
        agent.log(f'CURSE_UNLOCK finish: unlocked={after is None}, AC={agent.blstats.armor_class}')
    return acted
