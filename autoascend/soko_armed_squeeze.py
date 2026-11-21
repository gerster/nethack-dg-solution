"""Clear a native-confirmed top-floor pin while keeping the wielded weapon."""
from nle import nethack as nh

from .command_protocol import at_command_boundary
from .glyph import G, Hunger, MON
from .item import Item
from .level import Level
from .meal_equipment import identity


TARGETS = frozenset({'goblin', 'hill orc', 'Mordor orc', 'Uruk-hai', 'orc-captain', 'yellow mold'})


def _position(a):
    return a.blstats.y, a.blstats.x


def _condition(a):
    return int(a.last_observation['blstats'][nh.NLE_BL_CONDITION])


def _target(a, position):
    glyph = int(a.glyphs[position])
    return (MON.is_monster(glyph) and not nh.glyph_is_pet(glyph)
            and not a.monster_tracker.peaceful_monster_mask[position]
            and MON.permonst(glyph).mname in TARGETS)


def clear(logic, stance, front, target, history_start):
    a = logic.agent
    b = a.blstats
    lv = a.current_level()
    key = lv.key()
    inv = a.inventory
    if (key != (Level.SOKOBAN, 1) or _position(a) != stance
            or a.glyphs[front] not in G.BOULDER or a.glyphs[target] not in G.INVISIBLE_MON
            or not any('a monster behind the boulder' in m for m in a._message_history[history_start:])):
        return False

    # A moving monster can refuse a push once and leave on its own. Require
    # repeated occupancy on the same unfilled board before spending Luck.
    attempt = key, front, target
    attempted = logic.__dict__.setdefault('_soko_armed_squeeze_attempted', set())
    refusals = logic.__dict__.setdefault('_soko_armed_squeeze_refusals', {})
    board = frozenset(getattr(lv, 'soko_holes', ()))
    previous_board, first = refusals.get(attempt, (board, b.time))
    if previous_board != board:
        first = b.time
    refusals[attempt] = board, first
    if (b.time - first < 16 or attempt in attempted or b.gold
            or b.carrying_capacity or b.experience_level < 8
            or b.hitpoints < max(48, b.max_hitpoints * 0.74)
            or b.hunger_state >= Hunger.WEAK or _condition(a)
            or a.character.prop.polymorph or a.in_atom_operation
            or getattr(a, '_haiku_item_transaction', False)
            or not at_command_boundary(a) or a.hostile_near(3)):
        return False

    # hack.c:367-375 and 3023-3058. Without levitation, riding, polymorph,
    # or wounded legs, inv_weight() is carried weight minus weight_cap().
    # Use the bot's conservative public bound and verify the native move.
    allowance = a.character.carrying_capacity - 850
    weapon = inv.items.main_hand
    if (weapon is None or weapon.category != nh.WEAPON_CLASS
            or not weapon.is_unambiguous() or weapon.weight() > allowance
            or not getattr(inv.items, '_inventory_valid', False)):
        return False
    shield = inv.items.off_hand
    fixed = [item for item in inv.items if item.equipped]
    loose = [item for item in inv.items if not item.equipped]
    if any(item.shop_status != Item.NOT_SHOP for item in (*fixed, *loose)):
        return False
    fixed_weight = sum(item.weight() for item in fixed)
    remove_shield = fixed_weight > allowance
    if remove_shield and (shield is None or shield.status == Item.CURSED
                          or fixed_weight - shield.weight() > allowance):
        return False
    drop_loose = inv.items.total_weight > allowance
    if drop_loose and any(item.category != nh.FOOD_CLASS or not item.can_be_dropped_from_inventory()
                          for item in loose):
        return False
    attempted.add(attempt)
    weapon_id = identity(weapon)
    shield_text = shield.text.removesuffix(' (being worn)') if remove_shield else None
    job = None
    a.log(f'SOKO armed squeeze attempt {front}->{target} pack allowance={allowance} '
          f'shield removed={remove_shield} refused for {b.time - first} turns')
    with a.inventory_transaction(), a.atom_operation(allow_update=True):
        try:
            if remove_shield:
                if not inv.takeoff(shield):
                    return True
                inv.items.update(force=True)
            cache = [item for item in inv.items if not item.equipped] if drop_loose else []
            if cache:
                try:
                    inv.drop(cache, smart=False, recovery_kind='sokoban_armed_squeeze')
                finally:
                    job = inv.last_drop_recovery
                inv.items.update(force=True)
            wielded = inv.items.main_hand
            if (a.current_level() is not lv or _position(a) != stance
                    or a.glyphs[front] not in G.BOULDER or a.glyphs[target] not in G.INVISIBLE_MON
                    or wielded is None or identity(wielded) != weapon_id
                    or inv.items.total_weight > a.character.carrying_capacity - 850
                    or _condition(a) or a.hostile_near(3) or a.blstats.hitpoints < 48):
                return True
            history = len(a._message_history)
            try:
                a.direction(*front)
            finally:
                squeezed = any('squeeze yourself into a small opening' in message
                               for message in a._message_history[history:])
                if squeezed:
                    a.add_bad_luck(1, 'Sokoban armed squeeze')
                    if _position(a) == front:
                        logic._soko_squeeze_underfoot = key, front
            if not squeezed or _position(a) != front:
                return True
            a.log(f'SOKO armed squeeze reached boulder {front}')

            dy, dx = target[0] - front[0], target[1] - front[1]
            height, width = a.glyphs.shape
            lane = [(front[0] + dy * i, front[1] + dx * i) for i in range(1, 7)
                    if 0 <= front[0] + dy * i < height and 0 <= front[1] + dx * i < width]
            # monst.c lists these attack/passive types. The boulder is the
            # fighting position, and no direction is sent into unseen space.
            for _ in range(32):
                b = a.blstats
                condition = _condition(a)
                if (a.current_level() is not lv or _position(a) != front
                        or b.hitpoints < max(40, b.max_hitpoints * 0.55)
                        or b.hunger_state >= Hunger.WEAK or condition & ~nh.BL_MASK_STUN
                        or any((y, x) not in lane and max(abs(y - front[0]), abs(x - front[1])) <= 2
                               for _, y, x, _, _ in a.get_visible_monsters())):
                    break
                glyph = int(a.glyphs[target])
                if not condition and _target(a, target):
                    a.direction(*target)
                elif condition or (glyph not in G.INVISIBLE_MON and not MON.is_monster(glyph)
                                   and any(_target(a, tile) for tile in lane[1:])):
                    a.search()
                else:
                    break
        finally:
            if a.current_level() is lv and _position(a) == front:
                a.direction(*stance)
                if _position(a) == stance and a.glyphs[front] in G.BOULDER:
                    logic._soko_squeeze_underfoot = None
            if a.current_level() is lv and _position(a) == stance:
                if job is not None and inv.floor_recovery.pending(job):
                    inv.floor_recovery.recover_here(job)
                    inv.items.update(force=True)
                if remove_shield:
                    restored = next((item for item in inv.items if item.is_armor()
                                     and item.text.removesuffix(' (being worn)') == shield_text), None)
                    if restored is not None and not restored.equipped:
                        inv.wear(restored, smart=False)
                        inv.items.update(force=True)
                wielded = inv.items.main_hand
                worn = inv.items.off_hand
                a.log(f'SOKO armed squeeze returned to {stance} '
                      f'weapon={wielded is not None and identity(wielded) == weapon_id} '
                      f'shield={worn is not None and worn.equipped} cache={job["phase"] if job else "none"}')
    return True
