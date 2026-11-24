"""Clear a native-confirmed top-floor pin while keeping the wielded weapon."""
from nle import nethack as nh

from . import jf_config, utils
from .combat.monster_utils import _public_species_attacks, has_only_physical_weapon_attacks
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


def _target(a, position, targets=TARGETS):
    glyph = int(a.glyphs[position])
    return (MON.is_monster(glyph) and not nh.glyph_is_pet(glyph)
            and not a.monster_tracker.peaceful_monster_mask[position]
            and MON.permonst(glyph).mname in targets)


def _exposed_enemy(a, level, front, target):
    b = a.blstats
    if (a.current_level() is not level or _position(a) != front or _condition(a)
            or b.hitpoints * 5 < b.max_hitpoints * 2 or b.hunger_state >= Hunger.WEAK
            or not at_command_boundary(a)):
        return None
    nearby = [(int(y), int(x), mon) for _, y, x, mon, _ in a.get_visible_monsters()
              if max(abs(y - front[0]), abs(x - front[1])) <= 2]
    if len(nearby) == 1 and nearby[0][:2] == target:
        return nearby[0][2]
    return None


def attacked_from_behind_boulder(logic, level, stance, front, messages):
    """Bind a short combat response to a public hit on an already exposed hero."""
    a = logic.agent
    b = a.blstats
    weapon = a.inventory.items.main_hand
    if (level.dungeon_number != Level.SOKOBAN or level.level_number == 1
            or a.in_atom_operation or weapon is None or weapon.category != nh.WEAPON_CLASS
            or b.hitpoints * 2 < b.max_hitpoints or a.character.prop.polymorph
            or not any('a monster behind the boulder' in message for message in messages)):
        return None
    target = tuple(2 * q - p for p, q in zip(stance, front))
    enemy = _exposed_enemy(a, level, front, target)
    if (enemy is None or enemy.mmove > 12 or not has_only_physical_weapon_attacks(enemy.mname)
            or not any(f'The {enemy.mname} hits!' in message for message in messages)):
        return None
    # hack.c:153-180,367-375. The refusal and squeeze prove this contact
    # followed the blocked attempt. monst.c:1365-1367 lists a normal weapon
    # attack for the gnome king. Reject specials, passive effects and crowds.
    binding = level.key(), front, target
    attempted = logic.__dict__.setdefault('_soko_exposed_fights', set())
    if binding in attempted:
        return None
    attempted.add(binding)
    return target, enemy.mname


def fight_exposed_blocker(a, level, front, encounter):
    target, species = encounter
    a.log(f'SOKO fight exposed blocker {species} at {target} from {front}')
    for _ in range(4):
        enemy = _exposed_enemy(a, level, front, target)
        if enemy is None or enemy.mname != species:
            break
        a.melee_attack(*target)


def _probe_setup(a, allowance, fixed, loose):
    # hack.c inv_weight and mkobj.c weight count coins by rounded hundreds.
    # Keep all fixed equipment except the reversible slots explicitly selected.
    inventory = a.inventory.items
    sensor = next((item for item in loose if item.is_unambiguous()
                   and item.object.name == 'stethoscope' and item.status != Item.CURSED), None)
    if sensor is None:
        return None
    retained = sum(item.weight() for item in fixed) + sensor.weight()
    retained += sum(item.weight() for item in loose if item.category == nh.COIN_CLASS)
    for slots in ((), ('boots',), ('cloak', 'suit'), ('cloak', 'suit', 'boots')):
        armor = [(slot, getattr(inventory, slot)) for slot in slots if getattr(inventory, slot) is not None]
        if (all(item.status != Item.CURSED for _, item in armor)
                and retained - sum(item.weight() for _, item in armor) <= allowance):
            return tuple(slot for slot, _ in armor), identity(sensor)
    return None


def _probe_and_fight(a, level, front, target, sensor_name):
    sensor = next((item for item in a.inventory.items if identity(item) == sensor_name), None)
    if sensor is None or _condition(a) or not at_command_boundary(a):
        return
    # apply.c:296-327,373-427 reveals a hiding monster and prints its
    # disposition. A refused or ambiguous probe never authorizes melee.
    history = len(a._message_history)
    letter = a.inventory.items.get_letter(sensor)
    a.step(nh.Command.APPLY)
    if 'What do you want to use or apply?' not in (a.single_message or ''):
        a.step(nh.Command.ESC)
        return
    a.type_text(letter)
    if 'In what direction?' not in (a.single_message or ''):
        a.step(nh.Command.ESC)
        return
    a.direction(*target)
    status = next((message.split('Status of ', 1)[1]
                   for message in a._message_history[history:] if 'Status of ' in message), '')
    glyph = int(a.glyphs[target])
    if (not MON.is_monster(glyph) or nh.glyph_is_pet(glyph) or a.monster_tracker.peaceful_monster_mask[target]
            or any(tag in status for tag in (', peaceful', ', tame', ', fast'))):
        return
    species = MON.permonst(glyph).mname
    if not status.startswith(f'the {species} ('):
        return
    a.log(f'SOKO stethoscope identified {species} at {target}')
    profiles = _public_species_attacks()
    physical = {'bite', 'claw', 'kick', 'butt', 'tuch', 'stng'}
    for _ in range(4):
        glyph = int(a.glyphs[target])
        if (a.current_level() is not level or _position(a) != front or _condition(a)
                or a.blstats.hunger_state >= Hunger.WEAK or not MON.is_monster(glyph)
                or MON.permonst(glyph).mname != species
                or nh.glyph_is_pet(glyph) or a.monster_tracker.peaceful_monster_mask[target]):
            break
        damage = 0
        for _, y, x, monster, _ in a.get_visible_monsters():
            if (max(abs(y - front[0]), abs(x - front[1])) > 2
                    or a.monster_tracker.peaceful_monster_mask[y, x]):
                continue
            attacks = profiles.get(monster.mname)
            # monst.c and mhitu.c: ordinary physical attacks use the
            # listed dice. Weapons, specials and fast species keep control.
            if (not attacks or monster.mmove > 12
                    or any(atk['type'] not in physical or atk['damage'] != 'phys' for atk in attacks)):
                return
            damage += sum(atk['n'] * atk['d'] for atk in attacks)
        if a.blstats.hitpoints - damage < max(30, a.blstats.max_hitpoints // 3):
            break
        a.melee_attack(*target)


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
    probe_pin = jf_config.SOKO_PROBED_SQUEEZE
    probe_used = probe_pin and any(prior[0] == key for prior in attempted)
    if (b.time - first < 16 or attempt in attempted or probe_used or (b.gold and not probe_pin)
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
    temporary_slots = ()
    seen = lv.sessile.get(target)
    known_mold = bool(seen and len(seen) > 2 and seen[2] == 'yellow mold' and b.time - seen[0] <= seen[1])
    keep = None
    if probe_pin:
        setup = _probe_setup(a, allowance, fixed, loose)
        if setup is None or logic._soko_pinned_ray() is not None or inv.get_best_ranged_set()[1] is not None:
            return False
        temporary_slots, keep = setup
    elif fixed_weight > allowance:
        if shield is not None and shield.status != Item.CURSED and fixed_weight - shield.weight() <= allowance:
            temporary_slots = ('off_hand',)
        else:
            suit = inv.items.suit
            # Only one official hole remains. Keep the shield and budget
            # health and food for the known acid/engulf risk (monst.c:522-528).
            if (not jf_config.SOKO_FED_MAIL_SQUEEZE or len(board) != 1
                    or not board.issubset(logic._soko_official_match(lv)[3] or ())
                    or (a.nutrition() or 0) < 400 or b.hunger_state > Hunger.NOT_HUNGRY
                    or (not known_mold and b.hitpoints * 10 < b.max_hitpoints * 9)
                    or inv.items.cloak is not None or shield is None
                    or suit is None or suit.status == Item.CURSED):
                return False
            temporary_slots = ('suit',)
            if fixed_weight - suit.weight() > allowance:
                # A stationary mold was seen at this exact destination.
                # Retain the shield for unclassified or engulfing blockers.
                if (not known_mold or shield.status == Item.CURSED
                        or fixed_weight - suit.weight() - shield.weight() > allowance):
                    return False
                temporary_slots += ('off_hand',)
    remove_mail = 'suit' in temporary_slots
    drop_loose = inv.items.total_weight > allowance
    if drop_loose and any(not item.can_be_dropped_from_inventory()
                          or (not probe_pin and item.category != nh.FOOD_CLASS)
                          for item in loose if not probe_pin or item.category != nh.COIN_CLASS):
        return False
    attempted.add(attempt)
    weapon_id = identity(weapon)
    armor_names = [getattr(inv.items, slot).text.removesuffix(' (being worn)') for slot in temporary_slots]
    job = None
    a.log(f'SOKO armed squeeze attempt {front}->{target} pack allowance={allowance} '
          f'shield removed={"off_hand" in temporary_slots} refused for {b.time - first} turns')
    if remove_mail:
        a.log(f'SOKO fed clearance temporarily removes {armor_names!r}')
    with a.inventory_transaction(), a.atom_operation(allow_update=True):
        try:
            for slot in temporary_slots:
                armor = getattr(inv.items, slot)
                if armor is None or not inv.takeoff(armor):
                    return True
                inv.items.update(force=True)
            cache = [item for item in inv.items if not item.equipped
                     and (not probe_pin or item.category != nh.COIN_CLASS and identity(item) != keep)] if drop_loose else []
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
            direction = a.calc_direction(*front, *target)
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
            if probe_pin:
                _probe_and_fight(a, lv, front, target, keep)
                return True

            dy, dx = target[0] - front[0], target[1] - front[1]
            height, width = a.glyphs.shape
            lane = [(front[0] + dy * i, front[1] + dx * i) for i in range(1, 7)
                    if 0 <= front[0] + dy * i < height and 0 <= front[1] + dx * i < width]
            # monst.c lists these attack/passive types. The boulder is the
            # fighting position, and no direction is sent into unseen space.
            targets = TARGETS
            if remove_mail:
                targets = {'yellow mold'} if known_mold else TARGETS | {'ochre jelly'}
            following = targets - {'yellow mold'} if remove_mail else targets
            for _ in range(32):
                b = a.blstats
                condition = _condition(a)
                if remove_mail and utils.any_in(a.glyphs, G.SWALLOW):
                    # A native engulf receipt identifies the monster even
                    # when the normal target glyph is obscured (mhitu.c:1785-1838).
                    if (b.hitpoints < 28 or 'ochre jelly' not in targets
                            or not any('The ochre jelly engulfs you' in msg
                                                   for msg in a._message_history[history:])):
                        break
                    a.direction(direction)
                    continue
                if (a.current_level() is not lv or _position(a) != front
                        or b.hitpoints < max(40, b.max_hitpoints * 0.55)
                        or b.hunger_state >= Hunger.WEAK or condition & ~nh.BL_MASK_STUN
                        or any((y, x) not in lane and max(abs(y - front[0]), abs(x - front[1])) <= 2
                               for _, y, x, _, _ in a.get_visible_monsters())):
                    break
                glyph = int(a.glyphs[target])
                if not condition and _target(a, target, targets):
                    a.direction(*target)
                elif condition or (glyph not in G.INVISIBLE_MON and not MON.is_monster(glyph)
                                   and any(_target(a, tile, following) for tile in lane[1:])):
                    a.search()
                else:
                    break
        finally:
            if (a.current_level() is lv and _position(a) == front
                    and (not remove_mail or not utils.any_in(a.glyphs, G.SWALLOW))):
                a.direction(*stance)
                if _position(a) == stance and a.glyphs[front] in G.BOULDER:
                    logic._soko_squeeze_underfoot = None
            if a.current_level() is lv and _position(a) == stance:
                if job is not None and inv.floor_recovery.pending(job):
                    inv.floor_recovery.recover_here(job)
                    inv.items.update(force=True)
                for armor_text in reversed(armor_names):
                    restored = next((item for item in inv.items if item.is_armor()
                                     and item.text.removesuffix(' (being worn)') == armor_text), None)
                    if restored is not None and not restored.equipped:
                        inv.wear(restored, smart=False)
                        inv.items.update(force=True)
                wielded = inv.items.main_hand
                worn = inv.items.off_hand
                a.log(f'SOKO armed squeeze returned to {stance} '
                      f'weapon={wielded is not None and identity(wielded) == weapon_id} '
                      f'shield={worn is not None and worn.equipped} cache={job["phase"] if job else "none"}')
                if remove_mail:
                    a.log(f'SOKO fed clearance restored mail={inv.items.suit is not None} '
                          f'current weapon={wielded.text if wielded else None!r}')
    return True
