"""Movement admission from public observations and observed action history."""
from . import jf_config


def public_pet_refusal(before, after, message, command_boundary):
    """uhitm.c:365-377: refused pet displacement is a normal native outcome.

    Require the observed pet, unchanged origin/level, fresh exact message and
    normal command/condition state. Other move mismatches remain panics.
    """
    import nle.nethack as nh
    return bool(command_boundary and before['condition'] == after['condition'] == 0
                and before['level'] == after['level']
                and before['position'] == after['position']
                and nh.glyph_is_pet(before['target_glyph'])
                and message.startswith('You stop.')
                and message.rstrip().endswith(' is in the way!'))


def retreat_rest_blocks(agent,direction,y,x):
    return bool(direction=='>' and jf_config.RETREAT_REST and
        agent.blstats.time-getattr(agent,'_last_retreat_t',-10**6)<jf_config.RETREAT_REST and
        agent.blstats.hitpoints<.95*agent.blstats.max_hitpoints and not agent.hostile_near(3) and
        (agent.current_level().stair_destination.get((y,x)) or (None,))[0]==
        getattr(agent,'_last_retreat_lv',None))


def _direction_target(position, direction):
    y, x = position
    return y + int('S' in direction) - int('N' in direction), x + int('E' in direction) - int('W' in direction)


def hold_contact_ward_exit(agent, direction):
    """Observe contact threats during combat and protect a subsequent departure."""
    from .combat.monster_utils import has_active_attack, has_engulf_or_contact_blast
    from .glyph import Hunger
    from .level import Level
    from escalation import has_ranged_attack

    bl = agent.blstats
    site = (*agent.current_level().key(), int(bl.y), int(bl.x))
    visit = getattr(agent, '_contact_ward_visit', None)
    if visit is not None and visit['site'] != site:
        visit = agent._contact_ward_visit = None
    if (site[0] not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES) or bl.depth > 7 or bl.prop_mask
            or (agent.inventory.engraving_below_me or '').lower() != 'elbereth'):
        return False

    now = int(bl.time)
    visible = [(int(y), int(x), mon) for _, y, x, mon, _ in agent.get_visible_monsters()
               if has_active_attack(mon)]
    contacts = {} if visit is None else {
        contact: seen for contact, seen in visit['contacts'].items() if now - seen <= 3}
    # Observation is safe during combat's atomic look and readback. Only the
    # ordinary movement command below may be replaced.
    for y, x, mon in visible:
        if (mon.mmove > 12 and has_engulf_or_contact_blast(mon.mname)
                and not has_ranged_attack(mon.mname)):
            contacts[(y, x, mon.mmove)] = now
    if visit is None:
        if not contacts:
            return False
        visit = agent._contact_ward_visit = dict(site=site, first_hold=None, target=None, used=0)
    visit['contacts'] = contacts
    if (direction is None or agent.in_atom_operation or agent.character.prop.polymorph
            or bl.hunger_state >= Hunger.WEAK or agent._hurt_recently(1) or visit['used'] >= 4):
        return False

    dive = agent.global_logic.dive
    if dive.shot_recently() or any(
            has_ranged_attack(mon.mname)
            or (dive._melee_ignores_elbereth(mon) if has_engulf_or_contact_blast(mon.mname)
                else dive._ignores_elbereth(mon))
            for y, x, mon in visible if max(abs(y - site[2]), abs(x - site[3])) <= 6):
        return False
    target = _direction_target(site[-2:], direction)
    recent_contact = any(max(abs(y - target[0]), abs(x - target[1])) <= 1 + (speed + 11) // 12
                         for y, x, speed in contacts)
    first_hold = visit['first_hold']
    if not recent_contact and (first_hold is None or now - first_hold > 4 or visit['target'] != target):
        return False
    if first_hold is None:
        # A short escape from one ward can lead to another in the same
        # encounter. Share the pause budget across that local departure.
        last = getattr(agent, '_last_contact_ward_hold', None)
        if last is not None:
            last_site, last_turn = last
            if (last_site[:2] == site[:2] and now - last_turn <= 12
                    and max(abs(last_site[2] - site[2]), abs(last_site[3] - site[3])) <= 2):
                return False
        visit['first_hold'] = now
        visit['target'] = target
    visit['used'] += 1
    agent._last_contact_ward_hold = site, now
    agent.log(f'WARD contact exit held at T{now}: {site[-2:]} -> {target}, wait={visit["used"]}/4')
    return True


def hold_fast_ward_exit(agent, direction):
    """Use one protected search when a requested step exposes the hero to fast melee."""
    from .combat.monster_utils import has_active_attack
    from .glyph import Hunger
    from .level import Level
    from escalation import has_ranged_attack

    bl, dive = agent.blstats, agent.global_logic.dive
    if (bl.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES, Level.SOKOBAN)
            or (bl.dungeon_number != Level.SOKOBAN and bl.depth > 7)
            or bl.prop_mask or bl.carrying_capacity or agent.character.prop.polymorph
            or bl.hunger_state >= Hunger.WEAK or dive.shot_recently() or agent._hurt_recently(1)
            or (agent.inventory.engraving_below_me or '').lower() != 'elbereth'):
        return False
    position = int(bl.y), int(bl.x)
    target = _direction_target(position, direction)
    site = (*agent.current_level().key(), *position)
    now = int(bl.time)
    previous = getattr(agent, '_fast_ward_hold', None)
    same_hold = previous is not None and previous[0] == site and now - previous[1] <= 12
    observe_unseen = jf_config.SOKO_UNSEEN_WARD_EXIT and bl.dungeon_number == Level.SOKOBAN
    if not jf_config.DECISION1_FAST_WARD_EXIT and not observe_unseen:
        return False
    used, last_danger = previous[2:] if same_hold else (0, -1)
    if used >= 12:
        agent._fast_ward_hold = site, now, used, last_danger
        return False
    threats = [(int(y), int(x), mon) for _, y, x, mon, _ in agent.get_visible_monsters()
               if has_active_attack(mon)]
    nearby = [mon for y, x, mon in threats
              if max(abs(y - position[0]), abs(x - position[1])) <= 2]
    if not jf_config.DECISION1_FAST_WARD_EXIT and not same_hold and not any(
            mon.mname == 'unknown' for mon in nearby):
        return False

    # An unseen glyph describes the hero's sight. onscary() checks the
    # monster's own sight and class (monmove.c:164-181).
    if any((dive._melee_ignores_elbereth(mon) if observe_unseen and mon.mname == 'unknown'
            else dive._ignores_elbereth(mon)) for mon in nearby):
        return False
    # onscary() only protects the occupied square (monmove.c:164-181).
    # mon.c:639-672 rounds monster speed into actions of 12 movement each.
    # Include the case where a mon moves on all its actions and ends
    # adjacent. That leaves the hero without the ward on the next command
    # even when the first step did not draw an attack (monmove.c:603-649).
    if any(max(abs(y - position[0]), abs(x - position[1])) <= 6 and has_ranged_attack(mon.mname)
           for y, x, mon in threats):
        return False
    danger = [mon.mname for y, x, mon in threats if mon.mmove > 12
              and getattr(mon, 'mlevel', 0) >= 3
              and max(abs(y - target[0]), abs(x - target[1])) <= 1 + (mon.mmove + 11) // 12]
    # A brief loss of sight does not clear the previous approach. Let the
    # ward cover two further observation turns before leaving the corner.
    if not danger and (not same_hold or now - last_danger > 2):
        return False
    agent._fast_ward_hold = site, now, used + 1, now if danger else last_danger
    agent.log(f'WARD exit held: {position} -> {target}, danger={danger}, search={used + 1}/12')
    return True


def hold_thief_ward_exit(agent, direction):
    """Read current threats before yielding the protection of a verified ward."""
    from .combat.disengage import separation
    from .combat.monster_utils import has_active_attack
    from .glyph import G, Hunger, MON
    from .level import Level
    from escalation import has_ranged_attack

    bl, dive = agent.blstats, agent.global_logic.dive
    items = agent.inventory.items
    if (bl.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES)
            or bl.prop_mask or agent.character.prop.polymorph or bl.hunger_state >= Hunger.WEAK
            or agent._hurt_recently(1) or dive.shot_recently()
            or (agent.inventory.engraving_below_me or '').lower() != 'elbereth'
            or (items.main_hand is None and items.off_hand is None)):
        return False

    position = int(bl.y), int(bl.x)
    target = _direction_target(position, direction)
    y, x = target
    if (not (0 <= y < agent.glyphs.shape[0] and 0 <= x < agent.glyphs.shape[1])
            or agent.monster_tracker.monster_mask[target] or agent.glyphs[target] in G.PETS):
        return False

    threats = [((int(y), int(x)), mon) for _, y, x, mon, _ in agent.get_visible_monsters()
               if separation(position, (y, x)) <= 6 and has_active_attack(mon)]
    # monst.c:594–609,1925–1929 gives nymphs and monkeys AD_SITM. A move
    # into the next approach square can expose the following action to theft.
    # monmove.c:164–181,601–649 protects the hero on the ward from these contacts.
    thieves = [mon.mname for spot, mon in threats
               if (mon.mname == 'monkey' or ord(mon.mlet) == MON.S_NYMPH)
               and 1 < separation(position, spot) and separation(target, spot) < separation(position, spot)
               and separation(target, spot) <= 2]
    if not thieves or any(has_ranged_attack(mon.mname)
                          or (separation(position, spot) <= 2 and dive._ignores_elbereth(mon))
                          for spot, mon in threats):
        return False

    site = (*agent.current_level().key(), *position)
    now = int(bl.time)
    previous = getattr(agent, '_thief_ward_hold', None)
    held = previous[2] if previous and previous[0] == site and now - previous[1] <= 12 else 0
    agent._thief_ward_hold = site, now, min(held + 1, 4)
    if held >= 4:
        return False
    agent.log(f'THIEF ward exit held: {position} -> {target}, thieves={thieves}, search={held + 1}/4')
    return True


def public_involuntary_displacement(before, after, command_boundary):
    """allmain.c:240-251: known Teleportation may move after a normal turn.

    Classify only a distant same-level displacement with previously observed
    teleportitis; not proof of the hidden cause. Other mismatches still panic.
    """
    return bool(command_boundary and before.get('teleportitis') is True
                and before['condition'] == after['condition'] == 0
                and before['level'] == after['level']
                and after['t'] > before['t']
                and max(abs(a-b) for a,b in zip(before['position'],after['position'])) > 1)
