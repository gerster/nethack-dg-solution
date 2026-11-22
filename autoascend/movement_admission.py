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
    target = position[0] + int('S' in direction) - int('N' in direction), \
        position[1] + int('E' in direction) - int('W' in direction)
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
