"""Bounded public-state escape through one necessary floor trap.

NetHack3.6.7 trap.c:1118-1173: gear can rust; iron golem/gremlin
forms have extra effects. trap.c:1054-1069: a squeaky board wakes nearby
monsters. The Mines use that crossing only to recover a known main-dungeon exit.
trap.c:1178-1244,3093-3121 governs falling into and climbing out of a pit.
trap.c:1107-1116,4485-4495: sleeping gas can interrupt movement for up to
25 turns, and the ordinary untrap command cannot disable it.
"""
import json
import numpy as np
from nle import nethack as nh
from . import jf_config, utils
from .combat.monster_utils import has_active_attack
from .command_protocol import at_command_boundary
from .glyph import G, SS, Hunger, MON
from .level import Level


LOCAL_RETURN_STEPS = 12


def _eligible_types(level):
    types = []
    if jf_config.RUST_EXIT_RECOVERY and level.dungeon_number != Level.SOKOBAN:
        types.append(SS.S_rust_trap)
    if jf_config.DECISION1_MINES_BOARD_EXIT and level.dungeon_number == Level.GNOMISH_MINES:
        types.append(SS.S_squeaky_board)
    if jf_config.DECISION1_PIT_EXIT and level.dungeon_number == Level.DUNGEONS_OF_DOOM:
        types.append(SS.S_pit)
    if jf_config.DECISION1_SLEEP_TRAP_EXIT and level.dungeon_number == Level.DUNGEONS_OF_DOOM:
        types.append(SS.S_sleeping_gas_trap)
    return types


def permitted_cell(a, level):
    permission = getattr(a, '_rust_exit_permission', None)
    if permission is None:
        return None
    key, cell = permission
    if (key != level.key() or a.character.prop.polymorph
            or level.objects[cell] not in _eligible_types(level)):
        return None
    return cell


def healthy(a):
    b = a.blstats
    if (a.character.prop.polymorph or a.character.prop.blind or a.character.prop.hallu
            or b.prop_mask & (nh.BL_MASK_STUN | nh.BL_MASK_CONF)
            or b.hitpoints < 0.8 * b.max_hitpoints or any(a.last_observation['misc'])):
        return False
    mask = a.monster_tracker.monster_mask & ~a.monster_tracker.peaceful_monster_mask
    y, x = int(b.y), int(b.x)
    return not mask[max(0,y-2):y+3, max(0,x-2):x+3].any()


def public_trap_cut(a, level, stairs):
    """Public structural proof, never permission to cross an arbitrary trap.

    Keep native doorway geometry (hack.c:828-882); deliberately ignore moving
    blockers/controller forbids and allow squeezing regardless of weight. If
    even this more permissive graph lacks a trap-free exit, waiting for a
    moving blocker cannot restore a known safe route. Actual crossing still
    uses full native BFS, one rust cell, health/form guards and twelve moves.
    """
    walkable = level.walkable & ~utils.isin(level.objects,G.TRAPS)
    diagonally = (walkable & ~utils.isin(level.objects,G.DOORS)
                  & (level.objects != -1) & ~level.intact_doors)
    dis = utils.bfs(int(a.blstats.y),int(a.blstats.x),walkable=walkable,
                    walkable_diagonally=diagonally,can_squeeze=True)
    return bool(stairs) and not any(dis[p]>=0 for p in stairs)


def _safe_sleep_crossing(a, cell):
    b = a.blstats
    if b.hunger_state >= Hunger.WEAK or b.prop_mask or a.in_atom_operation or not at_command_boundary(a):
        return False
    y, x = cell
    nearby = np.s_[max(0, y - 5):y + 6, max(0, x - 5):x + 6]
    visible = a.glyphs[nearby]
    hostile = a.monster_tracker.monster_mask[nearby] & ~a.monster_tracker.peaceful_monster_mask[nearby]
    return not any(not MON.is_monster(glyph) or has_active_attack(MON.permonst(glyph))
                   for glyph in visible[hostile])


def _main_downstairs(level):
    next_level = Level.DUNGEONS_OF_DOOM, level.level_number + 1
    return [tuple(map(int, p)) for p, link in level.get_stairs(down=True).items()
            if link is None or link[0] == next_level]


def plan(a):
    if not (jf_config.RUST_EXIT_RECOVERY or jf_config.DECISION1_MINES_BOARD_EXIT
            or jf_config.DECISION1_PIT_EXIT or jf_config.DECISION1_SLEEP_TRAP_EXIT):
        return None
    level = a.current_level()
    types = _eligible_types(level)
    if not types or getattr(a, '_rust_exit_permission', None) or not healthy(a):
        return None
    traps = utils.isin(level.objects, tuple(types))
    if not traps.any():
        return None
    # Do not combine this permission with an existing general trap traversal.
    if a._last_turn - a._allow_walking_through_traps_turn <= 50:
        return None
    dis = a.bfs()
    component = tuple(map(tuple, np.argwhere(dis >= 0).tolist()))
    stairs = tuple(tuple(map(int,p))for p in level.get_stairs(all=True))
    if not stairs or any(dis[p] >= 0 for p in stairs):
        a._rust_exit_wait = None
        return None
    main_returns = {}
    if SS.S_squeaky_board in types and at_command_boundary(a) and a.blstats.hunger_state < Hunger.WEAK:
        main_returns = {tuple(map(int, p)): tuple(map(int, dest[0]))
                        for p, dest in level.get_stairs(up=True).items()
                        if dest is not None and dest[0][0] == Level.DUNGEONS_OF_DOOM}
    candidates = []
    for y, x in np.argwhere(traps):
        p = int(y), int(x)
        if level.shop[p] or level.shop_interior[p]:
            continue
        if level.objects[p] == SS.S_squeaky_board and not main_returns:
            continue
        if any(max(abs(y-cy),abs(x-cx)) == 1 for cy,cx in component):
            candidates.append(p)
    if not candidates:
        return None
    structural_cut = public_trap_cut(a, level, stairs)
    key = (level.key(), component)
    wait = getattr(a, '_rust_exit_wait', None)
    if wait is None or wait[0] != key:
        a._rust_exit_wait = key, int(a.blstats.time)
        if not structural_cut:
            return None
        wait = a._rust_exit_wait
    if not structural_cut and a.blstats.time - wait[1] < 100:
        return None
    tries = a.__dict__.setdefault('_rust_exit_tries', {})
    for cell in sorted(candidates):
        trap_type = level.objects[cell]
        sleep = trap_type == SS.S_sleeping_gas_trap
        if tries.get((level.key(), cell), 0) >= (1 if sleep else 3):
            continue
        pit = trap_type == SS.S_pit
        if pit and (not structural_cut or not at_command_boundary(a) or a.blstats.hunger_state >= Hunger.WEAK):
            continue
        if sleep and (not structural_cut or not _safe_sleep_crossing(a, cell)):
            continue
        goals = stairs
        if trap_type == SS.S_squeaky_board:
            goals = main_returns
        elif sleep:
            goals = _main_downstairs(level)
        a._rust_exit_permission = level.key(), cell
        a.last_bfs_step = -1
        try:
            opened = a.bfs()
            exits = [p for p in goals if opened[p] >= 0]
            if not exits:
                continue
            goal = min(exits, key=lambda p: opened[p])
            rng = a.rng.get_state()
            try:
                path = [tuple(map(int,p))for p in a.path(int(a.blstats.y), int(a.blstats.x), *goal, dis=opened)]
            finally:
                a.rng.set_state(rng)
            if cell not in path or path.index(cell)+1 >= len(path):
                continue
            # Stop immediately beyond the selected trap, not at distant stairs.
            route = path[:path.index(cell)+2]
            if level.objects[route[-1]] in G.TRAPS:
                continue
            if sleep and (len(route) - 1 > 12 or not level.was_on[route[-1]]):
                continue
            phase = 'cross'
            if len(route)-1 > 12:
                # Approach in ordinary trap-avoiding space first. Never extend
                # the twelve-input crossing allowance or grant permission on
                # this leg (hack.c:861-878, normal travel avoids seen traps).
                destination = route[12]
                a._rust_exit_permission = None
                a.last_bfs_step = -1
                ordinary = a.bfs()
                if ordinary[destination] < 0 or ordinary[destination] > 12:
                    continue
                rng = a.rng.get_state()
                try:
                    route = [tuple(map(int,p)) for p in a.path(
                        int(a.blstats.y), int(a.blstats.x), *destination, dis=ordinary)]
                finally:
                    a.rng.set_state(rng)
                if (len(route) < 2 or len(route)-1 > 12
                        or any(level.objects[p] in G.TRAPS for p in route)):
                    continue
                phase = 'approach'
            proposal = dict(level=tuple(map(int,level.key())), component=component, trap=cell,
                            destination=route[-1], path=tuple(route), known_exit=goal,
                            phase=phase, return_level=main_returns[goal] if trap_type == SS.S_squeaky_board else None)
            if pit:
                proposal['plain_pit'] = True
            if sleep:
                proposal['sleeping_gas'] = True
            return proposal
        finally:
            a._rust_exit_permission = None
            a.last_bfs_step = -1
            a.bfs()  # Restore ordinary masks for the paused caller, not only its distance cache.
    return None


def _finish_board_crossing(a, level, goal, return_level):
    if jf_config.DECISION1_MINES_BOARD_LOCAL_RETURN:
        # Compare ordinary walking routes after removing the temporary
        # permission. The native stair check (do.c:1095-1141) still applies.
        a._rust_exit_permission = None
        a.last_bfs_step = -1
        walking = a.walking_bfs()
        distance = int(walking[goal])
        if (0 <= distance <= LOCAL_RETURN_STEPS
                and all(walking[pos] < 0 or distance < walking[pos]
                        for pos in level.get_stairs(all=True) if pos != goal)):
            a._mines_board_return = None
            a.log(f'MINES_BOARD_EXIT released to local routing at {distance} steps from {goal}')
            return
    a._mines_board_return = level.key(), goal, return_level, int(a.blstats.time) + 200


def execute(a, proposal):
    level = a.current_level()
    if level.key() != proposal['level'] or not healthy(a):
        return False
    current = tuple(map(tuple, np.argwhere(a.bfs() >= 0).tolist()))
    trap, goal = proposal['trap'], proposal['known_exit']
    return_level = proposal.get('return_level')
    pit = proposal.get('plain_pit', False)
    sleep = proposal.get('sleeping_gas', False)
    expected_trap = SS.S_squeaky_board if return_level is not None else SS.S_rust_trap
    if pit:
        expected_trap = SS.S_pit
        if (not at_command_boundary(a) or a.blstats.hunger_state >= Hunger.WEAK
                or not public_trap_cut(a, level, level.get_stairs(all=True))):
            return False
    if sleep:
        expected_trap = SS.S_sleeping_gas_trap
        if (goal not in _main_downstairs(level) or not _safe_sleep_crossing(a, trap)
                or not public_trap_cut(a, level, level.get_stairs(all=True))):
            return False
    if current != proposal['component'] or level.objects[trap] != expected_trap:
        return False
    if return_level is not None and (not at_command_boundary(a) or a.blstats.hunger_state >= Hunger.WEAK
                                    or (level.get_stairs(up=True).get(goal) or (None,))[0] != return_level):
        return False
    tries = a.__dict__.setdefault('_rust_exit_tries', {})
    key = level.key(), proposal['trap']
    if tries.get(key, 0) >= (1 if sleep else 3):
        return False
    tries[key] = tries.get(key, 0)+1
    before_hp = int(a.blstats.hitpoints)
    before_time = int(a.blstats.time)
    success = False
    approach = proposal.get('phase') == 'approach'
    label = 'MINES_BOARD_EXIT' if return_level is not None else 'PIT_EXIT' if pit else 'RUST_EXIT'
    if sleep:
        label = 'SLEEP_TRAP_EXIT'
    a.log(f'{label} plan '+json.dumps(proposal))
    a._rust_exit_permission = None if approach else key
    a.last_bfs_step = -1
    try:
        for _ in range(12):
            if a.current_level().key() != proposal['level'] or not healthy(a):
                break
            if (return_level is not None or pit) and a.blstats.hunger_state >= Hunger.WEAK:
                break
            if sleep and not _safe_sleep_crossing(a, trap):
                break
            pos = int(a.blstats.y), int(a.blstats.x)
            if approach and pos == proposal['destination']:
                success = True
                break
            if pos not in proposal['component'] and pos != proposal['trap']:
                success = not approach
                break
            dis = a.bfs()
            target = proposal['destination']
            if dis[target] < 0:
                break
            path = a.path(*pos, *target, dis=dis)
            if len(path) < 2:
                break
            a.move(*path[1])
        pos = int(a.blstats.y), int(a.blstats.x)
        success = success or (a.current_level().key() == proposal['level'] and
                             (pos == proposal['destination'] if approach else
                              pos not in proposal['component'] and pos != proposal['trap']))
        if success and not approach:
            # Re-admit the tour route after physically leaving its old pocket.
            a._rust_exit_epoch = getattr(a, '_rust_exit_epoch', 0)+1
            if return_level is not None:
                _finish_board_crossing(a, level, goal, return_level)
        return success
    finally:
        a._rust_exit_permission = None
        a.last_bfs_step = -1
        a.log(f'{label} result '+json.dumps(dict(verified_escape=success and not approach,
            verified_approach=success and approach,
            trap=proposal['trap'],position=[int(a.blstats.y),int(a.blstats.x)],
            elapsed_turns=int(a.blstats.time)-before_time,
            hp_before=before_hp,hp_after=int(a.blstats.hitpoints),
            inventory=[bytes(v).split(b'\0')[0].decode('latin1')
                       for k,v in zip(a.last_observation['inv_letters'],a.last_observation['inv_strs'])if k])))
