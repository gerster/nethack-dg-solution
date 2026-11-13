"""Bounded public-state escape through one necessary rust trap.

NetHack3.6.7 trap.c:1118-1173: gear can rust; iron golem/gremlin
forms have extra effects. Ordinary avoidance and all other traps stay intact.
"""
import json
import numpy as np
from nle import nethack as nh
from . import jf_config, utils
from .glyph import G, SS
from .level import Level


def permitted_cell(a, level):
    permission = getattr(a, '_rust_exit_permission', None)
    if not jf_config.RUST_EXIT_RECOVERY or permission is None:
        return None
    key, cell = permission
    if (key != level.key() or level.dungeon_number == Level.SOKOBAN
            or a.character.prop.polymorph or level.objects[cell] != SS.S_rust_trap):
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


def plan(a):
    if (not jf_config.RUST_EXIT_RECOVERY or getattr(a, '_rust_exit_permission', None)
            or a.current_level().dungeon_number == Level.SOKOBAN or not healthy(a)):
        return None
    level = a.current_level()
    if not np.any(level.objects == SS.S_rust_trap):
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
    candidates = []
    for y, x in np.argwhere(level.objects == SS.S_rust_trap):
        p = int(y), int(x)
        if level.shop[p] or level.shop_interior[p]:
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
        if tries.get((level.key(), cell), 0) >= 3:
            continue
        a._rust_exit_permission = level.key(), cell
        a.last_bfs_step = -1
        try:
            opened = a.bfs()
            exits = [p for p in stairs if opened[p] >= 0]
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
            return dict(level=tuple(map(int,level.key())), component=component, trap=cell,
                        destination=route[-1], path=tuple(route), known_exit=goal,
                        phase=phase)
        finally:
            a._rust_exit_permission = None
            a.last_bfs_step = -1
            a.bfs()  # Restore ordinary masks for the paused caller, not only its distance cache.
    return None


def execute(a, proposal):
    level = a.current_level()
    if level.key() != proposal['level'] or not healthy(a):
        return False
    current = tuple(map(tuple, np.argwhere(a.bfs() >= 0).tolist()))
    if current != proposal['component'] or level.objects[proposal['trap']] != SS.S_rust_trap:
        return False
    tries = a.__dict__.setdefault('_rust_exit_tries', {})
    key = level.key(), proposal['trap']
    if tries.get(key, 0) >= 3:
        return False
    tries[key] = tries.get(key, 0)+1
    before_hp = int(a.blstats.hitpoints)
    before_time = int(a.blstats.time)
    success = False
    approach = proposal.get('phase') == 'approach'
    a.log('RUST_EXIT plan '+json.dumps(proposal))
    a._rust_exit_permission = None if approach else key
    a.last_bfs_step = -1
    try:
        for _ in range(12):
            if a.current_level().key() != proposal['level'] or not healthy(a):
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
        return success
    finally:
        a._rust_exit_permission = None
        a.last_bfs_step = -1
        a.log('RUST_EXIT result '+json.dumps(dict(verified_escape=success and not approach,
            verified_approach=success and approach,
            trap=proposal['trap'],position=[int(a.blstats.y),int(a.blstats.x)],
            elapsed_turns=int(a.blstats.time)-before_time,
            hp_before=before_hp,hp_after=int(a.blstats.hitpoints),
            inventory=[bytes(v).split(b'\0')[0].decode('latin1')
                       for k,v in zip(a.last_observation['inv_letters'],a.last_observation['inv_strs'])if k])))
