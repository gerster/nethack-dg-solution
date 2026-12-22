"""Core Sokoban puzzle solver, BotHack step engine, and prize sweep."""
import json
import os
import re

import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A

from .. import jf_config, objects as O, soko_solver, utils
from ..character import Character
from ..exceptions import AgentChangeStrategy, AgentFinished, AgentPanic
from ..glyph import G, Hunger, MON, SS
from ..item import Item, flatten_items
from ..level import Level
from ..milestone import Milestone
from ..strategy import Strategy


class SokobanSolverMixin:
    @utils.debug_log('solving sokoban')
    @Strategy.wrap
    def solve_sokoban_strategy(self):
        # TODO: refactor
        agent = self.agent
        from ..soko_earth_preparation import pending_here
        if pending_here(agent):
            yield True
            self._soko_earth_work()
            return
        if getattr(self, '_soko_hole_rescue', None) is not None:
            if self._soko_41_hole_rescue_should_act():
                yield True
                self._soko_41_hole_rescue_step()
                return
            yield False
            return
        if getattr(self, '_soko_xfloor_ammo', None) is not None:
            if self._soko_xfloor_ammo_should_act():
                yield True
                self._soko_xfloor_ammo_step()
                return
        bl = agent.blstats
        rest_unsafe = (
            self.dive.shot_recently() or self.dive.pyrolisk_gaze_exposed()
        )
        top_quiet = not rest_unsafe and not any(
            max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 6 and
            not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]
            for m in agent.get_visible_monsters()
        )
        if jf_config.SOKO_TOP_REST and agent.current_level().key() == (Level.SOKOBAN, 1) and \
                bl.hitpoints < jf_config.SOKO_TOP_REST * bl.max_hitpoints and bl.hunger_state < Hunger.HUNGRY and \
                top_quiet:
            # (2026-09-30) the top level's treasure zoo wakes as we walk in: dev80 s10290 entered it at 38/86 HP, was
            # engulfed by an ochre jelly and died (prayer used 446 turns before). Heal first while it is quiet.
            if getattr(self, '_top_rest_logged', None) != bl.time // 200:
                self._top_rest_logged = bl.time // 200
                agent.log(f'SOKO top level: resting to {int(jf_config.SOKO_TOP_REST_UNTIL * 100)}% HP before going on '
                          f'({bl.hitpoints}/{bl.max_hitpoints})')
            self._top_resting = True
        if getattr(self, '_top_resting', False):
            if bl.hitpoints >= jf_config.SOKO_TOP_REST_UNTIL * bl.max_hitpoints or bl.hunger_state >= Hunger.HUNGRY or \
                    agent.current_level().key() != (Level.SOKOBAN, 1) or rest_unsafe:
                self._top_resting = False
            else:
                yield True
                agent.search(5)
                return
        cur_key = agent.current_level().key()
        if cur_key[0] == Level.SOKOBAN and cur_key[1] in (2, 3, 4):
            quiet6 = not rest_unsafe and not any(max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 6 and
                             not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]
                             for m in agent.get_visible_monsters())
            rest_frac = 0.70 if not agent.is_safe_to_pray(500) else 0.55
            if (bl.hitpoints < rest_frac * bl.max_hitpoints
                    and bl.hunger_state < Hunger.HUNGRY and quiet6):
                if getattr(self, '_lower_rest_logged', None) != (agent.current_level().key(), bl.time // 200):
                    self._lower_rest_logged = (agent.current_level().key(), bl.time // 200)
                    agent.log(f'SOKO_LOWER_COMBAT quiet rest on {agent.current_level().key()} '
                              f'({bl.hitpoints}/{bl.max_hitpoints}, rest_frac={rest_frac:.2f})')
                self._lower_resting = agent.current_level().key()
            if getattr(self, '_lower_resting', None) == agent.current_level().key():
                if (bl.hitpoints >= 0.85 * bl.max_hitpoints or bl.hunger_state >= Hunger.HUNGRY
                        or not quiet6):
                    self._lower_resting = None
                else:
                    yield True
                    agent.search(5)
                    return
        elif getattr(self, '_lower_resting', None) is not None:
            self._lower_resting = None
        # (2026-09-30) SOKO_TOP_RETREAT: the top level's zoo kills at low HP (dev135 fresh seeds: 4 of 6 top-level games
        # died there -- tiger, centaur, pit viper, black pudding -- three with the prayer already used). The level below
        # is solved and quiet: go back down, heal to 90% there (on Elbereth), then come back up
        lv0 = agent.current_level()
        heal = getattr(self, '_soko_heal_below', None)
        heal_lv = getattr(self, '_soko_heal_below_lv', None) or (Level.SOKOBAN, 2)
        if heal is not None and lv0.key() == heal_lv:
            carried_food = ([i for i in agent.edible_carried_food()
                             if not agent.inventory.tin_eating_blocked(i)]
                            if bl.hunger_state >= Hunger.HUNGRY else [])
            if carried_food:
                yield True
                agent.log(f'SOKO_TOP_STAIR_ESCAPE eating {carried_food[0].text!r} safely on {lv0.key()} before healing')
                try:
                    agent.inventory.eat(carried_food[0])
                except (AgentPanic, AssertionError):
                    agent.search()
                return
            heal_target = 0.85 if heal_lv != (Level.SOKOBAN, 2) else 0.9
            if bl.hitpoints >= heal_target * bl.max_hitpoints or bl.time - heal > 1500 or bl.hunger_state >= Hunger.HUNGRY:
                agent.log(f'SOKO_TOP_RETREAT healed to {bl.hitpoints}/{bl.max_hitpoints}: back up')
                self._soko_heal_below = None
                self._soko_heal_below_lv = None
            else:
                yield True
                try:
                    if (agent.inventory.engraving_below_me or '').lower() != 'elbereth' and agent.can_engrave():
                        agent.engrave('Elbereth')
                    else:
                        agent.search(5)
                except (AgentPanic, AssertionError):
                    agent.search()
                return
        elif heal is not None and lv0.dungeon_number != Level.SOKOBAN:
            self._soko_heal_below = None
            self._soko_heal_below_lv = None
        self._soko_learn_scare(self.agent.current_level())
        prize = self._soko_prize_below(self.agent.current_level())
        if prize:
            # (2026-09-30) on a prize closet square with a bag / amulet underfoot: take it (dev34/35 s?: stood on the
            # prize square at T20516, the pile also holds the cursed scare monster, and the prize stayed on the floor)
            yield True
            self.agent.log(f'SOKO picking up the prize: {[i.text for i in prize]}')
            try:
                self.agent.inventory.pickup(prize)
            except (AgentPanic, AssertionError) as e:
                self.agent.log(f'SOKO prize pickup failed: {e}')
                self._prize_pick_failed = self.agent.blstats.time
            return
        if not self._soko_puzzle_open(self.agent.current_level()):   # official holes only (_soko_clear_phantoms)
            door = self._soko_door_to_stairs(self.agent.current_level())
            if door is not None:
                # (2026-09-30) solved, but the up stairs are behind a closed/locked door we never opened (dev35 s10285:
                # soko2's stair room, 2400 turns of wandering, the tour gave up, sealed in until it starved). Kick it.
                yield True
                (dy, dx), stand = door
                agent = self.agent
                try:
                    if (agent.blstats.y, agent.blstats.x) != stand:
                        agent.go_to(*stand)
                    # walk and kick in one go: between separate calls something walked us off the square after every
                    # kick (replay of s10294: one 'WHAMMM!!!', then 1800 turns of stepping east and west)
                    for _ in range(6):
                        if (agent.blstats.y, agent.blstats.x) != stand or \
                                agent.current_level().objects[dy, dx] not in G.DOOR_CLOSED:
                            break
                        agent.kick(dy, dx)
                except (AgentPanic, AssertionError) as e:
                    # (2026-09-30) say why (dev122 s10307: 1800 turns, never at the door, nothing logged)
                    n = self.__dict__.setdefault('_door_fail', {})
                    n[door] = n.get(door, 0) + 1
                    if n[door] in (1, 5, 20, 100):
                        agent.log(f'SOKO door kick at {(dy, dx)} from {stand} failed x{n[door]}: {str(e)[:120]}')
                    agent.search()
                return
            # (bug fix 2026-09-30) SOKO_GO_UP: solved and the up stairs in reach -- take them here instead of leaving it to
            # the tour's stair exploration (dev118/122 s10307: soko2 solved at T16894, 1800 turns wandering and fighting
            # a leprechaun beside a reachable '<', the tour stalled, the prize lost)
            lv = self.agent.current_level()
            if lv.key() == (Level.SOKOBAN, 1):
                # (2026-09-30) SOKO_CLEAR_SLEEPERS: the top level is solved, but monsters that never move (the zoo's
                # sleepers, a line of killer bees in the 1-wide corridor) block the way to the prize. fight2 let them go
                # as 'unreached' and the bot paced N/S for 2500 turns (dev143 s10347, probe: all asleep). Walk up to
                # the nearest one and attack it -- in a corridor only one can reach us at a time
                agent = self.agent
                bl = agent.blstats
                still = self.__dict__.setdefault('_soko_still', {})
                mons = [m for m in agent.get_visible_monsters()
                        if not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]] and
                        m[3].mname not in agent._FIGHT_PASSIVE and
                        m[3].mname not in ('black pudding', 'brown pudding', 'cockatrice', 'chickatrice',
                                           'green slime', 'gelatinous cube')]
                now = {}
                for m in mons:
                    k = (m[3].mname, int(m[1]), int(m[2]))
                    now[k] = still.get(k, bl.time)
                self._soko_still = now
                sleepers = [(k, t0) for k, t0 in now.items() if bl.time - t0 >= 50]
                if sleepers and bl.hitpoints >= 0.7 * bl.max_hitpoints:
                    dis = agent.bfs()
                    H, W = dis.shape
                    best = None
                    for (name, my, mx), _ in sleepers:
                        for qy in (my - 1, my, my + 1):
                            for qx in (mx - 1, mx, mx + 1):
                                if (qy, qx) != (my, mx) and 0 <= qy < H and 0 <= qx < W and dis[qy, qx] >= 0 and \
                                        (best is None or dis[qy, qx] < best[0]):
                                    best = (int(dis[qy, qx]), (qy, qx), (my, mx), name)
                    if best is not None:
                        yield True
                        _, stand, (my, mx), name = best
                        if getattr(self, '_sleeper_logged', None) != (my, mx):
                            self._sleeper_logged = (my, mx)
                            agent.log(f'SOKO_CLEAR_SLEEPERS solved top level: attacking the still {name} at {(my, mx)} '
                                      f'from {stand}')
                        try:
                            if (bl.y, bl.x) != stand:
                                agent.go_to(*stand)
                            else:
                                with agent.atom_operation():
                                    agent.step(A.Command.FIGHT)
                                    agent.direction(agent.calc_direction(bl.y, bl.x, my, mx))
                        except (AgentPanic, AssertionError):
                            agent.search()
                        return
            if (lv.key() != (Level.SOKOBAN, 1) and not (getattr(self, '_soko_xfloor_ammo', None) is not None) and not (getattr(self, '_soko_hole_rescue', None) is not None)):
                agent = self.agent
                ups = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP).nonzero())]
                dis = agent.bfs()
                reach = [q for q in ups if dis[q] >= 0]
                if reach:
                    self.__dict__.get('_go_up_unreach_t0', {}).pop(lv.key(), None)
                    yield True
                    q = min(reach, key=lambda c: dis[c])
                    if getattr(self, '_go_up_logged', None) != lv.key():
                        self._go_up_logged = lv.key()
                        agent.log(f'SOKO_GO_UP level solved: walking to the up stairs at {q}')
                    try:
                        if (agent.blstats.y, agent.blstats.x) != q:
                            agent.go_to(*q)
                        if (agent.blstats.y, agent.blstats.x) == q:
                            agent.move('<')
                    except (AgentPanic, AssertionError) as e:
                        n = self.__dict__.setdefault('_go_up_fail', {})
                        n[lv.key()] = n.get(lv.key(), 0) + 1
                        if n[lv.key()] in (1, 10, 100):
                            agent.log(f'SOKO_GO_UP to {q} failed x{n[lv.key()]}: {str(e)[:120]}')
                        if n[lv.key()] >= 4:
                            # Unstick narrow-corridor monster blocker on a solved Sokoban floor
                            vis = [m for m in agent.get_visible_monsters()
                                   if not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
                            if vis:
                                m_near = min(vis, key=lambda m: max(abs(int(m[1]) - int(q[0])), abs(int(m[2]) - int(q[1]))))
                                my, mx = int(m_near[1]), int(m_near[2])
                                if max(abs(my - int(agent.blstats.y)), abs(mx - int(agent.blstats.x))) <= 1:
                                    try:
                                        agent.melee_attack(my, mx)
                                        return
                                    except (AgentPanic, AssertionError):
                                        pass
                        agent.search()
                    return
                elif ups:
                    un_t0 = self.__dict__.setdefault('_go_up_unreach_t0', {})
                    now_u = int(agent.blstats.time)
                    first_u = un_t0.setdefault(lv.key(), now_u)
                    if getattr(self, '_go_up_unreach', None) != (lv.key(), now_u // 500):
                        self._go_up_unreach = (lv.key(), now_u // 500)
                        agent.log(f'SOKO_GO_UP up stairs {ups} unreachable by BFS from {(agent.blstats.y, agent.blstats.x)}')
                    if getattr(self, '_soko_pit_walk_from_goup', None) == lv.key() and getattr(self, '_soko_pit_walk', None) == lv.key():
                        yield True
                        r_pw = self._soko_pit_walk_step()
                        if r_pw is None:
                            self._soko_pit_walk = None
                            self._soko_pit_walk_from_goup = None
                            self._soko_drop('pit walk failed')
                        return
                    if now_u - first_u >= 400:
                        if now_u - int(self.__dict__.setdefault('_go_up_clear_t', {}).get(lv.key(), -9999)) >= 25:
                            self._go_up_clear_t[lv.key()] = now_u
                            yield True
                            acted_u = (
                                self._soko_clear_path_blocker(ups[0])
                                or agent._soko_clear_monster_toward_stairs(lv, ups)
                                or agent._soko_break_boulder_toward_stairs(lv, ups)
                            )
                            if acted_u:
                                un_t0[lv.key()] = now_u
                                return
                            if (lv.key() == (Level.SOKOBAN, 4) and now_u - first_u >= 600
                                    and self.__dict__.setdefault('_pit_walk_tries', {}).get(lv.key(), 0) < 2):
                                # Solved-by-boulder-count 4:4 can still have a pit blocking '<' (s979000149):
                                # launch SOKO_PIT_WALK only after 600+ unreachable turns & blocker attempts.
                                self._pit_walk_tries[lv.key()] = self._pit_walk_tries.get(lv.key(), 0) + 1
                                self._soko_pit_walk = lv.key()
                                self._soko_pit_walk_from_goup = lv.key()
                                self._pw_start = now_u
                                self._pw_stuck = 0
                                self._pw_breaks = 0
                                self._pw_dig_tries = 0
                                self._pw_pea_wait = 0
                                self._pw_pea_retreats = 0
                                self._pw_retreat_until = -1
                                self._pw_push_tries = 0
                                self._pw_sq_tries = 0
                                un_t0[lv.key()] = now_u
                                agent.log(f'SOKO_GO_UP launching SOKO_PIT_WALK on solved 4:4 after {now_u - first_u}t unreachable < {ups}')
                            return
                if getattr(self, '_soko_breakthrough', None) == lv.key():
                    yield True
                    r_bt = self._soko_breakthrough_step()
                    if r_bt is None:
                        self._soko_breakthrough = None
                        self.__dict__.setdefault('_bt_failed', set()).add(lv.key())
                        self._soko_drop('breakthrough failed')
                    return
            if (lv.key() == (Level.SOKOBAN, 1) and self.__dict__.get('_bh_tags', {}).get(lv.key()) in ('soko-4a', 'soko-4b')):
                # The solved-puzzle admission used to return False here, making
                # the existing BotHack prize walk below unreachable. Keep door,
                # sleeper, underfoot pickup and outer survival/combat precedence.
                # Acquisition, not filling holes, sets the goal: invent.c:853-856.
                yield True
                if (getattr(self, '_zoo_cut_handoff_logged', None) is not None and self._zoo_cut_handoff_logged[0] == lv.key() and getattr(self, '_soko_hole_rescue', None) is None and not getattr(self, '_soko_hole_rescue_failed', False)):
                    _cut_info = self._soko_41_cut_hole_info(lv)
                    if _cut_info is not None and _cut_info['hole'][1] in (49, 50):
                        self._soko_hole_rescue = _cut_info
                        self.agent.log(
                            f'SOKO_DROP_ELIM_V8 launching SOKO_41_HOLE_RESCUE_V1 on solved 4:1 cut hole: '
                            f'hole={_cut_info["hole"]} stance={_cut_info["stance"]} '
                            f'exit_mode={_cut_info["exit_mode"]} phase={_cut_info["phase"]}'
                        )
                        self._soko_41_hole_rescue_step()
                        return
                if (getattr(self, '_soko_breakthrough', None) == lv.key()):
                    r_bt = self._soko_breakthrough_step()
                    if r_bt is None:
                        self._soko_breakthrough = None
                        self.__dict__.setdefault('_bt_failed', set()).add(lv.key())
                        self._soko_drop('breakthrough failed')
                    return
                self._soko_bothack_step(allow_prize_owner=not getattr(self, '_soko_prize_owner_bypass', False))
                return
            yield False
        yield True

        def push_bolder(ty, tx, dy, dx):
            tries = self.__dict__.setdefault('_soko_push_tries', {})
            pkey = (self.agent.current_level().key(), ty, tx, dy, dx)
            while 1:
                tries[pkey] = tries.get(pkey, 0) + 1
                if tries[pkey] > 20:
                    return False
                if self.agent.bfs()[ty, tx] == -1:
                    return False
                self.agent.go_to(ty, tx, debug_tiles_args=dict(color=(255, 255, 255), is_path=True))
                with self.agent.atom_operation():
                    direction = self.agent.calc_direction(ty, tx, ty + dy, tx + dx)
                    self.agent.direction(direction)
                    message = self.agent.message

                if (self.agent.blstats.y, self.agent.blstats.x) == (ty, tx):
                    assert 'You hear a monster behind the boulder.' in message or \
                           'You try to move the boulder, but in vain.' in message, message
                    waits = self.__dict__.setdefault('_soko_waits', {})
                    key = (self.agent.current_level().key(), ty, tx, dy, dx)
                    if 'monster behind the boulder' in message and waits.get(key, 0) < 15:
                        # (ours) a monster we can't see stands behind it (hack.c moverock: 'You hear a monster behind
                        # the boulder. Perhaps that's why you cannot move it.'). Pushing again, or breaking the boulder
                        # (Sokoban luck penalty), looped ~2000 turns in one game: wait for it to move instead
                        waits[key] = waits.get(key, 0) + 1
                        self._soko_monster_behind(ty, tx, dy, dx, waits[key])
                        continue
                    if 'in vain' in message:
                        waits[('vain',) + key] = waits.get(('vain',) + key, 0) + 1
                        if waits[('vain',) + key] > 5:
                            return False    # (ours) blocked behind: 12,000 'in vain' pushes seen on the top level
                    if self.agent.bfs()[ty + dy, tx + dx] != -1:
                        self.agent.go_to(ty + dy, tx + dx, debug_tiles_args=dict(color=(255, 255, 255), is_path=True))
                        continue
                    else:
                        pickaxe = None
                        for item in flatten_items(self.agent.inventory.items):
                            if item.is_unambiguous() and \
                                    item.object in [O.from_name('pick-axe'), O.from_name('dwarvish mattock')]:
                                pickaxe = item
                                break
                        if pickaxe is not None:
                            # (ours) never break a Sokoban boulder: dig.c -> fracture_rock -> sokoban_guilt() is -1 Luck,
                            # and Luck < 0 makes every prayer fail (pray.c: p_type = 1) until it recovers (+1 per 600
                            # turns, timeout.c). Give up this push instead; the tour's stall rule moves on.
                            return False
                        if pickaxe is not None:
                            with self.agent.atom_operation():
                                pickaxe = self.agent.inventory.move_to_inventory(pickaxe)
                                self.agent.step(A.Command.APPLY)
                                self.agent.type_text(self.agent.inventory.items.get_letter(pickaxe))
                                self.agent.direction(direction)
                            return True
                else:
                    return True

                # TODO: not sure what to do
                self.agent.exploration.explore1(None).run()

        while 1:
            if getattr(self, '_soko_pit_walk', None) is not None:
                if self._soko_pit_walk != self.agent.current_level().key():
                    self._soko_pit_walk = None      # up (or back down): the normal tour takes over
                else:
                    r = self._soko_pit_walk_step()
                    if r is True:
                        return
                    if r is False:
                        continue
                    self._soko_pit_walk = None
                    self._soko_drop('pit walk failed')
            if getattr(self, '_soko_breakthrough', None) == self.agent.current_level().key():
                r = self._soko_breakthrough_step()
                if r is True:
                    return
                if r is False:
                    continue
                lv_key = self._soko_breakthrough
                self._soko_breakthrough = None
                self.__dict__.setdefault('_bt_failed', set()).add(lv_key)
                self._soko_drop('breakthrough failed')
            r = self._soko_bothack_step()
            if r is True:
                return
            if r is False:
                continue
                # None: level not recognised -> the old solver below
            wall_map = utils.isin(self.agent.current_level().objects, G.WALL)
            for smap, answer in soko_solver.maps.items():
                sokomap = soko_solver.convert_map(smap)
                offset = np.array(min(zip(*wall_map.nonzero()))) - \
                         np.array(min(zip(*(sokomap.sokomap == soko_solver.WALL).nonzero())))
                mask = wall_map[offset[0] : offset[0] + sokomap.sokomap.shape[0],
                                offset[1] : offset[1] + sokomap.sokomap.shape[1]]
                if (mask & (sokomap.sokomap == soko_solver.WALL) == mask).all():
                    break
            else:
                assert 0, 'sokomap not found'

            possible_mimics = set()
            last_resort_move = None
            for (y, x), (dy, dx) in answer:
                boulder_map = utils.isin(self.agent.glyphs, G.BOULDER)
                mask = boulder_map[offset[0] : offset[0] + sokomap.sokomap.shape[0],
                                   offset[1] : offset[1] + sokomap.sokomap.shape[1]]
                ty, tx = offset[0] + y - dy, offset[1] + x - dx,
                soko_boulder_mask = sokomap.sokomap == soko_solver.BOULDER
                if self.agent.bfs()[ty, tx] != -1 and \
                        ((soko_boulder_mask | mask) == soko_boulder_mask).all() and \
                        self.agent.glyphs[ty + dy, tx + dx] in G.BOULDER:

                    soko_dis1 = sokomap.bfs()
                    sokomap.move(y, x, dy, dx)
                    soko_dis2 = sokomap.bfs()

                    # see points that will no longer be accessible
                    with self.agent.env.debug_log('checking for monsters'):
                        to_visit_mask = self.agent.bfs() != -1
                        to_visit_mask[offset[0] : offset[0] + sokomap.sokomap.shape[0],
                                      offset[1] : offset[1] + sokomap.sokomap.shape[1]] &= \
                                              (soko_dis1 != -1) & (soko_dis2 == -1)

                        with self.agent.env.debug_tiles(to_visit_mask, color=(255, 0, 0, 128)):
                            while to_visit_mask.any():
                                vy, vx = list(zip(*to_visit_mask.nonzero()))[0]
                                to_visit_mask[vy, vx] = 0

                                def clear_neighbors():
                                    to_visit_mask[self.agent.blstats.y, self.agent.blstats.x] = 0
                                    to_visit_mask[utils.isin(self.agent.glyphs, G.VISIBLE_FLOOR)] = 0
                                    return not to_visit_mask[vy, vx]

                                self.agent.go_to(vy, vx, callback=clear_neighbors)

                    if not push_bolder(ty, tx, dy, dx):
                        continue

                    possible_mimics = set()
                    last_resort_move = None

                    if not self._soko_puzzle_open(self.agent.current_level()):
                        return

                else:
                    sokomap.move(y, x, dy, dx)

                if (~soko_boulder_mask | mask).all():
                    if self.agent.bfs()[ty, tx] != -1 and \
                            self.agent.glyphs[ty + dy, tx + dx] in G.BOULDER and \
                            last_resort_move is None:
                        last_resort_move = (ty, tx, dy, dx)

                    if not possible_mimics:
                        for mim_y, mim_x in zip(*(~soko_boulder_mask & mask).nonzero()):
                            possible_mimics.add((mim_y + offset[0], mim_x + offset[1]))


            # sokoban configuration is not in the list. Check for mimics
            with self.agent.env.debug_log('mimics'):
                with self.agent.env.debug_tiles(possible_mimics, color=(255, 0, 0, 128)):
                    for mim_y, mim_x in sorted(possible_mimics):
                        if (self.agent.bfs()[max(0, mim_y - 1) : mim_y + 2, max(0, mim_x - 1) : mim_x + 2] != -1).any():
                            self.agent.go_to(mim_y, mim_x, stop_one_before=True,
                                             debug_tiles_args=dict(color=(255, 0, 0), is_path=True))
                            for _ in range(3):
                                self.agent.search()

            # last resort move (sometimes we can see a mimic diagonally but cannot reach it)
            with self.agent.env.debug_log('last_resort'):
                if last_resort_move is not None:
                    ty, tx, dy, dx = last_resort_move
                    if not push_bolder(ty, tx, dy, dx):
                        # (ours) a failed push takes no game time ('You hear a monster behind the boulder'), so
                        # retrying it here looped at one turn until the hang guard (soko22/23 s10023, T22839: a
                        # monster wedged between two boulders). Wait, retry fresh; after 10 rounds drop the level
                        fails = self.__dict__.setdefault('_soko_lr_fails', {})
                        fkey = (self.agent.current_level().key(), ty, tx, dy, dx)
                        fails[fkey] = fails.get(fkey, 0) + 1
                        self.__dict__.setdefault('_soko_push_tries', {}).pop(fkey, None)
                        self.__dict__.setdefault('_soko_waits', {}).pop(fkey, None)
                        if fails[fkey] > 10:
                            self.agent.log(f'SOKO push {fkey[1:]} blocked 10 rounds: dropping this level')
                            self._soko_drop(f'push {fkey[1:]} blocked 10 rounds', ty + dy)
                        self.agent.log(f'SOKO last-resort push {fkey[1:]} failed (round {fails[fkey]}): waiting')
                        self.agent.search(5)
                    continue

            self._soko_drop('sokomap unsolvable')
            self.agent.stats_logger.log_event('sokoban_dropped')
            self.milestone = Milestone(int(self.milestone) + 1)
            self._stop_after_soko()
            raise AgentPanic('sokomap unsolvable')


    def _soko_probe_boulder(self, key, target, stance):
        """Count a mimic probe only after native attack input advances time.

        uhitm.c:150-185 reveals a contacted mimic. A failed walk is not contact
        evidence and must not promote a suspect to a real puzzle boulder.
        """
        agent = self.agent
        mx, my = target  # BotHack uses x and one-based tty row.
        sy, sx = stance
        try:
            if (agent.blstats.y, agent.blstats.x) != (sy, sx):
                agent.go_to(sy, sx)
            if (agent.blstats.y, agent.blstats.x) != (sy, sx):
                return False
            before = agent.blstats.time
            with agent.atom_operation():
                agent.step(A.Command.FIGHT)
                agent.direction(agent.calc_direction(sy, sx, my - 1, mx))
            if agent.blstats.time > before:
                hits = self.__dict__.setdefault('_bh_mimic_hits', {}).setdefault(key, {})
                hits[target] = hits.get(target, 0) + 1
                agent.log(f'SOKO MIMIC probe completed {target}: native turn advanced, count={hits[target]}')
                return True
        except (AgentPanic, AssertionError):
            agent.search()
        return False


    def _soko_back_out_squeeze(self, stance, boulder):
        """A native squeeze enters an occupied boulder tile; it is not a push.

        hack.c:366-375 permits this with a light pack and charges Sokoban guilt.
        Return to the prior stance so the boulder is displayed again and the
        ordinary blocked-push logic can run instead of losing it under '@'.
        """
        agent = self.agent
        if (agent.blstats.y, agent.blstats.x) != boulder or \
                'squeeze yourself into a small opening' not in (agent.message or ''):
            return False
        agent.direction(agent.calc_direction(*boulder, *stance))
        if (agent.blstats.y, agent.blstats.x) != stance or agent.glyphs[boulder] not in G.BOULDER:
            raise AgentPanic('Sokoban squeeze rollback not publicly verified')
        agent.log(f'SOKO squeeze rollback verified: boulder {boulder} remains; stance {stance}')
        return True


    def _soko_pinned_ray(self):
        # zap.c:3656-3661: sleep has zero damage; monmove.c:404-408:
        # a sleeping blocker does not move away. It is not clearance ammunition.
        ray_names = (('sleep', 'death', 'magic missile', 'cold', 'fire', 'lightning'))
        rays = self._known(nh.WAND_CLASS, ray_names, wand=True, top=True)
        if any(i.object.name == 'sleep' for i in rays):
            mark = (self.agent.current_level().key(), self.agent.blstats.time // 500)
            if self.__dict__.get('_pinned_sleep_skip_mark') != mark:
                self._pinned_sleep_skip_mark = mark
                self.agent.log('SOKO clearance: skipped non-damaging sleep wand for pinned blocker')
        return next((i for i in rays if i.object.name != 'sleep'), None)


    _MB_TOOLS = ('blindfold', 'towel')


    def soko_boulders(self):
        """(ours) JF_SOKO_GUARD: boulder squares on this Sokoban level, remembered under monsters (a monster drawn
        on a boulder's square hides it: fight2 killed a sewer rat standing there, stepped in and pushed the
        boulder into a hole, s10013). A square showing a monster or 'I' keeps what we knew; else what we see."""
        agent = self.agent
        key = agent.current_level().key()
        b = utils.isin(agent.glyphs, G.BOULDER)
        hidden = agent.monster_tracker.monster_mask | utils.isin(agent.glyphs, G.INVISIBLE_MON)
        hidden[agent.blstats.y, agent.blstats.x] = True
        memo = self.__dict__.setdefault('_soko_known_b', {})
        known = memo.get(key)
        known = b.copy() if known is None else np.where(hidden, known, b)
        known[agent.blstats.y, agent.blstats.x] = False   # we stand here, so no boulder
        memo[key] = known
        return known


    # ---- BotHack's Sokoban solver (krajj7/BotHack src/bothack/sokoban.clj soko-move, GPL-2), ported ----
    _BH_PLUG = re.compile(r'The boulder triggers and plugs|You no longer feel the boulder|The boulder fills a pit|'
                          r'The boulder falls into and plugs a hole|You hear the boulder fall')


    def _bh_tag(self):
        lv = self.agent.current_level()
        tags = self.__dict__.setdefault('_bh_tags', {})
        if tags.get(lv.key()) is not None:
            return tags[lv.key()]
        from ..bothack_soko_data import DATA
        lines = [bytes(r).decode(errors='replace').replace('\0', ' ').replace('`', '8')
                 for r in self.agent.last_observation['tty_chars']]
        tag = next((t for y, line, t in DATA['recog'] if lines[y].startswith(line)), None)
        if tag is None and lv.key()[0] == Level.SOKOBAN:
            # Resumed games have no original recognition cache and may already
            # have moved the boulders used by BotHack's initial-screen pattern.
            from ..soko_maps import exact_wall_layout, BOTHACK_LAYOUT_TAGS
            name = exact_wall_layout(utils.isin(lv.objects, G.WALL), int(lv.key()[1]))
            if name is not None:
                tag = BOTHACK_LAYOUT_TAGS[name]
        if tag is not None:
            tags[lv.key()] = tag
        reports = self.__dict__.setdefault('_bh_recognition_reported', {})
        if lv.key() not in reports or reports[lv.key()] != tag:
            reports[lv.key()] = tag
            self.agent.log(f'SOKO BOTHACK level {lv.key()} recognised as {tag}')
        return tag


    def _soko_official_match(self, lv):
        """(ours) SOKO_OFFICIAL_FLOOR: the official map placed on this level, cached: (name, floor mask or None, score,
        official hole squares (y, x) or None). A failed match is retried every 50 turns (little seen yet)."""
        cache = self.__dict__.setdefault('_soko_official', {})
        hit = cache.get(lv.key())
        t = self.agent.blstats.time
        if hit is None or (hit[1] is None and t - hit[4] >= 50):
            from ..soko_maps import official_floor
            name, off, score = official_floor(lv.walkable, utils.isin(lv.objects, G.WALL))
            hit = cache[lv.key()] = (name, off, score, official_floor.holes if off is not None else None, t,
                                     official_floor.places if off is not None else frozenset(),
                                     official_floor.region if off is not None else None)
        return hit[:4]


    def _soko_prize_below(self, lv):
        """Bags / amulets on the top level's prize closet square we stand on (sokoban.des $place[0])."""
        if lv.key() != (Level.SOKOBAN, 1) or self.agent.blstats.time - getattr(self, '_prize_pick_failed', -999) < 50:
            return []
        hit = self.__dict__.get('_soko_official', {}).get(lv.key())
        if not hit or (self.agent.blstats.y, self.agent.blstats.x) not in hit[5]:
            return []
        return [i for i in (self.agent.inventory.items_below_me or []) if i.text and
                (' bag' in i.text or 'amulet' in i.text) and i.shop_status != Item.UNPAID]


    def _soko_prize_floor_sweep(self, lv):
        """After all 3 prize closets were walked without a verified prize receipt, sweep
        visible reachable 4:1 floor amulets/bags (a zoo monster can loot and drop the prize
        outside the closet, e.g. 973294215, 973292707). Bounded and public-observation only."""
        agent = self.agent
        bl = agent.blstats
        if (lv.key() != (Level.SOKOBAN, 1)
                or self._soko_over_budget()
                or bl.hitpoints * 10 < bl.max_hitpoints * 6
                or bl.hunger_state >= Hunger.WEAK):
            return False
        start = self.__dict__.setdefault('_soko_sweep_start', int(bl.time))
        done = self.__dict__.setdefault('_soko_sweep_done', set())
        prize_done = self.__dict__.setdefault('_soko_sweep_prize_done', set())
        tries = self.__dict__.setdefault('_soko_sweep_tries', {})
        cd_map = self.__dict__.setdefault('_soko_sweep_cd', {})
        sweep_tcap = 2400
        sweep_dcap = 32
        pile_cap_hit = (int(bl.time) - start > sweep_tcap or len(done) >= sweep_dcap)
        if len(prize_done) >= 16:
            return False

        def _is_prize_glyph(g):
            g = int(g)
            if not nh.glyph_is_object(g):
                return False
            try:
                ps = O.possibilities_from_glyph(g)
            except Exception:
                return False
            return bool(ps) and any(isinstance(o, O.Amulet) or o.name == 'bag of holding' for o in ps)

        def _has_remembered_prize_item(yy, xx):
            try:
                cell = lv.items[yy, xx]
            except Exception:
                return False
            if not cell:
                return False
            for it in cell:
                if it.shop_status == Item.UNPAID or not it.text:
                    continue
                if it.is_unambiguous() and it.object.name not in ('bag of holding', 'amulet of reflection'):
                    continue
                if (' bag' in it.text or 'amulet' in it.text
                        or (it.objs and any(isinstance(o, O.Amulet) or o.name == 'bag of holding' for o in it.objs))):
                    return True
            return False

        bfs = agent.bfs()
        H, W = bfs.shape
        cands = []
        blocked_cands = []
        for y in range(H):
            for x in range(W):
                g_live = int(agent.glyphs[y, x])
                live_prize = _is_prize_glyph(g_live)
                rem_prize = _has_remembered_prize_item(y, x)
                if live_prize or rem_prize:
                    if (y, x, g_live) in prize_done:
                        continue
                else:
                    if pile_cap_hit or (y, x) in done:
                        continue
                if (live_prize
                        or _is_prize_glyph(lv.objects[y, x])
                        or rem_prize):
                    if bfs[y, x] >= 0:
                        cands.append((int(bfs[y, x]), y, x))
                    elif lv.walkable[y, x]:
                        blocked_cands.append((y, x))
        is_pile_sweep = False
        if not cands and not blocked_cands and (not pile_cap_hit):
            # A zoo monster that looted the prize and died on a pile can bury the amulet/bag under
            # another item glyph; inspect any reachable unvisited object pile on 4:1.
            pile_done = self.__dict__.setdefault('_soko_sweep_pile_done', set())
            lv_items = getattr(lv, 'items', None)
            for y in range(H):
                for x in range(W):
                    if (y, x) in done or (y, x) in pile_done or bfs[y, x] < 0:
                        continue
                    g_here = int(agent.glyphs[y, x])
                    has_cell_items = False
                    if lv_items is not None:
                        try:
                            has_cell_items = bool(lv_items[y, x])
                        except Exception:
                            has_cell_items = False
                    if ((nh.glyph_is_object(g_here) and g_here not in G.BOULDER)
                            or has_cell_items):
                        cands.append((int(bfs[y, x]) + 50, y, x))
            if cands:
                is_pile_sweep = True
        if not cands:
            if blocked_cands:
                bwait = self.__dict__.setdefault('_soko_sweep_bwait', 0)
                if bwait < (120):
                    self._soko_sweep_bwait = bwait + 1
                    if bwait == 0:
                        agent.log(f'SOKO_PRIZE_SWEEP corridor temporarily blocked for {blocked_cands[:3]}: waiting')
                    agent.search()
                    return True
            return False
        self._soko_sweep_bwait = 0
        now_t = int(bl.time)
        ready = [c for c in cands if cd_map.get((c[1], c[2]), -1) <= now_t]
        if ready:
            cands = sorted(ready)
        else:
            cands.sort(key=lambda c: (cd_map.get((c[1], c[2]), 0), c[0]))
        here = (int(bl.y), int(bl.x))
        for dist, ty, tx in cands:
            if (ty, tx) == here:
                g_before = int(agent.glyphs[here])
                pickup_failed = False
                try:
                    agent.inventory.get_items_below_me()
                    pitems = [i for i in (agent.inventory.items_below_me or []) if i.text and
                              (' bag' in i.text or 'amulet' in i.text) and i.shop_status != Item.UNPAID]
                    if pitems:
                        _inv_its_p = getattr(agent.inventory, 'items', None)
                        if _inv_its_p is not None and ((callable(getattr(_inv_its_p, 'free_slots', None)) and _inv_its_p.free_slots() < 1)
                                or int(getattr(agent.blstats, 'carrying_capacity', 0)) >= 2):
                            # Make room for the Sokoban prize (drop 1 non-essential item if full/strained)
                            drop_cand = next((
                                it for it in _inv_its_p
                                if not it.equipped and it.shop_status != Item.UNPAID
                                and it.can_be_dropped_from_inventory()
                                and not (it.is_unambiguous() and it.object.name in (
                                    'Excalibur', 'bag of holding', 'amulet of reflection', 'pick-axe', 'dwarvish mattock', 'earth'))
                                and it.category in (nh.WEAPON_CLASS, nh.ARMOR_CLASS, nh.FOOD_CLASS, nh.GEM_CLASS, nh.ROCK_CLASS)
                            ), None)
                            if drop_cand is not None:
                                agent.log(f'SOKO_PRIZE_SWEEP dropping {drop_cand.text!r} to make room for prize at {here}')
                                try:
                                    agent.inventory.drop(drop_cand)
                                    agent.inventory.items.update(force=True)
                                except (AgentPanic, AssertionError):
                                    pass
                        agent.log(f'SOKO_PRIZE_SWEEP picking up {[i.text for i in pitems]} at {here}')
                        agent.inventory.pickup(pitems)
                except (AgentPanic, AssertionError) as e:
                    pickup_failed = True
                    agent.log(f'SOKO_PRIZE_SWEEP pickup failed at {here}: {e}')
                still_prize = _is_prize_glyph(int(agent.glyphs[here]))
                if not ((pickup_failed and still_prize and tries.get(here, 0) < 3)):
                    done.add(here)
                    if not is_pile_sweep:
                        prize_done.add((here[0], here[1], g_before))
                        if still_prize:
                            prize_done.add((here[0], here[1], int(agent.glyphs[here])))
                    self.__dict__.setdefault('_soko_sweep_pile_done', set()).add(here)
                else:
                    tries[here] = tries.get(here, 0) + 1
                return True
        dist, ty, tx = cands[0]
        tries[(ty, tx)] = tries.get((ty, tx), 0) + 1
        if not is_pile_sweep and tries[(ty, tx)] in (15, 40, 80) and getattr(agent, 'character', None) is not None:
            if self._soko_clear_path_blocker((ty, tx)):
                return True
        if tries[(ty, tx)] >= 125:
            if not ((not is_pile_sweep and _is_prize_glyph(int(agent.glyphs[ty, tx])))):
                done.add((ty, tx))
                if not is_pile_sweep:
                    prize_done.add((ty, tx, int(agent.glyphs[ty, tx])))
                self.__dict__.setdefault('_soko_sweep_pile_done', set()).add((ty, tx))
            else:
                cd_map[(ty, tx)] = int(bl.time) + 40
                tries[(ty, tx)] = 0
            return True
        if tries[(ty, tx)] % 25 == 0:
            cd_map[(ty, tx)] = int(bl.time) + 30
            agent.log(f'SOKO_PRIZE_SWEEP deferring temporarily blocked {(ty, tx)} (tries={tries[(ty, tx)]})')
            agent.search()
            return True
        if tries[(ty, tx)] == 1:
            agent.log(f'SOKO_PRIZE_SWEEP walking to {(ty, tx)} (dist={dist})')
        try:
            agent.go_to(ty, tx)
        except (AgentPanic, AssertionError):
            agent.search()
        return True


    def _soko_door_to_stairs(self, lv):
        """A solved Sokoban level whose up stairs we can't reach: ((door y, x), stand square) of a closed door we can
        stand orthogonally next to, nearest first; None otherwise (top level: no up stairs)."""
        agent = self.agent
        if lv.key() == (Level.SOKOBAN, 1):
            return None
        ups = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP).nonzero())]
        dis = agent.bfs()
        if not ups or any(dis[q] != -1 for q in ups):
            return None
        H, W = dis.shape
        best = None
        for dy, dx in zip(*utils.isin(lv.objects, G.DOOR_CLOSED).nonzero()):
            for sy, sx in ((dy - 1, dx), (dy + 1, dx), (dy, dx - 1), (dy, dx + 1)):
                if 0 <= sy < H and 0 <= sx < W and dis[sy, sx] >= 0 and (best is None or dis[sy, sx] < best[0]):
                    best = (int(dis[sy, sx]), ((int(dy), int(dx)), (int(sy), int(sx))))
        if best is not None and getattr(self, '_door_logged', None) != (lv.key(), best[1][0]):
            self._door_logged = (lv.key(), best[1][0])
            agent.log(f'SOKO solved, up stairs {ups} cut off: kicking the door at {best[1][0]}')
        return best[1] if best else None


    def _soko_learn_scare(self, lv):
        """SOKO_SCARE: standing on a top-level prize closet square, a scroll there is the des file's cursed scare
        monster -- remember its label (power.is_known_scare reads inventory.scare_labels)."""
        if lv.key() != (Level.SOKOBAN, 1):
            return
        hit = self.__dict__.get('_soko_official', {}).get(lv.key())
        agent = self.agent
        if not hit or (agent.blstats.y, agent.blstats.x) not in hit[5]:
            return
        texts = [agent.message or ''] + [i.text for i in (agent.inventory.items_below_me or [])]
        for m in re.finditer(r'scrolls? labeled ([A-Z0-9 ]+?)(?:[.,]|$| \(| named| called)', ' | '.join(texts)):
            label = m.group(1).strip()
            if label and label not in agent.inventory.scare_labels:
                agent.inventory.scare_labels.add(label)
                agent.log(f'SOKO scare monster is labeled {label!r} (the scroll on the prize square, sokoban.des)')


    _SOKO_FILLABLE = frozenset({SS.S_hole, SS.S_pit, SS.S_spiked_pit, SS.S_trap_door})


    def _soko_clear_phantoms(self, lv):
        """(bug fix 2026-09-29) The puzzle's holes are the official ones (sokoban.des; no random traps in Sokoban): a
        remembered trap anywhere else is not a hole to fill. dev27rec s19126: a 'trap door' the fall memory wrote on
        the square BEFORE a fall made a finished soko3-1 look one hole short (dropped). But such a trap can be real
        (probe of seed 10313: a HOLE at soko3-1's door square, under a corpse; the bot fell through it twice), so the
        map is left alone -- walking keeps avoiding it -- and only the puzzle logic ignores it. Returns the official
        hole squares (None when the map isn't placed)."""
        oholes = self._soko_official_match(lv)[3]
        if oholes is None:
            return None
        traps = set((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.TRAPS).nonzero()))
        extra = (traps | set(getattr(lv, 'soko_holes', ()))) - oholes
        if len(extra) > 2:
            # more than a stray trap or two: rather a misplaced official map -- trust what we saw
            if getattr(self, '_phantom_refused', None) != (lv.key(), len(extra)):
                self._phantom_refused = (lv.key(), len(extra))
                self.agent.log(f'SOKO {len(extra)} traps off the official holes: map placement distrusted')
            return None
        # (2026-09-30) an extra REAL hole/pit is a hole to fill too: s10313's hole on soko3-1's door square is the only
        # way to the up stairs (dev35: solved level, 7666 turns stuck). The fall memory no longer invents traps in
        # Sokoban, so a hole/pit glyph off the official list is real; other trap kinds stay ignored.
        # only in the puzzle area or on its rim (the door-square hole): a hole inside the stair room can't take a boulder
        # and is walked around (dev37 s? (26,8) of soko3-1 made the board 'deadlocked' and it was dropped)
        region = self.__dict__.get('_soko_official', {}).get(lv.key(), (None,) * 7)[6]
        near_region = lambda q: region is not None and region[max(0, q[0] - 1):q[0] + 2, max(0, q[1] - 1):q[1] + 2].any()
        fillable = {q for q in extra if lv.objects[q] in self._SOKO_FILLABLE and near_region(q)}
        if (lv.key() == (Level.SOKOBAN, 1) and fillable):
            official_open = any(lv.objects[q] in G.TRAPS for q in oholes) or bool(set(getattr(lv, 'soko_holes', ())) & oholes)
            if not official_open:
                cut_holes = {q for q in fillable if q[1] in (49, 50) and 4 <= q[0] <= 19}
                if cut_holes:
                    fillable -= cut_holes
                    if getattr(self, '_zoo_cut_handoff_logged', None) != (lv.key(), frozenset(cut_holes)):
                        self._zoo_cut_handoff_logged = (lv.key(), frozenset(cut_holes))
                        self.agent.log(f'SOKO_ZOO_HOLE_AND_LEO handing solved 4:1 unofficial cut hole(s) '
                                       f'{sorted(cut_holes)} to SOKO_41_HOLE_RESCUE_V1')
                if (fillable and lv.key() == self.agent.current_level().key() and self._soko_bt_min_boulders() == 0):
                    ignored = sorted(fillable)
                    fillable = set()
                    if getattr(self, '_soko41_nonblock_holes_logged', None) != tuple(ignored):
                        self._soko41_nonblock_holes_logged = tuple(ignored)
                        self.agent.log(f'SOKO solved 4:1: ignoring non-blocking unofficial hole(s) {ignored} '
                                       f'(prize closet reachable with 0 boulders)')
        logged = self.__dict__.setdefault('_extra_traps_logged', {})
        if extra and logged.get(lv.key()) != extra:
            logged[lv.key()] = frozenset(extra)
            self.agent.log(f'SOKO traps off the official holes: {sorted(extra)}, to fill: {sorted(fillable)}')
        return frozenset(oholes | fillable)


    def _soko_puzzle_open(self, lv):
        """True while a puzzle hole is still open: a trap glyph or a remembered hole on an official hole square (any
        trap at all when the official map isn't placed)."""
        agent = self.agent
        if lv.key() == agent.current_level().key() and agent.blstats.time - getattr(lv, '_terrain_holes_t', -999) >= 50:
            # (2026-09-30, David: tie the bot to what the UI shows) NetHack's own trap memory (#terrain, no game time)
            # decides which holes are open. The endgame solver refreshed it, but outside it a filled hole stayed 'open'
            # (vision audit a59: (4,48) on the top level, 2400-3300 turns in 3 games -- the prize never walked to)
            agent._soko_terrain_refresh(lv)
        oholes = self._soko_clear_phantoms(lv)
        traps = utils.isin(lv.objects, G.TRAPS)
        if oholes is None:
            return bool(traps.any())
        is_open = any(traps[q] for q in oholes) or bool(set(getattr(lv, 'soko_holes', ())) & oholes)
        if is_open:
            # (2026-09-30) the boulder invariant says no hole can be left (every filled hole took a boulder): the rest of
            # the memory is stale -- the level is solved. A mimic counted as a boulder only raises the estimate.
            bmap = self.soko_boulders()
            left = {q for q in oholes if traps[q]} | (set(getattr(lv, 'soko_holes', ())) & oholes)
            only_official = left <= self._soko_official_match(lv)[3]   # an extra (dug) hole took no boulder
            live_or_fresh = False
            live_trap = any(int(agent.glyphs[q]) in G.TRAPS for q in oholes)
            same_turn_terrain = (
                lv.key() == agent.current_level().key() and getattr(lv, '_terrain_holes_t', -999) == agent.blstats.time and bool(set(getattr(lv, 'soko_holes', ())) & oholes)
            )
            live_or_fresh = live_trap or same_turn_terrain
            if only_official and not live_or_fresh and self._soko_expected_holes(lv, int(bmap.sum())) == 0:
                if getattr(self, '_zero_holes_logged', None) != lv.key():
                    self._zero_holes_logged = lv.key()
                    self.agent.log(f'SOKO boulder count says 0 holes left: remembered holes are stale, level solved')
                return False
        return is_open


    # (2026-09-30) slow monsters safe to melee for a Sokoban plan (passive acid/stun/fire; the Valkyrie resists cold):
    # never a floating eye or gelatinous cube (paralysis), a gas spore (explodes), an ochre jelly (engulfs), the Oracle
    _SOKO_MELEE_OK = frozenset({'acid blob', 'yellow mold', 'green mold', 'red mold', 'brown mold', 'blue jelly',
                                'spotted jelly', 'lichen'})


    _SOKO_RANGED_BLOCKERS = frozenset({'floating eye', 'gas spore', 'brown pudding', 'black pudding',
                                       'ochre jelly', 'gelatinous cube'})


    def _soko_clear_path_blocker(self, target):
        """Ranged-only clearance of a non-melee sessile/slow corridor blocker (floating eye, gas spore,
        pudding, ochre jelly, gelatinous cube) while `target` is unreachable. Never melees."""
        agent = self.agent
        bl = agent.blstats
        if agent.character.prop.blind or agent.character.prop.hallu or agent.character.prop.polymorph:
            return False
        lv = agent.current_level()
        H, W = agent.glyphs.shape
        y0, x0 = int(bl.y), int(bl.x)
        cands = [
            (max(abs(y - target[0]), abs(x - target[1])), max(abs(y - y0), abs(x - x0)), int(y), int(x), m.mname)
            for (_, y, x, m, _) in agent.get_visible_monsters()
            if m.mname in self._SOKO_RANGED_BLOCKERS
            and not agent.monster_tracker.peaceful_monster_mask[y, x]
        ]
        if not cands:
            return False
        cands.sort()
        ammo = agent.inventory.get_best_ranged_set()[1] or agent._feye_junk()
        ray = self._soko_pinned_ray()
        if ammo is None and ray is None:
            return False
        mt = agent.monster_tracker
        pets = utils.isin(agent.glyphs, G.PETS)

        def line_clear(sy0, sx0, ty, tx, max_steps=None):
            dy, dx = ty - sy0, tx - sx0
            dist = max(abs(dy), abs(dx))
            if dist == 0 or not (dy == 0 or dx == 0 or abs(dy) == abs(dx)):
                return False, 0, 0
            uy, ux = (1 if dy > 0 else -1 if dy < 0 else 0), (1 if dx > 0 else -1 if dx < 0 else 0)
            limit = dist if max_steps is None else max(dist, max_steps)
            for k in range(1, limit):
                yy, xx = sy0 + uy * k, sx0 + ux * k
                if not (0 <= yy < H and 0 <= xx < W):
                    return False, uy, ux
                if k < dist:
                    if not (lv.walkable[yy, xx] or int(agent.glyphs[yy, xx]) in G.BOULDER
                            or int(lv.objects[yy, xx]) in G.TRAPS):
                        return False, uy, ux
                if mt.peaceful_monster_mask[yy, xx] or pets[yy, xx]:
                    return False, uy, ux
            return True, uy, ux

        dis = None
        from ..combat import fight_heur
        for _, dist, my, mx, name in cands:
            if name == 'gas spore' and fight_heur.spore_blast_hits_friend(agent, my, mx):
                continue
            min_dist = 2 if name == 'gas spore' else 1
            ray_ok = (ray is not None
                      and not (ray.object.name == 'cold' and name == 'gelatinous cube')
                      and not (ray.object.name == 'lightning' and name == 'black pudding'))
            if min_dist <= dist <= 7:
                ok, uy, ux = line_clear(y0, x0, my, mx)
                if ok and ammo is not None and dist <= 6:
                    agent.log(f'SOKO_STALL_FEYE firing {ammo.text!r} at path blocker {name} {(my, mx)} '
                              f'to reach {target}')
                    agent.fire(ammo, agent.calc_direction(y0, x0, y0 + uy, x0 + ux))
                    return True
                if ok and ray_ok and self._ray_safe(uy, ux):
                    ok_ray, _, _ = line_clear(y0, x0, my, mx, max_steps=8)
                    if ok_ray:
                        agent.log(f'SOKO_STALL_FEYE zapping {ray.text!r} at path blocker {name} {(my, mx)} '
                                  f'to reach {target}')
                        try:
                            agent.zap(ray, agent.calc_direction(y0, x0, y0 + uy, x0 + ux))
                        except (AgentPanic, AssertionError) as e:
                            agent.log(f'SOKO_STALL_FEYE zap failed: {e}')
                            agent.search()
                        return True
            if dis is None:
                dis = agent.bfs()
            spots = []
            for qy in range(max(0, my - 6), min(H, my + 7)):
                for qx in range(max(0, mx - 6), min(W, mx + 7)):
                    dstep = int(dis[qy, qx])
                    if dstep <= 0 or dstep > 8:
                        continue
                    qdist = max(abs(my - qy), abs(mx - qx))
                    if not (min_dist <= qdist <= 6):
                        continue
                    if not (my == qy or mx == qx or abs(my - qy) == abs(mx - qx)):
                        continue
                    ok_q, _, _ = line_clear(qy, qx, my, mx)
                    if ok_q:
                        spots.append((dstep, qdist, qy, qx))
            if spots:
                spots.sort()
                _, _, qy, qx = spots[0]
                try:
                    agent.go_to(qy, qx)
                except (AgentPanic, AssertionError):
                    agent.search()
                return True
        return False


    def _soko_clear_blocker(self, target, known=None, allow_pudding=False):
        """A melee-safe slow monster keeps us from the plan's next square `target`: walk next to it and force-fight it
        (at >= 60% HP; else wait a turn). `known`: its name from the sessile memory when it sits out of sight (behind a
        boulder: dev36 s? green mold, the glyph there wasn't a monster). True: acted."""
        agent = self.agent
        bl = agent.blstats
        if known is not None:
            my, mx, name = target[0], target[1], known
        else:
            ok_names = self._SOKO_MELEE_OK
            if (allow_pudding and not agent.character.prop.polymorph and bl.hitpoints >= max(50, int(0.65 * bl.max_hitpoints))):
                adj_hostiles = sum(
                    1 for (_, yy, xx, _, _) in agent.get_visible_monsters()
                    if max(abs(int(yy) - int(bl.y)), abs(int(xx) - int(bl.x))) <= 1
                    and not agent.monster_tracker.peaceful_monster_mask[yy, xx]
                )
                if adj_hostiles <= 2:
                    ok_names = ok_names | {'brown pudding'}
            mons = [(max(abs(y - target[0]), abs(x - target[1])), y, x, m.mname)
                    for (_, y, x, m, _) in agent.get_visible_monsters() if m.mname in ok_names]
            if not mons:
                return False
            _, my, mx, name = min(mons)
        if bl.hitpoints < 0.6 * bl.max_hitpoints or \
                (name in ('brown mold', 'blue jelly') and agent.character.role != Character.VALKYRIE):
            agent.search()   # heal first (brown mold / blue jelly: cold, safe only for the cold-resistant Valkyrie)
            return True
        if max(abs(my - bl.y), abs(mx - bl.x)) == 1:
            if getattr(self, '_blocker_logged', None) != (my, mx):
                self._blocker_logged = (my, mx)
                agent.log(f'SOKO plan blocked by a {name} at {(my, mx)}: fighting it')
            with agent.atom_operation():
                agent.step(A.Command.FIGHT)
                agent.direction(agent.calc_direction(bl.y, bl.x, my, mx))
            return True
        dis = agent.bfs()
        near = sorted((int(dis[qy, qx]), qy, qx) for qy in (my - 1, my, my + 1) for qx in (mx - 1, mx, mx + 1)
                      if (qy, qx) != (my, mx) and 0 <= qy < dis.shape[0] and 0 <= qx < dis.shape[1] and dis[qy, qx] >= 0)
        ddy, ddx = int(my) - int(bl.y), int(mx) - int(bl.x)
        if (not near or near[0][0] > 8) and (ddy == 0 or ddx == 0 or
                                                                             abs(ddy) == abs(ddx)) and max(abs(ddy), abs(ddx)) <= 6 and not agent.character.prop.polymorph:
            # (2026-09-30) SOKO_THROW_BLOCKER: the blocker sits behind a boulder with no square next to it reachable
            # (dbg107 s10324: a mimic on soko1, 1500 turns of refused pushes, level dropped). zap.c bhit(): only a heavy
            # iron ball stops at a boulder -- a thrown dagger/dart/rock flies over it
            ammo = agent.inventory.get_best_ranged_set()[1] or agent._feye_junk()
            if ammo is not None:
                sy, sx = int(np.sign(int(ddy))), int(np.sign(int(ddx)))
                agent.log(f'SOKO throwing {ammo.text!r} over the boulder at the {name} on {(my, mx)}')
                agent.fire(ammo, agent.calc_direction(bl.y, bl.x, bl.y + sy, bl.x + sx))
                return True
        if not near:
            return False
        try:
            agent.go_to(near[0][1], near[0][2])
        except (AgentPanic, AssertionError):
            agent.search()
        return True


    def _soko_expected_holes(self, lv, n_boulders):
        """Sokoban invariant (David): every filled hole consumes exactly one boulder, so holes left = official holes -
        official boulders + boulders now + boulders destroyed. None when the official map isn't placed or the counts
        don't fit (a scroll of earth, boulders not all seen yet)."""
        from ..soko_maps import BOULDERS, HOLES
        hit = self._soko_official_match(lv)
        if hit[1] is None or hit[0] not in BOULDERS or getattr(lv, 'soko_earth', False):
            return None
        region = self.__dict__.get('_soko_official', {}).get(lv.key(), (None,) * 7)[6]
        if region is None:
            region = hit[1]
        if not ((lv.objects != -1) | ~region).all():
            return None     # puzzle area not all seen yet: boulders may be uncounted (would fake 'solved' at arrival)
        exp = len(HOLES[hit[0]]) - BOULDERS[hit[0]] + n_boulders + getattr(lv, 'soko_broken', 0)
        return exp if 0 <= exp <= len(HOLES[hit[0]]) else None


    def _soko_check_stale_holes(self, lv, holes0):
        """(2026-09-30) SOKO_HOLE_CHECK: more remembered holes than the boulder count allows means some are stale (dev33
        s10308: soko4-2 had 2 boulders left = 0 holes, the memory still held (7,33); the plan pushed a boulder over the
        filled hole into the dead-end column under '<' and sealed the stairs). Walk next to each hole not seen from
        close by in the last 300 turns -- the view refreshes it (SOKO_HOLE_MEMORY forgets filled ones). False: walking;
        None: nothing to check (or all checked: trust the memory)."""
        agent = self.agent
        bmap = self.soko_boulders()
        exp = self._soko_expected_holes(lv, int(bmap.sum()))
        ohs = self._soko_official_match(lv)[3] or frozenset()
        holes0 = frozenset(holes0) & ohs          # an extra (dug) hole took no boulder: official ones only
        if exp is None or len(holes0) <= exp:
            return None
        t = agent.blstats.time
        y0, x0 = agent.blstats.y, agent.blstats.x
        # looked at once per board state (boulder and hole counts): being next to a hole BEFORE it was filled says
        # nothing (the replay of s10308 had stood by (7,33) while filling the column)
        state = (int(bmap.sum()), len(holes0))
        seen = lv.__dict__.setdefault('soko_hole_seen', set())
        for h in holes0:
            if max(abs(h[0] - y0), abs(h[1] - x0)) <= 1:
                seen.add((h, state))
        todo = [h for h in holes0 if (h, state) not in seen]
        if not todo:
            return None
        dis = agent.bfs()
        H, W = dis.shape
        near = sorted((int(dis[q]), q, h) for h in todo for q in
                      ((h[0] + a, h[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)
                      if 0 <= q[0] < H and 0 <= q[1] < W and dis[q] >= 0)
        if not near:
            seen.update((h, state) for h in todo)   # none reachable: trust the memory for this state
            return None
        _, q, h = near[0]
        if getattr(self, '_stale_logged', None) != (lv.key(), h):
            self._stale_logged = (lv.key(), h)
            agent.log(f'SOKO {len(holes0)} holes remembered but the boulders allow {exp}: going to look at {h}')
        try:
            agent.go_to(*q)
        except (AgentPanic, AssertionError):
            seen.add((h, state))      # can't get there: don't insist
        return False


    def _soko_earth_work(self, allow_start=False):
        """Return to arbitration while an earth obligation owns this solver.

        Admission only follows existing search failure. A fixed all-BUC proof,
        known owned scroll and unchanged public safety gates remain mandatory.
        """
        from ..soko_earth_preparation import (EarthRepair, pending_here,
            observe_public_board, certify_geometry, board_digest)
        owner=getattr(self,'_earth_repair',None)
        if pending_here(self.agent):
            try:result=owner.advance()
            except (ValueError,AgentPanic,AssertionError) as error:
                result=dict(status='needs_reconciliation',reason=str(error),phase=owner.job['phase'] if owner.job else None)
            self.agent.log('SOKO EARTH service '+json.dumps(result,sort_keys=True))
            return True
        if not allow_start:return False
        agent=self.agent
        if not any(i.category==nh.SCROLL_CLASS and i.is_unambiguous() and i.object.name=='earth'
                   and i.shop_status==Item.NOT_SHOP and i.count>0 for i in agent.inventory.items):return False
        try:
            lv=agent.current_level();agent._soko_terrain_refresh(lv,push_boundary=True)
            observed,offset=observe_public_board(agent)
        except (ValueError,AgentPanic,AssertionError):return False
        key=(lv.key(),board_digest(observed))
        proofs=self.__dict__.setdefault('_earth_proofs',{})
        if key not in proofs:proofs[key]=certify_geometry(observed)
        cert=proofs[key]
        if cert['status']!='certified_hypothetical_repair':return False
        if owner is None:owner=self._earth_repair=EarthRepair(agent)
        result=owner.prepare(observed,offset,cert)
        if result['status']!='prepared':
            agent.log('SOKO EARTH admission '+json.dumps(result,sort_keys=True))
            return False
        try:result=owner.advance()
        except (ValueError,AgentPanic,AssertionError) as error:
            result=dict(status='needs_reconciliation',reason=str(error),phase=owner.job['phase'] if owner.job else None)
        agent.log('SOKO EARTH service '+json.dumps(result,sort_keys=True))
        return True


    def _soko_resource_owner(self):
        preparation = getattr(self, '_resource_preparation', None)
        if preparation is None:
            from ..soko_observed_ammo import ObservedAmmoPreparation
            preparation = ObservedAmmoPreparation(self)
            self._resource_preparation = preparation
        return preparation


    def _soko_prepare_recovery_ammo(self, stance, front, waited):
        preparation = self._soko_resource_owner()
        # Recovery has no aggregate throw cap. Twelve is this existing counted
        # pickup batch size, not a new per-game/solver ammunition limit.
        proposal = preparation.propose(stance, front, waited, 12)
        if proposal is None:
            return False
        if not preparation.start(proposal):
            return False
        preparation.job['throw_budget_scope'] = 'one recovery supply batch; no aggregate recovery throw cap'
        preparation.advance()
        return True


    def _soko_endgame_push(self, exit_to=None):
        """(ours) JF_SOKO_ENDGAME: the boulder count fell off BotHack's table (one below its last entry in all 14
        prayP1/C2 drops: a monster's wand of digging destroyed one, or the remembered boulder map dropped a phantom)
        while holes remain. Exact search instead of a drop: BFS over orthogonal pushes (never walking onto an open
        hole or pit, never pushing onto stairs), goal = one hole filled. Executes the first push of the shortest
        sequence. False: acted; True: preparation suspended, return to arbitration; None: no sequence within the limits (the caller drops the level)."""
        from collections import deque
        agent = self.agent
        lv = agent.current_level()
        H, W = lv.walkable.shape
        if self._soko_earth_work():
            return True
        if getattr(self, '_soko_xfloor_ammo', None) is not None:
            return True
        preparation = self._soko_resource_owner()
        if exit_to is None and preparation is not None and preparation.advance():
            # Propagate suspension through the BotHack caller to arbitration.
            return bool(preparation.job and preparation.job.get('suspended_reason'))
        agent._soko_terrain_refresh(lv, push_boundary=True)
        holes0 = frozenset((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.TRAPS).nonzero()))
        holes0 = holes0 | frozenset(getattr(lv, 'soko_holes', ()))   # SOKO_HOLE_MEMORY: holes hidden under items
        oholes = self._soko_clear_phantoms(lv)
        if oholes is not None:
            holes0 = holes0 & oholes
        if exit_to is None:
            r = self._soko_check_stale_holes(lv, holes0)
            if r is not None:
                return r
        # (ours) JF_SOKO_EXIT: exit_to = the down stairs -- the goal becomes 'a walk to them opens up' (w4s: 38/216
        # games stuck > 2000 turns in 'return to main dungeon' on a Sokoban level, sealed in by their own boulders)
        if not holes0 and exit_to is None:
            return None
        bmap = self.soko_boulders()
        B0 = frozenset((int(y), int(x)) for y, x in zip(*bmap.nonzero()))
        # Use the same board key as soko_recover.solve/observation. A remembered
        # hole under a boulder is stale (hack.c:235-239 removes both on filling).
        # Otherwise a successful plan never matches the executor's cache lookup,
        # and the strategy can re-solve forever without issuing a game action.
        overlap = holes0 & B0
        if overlap:
            holes0 -= B0
            if getattr(self, '_recover_overlap_logged', None) != (lv.key(), overlap):
                self._recover_overlap_logged = (lv.key(), overlap)
                agent.log(f'SOKO RECOVER canonical board: ignoring covered hole memory {sorted(overlap)}')
        if not holes0 and exit_to is None:
            return None
        stairs = set((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP | G.STAIR_DOWN).nonzero()))
        fail_key = (lv.key(), B0, holes0, (int(agent.blstats.y), int(agent.blstats.x)))
        # (bug fix 2026-09-29) follow a found plan push by push instead of re-searching before every push (a 25-push plan
        # re-ran a multi-second search 25 times: the disc8 game crawled for minutes of wall clock per few turns)
        plan = self.__dict__.setdefault('_endgame_plan', {}).get((lv.key(), exit_to is not None))
        cached = plan.get((B0, holes0)) if plan else None
        if cached is not None:
            (py, px), (dy, dx) = cached
            try:
                if (agent.blstats.y, agent.blstats.x) != (py, px):
                    try:
                        if agent.soko_travel(py, px):
                            self.__dict__.get('_endgame_unreach', {}).pop((lv.key(), (py, px), B0, holes0), None)
                            return False
                    except (AgentPanic, AssertionError):
                        pass
                    unreachable = (agent.blstats.y, agent.blstats.x) != (py, px)
                    if unreachable and agent.bfs()[py, px] != -1:
                        # (2026-09-30) '_' travel stops as soon as a hostile comes into view (hack.c lookaround), so
                        # next to the zoo it rarely arrives -- not 'unreachable': walk our own path instead (probe of
                        # dev56 s10314: plain floor with a floor path, written off after 300 turns, level dropped)
                        try:
                            agent.go_to(py, px)
                        except (AgentPanic, AssertionError):
                            pass
                        if (agent.blstats.y, agent.blstats.x) == (py, px):
                            self.__dict__.get('_endgame_unreach', {}).pop((lv.key(), (py, px), B0, holes0), None)
                            return False
                        unreachable = True
                    if unreachable:
                        if os.environ.get('JF_SOKO_STANCE_DEBUG') == '1':
                            # Read-only public evidence; never call BFS/far-look
                            # speculatively while recording a failed route.
                            y0, y1 = max(0, py - 1), min(H, py + 2)
                            x0, x1 = max(0, px - 1), min(W, px + 2)
                            evidence = dict(level=tuple(map(int, lv.key())),
                                            target=(int(py), int(px)),
                                            player=(int(agent.blstats.y), int(agent.blstats.x)),
                                            origin=(y0, x0),
                                            glyphs=agent.glyphs[y0:y1, x0:x1].tolist(),
                                            objects=lv.objects[y0:y1, x0:x1].tolist(),
                                            walkable=lv.walkable[y0:y1, x0:x1].tolist(),
                                            blocked=sorted(tuple(map(int, q)) for q in getattr(lv, 'soko_blocks', ())),
                                            message=agent.message)
                            stamp = json.dumps(evidence, sort_keys=True)
                            if getattr(self, '_stance_debug_last', None) != stamp:
                                self._stance_debug_last = stamp
                                agent.log('SOKO STANCE public ' + stamp)
                        if self._soko_clear_blocker((py, px)):
                            return False
                        u = self.__dict__.setdefault('_endgame_unreach', {})
                        first = u.setdefault((lv.key(), (py, px), B0, holes0), agent.blstats.time)
                        if agent.blstats.time - first >= 80:
                            if self._soko_clear_path_blocker((py, px)):
                                return False
                        if agent.blstats.time - first >= 40:
                            if self._soko_clear_blocker((py, px), allow_pudding=True):
                                return False
                        if (MON.is_monster(agent.glyphs[py, px]) or (py, px) in getattr(lv, 'sessile', {})) and (
                                agent.blstats.time - first < 300):
                            # (2026-09-30) a monster stands ON the stand square (replay of s10284: an eye/blob drifted
                            # onto (14,34); 50 'unreachable' turns later the square was blocked and the level dropped):
                            # wait for it to move -- not a reason to re-plan (bounded at 300t under stall fix)
                            agent.search()
                            return False
                        # (2026-09-30) the plan's stand square is unreachable for us (the solver thought otherwise):
                        # dev37 s10295 tried to walk to (13,29) for 7000 turns. After 50 turns re-plan with it blocked.
                        if agent.blstats.time - first >= 300:
                            # (2026-09-30) usually a monster in the way: wait 300 turns, then plan afresh; block the
                            # square only when a fresh plan runs into it again (dev40-42: blocked after 50 turns, the
                            # board went 'dead' and soko levels were dropped)
                            plan.pop((B0, holes0), None)
                            del u[(lv.key(), (py, px), B0, holes0)]
                            again = self.__dict__.setdefault('_endgame_unreach_again', set())
                            if (lv.key(), (py, px), B0, holes0) in again:
                                lv.__dict__.setdefault('soko_blocks', set()).add((py, px))
                                lv.__dict__.setdefault('soko_unreach_blocks', set()).add((py, px))
                                agent.log(f'SOKO plan square {(py, px)} unreachable again: re-planning without it')
                            else:
                                again.add((lv.key(), (py, px), B0, holes0))
                                self.__dict__.get('_recover_fail', set()).clear()
                                agent.log(f'SOKO plan square {(py, px)} unreachable for 300 turns: planning afresh')
                            return False
                        agent.search()
                        return False
                    agent.go_to(py, px)
                    return False
                t0 = agent.blstats.time
                had_boulder = (0 <= py + dy < H and 0 <= px + dx < W
                               and bool(utils.isin(agent.glyphs[py + dy:py + dy + 1, px + dx:px + dx + 1], G.BOULDER).any()))
                shared_push = None
                try:
                    with agent.atom_operation():
                        agent.direction(agent.calc_direction(py, px, py + dy, px + dx))
                finally:
                    squeezed = self._soko_back_out_squeeze((py, px), (py + dy, px + dx))
                    if shared_push is not None and not squeezed:
                        from ..soko_push_memory import confirm
                        confirm(self, shared_push)
                self._soko_last_push_t = agent.blstats.time
                boulder_stayed = (had_boulder and 0 <= py + dy < H and 0 <= px + dx < W
                                  and bool(utils.isin(agent.glyphs[py + dy:py + dy + 1, px + dx:px + dx + 1], G.BOULDER).any()))
                stayed_cnt = self.__dict__.setdefault('_endgame_stayed_cnt', {})
                if (boulder_stayed and (agent.blstats.y, agent.blstats.x) == (py, px) and not agent.in_pit() and not agent.in_web()):
                    stayed_cnt[fail_key] = stayed_cnt.get(fail_key, 0) + 1
                else:
                    stayed_cnt.pop(fail_key, None)
                # (bug fix 2026-09-29) a refused push ('You try to move the boulder, but in vain.') takes no turn: the
                # cached plan replayed it ~90k times (dev5/dev1/boh2 seed games at 18 steps per turn). Also handle
                # persistent 1-turn monster-blocked pushes (>=5x on same push) where time advances by 1 but the boulder
                # does not move (s975200174: 2,460 turns pushing into pinned 'I').
                if (squeezed or agent.blstats.time == t0 or stayed_cnt.get(fail_key, 0) >= 5) and (agent.blstats.y, agent.blstats.x) == (py, px):
                    beyond = (py + 2 * dy, px + 2 * dx)
                    gb = agent.glyphs[beyond] if 0 <= beyond[0] < H and 0 <= beyond[1] < W else None
                    ses = getattr(lv, 'sessile', {}).get(beyond)
                    known = ses[2] if ses and len(ses) > 2 and ses[2] in self._SOKO_MELEE_OK else None
                    if (gb is not None and MON.is_monster(gb) and MON.permonst(gb).mname in self._SOKO_MELEE_OK) or known:
                        # (2026-09-30) a mold / blob beyond the boulder (dev35/36: a green mold, 30 refusals, soko3-2
                        # dropped): go next to it and fight it -- molds never move. Out of sight behind the boulder, the
                        # sessile memory names it.
                        if self._soko_clear_blocker(beyond, known=known):
                            return False
                        # can't stand next to it: throw over the boulder (zap.c bhit: thrown objects pass boulders;
                        # a mold has a few HP) -- dev37 s? green mold at soko3-2's (10,34), refused 30x, level dropped
                        agent.inventory.items.update(force=True)
                        ammo = agent.inventory.get_best_ranged_set()[1] or agent._feye_junk()
                        if ammo is not None and not agent.character.prop.polymorph:
                            if getattr(self, '_blocker_throw_logged', None) != beyond:
                                self._blocker_throw_logged = beyond
                                agent.log(f'SOKO throwing {ammo.text!r} over the boulder at the {known or "monster"} '
                                          f'at {beyond}')
                            try:
                                agent.fire(ammo, agent.calc_direction(py, px, py + dy, px + dx))
                            except (AgentPanic, AssertionError):
                                agent.inventory.items.update(force=True)
                            return False
                    # (2026-09-30) SOKO_THROW_BLOCKER, any monster: it stayed behind the boulder 100+ turns and 10+
                    # refusals (it isn't moving off) -- throw over the boulder at it (dbg107 s10315: unseen, 1500 turns
                    # of refusals on soko4, top level dropped; s10324 a mimic). Peacefuls are rare in Sokoban.
                    n_ref = self.__dict__.get('_endgame_refused', {}).get(fail_key, 0)
                    t_ref = self.__dict__.get('_endgame_refused_t', {}).get(fail_key, agent.blstats.time)
                    # (any refused push that lasts: a hidden mimic gives no 'monster behind' message -- dev118 s10324)
                    if n_ref >= 10 and agent.blstats.time - t_ref >= 100 and not agent.character.prop.polymorph and not agent.hostile_near(1):
                        # a pick-axe / wand of striking breaks the boulder (dig-break, Luck -1) -- the solver path never
                        # tried it (dbg116 s10281: a mimic behind the top level's boulder, a pick carried, level dropped)
                        r = self._soko_dig_break(px, py + 1, px + dx, py + dy + 1, 'endgame')
                        if r is not None:
                            plan.pop((B0, holes0), None)
                            return False
                        agent.inventory.items.update(force=True)
                        # an attack ray passes over the boulder (zap.c buzz) -- cold first (a Valkyrie resists its bounce),
                        # fire/lightning only with HP for a bounce (dbg123 s10287: a tengu behind it, a wand of fire unused)
                        prefs = ['cold', 'magic missile'] + \
                            (['fire', 'lightning'] if agent.blstats.hitpoints >= 60 else [])
                        wands = [i for i in agent.inventory.items if i.is_wand() and i.is_unambiguous() and
                                 i.object.name in prefs and not agent.inventory.is_known_empty(i)]
                        zc = self.__dict__.setdefault('_soko_blocker_zaps', {})
                        if wands and zc.get(fail_key, 0) < 6:
                            w = min(wands, key=lambda i: prefs.index(i.object.name))
                            zc[fail_key] = zc.get(fail_key, 0) + 1
                            agent.log(f'SOKO_THROW_BLOCKER zapping {w.text!r} over the boulder at the monster at {beyond} '
                                      f'({zc[fail_key]})')
                            try:
                                agent.zap(w, agent.calc_direction(py, px, py + dy, px + dx))
                            except (AgentPanic, AssertionError):
                                agent.inventory.items.update(force=True)
                            if 'Nothing happens' in (agent.message or '') or 'You wrest' in (agent.message or ''):
                                agent.inventory.mark_empty(w)
                            return False
                        ammo = agent.inventory.get_best_ranged_set()[1] or agent._feye_junk()
                        if ammo is None:
                            ammo = next((i for i in agent.inventory.items if not i.equipped and i.objs and
                                         i.shop_status != Item.UNPAID and i.category == nh.GEM_CLASS and
                                         not any(o.name in ('luckstone', 'loadstone', 'touchstone') for o in i.objs) and
                                         i.unit_weight(with_content=False) <= 15), None)
                            if ammo is None and agent.blstats.time - t_ref >= 250:
                                ammo = next((i for i in agent.inventory.items if not i.equipped and i.objs and
                                             i.shop_status != Item.UNPAID and i.category == nh.FOOD_CLASS and
                                             i.is_unambiguous() and i.object.name == 'egg'), None)
                        if ammo is None:
                            # Parity with _soko_bothack_step (dothrow.c): throw spare candles, extra unicorn horn,
                            # light unenchanted armor, or mundane tools over the boulder before dropping endgame.
                            ammo = self._soko_junk_throw_item()
                        if ammo is not None:
                            agent.log(f'SOKO_THROW_BLOCKER throwing {ammo.text!r} over the boulder at the monster at '
                                      f'{beyond} ({n_ref} refusals)')
                            try:
                                agent.fire(ammo, agent.calc_direction(py, px, py + dy, px + dx))
                            except (AgentPanic, AssertionError):
                                agent.inventory.items.update(force=True)
                            n = self.__dict__.setdefault('_endgame_refused', {})
                            n[fail_key] = n_ref + 1
                            return False
                        if agent.can_engrave() and not agent.character.prop.blind:
                            from ..castle_power import _untested_wands
                            tested = self.__dict__.setdefault('_bh_etested', set())
                            cand = [w for w in _untested_wands(agent) if w.glyphs[0] not in tested]
                            if cand:
                                w = cand[0]
                                tested.add(w.glyphs[0])
                                im = agent.inventory.item_manager
                                try:
                                    with agent.atom_operation():
                                        types = agent.inventory._engrave_single_wand(w)
                                    if types is not None:
                                        im._glyph_to_possible_wand_types[w.glyphs[0]] = types
                                        im._already_engraved_glyphs.add(w.glyphs[0])
                                        im.possible_objects_from_glyph(w.glyphs[0])
                                    agent.inventory.items.update(force=True)
                                    agent.log(f'SOKO_THROW_BLOCKER engrave-tested {w.text!r}: '
                                              f'{None if types is None else [o.name for o in types]}')
                                except (AgentPanic, AssertionError) as e:
                                    agent.log(f'SOKO_THROW_BLOCKER engrave test of {w.text!r} failed: {e}')
                                return False
                        if exit_to is None and self._soko_prepare_recovery_ammo(
                                (py, px), (py + dy, px + dx), agent.blstats.time - t_ref):
                            # Keep the board-bound cached plan. The same owner
                            # returns here before any new solver stage executes.
                            return False
                    # (bug fix 2026-09-29) search on EVERY refusal: it takes a turn, so a monster behind the boulder can
                    # move off (dev26rec s10xxx: a gnome behind the push, 5 instant refusals, soko1-2 dropped with 4
                    # holes left). After 30, plan again with that square blocked (2026-09-30), not give the level up.
                    by2, bx2 = beyond
                    if 0 <= by2 < agent.glyphs.shape[0] and 0 <= bx2 < agent.glyphs.shape[1] and ((nh.glyph_is_object(int(agent.glyphs[by2, bx2])) and agent.glyphs[by2, bx2] not in G.BOULDER) or
                             agent.glyphs[by2, bx2] in G.INVISIBLE_MON):
                        # ('I' too: after the first blow the mimic's square shows NetHack's remembered-unseen marker)
                        # (2026-09-30) a boulder is always pushed onto items (hack.c moverock), so a refused push onto an
                        # 'item' is a mimic posing as one (probe of dev66 s10308: small mimic ap_type=object on the
                        # square; blocked 30x, re-planned in a loop, soko3-2 dropped -- solvable in 107 pushes)
                        mt = self.__dict__.setdefault('_mimic_fight', {})
                        t0 = mt.setdefault((lv.key(), beyond), agent.blstats.time)
                        if agent.blstats.time - t0 < 60:
                            if agent.blstats.time == t0:
                                agent.log(f'SOKO push onto the item/I at {beyond} refused: a mimic or hidden monster -- fighting it')
                            if self._soko_clear_blocker(beyond, known='mimic'):
                                return False
                    n = self.__dict__.setdefault('_endgame_refused', {})
                    n[fail_key] = n.get(fail_key, 0) + 1
                    first = self.__dict__.setdefault('_endgame_refused_t', {}).setdefault(fail_key, agent.blstats.time)
                    agent.search()
                    # (2026-09-30) patience in game turns, as BotHack's step (300): dev35 s? counted 30 refusals in 15
                    # turns while an ogre king fought us from behind the boulder, and the level was dropped
                    if n[fail_key] >= 30 and agent.blstats.time - first >= 300:
                        blocks = lv.__dict__.setdefault('soko_blocks', set())
                        if (exit_to is None):
                            eg_thrown = self.__dict__.setdefault('_eg_thrown', {})
                            eg_tk = (lv.key(), (px + dx, py + dy + 1))
                            rescued = self._soko_pinned_rescue_v3(
                                eg_tk, px, py + 1, px + dx, py + dy + 1, 'endgame',
                                agent.blstats.time, first, 40, eg_thrown, preparation,
                            )
                            if rescued is not None:
                                n[fail_key] = 24
                                self.__dict__.setdefault('_endgame_refused_t', {})[fail_key] = agent.blstats.time - 290
                                return rescued
                        plan.pop((B0, holes0), None)
                        if beyond in blocks:
                            self.__dict__.setdefault('_endgame_giveup', set()).add(fail_key)
                        blocks.add(beyond)
                        # (2026-09-30) start the count afresh: kept, a re-plan through the same push was refused at once
                        # and blocked again -- 80 s of solver search per game turn (dev58a: a 20->60 s search loop)
                        n.pop(fail_key, None)
                        self._endgame_refused_t.pop(fail_key, None)
                        agent.log(f'SOKO endgame push {(py, px)}+{(dy, dx)} refused 30x: plan dropped, {beyond} blocked')
            except (AgentPanic, AssertionError):
                agent.search()
            return False
        if exit_to is not None and fail_key in self.__dict__.setdefault('_exit_fail', set()):
            return None     # searched this exact position already: nothing opens (don't re-run a 30k-state BFS)
        if fail_key in self.__dict__.setdefault('_endgame_giveup', set()):
            return None     # a push here was refused 30 times (a pinned monster): leave it to the level logic
        floor = lv.walkable.copy()
        agent.bfs()
        bw = getattr(agent, '_bfs_walkable', None)
        if bw is not None and bw.shape == floor.shape:
            floor = (bw | (lv.walkable & utils.isin(agent.glyphs, G.MONS))).copy()
        for (y, x) in B0 | holes0:
            floor[y, x] = True          # boulder squares and holes are floor under them
        excl_sq = []
        name, off, score, _ = self._soko_official_match(lv)
        if getattr(self, '_official_logged', None) != lv.key():
            self._official_logged = lv.key()
            agent.log(f'SOKO official map {name} (score {score}): '
                      f'{"+" + str(int((off & ~floor).sum())) + " floor squares" if off is not None else "no match"}')
        if off is not None:
            # (2026-09-30) only floor we haven't seen: a SEEN official square our map calls unwalkable stays so --
            # the solver planned stand squares go_to could never reach (dev39: 'plan square unreachable' x6)
            unseen = off & (lv.objects == -1)
            excl_m = off & ~unseen & ~floor
            excl = int(excl_m.sum())
            excl_sq = [(int(y), int(x)) for y, x in zip(*excl_m.nonzero())]
            if excl and getattr(self, '_off_excl_logged', None) != (lv.key(), excl):
                self._off_excl_logged = (lv.key(), excl)
                agent.log(f'SOKO official floor: {excl} seen squares we can\'t walk stay walls for the plan')
            floor |= unseen
            # squares never seen at all (objects == -1) become walkable for go_to too; a seen glyph overrides it
            lv.walkable[unseen] = True
        D = ((-1, 0), (1, 0), (0, -1), (0, 1))

        # (2026-09-29, David) we walk 8-way in Sokoban too; only pushes are orthogonal. hack.c test_move: no diagonal
        # squeeze between two bad_rock squares (wall/rock, or a boulder in Sokoban) and no diagonal step into or out
        # of an intact doorway
        doors = utils.isin(lv.objects, G.DOORS) | lv.intact_doors
        D8 = D + ((-1, -1), (-1, 1), (1, -1), (1, 1))

        def solid(c, B):
            return not (0 <= c[0] < H and 0 <= c[1] < W) or not floor[c] or c in B

        def reach(p, B, Hs):
            seen, todo = {p}, [p]
            while todo:
                y, x = todo.pop()
                for dy, dx in D8:
                    q = (y + dy, x + dx)
                    if not (0 <= q[0] < H and 0 <= q[1] < W) or not floor[q] or q in B or q in Hs or q in seen:
                        continue
                    if dy and dx and (doors[y, x] or doors[q] or (solid((y + dy, x), B) and solid((y, x + dx), B))):
                        continue
                    seen.add(q)
                    todo.append(q)
            return seen

        # (2026-09-29) stationary monsters (a floating eye parked in soko-2b's gap: disc8 s10104) are walls for the plan
        # -- (bug fix 2026-09-29) only while one shows there now: a remembered square (the mold died, the blob or spore
        # drifted off) walled off official floor and 5 dev28map boards were called dead
        mons_now = utils.isin(agent.glyphs, G.MONS)
        # (2026-09-30) squares blocked by 'unreachable'/'refused'/'pinned' last only for the board state they were found in:
        # kept for good they piled up and made soko3-1 'deadlocked' (dev39: 5 official squares walled, level dropped)
        bk = (len(B0), len(holes0))
        if getattr(lv, 'soko_blocks_key', None) != bk:
            if getattr(lv, 'soko_blocks', None):
                agent.log(f'SOKO board changed: forgetting blocked squares {sorted(lv.soko_blocks)}')
            lv.soko_blocks = set()
            lv.soko_unreach_blocks = set()
            lv.soko_blocks_key = bk
        if getattr(lv, 'soko_blocks', None):
            # (2026-09-30) a blocked square that the screen shows as lit, empty floor right now (in view, no monster, no
            # 'I') is free again -- vision audit a59: a pinned monster's square stayed blocked 920 turns after it left
            unreach_keep = getattr(lv, 'soko_unreach_blocks', set())
            seen_free = {q for q in lv.soko_blocks if q not in unreach_keep and 0 <= q[0] < H and 0 <= q[1] < W and
                         int(agent.glyphs[q]) == SS.S_room and q not in B0}
            if seen_free:
                agent.log(f'SOKO blocked squares {sorted(seen_free)} are empty floor in view: unblocked')
                lv.soko_blocks -= seen_free
        # (2026-09-30) a sessile we can melee (molds, blobs, most jellies) is floor for the plan -- the executor kills
        # it when it's in the way (_soko_clear_blocker); only the never-melee ones stay walls. dev33: an acid blob and
        # a green mold on key squares made soko3-2 'deadlocked' and the level was dropped
        blockers = frozenset((sy, sx) for (sy, sx) in getattr(lv, 'sessile', {})
                             if 0 <= sy < H and 0 <= sx < W and mons_now[sy, sx] and
                             MON.permonst(agent.glyphs[sy, sx]).mname not in self._SOKO_MELEE_OK) | \
            frozenset(getattr(lv, 'soko_blocks', ()))   # squares of pinned monsters (BotHack 'blocked 300 turns')
        static_recovery_floor = floor.copy()
        for (sy, sx) in blockers:
            if (sy, sx) not in B0 and (sy, sx) not in holes0:
                floor[sy, sx] = False
        for (sy, sx) in getattr(lv, 'soko_unreach_blocks', ()):
            if (sy, sx) not in B0 and (sy, sx) not in holes0:
                static_recovery_floor[sy, sx] = False
        for (sy, sx) in getattr(lv, 'soko_blocks', ()):
            if (sy, sx) not in B0 and (sy, sx) not in holes0:
                static_recovery_floor[sy, sx] = False
        P0 = (int(agent.blstats.y), int(agent.blstats.x))
        recover_tried = False
        if exit_to is None:
            # SOKO_RECOVER: whole-board solve by the vendored sokorecover package (soko_recover.py); its plan becomes
            # the cached plan map above. A board it can't solve is not retried (the greedy fill-one search below still is).
            rkey = (lv.key(), B0, holes0, blockers)    # a blocker gone = a new board
            tried = self.__dict__.setdefault('_recover_fail', set())
            if rkey not in tried:
                recover_tried = True
                from .. import soko_recover
                cells = lambda gl: set((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, gl).nonzero()))
                plan = soko_recover.solve(floor, lv.objects, doors, utils.isin(lv.objects, G.DOOR_CLOSED), B0, holes0,
                                          P0, cells(G.STAIR_UP), cells(G.STAIR_DOWN), lv.key(),
                                          jf_config.SOKO_RECOVER_SECONDS, agent.log, allow_retry=True,
                                          static_floor=static_recovery_floor, temporary_obstructions=blockers)
                if plan is None:
                    plan = soko_recover.solve(floor, lv.objects, doors, utils.isin(lv.objects, G.DOOR_CLOSED), B0, holes0,
                                              P0, cells(G.STAIR_UP), cells(G.STAIR_DOWN), lv.key(),
                                              min(5.0, float(jf_config.SOKO_RECOVER_SECONDS)), agent.log,
                                              allow_retry=False, static_floor=static_recovery_floor,
                                              temporary_obstructions=blockers, max_expansions_override=15_000,
                                              max_missing=3)
                if plan == 'RETRY':
                    agent.search()      # one game turn: the watchdog restarts, the long search runs next step
                    return False
                if plan:
                    if (B0, holes0) not in plan:
                        tried.add(rkey)
                        agent.log('SOKO RECOVER rejected: plan has no first push for the current board')
                        return None
                    self.__dict__.setdefault('_endgame_plan', {})[(lv.key(), False)] = plan
                    self._last_soko_recover_solved_t = int(agent.blstats.time)
                    return False
                if getattr(lv, 'soko_blocks', None):
                    # the temporary blocks may be what makes it unsolvable: drop them and try again next turn (3x per state)
                    rt = self.__dict__.setdefault('_blocks_retry', {})
                    rk = (lv.key(), B0, holes0)
                    rt[rk] = rt.get(rk, 0) + 1
                    if rt[rk] <= 3:
                        agent.log(f'SOKO no plan with blocked squares {sorted(lv.soko_blocks)}: retrying without them')
                        lv.soko_blocks = set()
                        lv.soko_unreach_blocks = set()
                        agent.search()
                        return False
                wait_blk = [q for q in blockers if q not in getattr(lv, 'soko_blocks', ())]
                if wait_blk:
                    # (2026-09-30) no plan with a floating eye / cube / spore on a key square (dev37 s? (23,10) of
                    # soko3-1: 'deadlocked', dropped at once). If the board works without it, wait for it to move
                    # (up to 300 turns; FEYE_BLOCKER deals with an eye that won't)
                    wk = (lv.key(), B0, holes0)
                    w0 = self.__dict__.setdefault('_blocker_wait', {}).setdefault(wk, agent.blstats.time)
                    if agent.blstats.time - w0 < 300:
                        free = floor.copy()
                        for q in wait_blk:
                            free[q] = True
                        # (2026-09-30) the verdict is cached per board: dev103 s21145 re-solved it (10 s) every turn
                        ok = self.__dict__.setdefault('_blocker_wait_ok', {})
                        if wk not in ok:
                            ok[wk] = bool(soko_recover.solve(
                                free, lv.objects, doors, utils.isin(lv.objects, G.DOOR_CLOSED), B0, holes0, P0,
                                cells(G.STAIR_UP), cells(G.STAIR_DOWN), lv.key(), jf_config.SOKO_RECOVER_SECONDS,
                                agent.log))
                        # SOKO_EYE_KILL: a floating eye (speed 1) won't move off the square in 300 turns (s21145 waited
                        # there with full HP): go next to it and try a ranged attack; melee is forbidden
                        eyes = [q for q in wait_blk if agent._is_floating_eye_at(*q)]
                        if ok[wk] and eyes and not agent._mobile_hostile_adjacent():   # (the eye itself is "near")
                            ey, ex = eyes[0]
                            if utils.adjacent((agent.blstats.y, agent.blstats.x), (ey, ex)):
                                agent.log(f'SOKO_EYE_KILL attacking the floating eye on {(ey, ex)}')
                                if not agent._feye_safe_attack(ey, ex, allow_soko_junk=True):
                                    agent.log('FLOATING_EYE melee veto: Sokoban blocker has no ranged attack')
                                    agent.search()
                                return False
                            dis = agent.bfs()
                            adj = [(ey + dy, ex + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
                            adj = [q for q in adj if 0 <= q[0] < dis.shape[0] and 0 <= q[1] < dis.shape[1] and
                                   dis[q] >= 0 and q not in holes0]
                            if adj:
                                agent.go_to(*min(adj, key=lambda q: dis[q]))
                                return False
                        if ok[wk]:
                            if getattr(self, '_blocker_wait_logged', None) != wk:
                                self._blocker_wait_logged = wk
                                agent.log(f'SOKO waiting for the monster(s) at {wait_blk} to move (board solvable without)')
                            agent.search()
                            return False
                excl_sq = [q for q in excl_sq if q not in blockers and q not in B0 and q not in holes0]
                if excl_sq:
                    # (2026-09-30) dev49: 5 of 7 'no solution' drops had seen official floor our walk mask excludes
                    # (walls for the plan since dev39). Before dropping the level, solve with it as floor -- the '_'
                    # travel executor lets NetHack decide whether those squares are reachable
                    free = floor.copy()
                    for q in excl_sq:
                        free[q] = True
                    plan = soko_recover.solve(free, lv.objects, doors, utils.isin(lv.objects, G.DOOR_CLOSED), B0, holes0,
                                              P0, cells(G.STAIR_UP), cells(G.STAIR_DOWN), lv.key(),
                                              jf_config.SOKO_RECOVER_SECONDS, agent.log)
                    what = [(q, int(agent.glyphs[q]), int(lv.objects[q])) for q in excl_sq]
                    agent.log(f'SOKO EXCL_FALLBACK {"solved" if plan else "still no plan"} with the excluded official '
                              f'floor as floor: (square, glyph, object) {what}')
                    if plan:
                        tried.add(rkey)
                        if (B0, holes0) not in plan:
                            agent.log('SOKO RECOVER rejected: fallback plan has no first push for the current board')
                            return None
                        self.__dict__.setdefault('_endgame_plan', {})[(lv.key(), False)] = plan
                        return False
                if wait_blk and excl_sq:
                    wk = (lv.key(), B0, holes0)
                    w0 = self.__dict__.setdefault('_blocker_wait', {}).setdefault(wk, agent.blstats.time)
                    if agent.blstats.time - w0 < 300:
                        uok = self.__dict__.setdefault('_blocker_union_ok', {})
                        if wk not in uok:
                            free = floor.copy()
                            for q in wait_blk:
                                free[q] = True
                            for q in excl_sq:
                                free[q] = True
                            uok[wk] = bool(soko_recover.solve(
                                free, lv.objects, doors, utils.isin(lv.objects, G.DOOR_CLOSED), B0, holes0, P0,
                                cells(G.STAIR_UP), cells(G.STAIR_DOWN), lv.key(), jf_config.SOKO_RECOVER_SECONDS,
                                agent.log))
                            agent.log(f'SOKO_DROP_CLEANUP wait_blk+excl_sq union {"solvable" if uok[wk] else "unsolvable"} '
                                      f'(wait={wait_blk}, excl={len(excl_sq)})')
                        if uok[wk]:
                            eyes = [q for q in wait_blk if agent._is_floating_eye_at(*q)]
                            if eyes and not agent._mobile_hostile_adjacent():
                                ey, ex = eyes[0]
                                if utils.adjacent((agent.blstats.y, agent.blstats.x), (ey, ex)):
                                    if not agent._feye_safe_attack(ey, ex, allow_soko_junk=True):
                                        agent.search()
                                    return False
                                dis = agent.bfs()
                                adj = [(ey + dy, ex + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
                                adj = [q for q in adj if 0 <= q[0] < dis.shape[0] and 0 <= q[1] < dis.shape[1] and
                                       dis[q] >= 0 and q not in holes0]
                                if adj:
                                    agent.go_to(*min(adj, key=lambda q: dis[q]))
                                    return False
                            agent.search()
                            return False
                tried.add(rkey)
        R0 = reach(P0, B0, holes0)
        import heapq, time as _time

        # (2026-09-29) SOKO_FULL_SOLVE: plan for ALL holes (not a greedy 'fill one', which could leave the rest unsolvable),
        # A* weighted toward the holes, with dead squares (no path to any hole, found by pulling boulders back from the
        # holes) and 2x2 freeze deadlocks pruned -- a boulder may only die while enough others remain for the holes
        live = set(holes0)
        todo = list(holes0)
        while todo:
            by, bx = todo.pop()
            for dy, dx in D:
                pb, pl = (by - dy, bx - dx), (by - 2 * dy, bx - 2 * dx)   # boulder came from pb, pushed from pl
                if pb in live or not all(0 <= c[0] < H and 0 <= c[1] < W and floor[c] for c in (pb, pl)):
                    continue
                live.add(pb)
                todo.append(pb)
        wallish = lambda c, B: not (0 <= c[0] < H and 0 <= c[1] < W) or not floor[c] or c in B

        def frozen(t, B):
            y, x = t
            for oy in (-1, 0):
                for ox in (-1, 0):
                    blk = [(y + oy, x + ox), (y + oy + 1, x + ox), (y + oy, x + ox + 1), (y + oy + 1, x + ox + 1)]
                    if all(wallish(c, B) for c in blk):
                        return True
            return False

        def deadcount(B):
            return sum(1 for b in B if b not in live)

        def h(B, Hs):
            if not Hs:
                return 0
            return sum(min(abs(by - hy) + abs(bx - hx) for (by, bx) in B) for (hy, hx) in Hs) if B else 999

        def search(full, cap, seconds):
            prev = {(B0, holes0, min(R0)): None}
            t_end = _time.time() + (max(seconds, 60))   # DET_SOKO: the state cap binds
            ctr = 0
            q = [(h(B0, holes0), ctr, B0, holes0, P0, 0)]
            while q and len(prev) < cap and _time.time() < t_end:
                _, _, B, Hs, P, depth = heapq.heappop(q)
                if exit_to is not None:
                    Rg = reach(P, B, Hs)
                    if Rg & exit_to:
                        return (B, Hs, min(Rg)), prev
                elif (not Hs) if full else (len(Hs) < len(holes0)):
                    return (B, Hs, min(reach(P, B, Hs))), prev
                if depth >= (200 if full else 25):
                    continue
                R = reach(P, B, Hs)
                for (by, bx) in B:
                    for dy, dx in D:
                        pp, t = (by - dy, bx - dx), (by + dy, bx + dx)
                        if pp not in R or not (0 <= t[0] < H and 0 <= t[1] < W) or not floor[t] or t in B or t in stairs:
                            continue
                        B2 = B - {(by, bx)}
                        H2 = Hs
                        if t in Hs:
                            H2 = Hs - {t}      # the boulder plugs the hole and is gone
                        else:
                            B2 = B2 | {t}
                            if exit_to is None and (t not in live or frozen(t, B2)):
                                # a boulder that can never reach a hole again: only while others remain for the holes
                                if len(B2) - deadcount(B2) - (1 if t in live else 0) < len(H2):
                                    continue
                        key = (B2, H2, min(reach((by, bx), B2, H2)))
                        if key not in prev:
                            prev[key] = ((B, Hs, min(R)), (pp, (dy, dx)))
                            ctr += 1
                            heapq.heappush(q, (depth + 1 + 2 * h(B2, H2), ctr, B2, H2, (by, bx), depth + 1))
            return None, prev


        goal, prev = None, {}
        if exit_to is None and not recover_tried and len(B0) - deadcount(B0) >= len(holes0):
            goal, prev = search(True, jf_config.SOKO_SEARCH_STATES, jf_config.SOKO_SEARCH_SECONDS)
            if goal is not None and getattr(self, '_full_plan_logged', None) != (lv.key(), len(B0)):
                self._full_plan_logged = (lv.key(), len(B0))
                agent.log(f'SOKO SOLVER full plan found: {len(B0)} boulders, {len(holes0)} holes, {len(prev)} states')
        if goal is None:
            goal, prev = search(False, jf_config.SOKO_SEARCH_STATES // 3, jf_config.SOKO_SEARCH_SECONDS / 3)
        if goal is None and exit_to is not None:
            if lv.key() == (Level.SOKOBAN, 1) and getattr(lv, '_soko_41_earth_exit_mode', None):
                r_exit = self._soko_41_exit_after_earth(exit_to)
                if r_exit is not None:
                    return r_exit
            self._exit_fail.add(fail_key)
            if getattr(self, '_exit_logged', None) != (lv.key(), len(B0)):
                self._exit_logged = (lv.key(), len(B0))
                agent.log(f'SOKO EXIT no push sequence reaches the stairs {sorted(exit_to)} ({len(B0)} boulders, '
                          f'{len(prev)} states)')
            return None
        if goal is None:
            if exit_to is None and self._soko_earth_work(allow_start=True):
                return True
            agent.log(f'SOKO ENDGAME no push sequence fills a hole ({len(B0)} boulders, {len(holes0)} holes, {len(prev)} states)')
            return None
        seq = []
        k = goal
        push_states = []
        while prev.get(k) is not None:
            pk, push = prev[k]
            push_states.append(((pk[0], pk[1]), push))
            k = pk
            seq.append(push)
        seq.reverse()
        push_states.reverse()
        from ..soko_recover import PushSequence
        self.__dict__.setdefault('_endgame_plan', {})[(lv.key(), exit_to is not None)] = PushSequence(push_states)
        if not seq:
            return None
        (py, px), (dy, dx) = seq[0]
        if exit_to is not None:
            if getattr(self, '_exit_logged', None) != (lv.key(), len(B0), 'go'):
                self._exit_logged = (lv.key(), len(B0), 'go')
                agent.log(f'SOKO EXIT sealed in: {len(seq)} pushes open the way to the stairs')
        elif getattr(self, '_endgame_logged', None) != (lv.key(), len(holes0), len(B0)):
            self._endgame_logged = (lv.key(), len(holes0), len(B0))
            agent.log(f'SOKO ENDGAME off BotHack\'s table: {len(B0)} boulders, {len(holes0)} holes -> {len(seq)} pushes to fill one')
        try:
            if (agent.blstats.y, agent.blstats.x) != (py, px):
                agent.go_to(py, px)
                return False
            with agent.atom_operation():
                agent.direction(agent.calc_direction(py, px, py + dy, px + dx))
            msg = agent.message or ''
            if 'monster behind the boulder' in msg or 'but in vain' in msg:
                # (bug fix 2026-09-29) a refused push takes no game time: b22_0 s47356 pushed N ~90000 times per 500
                # turns. Search (a turn: the monster may move off), and after 30 refusals give this position up
                # (it counts as searched, so the next call returns None and the level logic moves on).
                k = (lv.key(), py, px, dy, dx, len(B0))
                n = self.__dict__.setdefault('_endgame_refused', {}).get(k, 0) + 1
                self._endgame_refused[k] = n
                if n >= 30:
                    self.__dict__.setdefault('_endgame_giveup', set()).add(fail_key)
                    agent.log(f'SOKO ENDGAME push {(py, px)}+{(dy, dx)} refused {n} times: giving up this position')
                agent.search()
                return False
            self._soko_last_push_t = agent.blstats.time
        except (AgentPanic, AssertionError):
            agent.search()
        return False


    def _soko_prize_owner_step(self):
        """Shared solved-top entry; never keep the inner push loop running."""
        from ..prize_approach import PrizeApproach
        owner = self.__dict__.get('_prize_approach_owner')
        if owner is None:
            owner = self._prize_approach_owner = PrizeApproach(self)
        status = owner.advance()
        self.agent.log(f'SOKO PRIZE owner {status} target={owner.target}')
        return status


    def _soko_bothack_step(self, *, allow_prize_owner=True):
        """(ours) JF_SOKO_BOTHACK: one action of BotHack's Sokoban solver. Its solutions are keyed by the number of
        boulders left: a list of straight player walks (src -> dest) that each push one boulder ahead. A walk is
        done when a boulder stands just past its dest, or when both its ends were pushed through, in order, after
        the last hole was plugged. A monster ('I' or seen) just past the boulder: search. True: solved; False:
        acted; True also returns control when preparation is suspended; None: level not recognised."""
        from ..bothack_soko_data import DATA
        agent = self.agent
        lv = agent.current_level()
        if self._soko_earth_work():
            return True
        if getattr(self, '_soko_xfloor_ammo', None) is not None:
            return True
        preparation = self._soko_resource_owner()
        if preparation is not None and preparation.advance():
            # False keeps solve_sokoban_strategy's inner loop running. A
            # suspended owner issued no input: return to outer arbitration
            # rather than consuming its entire tick budget in one world turn.
            return bool(preparation.job and preparation.job.get('suspended_reason'))
        # Keep the preceding native push receipt before a zero-turn UI view
        # replaces agent.message. Later push execution uses its own new receipt.
        prior_push_message = agent.message or ''
        agent._soko_terrain_refresh(lv, push_boundary=True)
        if not self._soko_puzzle_open(lv):
            # BotHack do-soko: on the top level walk onto each of the prize squares (the item is on one of them)
            prize = {'soko-4a': [(42, 15), (42, 17), (42, 19)], 'soko-4b': [(42, 14), (42, 16), (42, 18)]}.get(
                self.__dict__.get('_bh_tags', {}).get(lv.key()))
            if lv.key() == (Level.SOKOBAN, 1) and not prize:
                self._soko_bh_done = True
            if prize:
                walked = self.__dict__.setdefault('_bh_prize_walked', set())
                here = (agent.blstats.x, agent.blstats.y + 1)
                if here in prize:
                    try:
                        agent.inventory.get_items_below_me()
                    except (AgentPanic, AssertionError):
                        pass
                    if self._soko_prize_below(lv):
                        return False
                    walked.add(here)
                left = [q for q in prize if q not in walked]
                if left:
                    tries = self.__dict__.setdefault('_bh_prize_tries', {})
                    bfs = agent.bfs()
                    reachable = [q for q in left if bfs[q[1] - 1, q[0]] != -1]
                    target = min(reachable, key=lambda q: int(bfs[q[1] - 1, q[0]])) if reachable else left[0]
                    tries[target] = tries.get(target, 0) + 1
                    px, py = target
                    if bfs[py - 1, px] != -1:
                        agent.log(f'SOKO BOTHACK prize square {target}') if tries[target] == 1 else None
                        try:
                            agent.go_to(py - 1, px)
                        except (AgentPanic, AssertionError):
                            agent.search()
                    else:
                        # (2026-10-10, docs/soko_zoo.md #2) SOKO_ZOO_READY: open the zoo only rested (>= 95% HP) and with
                        # the HP prayer available -- 9 of 11 zoo deaths had only prayer left and died ~30 turns later
                        bl_ = agent.blstats
                        if not agent.get_visible_monsters() and (bl_.hitpoints < 0.95 * bl_.max_hitpoints or not agent.is_safe_to_pray(1000)) and bl_.hunger_state < Hunger.WEAK and self.__dict__.setdefault('_zoo_wait', 0) < 1500:
                            self._zoo_wait += 20
                            if self._zoo_wait == 20:
                                agent.log(f'SOKO ZOO waiting to open: hp {bl_.hitpoints}/{bl_.max_hitpoints}, '
                                          f'prayer safe {agent.is_safe_to_pray(1000)}')
                            agent.search(20)
                        else:
                            if (lv.key() == (Level.SOKOBAN, 1) and tries[target] >= 80 and bl_.hitpoints >= max(40, int(0.6 * bl_.max_hitpoints))):
                                # A passive sessile jelly/mold/pudding on the 1-wide east corridor (x=50)
                                # seals off all prize closets while SESSILE_MEMORY hides it from BFS forever
                                # (975200126: spotted jelly). Walk adjacent and arm PASSIVE_BLOCKER (never floating eye/gas spore).
                                safe_passives = frozenset((
                                    'spotted jelly', 'ochre jelly', 'blue jelly', 'brown pudding',
                                    'acid blob', 'yellow mold', 'green mold', 'red mold',
                                    'brown mold', 'lichen', 'shrieker',
                                ))
                                def _in_41_prize_zone(ry_, rx_):
                                    return 42 <= rx_ <= 50 and 4 <= ry_ <= 19
                                    return (rx_ == 50 and 4 <= ry_ <= 19) or (ry_, rx_) in ((15, 49), (16, 49))
                                corr_blk = None
                                for m_ in agent.get_visible_monsters():
                                    my_, mx_ = int(m_[1]), int(m_[2])
                                    if _in_41_prize_zone(my_, mx_) \
                                            and getattr(m_[3], 'mname', '') in safe_passives:
                                        corr_blk = (my_, mx_, m_[3].mname)
                                        break
                                if corr_blk is None and getattr(lv, 'sessile', None):
                                    for (sy_, sx_) in list(lv.sessile.keys()):
                                        if _in_41_prize_zone(sy_, sx_):
                                            g_ = int(agent.glyphs[sy_, sx_])
                                            if MON.is_monster(g_) and MON.permonst(g_).mname not in safe_passives:
                                                continue
                                            # Only clear remembered sessile if adjacent tile is reachable so we can inspect/engage
                                            adj_r = [(int(bfs[ay_, ax_]), ay_, ax_)
                                                     for ay_, ax_ in ((sy_ - 1, sx_), (sy_ + 1, sx_), (sy_, sx_ - 1), (sy_, sx_ + 1))
                                                     if 0 <= ay_ < bfs.shape[0] and 0 <= ax_ < bfs.shape[1] and bfs[ay_, ax_] >= 0]
                                            if adj_r:
                                                corr_blk = (int(sy_), int(sx_), 'remembered sessile')
                                                break
                                if corr_blk is not None:
                                    by_, bx_, bname_ = corr_blk
                                    here_yx = (int(bl_.y), int(bl_.x))
                                    if utils.adjacent(here_yx, (by_, bx_)):
                                        g_ = int(agent.glyphs[by_, bx_])
                                        if MON.is_monster(g_) and MON.permonst(g_).mname in safe_passives:
                                            lv.sessile.pop((by_, bx_), None)
                                            lv.forbidden_until[by_, bx_] = 0
                                            agent._attack_blocker = (*lv.key(), by_, bx_, bl_.time)
                                            agent.log(f'SOKO_41_PRIZE_AND_RESCUE_V1 arming PASSIVE_BLOCKER on {MON.permonst(g_).mname} at {(by_, bx_)}')
                                            return False
                                        elif not MON.is_monster(g_):
                                            lv.sessile.pop((by_, bx_), None)
                                            lv.forbidden_until[by_, bx_] = 0
                                            agent.search()
                                            return False
                                    else:
                                        adj_r = sorted((int(bfs[ay_, ax_]), ay_, ax_)
                                                       for ay_, ax_ in ((by_ - 1, bx_), (by_ + 1, bx_), (by_, bx_ - 1), (by_, bx_ + 1))
                                                       if 0 <= ay_ < bfs.shape[0] and 0 <= ax_ < bfs.shape[1] and bfs[ay_, ax_] >= 0)
                                        if adj_r:
                                            _, ay_, ax_ = adj_r[0]
                                            agent.log(f'SOKO_41_PRIZE_AND_RESCUE_V1 approaching corridor {bname_} at {(by_, bx_)} via {(ay_, ax_)}')
                                            try:
                                                agent.go_to(ay_, ax_)
                                            except (AgentPanic, AssertionError):
                                                agent.search()
                                            return False
                            if (lv.key() == (Level.SOKOBAN, 1) and tries[target] >= 80):
                                min_b = self._soko_bt_min_boulders()
                                if min_b is not None and min_b >= 1:
                                    h_, w_ = bfs.shape
                                    unreachable_door_adj = set()
                                    frontier_door_reachable = False
                                    for dy_, dx_ in zip(*utils.isin(lv.objects, G.DOOR_CLOSED).nonzero()):
                                        neighs = [(int(sy_), int(sx_))
                                                  for sy_, sx_ in ((dy_ - 1, dx_), (dy_ + 1, dx_), (dy_, dx_ - 1), (dy_, dx_ + 1))
                                                  if 0 <= sy_ < h_ and 0 <= sx_ < w_
                                                  and lv.objects[sy_, sx_] not in G.WALL
                                                  and lv.objects[sy_, sx_] not in G.BARS]
                                        has_reach = any(bfs[q] >= 0 for q in neighs)
                                        has_unreach = any(bfs[q] == -1 for q in neighs)
                                        if has_reach and has_unreach:
                                            frontier_door_reachable = True
                                        elif not has_reach:
                                            unreachable_door_adj.update(neighs)
                                    if not frontier_door_reachable:
                                        exit_targets = {(int(r) - 1, int(c)) for (c, r) in left} | unreachable_door_adj
                                        r_ex = self._soko_endgame_push(exit_to=exit_targets)
                                        if r_ex is not None:
                                            return r_ex
                                        if (lv.key() not in self.__dict__.get('_bt_failed', set()) and self.__dict__.get('_bh_tags', {}).get(lv.key()) in self._BT_PRIZE and self._bt_pick() is not None):
                                            self._soko_breakthrough = lv.key()
                                            self._bt_start = agent.blstats.time
                                            self._bt_breaks = 0
                                            self._bt_tries = 0
                                            agent.log('SOKO_H2H_BUGFIX_V1 launching breakthrough on boulder-blocked solved 4:1')
                                            return False
                            agent.exploration.explore1(None).run()   # the zoo's doors: exploring opens them
                    return False
                if (not getattr(agent, '_soko_prize_logged', False) and self._soko_prize_floor_sweep(lv)):
                    return False
                if (lv.key() == (Level.SOKOBAN, 1) and not getattr(agent, '_soko_prize_logged', False)):
                    sw = int(self.__dict__.get('_soko_41_missing_prize_steps', 0))
                    sw_cap = 500
                    if sw < sw_cap and not self._soko_over_budget():
                        self.__dict__['_soko_41_missing_prize_steps'] = sw + 1
                        if (agent.blstats.hitpoints * 2 >= agent.blstats.max_hitpoints and agent.blstats.hunger_state < Hunger.WEAK):
                            # A zoo monster may have picked up the Sokoban prize (invent.c:854-857):
                            # hunt visible reachable hostiles on 4:1 before giving up.
                            bfs_m = agent.bfs()
                            hmons = []
                            for m_ in agent.get_visible_monsters():
                                my_, mx_ = int(m_[1]), int(m_[2])
                                if agent.monster_tracker.peaceful_monster_mask[my_, mx_]:
                                    continue
                                if getattr(m_[3], 'mname', '') in ('floating eye', 'gas spore', 'acid blob'):
                                    continue
                                for dy_, dx_ in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                    ay_, ax_ = my_ + dy_, mx_ + dx_
                                    if (0 <= ay_ < bfs_m.shape[0] and 0 <= ax_ < bfs_m.shape[1]
                                            and int(bfs_m[ay_, ax_]) >= 0):
                                        hmons.append((int(bfs_m[ay_, ax_]), ay_, ax_))
                                        break
                            if hmons:
                                hmons.sort()
                                try:
                                    agent.go_to(hmons[0][1], hmons[0][2])
                                except (AgentPanic, AssertionError):
                                    agent.search()
                                return False
                        agent.exploration.explore1(None).run()
                        return False
                self._soko_bh_done = True
                agent.log('SOKO BOTHACK top level solved and prize squares walked')
            return True
        tag = self._bh_tag()
        if tag is None:
            return None
        if lv.key() in self.__dict__.get('_soko_recover_mode', ()):
            # solver mode (a pinned monster made the table's push impossible): the whole-board plan only
            r = self._soko_endgame_push()
            if r is not None:
                return r
            self._soko_recover_mode.discard(lv.key())
            agent.log('SOKO solver mode: no plan any more, back to the table')
        key = lv.key()
        t = agent.blstats.time
        if self._BH_PLUG.search(prior_push_message):
            self.__dict__.setdefault('_bh_last_fill', {})[key] = t + 0.5   # BotHack: (inc turn*), after the plugging push
        lf = self.__dict__.setdefault('_bh_last_fill', {}).get(key, 0)
        pushed = self.__dict__.setdefault('_bh_pushed', {}).setdefault(key, {})
        # confirm last call's push from where we stand now (right after the move the observation can still be
        # mid-message; unrecorded pushes left walks looking undone once their boulder moved on: s10013 soko-2b)
        pend = self.__dict__.pop('_bh_pending', None)
        bmap = self.soko_boulders()
        raw = lambda x, y: 0 <= y - 1 < bmap.shape[0] and 0 <= x < bmap.shape[1] and bool(bmap[y - 1, x])
        holes_now = int(bmap.sum())   # glyph boulder count (the name is historical): drops when a hole is plugged
        landed = self.__dict__.setdefault('_bh_landed', {}).setdefault(key, set())
        moved = self.__dict__.setdefault('_bh_moved', {}).setdefault(key, set())
        # confirm last call's push from the boulders (the move can raise after the game already pushed -- 'items
        # below me changed' -- and other strategies may have moved us since): B is empty now and a boulder stands
        # past it, or a hole was just plugged
        if pend is not None and pend[0] == key:
            (pax, pay), (pbx, pby), pt, ph = pend[1], pend[2], pend[3], pend[4]
            ddx, ddy = pbx - pax, pby - pay
            if not raw(pbx, pby) and (raw(pbx + ddx, pby + ddy) or holes_now < ph):
                pushed[(pax, pay)] = pt
                pushed[(pbx, pby)] = pt
                moved.add((pbx, pby))
                landed.discard((pbx, pby))
                if raw(pbx + ddx, pby + ddy):
                    landed.add((pbx + ddx, pby + ddy))
        # a hole was plugged when the hole count drops (monotonic; the plug message is often shown during another
        # action and missed, and the boulder count also drops when a mimic posing as one is killed)
        # BotHack soko-mimic?: on the two top levels a boulder glyph that is neither a starting boulder (not pushed
        # away) nor one we landed is a mimic -- not counted, and killed first
        glyph_b = {(int(x), int(y) + 1) for y, x in zip(*bmap.nonzero())}
        init = DATA.get('initial_boulders', {}).get(tag)
        from ..soko_push_memory import real_boulders
        real_b = real_boulders(glyph_b, init, moved, landed)
        suspects = glyph_b - real_b
        hits = self.__dict__.setdefault('_bh_mimic_hits', {}).setdefault(key, {})
        for q in [q for q in suspects if hits.get(q, 0) >= 3]:
            landed.add(q)          # attacked 3 times and still a boulder: it is one (a push we did not track)
            real_b.add(q)
            suspects.discard(q)
        boulder = lambda x, y: (x, y) in real_b
        # A certified immovable spare can supply ammunition. Its removal must
        # not advance BotHack's scripted stage; it is absent from real_b and
        # every physical/recovery board, only retained in the table index.
        retired_offset = (preparation.stage_count_offset(key, {(y - 1, x) for x, y in real_b})
                          if preparation is not None else 0)
        n = len(real_b) + retired_offset
        cur_b = frozenset(real_b)
        prev_b = self.__dict__.setdefault('_bh_prev_b', {}).get(key)
        if os.environ.get("JF_BH_DEBUG") == "1" and prev_b is not None and cur_b != prev_b and \
                not getattr(self, '_bh_just_pushed', False):
            agent.log(f'BHOFFPLAN boulders changed outside the solver: gone {sorted(prev_b - cur_b)} '
                      f'new {sorted(cur_b - prev_b)} me=(y{agent.blstats.y},x{agent.blstats.x}) '
                      f'msg={(agent.message or "")[:60]!r}')
        self._bh_prev_b[key] = cur_b
        self._bh_just_pushed = False
        # ... and when the count of real boulders drops (mimics are not counted, so killing one changes nothing)
        prev_n = self.__dict__.setdefault('_bh_prev_n', {}).get(key)
        if prev_n is not None and n < prev_n:
            self._bh_last_fill[key] = t + 0.5
            lf = t + 0.5
        self._bh_prev_n[key] = n
        if suspects:
            dis = agent.bfs()
            for mx, my in sorted(suspects):
                spots = [(ny, nx) for ny, nx in agent.neighbors(my - 1, mx, shuffle=False) if dis[ny, nx] != -1]
                if not spots:
                    continue
                sy, sx = min(spots, key=lambda q: dis[q])
                agent.log(f'SOKO BOTHACK {tag}: probing suspected mimic boulder at {(mx, my)}')
                self._soko_probe_boulder(key, (mx, my), (sy, sx))
                return False
        if tag == 'soko-4a' and boulder(30, 15):
            n += 100   # BotHack: the one layout whose paths cross
        sol = DATA['solutions'][tag].get(str(n), DATA['solutions'][tag].get(n))
        if sol is None and suspects:
            # the count fell out of BotHack's table: a 'mimic' is really a boulder whose push we did not track
            # (soko32: 'soko-4b: no solution for 2 boulders' x3) -- count the suspects as boulders
            for q in list(suspects):
                landed.add(q)
                real_b.add(q)
            suspects = set()
            n = len(real_b) + retired_offset + (100 if tag == 'soko-4a' and boulder(30, 15) else 0)
            sol = DATA['solutions'][tag].get(str(n), DATA['solutions'][tag].get(n))
            agent.log(f'SOKO BOTHACK {tag}: count off the table, suspects taken as boulders -> n={n}')
        if sol is not None and self.__dict__.get('_bh_offtable', {}).get(key) == n:
            sol = None       # this table entry looped (see below): search instead
        if sol is None:
            r = self._soko_endgame_push()
            if r is not None:
                return r
        if sol is None:
            self._soko_drop(f'BotHack {tag}: no solution for {n} boulders')

        def in_order(a, b):   # (fnil <= 0 -1 -2) last-fill a.pushed b.pushed
            return lf <= pushed.get(a, -1) <= pushed.get(b, -2)

        sgn = lambda v: (v > 0) - (v < 0)
        for (sx, sy), (dx_, dy_) in zip(sol[0::2], sol[1::2]):
            ux, uy = sgn(dx_ - sx), sgn(dy_ - sy)
            if boulder(dx_ + ux, dy_ + uy) or in_order((sx, sy), (dx_, dy_)):
                continue   # this walk is done
            walk = [(sx + ux * k, sy + uy * k) for k in range(max(abs(dx_ - sx), abs(dy_ - sy)) + 1)]
            pair = next(((a, b) for a, b in zip(walk, walk[1:]) if boulder(*b) or not in_order(a, b)), None)
            if pair is None:
                continue
            (ax, ay), (bx, by) = pair
            if not any(boulder(*w) for w in walk[1:]):
                # (2026-09-30, David: 'force a refresh of the bot's understanding of the map') the table's next walk has
                # no boulder anywhere on it in what we see: the table is out of sync with the board. Go to the exact
                # search on the current board now, not after 40 walks back and forth (dbg134 s10287: 76 of them)
                self.__dict__.setdefault('_bh_offtable', {})[key] = n
                agent.log(f'SOKO BOTHACK {tag}: no boulder on the walk {(sx, sy)}->{(dx_, dy_)} at n={n}: table out '
                          f'of sync with the board, searching')
                rows = [bytes(r).decode(errors='replace').replace('\0', ' ') for r in agent.last_observation['tty_chars']]
                agent.log('RESYNC board\n' + '\n'.join(f'{y:2d} {rows[y][20:60]}' for y in range(2, 22)))
                return False
            me = (agent.blstats.x, agent.blstats.y + 1)
            rep = self.__dict__.setdefault('_bh_rep', {})
            rep[(key, n, pair)] = rep.get((key, n, pair), 0) + 1
            back = self.__dict__.setdefault('_bh_back', {})
            if me != (ax, ay):
                back[(key, n, pair)] = back.get((key, n, pair), 0) + 1
            # (2026-09-30) not on a board too big for the exact search (dev160: 5 top levels with 13-21 boulders went
            # off the table here, the 55 s search timed out and the level was dropped) -- stay on the table and let its
            # wait / throw / dig handling deal with the blocker
            big = n > jf_config.SOKO_OFFTABLE_MAX_BOULDERS
            if big and back.get((key, n, pair), 0) == 41:
                agent.log(f'SOKO BOTHACK {tag}: walked back 41x at n={n}: staying on the table (board too big to search)')
            if back.get((key, n, pair), 0) > 40 and not big:
                # (ours) dgb: 9/216 games walked one pair back and forth 300+ times per 500 turns (a boulder the
                # table expects is gone -- dug by a dwarf, or never tracked): the table can't be finished from
                # here, so the exact search (JF_SOKO_ENDGAME) takes over at this boulder count
                self.__dict__.setdefault('_bh_offtable', {})[key] = n
                agent.log(f'SOKO BOTHACK {tag}: walked back to {(ax, ay)} for the push to {(bx, by)} '
                          f'{back[(key, n, pair)]}x at n={n}: off the table, searching')
                back[(key, n, pair)] = 0
                return False
            if os.environ.get("JF_BH_DEBUG") == "1" and rep[(key, n, pair)] == 6:
                rows = [bytes(r).decode(errors='replace').replace('\0', ' ') for r in agent.last_observation['tty_chars']]
                agent.log('BHDUMP\n' + '\n'.join(f'{y:2d} {rows[y][24:56]}' for y in range(3, 21)))
            if os.environ.get("JF_BH_DEBUG") == "1":
                agent.log(f'BHDBG n={n} walk {(sx, sy)}->{(dx_, dy_)} pair {(ax, ay)}->{(bx, by)} me={me} '
                          f'reach={agent.bfs()[ay - 1, ax] != -1} boulder_b={boulder(bx, by)} lf={lf} '
                          f'pa={pushed.get((ax, ay))} pb={pushed.get((bx, by))} ps={pushed.get((sx, sy))} '
                          f'pd={pushed.get((dx_, dy_))} past={boulder(dx_ + ux, dy_ + uy)}')
            sf = getattr(self, '_bh_side_fight', None)
            if sf is not None and sf[0] == key:
                # (2026-09-30) B20: a side fight in progress owns the position until the pinned monster is gone --
                # the walk back to the push square below undid every approach (dev66-68 s10308: ~650 steps between
                # (11,32) and (12,33), not one blow, solvable soko3-2 dropped)
                _, (qy, qx), (my, mx), t0 = sf
                if agent._is_floating_eye_at(my, mx):
                    agent.log(f'SOKO BOTHACK {tag}: aborting melee side fight on floating eye at {(my, mx)}')
                    self._bh_side_fight = None
                    sf = None
                if sf is not None:
                    tg = agent.glyphs[my, mx]
                    seen_mon = MON.is_monster(tg)
                    if seen_mon:
                        self._bh_side_revealed = sf
                    present = seen_mon
                    killed = getattr(agent, '_last_kill_t', -10 ** 9) >= t0 or getattr(self, '_bh_side_killed', None) == sf
                    if killed:
                        self._bh_side_killed = sf
                    if not seen_mon and not killed and nh.glyph_is_object(int(tg)) and tg not in G.BOULDER and \
                            getattr(self, '_bh_side_revealed', None) != sf:
                        present = True
                    elif not seen_mon and (tg in G.INVISIBLE_MON or nh.glyph_is_object(int(tg))):
                        lk = getattr(self, '_bh_side_look', (None, -99, ''))
                        if lk[0] != sf or agent.blstats.time - lk[1] >= 5:
                            txt = agent.farlook(my, mx)
                            lk = (sf, agent.blstats.time, txt)
                            self._bh_side_look = lk
                        txt = lk[2].lower()
                        present = ('mimic' in txt and 'corpse' not in txt or
                                   ('remembered' in txt and agent.blstats.time - t0 < 10)) and not killed
                    if present and agent.blstats.time - t0 < 80:
                        try:
                            if (agent.blstats.y, agent.blstats.x) != (qy, qx):
                                agent.go_to(qy, qx)
                            else:
                                with agent.atom_operation():
                                    agent.step(A.Command.FIGHT)
                                    agent.direction(agent.calc_direction(qy, qx, my, mx))
                        except (AgentPanic, AssertionError):
                            agent.search()
                        return False
                    agent.log(f'SOKO BOTHACK {tag}: side fight at {(my, mx)} over '
                              f'({"gone" if not present else "80 turns"})')
                    self._bh_side_fight = None
            if me != (ax, ay):
                uk = (key, n, (ax, ay), (bx, by))
                bh_un = self.__dict__.setdefault('_bh_unreach', {})
                if agent.bfs()[ay - 1, ax] == -1:
                    u0 = bh_un.setdefault(uk, t)
                    if self._soko_clear_blocker((ay - 1, ax)):
                        return False
                    if t - u0 >= 80 and self._soko_clear_path_blocker((ay - 1, ax)):
                        return False
                    if t - u0 >= 40:
                        if self._soko_clear_blocker((ay - 1, ax), allow_pudding=True):
                            return False
                    unreach_lim = 450 if big else 300
                    if t - u0 >= unreach_lim:
                        bh_un.pop(uk, None)
                        self.__dict__.setdefault('_bh_offtable', {})[key] = n
                        agent.log(f'SOKO BOTHACK {tag}: stance {(ay - 1, ax)} unreachable for '
                                  f'{t - u0}t (big={big}, n={n}): off the table, searching')
                        return False
                    agent.search()
                    return False
                bh_un.pop(uk, None)
                try:
                    agent.go_to(ay - 1, ax)
                except (AgentPanic, AssertionError):
                    agent.search()
                self._bh_fail = 0
                return False
            gy, gx = by + uy - 1, bx + ux   # just past the boulder
            g = agent.glyphs[gy, gx] if 0 <= gy < agent.glyphs.shape[0] and 0 <= gx < agent.glyphs.shape[1] else None
            if g is not None and (g in G.INVISIBLE_MON or MON.is_monster(g)) and getattr(self, '_bh_last_move', False):
                self._bh_last_move = False
                agent.search()   # BotHack: 'soko blocked by monster'
                return False
            had = boulder(bx, by)
            self._bh_last_move = True
            self._bh_just_pushed = True
            if had:
                self._bh_pending = (key, (ax, ay), (bx, by), t, holes_now)   # before the move: it may raise
            t_push = agent.blstats.time
            try:
                with agent.atom_operation():
                    agent.direction(agent.calc_direction(ay - 1, ax, by - 1, bx))
            finally:
                if had and self._soko_back_out_squeeze((ay - 1, ax), (by - 1, bx)):
                    self.__dict__.pop('_bh_pending', None)
                    self._bh_just_pushed = False
                    self._bh_last_move = False
            if (agent.blstats.x, agent.blstats.y + 1) != (bx, by) and agent.blstats.time == t_push:
                # (bug fix 2026-09-30) a refused push takes no game time; retried every step it tripped the turn-inactivity
                # guard (dev131 s10281: 'You try to move the boulder, but in vain.' 11k steps in 50 turns, panic walks)
                agent.search()
            if (agent.blstats.x, agent.blstats.y + 1) == (bx, by):
                if self._BH_PLUG.search(agent.message or ''):
                    self._bh_last_fill[key] = agent.blstats.time + 0.5
                self._bh_fail = 0
            else:
                # blocked (usually 'You hear a monster behind the boulder'): BotHack just waits for it to move;
                # 40 tries (~20 turns) dropped 9 levels in soko29 -- wait up to 300 turns on the same push
                blk = self.__dict__.setdefault('_bh_block', {})
                since = blk.setdefault((key, n, (ax, ay), (bx, by)), t)
                # (2026-10-10) SOKO_RAY_PAST: an unseen monster ('I') stuck just past the boulder held three disc133
                # levels for 300 turns each (trace s10383: the 'I' moved ahead of the boulder push by push, then stuck).
                # Rays pass over boulders (zap.c buzz): zap a known attack ray down the line.
                gy_, gx_ = by + uy - 1, bx + ux
                if t - since > 50 and 0 <= gy_ < agent.glyphs.shape[0] and 0 <= gx_ < agent.glyphs.shape[1] and agent.glyphs[gy_, gx_] in G.INVISIBLE_MON and t - getattr(self, '_ray_past_t', -99) > 10:
                    ray = self._soko_pinned_ray()
                    if ray is not None:
                        self._ray_past_t = t
                        agent.log(f'SOKO ray past the boulder at {(by - 1, bx)}: zapping {ray.text!r} at the unseen monster')
                        try:
                            agent.zap(ray, agent.calc_direction(ay - 1, ax, by - 1, bx))
                        except (AgentPanic, AssertionError) as e:
                            agent.log(f'SOKO ray past failed: {e}')
                        return False
                thrown = self.__dict__.setdefault('_bh_thrown', {})
                tk = (key, (bx, by))
                if t - since > 3:
                    # (2026-09-29) the pinned monster just past the boulder can often be reached from the side: stand
                    # on a floor square next to it and force-fight ('F' + direction). hack.c domove(): the attack comes
                    # before the Sokoban diagonal-squeeze test, so a diagonal blow is fine. dev30: 4 of 5 blocked drops
                    # had 1-3 junk items to throw and nothing else.
                    my, mx = int(gy), int(gx)
                    sides = self.__dict__.setdefault('_bh_side', {})
                    if agent._is_floating_eye_at(my, mx):
                        # Never force-fight ('F') a floating eye: try ranged if adjacent, else fall through to throw/ray.
                        if (utils.adjacent((agent.blstats.y, agent.blstats.x), (my, mx))
                                and not agent._mobile_hostile_adjacent()
                                and agent._feye_safe_attack(my, mx)):
                            return False
                    elif sides.get(tk, 0) < 60:
                        dis = agent.bfs()
                        Hh, Ww = dis.shape
                        traps = utils.isin(lv.objects, G.TRAPS)
                        cands = sorted((int(dis[qy, qx]), qy, qx) for qy in (my - 1, my, my + 1) for qx in (mx - 1, mx, mx + 1)
                                       if (qy, qx) != (my, mx) and 0 <= qy < Hh and 0 <= qx < Ww and dis[qy, qx] >= 0 and
                                       not traps[qy, qx] and agent.glyphs[qy, qx] not in G.BOULDER)
                        if cands:
                            sides[tk] = sides.get(tk, 0) + 1
                            _, qy, qx = cands[0]
                            if sides[tk] == 1:
                                agent.log(f'SOKO BOTHACK {tag}: monster pinned at {(my, mx)}: attacking it from {(qy, qx)}')
                            if getattr(self, '_bh_side_fight', None) is None:
                                self._bh_side_fight = (key, (qy, qx), (my, mx), agent.blstats.time)
                            try:
                                if (agent.blstats.y, agent.blstats.x) != (qy, qx):
                                    agent.go_to(qy, qx)
                                else:
                                    with agent.atom_operation():
                                        agent.step(A.Command.FIGHT)
                                        agent.direction(agent.calc_direction(qy, qx, my, mx))
                            except (AgentPanic, AssertionError):
                                agent.search()
                            return False
                tcap = 40
                if t - since > 20 and thrown.get(tk, 0) < tcap:
                    # a monster trapped between the boulder and the holes never leaves (soko30: 300-turn waits did
                    # not help). zap.c bhit(): a thrown object is stopped only by terrain and closed doors, so it
                    # flies over the boulder into the monster -- never striking/force bolt (breaks the boulder)
                    # (bug fix 2026-09-29) fresh inventory first: a stale 'tin opener' (thrown already) crashed the
                    # throw twice and the loop fell through to 266 turns of waiting (probe replay of seed 10286)
                    agent.inventory.items.update(force=True)
                    ammo = agent.inventory.get_best_ranged_set()[1] if not agent.character.prop.polymorph else None
                    if ammo is None:
                        ammo = agent._feye_junk()   # spare weapons, rocks
                    if ammo is None:
                        # dothrow.c:1641-1796: GEM_CLASS (1d3 dmg) and EGG (1d3 dmg) actually hit and deal
                        # damage, whereas armor & mundane tools ALWAYS miss (tmiss(), 0 dmg).
                        ammo = next((i for i in agent.inventory.items if not i.equipped and i.objs and
                                     i.shop_status != Item.UNPAID and i.category == nh.GEM_CLASS and
                                     not any(o.name in ('luckstone', 'loadstone', 'touchstone') for o in i.objs) and
                                     i.unit_weight(with_content=False) <= 15), None)
                        if ammo is None and t - since > 250:
                            ammo = next((i for i in agent.inventory.items if not i.equipped and i.objs and
                                         i.shop_status != Item.UNPAID and i.category == nh.FOOD_CLASS and
                                         i.is_unambiguous() and i.object.name == 'egg'), None)
                    if ammo is None:
                        # (ours) JF_SOKO_JUNK (pf 216: 47 of 98 Sokoban games lost a level to a monster pinned behind
                        # a boulder -- makemon.c: made in Sokoban, it knows the holes and never leaves; most had
                        # nothing left to throw): dothrow.c -- any object can be thrown, a non-weapon hits for
                        # rnd(2). Spare armour and mundane tools only; never food, wands, scrolls, potions, rings,
                        # amulets, containers, unknown or magic tools.
                        junk_tools = ('skeleton key', 'lock pick', 'credit card', 'tin opener', 'leash', 'wax candle',
                                      'tallow candle', 'expensive camera', 'tinning kit', 'can of grease')
                        # (2026-09-29) unidentified candles are junk either way (wax or tallow), and a second unicorn
                        # horn is a d12 missile (objects.c: weight 20) -- seed 10286 carried 7 candles and 2 horns
                        # and waited 266 turns behind a cave spider hidden under a mimic corpse
                        horns = [i for i in agent.inventory.items if i.objs and i.is_unambiguous() and
                                 i.object.name == 'unicorn horn' and i.status != Item.CURSED]
                        ammo = next((i for i in agent.inventory.items if not i.equipped and i.objs and
                                     i.shop_status != Item.UNPAID and i.category == nh.TOOL_CLASS and
                                     all(o.name in ('wax candle', 'tallow candle') for o in i.objs)), None)
                        if ammo is None and len(horns) > 1:
                            ammo = next((i for i in horns if not i.equipped), None)
                        ammo = ammo or next((i for i in agent.inventory.items if not i.equipped and i.objs and
                                     i.shop_status != Item.UNPAID and i.is_unambiguous() and
                                     ((i.category == nh.ARMOR_CLASS and i.status != Item.CURSED and
                                       # (2026-09-30) never our own good gear: dev131 s10295 threw its +3 small shield
                                       'shield' not in i.text and not re.search(r'\+[1-9]', i.text)) or
                                      (i.category == nh.TOOL_CLASS and i.object.name in junk_tools)) and
                                     # dothrow.c: range = Str/2 - weight/40 (min 1): heavy armour lands on the
                                     # boulder's square, so only what flies 3+ squares
                                     i.unit_weight() <= 120), None)
                    peaceful = self._soko_peek(by - 1 + uy, bx + ux) if thrown.get(tk, 0) == 0 else None
                    if peaceful == 'white unicorn':
                        thrown[tk] = 99   # NetHack wiki: killing a coaligned unicorn is a big Luck penalty
                    if peaceful not in (None, 'nothing'):
                        try:
                            pm = MON.permonst(MON.from_name(peaceful))
                            gy2, gx2 = by - 1 + uy, bx + ux
                            if agent.monster_tracker.peaceful_monster_mask[gy2, gx2]:
                                thrown[tk] = 99   # peaceful: never throw at it
                        except Exception:
                            pass
                    # (ours) or a ray wand: zap.c dobuzz() is stopped only by terrain, so a ray passes the boulder
                    # and leaves it alone. Rays bounce back down the corridor: cold is safe for a Valkyrie (born
                    # cold resistant); fire/lightning/magic missile only at 60%+ HP; never death or sleep, and
                    # never striking/polymorph/teleportation/make invisible (they break/change/move the boulder)
                    zapped = self.__dict__.setdefault('_bh_zapped', {})
                    bl = agent.blstats
                    ok_names = ['cold'] + (['fire', 'lightning', 'magic missile']
                                           if bl.hitpoints >= 0.6 * bl.max_hitpoints else [])
                    def _ok_wand(i):
                        if not i.is_wand() or not i.objs or agent.inventory.is_known_empty(i) or \
                                i.comment == 'EMPT' or not all(o.name in ok_names for o in i.objs):
                            return False
                        return i.is_offensive_usable_wand() if len(i.objs) == 1 else \
                            not (i.uses and ':' in i.uses and i.uses.split(':')[1].isdigit() and
                                 int(i.uses.split(':')[1]) <= 0)
                    wand = next((i for i in agent.inventory.items if _ok_wand(i)), None)
                    if wand is None and ammo is None and thrown.get(tk, 0) < 99 and agent.can_engrave() and not agent.character.prop.blind:
                        # (ours) JF_SOKO_KILL2 (trace2: the no-ammo games carried 1-5 unidentified wands): engrave-
                        # test one here -- engrave.c identifies fire/lightning/digging and narrows cold ('ice
                        # cubes'), magic missile ('bullet holes'), sleep/death, striking. Never zapped blind.
                        from ..castle_power import _untested_wands
                        tested = self.__dict__.setdefault('_bh_etested', set())
                        cand = [w for w in _untested_wands(agent) if w.glyphs[0] not in tested]
                        if cand:
                            w = cand[0]
                            tested.add(w.glyphs[0])
                            im = agent.inventory.item_manager
                            try:
                                with agent.atom_operation():
                                    types = agent.inventory._engrave_single_wand(w)
                                if types is not None:
                                    im._glyph_to_possible_wand_types[w.glyphs[0]] = types
                                    im._already_engraved_glyphs.add(w.glyphs[0])
                                    im.possible_objects_from_glyph(w.glyphs[0])
                                agent.inventory.items.update(force=True)
                                agent.log(f'SOKO BOTHACK {tag}: monster behind the boulder: engrave-tested '
                                          f'{w.text!r}: {None if types is None else [o.name for o in types]}')
                            except (AgentPanic, AssertionError) as e:
                                agent.log(f'SOKO BOTHACK {tag}: engrave test of {w.text!r} failed: {e}')
                            return False
                    zcap = 12
                    if wand is None and (tk, 'wlog') not in zapped:
                        zapped[(tk, 'wlog')] = 1
                        agent.log(f'SOKO BOTHACK {tag}: no wand to zap over the boulder: ' + '; '.join(
                            f'{i.text} objs={[o.name for o in i.objs][:3]} ray={i.is_offensive_usable_wand()} '
                            f'empty={agent.inventory.is_known_empty(i)} c={i.comment!r}'
                            for i in agent.inventory.items if i.is_wand()) + f' ok={ok_names} thrown={thrown.get(tk, 0)}')
                    if wand is not None and zapped.get(tk, 0) < zcap and thrown.get(tk, 0) < 99:
                        zapped[tk] = zapped.get(tk, 0) + 1
                        agent.log(f'SOKO BOTHACK {tag}: monster behind the boulder at {(bx + ux, by + uy)}: zapping '
                                  f'{wand.text!r} over it ({zapped[tk]})')
                        try:
                            agent.zap(wand, agent.calc_direction(ay - 1, ax, by - 1, bx))
                        except AgentPanic:
                            pass
                        self._bh_trace('zap', ax, ay, bx, by, ux, uy)
                        return False
                    if ammo is not None and thrown.get(tk, 0) < tcap:
                        thrown[tk] = thrown.get(tk, 0) + 1
                        agent.log(f'SOKO BOTHACK {tag}: monster behind the boulder at {(bx + ux, by + uy)}: throwing '
                                  f'{ammo.text!r} over it ({thrown[tk]})')
                        try:
                            agent.fire(ammo, agent.calc_direction(ay - 1, ax, by - 1, bx))
                        except AgentPanic:
                            pass
                        except AssertionError:
                            # a stale inventory entry after the previous throw (trace1 s10010)
                            agent.inventory.items.update(force=True)
                        self._bh_trace('throw', ax, ay, bx, by, ux, uy)
                        return False
                self._bh_trace('wait', ax, ay, bx, by, ux, uy)
                if preparation is not None and thrown.get(tk, 0) < 99:
                    proposal = preparation.propose((ay - 1, ax), (by - 1, bx),
                                                   t - since, tcap - thrown.get(tk, 0))
                    if proposal is not None:
                        preparation.start(proposal)
                        preparation.advance()
                        return False
                if t - since > 60 and (thrown.get(tk, 0) >= tcap or not (agent.inventory.get_best_ranged_set()[1] or
                                                            agent._feye_junk())):
                    r = self._soko_dig_break(ax, ay, bx, by, tag)
                    if r is not None:
                        return r
                if t - since > 300 and not (getattr(self, '_dig_waiting', False) and t - since < 1000) and \
                        t >= getattr(self, '_gem_wait_until', -1):
                    blk = (int(by + uy - 1), int(bx + ux))
                    lv.__dict__.setdefault('soko_blocks', set()).add(blk)
                    self.__dict__.setdefault('_soko_recover_mode', set()).add(lv.key())
                    agent.log(f'SOKO pinned monster at {blk} for {t - since} turns: whole-board plan around it')
                    r = self._soko_endgame_push()
                    if r is not None:
                        return r
                    self._soko_recover_mode.discard(lv.key())
                    if thrown.get(tk, 0) < 99:
                        rescued = self._soko_pinned_rescue_v3(
                            tk, ax, ay, bx, by, tag, t, since, tcap, thrown, preparation
                        )
                        if rescued is not None:
                            return rescued
                    if (preparation is not None and thrown.get(tk, 0) < tcap):
                        lr_trips = self.__dict__.setdefault('_soko_lr_scavenge_trips', {})
                        if lr_trips.get(tk, 0) < 6:
                            proposal = preparation.propose(
                                (ay - 1, ax), (by - 1, bx),
                                t - since, tcap - thrown.get(tk, 0),
                                last_resort=True,
                            )
                            if proposal is not None:
                                lr_trips[tk] = lr_trips.get(tk, 0) + 1
                                agent.log(
                                    f'SOKO_PINNED_SCAVENGE_V2 rescuing drop ({lr_trips[tk]}/6): '
                                    f'fetching {proposal["supply_name"]} at {proposal["corner"]}'
                                )
                                preparation.start(proposal)
                                preparation.advance()
                                return False
                    self._last_soko_blocked_push = (lv.key(), ax, ay, bx, by, tag)
                    self._soko_drop(f'BotHack {tag} n={n}: move {(ax, ay)}->{(bx, by)} blocked for 300 turns')
            self._soko_last_push_t = agent.blstats.time
            return False
        agent.log(f'SOKO BOTHACK {tag}: no more moves for {n} boulders')
        if (len(real_b) <= 22):
            # BotHack sokoban.clj:335 only logs table exhaustion; our drop is
            # not proof that the board is dead. NetHack3.6.7 hack.c:225-243
            # removes a hole and boulder only on an actual filling push.
            # Recorded042 exhausted this table two native pushes from filling
            # its last hole. Reuse bounded recovery and its refusal caches;
            # retain ownership so a changed table count cannot steal its plan.
            recovered = self._soko_endgame_push()
            if recovered is not None:
                self.__dict__.setdefault('_soko_recover_mode', set()).add(key)
                agent.log(f'SOKO table exhausted: native recovery owns {key}')
                return recovered
        self._soko_drop(f'BotHack {tag}: no more moves for {n} boulders')


    def _bh_trace(self, what, ax, ay, bx, by, ux, uy):
        """(ours) JF_SOKO_BLOCK_TRACE: what the game says while a push is blocked (deduplicated)."""
        if os.environ.get("JF_SOKO_BLOCK_TRACE") != "1":
            return
        agent = self.agent
        my, mx = by - 1 + uy, bx + ux
        g = agent.glyphs[my, mx]
        seen = MON.permonst(g).mname if MON.is_monster(g) else int(g)
        key = (what, agent.message, seen, (agent.blstats.x, agent.blstats.y))
        done = self.__dict__.setdefault('_bh_trace_seen', set())
        if key in done:
            return
        done.add(key)
        row = self._soko_screen_row(my)
        agent.log(f'SOKO TRACE {what}: at={(agent.blstats.x, agent.blstats.y)} push={(ax, ay)}->{(bx, by)} '
                  f'behind={(mx, my)}:{seen} msg={(agent.message or "")[:120]!r} row={row!r}')


    def _soko_screen_row(self, y):
        try:
            row = bytes(self.agent.last_observation['tty_chars'][y + 1]).decode(errors='replace')
            return row.replace('\0', ' ').strip()
        except Exception:
            return '?'


    def _soko_peek(self, my, mx):
        """(ours) JF_SOKO_MB: with telepathy, a blindfold/towel on for a moment shows what stands at (my, mx)."""
        agent = self.agent
        if not getattr(agent.character, 'telepathic', False) or agent.character.prop.blind:
            return None
        tool = next((i for i in agent.inventory.items if i.objs and i.objs[0].name in self._MB_TOOLS and
                     not i.equipped and i.status != Item.CURSED), None)
        if tool is None or getattr(agent, '_feye_blindfold_stuck', False):
            return None
        letter = agent.inventory.items.get_letter(tool)
        seen = None
        with agent.atom_operation():
            def put_on():
                if 'What do you want to put on?' in agent.single_message:
                    yield letter
            agent.step(A.Command.PUTON, put_on())
            if agent.character.prop.blind:
                g = agent.glyphs[my, mx]
                seen = MON.permonst(g).mname if MON.is_monster(g) else 'nothing'
                agent.inventory.items.update(force=True)
                worn = next((i for i in agent.inventory.items if i.objs and i.objs[0].name in self._MB_TOOLS and
                             i.equipped), None)
                wletter = agent.inventory.items.get_letter(worn) if worn is not None else letter
                def remove():
                    if 'What do you want to remove?' in agent.single_message:
                        yield wletter
                agent.step(A.Command.REMOVE, remove())
                if agent.character.prop.blind:
                    agent._feye_blindfold_stuck = True
        agent.log(f'SOKO telepathy peek behind the boulder at {(my, mx)}: {seen}')
        return seen


    def _soko_monster_behind(self, ty, tx, dy, dx, round_):
        """(ours) JF_SOKO_MB: 'You hear a monster behind the boulder' when pushing from (ty, tx) along (dy, dx).
        The monster at (ty+2dy, tx+2dx) is usually a hostile trying to reach us, so it stays pressed against the
        boulder. 1) telepathy peek (what and where); 2) reach one of its other neighbours and attack it there;
        3) else walk ~10 squares off and wait so it comes round to us (fight2 takes it), then come back."""
        agent = self.agent
        my, mx = ty + 2 * dy, tx + 2 * dx
        by, bx = ty + dy, tx + dx
        if round_ == 1:
            seen = self._soko_peek(my, mx)
            self._soko_mb_seen = seen
        seen = getattr(self, '_soko_mb_seen', None)
        # only a weak one is worth a fight: an XL 8-9 lured an ogre (killed us) and random spawns got 5 more games
        # while we waited (soko26: 6 deaths in Sokoban vs 2). Unknown or strong: drop now, come back at XL 12
        weak = False
        if seen not in (None, 'nothing'):
            try:
                weak = MON.permonst(MON.from_name(seen)).difficulty <= agent.blstats.experience_level - 3
            except Exception:
                weak = False
        if seen in (None, 'nothing'):
            # unseen (no telepathy/blindfold) or 'nothing' (mindless, or it moved): wait as before; the push's own
            # caps (15 waits, 20 tries) and the last-resort rounds drop the level if it stays
            agent.search(3)
            return
        if not weak:
            self._soko_drop(f'monster behind boulder ({seen})', my)
        dis = agent.bfs()
        spots = [(ny, nx) for ny, nx in agent.neighbors(my, mx, shuffle=False)
                 if (ny, nx) != (by, bx) and dis[ny, nx] != -1]
        if spots:
            sy, sx = min(spots, key=lambda p: dis[p])
            agent.log(f'SOKO monster behind the boulder at {(my, mx)}: going round to {(sy, sx)}')
            try:
                agent.go_to(sy, sx)
                for _ in range(6):
                    g = agent.glyphs[my, mx]
                    if not (MON.is_monster(g) or g in G.INVISIBLE_MON):
                        break
                    with agent.atom_operation():
                        agent.step(A.Command.FIGHT)
                        agent.direction(my, mx)
                        if 'Really attack' in agent.single_message:
                            agent.type_text('n')   # a peaceful: leave it
                            break
            except AgentPanic:
                pass
            return
        far = [(int(y), int(x)) for y, x in zip(*((dis >= 8) & (dis <= 14)).nonzero())]
        if far:
            fy, fx = far[agent.rng.randint(len(far))]
            agent.log(f'SOKO monster behind the boulder at {(my, mx)}: luring it, waiting at {(fy, fx)}')
            try:
                agent.go_to(fy, fx)
                agent.search(10)
            except AgentPanic:
                pass
            return
        agent.search(3)
