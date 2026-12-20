import difflib
import json
import os
import re

import cv2
import numpy as np
from nle import nethack as nh
from nle.nethack import actions as A

from . import jf_config, utils
from .character import Character
from .exceptions import AgentPanic
from .glyph import G, C, SS
from .item import Item
from .level import Level
from .strategy import Strategy


class ExplorationLogic:
    def __init__(self, agent):
        self.agent = agent
        self._trap_resort_turn = {}   # level key -> last turn TRAP_LAST_RESORT opened the traps there

    def _trap_last_resort(self, to_visit):
        """TRAP_LAST_RESORT: nothing is left to explore without stepping on a known trap (the BFS treats them as
        walls), but unexplored ground lies beyond one: walk through (the safe kinds of) traps for a while.
        AutoAscend relents only once one square has had ~80 visits' worth of searching more than most; a jf14 s0
        dive spent 11,000 turns searching a Mines level 3 pocket whose only way out was a trapped gap."""
        agent = self.agent
        level = agent.current_level()
        # the dive only (it needs a way on; the tour's Dlvl 1 grind has seen its level), not Sokoban, and only once
        # stuck on the level for long: in normal exploration the fallback comes and goes (a guard run walked a
        # Mines level 1 rolling boulder trap after 400 turns there, for 31 squares it never needed)
        dive = agent.global_logic.dive
        mines_trap_ok = (
            agent.global_logic._mines_prog_active()
            and level.dungeon_number == Level.GNOMISH_MINES
            and dive.turns_on_level() >= 100
        )
        if (not dive.diving and not mines_trap_ok) or level.dungeon_number == Level.SOKOBAN or \
                (not mines_trap_ok and dive.turns_on_level() < jf_config.TRAP_RESORT_MIN_TURNS) or \
                not utils.isin(level.objects, G.TRAPS).any():
            return False
        if agent._last_turn - agent._allow_walking_through_traps_turn <= 50:
            return False   # already open: the traps aren't what blocks us
        if agent.blstats.time - self._trap_resort_turn.get(level.key(), -10 ** 9) < 100:
            return False
        saved = agent._allow_walking_through_traps_turn
        agent._allow_walking_through_traps_turn = agent._last_turn
        agent.last_bfs_step = -1
        try:
            dis = agent.bfs()
        finally:
            agent._allow_walking_through_traps_turn = saved
            agent.last_bfs_step = -1   # the BFS cache ignores the flag
        beyond = to_visit & (dis != -1)
        if beyond.sum() < 5:   # a lone unexplored square isn't worth a trap (a jf14 smoke test did that on Dlvl 14)
            return False
        # (bug fix 2026-09-29) at most 3 tries per level: disc1 s61868 walked into the same trap for ~15000 turns chasing
        # the same 5 unexplored squares every 100 turns
        tries = self.__dict__.setdefault('_trap_resort_tries', {})
        max_tries = 10 if (agent.global_logic._mines_prog_active() and level.dungeon_number == Level.GNOMISH_MINES) else 3
        if tries.get(level.key(), 0) >= max_tries:
            return False
        tries[level.key()] = tries.get(level.key(), 0) + 1
        self._trap_resort_turn[level.key()] = agent.blstats.time
        if jf_config.TRAP_LAST_RESORT < 0:   # diagnostics only: no behaviour change
            agent.log(f'TRAPS last resort (log only): {int(beyond.sum())} unexplored squares only beyond known traps')
            return False
        agent._allow_walking_through_traps_turn = agent._last_turn
        agent.last_bfs_step = -1
        agent.log(f'TRAPS last resort: {int(beyond.sum())} unexplored squares only beyond known traps; '
                  f'walking through them')
        return True

    # TODO: think how to handle the situation with wizard's tower
    def _level_dfs(self, start, end, path, vis):
        if start in vis:
            return

        if start == end:
            return path

        vis.add(start)
        stairs = self.agent.levels[start].get_stairs(all=True) if start in self.agent.levels else {}
        for k, t in stairs.items():
            if t is None:
                continue
            glyph = self.agent.levels[start].objects[k]
            dir = '>' if glyph in G.STAIR_DOWN else '<' if glyph in G.STAIR_UP else ''
            assert dir, glyph  # TODO: portals

            path.append((k, t, dir))
            r = self._level_dfs(t[0], end, path, vis)
            if r is not None:
                return r
            path.pop()

    def get_path_to_level(self, dungeon_number, level_number):
        path = self._level_dfs(self.agent.current_level().key(), (dungeon_number, level_number), [], set())
        # A known level connection is not proof we can reach its stairs now:
        # uhitm.c:360-374 permits a pet to block a step without moving the hero.
        if path and self.agent.bfs()[path[0][0]] == -1:
            signature = (self.agent.current_level().key(), path[0][0], self.agent.blstats.time)
            if getattr(self, '_last_blocked_level_path', None) != signature:
                self._last_blocked_level_path = signature
                self.agent.log(f'ROUTE deferred unreachable stairs: {path[0][0]}')
            return None
        return path

    def get_achievable_levels(self, dungeon_number=None, level_number=None):
        assert (dungeon_number is None) == (level_number is None)
        if dungeon_number is None:
            dungeon_number, level_number = self.agent.current_level().key()

        vis = set()
        self._level_dfs((dungeon_number, level_number), (-1, -1), [], vis)
        return vis

    def levels_to_explore_to_get_to(self, dungeon_number, level_number, achievable_levels=None):
        if achievable_levels is None:
            achievable_levels = self.get_achievable_levels()

        if len(achievable_levels) == 1:
            return achievable_levels

        if (dungeon_number, level_number) in achievable_levels:
            return set()

        if any((dun == dungeon_number for dun, lev in achievable_levels)):
            closest_level_number = min((lev for dun, lev in achievable_levels if dun == dungeon_number),
                                       key=lambda lev: abs(level_number - lev))
            return {(dungeon_number, closest_level_number)}

        if dungeon_number == Level.GNOMISH_MINES:
            return set.union(*[self.levels_to_explore_to_get_to(Level.DUNGEONS_OF_DOOM, i, achievable_levels)
                               for i in range(2, 5)],
                             {(Level.DUNGEONS_OF_DOOM, i) for i in range(2, 5)
                              if (Level.DUNGEONS_OF_DOOM, i) in achievable_levels})

        if dungeon_number == Level.SOKOBAN:
            # (ours) JF_SOKO_FIND: dungeon.def 'CHAINBRANCH "Sokoban" "oracle" + (1, 0) up' -- once the Oracle's
            # level is known, only the level right below it holds the Sokoban stairs (the old search spread over
            # Dlvl 6-10 and one game explored Dlvl 6 for 35,000 turns)
            gl = getattr(self.agent, 'global_logic', None)
            oracle = getattr(gl, 'oracle_level', None) if gl is not None else None
            if os.environ.get("JF_SOKO_FIND") == "1" and oracle is not None and oracle[0] == Level.DUNGEONS_OF_DOOM:
                entry = (Level.DUNGEONS_OF_DOOM, oracle[1] + 1)
                if entry in achievable_levels:
                    return {entry}
                return self.levels_to_explore_to_get_to(*entry, achievable_levels)
            return set.union(*[self.levels_to_explore_to_get_to(Level.DUNGEONS_OF_DOOM, i, achievable_levels)
                               for i in range(6, 11)],
                             {(Level.DUNGEONS_OF_DOOM, i) for i in range(6, 11)
                              if (Level.DUNGEONS_OF_DOOM, i) in achievable_levels})

        if all((dun == Level.GNOMISH_MINES for dun, lev in achievable_levels)):
            return self.levels_to_explore_to_get_to(Level.GNOMISH_MINES, 1).union(
                ({(Level.GNOMISH_MINES, 1)} if (Level.GNOMISH_MINES, 1) in achievable_levels else set())
            )

        # TODO: more dungeons

        assert 0, ((dungeon_number, level_number), achievable_levels)

    def get_unexplored_stairs(self, dungeon_number=None, level_number=None, **kwargs):
        assert (dungeon_number is None) == (level_number is None)
        if dungeon_number is None:
            dungeon_number, level_number = self.agent.current_level().key()
        stairs = self.agent.levels[dungeon_number, level_number].get_stairs(**kwargs)
        return [k for k, v in stairs.items() if v is None]

    @Strategy.wrap
    def explore_stairs(self, go_to_strategy, **kwargs):
        unexplored_stairs = self.get_unexplored_stairs(**kwargs)
        if jf_config.SOKO_DROP_ELIM_V11 and unexplored_stairs:
            gl = getattr(self.agent, 'global_logic', None)
            lv = self.agent.current_level()
            from .global_logic import Milestone
            if (gl is not None and gl.milestone == Milestone.FIND_SOKOBAN
                    and lv.dungeon_number == Level.DUNGEONS_OF_DOOM and lv.level_number >= 10):
                unexplored_stairs = [
                    (yy, xx) for (yy, xx) in unexplored_stairs
                    if lv.objects[yy, xx] not in G.STAIR_DOWN
                ]
        if jf_config.MINETOWN_EARLY_PROG_V1 and unexplored_stairs:
            gl = getattr(self.agent, 'global_logic', None)
            lv = self.agent.current_level()
            from .global_logic import Milestone
            if gl is not None and gl._mines_prog_active():
                mp = gl._get_mines_prog()
                if mp.block_down_stairs():
                    unexplored_stairs = [
                        (yy, xx) for (yy, xx) in unexplored_stairs
                        if lv.objects[yy, xx] not in G.STAIR_DOWN
                    ]
                # Never climb unexplored Sokoban '<' stair while XL/Excalibur prep is still active!
                if (gl.milestone == Milestone.FIND_SOKOBAN
                        and lv.dungeon_number == Level.DUNGEONS_OF_DOOM
                        and lv.level_number >= 5
                        and (mp.needs_presoko_xl_prep() or gl._doorstep_excal_active_now())):
                    above_k = (Level.DUNGEONS_OF_DOOM, lv.level_number - 1)
                    unexplored_stairs = [
                        (yy, xx) for (yy, xx) in unexplored_stairs
                        if not (lv.objects[yy, xx] in G.STAIR_UP
                                and (lv.stair_destination.get((yy, xx)) or (None,))[0] != above_k)
                    ]
        if len(unexplored_stairs) == 0:
            yield False
        yield True

        y, x = list(unexplored_stairs)[self.agent.rng.randint(0, len(unexplored_stairs))]
        glyph = self.agent.current_level().objects[y, x]
        dir = '>' if glyph in G.STAIR_DOWN else '<' if glyph in G.STAIR_UP else ''
        assert dir, glyph  # TODO: portals

        go_to_strategy(y, x).run()
        assert (self.agent.blstats.y, self.agent.blstats.x) == (y, x)
        while self.agent.has_pet:
            if utils.any_in(self.agent.glyphs[max(self.agent.blstats.y - 1, 0) : self.agent.blstats.y + 2,
                                              max(self.agent.blstats.x - 1, 0) : self.agent.blstats.x + 2],
                            G.PETS):
                break
            self.agent.move('.')
        self.agent.move(dir)

    @Strategy.wrap
    def follow_level_path_strategy(self, path, go_to_strategy):
        if not path:
            yield False
        yield True
        for (y, x), _, dir in path:
            go_to_strategy(y, x).run()
            if (self.agent.blstats.y, self.agent.blstats.x) != (y, x):
                # A conditional route can decline or be interrupted. Never issue
                # a stair command at the wrong square; let its caller replan.
                self.agent.log(f'ROUTE interrupted before stairs: wanted {(y, x)}')
                return False
            while self.agent.has_pet:
                if utils.any_in(self.agent.glyphs[max(self.agent.blstats.y - 1, 0) : self.agent.blstats.y + 2,
                                                max(self.agent.blstats.x - 1, 0) : self.agent.blstats.x + 2],
                                G.PETS):
                    break
                self.agent.move('.')
            self.agent.move(dir)

    @Strategy.wrap
    def go_to_level_strategy(self, dungeon_number, level_number, go_to_strategy, explore_strategy):
        known = self._level_dfs(self.agent.current_level().key(), (dungeon_number, level_number), [], set())
        if known and self.get_path_to_level(dungeon_number, level_number) is None:
            yield False
        frontier = self.levels_to_explore_to_get_to(dungeon_number, level_number)
        if frontier and self.agent.current_level().key() not in frontier and not any(
                self.get_path_to_level(*level) is not None for level in sorted(frontier)):
            self.agent.log('ROUTE deferred exploration: no reachable frontier level')
            yield False
        yield True
        while 1:
            levels_to_search = self.levels_to_explore_to_get_to(dungeon_number, level_number)
            if len(levels_to_search) == 0:
                break

            @Strategy.wrap
            def go_to_least_explored_level():
                levels_to_search = self.levels_to_explore_to_get_to(dungeon_number, level_number)
                if not levels_to_search:
                    yield False

                # Graph connectivity does not guarantee the first stairs are reachable now.
                # Filter every candidate, rather than asserting after choosing a blocked minimum.
                levels_to_search = [level for level in levels_to_search
                                    if self.get_path_to_level(*level) is not None]
                if not levels_to_search:
                    self.agent.log('ROUTE deferred exploration: all candidate paths blocked')
                    yield False
                exploration_levels = {level: self.agent.levels[level].search_count.sum() for level in levels_to_search}

                for level in sorted(levels_to_search):
                    if len(self.get_unexplored_stairs(*level, all=True)) > 0:
                        exploration_levels[level] -= 10000

                min_exploration_level = min(exploration_levels.values())
                if self.agent.current_level().key() in levels_to_search and \
                        exploration_levels[self.agent.current_level().key()] < min_exploration_level + 150:
                    yield False
                yield True

                for level in levels_to_search:
                    if exploration_levels[level] == min_exploration_level:
                        target_level = level
                        break
                else:
                    assert 0
                path = self.get_path_to_level(*target_level)
                if path is None:
                    self.agent.log(f'ROUTE deferred exploration: target became blocked {target_level}')
                    return False
                self.follow_level_path_strategy(path, go_to_strategy).run()
                if self.agent.current_level().key() != target_level:
                    self.agent.log(f'ROUTE interrupted exploration transfer to {target_level}')
                    return False

            if self.agent.current_level().key() not in levels_to_search:
                go_to_least_explored_level().run()
                if self.agent.current_level().key() not in levels_to_search:
                    return False
                continue

            # jf_config.UPWARD_RETURN: headed up the main line (or out of the Mines) to a shallower main-dungeon
            # level, a level with no known way there is explored for its up staircase only
            upward = jf_config.UPWARD_RETURN and dungeon_number == Level.DUNGEONS_OF_DOOM and \
                self.agent.current_level().dungeon_number in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES) and \
                self.agent.blstats.depth > level_number
            exploration_step = self.agent.step_count
            explore_strategy.preempt(self.agent, [
                (self.explore_stairs(go_to_strategy, up=True) if upward else
                 self.explore_stairs(go_to_strategy, all=True)) \
                        .condition(lambda: self.agent.current_level().key() in levels_to_search),
                go_to_least_explored_level(),
            ], continue_after_preemption=False).run()
            # A declined or preempted exploration may return without an action.
            # Recomputing the same frontier here cannot refresh public state;
            # return to the scheduler rather than spinning until AgentHang.
            if self.agent.step_count == exploration_step:
                self.agent.log('ROUTE deferred exploration: no action performed')
                return False

        path = self.get_path_to_level(dungeon_number, level_number)
        with self.agent.env.debug_log(f'going to level {Level.dungeon_names[dungeon_number]}:{level_number}'):
            if path is None:
                return False
            self.follow_level_path_strategy(path, go_to_strategy).run()
            if self.agent.current_level().key() != (dungeon_number, level_number):
                return False

    @Strategy.wrap
    def go_to_strategy(self, y, x, *args, **kwargs):
        if self.agent.bfs()[y, x] == -1 or (self.agent.blstats.y, self.agent.blstats.x) == (y, x):
            yield False
        yield True
        return self.agent.go_to(y, x, *args, **kwargs)

    @Strategy.wrap
    def search_neighbors_for_traps(self, offset=0):
        search_count = 0
        ag = self.agent
        level = ag.current_level()
        was_on = level.was_on
        objs = level.objects
        sc_arr = level.search_count
        specials = ag.last_observation['specials']
        traps = G.TRAPS
        mg_pile = nh.MG_OBJPILE
        bl = ag.blstats
        H, W = was_on.shape
        by, bx = bl.y, bl.x
        y0 = by - 1 if by > 0 else 0
        y1 = by + 2 if by + 2 <= H else H
        x0 = bx - 1 if bx > 0 else 0
        x1 = bx + 2 if bx + 2 <= W else W
        for y in range(y0, y1):
            for x in range(x0, x1):
                if y == by and x == bx:
                    continue
                if was_on[y, x] or objs[y, x] in traps:
                    continue
                if (specials[y, x] & mg_pile) == 0:
                    if offset <= search_count:
                        continue
                    c = int(sc_arr[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].sum())
                    if offset - c > search_count:
                        search_count = offset - c
                else:
                    target = offset + 4
                    if target <= search_count:
                        continue
                    c = int(sc_arr[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].sum())
                    if target - c > search_count:
                        search_count = target - c

        if search_count == 0:
            yield False
        yield True

        for _ in range(search_count):
            ag.search()

    @Strategy.wrap
    def check_altar(self):
        level = self.agent.current_level()
        pos = (self.agent.blstats.y, self.agent.blstats.x)
        if pos in level.altars and level.altars[pos] == Character.UNKNOWN:
            yield True
            with self.agent.atom_operation():
                self.agent.step(A.Command.LOOK)
                r = re.search(r'There is an altar to [a-zA-Z- ]+ \(([a-z]+)\) here.', self.agent.message or self.agent.popup[0])
                assert r is not None, (self.agent.message, self.agent.popup)
                alignment = r.groups()[0]
                assert alignment in Character.name_to_alignment, (alignment, self.agent.message)
                alignment = Character.name_to_alignment[alignment]
                level.altars[pos] = alignment
                return

        yield False

    @utils.debug_log('patrol')
    @Strategy.wrap
    def patrol(self):
        yielded = False
        while True:
            reachable = self.agent.bfs()
            reachable[reachable < 0] = 0
            if (reachable == 0).all():
                if not yielded:
                    yield False
                return
            if not yielded:
                yield True
                yielded = True


            i = self.agent.rng.choice(range(reachable.shape[0] * reachable.shape[1]), p=(reachable.reshape(-1) / reachable.sum()))
            y, x = i // reachable.shape[1], i % reachable.shape[1]
            self.agent.go_to(y, x, fast=True)

    @utils.debug_log('explore1')
    def explore1(self, search_prio_limit=0, door_open_count=4, kick_doors=True, trap_search_offset=0, check_altar_alignment=True, fast_go_to=False, gather_items=True):
        # TODO: refactor entire function


        @Strategy.wrap
        def open_neighbor_doors():
            # TODO: polymorphed into a handless creature, too heavy load to kick, using lockpicks

            yielded = False
            # hypothesis: respecting the explicit shop-closure engraving avoids
            # kicking down the locked door and provoking a lethal shopkeeper.
            engraving = ''.join(c for c in self.agent.inventory.engraving_below_me.lower() if c.isalpha())
            closed_shop = difflib.SequenceMatcher(None, engraving, 'closedforinventory').ratio() >= 0.55 or \
                utils.engraving_could_be(self.agent.inventory.engraving_below_me or '', 'Closed for inventory')
            # (bug fix 2026-09-29: the ratio missed worn signs -- smoke2 s10052 kicked in the door under
            # 'C????|  o  ir? ? c v', angered Chicoutimi and killed him: 'You murderer!')
            # from inside a shop the door is the shopkeeper's (a digger fell into a closed shop and kicked
            # its locked door: the shopkeeper killed it)
            level = self.agent.current_level()
            y0, x0 = self.agent.blstats.y, self.agent.blstats.x
            closed_shop = closed_shop or level.shop[y0, x0] or level.shop_interior[y0, x0]
            from .door_reach import neighbors as door_neighbors,zoo_entry_ready
            candidates=door_neighbors(self.agent,level)
            if os.environ.get('JF_PACK_FOOD_TRACE')=='1' and level.key()==(4,1):
                from .exploration_trace import door_candidate_state
                trace=door_candidate_state(self.agent,level,candidates,door_open_count,kick_doors,closed_shop)
                if trace['doors']:
                    self.agent.log('DOOR candidates '+json.dumps(trace,sort_keys=True))
            for py, px in candidates:
                if not zoo_entry_ready(self.agent,(py,px)):
                    continue
                # (bug fix 2026-09-30) the kick branch only while a kick is possible: levitating, the bump into a locked
                # door takes no time and this re-tried it every step (dev103 s10293: 8271 bumps, turn-inactivity panics)
                if (self.agent.current_level().door_open_count[py, px] < door_open_count or
                        (kick_doors and not closed_shop and self.agent.blstats.time >= self.agent._no_kick_until)) and \
                        self.agent.glyphs[py, px] in G.DOOR_CLOSED:
                    if not yielded:
                        yielded = True
                        yield True
                    if (jf_config.SOKO_ZOO_DOOR_ELBERETH_V1
                            and level.key() == (Level.SOKOBAN, 1)
                            and px >= 40
                            and self.agent._soko_top_solved()
                            and not self.agent.get_visible_monsters()
                            and (self.agent.inventory.engraving_below_me or '').lower() != 'elbereth'
                            and self.agent.can_engrave()
                            and not self.agent.elbereth_blocked()
                            and not self.agent.character.prop.blind
                            and not self.agent.character.prop.hallu
                            and level.objects[y0, x0] not in (G.STAIR_UP | G.STAIR_DOWN | G.DOORS)):
                        self.agent.log(f'SOKO_ZOO_DOOR_ELBERETH pre-engraving at {(y0, x0)} before opening {(py, px)}')
                        for _ in range(3):
                            self.agent.engrave('Elbereth')
                            if (self.agent.inventory.engraving_below_me or '').lower() == 'elbereth':
                                break
                            if self.agent.get_visible_monsters() or not self.agent.can_engrave():
                                break
                    with self.agent.panic_if_position_changes():
                        if not self.agent.open_door(py, px):
                            if not 'locked' in self.agent.message:
                                for _ in range(6):
                                    if self.agent.open_door(py, px):
                                        break
                                else:
                                    if kick_doors and not closed_shop and self.agent.blstats.time >= self.agent._no_kick_until:
                                        while self.agent.glyphs[py, px] in G.DOOR_CLOSED:
                                            self.agent.kick(py, px)
                            else:
                                if kick_doors and not closed_shop and self.agent.blstats.time >= self.agent._no_kick_until:
                                    while self.agent.glyphs[py, px] in G.DOOR_CLOSED:
                                        self.agent.kick(py, px)
                    break

            if not yielded:
                yield False

        def to_visit_func():
            level = self.agent.current_level()

            stone = ~level.seen & utils.isin(self.agent.glyphs, G.STONE)
            if jf_config.MINETOWN_EARLY_PROG_V1 and kick_doors and level.dungeon_number == Level.GNOMISH_MINES:
                doors = utils.isin(self.agent.glyphs, G.DOOR_CLOSED)
            else:
                doors = utils.isin(self.agent.glyphs, G.DOOR_CLOSED) & (level.door_open_count < door_open_count)
            if not stone.any() and not doors.any():
                return stone

            from .door_reach import diagonal_allowed
            diagonal_doors = diagonal_allowed(self.agent, level)
            if utils._FG is not None and stone.flags.c_contiguous and doors.flags.c_contiguous:
                return utils._FG.dilate_visit(stone, doors, bool(diagonal_doors))
            to_visit = np.zeros((C.SIZE_Y, C.SIZE_X), dtype=bool)
            tmp = np.zeros((C.SIZE_Y, C.SIZE_X), dtype=bool)
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    if dy != 0 or dx != 0:
                        to_visit |= utils.translate(stone, dy, dx, out=tmp)
                        if dx == 0 or dy == 0 or diagonal_doors:
                            to_visit |= utils.translate(doors, dy, dx, out=tmp)
            return to_visit

        _sflags = getattr(self, '_to_search_sflags', None)
        if _sflags is None and utils._FG is not None:
            _mx = max(max(G.DOORS), max(G.STONE), max(G.WALL)) + 1
            _sflags = np.zeros(_mx, dtype=np.uint8)
            for _gv in G.DOORS:
                _sflags[_gv] |= 1
            for _gv in G.STONE:
                _sflags[_gv] |= 2
            for _gv in G.WALL:
                _sflags[_gv] |= 4
            self._to_search_sflags = _sflags

        def to_search_func(prio_limit=0, return_prio=False):
            level = self.agent.current_level()
            dis = self.agent.bfs()

            if (_sflags is not None and level.search_count.flags.c_contiguous
                    and level.objects.flags.c_contiguous and level.walkable.flags.c_contiguous
                    and dis.flags.c_contiguous):
                search_diff, max_cnt, res = utils._FG.fast_to_search(
                    level.search_count, level.objects, level.walkable, dis,
                    _sflags, float(prio_limit), bool(return_prio),
                )
                if max_cnt > 0:
                    self.agent.stats_logger.log_max_value('search_diff', search_diff)
                    if (search_diff > 400
                            and self.agent.blstats.hitpoints == self.agent.blstats.max_hitpoints
                            and level.search_count[self.agent.blstats.y, self.agent.blstats.x] == max_cnt):
                        self.agent.stats_logger.log_event('allow_walk_traps')
                        self.agent._allow_walking_through_traps_turn = self.agent._last_turn
                        if search_diff > 500:
                            self.agent.stats_logger.log_event('allow_attack_all')
                            self.agent._allow_attack_all_turn = self.agent._last_turn
                return res

            counts = level.search_count[level.search_count > 0]
            search_diff = 0
            if len(counts):
                search_diff = np.max(counts) - np.quantile(counts, 0.3)
                self.agent.stats_logger.log_max_value('search_diff', search_diff)

            if search_diff > 400 and self.agent.blstats.hitpoints == self.agent.blstats.max_hitpoints\
                    and level.search_count[self.agent.blstats.y, self.agent.blstats.x] == np.max(counts):
                self.agent.stats_logger.log_event('allow_walk_traps')
                self.agent._allow_walking_through_traps_turn = self.agent._last_turn
                if search_diff > 500:
                    self.agent.stats_logger.log_event('allow_attack_all')
                    self.agent._allow_attack_all_turn = self.agent._last_turn

            is_on_door = utils.isin(level.objects, G.DOORS)
            is_stone = utils.isin(level.objects, G.STONE)
            is_wall = utils.isin(level.objects, G.WALL)
            prio = utils.to_search_prio_kernel(
                level.search_count, is_on_door, is_stone, is_wall, level.walkable, dis
            )

            if return_prio:
                return prio
            return prio >= prio_limit

        @Strategy.wrap
        def open_visit_search(search_prio_limit):
            yielded = False
            spin_step, spins = self.agent.step_count, 0
            while 1:
                # (bug fix 2026-09-29) never spin without acting: after a scroll of earth a boulder in a doorway kept the
                # 'open the neighbour door' branch true with nothing to do (id2 s10151 hung until abandoned)
                if self.agent.step_count == spin_step:
                    spins += 1
                    if spins > 20:
                        if not yielded:
                            yield False     # no action allowed before the first yield: just decline
                            return
                        self.agent.log('EXPLORE loop made no move in 20 rounds: searching once')
                        self.agent.search()
                        return
                else:
                    spin_step, spins = self.agent.step_count, 0
                if check_altar_alignment and self.check_altar().check_condition():
                    if not yielded:
                        yielded = True
                        yield True
                    self.check_altar().run()
                    continue

                if open_neighbor_doors().check_condition():
                    if not yielded:
                        yielded = True
                        yield True
                    open_neighbor_doors().run()
                    continue

                to_visit = to_visit_func()
                to_search = to_search_func(search_prio_limit if search_prio_limit is not None else 0)

                if check_altar_alignment:
                    for (y, x), alignment in self.agent.current_level().altars.items():
                        if alignment == Character.UNKNOWN:
                            to_visit[y, x] = True

                # consider exploring tile only when there is a path to it
                dis = self.agent.bfs()
                to_explore = (to_visit | to_search) & (dis != -1)

                dynamic_search_fallback = False
                if not to_explore.any():
                    dynamic_search_fallback = True
                else:
                    # find all closest to_explore tiles
                    nonzero_y, nonzero_x = ((dis == dis[to_explore].min()) & to_explore).nonzero()
                    if len(nonzero_y) == 0:
                        dynamic_search_fallback = True

                if dynamic_search_fallback and jf_config.TRAP_LAST_RESORT and self._trap_last_resort(to_visit):
                    continue

                if dynamic_search_fallback:
                    if search_prio_limit is not None and search_prio_limit >= 0:
                        if not yielded:
                            yield False
                        return

                    search_prio = to_search_func(return_prio=True)
                    if search_prio_limit is not None:
                        search_prio[search_prio < search_prio_limit] = -np.inf
                        search_prio -= dis * np.isfinite(search_prio) * 100
                    else:
                        search_prio -= dis * 4

                    to_search = np.isfinite(search_prio)
                    to_explore = (to_visit | to_search) & (dis != -1)
                    if not to_explore.any():
                        if not yielded:
                            yield False
                        return
                    nonzero_y, nonzero_x = ((search_prio == search_prio[to_explore].max()) & to_explore).nonzero()

                if not yielded:
                    yielded = True
                    yield True

                # select random closest to_explore tile
                i = self.agent.rng.randint(len(nonzero_y))
                target_y, target_x = nonzero_y[i], nonzero_x[i]

                if os.environ.get('JF_PACK_FOOD_TRACE') == '1':
                    try:
                        from .exploration_trace import capture
                        bl = self.agent.blstats
                        trace_level = self.agent.current_level()
                        self.agent.log('EXPLORE decision ' + json.dumps(dict(
                            t=int(bl.time), level=list(map(int, trace_level.key())),
                            position=[int(bl.y), int(bl.x)],
                            target=[int(target_y), int(target_x)],
                            public_hunger=int(bl.hunger_state),
                            public_hp=[int(bl.hitpoints), int(bl.max_hitpoints)],
                            search_prio_limit=search_prio_limit,
                            dynamic_search_fallback=bool(dynamic_search_fallback),
                            reachable_visit_tiles=int(np.count_nonzero(to_visit & (dis != -1))),
                            reachable_search_tiles=int(np.count_nonzero(to_search & (dis != -1))),
                            target_is_visit=bool(to_visit[target_y, target_x]),
                            target_is_search=bool(to_search[target_y, target_x]),
                            target_search_count=int(trace_level.search_count[target_y, target_x]),
                            public_controller_snapshot=capture(self.agent, trace_level, dis),
                            scope='Cached public controller state; no extra BFS, refresh or RNG draw.'),
                            sort_keys=True))
                    except Exception:
                        self.agent._explore_decision_trace_error = True

                with self.agent.env.debug_tiles(to_explore, color=(0, 0, 255, 64)):
                    self.agent.go_to(target_y, target_x, fast=fast_go_to, debug_tiles_args=dict(
                        color=(255 * bool(to_visit[target_y, target_x]),
                               255, 255 * bool(to_search[target_y, target_x])),
                        is_path=True))
                    if to_search[target_y, target_x] and not to_visit[target_y, target_x]:
                        self.agent.search(5)

            assert search_prio_limit is not None

        return (
            open_visit_search(search_prio_limit)
            .preempt(self.agent, [
                self.agent.inventory.gather_items().condition(lambda: gather_items),
                self.untrap_traps().every(10),
            ])
            .preempt(self.agent, [
                self.search_neighbors_for_traps(trap_search_offset),
            ])
        )

    def worth_untrapping(self, trap_y, trap_x):
        walkable = self.agent.current_level().walkable
        last_walkable = None
        walkable_changes = 0
        for dy, dx in [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]:
            y, x = trap_y - dy, trap_x - dx
            if not 0 <= y < walkable.shape[0] or not 0 <= x < walkable.shape[1]:
                w = False
            else:
                w = walkable[y, x]
            if last_walkable is not None and last_walkable != w:
                walkable_changes += 1
            last_walkable = w
        assert walkable_changes % 2 == 0
        return walkable_changes >= 4

    @utils.debug_log('untrap_traps')
    @Strategy.wrap
    def untrap_traps(self):
        if self.agent.blstats.hitpoints < 10 or (self.agent.blstats.hitpoints / self.agent.blstats.max_hitpoints) < 0.5:
            # not enough HP to risk untrapping at all
            yield False
            return
        # a welded cursed two-hander leaves no hand free: '#untrap' says 'Your hands seem to be too busy
        # for that.' without using a turn (159 such asserts in one jf23 game)
        main = self.agent.inventory.items.main_hand
        if main is not None and main.status == Item.CURSED and getattr(main.objs[0], 'bi', False):
            yield False
            return

        untrappable_traps = [SS.S_web, SS.S_bear_trap, SS.S_land_mine, SS.S_dart_trap, SS.S_arrow_trap]
        # TODO: consider strategy for SS.S_pit, SS.S_spiked_pit
        level = self.agent.current_level()
        trap_mask = utils.isin(level.objects, untrappable_traps)

        if not trap_mask.any():
            yield False
            return

        trap_locations = list(zip(*trap_mask.nonzero()))
        # (2026-10-10) at most a few #untrap tries per trap: hunt6 s1093x spent ~700 turns on one web on Dlvl 7
        tries = self.__dict__.setdefault('_untrap_tries', {})
        cap = lambda loc: 3 if level.objects[loc] == SS.S_web else 6
        trap_locations = [loc for loc in trap_locations if self.worth_untrapping(*loc) and
                          tries.get((level.key(), int(loc[0]), int(loc[1])), 0) < cap(loc)]
        trap_mask = np.zeros_like(trap_mask)
        for ty, tx in trap_locations:
            trap_mask[ty, tx] = True

        if not trap_locations:
            yield False
            return

        trap_mask = cv2.dilate(trap_mask.astype(np.uint8), kernel=np.ones((3, 3))).astype(bool)
        bfs = self.agent.bfs()
        trap_mask[self.agent.blstats.y, self.agent.blstats.x] = 0  # don't try to untrap when standing on it
        trap_mask &= (bfs >= 0)
        if not trap_mask.any():
            yield False
            return
        trap_mask &= bfs == bfs[trap_mask].min()
        assert trap_mask.any()

        if not trap_mask.any():
            yield False
            return
        yield True

        closest_y, closest_x = trap_mask.nonzero()
        target_y, target_x = closest_y[0], closest_x[0]
        assert target_y != self.agent.blstats.y or target_x != self.agent.blstats.x

        self.agent.go_to(target_y, target_x, debug_tiles_args=dict(color=(255, 120, 0), is_path=True))
        for trap_y, trap_x in trap_locations:
            if utils.adjacent((self.agent.blstats.y, self.agent.blstats.x), (trap_y, trap_x)):
                trap_glyph = level.objects[trap_y, trap_x]
                if trap_glyph not in untrappable_traps:
                    raise AgentPanic('a trap is no longer there')
                # assert level.objects[trap_y, trap_x] == trap_glyph
                if trap_y == self.agent.blstats.y and trap_x == self.agent.blstats.x:
                    continue
                k = (level.key(), int(trap_y), int(trap_x))
                tries[k] = tries.get(k, 0) + 1
                self.agent.untrap(trap_y, trap_x)
                self.agent.check_terrain(force=True)
