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
from .command_protocol import at_command_boundary
from .exceptions import AgentPanic
from .glyph import G, C, SS, Hunger
from .item import Item
from .level import Level
from .strategy import Strategy


_SEARCH_NEIGHBORS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
_CORRIDOR_TERRAIN = (SS.S_corr, SS.S_litcorr)


def _rank_unsearched_exterior(level, distances, candidates, closest):
    """Prefer covering new wall tiles at a low walking cost."""
    wall = utils.isin(level.objects, G.WALL)
    unknown = ~level.seen
    walkable = level.walkable
    # detect.c:1723-1747 checks all eight neighboring squares. Favor a
    # visible wall between known walking space and an unexplored area.
    exterior = wall & (
        (utils.translate(unknown, 1, 0) & utils.translate(walkable, -1, 0))
        | (utils.translate(unknown, -1, 0) & utils.translate(walkable, 1, 0))
        | (utils.translate(unknown, 0, 1) & utils.translate(walkable, 0, -1))
        | (utils.translate(unknown, 0, -1) & utils.translate(walkable, 0, 1))
    )
    coverage = sum(utils.translate(level.search_count, dy, dx) for dy, dx in _SEARCH_NEIGHBORS)
    fresh_walls = exterior & (coverage == 0)
    new_checks = sum(utils.translate(fresh_walls, dy, dx).astype(np.int16) for dy, dx in _SEARCH_NEIGHBORS)
    targets = candidates & (new_checks > 0)
    if not targets.any():
        return closest
    distance_per_wall = distances / np.maximum(new_checks, 1)
    return targets & (distance_per_wall == distance_per_wall[targets].min())


class ExplorationLogic:
    def __init__(self, agent):
        self.agent = agent
        self._trap_resort_turn = {}   # level key -> last turn TRAP_LAST_RESORT opened the traps there

    def _corridor_end_needs_recheck(self, level):
        a = self.agent
        b = a.blstats
        here = int(b.y), int(b.x)
        # detect.c:1723-1747 searches adjacent terrain. BotHack pathing.clj
        # rechecks corridor ends before spending a wider wall-search budget.
        if (level.objects[here] not in _CORRIDOR_TERRAIN or not 15 <= level.search_count[here] < 25
                or level.get_stairs(down=True) or b.prop_mask or b.hunger_state >= Hunger.WEAK
                or a.hostile_near(3)):
            return False
        exits = [pos for pos in a.neighbors(*here, shuffle=False, diagonal=False) if level.walkable[pos]]
        if len(exits) != 1 or level.objects[exits[0]] not in _CORRIDOR_TERRAIN:
            return False
        y, x = here
        back_y, back_x = exits[0]
        front = 2 * y - back_y, 2 * x - back_x
        return (0 <= front[0] < C.SIZE_Y and 0 < front[1] < C.SIZE_X
                and level.objects[front] in G.STONE)

    def _search_entrance_arrival_wall(self):
        a = self.agent
        level = a.current_level()
        y, x = int(a.blstats.y), int(a.blstats.x)
        here = y, x
        stairs = level.get_stairs(up=True)
        link = stairs.get(here)
        if (len(stairs) != 1 or link is None or tuple(link[0]) != a.global_logic.oracle_level
                or level.was_on.sum() != 1 or level.search_count[here] >= 2):
            return False
        # detect.c:1723–1748 checks all eight neighbors. A cardinal wall
        # with unknown space beyond it identifies a place worth one brief check.
        if not any(level.objects[wy, wx] in G.WALL and level.seen[wy, wx]
                   and 0 <= 2 * wy - y < C.SIZE_Y and 0 < 2 * wx - x < C.SIZE_X
                   and not level.seen[2 * wy - y, 2 * wx - x]
                   for wy, wx in a.neighbors(*here, shuffle=False, diagonal=False)):
            return False
        walls = [p for p in a.neighbors(*here, shuffle=False) if level.objects[p] in G.WALL]
        while level.search_count[here] < 2:
            b = a.blstats
            if (not at_command_boundary(a) or b.prop_mask or b.hunger_state >= Hunger.WEAK
                    or a._hurt_recently(1) or a.hostile_near(3)):
                break
            a.log('ENTRANCE search from the arrival upstairs')
            a.search(strategic_owned=True)
            if (a.blstats.hitpoints < b.hitpoints or a.blstats.prop_mask
                    or a.blstats.hunger_state >= Hunger.WEAK):
                return True
            if any(level.objects[p] not in G.WALL for p in walls):
                break
        return False

    def _sleep_trap_egress(self, intended):
        """Keep a trap-free way to the known main-dungeon downstairs."""
        a = self.agent
        b = a.blstats
        message = a.message or ''
        # trap.c:1107-1116 reveals the gas trap before sleep. The waking
        # message identifies it even while the hero glyph hides the trap.
        if ('A cloud of gas puts you to sleep!' not in message or 'You wake up.' not in message
                or b.prop_mask or b.hunger_state >= Hunger.WEAK or not at_command_boundary(a)
                or a._critically_low_hp() or a.get_visible_monsters()):
            return None
        level = a.current_level()
        if level.dungeon_number != Level.DUNGEONS_OF_DOOM:
            return None
        next_floor = Level.DUNGEONS_OF_DOOM, level.level_number + 1
        distances, (corner_clear, diagonal, can_squeeze) = a._walking_graph()
        stairs = [p for p, dest in level.get_stairs(down=True).items()
                  if (dest is None or dest[0] == next_floor) and distances[p] >= 0]
        if not stairs or distances[intended] != 1:
            return None

        # hack.c:1923-1934,2221-2224 checks for a trap on entry. Leaving is
        # legal, but the next route must exclude the trap we are standing on.
        here = int(b.y), int(b.x)
        walkable = a._bfs_walkable & ~a.monster_tracker.monster_mask & ~utils.isin(level.objects, G.TRAPS)
        diagonal = diagonal & walkable
        walkable[here] = diagonal[here] = False

        def exit_distance(position):
            route = utils.bfs(*position, walkable=walkable, walkable_diagonally=diagonal,
                              can_squeeze=can_squeeze, corner_clear=corner_clear)
            return min((int(route[p]) for p in stairs if route[p] >= 0), default=None)

        if walkable[intended] and exit_distance(intended) is not None:
            return None
        candidates = []
        for position in a.neighbors(*here, shuffle=False):
            if position != intended and distances[position] == 1 and level.was_on[position] and walkable[position]:
                distance = exit_distance(position)
                if distance is not None:
                    candidates.append((distance, position))
        if candidates:
            _, position = min(candidates)
            a.log(f'SLEEP TRAP route preserved: {here} -> {position} instead of {intended}')
            return position
        return None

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
        if not dive.diving or level.dungeon_number == Level.SOKOBAN or \
                dive.turns_on_level() < jf_config.TRAP_RESORT_MIN_TURNS or \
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
        if tries.get(level.key(), 0) >= 3:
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
        level = self.agent.current_level()
        for y, x in self.agent.neighbors(self.agent.blstats.y, self.agent.blstats.x, shuffle=False):
            if level.was_on[y, x] or level.objects[y, x] in G.TRAPS:
                continue
            c = level.search_count[max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2].sum()

            if (self.agent.last_observation['specials'][y, x] & nh.MG_OBJPILE) == 0:
                search_count = max(search_count, offset - c)
                continue

            c = level.search_count[max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2].sum()
            search_count = max(search_count, offset + 4 - c)

        if search_count == 0:
            yield False
        yield True

        for _ in range(search_count):
            self.agent.search()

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
    def explore1(self, search_prio_limit=0, door_open_count=4, kick_doors=True,
                 trap_search_offset=0, check_altar_alignment=True, fast_go_to=False,
                 gather_items=True, *, replan_on_blocker=False, prefer_less_searched=False,
                 prefer_unvisited_openings=False, prefer_unsearched_exterior=False,
                 recheck_corridor_end=False, preserve_sleep_trap_egress=False,
                 recheck_entrance_corridor=False, recheck_entrance_arrival=False):
        # TODO: refactor entire function
        distances = self.agent.walking_bfs if replan_on_blocker else self.agent.bfs

        def restricted_without_unlock(level, door):
            return (door in self.agent._watch_restricted_doors(level)
                    and self.agent._quiet_door_unlock_tool(door) is None)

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
                if not zoo_entry_ready(self.agent,(py,px)) or restricted_without_unlock(level, (py, px)):
                    continue
                # (bug fix 2026-09-30) the kick branch only while a kick is possible: levitating, the bump into a locked
                # door takes no time and this re-tried it every step (dev103 s10293: 8271 bumps, turn-inactivity panics)
                if (self.agent.current_level().door_open_count[py, px] < door_open_count or
                        (kick_doors and not closed_shop and self.agent.blstats.time >= self.agent._no_kick_until)) and \
                        self.agent.glyphs[py, px] in G.DOOR_CLOSED:
                    if not yielded:
                        yielded = True
                        yield True
                    with self.agent.panic_if_position_changes():
                        if not self.agent.open_door(py, px):
                            if not 'locked' in self.agent.message:
                                for _ in range(6):
                                    if self.agent.open_door(py, px):
                                        break
                                else:
                                    if kick_doors and not closed_shop and self.agent.blstats.time >= self.agent._no_kick_until:
                                        while self.agent.glyphs[py, px] in G.DOOR_CLOSED:
                                            if self.agent.kick(py, px) is False:
                                                break
                            else:
                                if kick_doors and not closed_shop and self.agent.blstats.time >= self.agent._no_kick_until:
                                    while self.agent.glyphs[py, px] in G.DOOR_CLOSED:
                                        if self.agent.kick(py, px) is False:
                                            break
                    break

            if not yielded:
                yield False

        def to_visit_func():
            level = self.agent.current_level()

            stone = ~level.seen & utils.isin(self.agent.glyphs, G.STONE)
            doors = utils.isin(self.agent.glyphs, G.DOOR_CLOSED) & (level.door_open_count < door_open_count)
            for door in self.agent._watch_restricted_doors(level):
                if self.agent._quiet_door_unlock_tool(door) is None:
                    doors[door] = False
            if not stone.any() and not doors.any():
                return stone

            to_visit = np.zeros((C.SIZE_Y, C.SIZE_X), dtype=bool)
            tmp = np.zeros((C.SIZE_Y, C.SIZE_X), dtype=bool)
            from .door_reach import diagonal_allowed
            diagonal_doors=diagonal_allowed(self.agent,level)
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    if dy != 0 or dx != 0:
                        to_visit |= utils.translate(stone, dy, dx, out=tmp)
                        if dx == 0 or dy == 0 or diagonal_doors:
                            to_visit |= utils.translate(doors, dy, dx, out=tmp)
            return to_visit

        def to_search_func(prio_limit=0, return_prio=False):
            level = self.agent.current_level()
            dis = distances()

            prio = np.zeros((C.SIZE_Y, C.SIZE_X), np.float32)
            prio[:] = -1
            prio -= level.search_count ** 2 * 2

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

            # is_on_corridor = utils.isin(level.objects, G.CORRIDOR)
            is_on_door = utils.isin(level.objects, G.DOORS)

            stones = np.zeros((C.SIZE_Y, C.SIZE_X), np.int32)
            walls = np.zeros((C.SIZE_Y, C.SIZE_X), np.int32)

            tmp = np.zeros((C.SIZE_Y, C.SIZE_X), dtype=self.agent.glyphs.dtype)
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    if dy != 0 or dx != 0:
                        stones += utils.isin(utils.translate(level.objects, dy, dx, out=tmp), G.STONE)
                        walls += utils.isin(utils.translate(level.objects, dy, dx, out=tmp), G.WALL)

            prio += (is_on_door & (stones > 3)) * 250
            prio += (np.stack([utils.translate(level.walkable, y, x, out=tmp).astype(np.int32)
                               for y, x in [(1, 0), (-1, 0), (0, 1), (0, -1)]]).sum(0) <= 1) * 250
            prio[(stones == 0) & (walls == 0)] = -np.inf

            if recheck_corridor_end and self._corridor_end_needs_recheck(level):
                prio[self.agent.blstats.y, self.agent.blstats.x] = 0
            prio[~level.walkable | (dis == -1)] = -np.inf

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
                dis = distances()
                to_explore = (to_visit | to_search) & (dis != -1)

                dynamic_search_fallback = False
                if not to_explore.any():
                    dynamic_search_fallback = True
                else:
                    if prefer_less_searched and not (to_visit & to_explore).any():
                        # SEARCH can reveal an adjacent secret door or corridor
                        # (NetHack 3.6.7 detect.c:1723-1747). Cover eligible
                        # stances before repeatedly searching the same spot.
                        searched = self.agent.current_level().search_count
                        to_explore &= searched == searched[to_explore].min()
                    closest = (dis == dis[to_explore].min()) & to_explore
                    if prefer_unsearched_exterior and not (to_visit & to_explore).any():
                        level = self.agent.current_level()
                        if not level.get_stairs(down=True):
                            closest = _rank_unsearched_exterior(level, dis, to_explore, closest)
                    if prefer_unvisited_openings:
                        level = self.agent.current_level()
                        # display.c:1733-1742 uses S_ndoor for a broken door
                        # or an empty doorway. Include both at the same cost.
                        openings = (closest & to_visit & ~level.was_on
                                    & utils.isin(level.objects, G.DOOR_OPENED, (SS.S_ndoor,)))
                        if openings.any():
                            closest = openings
                    nonzero_y, nonzero_x = closest.nonzero()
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

                if (recheck_entrance_arrival and (target_y, target_x) != (self.agent.blstats.y, self.agent.blstats.x)
                        and self._search_entrance_arrival_wall()):
                    return  # Let the normal scheduler reassess after injury or a condition change.

                if recheck_entrance_corridor:
                    agent = self.agent
                    level = agent.current_level()
                    here = agent.blstats.y, agent.blstats.x
                    if (target_y, target_x) != here:
                        # detect.c:1723–1747. Reconsider the adjacent terrain
                        # and visible threats after each bounded search input.
                        while self._corridor_end_needs_recheck(level):
                            hp = agent.blstats.hitpoints
                            agent.log('ENTRANCE corridor recheck before leaving a searched dead end')
                            agent.search(strategic_owned=True)
                            if agent.blstats.hitpoints < hp:
                                return

                with self.agent.env.debug_tiles(to_explore, color=(0, 0, 255, 64)):
                    self.agent.go_to(target_y, target_x, fast=fast_go_to,
                                     replan_on_blocker=replan_on_blocker,
                                     step_via=self._sleep_trap_egress if preserve_sleep_trap_egress else None,
                                     debug_tiles_args=dict(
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
