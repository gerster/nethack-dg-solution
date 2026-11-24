"""Bounded public-state Sokoban prize approach (experimental, default off).

Reward targets: BotHack sokoban.clj:346-360; NetHack3.6.7
 dat/sokoban.des:525-536,626-630. Acquisition authority remains invent.c:841-858.
Each advance returns to arbitration after one operation; a zero-time explicit
lock probe may precede one existing guarded unlock operation.
"""
from nle import nethack as nh
from .exceptions import RouteUnavailable
from .glyph import G, SS
from . import utils, jf_config
from .door_reach import zoo_entry_ready


class PrizeApproach:
    TARGETS = {'soko-4a': ((14, 42), (16, 42), (18, 42)),
               'soko-4b': ((13, 42), (15, 42), (17, 42))}
    ENTRIES = {'soko-4a': (16, 49), 'soko-4b': (15, 49)}
    # Zoo rows plus west prize closets, not the northern puzzle corridor.
    # NetHack3.6.7 dat/sokoban.des:529,630; public offset (y+3,x+26).
    REWARD_ROWS = {'soko-4a': (13, 19), 'soko-4b': (12, 18)}

    def __init__(self, logic):
        self.logic = logic
        self.binding = None
        self.visited = set()
        self.target = None

    def advance(self):
        if not (jf_config.SOKO_DIAGONAL_DOORS and jf_config.SOKO_ZOO_READY):
            return 'deferred_configuration'
        a = self.logic.agent
        lv = a.current_level()
        tag = getattr(self.logic, '_bh_tags', {}).get(lv.key())
        binding = (lv.key(), tag)
        if lv.key() != (4, 1) or tag not in self.TARGETS:
            return 'inactive'
        if binding != self.binding:
            self.binding = binding
            self.visited.clear()
            self.target = None
        obs = a.last_observation
        if (obs is None or any(obs['misc']) or
                int(obs['blstats'][nh.NLE_BL_CONDITION]) or
                not getattr(a.env, 'native_interface_enabled', False) or
                a.env.native_request()['kind'] != 'command'):
            return 'deferred_ui'
        if utils.any_in(lv.objects, G.TRAPS):
            return 'deferred_puzzle'
        here = (int(a.blstats.y), int(a.blstats.x))
        # Existing higher-priority underfoot pickup owns acquisition. A visit
        # never means prize success, and retry counts never count as visits.
        if here in self.TARGETS[tag] and here not in self.visited:
            a.inventory.get_items_below_me()
            # LOOK can be interrupted. Never record a visit from stale state.
            if a.current_level() is lv and (int(a.blstats.y), int(a.blstats.x)) == here:
                if not self.logic._soko_prize_below(lv):
                    self.visited.add(here)
            return 'inspecting_prize'
        left = [p for p in self.TARGETS[tag] if p not in self.visited]
        if not left:
            return 'visited_all'
        bfs = a.bfs()
        # BotHack's reward predicate admits ANY unvisited square, not the
        # first list entry. Use the existing guarded BFS, never a new hazard
        # mask or a direct movement command. Keep current intent on cost ties.
        reachable = [p for p in left if bfs[p] != -1]
        if reachable:
            self.target = min(reachable, key=lambda p: (bfs[p], p != self.target, p))
            a.go_to(*self.target, max_steps=1)
            return 'moving_to_prize'
        if self.target not in left:
            self.target = left[0]
        entry = self.ENTRIES[tag]
        ymin, ymax = self.REWARD_ROWS[tag]
        inside = ymin <= here[0] <= ymax and 42 <= here[1] <= entry[1]

        # A corpse can obscure the entrance glyph. Use remembered open
        # terrain and the current walking graph to reach the threshold while
        # the closet doors are still out of reach (sokoban.des:525-529,626-630).
        if lv.objects[entry] in G.DOOR_OPENED | {SS.S_ndoor}:
            waypoint = entry if not inside else None
            if here == entry:
                waypoint = (entry[0], entry[1] - 1)
            if waypoint is not None and a.walking_bfs()[waypoint] > 0:
                try:
                    a.go_to(*waypoint, max_steps=1, replan_on_blocker=True)
                except RouteUnavailable:
                    return 'deferred_route'
                return 'moving_to_prize'

        def stances_for(door):
            return [(y, x) for y in range(door[0]-1, door[0]+2)
                    for x in range(door[1]-1, door[1]+2)
                    if (y, x) != door and 0 <= y < bfs.shape[0]
                    and 0 <= x < bfs.shape[1] and bfs[y, x] != -1
                    and (door != entry or x > entry[1])]

        if not inside and a.glyphs[entry] in G.DOOR_CLOSED:
            door = entry
        else:
            frontiers = []
            for goal in left:
                candidate = (goal[0], 43)
                if a.glyphs[candidate] not in G.DOOR_CLOSED:
                    continue
                adjacent = max(abs(here[0]-candidate[0]), abs(here[1]-candidate[1])) == 1
                stances = stances_for(candidate)
                if adjacent or stances:
                    cost = 0 if adjacent else min(int(bfs[p]) for p in stances)
                    frontiers.append((cost, goal != self.target, goal, candidate))
            if not frontiers:
                return 'deferred_route'
            _, _, self.target, door = min(frontiers)
        if not zoo_entry_ready(a, door):
            start = int(a.blstats.time)
            try:
                a.search()
            finally:
                # Count observed time, including interrupted operations.
                delta = max(0, int(a.blstats.time) - start)
                self.logic._zoo_wait = getattr(self.logic, '_zoo_wait', 0) + delta
            return 'waiting_ready'
        if max(abs(here[0]-door[0]), abs(here[1]-door[1])) == 1:
            # A zero-turn explicit OPEN is a fresh lock probe, not a stale
            # intent held across outer-arbitration turns. lock.c:660-714.
            before = (lv, here, int(a.blstats.time))
            opened = a.open_door(*door, explicit=True)
            obs = a.last_observation
            fresh = (a.current_level() is before[0]
                     and (int(a.blstats.y), int(a.blstats.x)) == before[1]
                     and int(a.blstats.time) == before[2]
                     and obs is not None and not any(obs['misc'])
                     and not int(obs['blstats'][nh.NLE_BL_CONDITION])
                     and a.env.native_request()['kind'] == 'command')
            if (not opened and fresh and a.glyphs[door] in G.DOOR_CLOSED
                    and (a.message or '').strip() == 'This door is locked.'
                    and zoo_entry_ready(a, door)):
                # Existing native-safe quiet unlock/KICK owns its own guards.
                # Any exception loses no pending lock fact: next time OPEN
                # probes afresh, so a lost unlock receipt cannot relock it.
                a.kick(*door)
                return 'unlock_or_kick'
            return 'opening'
        stances = stances_for(door)
        if not stances:
            return 'deferred_route'
        stance = min(stances, key=lambda p: (bfs[p], p))
        a.go_to(*stance, max_steps=1)
        return 'moving_to_door'
