"""Bounded public-state Sokoban prize approach (experimental, default off).

Reward targets: BotHack sokoban.clj:346-360; NetHack3.6.7
 dat/sokoban.des:525-536,626-630. Acquisition authority remains invent.c:841-858.
Each advance issues at most one existing safe operation and returns to arbitration.
"""
from nle import nethack as nh
from .glyph import G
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
        self.unlock_next = None
        self.unlock_binding = None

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
            self.target = self.unlock_next = None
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
        signature = (here, int(a.blstats.time))
        if self.unlock_binding != signature:
            self.unlock_next = None
        left = [p for p in self.TARGETS[tag] if p not in self.visited]
        if not left:
            return 'visited_all'
        if self.target not in left:
            self.target = left[0]
        bfs = a.bfs()
        if bfs[self.target] != -1:
            self.unlock_next = None
            a.go_to(*self.target, max_steps=1)
            return 'moving_to_prize'
        entry = self.ENTRIES[tag]
        # Prefer the entrance until inside; then the target closet's door.
        ymin, ymax = self.REWARD_ROWS[tag]
        inside = ymin <= here[0] <= ymax and 42 <= here[1] <= entry[1]
        door = (self.target[0], 43) if inside else entry
        if a.glyphs[door] not in G.DOOR_CLOSED:
            self.unlock_next = None
            # An opened entrance is no longer the frontier. Approach the
            # chosen closet through ordinary guarded movement instead.
            door = (self.target[0], 43)
            if a.glyphs[door] not in G.DOOR_CLOSED:
                return 'deferred_route'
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
            if self.unlock_next == door:
                # Clear BEFORE submitting: a lost unlock receipt must lead to
                # a fresh OPEN, never blindly reapply and relock the door.
                self.unlock_next = None
                a.kick(*door)
                return 'unlock_or_kick'
            self.unlock_next = None
            opened = a.open_door(*door)
            if not opened and 'locked' in (a.message or '').lower():
                self.unlock_next = door
                self.unlock_binding = ((int(a.blstats.y), int(a.blstats.x)), int(a.blstats.time))
            return 'opening'
        self.unlock_next = None
        stances = [(y, x) for y in range(door[0]-1, door[0]+2)
                   for x in range(door[1]-1, door[1]+2)
                   if (y, x) != door and 0 <= y < bfs.shape[0]
                   and 0 <= x < bfs.shape[1] and bfs[y, x] != -1
                   and (door != entry or x > entry[1])]
        if not stances:
            return 'deferred_route'
        stance = min(stances, key=lambda p: (bfs[p], p))
        a.go_to(*stance, max_steps=1)
        return 'moving_to_door'
