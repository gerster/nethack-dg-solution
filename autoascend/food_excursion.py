"""Opt-in finite resupply before another empty-pack training search.

Public observations only. Finite level stock: NetHack3.6.7 mklev.c:870-879.
This is an experimental acquisition/return task, not a new training XL target.
"""
from . import jf_config, utils
from .exceptions import AgentPanic
from .glyph import G, Hunger
from .strategy import Strategy


class FoodExcursion:
    def __init__(self, logic):
        self.logic = logic
        self.agent = logic.agent
        self.pending = False
        self.phase = 'idle'
        self.home = self.entry = None
        self.start_hp = None
        self.reason = None
        self.food_seen = False

    def eligible(self):
        a, gl = self.agent, self.logic
        b = a.blstats
        return (jf_config.HUNGER_FOOD_EXCURSION and self.phase == 'idle' and
                gl.milestone.name == 'BE_ON_FIRST_LEVEL' and not gl.dive.diving and
                # A public stair visit (for example, leaving a pet) does not
                # establish that the level's finite food was explored or used.
                # The task's done phase, not map membership, prevents repeats.
                a.current_level().key() == (0, 1) and
                b.hunger_state == Hunger.HUNGRY and b.hitpoints == b.max_hitpoints and
                b.prop_mask == 0 and not any(a.last_observation['misc']) and
                not a.edible_carried_food() and
                not (a.monster_tracker.monster_mask & ~a.monster_tracker.peaceful_monster_mask).any() and
                utils.isin(a.current_level().objects, G.STAIR_DOWN).any())

    def request_search(self, owner):
        # No BFS/RNG work in candidate selection. Navigation binds a real route
        # only after the outer Strategy preemption has unwound the search.
        if owner == 'open_visit_search' and self.eligible():
            self.pending = True
            return True
        return False

    def observe(self):
        """Latch acquisition before a higher-priority meal can consume it."""
        if self.phase not in ('descent', 'forage', 'return'):
            return
        a = self.agent
        if a.edible_carried_food():
            self.food_seen = True
        if self.reason is None:
            b = a.blstats
            if self.food_seen:
                self.reason = 'food'
            elif b.prop_mask:
                self.reason = 'condition'
            elif b.hitpoints < self.start_hp:
                self.reason = 'damage'
            elif b.hunger_state >= Hunger.WEAK:
                self.reason = 'weak'
            elif b.hunger_state < Hunger.HUNGRY:
                self.reason = 'hunger_resolved'

    def finish(self, outcome):
        self.agent.log(f'FOOD excursion {outcome}: reason={self.reason}, food_seen={self.food_seen}')
        self.pending = False
        self.phase = 'done'  # One finite task; never re-harvest or spin on a failed route.

    def stopped(self):
        self.observe()
        return self.reason is not None

    def bind_entry(self):
        if self.entry is None:
            # Agent.move records both endpoints of the actual public stair use.
            for pos, destination in self.agent.current_level().stair_destination.items():
                if destination == ((0, 1), self.home):
                    self.entry = pos
                    break
        return self.entry is not None

    def navigate(self, target, stop):
        a = self.agent

        @Strategy.wrap
        def walk():
            yield True
            a.go_to(*target)

        walk().preempt(a, [a.fight2()]).preempt(a, [a.emergency_strategy()]).until(a, stop).run()

    @Strategy.wrap
    def strategy(self):
        a = self.agent
        if not jf_config.HUNGER_FOOD_EXCURSION or self.phase == 'done':
            yield False
        if self.phase == 'idle' and (not self.pending or not self.eligible()):
            self.pending = False
            yield False
        # Complete the current public command/menu before replacing its owner.
        if any(a.last_observation['misc']):
            yield False
        yield True

        try:
            if self.phase == 'idle':
                self.pending = False
                self.phase = 'descent'
                self.start_hp = a.blstats.hitpoints
                dis = a.bfs()
                routes = sorted((int(dis[y, x]), int(y), int(x)) for y, x in
                                zip(*utils.isin(a.current_level().objects, G.STAIR_DOWN).nonzero())
                                if dis[y, x] >= 0)
                if not routes:
                    self.finish('no_public_route')
                    return
                distance, y, x = routes[0]
                self.home = (y, x)
                a.log(f'FOOD excursion starts: home={self.home}, distance={distance}')

            if a.current_level().key() not in ((0, 1), (0, 2)):
                self.finish('offlevel')
                return
            if self.logic.dive.diving or self.logic.milestone.name != 'BE_ON_FIRST_LEVEL':
                self.finish('normal_route_changed')
                return

            if self.phase == 'descent':
                if a.current_level().key() == (0, 1):
                    self.navigate(self.home, self.stopped)
                    if self.stopped():
                        self.finish('cancelled_before_descent')
                        return
                    if (a.blstats.y, a.blstats.x) != self.home:
                        self.finish('descent_route_failed')
                        return
                    a.move('>')
                if a.current_level().key() != (0, 2) or not self.bind_entry():
                    self.finish('unbound_entry')
                    return
                self.phase = 'forage'
                a.log(f'FOOD excursion entered D2: entry={self.entry}')

            if self.phase == 'forage':
                if not self.stopped():
                    (a.exploration.explore1(None, check_altar_alignment=False)
                     .preempt(a, [a.inventory.gather_items()])
                     .preempt(a, [a.fight2()])
                     .preempt(a, [a.emergency_strategy()])
                     .until(a, lambda: self.stopped() or a.current_level().key() != (0, 2))).run()
                self.reason = self.reason or 'exploration_finished'
                self.phase = 'return'
                a.log(f'FOOD excursion returning: reason={self.reason}')

            if self.phase == 'return':
                if a.current_level().key() == (0, 2):
                    self.navigate(self.entry, lambda: a.current_level().key() != (0, 2))
                    if a.current_level().key() == (0, 2) and (a.blstats.y, a.blstats.x) == self.entry:
                        a.move('<')
                self.finish('returned_D1' if a.current_level().key() == (0, 1) else 'return_failed')
        except AgentPanic:
            if a.current_level().key() == (0, 2) and self.entry is not None and self.phase != 'return':
                self.reason = 'route_failure'
                self.phase = 'return'
                a.log('FOOD excursion recovering toward entry')
            else:
                self.finish('route_failure')
            raise
