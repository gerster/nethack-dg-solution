"""Public stair goals selected by Decision1, guarded one-operation execution.

NetHack3.6.7 do.c:940-946,1095-1137 requires the actual staircase and can
refuse traversal; only an observed level change proves traversal. Reuse existing
Agent.go_to/max_steps and move guards, never infer a hidden destination.
"""
import hashlib
import json
from .glyph import G
from .level import Level
from .strategy import Strategy
from . import jf_config
from .movement_admission import retreat_rest_blocks


class CalmNavigation:
    def __init__(self, logic):
        self.logic = logic
        self.agent = logic.agent
        self.goal = None
        self.last_receipt = None
        self.floor_objective = None

    def _inventory_token(self):
        items = [(self.agent.inventory.items.get_letter(i), i.text, int(i.count))
                 for i in self.agent.inventory.items]
        return hashlib.sha256(json.dumps(items).encode()).hexdigest()

    def floor_target(self):
        """Public lease only; never route back after an emergency level change."""
        goal = self.floor_objective
        current = tuple(map(int, self.agent.current_level().key()))
        if (goal is None or tuple(goal['level']) != current or
                current[0] == Level.SOKOBAN or
                goal['milestone'] != getattr(self.logic, 'milestone', None)):
            self.floor_objective = None
            return None
        return current

    def _own_floor(self):
        self.floor_objective = dict(level=list(map(int, self.agent.current_level().key())),
                                    milestone=getattr(self.logic, 'milestone', None))

    @Strategy.wrap
    def release_floor(self):
        yield self.logic._calm_policy.ready() and self.floor_target() is not None
        self.floor_objective = None
        self.agent.log('CALM_NAVIGATION progression released_to_legacy')

    def context(self):
        a = self.agent
        lv = a.current_level()
        return dict(goal=self.goal, last_receipt=self.last_receipt,
                    floor_objective=(dict(level=list(self.floor_target()),
                        continuation="Native local exploration on this floor; legacy return target suspended")
                        if self.floor_target() is not None else None),
                    branch_id_legend={str(k):v for k,v in Level.dungeon_names.items()},
                    known_walkable_tiles=int(lv.walkable.sum()),
                    visited_known_tiles=int((lv.walkable & lv.was_on).sum()),
                    last_public_prayer_turn=(int(a.last_prayer_turn) if a.last_prayer_turn is not None else None),
                    public_prayer_failed=bool(a.prayer_failed),
                    carried_nutrition_estimate=int(a.inventory.carried_nutrition()),
                    uncertainty='Visited fraction is only of known terrain; unknown food/destinations are not guaranteed.')

    def proposals(self, *, walk_only=False, include_sokoban=False):
        a = self.agent
        lv = a.current_level()
        if lv.dungeon_number == Level.SOKOBAN and not include_sokoban:
            return []
        dis = a.walking_bfs() if walk_only else a.bfs()
        out = []
        for (y, x), destination in sorted(lv.get_stairs(all=True).items()):
            y, x = int(y), int(x)
            glyph = int(lv.objects[y, x])
            direction = '<' if glyph in G.STAIR_UP else '>' if glyph in G.STAIR_DOWN else None
            # do.c:1129-1137: climbing from the first level can end the game.
            if (direction is None or (direction == '<' and (lv.key() == (0, 1)
                    or int(a.blstats.carrying_capacity) > 1)) or dis[y, x] < 0):
                continue
            if retreat_rest_blocks(a,direction,y,x):
                continue
            out.append(dict(origin=list(map(int, lv.key())), target=[y, x], glyph=glyph,
                            direction=direction, distance=int(dis[y, x]),
                            known_destination=list(map(int, destination[0])) if destination is not None else None))
        return out

    def candidates(self):
        values = [(f'navigate_stair_{p["target"][0]}_{p["target"][1]}',
                 'Travel to and try this observed staircase. Actual traversal retains the destination as a local exploration objective until explicit release, emergency level change or milestone change. Unknown destination stays UNKNOWN; deeper travel can increase danger. '
                 +json.dumps(p, sort_keys=True), self.select(p)) for p in self.proposals()]
        if self.floor_target() is not None and not jf_config.DECISION1_STRATEGIC_PROGRESSION:
            values.append(('release_shared_progression',
                'Release the shared floor objective and resume the legacy milestone route, which may return to a prior training floor.',
                self.release_floor()))
        return values

    def _current(self, goal):
        a = self.agent
        if list(map(int, a.current_level().key())) != goal['origin']:
            return False
        y, x = goal['target']
        return (not retreat_rest_blocks(a,goal['direction'],y,x)
                and int(a.current_level().objects[y, x]) == goal['glyph']
                and self._inventory_token() == goal['inventory_token']
                and int(a.bfs()[y, x]) >= 0)

    def _receipt(self, status, before, goal):
        a = self.agent
        self.last_receipt = dict(status=status, goal=goal, before=before,
                                 after=dict(level=list(map(int, a.current_level().key())),
                                            position=[int(a.blstats.y), int(a.blstats.x)],
                                            turn=int(a.blstats.time)), message=a.message)
        a.log('CALM_NAVIGATION receipt '+json.dumps(self.last_receipt, sort_keys=True))

    @Strategy.wrap
    def select(self, proposal):
        # Fresh cached destination, stance and distance must still be offered.
        if not self.logic._calm_policy.ready() or proposal not in self.proposals():
            yield False
        yield True
        self.goal = dict(proposal, inventory_token=self._inventory_token(),
                         shared_snapshot=self.logic._calm_policy.active_snapshot)
        self.advance()

    @Strategy.wrap
    def resume(self):
        if self.goal is None or not self.logic._calm_policy.ready():
            yield False
        if not self._current(self.goal):
            goal = self.goal
            self.goal = None
            self._receipt('invalidated_no_input', None, goal)
            yield False
        yield True
        self.advance()

    def advance(self):
        a = self.agent
        goal = self.goal
        # Parent owner gates native readiness, calmness and emergency priority.
        if goal is None or not self.logic._calm_policy.ready() or not self._current(goal):
            return
        before = dict(level=list(map(int, a.current_level().key())),
                      position=[int(a.blstats.y), int(a.blstats.x)], turn=int(a.blstats.time))
        y, x = goal['target']
        if (int(a.blstats.y), int(a.blstats.x)) != (y, x):
            displacement_epoch = getattr(a,'_public_displacement_epoch',0)
            steps = a.step_count
            a.go_to(y, x, max_steps=1)
            status = 'approach_operation' if a.step_count > steps else 'blocked_no_input'
            if getattr(a,'_public_displacement_epoch',0) != displacement_epoch:
                status = 'unexpected_public_displacement'
                self.goal = None
                self.logic._calm_policy.executor_status = 'deferred_public_displacement'
                self.logic._calm_policy.last_turn = int(a.blstats.time)-10
            if (status == 'approach_operation'
                    and list(map(int, a.current_level().key())) == before['level']
                    and [int(a.blstats.y), int(a.blstats.x)] == before['position']):
                status = 'approach_no_displacement'
                self.goal = None
                self.logic._calm_policy.executor_status = 'deferred_no_displacement'
            if status == 'blocked_no_input':
                self.goal = None
            elif list(map(int, a.current_level().key())) != goal['origin']:
                status = 'unexpected_level_change_while_approaching'
                self.goal = None
                self.logic._calm_policy.last_turn = int(a.blstats.time) - 10
        else:
            # Exactly one command; no pet wait or unverified stair retry loop.
            # Commit the observed result before arrival callbacks can take over.
            with a.atom_operation():
                a.move(goal['direction'], allow_stair_refusal=True)
                crossed = list(map(int, a.current_level().key())) != goal['origin']
                self.goal = None
                if crossed:
                    if (jf_config.DECISION1_STRATEGIC_PROGRESSION and
                            a.current_level().dungeon_number == Level.SOKOBAN):
                        from .global_logic import Milestone
                        self.logic.milestone = Milestone.SOLVE_SOKOBAN
                        self.logic._shared_soko_search = False
                    self._own_floor()
                    self.logic._calm_policy.last_turn = int(a.blstats.time) - 10
                status = ('traversed_observed_level_change' if crossed
                          else 'stair_refused_or_no_level_change')
                self._receipt(status, before, goal)
            return
        self._receipt(status, before, goal)
