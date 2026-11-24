"""Bounded native route/exploration skills without the legacy tour policy.

Stair admission/commands reuse CalmNavigation's public source-backed physical
guards (NetHack3.6.7 do.c:940-946,1095-1137). No XP/training destination gate.
"""
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
import hashlib

from nle import nethack as nh

from autoascend import jf_config, utils
from autoascend.calm_navigation import CalmNavigation
from autoascend.combat.disengage import goldless_oracle_leprechaun, separation
from autoascend.combat.monster_utils import has_active_attack
from autoascend.dive_logic import ARRIVAL_RETREAT_REST
from autoascend.exceptions import RouteUnavailable
from autoascend.floor_access import floor_access_blocker
from autoascend.glyph import G, Hunger, MON
from autoascend.global_logic import Milestone
from autoascend.level import Level
from autoascend.strategy import Strategy
from escalation import has_ranged_attack
from .loot import boundary, digest, public_binding


# Native search weights include -1 - 2 * requested_searches**2 on ordinary walls.
FRONTIER_SEARCH_PRIORITY = -450
SEARCH_RECOVERY_REQUESTS = 40
SEARCH_THREAT_RADIUS = 6
ENTRANCE_PROBE_DISTANCE = 8
STAIR_BLOCKER_MEMORY_TURNS = 12
MINES_ROUND_TRIP_BACKOFF = 40
STAIR_SEARCH_RECHECK_TURNS = 40


@dataclass(frozen=True)
class RouteOperation:
    id: str
    kind: str
    target: tuple | None
    direction: str | None
    destination: tuple | None
    binding: str
    distance: int | None = None

    def public(self):
        return asdict(self)


def repeated_return(operations, traversals, current, *, safe_frontier=False):
    """Defer a third immediate crossing of the same stair if progress is offered."""
    if len(traversals) < 2:
        return None
    outbound, inbound = traversals[-2:]
    if not all(receipt.get('selected_stair_traversal') is True for receipt in (outbound, inbound)):
        return None
    arrival = inbound['after']
    if (current['here'] != arrival['here'] or current['turn'] != arrival['turn']
            or outbound['before']['here'][:2] != arrival['here'][:2]
            or outbound['after']['here'] != inbound['before']['here']
            or outbound['after']['turn'] != inbound['before']['turn']):
        return None
    return_level = tuple(inbound['before']['here'][:2])
    alternatives = ('stair', 'explore', 'search_frontier') if safe_frontier else ('stair', 'explore')
    for operation in operations.values():
        if (operation.kind == 'stair' and operation.distance == 0 and operation.destination == return_level
                and any(other.id != operation.id and other.kind in alternatives
                        for other in operations.values())):
            return operation.id
    return None


def recent_mines_round_trip(operations, traversals, current):
    """Give a safe main-floor frontier time to run after an immediate round trip."""
    mines = Level.GNOMISH_MINES, 1
    dungeon, depth = current['here'][:2]
    # dungeon.def:19 places the Mines connector on main DL2–4.
    if dungeon != Level.DUNGEONS_OF_DOOM or not 2 <= depth <= 4 or 'search_frontier' not in operations:
        return None
    for outbound, inbound in reversed(list(zip(traversals, traversals[1:]))):
        if not all(receipt.get('selected_stair_traversal') is True for receipt in (outbound, inbound)):
            continue
        origin, branch, landing = outbound['before'], inbound['before'], inbound['after']
        # do.c:940–946,1095–1141. Use the verified landing and return,
        # plus the command boundary of the immediate reversal.
        if (origin['here'] != landing['here'] or landing['here'][:2] != current['here'][:2]
                or outbound['after']['here'] != branch['here']
                or outbound['after']['turn'] != branch['turn']
                or tuple(branch['here'][:2]) != mines
                or not 1 <= current['turn'] - landing['turn'] <= MINES_ROUND_TRIP_BACKOFF):
            continue
        return next((op.id for op in operations.values() if op.direction == '>'
                     and op.destination == mines and op.target == tuple(landing['here'][-2:])), None)
    return None


def oracle_return_to_defer(operations, oracle_level):
    """While seeking the entrance, keep exploration and possible entrances."""
    # NetHack3.6.7 dat/dungeon.def:22-24, as in GlobalLogic.go_to_sokoban.
    if not any(op.kind in ('explore', 'search_frontier') or (op.direction == '<' and
               (op.destination is None or op.destination[0] == Level.SOKOBAN))
               for op in operations.values()):
        return None
    return next((op.id for op in operations.values()
                 if op.direction == '<' and op.destination == oracle_level), None)


def sokoban_plan(level, entrance, operations, graph, *, inferred_entrance=None, unmapped_upstairs_only=False):
    """Pick the next admitted step using only observed stair links."""
    entered = [tuple(floor['level']) for floor in graph if any(
        stair['destination'] and stair['destination'][0] == Level.SOKOBAN for stair in floor['stairs'])]
    if entrance is None:
        entrance = min(entered) if entered else inferred_entrance
    if entrance is None:
        # dungeon.def:22-24 puts Sokoban's up branch on Dl6 through Dl10.
        # A known regular return distinguishes the untried up staircase.
        if (not jf_config.DECISION1_EXTRA_UP_SOKOBAN or level[0] != Level.DUNGEONS_OF_DOOM
                or not 6 <= level[1] <= 10):
            return None
        earlier = [level[0], level[1] - 1]
        main_return = any(stair['destination'] == earlier for floor in graph if tuple(floor['level']) == level
                          for stair in floor['stairs'])
        unknown_up = [op for op in operations.values()
                      if op.kind == 'stair' and op.direction == '<' and op.destination is None]
        if main_return and len(unknown_up) == 1:
            return dict(operation=unknown_up[0].id, entrance_level=list(level), verified_stair=False)
        return None
    stairs = sorted((op for op in operations.values() if op.kind == 'stair'),
                    key=lambda op: (op.distance, op.id))

    def plan(operation, verified):
        return dict(operation=operation, entrance_level=list(entrance), verified_stair=verified)

    if level == entrance:
        branch = next((op for op in stairs if op.destination and op.destination[0] == Level.SOKOBAN), None)
        if branch is not None:
            return None if unmapped_upstairs_only else plan(branch.id, True)
        known_oracle_return = any(stair['destination'] == [entrance[0], entrance[1] - 1]
                                  for floor in graph if tuple(floor['level']) == entrance
                                  for stair in floor['stairs'])
        unknown_up = [op for op in stairs if op.direction == '<' and op.destination is None]
        if unknown_up:
            probe = unknown_up[0]
            # dungeon.def:22-24 fixes the branch floor once the Oracle is
            # known. A fall can leave both upstairs links unverified.
            two_candidates = ((entrance == inferred_entrance or jf_config.DECISION1_SHORT_ENTRANCE_ASCENT)
                              and len(unknown_up) == 2 and probe.distance <= ENTRANCE_PROBE_DISTANCE)
            if two_candidates or (known_oracle_return and not unmapped_upstairs_only):
                return plan(probe.id, False)
        if unmapped_upstairs_only:
            return None
        explore = next((op for op in ('explore_floor', 'search_frontier') if op in operations), None)
        return plan(explore, False) if explore else None

    # Reverse the recorded edges to price the remaining crossings. Do not
    # route through the current floor again using a stair that failed admission.
    predecessors = defaultdict(set)
    for floor in graph:
        origin = tuple(floor['level'])
        if origin == level:
            continue
        for stair in floor['stairs']:
            if stair['destination']:
                predecessors[tuple(stair['destination'])].add(origin)
    distances = {entrance: 0}
    frontier = deque([entrance])
    while frontier:
        destination = frontier.popleft()
        for origin in predecessors[destination]:
            if origin not in distances:
                distances[origin] = distances[destination] + 1
                frontier.append(origin)
    reachable = [op for op in stairs if op.destination in distances]
    if reachable:
        step = min(reachable, key=lambda op: distances[op.destination])
        return plan(step.id, True)

    # When the recorded graph is incomplete, suggest one forward stair.
    # An unknown staircase is a probe and requires the model to select it.
    if level[0] == entrance[0]:
        direction = '>' if level[1] < entrance[1] else '<'
        step = next((op for op in stairs if op.direction == direction and
                     (op.destination is None or (op.destination[0] == entrance[0] and
                      abs(op.destination[1] - entrance[1]) < abs(level[1] - entrance[1])))), None)
        if step is not None:
            return plan(step.id, step.destination is not None)
    return None


class NavigationAdapter:
    def __init__(self, agent, loot, journal):
        self.agent, self.loot, self.journal = agent, loot, journal
        self.physical = CalmNavigation(agent.global_logic)
        self.no_input = set()
        self.pending_stair = None
        self.traversals = []
        self.last_observed_level = None
        self.no_effect = set()
        self.exploring = False
        self.owns_route_transaction = False
        self.escape_return = None
        self.shop_stair_blocker = None
        self.abandoned_sokoban_exit_started = False
        self.entrance_ascent_attempts = set()

    def _remember_shop_stair_blocker(self, operation, path):
        a = self.agent
        if a.walking_bfs()[operation.target] >= 0:
            return
        # A shopkeeper may stand just inside the entrance (shk.c:3899-3919).
        # Bind the observed occupant to the now unreachable selected route.
        blockers = [pos for pos in path[2:] if a.glyphs[pos] in G.SHOPKEEPER
                    and a.monster_tracker.peaceful_monster_mask[pos]]
        if len(blockers) == 1:
            pos = tuple(map(int, blockers[0]))
            level = a.current_level()
            # Reuse the detour at the planning boundary once per observed
            # choke point. A later return gets to reassess the actual shop.
            attempted = level.__dict__.setdefault('_shop_stair_detours_attempted', set())
            if pos in attempted:
                return
            attempted.add(pos)
            self.shop_stair_blocker = level.key(), pos, int(a.blstats.time)
            self.journal(dict(event='shop_stair_blocker_observed', stair=operation.id,
                              blocker=list(pos), boundary=boundary(a)))

    def _defer_occluded_shop_routes(self, stairs):
        if self.shop_stair_blocker is None:
            return stairs
        a = self.agent
        floor, pos, seen = self.shop_stair_blocker
        b = a.blstats
        if (floor != a.current_level().key() or b.time - seen >= STAIR_BLOCKER_MEMORY_TURNS
                or any(a.glyphs[p] in G.SHOPKEEPER for p in a.neighbors(*pos, shuffle=False))):
            self.shop_stair_blocker = None
            return stairs
        if (b.prop_mask or a.monster_tracker.monster_mask[pos] or not self._healthy_for_exploration()
                or self.active_threats()):
            return stairs

        # Losing sight leaves the tile uncertain (vision.c:2783-2804).
        # Test reachability with the remembered square blocked. Execution
        # still uses the ordinary physical graph and its native checks.
        _, (corners, diagonal, squeeze) = a._walking_graph()
        walkable = a._bfs_walkable & ~a.monster_tracker.monster_mask
        diagonal = diagonal.copy()
        walkable[pos] = diagonal[pos] = False
        distances = utils.bfs(int(b.y), int(b.x), walkable=walkable,
                              walkable_diagonally=diagonal, can_squeeze=squeeze, corner_clear=corners)
        detours = [stair for stair in stairs if stair['direction'] != '>' or distances[tuple(stair['target'])] >= 0]
        return detours if any(stair['direction'] == '>' for stair in detours) else stairs

    def remember_escape(self, departed):
        a = self.agent
        level = a.current_level()
        pos = int(a.blstats.y), int(a.blstats.x)
        link = level.stair_destination.get(pos)
        if link is not None and tuple(link[0]) == departed:
            self.escape_return = (level.key(), pos, departed, a.blstats.time + ARRIVAL_RETREAT_REST)

    def _escape_return_to_defer(self, operations, level):
        if self.escape_return is None:
            return None
        arrival, pos, departed, until = self.escape_return
        if level != arrival or self.agent.blstats.time >= until:
            self.escape_return = None
            return None
        returning = next((op for op in operations.values() if op.kind == 'stair'
                          and op.target == pos and op.destination == departed), None)
        if returning is not None and any(op is not returning and op.kind in ('explore', 'search_frontier', 'stair')
                                         for op in operations.values()):
            return returning.id
        return None

    def ready(self):
        return (self.loot.command_ready() and self.loot.oriented()
                and not getattr(self.agent, '_haiku_item_transaction', False))

    def _explore(self, search_frontier=False):
        a = self.agent
        level = a.current_level()
        prefer_less_searched = (search_frontier and jf_config.DECISION1_DL1_SEARCH_COVERAGE
                                and level.key() == (0, 1))
        # dungeon.def:22 places the Oracle on DL5 or deeper. Leave DL1's
        # separate training and exploration rule in charge on the first floor.
        prefer_unsearched_exterior = (
            search_frontier and jf_config.DECISION1_EXTERIOR_SEARCH_COVERAGE
            and level.dungeon_number == Level.DUNGEONS_OF_DOOM and 2 <= level.level_number < 5)
        oracle = a.global_logic.oracle_level
        on_entrance = oracle is not None and level.key() == (Level.DUNGEONS_OF_DOOM, oracle[1] + 1)
        prefer_unvisited_openings = (
            jf_config.DECISION1_ENTRANCE_OPENING_TIE and on_entrance
            and a.blstats.hunger_state < Hunger.WEAK and not a.blstats.prop_mask
            and not self.active_threats()
            and not any(destination[0][0] == Level.SOKOBAN for destination in level.stair_destination.values()))
        return a.exploration.explore1(
            search_prio_limit=FRONTIER_SEARCH_PRIORITY if search_frontier else 0,
            gather_items=False, check_altar_alignment=False, replan_on_blocker=True,
            prefer_less_searched=prefer_less_searched, prefer_unvisited_openings=prefer_unvisited_openings,
            prefer_unsearched_exterior=prefer_unsearched_exterior,
            preserve_sleep_trap_egress=jf_config.DECISION1_SLEEP_TRAP_EGRESS,
            recheck_entrance_corridor=(jf_config.DECISION1_ENTRANCE_CORRIDOR_RECHECK
                                      and on_entrance
                                      and len(level.get_stairs(up=True)) < 2),
            recheck_entrance_arrival=(jf_config.DECISION1_ENTRANCE_ARRIVAL_SEARCH
                                     and on_entrance and self._healthy_for_exploration()),
            recheck_corridor_end=(jf_config.DECISION1_RECHECK_CORRIDOR_END
                                 and level.dungeon_number == Level.DUNGEONS_OF_DOOM
                                 and 2 <= level.level_number <= 4))

    def active_threats(self):
        # Fixed public species mechanics, e.g. NetHack3.6.7 monst.c:1325-1331.
        # A passive attack still matters on contact; native movement vetoes
        # occupied tiles regardless of whether a monster can initiate combat.
        return tuple(sorted((mon.mname, int(y), int(x))
                            for _, y, x, mon, _ in self.agent.get_visible_monsters()
                            if has_active_attack(mon)))

    def _exploration_contacts(self):
        a = self.agent
        b = a.blstats
        if (b.prop_mask or b.hunger_state >= Hunger.WEAK or b.hitpoints * 5 < b.max_hitpoints * 3
                or a._hurt_recently(2)):
            return self.active_threats(), ()

        exact, distant = [], []
        for _, y, x, monster, _ in a.get_visible_monsters():
            if not has_active_attack(monster):
                continue
            name = monster.mname
            flags = int(getattr(monster, 'mflags1', 0))
            distance = max(abs(y - b.y), abs(x - b.x))
            # mon.c:639-672 adjusts and rounds monster speed. Keep space
            # beyond the contact radius using the public species' base speed.
            # muse.c:1089-1094 excludes handless monsters from item attacks.
            movement = max(1, (int(monster.mmove) + 11) // 12)
            if (distance > SEARCH_THREAT_RADIUS + movement and monster.mmove <= 24
                    and flags & MON.M1_NOHANDS and not flags & MON.M1_TPORT
                    and not has_ranged_attack(name)):
                distant.append(name)
            else:
                exact.append((name, int(y), int(x)))
        return tuple(sorted(exact)), tuple(sorted(distant))

    def _healthy_for_exploration(self, *, hunger_limit=Hunger.WEAK):
        a = self.agent
        b = a.blstats
        return (b.hitpoints >= 0.6 * b.max_hitpoints and b.hunger_state < hunger_limit
                and b.time - getattr(a, '_last_retreat_t', -999) >= 100)

    def _stationary_search_count(self):
        a = self.agent
        b = a.blstats
        if (not jf_config.DECISION1_SINGLE_SEARCH_NEAR_THREAT or b.dungeon_number != Level.DUNGEONS_OF_DOOM
                or b.prop_mask or b.hitpoints * 5 > b.max_hitpoints * 2):
            return 5
        # mon.c:1500-1536 and trap.c:2586-2590. Monsters can approach across
        # terrain the hero avoids. allmain.c:374-393 can keep a counted search
        # in native code until the approaching monster is able to attack.
        ward = ((a.inventory.engraving_below_me or '').lower() == 'elbereth' and not a._hurt_recently(1))
        mask = a.monster_tracker.monster_mask & ~a.monster_tracker.peaceful_monster_mask
        for y, x in zip(*mask.nonzero()):
            if max(abs(y - b.y), abs(x - b.x)) > SEARCH_THREAT_RADIUS:
                continue
            glyph = a.glyphs[y, x]
            if not MON.is_monster(glyph):
                continue
            monster = MON.permonst(glyph)
            if not has_active_attack(monster):
                continue
            # monmove.c:164-181. A working ward can stop an approaching
            # melee threat; preserve the short search for other contacts.
            if ward and not a.global_logic.dive._ignores_elbereth(monster) and not has_ranged_attack(monster.mname):
                continue
            self.journal(dict(event='route_search_limited', before=boundary(a),
                              contact=[int(y), int(x)], hp=int(b.hitpoints)))
            return 1
        return 5

    def _oracle_descent(self, level_key, oracle, entrance, operations):
        """Choose one admitted nearby descent while seeking the branch."""
        a = self.agent
        b = a.blstats
        if level_key[0] != Level.DUNGEONS_OF_DOOM or b.prop_mask:
            return None
        # dungeon.def:22-24 places the Oracle on DL5 through DL9, with
        # Sokoban one floor below it. Report the entrance only if known.
        if oracle is None:
            if (not jf_config.DECISION1_ORACLE_SEARCH_DESCENT or not 5 <= level_key[1] <= 9
                    or b.hitpoints < b.max_hitpoints or b.experience_level < 5
                    or not self._healthy_for_exploration()):
                return None
            destination = level_key[0], level_key[1] + 1
            distance_limit = 8
        else:
            if (not jf_config.DECISION1_NEAR_ORACLE_DESCENT or tuple(level_key) != tuple(oracle)
                    or b.hunger_state > Hunger.NOT_HUNGRY or b.hitpoints * 5 < b.max_hitpoints * 2
                    or a._critically_low_hp() or b.time - getattr(a, '_last_retreat_t', -999) < 100):
                return None
            destination = entrance
            distance_limit = 4
        candidates = [op for op in operations.values() if op.kind == 'stair' and op.direction == '>'
                      and op.destination in (None, destination)]
        if len(candidates) != 1 or candidates[0].distance > distance_limit:
            return None
        stair = candidates[0]
        return dict(operation=stair.id, entrance_level=list(entrance) if entrance is not None else None,
                    verified_stair=entrance is not None and stair.destination == entrance)

    def _mines_return_hunger_window(self, allow_fed):
        hunger = self.agent.blstats.hunger_state
        return ((allow_fed and hunger <= Hunger.NOT_HUNGRY)
                or (jf_config.DECISION1_HUNGRY_MINES_RETURN and hunger == Hunger.HUNGRY))

    def _mines_return_to_defer(self, operations, level_key):
        if (not self.traversals or level_key[0] != Level.DUNGEONS_OF_DOOM
                or not self._mines_return_hunger_window(jf_config.DECISION1_RETAIN_MINES_EXIT)):
            return None
        exit_receipt = self.traversals[-1]
        if (exit_receipt.get('selected_stair_traversal') is not True
                or exit_receipt['operation']['direction'] != '<'
                or exit_receipt['before']['here'][0] != Level.GNOMISH_MINES
                or exit_receipt['after']['here'][:2] != level_key):
            return None
        origin = tuple(exit_receipt['before']['here'][:2])
        returning = next((op for op in operations.values()
                          if op.kind == 'stair' and op.direction == '>' and op.destination == origin), None)
        if returning is None:
            return None
        if any(op is not returning and op.kind in ('stair', 'explore', 'search_frontier')
               for op in operations.values()):
            return returning.id
        return None

    def _ready_mines_return(self, level_key, operations):
        a = self.agent
        b = a.blstats
        if (level_key != (Level.GNOMISH_MINES, 1)
                or not self._mines_return_hunger_window(jf_config.DECISION1_READY_MINES_RETURN)
                or b.prop_mask or b.experience_level < 5
                or a.inventory.carried_nutrition()):
            return None
        # do.c:1095-1141. Offer the same admitted upstairs operation already
        # used by normal travel. The recorded link identifies the main route.
        stairs = [op for op in operations.values()
                  if op.kind == 'stair' and op.direction == '<' and 0 <= op.distance <= 20
                  and op.destination is not None and op.destination[0] == Level.DUNGEONS_OF_DOOM]
        if len(stairs) != 1:
            return None
        return dict(operation=stairs[0].id, entrance_level=None, verified_stair=False)

    def _reverse_mines_probe(self, level_key, operations):
        """Treat the first descent as a reversible probe of the public stair graph."""
        a = self.agent
        b = a.blstats
        if (level_key != (Level.GNOMISH_MINES, 1) or not self.traversals
                or b.prop_mask or b.hunger_state > Hunger.NOT_HUNGRY
                or b.hitpoints * 4 < b.max_hitpoints * 3):
            return None

        entry = self.traversals[-1]
        if entry.get('selected_stair_traversal') is not True:
            return None
        source = tuple(entry['before']['here'][:2])
        landing = entry['after']
        # dungeon.def:19 allows the Mines connector on main DL2 through DL4.
        if (source[0] != Level.DUNGEONS_OF_DOOM or not 2 <= source[1] <= 4
                or tuple(landing['here'][:2]) != level_key
                or entry['operation']['direction'] != '>' or entry['operation']['destination'] is not None
                or [int(b.y), int(b.x)] != landing['here'][2:] or b.time - landing['turn'] > 4):
            return None

        # dungeon.def:19 and invent.c:3371-3373. Both stairs look the
        # same. The completed crossing identifies which one branches off.
        main = (Level.DUNGEONS_OF_DOOM, source[1] + 1)
        branch_stair = tuple(entry['before']['here'][2:])
        other = [pos for pos, link in a.levels[source].get_stairs(down=True).items()
                 if pos != branch_stair and (link is None or tuple(link[0]) == main)]
        if len(other) != 1:
            return None

        route = next((op for op in operations.values() if op.kind == 'stair'
                      and op.direction == '<' and op.destination == source and op.distance == 0), None)
        if route is None:
            return None
        return dict(operation=route.id, entrance_level=None, verified_stair=False)

    def semantic_state(self):
        a = self.agent
        return digest(dict(here=boundary(a)['here'], condition=int(a.blstats.prop_mask),
            burden=int(a.blstats.carrying_capacity),
            inventory=[(a.inventory.items.get_letter(i), i.text, int(i.count)) for i in a.inventory.items],
            public_map=hashlib.sha256(a.glyphs.tobytes() + a.current_level().objects.tobytes()
                                      + a.current_level().seen.tobytes()).hexdigest()))

    def _search_recovery(self, operations, binding, semantic):
        a = self.agent
        stairs = [op for op in operations.values() if op.kind == 'stair']
        return_stair = (self._recent_reciprocal_upstairs(stairs)
                        if jf_config.DECISION1_FRONTIER_BEFORE_MAIN_RETURN else None)
        if stairs and return_stair is None:
            if jf_config.DECISION1_FRONTIER_BEFORE_MAIN_RETURN and 'explore_floor' in operations:
                dungeon, depth = a.current_level().key()
                oracle = a.global_logic.oracle_level
                # dungeon.def:22-24 places the entrance one floor below the
                # Oracle. The known return to the previous DL cannot be it.
                if (dungeon == Level.DUNGEONS_OF_DOOM and 6 <= depth <= 10
                        and (oracle is None or depth == oracle[1] + 1)
                        and all(op.direction == '<' and op.destination == (dungeon, depth - 1) for op in stairs)
                        and not any(key[0] == Level.SOKOBAN for key in a.levels)):
                    return 'explore_floor'
            return min(stairs, key=lambda op: (op.direction != '>', op.distance, op.id)).id
        if 'explore_floor' in operations:
            return 'explore_floor'
        if return_stair is not None and 'search_frontier' in operations:
            return 'search_frontier'

        y, x = int(a.blstats.y), int(a.blstats.x)
        level = a.current_level()
        dis = a.walking_bfs()
        # NetHack 3.6.7 detect.c:1723-1738: a different stance searches a
        # different neighborhood. Use an admitted step and avoid known traps.
        choices = []
        for ty, tx in a.neighbors(y, x, shuffle=False):
            oid = f'search_elsewhere:{ty}:{tx}'
            searched = int(level.search_count[ty, tx])
            if (dis[ty, tx] == 1 and level.objects[ty, tx] not in G.TRAPS
                    and (return_stair is None or searched < level.search_count[y, x])
                    and (binding, oid) not in self.no_input and (semantic, oid) not in self.no_effect):
                choices.append((searched, (int(ty), int(tx)), oid))
        if not choices:
            return return_stair
        _, target, oid = min(choices)
        operations[oid] = RouteOperation(oid, 'search_elsewhere', target, None, None, binding, 1)
        return oid

    def _recent_reciprocal_upstairs(self, stairs):
        a = self.agent
        current = boundary(a)
        dungeon, depth = current['here'][:2]
        if (dungeon != Level.DUNGEONS_OF_DOOM or depth <= 1
                or a.global_logic.oracle_level is not None or len(stairs) != 1
                or len(self.traversals) < 2):
            return None
        stair, = stairs
        if stair.direction != '<' or stair.destination != (dungeon, depth - 1):
            return None
        outward, inward = self.traversals[-2:]
        if not all(receipt.get('selected_stair_traversal') is True for receipt in (outward, inward)):
            return None
        # do.c:1488–1511. Link the actual reciprocal endpoints before
        # preferring another search stance to repeating the same journey.
        if (outward['before']['here'] != inward['after']['here']
                or outward['after']['here'] != inward['before']['here']
                or inward['after']['here'] != [*current['here'][:2], *stair.target]
                or not 0 <= current['turn'] - inward['after']['turn'] <= STAIR_SEARCH_RECHECK_TURNS):
            return None
        return stair.id

    def _inferred_sokoban_entrance(self):
        # NetHack 3.6.7 dungeon.def:19–24 places the only upward branch
        # in this depth range one floor below the Oracle. Remember the
        # candidate even after trying the ordinary upstairs. Its stair
        # identity still requires a native crossing (do.c:1095–1141).
        candidates = [key for key, level in self.agent.levels.items()
                      if key[0] == Level.DUNGEONS_OF_DOOM and 6 <= key[1] <= 10
                      and len(level.get_stairs(up=True)) == 2]
        return candidates[0] if len(candidates) == 1 else None

    def _continue_entrance_ascent(self, operations, entrance):
        a = self.agent
        b = a.blstats
        pending = self.pending_stair
        if (entrance is None or a.current_level().key() != entrance
                or pending is None or pending['origin'] != list(entrance) or pending['direction'] != '<'
                or b.prop_mask or not self._healthy_for_exploration()):
            return None
        target = tuple(pending['target'])
        stair = next((op for op in operations.values() if op.kind == 'stair'
                      and op.target == target and op.direction == '<' and op.destination is None), None)
        if stair is None:
            return None
        here = (int(b.y), int(b.x))
        next_step = here if stair.distance == 0 else a.path(*here, *target, walk_only=True)[1]
        # monst.c:1696-1704 gives a brown pudding speed 3 and a melee attack.
        # Only suggest the next step; current contact is reviewed again after it.
        for _, y, x, monster, _ in a.get_visible_monsters():
            if (has_active_attack(monster)
                    and (monster.mmove > 3 or has_ranged_attack(monster.mname)
                         or max(abs(y - next_step[0]), abs(x - next_step[1])) < 2)):
                return None
        return dict(operation=stair.id, entrance_level=list(entrance), verified_stair=False)

    @Strategy.wrap
    def ascend_known_entrance_underfoot(self):
        """Take the untried upstairs before exploration walks off it at Weak."""
        a = self.agent
        b = a.blstats
        level = a.current_level()
        oracle = a.global_logic.oracle_level
        if (oracle is None or level.key() != (Level.DUNGEONS_OF_DOOM, oracle[1] + 1)
                or a.global_logic.milestone > Milestone.SOLVE_SOKOBAN
                or b.hunger_state != Hunger.WEAK or a.inventory.carried_nutrition()
                or not self._healthy_for_exploration(hunger_limit=Hunger.FAINTING)
                or not self.loot.command_ready() or not self.loot.oriented()
                or (getattr(a, '_haiku_item_transaction', False) and not self.owns_route_transaction)
                or a.in_pit() or self.active_threats()):
            yield False
            return
        # dungeon.def:22–24 places the branch on the floor below the Oracle.
        # Verify the ordinary return link and require an untried upstairs
        # underfoot. do.c:1095–1142 still decides whether the ascent succeeds.
        position = int(b.y), int(b.x)
        stairs = level.get_stairs(up=True)
        key = level.key(), position
        if (position not in stairs or stairs[position] is not None or key in self.entrance_ascent_attempts
                or not any(link is not None and link[0] == oracle for link in stairs.values())
                or not any(stair['direction'] == '<' and stair['distance'] == 0
                           for stair in self.physical.proposals(walk_only=True))):
            yield False
            return
        yield True
        self.entrance_ascent_attempts.add(key)
        self.pending_stair = None
        before = boundary(a)
        try:
            a.move('<', allow_stair_refusal=True)
        finally:
            self.journal(dict(event='underfoot_entrance_ascent', before=before, after=boundary(a)))

    def _continue_oracle_descent(self, operations, entrance):
        a = self.agent
        pending = self.pending_stair
        if (entrance is None or pending is None or pending['direction'] != '>'
                or tuple(pending['origin']) != a.current_level().key()):
            return None
        y, x = pending['target']
        stair = operations.get(f'stair:{y}:{x}:>')
        if (stair is None or not 0 <= stair.distance <= 5
                or stair.destination not in (None, tuple(entrance))):
            return None
        threat = goldless_oracle_leprechaun(a, a.get_visible_monsters())
        if threat is None:
            return None
        bl = a.blstats
        here = int(bl.y), int(bl.x)
        step = here if stair.distance == 0 else a.path(*here, *stair.target, walk_only=True)[1]
        _, y, x, _, _ = threat
        dy, dx = abs(y - step[0]), abs(x - step[1])
        # Preserve room for two native movement actions and avoid putting the
        # hero on an item-use line (mon.c:639–672, muse.c:1089–1105).
        if (separation(here, (y, x)) < 4 or max(dy, dx) < 4 or not dy or not dx or dy == dx
                or a.current_level().objects[step] in G.TRAPS):
            return None
        return dict(operation=stair.id, entrance_level=list(entrance),
                    verified_stair=stair.destination is not None)

    def observe(self):
        a = self.agent
        level_key = list(map(int, a.current_level().key()))
        if self.last_observed_level is not None and level_key != self.last_observed_level:
            self.traversals = (self.traversals + [dict(kind='observed_level_change_outside_route_receipt',
                origin=self.last_observed_level, after=boundary(a), cause='UNKNOWN')])[-16:]
            self.pending_stair = None
        self.last_observed_level = level_key
        binding = public_binding(a)
        stairs = self.physical.proposals(walk_only=True)
        if jf_config.DECISION1_REMEMBER_STAIR_BLOCKER:
            stairs = self._defer_occluded_shop_routes(stairs)
        operations = {}
        if self.ready() and a.current_level().dungeon_number != Level.SOKOBAN:
            abandoned_sokoban = (jf_config.DECISION1_SOKO_ABANDONED_EXIT and self._sokoban_abandoned())
            for stair in stairs:
                y, x = stair['target']
                destination = stair['known_destination']
                # The existing return check can re-enable the solver. Until
                # then, a selected stair into this branch would strand it again.
                if abandoned_sokoban and destination and destination[0] == Level.SOKOBAN:
                    continue
                # do.c:953-1001: levitation can consume '>' without travel.
                if stair['direction'] == '>' and int(a.blstats.prop_mask) & nh.BL_MASK_LEV:
                    continue
                oid = f'stair:{y}:{x}:{stair["direction"]}'
                operations[oid] = RouteOperation(oid, 'stair', tuple(stair['target']), stair['direction'],
                    None if destination is None else tuple(destination), binding, stair['distance'])
            has_frontier = self._explore().check_condition()
            if has_frontier:
                operations['explore_floor'] = RouteOperation('explore_floor', 'explore', None, None, None, binding)
            if all(max(abs(y - a.blstats.y), abs(x - a.blstats.x)) > SEARCH_THREAT_RADIUS
                   for _, y, x in self.active_threats()):
                # Explicit search checks only adjacent squares (detect.c:1720-1748).
                # Reuse the native wall/dead-end search priorities so a sealed
                # room can be searched from other reachable positions.
                if not has_frontier and self._explore(search_frontier=True).check_condition():
                    operations['search_frontier'] = RouteOperation(
                        'search_frontier', 'search_frontier', None, None, None, binding)
                else:
                    operations['search_here'] = RouteOperation('search_here', 'search', None, None, None, binding)
        stationary_search = 'search_here' in operations
        semantic = self.semantic_state()
        operations = {k:v for k,v in operations.items() if (binding, k) not in self.no_input
                      and (semantic, k) not in self.no_effect}
        deferred = None
        oracle_return = None
        oracle = a.global_logic.oracle_level
        entrance_floor = None if oracle is None else (Level.DUNGEONS_OF_DOOM, int(oracle[1]) + 1)
        safe_to_explore = False
        quiet = not self.active_threats()
        if quiet:
            safe_to_explore = self._healthy_for_exploration()
            current = boundary(a)
            deferred = repeated_return(operations, self.traversals, current, safe_frontier=safe_to_explore)
            if deferred is None and safe_to_explore and jf_config.DECISION1_MINES_ROUND_TRIP_BACKOFF:
                deferred = recent_mines_round_trip(operations, self.traversals, current)
                if deferred is not None:
                    self.journal(dict(event='recent_mines_return_deferred', before=current, stair=deferred))
            if deferred is None and safe_to_explore:
                deferred = self._escape_return_to_defer(operations, tuple(level_key))
            if deferred is None and safe_to_explore:
                # do.c:1085-1141. A completed branch crossing already
                # changed floors. Keep an admitted main dungeon alternative.
                deferred = self._mines_return_to_defer(operations, level_key)
            if deferred is not None:
                del operations[deferred]
            if tuple(level_key) == entrance_floor and safe_to_explore:
                oracle_return = oracle_return_to_defer(operations, tuple(oracle))
                if oracle_return is not None:
                    del operations[oracle_return]
        y, x = int(a.blstats.y), int(a.blstats.x)
        requested_searches = int(a.current_level().search_count[y, x])
        # Search can uncover adjacent secret terrain (detect.c:1696-1750).
        # Preserve a short first look. Further deliberate search at a tried
        # square should give way to a nearby usable descent. Native exploration
        # and recovery keep their separate search admission.
        search_deferred = (requested_searches >= 15 and 'search_here' in operations
                           and any(op.direction == '>' and op.distance <= 1 for op in operations.values()))
        if search_deferred:
            del operations['search_here']
        recovery = None
        if (stationary_search and not search_deferred and safe_to_explore
                and requested_searches >= SEARCH_RECOVERY_REQUESTS):
            recovery = self._search_recovery(operations, binding, semantic)
            if recovery is not None:
                operations.pop('search_here', None)
        graph = []
        for key, level in sorted(a.levels.items()):
            graph.append(dict(level=list(map(int, key)), stairs=[dict(position=list(map(int, pos)),
                destination=None if dest is None else list(map(int, dest[0])))
                for pos, dest in sorted(level.get_stairs(all=True).items())]))
        plan = None
        if safe_to_explore:
            inferred = (self._inferred_sokoban_entrance()
                        if entrance_floor is None and jf_config.DECISION1_EXTRA_UP_SOKOBAN else None)
            plan = sokoban_plan(tuple(level_key), entrance_floor, operations, graph, inferred_entrance=inferred)
        if not quiet and jf_config.DECISION1_SHORT_ENTRANCE_ASCENT:
            plan = self._continue_entrance_ascent(operations, entrance_floor)
        if (plan is None and jf_config.DECISION1_SHORT_ENTRANCE_ASCENT and quiet
                and tuple(level_key) == entrance_floor and a.blstats.hunger_state == Hunger.WEAK
                and self._healthy_for_exploration(hunger_limit=Hunger.FAINTING)
                and a.inventory.carried_nutrition() == 0):
            plan = sokoban_plan(tuple(level_key), entrance_floor, operations, graph, unmapped_upstairs_only=True)
        if plan is None and safe_to_explore and jf_config.DECISION1_REVERSE_MINES_PROBE:
            plan = self._reverse_mines_probe(tuple(level_key), operations)
        if plan is None and safe_to_explore:
            plan = self._ready_mines_return(tuple(level_key), operations)
        if plan is None and quiet and (jf_config.DECISION1_NEAR_ORACLE_DESCENT or jf_config.DECISION1_ORACLE_SEARCH_DESCENT):
            plan = self._oracle_descent(level_key, oracle, entrance_floor, operations)
        if plan is None and jf_config.DECISION1_ORACLE_LEPRECHAUN_HANDOFF:
            plan = self._continue_oracle_descent(operations, entrance_floor)
        return dict(binding=binding, stairs=stairs, known_graph=graph,
                    sokoban_plan=plan,
                    pending_stair=self.pending_stair,
                    deferred_immediate_return=deferred,
                    deferred_oracle_return=oracle_return,
                    requested_searches_here=requested_searches,
                    deferred_repeated_search=search_deferred,
                    search_recovery=recovery, safe_to_explore=safe_to_explore,
                    expected_sokoban_entrance_level=entrance_floor,
                    recent_traversals=self.traversals,
                    unavailable_no_public_effect=sorted(oid for key,oid in self.no_effect if key == semantic),
                    current_floor=dict(known_walkable=int(a.current_level().walkable.sum()),
                                       visited_known=int((a.current_level().walkable & a.current_level().was_on).sum())),
                    operations={k:v.public() for k,v in operations.items()},
                    limits='Explore is a bounded native frontier/door skill with gathering and altar work disabled. '
                           'Search frontier moves to reachable positions beside walls or stone and searches there using previous search counts. '
                           'Search spends up to five turns here, with no guaranteed discovery/encounter. '
                           'Known graph contains observed destinations only.'), operations

    def _sokoban_abandoned(self):
        logic = self.agent.global_logic
        return logic.milestone > Milestone.SOLVE_SOKOBAN and bool(getattr(logic, '_soko_dropped', ()))

    def _abandoned_sokoban_stair(self):
        a = self.agent
        level = a.current_level()
        if (level.dungeon_number != Level.SOKOBAN or not self._sokoban_abandoned() or not self.ready() or a.in_pit()
                or floor_access_blocker(a) or self.active_threats()):
            return None
        # Each verified descent leaves the disabled board farther behind.
        # do.c:940–946,1053–1056,1085–1090. Use the real stair and let
        # native movement report refusal or the actual destination.
        binding, semantic = public_binding(a), self.semantic_state()
        lower = (Level.SOKOBAN, level.level_number + 1)
        options = []
        for stair in self.physical.proposals(walk_only=True, include_sokoban=True):
            destination = tuple(stair['known_destination'] or ())
            if stair['direction'] != '>' or not destination:
                continue
            if destination != lower and destination[0] != Level.DUNGEONS_OF_DOOM:
                continue
            y, x = stair['target']
            oid = f'stair:{y}:{x}:>'
            if (binding, oid) not in self.no_input and (semantic, oid) not in self.no_effect:
                options.append(RouteOperation(oid, 'stair', (y, x), '>', destination, binding, stair['distance']))
        return min(options, key=lambda op: (op.distance, op.target), default=None)

    def leave_abandoned_sokoban(self, *, continuing=False):
        a = self.agent
        origin = a.current_level().key()
        if origin[0] != Level.SOKOBAN:
            self.abandoned_sokoban_exit_started = False
            return False
        # Once retreat starts, passing an ordinary item pile need not
        # interrupt it. Weak hunger and all native preemptions still rebid.
        if continuing and (not self.abandoned_sokoban_exit_started or a.blstats.hunger_state >= Hunger.WEAK):
            return False
        operation = self._abandoned_sokoban_stair()
        if operation is None:
            return False
        result = self.execute(operation, abandon_sokoban=True)
        if result.get('traversed') and tuple(result['after']['here'][:2]) == operation.destination:
            self.remember_escape(origin)
        if result['native_inputs']:
            self.abandoned_sokoban_exit_started = a.current_level().dungeon_number == Level.SOKOBAN
            return True
        return False

    def execute(self, operation, *, abandon_sokoban=False):
        a = self.agent
        if abandon_sokoban:
            offered = self._abandoned_sokoban_stair()
        else:
            _, operations = self.observe()
            offered = operations.get(operation.id)
        if offered != operation:
            self.journal(dict(event='navigation_rejected_stale', operation=operation.public(), boundary=boundary(a)))
            return dict(status='stale', native_inputs=0, traversed=False)
        before = boundary(a)
        semantic = self.semantic_state()
        receipt = dict(event='abandoned_sokoban_exit' if abandon_sokoban else 'navigation_returned',
                       before=before, operation=operation.public(),
                       status='interrupted', traversed=None)
        old = getattr(a, '_haiku_item_transaction', False)
        a._haiku_item_transaction = True
        self.owns_route_transaction = not old
        try:
            if operation.kind == 'stair':
                if self.pending_stair is not None and self.pending_stair['target'] != list(operation.target):
                    self.journal(dict(event='model_revised_stair_target', previous=self.pending_stair,
                                      selected=operation.public()))
                self.pending_stair = dict(origin=before['here'][:2], target=list(operation.target),
                                          direction=operation.direction)
                if tuple(before['here'][-2:]) != operation.target:
                    path = a.path(*before['here'][-2:], *operation.target, walk_only=True)
                    expected_step = path[1]
                    a.go_to(*operation.target, max_steps=1, replan_on_blocker=True)
                    after = boundary(a)
                    receipt['traversed'] = False if after['here'][:2] == before['here'][:2] else None
                    receipt['advanced'] = (after['here'] == before['here'][:2] + list(expected_step))
                    if jf_config.DECISION1_REMEMBER_STAIR_BLOCKER and receipt['advanced']:
                        self._remember_shop_stair_blocker(operation, path)
                else:
                    a.move(operation.direction, allow_stair_refusal=True,
                           on_stair_crossing=lambda: receipt.update(traversed=True))
                    if receipt['traversed'] is None:
                        receipt['traversed'] = False
            elif operation.kind == 'search_elsewhere':
                self.pending_stair = None
                a.go_to(*operation.target, max_steps=1, replan_on_blocker=True)
                arrival = boundary(a)
                receipt['advanced'] = arrival['here'] == before['here'][:2] + list(operation.target)
                if (jf_config.DECISION1_SEARCH_ON_RELOCATION and receipt['advanced']
                        and self.loot.command_ready() and self.loot.oriented()
                        and self._healthy_for_exploration() and not self.active_threats()):
                    # detect.c:1720-1748. Search this stance's adjacent
                    # squares before another recovery move can take over.
                    a.search(max_count=5, strategic_owned=True)
                    receipt['searched_at'] = arrival
            elif operation.kind in ('explore', 'search_frontier'):
                self.exploring = True
                if self.pending_stair is not None:
                    self.journal(dict(event='model_revised_stair_to_exploration', previous=self.pending_stair))
                    self.pending_stair = None
                start = a.step_count
                origin = tuple(a.current_level().key())
                contacts = self.active_threats
                oracle = a.global_logic.oracle_level
                if (jf_config.DECISION1_KEEP_EXPLORING_DISTANT_MELEE and oracle is not None
                        and origin == (Level.DUNGEONS_OF_DOOM, oracle[1] + 1)):
                    contacts = self._exploration_contacts
                threats = contacts()
                stop = lambda: (a.step_count-start >= 12 or tuple(a.current_level().key()) != origin
                                or contacts() != threats)
                self._explore(search_frontier=operation.kind == 'search_frontier').until(a, stop).run()
            elif operation.kind == 'search':
                self.pending_stair = None
                a.search(max_count=self._stationary_search_count(), strategic_owned=True)
            else:
                raise ValueError('unknown route operation')
            receipt['status'] = 'returned'
        except RouteUnavailable:
            receipt['status'] = 'blocked'
        except BaseException as error:
            receipt['error_type'] = type(error).__name__
            raise
        finally:
            self.exploring = False
            self.owns_route_transaction = False
            a._haiku_item_transaction = old
            receipt['after'] = boundary(a)
            receipt['public_message'] = a.message or ''
            receipt['native_inputs'] = receipt['after']['step'] - before['step']
            if receipt['after']['here'][:2] != before['here'][:2]:
                self.pending_stair = None
                self.traversals = (self.traversals + [dict(kind='level_change_during_selected_route',
                    operation=operation.public(), before=before, after=receipt['after'],
                    status=receipt['status'], selected_stair_traversal=receipt['traversed'])])[-16:]
                self.last_observed_level = receipt['after']['here'][:2]
            if receipt['native_inputs'] == 0:
                self.no_input.add((operation.binding, operation.id))
            if operation.kind in ('stair', 'search_elsewhere') and receipt['status'] == 'returned' and not (
                    receipt['traversed'] or receipt.get('advanced')):
                receipt['status'] = 'blocked' if receipt['after']['here'] == before['here'] else 'displaced'
            if ((receipt['status'] == 'blocked' or receipt['after']['turn'] == before['turn'])
                    and self.semantic_state() == semantic):
                self.no_effect.add((semantic, operation.id))
            self.journal(receipt)
        return receipt
