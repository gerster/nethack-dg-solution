"""Keep post-solve digging out of the only approach to the zoo."""
import re

from nle import nethack as nh

from . import utils
from .command_protocol import at_command_boundary
from .glyph import G, Hunger, MON, SS
from .level import Level
from .prize_approach import PrizeApproach
from .soko_resource_preparation import path_to


_WAND_PICKUP = re.compile(r'\bThe ([a-z -]+?) picks up an? ([a-z -]*?wand(?: of [a-z -]+)?)\.')


def observe_wand_pickup(agent, observation):
    bl = observation['blstats']
    if (bl[nh.NLE_BL_DNUM], bl[nh.NLE_BL_DLEVEL]) != (Level.SOKOBAN, 1):
        return
    pickup = _WAND_PICKUP.search(agent.single_message)
    if pickup is not None:
        species, appearance = pickup.groups()
        agent._zoo_wand_pickup = int(bl[nh.NLE_BL_TIME]), species, appearance


class GateLure:
    def __init__(self, agent):
        self.agent = agent
        self.last_pickup = None
        self.job = None

    def _begin(self, level, here):
        a = self.agent
        pickup = getattr(a, '_zoo_wand_pickup', None)
        if pickup is None or pickup == self.last_pickup:
            return None
        self.last_pickup = pickup
        turn, species, appearance = pickup
        if (not 0 <= a.blstats.time - turn <= 2
                or (appearance.startswith('wand of ') and appearance != 'wand of digging')):
            return None
        logic = a.global_logic
        gate = PrizeApproach.ENTRIES.get(logic._bh_tag())
        if (gate is None or here[1] <= gate[1] or not utils.adjacent(gate, here)
                or level.objects[gate] not in G.DOOR_OPENED | {SS.S_ndoor}
                or not MON.is_monster(a.glyphs[gate])
                or MON.permonst(a.glyphs[gate]).mname != species
                or a.monster_tracker.peaceful_monster_mask[gate]):
            return None
        holes = logic._soko_official_match(level)[3]
        if not holes or any(not level.seen[q] or level.objects[q] in G.TRAPS
                            or a.glyphs[q] in G.TRAPS for q in holes):
            return None
        bounds = utils.isin(level.objects, G.STAIR_DOWN)
        stairs = list(zip(*bounds.nonzero()))
        if len(stairs) != 1:
            return None
        stairs = tuple(map(int, stairs[0]))
        dry = level.seen & level.walkable & ~utils.isin(level.objects, G.TRAPS, G.DOOR_CLOSED) & ~logic.soko_boulders()
        dry[gate] = True  # Bound above by the observed open or broken door.
        solid = ~dry
        spine = path_to(dry, gate, stairs, solid, cardinal_only=True)
        if spine is None or here not in spine:
            return None
        # A hole anywhere on a cut tile can block access even after the
        # first carrier dies and another monster picks up the wand.
        cuts = set()
        for pos in spine[1:-1]:
            detour = dry.copy()
            detour[pos] = False
            if path_to(detour, gate, stairs, solid, cardinal_only=True) is None:
                cuts.add(pos)
        last_cut = max((i for i, p in enumerate(spine) if p in cuts), default=0)
        # Stand far enough into the next room to meet the carrier with a
        # dry detour around both it and the original corridor.
        refuge = last_cut + 3
        if refuge >= len(spine) - 1 or spine.index(here) >= refuge:
            return None
        return dict(species=species, gate=gate, cut=cuts | {gate}, route=spine[:refuge + 1],
                    started=int(a.blstats.time), last_seen=int(a.blstats.time))

    def next_action(self):
        a = self.agent
        b = a.blstats
        level = a.current_level()
        if a.in_atom_operation or not at_command_boundary(a):
            return None
        if (level.key() != (Level.SOKOBAN, 1) or b.prop_mask or b.hunger_state >= Hunger.WEAK
                or b.hitpoints * 4 < b.max_hitpoints * 3):
            self.job = None
            return None
        here = (int(b.y), int(b.x))
        if self.job is None:
            self.job = self._begin(level, here)
        job = self.job
        if job is None:
            return None
        visible = a.get_visible_monsters()
        targets = [(int(y), int(x)) for _, y, x, monster, _ in visible if monster.mname == job['species']]
        if len(targets) == 1:
            job['last_seen'] = int(b.time)
        route = job['route']
        if (len(targets) > 1 or b.time - job['last_seen'] > 8 or b.time - job['started'] > 64 or here not in route
                or any(mon.mname != job['species'] and utils.adjacent(here, (y, x))
                       for _, y, x, mon, _ in visible)):
            self.job = None
            return None
        if here == route[-1]:
            if targets and targets[0] not in job['cut'] and utils.adjacent(here, targets[0]):
                a.log(f'SOKO wand carrier reached bypassable floor at {targets[0]}')
                self.job = None
                return None
            return ('search', here)
        step = route[route.index(here) + 1]
        if a.walking_bfs()[step] != 1:
            self.job = None
            return None
        return ('move', step)

    def execute(self, action):
        a = self.agent
        kind, step = action
        a.log(f'SOKO wand carrier lure: {kind} {step}')
        if kind == 'search':
            a.search()
        else:
            a.move(*step)
