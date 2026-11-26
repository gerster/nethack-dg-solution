"""Retrace recent positions to wall cover after blinding lightning."""

from collections import deque

import nle.nethack as nh

from ..command_protocol import at_command_boundary
from ..exceptions import AgentPanic
from ..glyph import G
from ..level import Level
from ..strategy import Strategy


class LightningRetreat:
    def __init__(self):
        self.trail = deque(maxlen=7)
        self.was_blind = False
        self.hit = None

    def observe(self, observation):
        stats = observation['blstats']
        if (stats[nh.NLE_BL_DNUM], stats[nh.NLE_BL_DLEVEL]) != (Level.SOKOBAN, 1):
            self.trail.clear()
            self.was_blind = False
            self.hit = None
            return
        now = int(stats[nh.NLE_BL_TIME])
        here = int(stats[nh.NLE_BL_Y]), int(stats[nh.NLE_BL_X])
        if not self.trail or self.trail[-1][1] != here:
            if self.trail and _distance(self.trail[-1][1], here) != 1:
                self.trail.clear()
            self.trail.append((now, here))
        blind = bool(stats[nh.NLE_BL_CONDITION] & nh.BL_MASK_BLIND)
        if not blind:
            self.hit = None
        elif not self.was_blind and b'The bolt of lightning hits you!' in bytes(observation['message']):
            self.hit = now, here
        self.was_blind = blind

    def route(self, agent):
        if self.hit is None or not _ready(agent):
            return ()
        now = int(agent.blstats.time)
        here = int(agent.blstats.y), int(agent.blstats.x)
        hit_time, hit_square = self.hit
        if now - hit_time > 1 or here != hit_square or not self.trail or self.trail[-1][1] != here:
            return ()
        level = agent.current_level()
        route = []
        for turn, target in reversed(list(self.trail)[:-1]):
            if now - turn > 8 or not _walkable(agent, target):
                break
            route.append(target)
            if _wall_between(level, here, target):
                return tuple(route)
        return ()


def _distance(start, end):
    return max(abs(end[0] - start[0]), abs(end[1] - start[1]))


def _wall_between(level, start, end):
    # mthrowu.c:1054–1069 requires a clear cardinal or diagonal firing
    # line. Use a remembered wall as cover relative to the hit square;
    # boulders and an unidentified attacker do not establish cover.
    dy, dx = end[0] - start[0], end[1] - start[1]
    if dy and dx and abs(dy) != abs(dx):
        return False
    length = _distance(start, end)
    if length <= 1:
        return False
    step_y, step_x = dy // length, dx // length
    return any(level.objects[start[0] + i * step_y, start[1] + i * step_x] in G.WALL
               for i in range(1, length))


def _ready(agent):
    obs = agent.last_observation
    return (agent.current_level().key() == (Level.SOKOBAN, 1)
            and int(obs['blstats'][nh.NLE_BL_CONDITION]) == nh.BL_MASK_BLIND
            and getattr(agent.env, 'native_interface_enabled', False)
            and at_command_boundary(agent)
            and not agent.hostile_near(1))


def _walkable(agent, target):
    level = agent.current_level()
    return (level.walkable[target] and level.objects[target] not in G.TRAPS | G.DOORS
            and agent.glyphs[target] not in G.TRAPS | G.BOULDER | G.INVISIBLE_MON
            and not agent.monster_tracker.monster_mask[target] and not level.forbidden[target]
            and level.forbidden_until[target] <= agent.blstats.time
            and level.petrify_until[target] <= agent.blstats.time)


@Strategy.wrap
def retreat_from_lightning(agent):
    memory = getattr(agent, '_soko_lightning_retreat', None)
    route = () if memory is None else memory.route(agent)
    if not route:
        yield False
        return
    yield True
    if memory.route(agent) != route:
        return
    memory.hit = None
    agent.log(f'SOKO lightning retreat: retracing {len(route)} steps to cover at {route[-1]}')
    for target in route:
        here = int(agent.blstats.y), int(agent.blstats.x)
        if not _ready(agent) or _distance(here, target) != 1 or not _walkable(agent, target):
            break
        try:
            agent.move(*target)
        except AgentPanic:
            break
        if (agent.blstats.y, agent.blstats.x) != target:
            break
