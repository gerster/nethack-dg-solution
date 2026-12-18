"""Retrace recent positions to wall cover after blinding lightning."""

from collections import deque

import nle.nethack as nh

from .. import jf_config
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
        self.last_dlevel = None

    def observe(self, observation):
        stats = observation['blstats']
        dnum, dlevel = int(stats[nh.NLE_BL_DNUM]), int(stats[nh.NLE_BL_DLEVEL])
        v4 = bool(getattr(jf_config, 'SOKO_RAY_COVER_V4', False))
        v4_all = bool(getattr(jf_config, 'SOKO_RAY_COVER_ALL_FLOORS_V1', False))
        v3 = bool(jf_config.SOKO_RAY_RETREAT_V3 or v4 or v4_all)
        v2 = bool(jf_config.SOKO_LIGHTNING_RETREAT_V2 or v3)
        pre_ray = bool(getattr(jf_config, 'PRE_SOKO_RAY_RETREAT_V1', False))
        in_scope = True if pre_ray else ((dnum == Level.SOKOBAN) if v2 else ((dnum, dlevel) == (Level.SOKOBAN, 1)))
        if not in_scope or ((v2 or pre_ray) and self.last_dlevel is not None and self.last_dlevel != (dnum, dlevel)):
            self.trail.clear()
            self.was_blind = False
            self.hit = None
            self.last_dlevel = (dnum, dlevel) if in_scope else None
            if not in_scope:
                return
        self.last_dlevel = (dnum, dlevel)
        now = int(stats[nh.NLE_BL_TIME])
        here = int(stats[nh.NLE_BL_Y]), int(stats[nh.NLE_BL_X])
        if not self.trail or self.trail[-1][1] != here:
            if self.trail and _distance(self.trail[-1][1], here) != 1:
                self.trail.clear()
            self.trail.append((now, here))
        blind = bool(stats[nh.NLE_BL_CONDITION] & nh.BL_MASK_BLIND)
        msg_bytes = bytes(observation['message'])
        hit_bolt = b'The bolt of lightning hits you!' in msg_bytes
        hit_fire = (v3 or pre_ray) and (b'The bolt of fire hits you!' in msg_bytes)
        hit_v4_soko = (
            ((v4 and (dnum, dlevel) == (Level.SOKOBAN, 1)) or (v4_all and dnum == Level.SOKOBAN))
            and (
                b'The bolt of lightning whizzes by you!' in msg_bytes
                or b'The bolt of fire whizzes by you!' in msg_bytes
                or b'The death ray hits you!' in msg_bytes
                or b'The death ray whizzes by you!' in msg_bytes
                or b'The magic missile hits you!' in msg_bytes
                or b'The magic missile whizzes by you!' in msg_bytes
                or b'The sleep ray hits you!' in msg_bytes
                or b'The sleep ray whizzes by you!' in msg_bytes
                or (v4_all and (
                    b'The wand hits you!' in msg_bytes
                    or (b'You hear a nearby zap' in msg_bytes and (b'hits you' in msg_bytes or b'arm tingles' in msg_bytes))
                ))
            )
        )
        hit_other_ray = (
            pre_ray
            and dnum != Level.SOKOBAN
            and (
                b'The bolt of cold hits you!' in msg_bytes
                or b'The magic missile hits you!' in msg_bytes
                or b'The sleep ray hits you!' in msg_bytes
                or b'The death ray hits you!' in msg_bytes
            )
        )
        if v3 or (pre_ray and dnum != Level.SOKOBAN):
            if hit_bolt or hit_fire or hit_v4_soko or hit_other_ray:
                self.hit = now, here
            elif self.hit is not None and (now - self.hit[0] > 1 or here != self.hit[1]):
                self.hit = None
        elif not blind:
            self.hit = None
        elif (v2 and hit_bolt) or (not self.was_blind and hit_bolt):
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
        v4 = bool(getattr(jf_config, 'SOKO_RAY_COVER_V4', False))
        v4_all = bool(getattr(jf_config, 'SOKO_RAY_COVER_ALL_FLOORS_V1', False))
        v2 = bool(jf_config.SOKO_LIGHTNING_RETREAT_V2 or jf_config.SOKO_RAY_RETREAT_V3 or v4 or v4_all or getattr(jf_config, 'PRE_SOKO_RAY_RETREAT_V1', False))
        route = []
        for turn, target in reversed(list(self.trail)[:-1]):
            if now - turn > 8 or not _walkable(agent, target):
                break
            route.append(target)
            if _wall_between(level, here, target) or (v2 and _corner_cover(level, here, target)):
                return tuple(route)
        if (v4 and level.key() == (Level.SOKOBAN, 1)) or (v4_all and level.dungeon_number == Level.SOKOBAN):
            # NetHack 3.6.7 mthrowu.c:1054 / zap.c: when standing in place fighting (stale trail),
            # step 1 tile into perpendicular solid-wall cover (e.g. (gy,50)->(gy-1,50) puts wall
            # (gy-1,49) between hero and the entire zoo room — works even while blinded by lightning!).
            step1 = _adjacent_ray_cover(agent, level, here)
            if step1 is not None:
                return (step1,)
            if v4_all and bool(agent.character.prop.blind):
                # Blinded by lightning with no wall-cover step (e.g. open room/corridor): step onto
                # any walkable adjacent square not previously blocked to get off the unseen zapper's line.
                hy, hx = here
                H, W = level.objects.shape
                failed_sq = getattr(agent, '_blind_ray_failed_sq', None)
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                    ny, nx = hy + dy, hx + dx
                    if not (0 <= ny < H and 0 <= nx < W) or (ny, nx) == failed_sq:
                        continue
                    if not _walkable(agent, (ny, nx)):
                        continue
                    if dy and dx and (level.objects[hy, hx] in G.DOORS or level.objects[ny, nx] in G.DOORS):
                        continue
                    return ((ny, nx),)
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


def _corner_cover(level, start, end):
    # Off-axis L-turn (e.g. ducking around a corridor corner): start and end
    # are not on any cardinal/diagonal ray, AND at least one corner tile of
    # their bounding rectangle is a remembered wall.
    dy, dx = end[0] - start[0], end[1] - start[1]
    if dy == 0 or dx == 0 or abs(dy) == abs(dx):
        return False
    return (level.objects[start[0], end[1]] in G.WALL
            or level.objects[end[0], start[1]] in G.WALL)


def _clear_ray_line(level, a, b):
    """True when `a` and `b` share an unobstructed cardinal/diagonal ray line (mthrowu.c:1054)."""
    dy, dx = b[0] - a[0], b[1] - a[1]
    if dy == 0 and dx == 0:
        return True
    if dy != 0 and dx != 0 and abs(dy) != abs(dx):
        return False
    dist = max(abs(dy), abs(dx))
    sy, sx = (1 if dy > 0 else (-1 if dy < 0 else 0)), (1 if dx > 0 else (-1 if dx < 0 else 0))
    for k in range(1, dist):
        if level.objects[a[0] + k * sy, a[1] + k * sx] in G.WALL:
            return False
    return True


def _adjacent_ray_cover(agent, level, here):
    """Find a legal 1-step adjacent tile providing immediate perpendicular solid-wall cover
    or breaking line-of-fire from visible hostiles (without increasing adjacent hostile count)."""
    hy, hx = here
    H, W = level.objects.shape
    vis = [
        (int(m[1]), int(m[2]))
        for m in agent.get_visible_monsters()
        if not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]
    ]
    adj_now = sum(1 for my, mx in vis if max(abs(my - hy), abs(mx - hx)) <= 1)
    aligned_now = [m for m in vis if max(abs(m[0] - hy), abs(m[1] - hx)) >= 2 and _clear_ray_line(level, here, m)]
    sanct = getattr(agent, '_zoo_sanctuary_pos', None)
    best = None
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        ny, nx = hy + dy, hx + dx
        if not (0 <= ny < H and 0 <= nx < W):
            continue
        if not _walkable(agent, (ny, nx)):
            continue
        if dy and dx:
            # Never diagonal-squeeze through doors or between boulders/walls in Sokoban.
            if level.objects[hy, hx] in G.DOORS or level.objects[ny, nx] in G.DOORS:
                continue
            if ((not level.walkable[hy + dy, hx] or agent.glyphs[hy + dy, hx] in G.BOULDER)
                    and (not level.walkable[hy, hx + dx] or agent.glyphs[hy, hx + dx] in G.BOULDER)):
                continue
        adj_after = sum(1 for my, mx in vis if max(abs(my - ny), abs(mx - nx)) <= 1)
        if adj_after > adj_now:
            continue
        # Perpendicular wall cover: cardinal step puts a remembered solid wall on a perpendicular
        # side where `here` was open (works even when blinded by lightning!).
        perp_wall = 0
        if dy == 0 or dx == 0:
            perps = ((-1, 0), (1, 0)) if dy == 0 else ((0, -1), (0, 1))
            for py, px in perps:
                cy0, cx0 = hy + py, hx + px
                cy1, cx1 = ny + py, nx + px
                if (0 <= cy0 < H and 0 <= cx0 < W and 0 <= cy1 < H and 0 <= cx1 < W
                        and level.objects[cy0, cx0] not in G.WALL
                        and level.objects[cy1, cx1] in G.WALL):
                    perp_wall += 1
        breaks_vis_lof = 0
        if aligned_now:
            still_aligned = sum(1 for m in aligned_now if _clear_ray_line(level, (ny, nx), m))
            breaks_vis_lof = len(aligned_now) - still_aligned
        if perp_wall == 0 and breaks_vis_lof == 0:
            continue
        is_sanct = 1 if sanct == (ny, nx) else 0
        score = (breaks_vis_lof * 4 + perp_wall * 3 + is_sanct * 2 - adj_after, perp_wall, is_sanct)
        if best is None or score > best[0]:
            best = (score, (ny, nx))
    return None if best is None else best[1]


def _ready(agent):
    obs = agent.last_observation
    v4 = bool(getattr(jf_config, 'SOKO_RAY_COVER_V4', False))
    v4_all = bool(getattr(jf_config, 'SOKO_RAY_COVER_ALL_FLOORS_V1', False))
    v3 = bool(jf_config.SOKO_RAY_RETREAT_V3 or v4 or v4_all)
    pre_ray = bool(getattr(jf_config, 'PRE_SOKO_RAY_RETREAT_V1', False))
    v2 = bool(jf_config.SOKO_LIGHTNING_RETREAT_V2 or v3 or pre_ray)
    lv_ok = True if pre_ray else ((agent.current_level().dungeon_number == Level.SOKOBAN) if v2 else (
        agent.current_level().key() == (Level.SOKOBAN, 1)
    ))
    cond = int(obs['blstats'][nh.NLE_BL_CONDITION])
    blind_ok = True if (v3 or pre_ray) else (bool(cond & nh.BL_MASK_BLIND) if v2 else (cond == nh.BL_MASK_BLIND))
    native_ok = True if v2 else getattr(agent.env, 'native_interface_enabled', False)
    adj_ok = True if ((v4 and agent.current_level().key() == (Level.SOKOBAN, 1))
                      or (v4_all and agent.current_level().dungeon_number == Level.SOKOBAN)) else (not agent.hostile_near(1))
    return (lv_ok
            and blind_ok
            and native_ok
            and at_command_boundary(agent)
            and adj_ok)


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
            if getattr(jf_config, 'SOKO_RAY_COVER_ALL_FLOORS_V1', False):
                agent._blind_ray_failed_sq = target
            break
        elif getattr(agent, '_blind_ray_failed_sq', None) is not None:
            agent._blind_ray_failed_sq = None
