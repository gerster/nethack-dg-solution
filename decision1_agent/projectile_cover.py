"""Break an observed projectile line with a brief retreat to familiar ground."""

from collections import deque
import re

from nle import nethack as nh

from autoascend import jf_config
from autoascend.combat.monster_utils import has_active_attack
from autoascend.command_protocol import at_command_boundary
from autoascend.exceptions import RouteUnavailable
from autoascend.glyph import G
from autoascend.level import Level
from autoascend.strategy import Strategy
from .sokoban_retreat import melee_reach
from .theft import distance


# NetHack 3.6.7 mthrowu.c:944–956,1039–1077 and include/hack.h:18.
_BOLT_LIMIT = 8
_PROJECTILE_LAUNCH = r'\bThe ([\w -]+?) (?:throws|shoots|zaps) [^!.\n]+[!.]'
_PROJECTILE_HIT = re.compile(_PROJECTILE_LAUNCH + r'\s+(?:You are hit by |The [^!.\n]+ hits you[!.])')
_LAUNCH_NOTICE = re.compile(_PROJECTILE_LAUNCH)


def _aligned(first, second):
    dy = abs(first[0] - second[0])
    dx = abs(first[1] - second[1])
    return dy == 0 or dx == 0 or dy == dx


class ProjectileCover:
    def __init__(self, agent, journal):
        self.agent = agent
        self.journal = journal
        self._level = None
        self._trail = deque(maxlen=3)
        self._boundary = None
        self._attackers = set()
        self._launch = None
        self._handled = None

    def observe(self, observation):
        b = observation['blstats']
        level = int(b[nh.NLE_BL_DNUM]), int(b[nh.NLE_BL_DLEVEL])
        position = int(b[nh.NLE_BL_Y]), int(b[nh.NLE_BL_X])
        if level != self._level or (self._trail and distance(position, self._trail[-1]) > 1):
            self._trail.clear()
        self._level = level
        if not self._trail or position != self._trail[-1]:
            self._trail.append(position)

        boundary = level, position, int(b[nh.NLE_BL_TIME])
        if boundary != self._boundary:
            self._boundary = boundary
            self._attackers.clear()
        if self._eligible_level(level) and not int(b[nh.NLE_BL_CONDITION]):
            message = bytes(observation['message']).split(b'\0', 1)[0].decode(errors='replace')
            self._attackers.update(_PROJECTILE_HIT.findall(message))
            if jf_config.DECISION1_PROJECTILE_LAUNCH_COVER:
                self._observe_launch(observation['glyphs'], boundary, message)
        else:
            self._launch = None

    def _observe_launch(self, glyphs, boundary, message):
        # mthrowu.c:944–956,1039–1077. The launch page can expose the
        # firing square before a faster monster spends its next action.
        level, origin, turn = boundary
        if self._launch is not None:
            prior_level, prior_origin, prior_turn, _, _ = self._launch
            if (prior_level, prior_origin) != (level, origin) or not 0 <= turn - prior_turn <= 1:
                self._launch = None
        names = _LAUNCH_NOTICE.findall(message)
        if not names:
            return
        self._launch = None
        if len(names) != 1:
            return
        name, = names
        shooters = [(int(y), int(x)) for y, x in zip(*nh.glyph_is_monster(glyphs).nonzero())
                    if 1 < distance((y, x), origin) < _BOLT_LIMIT and _aligned((y, x), origin)
                    and nh.permonst(nh.glyph_to_mon(int(glyphs[y, x]))).mname == name]
        if len(shooters) == 1:
            self._launch = (*boundary, name, shooters[0])

    def _shot_line(self, boundary, threats):
        level, origin, turn = boundary
        if len(self._attackers) == 1:
            name, = self._attackers
            shooters = [site for site, monster in threats if monster.mname == name
                        and distance(site, origin) > 1 and _aligned(site, origin)]
            if len(shooters) == 1:
                return name, shooters[0], None
        elif self._attackers:
            return None
        if self._launch is None:
            return None
        launch_level, launch_origin, launch_turn, name, launch_site = self._launch
        if ((launch_level, launch_origin) != (level, origin) or not 0 <= turn - launch_turn <= 1
                or (self._attackers and name not in self._attackers)):
            return None
        shooters = [(site, monster) for site, monster in threats if monster.mname == name]
        if len(shooters) == 1:
            site, monster = shooters[0]
            if (distance(site, origin) > 1 and not _aligned(site, origin)
                    and distance(site, launch_site) <= melee_reach(monster) - 1):
                return name, site, launch_site
        return None

    @staticmethod
    def _eligible_level(level):
        return level[0] == Level.DUNGEONS_OF_DOOM and level[1] <= 7

    def _ready(self):
        a = self.agent
        return (at_command_boundary(a) and not a.in_atom_operation and not a.blstats.prop_mask
                and not a.character.prop.polymorph and not a.blstats.carrying_capacity)

    def _threats(self, position):
        a = self.agent
        # A visible attacker can sit beyond the remembered walking graph.
        for y, x in zip(*nh.glyph_is_monster(a.glyphs).nonzero()):
            site = int(y), int(x)
            if (site == position or distance(site, position) >= _BOLT_LIMIT
                    or a.monster_tracker.peaceful_monster_mask[site]):
                continue
            monster = nh.permonst(nh.glyph_to_mon(int(a.glyphs[site])))
            if has_active_attack(monster):
                yield site, monster

    @staticmethod
    def _outside_melee(step, threats):
        return all(distance(site, step) > max(1, melee_reach(monster) - 1) for site, monster in threats)

    def _walk(self, target):
        a = self.agent
        try:
            a.go_to(*target, max_steps=1, replan_on_blocker=True)
        except RouteUnavailable:
            return False
        return (a.blstats.y, a.blstats.x) == target

    @Strategy.wrap
    def strategy(self):
        a = self.agent
        b = a.blstats
        level = a.current_level()
        origin = (int(b.y), int(b.x))
        boundary = level.key(), origin, int(b.time)
        if (self._boundary != boundary or self._handled == boundary or not (self._attackers or self._launch)
                or len(self._trail) < 2 or not self._ready()):
            yield False
        threats = list(self._threats(origin))
        line = self._shot_line(boundary, threats)
        if line is None:
            yield False
        name, shooter, launch_site = line
        trail = tuple(reversed(self._trail))[1:]
        walking = a.walking_bfs()
        distance_before = distance(shooter, origin)
        options = [step for step in a.neighbors(*origin, shuffle=False)
                   if walking[step] == 1 and level.objects[step] not in G.TRAPS
                   and not _aligned(shooter, step) and distance(shooter, step) > distance_before
                   and (launch_site is None or not _aligned(launch_site, step))
                   and self._outside_melee(step, threats)]
        if not options:
            yield False
        yield True

        self._handled = boundary
        target = max(options, key=lambda step: (distance(shooter, step), step in trail, step))
        if launch_site is not None:
            self._launch = None
            self.journal(dict(event='projectile_launch_cover_started', turn=int(b.time), level=level.key(),
                              origin=origin, attacker=name, shooter=shooter, launch_square=launch_site,
                              target=target))
            if self._walk(target):
                self.journal(dict(event='projectile_launch_cover_released', turn=int(a.blstats.time),
                                  level=a.current_level().key(), position=target, hp=int(a.blstats.hitpoints)))
            return
        self.journal(dict(event='projectile_cover_started', turn=int(b.time), level=level.key(),
                          origin=origin, attacker=name, shooter=shooter, target=target, trail=trail))
        if not self._walk(target):
            return
        # Try the last two approach squares once. A blocker or a changed
        # threat belongs to the next normal combat decision.
        for target in trail:
            position = int(a.blstats.y), int(a.blstats.x)
            if target == position:
                continue
            if (not self._ready() or a.current_level() is not level or a.blstats.hitpoints < b.hitpoints
                    or a.walking_bfs()[target] != 1 or level.objects[target] in G.TRAPS
                    or not self._outside_melee(target, self._threats(position)) or not self._walk(target)):
                break
        self.journal(dict(event='projectile_cover_released', start_turn=int(b.time), turn=int(a.blstats.time),
                          level=a.current_level().key(), position=[int(a.blstats.y), int(a.blstats.x)],
                          hp=int(a.blstats.hitpoints)))
