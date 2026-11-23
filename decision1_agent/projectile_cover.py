"""Break an observed projectile line with a brief retreat to familiar ground."""

from collections import deque
import re

from nle import nethack as nh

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
_PROJECTILE_HIT = re.compile(
    r'\bThe ([\w -]+?) (?:throws|shoots|zaps) [^!.\n]+[!.]\s+'
    r'(?:You are hit by |The [^!.\n]+ hits you[!.])'
)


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
        if (self._boundary != boundary or self._handled == boundary or len(self._attackers) != 1
                or len(self._trail) < 2 or not self._ready()):
            yield False
        name, = self._attackers
        threats = list(self._threats(origin))
        shooters = [site for site, monster in threats if monster.mname == name
                    and distance(site, origin) > 1 and _aligned(site, origin)]
        if len(shooters) != 1:
            yield False
        shooter, = shooters
        trail = tuple(reversed(self._trail))[1:]
        walking = a.walking_bfs()
        distance_before = distance(shooter, origin)
        options = [step for step in a.neighbors(*origin, shuffle=False)
                   if walking[step] == 1 and level.objects[step] not in G.TRAPS
                   and not _aligned(shooter, step) and distance(shooter, step) > distance_before
                   and self._outside_melee(step, threats)]
        if not options:
            yield False
        yield True

        self._handled = boundary
        target = max(options, key=lambda step: (distance(shooter, step), step in trail, step))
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
