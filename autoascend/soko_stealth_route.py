"""Advance the solved zoo route while stealth keeps adjacent sleepers quiet."""

import heapq

from nle import nethack as nh

from .combat.monster_utils import (
    EXPLODING_MONSTERS, has_active_attack, has_engulf_or_contact_blast, has_paralyzing_contact,
)
from .command_protocol import at_command_boundary
from .exceptions import AgentPanic
from .glyph import G, MON, Hunger
from .item import Item
from .prize_approach import PrizeApproach
from .strategy import Strategy


def route_through_zoo(agent, layout, visited):
    hero = int(agent.blstats.y), int(agent.blstats.x)
    entry = PrizeApproach.ENTRIES[layout]
    top, bottom = PrizeApproach.REWARD_ROWS[layout]
    targets = set(PrizeApproach.TARGETS[layout]) - visited
    doors = {(y, 43) for y, _ in PrizeApproach.TARGETS[layout]}
    level = agent.current_level()
    excluded = agent._FIGHT_PASSIVE | set(EXPLODING_MONSTERS) | {
        'black pudding', 'brown pudding', 'chickatrice', 'cockatrice', 'green slime',
    }

    def cost(tile):
        if tile == entry:
            return 1
        y, x = tile
        if not (top <= y <= bottom and 42 <= x < entry[1]):
            return None
        glyph = int(agent.glyphs[tile])
        if MON.is_monster(glyph):
            mon = MON.permonst(glyph)
            if (nh.glyph_is_pet(glyph) or agent.monster_tracker.peaceful_monster_mask[tile]
                    or mon.mname in excluded or mon.mlevel > 5 or not has_active_attack(mon)
                    or has_engulf_or_contact_blast(mon.mname) or has_paralyzing_contact(mon.mname)):
                return None
            # Reserve these edges for visible low-level enemies with routine attacks.
            return 3 + mon.mlevel / 4
        if (level.objects[tile] in G.TRAPS or glyph in G.INVISIBLE_MON
                or glyph in G.BOULDER):
            return None
        if tile in doors and glyph in G.DOOR_CLOSED:
            return 2
        if level.walkable[tile] or tile in targets:
            return 1
        return None

    queue = [(0, hero)]
    scores = {hero: 0}
    first_steps = {}
    while queue:
        score, tile = heapq.heappop(queue)
        if score != scores[tile]:
            continue
        if tile in targets:
            return first_steps.get(tile)
        for neighbor in agent.neighbors(*tile, shuffle=False):
            diagonal = neighbor[0] != tile[0] and neighbor[1] != tile[1]
            if diagonal and (entry in (tile, neighbor) or tile in doors or neighbor in doors
                             or min(tile[1], neighbor[1]) < 44):
                continue
            edge = cost(neighbor)
            if edge is None or score + edge >= scores.get(neighbor, float('inf')):
                continue
            scores[neighbor] = score + edge
            first_steps[neighbor] = first_steps.get(tile, neighbor)
            heapq.heappush(queue, (scores[neighbor], neighbor))
    return None


class StealthPrizeRoute:
    def __init__(self, agent, journal):
        self.agent, self.journal = agent, journal
        self.probed = False
        self.start = None
        self.visited = set()
        self.attempts = {}

    def _listen(self, sensor, target, species):
        agent = self.agent
        time = agent.blstats.time
        letter = agent.inventory.items.get_letter(sensor)
        with agent.atom_operation():
            agent.step(nh.Command.APPLY)
            if 'What do you want to use or apply?' not in agent.single_message:
                agent.step(nh.Command.ESC)
                return False
            agent.type_text(letter)
            if 'In what direction?' not in agent.single_message:
                agent.step(nh.Command.ESC)
                return False
            agent.direction(*target)
        message = agent.message or ''
        # apply.c:323–329 and priest.c:981–992. Bind the native sleep
        # readback to the current target and the first, zero-turn check.
        return (agent.blstats.time == time and at_command_boundary(agent)
                and f'Status of the {species} (' in message and ', asleep.' in message
                and ', peaceful' not in message and ', tame' not in message)

    @Strategy.wrap
    def step(self):
        agent = self.agent
        b = agent.blstats
        logic = agent.global_logic
        level = agent.current_level()
        layout = getattr(logic, '_bh_tags', {}).get(level.key())
        observation = agent.last_observation
        if (level.key() != (4, 1) or layout not in PrizeApproach.ENTRIES
                or getattr(level, 'soko_holes', None) != frozenset()
                or getattr(agent, '_soko_prize_logged', False)
                or agent.in_atom_operation or observation is None or any(observation['misc'])
                or b.prop_mask or b.hunger_state >= Hunger.WEAK or not at_command_boundary(agent)):
            yield False
        hero = int(b.y), int(b.x)
        entry = PrizeApproach.ENTRIES[layout]
        inventory = agent.inventory.items
        if (5 * b.hitpoints < 4 * b.max_hitpoints or b.armor_class > 0
                or not inventory._inventory_valid or inventory.suit is None or inventory.off_hand is None
                or inventory.main_hand is None or inventory.main_hand.category != nh.WEAPON_CLASS
                or 'stealth' not in agent.character.known_passive_intrinsics()
                or logic.dive.shot_recently()):
            yield False
        if self.start is None:
            if self.probed or hero != entry or agent._hurt_recently(3):
                yield False
        else:
            top, bottom = PrizeApproach.REWARD_ROWS[layout]
            if (b.time - self.start[0] > 50 or b.hitpoints < self.start[1]
                    or not (top <= hero[0] <= bottom and 42 <= hero[1] <= entry[1])):
                yield False

        if hero in PrizeApproach.TARGETS[layout] and hero not in self.visited:
            yield True
            agent.inventory.get_items_below_me()
            logic._soko_official_match(level)
            prize = logic._soko_prize_below(level)
            if prize:
                agent.inventory.pickup(prize)
            elif (int(agent.blstats.y), int(agent.blstats.x)) == hero:
                self.visited.add(hero)
            return

        target = route_through_zoo(agent, layout, self.visited)
        if target is None or self.attempts.get((hero, target), 0) >= 4:
            yield False
        glyph = int(agent.glyphs[target])
        blocked = MON.is_monster(glyph)
        door = glyph in G.DOOR_CLOSED
        if not blocked and not door and agent.walking_bfs()[target] != 1:
            yield False
        if self.start is None:
            if not blocked or agent.hands_welded():
                yield False
            sensor = next((item for item in inventory if item.is_unambiguous()
                           and item.object.name == 'stethoscope' and item.status != Item.CURSED), None)
            if sensor is None:
                yield False
            yield True
            self.probed = True
            if self._listen(sensor, target, MON.permonst(glyph).mname):
                self.start = int(b.time), int(b.hitpoints)
                self.journal(dict(event='sokoban_stealth_route_started', turn=int(b.time),
                                  entry=hero, sleeping_blocker=target))
            return

        yield True
        self.attempts[hero, target] = self.attempts.get((hero, target), 0) + 1
        if blocked:
            agent.melee_attack(*target)
        elif door:
            agent.open_door(*target, explicit=True)
        else:
            try:
                agent.move(*target)
            except AgentPanic:
                # hack.c:1588–1629 can reveal a lurking monster on a
                # normal move. Only a visible new target permits replanning.
                if ((int(agent.blstats.y), int(agent.blstats.x)) != hero
                        or agent.blstats.hitpoints != b.hitpoints or not at_command_boundary(agent)
                        or not MON.is_monster(int(agent.glyphs[target]))
                        or not (agent.message or '').startswith("Wait!")):
                    raise
