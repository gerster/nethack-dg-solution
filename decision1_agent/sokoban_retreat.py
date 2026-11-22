"""Keep a wounded Sokoban retreat bound to its refuge across turns."""
from dataclasses import dataclass

from nle import nethack as nh

from autoascend import jf_config, utils
from autoascend.command_protocol import at_command_boundary
from autoascend.combat.fight_heur import permitted_ranged_set
from autoascend.combat.monster_utils import has_active_attack
from autoascend.dive_logic import ELBERETH_REST_BELOW
from autoascend.exceptions import RouteUnavailable
from autoascend.glyph import G, MON, Hunger
from autoascend.level import Level
from autoascend.strategy import Strategy
from escalation import has_ranged_attack, their_dpt
from .loot import here


NORMAL_SPEED = 12  # NetHack 3.6.7 permonst.h:71, mon.c:639-672,774-779.
RECOVERY_HP = 0.60
NO_HEAL_TURNS = 32  # Allow two ordinary low-level healing intervals (allmain.c:492-515).
PETRIFYING_BIRDS = frozenset(('cockatrice', 'chickatrice'))


def melee_reach(monster):
    return 1 + (monster.mmove + NORMAL_SPEED - 1) // NORMAL_SPEED


@dataclass
class Refuge:
    position: tuple
    hp: int
    last_heal: int
    engraving_attempts: int = 0
    verified: bool = False
    from_combat_pickup: bool = False
    from_zoo: bool = False


class BlockedPushRefuge:
    """Yield a critically wounded push onto a reachable refuge beside the lane."""

    def __init__(self, agent, journal):
        self.agent = agent
        self.journal = journal
        self.refuge = None
        self.attempted = set()

    def _record(self, event, **detail):
        a = self.agent
        self.journal(dict(event=event, here=here(a), turn=int(a.blstats.time),
                          hp=int(a.blstats.hitpoints), **detail))

    def offer(self, stance, front, target):
        a = self.agent
        bl, level = a.blstats, a.current_level()
        key = (level.key(), front, target)
        if (key in self.attempted or self.refuge is not None or not a._critically_low_hp()
                or bl.prop_mask or bl.carrying_capacity or bl.hunger_state >= Hunger.WEAK
                or a.character.prop.polymorph or a.global_logic.dive.shot_recently()
                or a.hostile_near(1) or a.glyphs[front] not in G.BOULDER
                or a.glyphs[target] not in G.INVISIBLE_MON):
            return False
        dy, dx = front[0] - stance[0], front[1] - stance[1]
        if abs(dy) + abs(dx) != 1:
            return False
        sides = ((-dx, dy), (dx, -dy))
        height, width = level.walkable.shape
        walls = [(target[0] + sy, target[1] + sx) for sy, sx in sides]
        if not all(0 <= y < height and 0 <= x < width and level.objects[y, x] in G.WALL
                   for y, x in walls):
            return False
        walking = a.walking_bfs()
        for sy, sx in sides:
            corner = stance[0] + sy, stance[1] + sx
            view = front[0] + sy, front[1] + sx
            rest = corner[0] - dy, corner[1] - dx
            # Walk to the side opposite the blocker before exposing the view.
            # Sokoban tight diagonals are refused (hack.c:834-851).
            if (all(0 <= y < height and 0 <= x < width and level.objects[y, x] in G.FLOOR
                    and walking[y, x] >= 0 for y, x in (corner, view, rest))
                    and walking[corner] == walking[view] == 1):
                self.attempted.add(key)
                self.route = (stance, corner, rest)
                self.view = view
                self.refuge = Refuge(tuple(here(a)[:2]) + rest, int(bl.hitpoints), int(bl.time))
                self._record('sokoban_blocked_refuge_started', blocker=target, refuge=rest, view=view)
                return True
        return False

    def _finish(self, reason):
        self.refuge = None
        self._record('sokoban_blocked_refuge_finished', reason=reason)

    @Strategy.wrap
    def strategy(self):
        a, refuge = self.agent, self.refuge
        if refuge is None:
            yield False
        bl = a.blstats
        position = tuple(here(a))
        hp, now = int(bl.hitpoints), int(bl.time)
        if (position[:2] != refuge.position[:2] or hp < refuge.hp or bl.prop_mask
                or bl.carrying_capacity or bl.hunger_state >= Hunger.WEAK or a.character.prop.polymorph
                or a.global_logic.dive.shot_recently()):
            self._finish('survival_priority_changed')
            yield False
        if hp > refuge.hp:
            refuge.hp, refuge.last_heal = hp, now
        if hp * 5 >= bl.max_hitpoints * 4:
            # A new nearby enemy now belongs to the ordinary combat controller.
            if a.hostile_near(3) or a.walking_bfs()[self.view] <= 0:
                self._finish('recovered')
                yield False
            yield True
            self._finish('recovered')
            try:
                a.go_to(*self.view, max_steps=6, replan_on_blocker=True,
                        callback=lambda: a.hostile_near(3) or a.blstats.hitpoints < hp
                        or a.blstats.hunger_state >= Hunger.WEAK or bool(a.blstats.prop_mask))
            except RouteUnavailable:
                pass  # Ordinary arbitration owns the next observation.
            return
        if position != refuge.position:
            if position[2:] not in self.route[:-1]:
                self._finish('displaced')
                yield False
            destination = self.route[self.route.index(position[2:]) + 1]
            if a.walking_bfs()[destination] != 1:
                self._finish('refuge_unreachable')
                yield False
            yield True
            a.move(*destination)
            return
        if now - refuge.last_heal >= NO_HEAL_TURNS or any(
                has_active_attack(mon) and mon.mname != 'unknown'
                and max(abs(y - bl.y), abs(x - bl.x)) <= 3
                and (has_ranged_attack(mon.mname) or a.global_logic.dive._ignores_elbereth(mon))
                for _, y, x, mon, _ in a.get_visible_monsters()):
            self._finish('cover_unsafe_or_stalled')
            yield False
        intact = (a.inventory.engraving_below_me or '').lower() == 'elbereth'
        if not intact and (not a.can_engrave() or a.elbereth_blocked() or refuge.engraving_attempts >= 2):
            self._finish('no_protective_engraving')
            yield False
        yield True
        before = a.step_count
        if intact:
            refuge.engraving_attempts = 0
            a.search(strategic_owned=True)
        else:
            refuge.engraving_attempts += 1
            a.engrave('Elbereth', retry=False)
            self._record('sokoban_blocked_refuge_engraving', engraving=a.inventory.engraving_below_me)
        if a.step_count == before:
            self._finish('no_native_input')


class SokobanRetreat:
    def __init__(self, agent, journal):
        self.agent = agent
        self.journal = journal
        self.refuge = None
        self.last_started_turn = None
        self.hallucination_target = None
        self.last_hallucination_step = None
        self.cockatrice_ward_sites = set()
        self.owlbear_ward_sites = set()

    @Strategy.wrap
    def ward_against_cockatrice(self):
        a = self.agent
        b, level = a.blstats, a.current_level()
        lower_board = level.dungeon_number == Level.SOKOBAN and level.level_number > 1
        enabled = (jf_config.SOKO_CORNER_COCKATRICE_WARD if lower_board else
                   jf_config.SOKO_COCKATRICE_WARD and level.key() == (Level.SOKOBAN, 1))
        if (not enabled
                or int(b.prop_mask) or b.hunger_state >= Hunger.WEAK or a.in_atom_operation
                or not at_command_boundary(a) or a.global_logic.dive.shot_recently()):
            yield False
        threats = [(max(abs(y - b.y), abs(x - b.x)), y, x, mon)
                   for _, y, x, mon, _ in a.get_visible_monsters() if has_active_attack(mon)]
        petrifiers = [(y, x) for d, y, x, mon in threats if d <= 2 and mon.mname in PETRIFYING_BIRDS]

        def can_threaten_ward(distance, mon):
            return ((distance <= 6 and has_ranged_attack(mon.mname))
                    or (distance <= 2 and a.global_logic.dive._ignores_elbereth(mon)))

        if not petrifiers or any(can_threaten_ward(d, mon) for d, _, _, mon in threats):
            yield False
        # mhitu.c:1241-1265 starts stoning on the cockatrice's own touch.
        # A wielded weapon only addresses contact with its passive attack.
        lizard = MON.id_from_name('lizard')
        if (any(i.is_corpse() and i.monster_id == lizard for i in a.inventory.items.all_items)
                or permitted_ranged_set(a, use_reserved_ammunition=True)[1] is not None):
            yield False
        intact = (a.inventory.engraving_below_me or '').lower() == 'elbereth'
        pos = tuple(here(a))
        if lower_board:
            if (pos in self.cockatrice_ward_sites or sum(d <= 2 for d, *_ in threats) != 1):
                yield False
            y, x = petrifiers[0]
            if not abs(y - b.y) == abs(x - b.x) == 1:
                yield False
            orthogonal = ((y, b.x), (b.y, x))
            # The visible boulder and wall screen this diagonal. The next
            # push would put the hero in direct reach (mhitu.c:1242-1265).
            if not (any(a.glyphs[p] in G.BOULDER for p in orthogonal)
                    and any(level.objects[p] in G.WALL for p in orthogonal)):
                yield False
            if a._hurt_recently(1) or (not intact and (not a.can_engrave() or a.elbereth_blocked())):
                yield False
            yield True
            self.cockatrice_ward_sites.add(pos)
            if not intact:
                a.engrave('Elbereth', retry=False)
                self.journal(dict(event='sokoban_cockatrice_ward', here=here(a), turn=int(a.blstats.time),
                                  ward=a.inventory.engraving_below_me))
            for _ in range(10):
                if (tuple(here(a)) != pos or (a.inventory.engraving_below_me or '').lower() != 'elbereth'
                        or a.blstats.prop_mask or a.blstats.hunger_state >= Hunger.WEAK or a._hurt_recently(1)
                        or not at_command_boundary(a) or a.global_logic.dive.shot_recently()):
                    break
                attackers = [(max(abs(my - b.y), abs(mx - b.x)), mon)
                             for _, my, mx, mon, _ in a.get_visible_monsters() if has_active_attack(mon)]
                if (not any(d <= 2 and mon.mname in PETRIFYING_BIRDS for d, mon in attackers)
                        or any(can_threaten_ward(d, mon) for d, mon in attackers)):
                    break
                a.search(strategic_owned=True)
            return
        if intact:
            if a._hurt_recently(2):
                yield False
            yield True
            a.search(strategic_owned=True)
            return
        if (pos in self.cockatrice_ward_sites or any(d <= 1 for d, *_ in threats)
                or not a.can_engrave() or a.elbereth_blocked()):
            yield False
        yield True
        self.cockatrice_ward_sites.add(pos)
        a.engrave('Elbereth', retry=False)
        self.journal(dict(event='sokoban_cockatrice_ward', here=here(a), turn=int(a.blstats.time),
                          ward=a.inventory.engraving_below_me))

    @Strategy.wrap
    def ward_against_owlbear(self):
        a = self.agent
        b, level = a.blstats, a.current_level()
        if (not jf_config.SOKO_OWLBEAR_WARD or level.key() != (Level.SOKOBAN, 1)
                or b.prop_mask or b.hunger_state >= Hunger.WEAK or a.in_atom_operation
                or not at_command_boundary(a) or a._hurt_recently(2)
                or a.global_logic.dive.shot_recently()):
            yield False
        threats = [(max(abs(y - b.y), abs(x - b.x)), mon)
                   for _, y, x, mon, _ in a.get_visible_monsters() if has_active_attack(mon)]
        bears = [d for d, mon in threats if mon.mname == 'owlbear' and d <= 2]
        if not bears or any((d <= 6 and has_ranged_attack(mon.mname))
                            or (d <= 2 and a.global_logic.dive._ignores_elbereth(mon))
                            for d, mon in threats):
            yield False
        if permitted_ranged_set(a, use_reserved_ammunition=True)[1] is not None:
            yield False
        pos = tuple(here(a))
        if pos in self.owlbear_ward_sites and (a.inventory.engraving_below_me or '').lower() == 'elbereth':
            yield True
            a.search(strategic_owned=True)
            return
        # mhitu.c:697-701. Two landed claws can immediately set up a
        # hug, which continues after the grab. Write while there is space.
        if (pos in self.owlbear_ward_sites or any(d <= 1 for d, _ in threats)
                or not a.can_engrave() or a.elbereth_blocked()):
            yield False
        yield True
        self.owlbear_ward_sites.add(pos)
        a.engrave('Elbereth', retry=False)
        self.journal(dict(event='sokoban_owlbear_ward', here=here(a), turn=int(a.blstats.time),
                          ward=a.inventory.engraving_below_me))

    @Strategy.wrap
    def while_hallucinating(self):
        a = self.agent
        b, level = a.blstats, a.current_level()
        # hack.c:1444-1454 randomizes directions from stun or confusion.
        # Hallucination alone leaves movement and remembered stairs usable.
        if (not jf_config.SOKO_HALLUCINATION_RETREAT or level.key() != (Level.SOKOBAN, 1)
                or int(b.prop_mask) != nh.BL_MASK_HALLU):
            self.hallucination_target = None
            yield False
        if (a.in_atom_operation or not at_command_boundary(a) or a.in_pit()
                or utils.any_in(a.glyphs, G.SWALLOW) or b.hunger_state >= Hunger.WEAK):
            yield False
        boundary = (int(b.time), int(b.y), int(b.x))
        if boundary == self.last_hallucination_step:
            yield False
        target = self.hallucination_target
        if target is None and b.hitpoints >= 0.55 * b.max_hitpoints:
            yield False
        walking = a.walking_bfs()
        if target is None:
            targets = [p for p, destination in level.get_stairs(all=True).items()
                       if destination is not None and tuple(destination[0]) == (Level.SOKOBAN, 2)
                       and level.objects[p] in G.STAIR_DOWN and walking[p] >= 0]
            target = min(targets, key=lambda p: (walking[p], p), default=None)
        if target is None or walking[target] < 0:
            yield False
        yield True
        self.hallucination_target = target
        self.last_hallucination_step = boundary
        before = here(a)
        if walking[target] == 0:
            # do.c:942-1052 still owns stair admission and descent.
            a.move('>', allow_stair_refusal=True)
        else:
            try:
                a.go_to(*target, max_steps=1, replan_on_blocker=True)
            except RouteUnavailable:
                return
        self.journal(dict(event='sokoban_hallucination_retreat', before=before, after=here(a),
                          target=list(map(int, target)), turn=int(a.blstats.time)))

    def _finish(self, reason):
        a = self.agent
        self.refuge = None
        self.journal(dict(event='sokoban_retreat_finished', reason=reason, here=here(a),
                          turn=int(a.blstats.time), hp=int(a.blstats.hitpoints)))

    @Strategy.wrap
    def strategy(self, recent_handoff, zoo_door=lambda: None):
        a = self.agent
        bl, level = a.blstats, a.current_level()
        now, hp = int(bl.time), int(bl.hitpoints)
        refuge = self.refuge
        pickup_ward = getattr(a, '_soko_pickup_ward', None)
        door = zoo_door()
        if refuge is None and pickup_ward is None and (
                level.dungeon_number != Level.SOKOBAN or (door is None and not recent_handoff())
                or now == self.last_started_turn
                or hp >= ELBERETH_REST_BELOW * bl.max_hitpoints or bl.carrying_capacity):
            yield False
        intact = (a.inventory.engraving_below_me or '').lower() == 'elbereth'
        if pickup_ward is not None and (pickup_ward[0] != tuple(here(a)) or hp < pickup_ward[1] or not intact
                                       or bl.carrying_capacity or hp >= RECOVERY_HP * bl.max_hitpoints):
            a._soko_pickup_ward = pickup_ward = None
            if refuge is None:
                yield False
        if a.character.prop.blind or a.character.prop.hallu or a.character.prop.polymorph or bl.hunger_state >= Hunger.WEAK:
            if refuge is not None:
                self._finish('survival_priority_changed')
            if pickup_ward is not None:
                a._soko_pickup_ward = None
            yield False

        nearby = [(int(y), int(x), mon) for distance, y, x, mon, _ in a.get_visible_monsters()
                  if distance <= 7 and has_active_attack(mon)]  # Existing fight2 admission range.
        y, x = int(bl.y), int(bl.x)
        immediate = [(my, mx, mon) for my, mx, mon in nearby
                     if max(abs(y - my), abs(x - mx)) <= melee_reach(mon)]
        early_cover = pickup_ward is not None or (refuge is not None and refuge.from_combat_pickup)
        # An unseen contact marker can appear on a sound ward. Loss of HP
        # or a projectile still invalidates this refuge on the next turn.
        cover_unsafe = any(has_ranged_attack(mon.mname) or a.global_logic.dive._ignores_elbereth(mon)
                           for _, _, mon in nearby if not early_cover or mon.mname != 'unknown')

        if refuge is None:
            if pickup_ward is not None:
                if cover_unsafe or a.global_logic.dive.shot_recently():
                    a._soko_pickup_ward = None
                    yield False
                yield True
                a._soko_pickup_ward = None
                self.refuge = Refuge(pickup_ward[0], hp, now, verified=True, from_combat_pickup=True)
                self.journal(dict(event='sokoban_retreat_started', here=here(a), turn=now, hp=hp,
                                  reason='combat_pickup_ward'))
                a.search(strategic_owned=True)
                return
            # Only start from an observed fast melee threat and a legal
            # one-step refuge outside the observed attack envelopes.
            if cover_unsafe or not any(mon.mmove > NORMAL_SPEED for _, _, mon in immediate):
                yield False
            # mon.c:642-672 and monmove.c:603-649. A melee-only monster
            # must reserve one of its movement allotments for attacking.
            # At a command boundary in the zoo, take a step beyond that
            # reach before the next combat action spends the hero's turn.
            if door is not None and (intact or a.global_logic.dive.shot_recently() or not any(
                    mon.mmove > NORMAL_SPEED and max(abs(y - my), abs(x - mx)) < melee_reach(mon)
                    for my, mx, mon in immediate)):
                yield False
            dis = a.walking_bfs()
            exits = []
            for ty, tx in a.neighbors(y, x, shuffle=False):
                if dis[ty, tx] != 1 or level.objects[ty, tx] in G.TRAPS:
                    continue
                if door is not None and level.objects[ty, tx] not in G.FLOOR:
                    continue
                clearance = min(max(abs(ty - my), abs(tx - mx)) - melee_reach(mon) + (door is not None)
                                for my, mx, mon in nearby)
                if clearance > 0:
                    door_distance = abs(ty - door[0]) + abs(tx - door[1]) if door is not None else 0
                    exits.append((clearance, -door_distance, (int(ty), int(tx))))
            if not exits:
                yield False
            _, _, target = max(exits)
            yield True
            self.last_started_turn = now
            self.refuge = Refuge(tuple(here(a)[:2]) + target, hp, now, from_zoo=door is not None)
            self.journal(dict(event='sokoban_retreat_started', here=here(a), target=list(target),
                              turn=now, hp=hp, threats=[mon.mname for _, _, mon in immediate],
                              from_zoo=door is not None))
            a.move(*target)
            return

        if tuple(here(a)) != refuge.position or hp < refuge.hp or cover_unsafe or a.global_logic.dive.shot_recently():
            self._finish('cover_invalidated')
            yield False
        if hp > refuge.hp:
            refuge.hp, refuge.last_heal = hp, now
        if hp >= RECOVERY_HP * bl.max_hitpoints and (refuge.from_combat_pickup or refuge.from_zoo or not nearby):
            self._finish('recovered')
            yield False
        if now - refuge.last_heal >= NO_HEAL_TURNS:
            self._finish('no_healing_progress')
            yield False

        # monmove.c:164-184. Elbereth applies on the occupied square and can
        # be rubbed out. Re-read the native engraving throughout recovery.
        if not intact:
            if refuge.from_combat_pickup:
                self._finish('no_protective_engraving')
                yield False
            # One more write can repair established cover after two typos.
            # The usual backoff applies unless both failures came from this
            # recovery and the observed melee pressure is still tolerable.
            repair_under_pressure = (refuge.verified and all(mon.mmove <= NORMAL_SPEED for _, _, mon in immediate)
                                     and 2 * sum(their_dpt(mon.mname, bl.armor_class)
                                                 for _, _, mon in immediate) < hp)
            retry_after_backoff = refuge.engraving_attempts == 2 and repair_under_pressure
            first_zoo_ward = refuge.from_zoo and not refuge.verified and not refuge.engraving_attempts
            if ((immediate and not repair_under_pressure and not first_zoo_ward) or not a.can_engrave()
                    or (a.elbereth_blocked() and not retry_after_backoff)
                    or refuge.engraving_attempts >= (3 if refuge.verified else 2)):
                self._finish('no_protective_engraving')
                yield False
        yield True
        before = a.step_count
        if intact:
            refuge.verified = True
            refuge.engraving_attempts = 0
            a.search(strategic_owned=refuge.from_combat_pickup or refuge.from_zoo)
        else:
            refuge.engraving_attempts += 1
            a.engrave('Elbereth', retry=not refuge.from_zoo)
            self.journal(dict(event='sokoban_retreat_engraving', here=here(a), turn=int(a.blstats.time),
                              engraving=a.inventory.engraving_below_me, visible_threat=bool(nearby)))
        # Fast heroes can take a native action without advancing blstats.time.
        if a.step_count == before or (a.blstats.time == now and not (refuge.from_combat_pickup or refuge.from_zoo)):
            self._finish('no_native_turn')
