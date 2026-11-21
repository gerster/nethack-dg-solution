"""Keep a wounded Sokoban retreat bound to its refuge across turns."""
from dataclasses import dataclass

from autoascend.combat.monster_utils import has_active_attack
from autoascend.dive_logic import ELBERETH_REST_BELOW
from autoascend.glyph import G, Hunger
from autoascend.level import Level
from autoascend.strategy import Strategy
from escalation import has_ranged_attack, their_dpt
from .loot import here


NORMAL_SPEED = 12  # NetHack 3.6.7 permonst.h:71, mon.c:639-672,774-779.
RECOVERY_HP = 0.60
NO_HEAL_TURNS = 32  # Allow two ordinary low-level healing intervals (allmain.c:492-515).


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


class SokobanRetreat:
    def __init__(self, agent, journal):
        self.agent = agent
        self.journal = journal
        self.refuge = None
        self.last_started_turn = None

    def _finish(self, reason):
        a = self.agent
        self.refuge = None
        self.journal(dict(event='sokoban_retreat_finished', reason=reason, here=here(a),
                          turn=int(a.blstats.time), hp=int(a.blstats.hitpoints)))

    @Strategy.wrap
    def strategy(self, recent_handoff):
        a = self.agent
        bl, level = a.blstats, a.current_level()
        now, hp = int(bl.time), int(bl.hitpoints)
        refuge = self.refuge
        pickup_ward = getattr(a, '_soko_pickup_ward', None)
        if refuge is None and pickup_ward is None and (
                level.dungeon_number != Level.SOKOBAN or not recent_handoff() or now == self.last_started_turn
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
            dis = a.walking_bfs()
            exits = []
            for ty, tx in a.neighbors(y, x, shuffle=False):
                if dis[ty, tx] != 1 or level.objects[ty, tx] in G.TRAPS:
                    continue
                clearance = min(max(abs(ty - my), abs(tx - mx)) - melee_reach(mon)
                                for my, mx, mon in nearby)
                if clearance > 0:
                    exits.append((clearance, (int(ty), int(tx))))
            if not exits:
                yield False
            _, target = max(exits)
            yield True
            self.last_started_turn = now
            self.refuge = Refuge(tuple(here(a)[:2]) + target, hp, now)
            self.journal(dict(event='sokoban_retreat_started', here=here(a), target=list(target),
                              turn=now, hp=hp, threats=[mon.mname for _, _, mon in immediate]))
            a.move(*target)
            return

        if tuple(here(a)) != refuge.position or hp < refuge.hp or cover_unsafe or a.global_logic.dive.shot_recently():
            self._finish('cover_invalidated')
            yield False
        if hp > refuge.hp:
            refuge.hp, refuge.last_heal = hp, now
        if hp >= RECOVERY_HP * bl.max_hitpoints and (refuge.from_combat_pickup or not nearby):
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
            if ((immediate and not repair_under_pressure) or not a.can_engrave()
                    or (a.elbereth_blocked() and not retry_after_backoff)
                    or refuge.engraving_attempts >= (3 if refuge.verified else 2)):
                self._finish('no_protective_engraving')
                yield False
        yield True
        before = a.step_count
        if intact:
            refuge.verified = True
            refuge.engraving_attempts = 0
            a.search(strategic_owned=refuge.from_combat_pickup)
        else:
            refuge.engraving_attempts += 1
            a.engrave('Elbereth')
            self.journal(dict(event='sokoban_retreat_engraving', here=here(a), turn=int(a.blstats.time),
                              engraving=a.inventory.engraving_below_me, visible_threat=bool(nearby)))
        # Fast heroes can take a native action without advancing blstats.time.
        if a.step_count == before or (a.blstats.time == now and not refuge.from_combat_pickup):
            self._finish('no_native_turn')
