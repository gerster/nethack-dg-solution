"""Active combat survival, Elbereth holding, danger wands, and stair retreats for DiveLogic."""
import functools
import os
import re

import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A

from .. import jf_config, jf_log, objects as O, power, utils
from ..character import Character
from ..exceptions import AgentChangeStrategy, AgentFinished, AgentPanic
from ..glyph import C, G, Hunger, MON, SS
from ..item import Item, flatten_items
from ..level import Level
from ..strategy import Strategy

ROOM_FLOOR = frozenset({SS.S_room, SS.S_darkroom})
PLAIN_FLOOR = frozenset({SS.S_room, SS.S_darkroom, SS.S_corr, SS.S_litcorr})
WET = frozenset({SS.S_pool, SS.S_water, SS.S_lava})
CORRIDORS = frozenset({SS.S_corr, SS.S_litcorr})
GEHENNOM = 1
MAIN_LINE = (Level.DUNGEONS_OF_DOOM, GEHENNOM)

ELBERETH_REST_BELOW = 0.4
ELBERETH_REST_UNTIL = 0.85
ONSCARY_IMMUNE = frozenset({'Wizard of Yendor', 'Angel', 'Death', 'Famine', 'Pestilence'})
LAWFUL_WARD_IMMUNE = frozenset({'Aleax', 'Archon', 'couatl', 'ki-rin'})
RANGED_MONSTERS = frozenset((
    'winter wolf cub', 'winter wolf', 'hell hound pup', 'hell hound', 'red naga', 'black naga',
    'golden naga', 'guardian naga', 'cobra', 'lich', 'demilich', 'master lich', 'arch-lich',
    'kobold shaman', 'orc shaman', 'gnomish wizard', 'energy vortex', 'yellow light', 'black light',
    'mind flayer', 'master mind flayer', 'titan', 'couatl', 'ki-rin', 'Aleax', 'Angel',
    'nalfeshnee', 'pit fiend', 'balrog', 'djinni', 'storm giant'))
_GAZE_MONSTERS = frozenset(('pyrolisk', 'beholder', 'Archon', 'umber hulk', 'Medusa', 'Baalzebub'))
RETREAT_BELOW = 0.35
RETREAT_MAX_DISTANCE = 12
ARRIVAL_WATCH_TURNS = 30
RETREAT_FAST_LOSS = 0.3
RETREAT_WINDOW = 3
CROWD_SIZE = 3
CROWD_RADIUS = 6
SCOUT_RADIUS = 12
BOSS_MONSTERS = ('minotaur', 'ettin', 'titan', 'lich', 'demilich', 'master lich', 'arch-lich',
                 'purple worm', 'green slime', 'cockatrice', 'Olog-hai', 'ogre king', 'soldier',
                 'sergeant', 'lieutenant', 'captain', 'mind flayer', 'master mind flayer',
                 'energy vortex', 'black dragon', 'red dragon', 'white dragon', 'blue dragon',
                 'green dragon', 'yellow dragon', 'orange dragon', 'silver dragon', 'gray dragon')
ARRIVAL_RETREAT_REST = 150


def _hold_loop(func):
    """HOLD_LOOP for one-action 'hold' strategies (Elbereth rest, demon vigil, faint guard).

    agent.preempt() re-runs the underlying strategy after a preempting body returns, and the upper hooks
    fire only on the next step's update: one step of a lower strategy always ran between two hold actions --
    an exploration move off the Elbereth (the IDLE guard re-engraved on a new square every turn, gc-idle
    public T10183-10185), or fight2's attack/throw from the square. With the flag the body repeats while the
    strategy's own condition holds, like fight2's loop; higher-priority preempts still interrupt it through
    their update hooks. Apply below @Strategy.wrap."""
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        gen = func(self, *args, **kwargs)
        if not next(gen):
            yield False
            return
        yield True
        agent = self.agent
        while True:
            steps = agent.step_count
            try:
                next(gen)
            except StopIteration:
                pass
            # no step taken (e.g. an engrave that was refused): never spin
            # HOLD_LOOP_RESCUE: the loop only once a prayer has failed (the rescue dive), the tour unchanged
            if agent.step_count == steps:
                return
            gen = func(self, *args, **kwargs)
            if not next(gen):
                return
    return wrapper


class ActiveCombatMixin:
    def _ignores_elbereth(self, mon):
        # monmove.c onscary(): @ humans and elves (incl. shopkeepers, guards, priests), minotaurs,
        # peacefuls and blind monsters are not scared; nothing is in Gehennom. permonst.mlet is the
        # monster class as a character (ord() == class number), not the display symbol.
        # Also useless: monsters that hurt from range (breath, spit, spells) -- a b3a dive rested on
        # Elbereth at Dlvl 25 next to a yellow dragon and died to its acid breath.
        mlet = getattr(mon, 'mlet', '')
        cls = ord(mlet) if isinstance(mlet, str) and len(mlet) == 1 else -1
        name = getattr(mon, 'mname', '')
        if name in _GAZE_MONSTERS:
            return True   # (ours) a gaze needs no contact: monst.c AT_GAZE, mhitu.c:2286-2309 (pyrolisk ignores Elbereth)
        # (port 2026-09-29) monmove.c onscary() also exempts Rodney, Angels, the Riders and (lawful minions)
        return cls in (MON.S_HUMAN, MON.S_DRAGON) or name in ('minotaur', 'unknown') or name in RANGED_MONSTERS or \
            name in ONSCARY_IMMUNE or (name in LAWFUL_WARD_IMMUNE)


    def _melee_ignores_elbereth(self, mon):
        """onscary() for melee only: @ humans and elves (also shopkeepers, guards, priests) and minotaurs
        fight on through Elbereth. Breathers, spitters and casters don't melee a hero standing on it
        (dochug: no mattacku while scared) -- they are no reason to fight instead of digging out. An
        unseen attacker counts only once something hurt us while we stood on an intact Elbereth."""
        mlet = getattr(mon, 'mlet', '')
        cls = ord(mlet) if isinstance(mlet, str) and len(mlet) == 1 else -1
        name = getattr(mon, 'mname', '')
        if name == 'unknown':
            return self.agent.blstats.time - self._hurt_on_elbereth <= 3
        lawful = name in LAWFUL_WARD_IMMUNE
        if lawful and (self.agent.inventory.engraving_below_me or '').lower() == 'elbereth' and                 getattr(self, '_lawful_ward_notice_t', None) != self.agent.blstats.time:
            self._lawful_ward_notice_t = self.agent.blstats.time
            logger = getattr(self.agent, 'log', None)
            if logger is not None:
                logger(f'WARD lawful-minion immunity: {name}; protected waiting is not valid')
        return cls == MON.S_HUMAN or name == 'minotaur' or name in ONSCARY_IMMUNE or lawful


    def pyrolisk_gaze_exposed(self):
        """True if a visible hostile pyrolisk has clear NetHack 3.6.7 couldsee() LOS to hero.

        NetHack 3.6.7 mhitu.c:2286-2309: pyrolisk fiery gaze checks couldsee() at any
        visible distance with no Elbereth check; util/makedefs.c:3275-3345 & vision.c:156-184
        define sight blockers (walls, stone, closed doors, boulders).
        """
        agent = self.agent
        prop = agent.character.prop
        if prop.blind or prop.hallu:
            return False
        if getattr(prop, 'observed_passive_intrinsics', {}).get('fire resistance'):
            return False
        pyros = [m for m in agent.get_visible_monsters() if getattr(m[3], 'mname', '') == 'pyrolisk']
        if not pyros:
            return False
        from ..combat.public_threat import couldsee_clear_path
        lv = agent.current_level()
        bl = agent.blstats
        objs = np.asarray(lv.objects, dtype=np.int16)
        glyphs = np.asarray(getattr(agent, 'glyphs', objs), dtype=np.int16)
        opaque = (
            (~lv.walkable & ~utils.isin(objs, G.FLOOR | G.STAIR_UP | G.STAIR_DOWN | G.TRAPS))
            | utils.isin(objs, G.DOOR_CLOSED)
            | utils.isin(glyphs, G.BOULDER)
        )
        src = (int(bl.y), int(bl.x))
        return any(couldsee_clear_path(opaque, src, (int(m[1]), int(m[2]))) for m in pyros)


    def _near_hostiles(self, radius=2):
        agent = self.agent
        y0, x0 = agent.blstats.y, agent.blstats.x
        return [m for m in agent.get_visible_monsters()
                if max(abs(m[1] - y0), abs(m[2] - x0)) <= radius]


    # mthrowu.c thitu: 'You are hit by <missile>'; buzz()/mbhitm: 'The bolt of lightning hits you!', 'The wand
    # hits you!'. Melee hits read 'The <monster> hits!' (no 'you').
    _RANGED_HIT = re.compile(r"You are hit by |\bhits you[!.]")


    # NetHack 3.6.7 mhitu.c:2286-2309: pyrolisk fiery gaze checks couldsee() with no Elbereth check.
    _RANGED_HIT_GAZE = re.compile(r"You are hit by |\bhits you[!.]|\battacks you with a fiery gaze!")


    # Pure-melee monster classes in NetHack 3.6.7 (monst.c): animals/beasts that cannot wield/throw weapons
    # or zap wands (ranged/breath/spit species in these classes are already in RANGED_MONSTERS / _GAZE_MONSTERS).
    _PURE_MELEE_CLASSES = frozenset((
        MON.S_ANT, MON.S_BAT, MON.S_BLOB, MON.S_DOG, MON.S_FELINE,
        MON.S_JELLY, MON.S_PIERCER, MON.S_PUDDING, MON.S_QUADRUPED,
        MON.S_RODENT, MON.S_RUSTMONST, MON.S_SNAKE, MON.S_SPIDER,
        MON.S_TRAPPER, MON.S_WORM, MON.S_WORM_TAIL, MON.S_XAN, MON.S_XORN,
    ))


    def shot_recently(self):
        """RANGED_ON_ELB: a missile, wand or ray hit us within RANGED_BREAK_TURNS. Elbereth stops only melee
        (monmove.c: a scared monster doesn't melee, but m_move then 'shoot on same turn'), so a hold that
        keeps standing on its square just takes the volleys: base6-public s5 rested on Elbereth at 11/59 HP
        while hill orcs threw daggers and zapped a wand of striking at it until it died (T8806)."""
        # (2026-09-30) not with a fast Elbereth-respecting hitter about: leaving the engraving to it is worse than the
        # volleys (dev148 s10336: shot at 14/88 HP on the Sokoban top level, Elbereth left, the tiger killed it)
        fk = getattr(self, '_fast_hostile_seen', None)
        if fk is not None and self.agent.blstats.time - fk[0] <= 10 and fk[1] in jf_config.WIPE_FAST_NAMES:
            return False
        return self.agent.blstats.time - self._ranged_hit_turn <= jf_config.RANGED_BREAK_TURNS


    def _ttd_low(self, below=5.0):
        """(ours) JF_TRIP_ESCAPE: turns-to-death from the adjacent monsters (mhitu.c to-hit, monst.c attacks) below
        `below`. Trip deaths Minetown -> Sokoban went from half HP to dead in a median 12 turns (owlbear, ogre,
        soldier ants, killer bees), too fast for the 40% HP Elbereth rule."""
        try:
            import escalation
        except Exception:  # noqa: BLE001
            return False
        bl = self.agent.blstats
        adj = [m for m in self.agent.get_visible_monsters() if utils.adjacent((bl.y, bl.x), (m[1], m[2]))]
        dpt = sum(escalation.their_dpt(getattr(m[3], 'mname', ''), bl.armor_class) for m in adj)
        return dpt > 0 and bl.hitpoints / dpt < below


    @Strategy.wrap
    def soko_pre_elbereth(self):
        """(2026-10-09, review #1) SOKO_PRE_ELBERETH: 19/132 disc73 deaths were inside Sokoban -- XL 10, AC -1, trolls,
        leocrottas, mumaks, fire ants; the final fight lasted a median of 3 turns from 62% HP, too fast to react once in
        contact. All of these respect Elbereth. In Sokoban, when a monster we'd lose to alone (agent.fight_outlook)
        comes within 6, engrave Elbereth before contact and let elbereth_rest hold the square."""
        agent = self.agent
        bl = agent.blstats
        lv = agent.current_level()
        in_soko = lv.dungeon_number == Level.SOKOBAN
        in_scope = in_soko
        if not in_scope or agent.character.prop.polymorph or not agent.can_engrave() or (agent.inventory.engraving_below_me or '').lower() == 'elbereth':
            yield False
        last_e = getattr(self, '_soko_pre_e_t', -99)
        last_pos = getattr(self, '_soko_pre_e_pos', None)
        cur_pos = (lv.key(), int(bl.y), int(bl.x))
        cooldown = 10
        if bl.time - last_e < cooldown:
            yield False
        if (agent.elbereth_blocked() or agent.character.prop.blind or agent.character.prop.hallu or
                                           self.shot_recently() or self.pyrolisk_gaze_exposed() or
                                           lv.objects[bl.y, bl.x] in (G.ALTAR | G.FOUNTAIN)):
            yield False
        if lv.objects[bl.y, bl.x] in (G.STAIR_UP | G.STAIR_DOWN):
            yield False
        pm = agent.monster_tracker.peaceful_monster_mask
        threats = []
        near_respect = []
        ignores_near = False
        if in_soko:
            max_d = 6
            single_thr = 0.50 if not agent.is_safe_to_pray(500) else 0.40
            group_thr = 0.35
            group_dist = 5
        else:
            max_d = 6
            single_thr = jf_config.FIGHT_OUTLOOK_BELOW
            group_thr = jf_config.FIGHT_OUTLOOK_BELOW
            group_dist = 4
        _D4_HEAVY_NAMES = frozenset({
            'leocrotta', 'soldier ant', 'fire ant', 'owlbear', 'mumak',
            'troll', 'rock troll', 'ice troll', 'ogre', 'ogre lord', 'ogre king',
            'hill giant', 'stone giant', 'frost giant', 'fire giant', 'ettin',
            'winter wolf', 'warg', 'tiger', 'jaguar', 'yeti', 'warhorse',
            'water demon', 'minotaur', 'zruty', 'flesh golem',
            'forest centaur', 'plains centaur', 'mountain centaur',
        })
        _SOKO_APEX_NAMES = frozenset({
            'leocrotta', 'mumak', 'troll', 'rock troll', 'ice troll',
            'ogre lord', 'ogre king', 'zruty', 'flesh golem', 'winged gargoyle',
            'jabberwock', 'minotaur', 'titan', 'black unicorn', 'warhorse',
            'forest centaur', 'plains centaur', 'mountain centaur',
            'soldier ant', 'fire ant', 'owlbear', 'carnivorous ape',
            'fire elemental', 'air elemental', 'water elemental', 'earth elemental',
        })
        for m in agent.get_visible_monsters():
            d = max(abs(m[1] - bl.y), abs(m[2] - bl.x))
            if pm[m[1], m[2]]:
                continue
            if d <= 2 and self._ignores_elbereth(m[3]):
                ignores_near = True
            if 2 <= d <= max_d and getattr(m[3], 'mmove', 12) > 3 and not self._ignores_elbereth(m[3]):
                if d <= group_dist:
                    near_respect.append(m)
                o = agent.fight_outlook([m])
                if o is not None and o < single_thr:
                    threats.append((d, m[3].mname, o))
        if ignores_near:
            yield False
        if not threats and len(near_respect) >= 2:
            o_grp = agent.fight_outlook(near_respect)
            if o_grp is not None and o_grp < group_thr:
                threats.append((min(max(abs(m[1] - bl.y), abs(m[2] - bl.x)) for m in near_respect),
                                '+'.join(m[3].mname for m in near_respect[:2]), o_grp))
        if not threats:
            yield False
        yield True
        self._soko_pre_e_t = bl.time
        self._soko_pre_e_pos = cur_pos
        agent.log(f'SOKO_PRE_ELBERETH {threats[:3]}: engraving before contact')
        agent.engrave('Elbereth')
        max_rewrites = (1)
        for _ in range(max_rewrites):
            if (agent.inventory.engraving_below_me or '').lower() == 'elbereth':
                break
            if (not agent.can_engrave() or agent.elbereth_blocked()
                    or agent.character.prop.blind or agent.character.prop.hallu
                    or any(max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 1
                           and not pm[m[1], m[2]] for m in agent.get_visible_monsters())):
                break
            agent.log(f'SOKO_PRE_ELBERETH_TURBO rewriting garbled {agent.inventory.engraving_below_me!r} before contact')
            agent.engrave('Elbereth')
        self._elbereth_resting = True


    @Strategy.wrap
    def outlook_heal(self):
        """(2026-10-09, priority redesign step 2) OUTLOOK_HEAL: the fight is predicted lost (agent.losing_fight) and HP is
        below 60%: quaff a known healing potion now instead of waiting for the critical-HP rules."""
        agent = self.agent
        bl = agent.blstats
        if agent.character.prop.polymorph or bl.hitpoints >= 0.6 * bl.max_hitpoints or not agent.losing_fight():
            yield False
        pot = None
        for name in ('full healing', 'extra healing', 'healing'):
            pot = next((i for i in agent.inventory.items if i.category == nh.POTION_CLASS and i.is_unambiguous() and
                        i.object.name == name), None)
            if pot is not None:
                break
        if pot is None and bl.hitpoints >= 0.25 * bl.max_hitpoints:
            for name in ('full healing', 'extra healing', 'healing'):
                pot = next((i for i in flatten_items(agent.inventory.items)
                            if i.category == nh.POTION_CLASS and i.is_unambiguous() and i.object.name == name), None)
                if pot is not None:
                    break
        if pot is None:
            yield False
        yield True
        pot = agent.inventory.move_to_inventory(pot)
        agent.log(f'OUTLOOK_HEAL quaffing {pot.text!r} at {bl.hitpoints}/{bl.max_hitpoints}')
        agent.inventory.quaff(pot)


    def _elbereth_rest_damage_blocked(self, near, mode='rest'):
        """Apply the existing failed-rest budget to every rest branch.

        monmove.c:175-181: an intact word does not protect against blind
        monsters. Public HP changes can disprove shelter without knowing
        a monster's hidden blindness or guessing its individual identity.
        """
        agent, bl = self.agent, self.agent.blstats
        if agent.elbereth_blocked():
            self._elbereth_resting = False
            self._rest_hp_prev = None
            if mode != 'rest' and getattr(self, '_ward_handoff_logged', None) != bl.time:
                self._ward_handoff_logged = bl.time
                agent.log(f'ELBERETH shared failed-rest handoff: {mode} respects active backoff')
            return True
        here = (agent.current_level().key(), bl.y, bl.x)
        prev = getattr(self, '_rest_hp_prev', None)
        adj_h = [m for m in near if max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 1]
        # NetHack 3.6.7 monmove.c:164-184, mhitu.c:2286-2309: Elbereth does not stop
        # non-adjacent gaze, ranged, or unseen damage. When ELBERETH_BREAK_NONADJ_DAMAGE
        # is enabled, repeated HP drops on the same square trigger the backoff even with no adjacent hostile.
        inv_ = getattr(agent, 'inventory', None)
        hp_low_typo = bl.hitpoints * 5 < bl.max_hitpoints * 2
        if (not hp_low_typo and adj_h and bl.hitpoints * 5 < bl.max_hitpoints * 3):
            try:
                import escalation
                adj_dpt = sum(escalation.their_dpt(m[3].mname, bl.armor_class) for m in adj_h)
                hp_low_typo = adj_dpt > 0 and (bl.hitpoints / adj_dpt) < 3.0
            except Exception:  # noqa: BLE001
                hp_low_typo = False
        typo_retry_window = (
            bool(adj_h) and inv_ is not None and (inv_.engraving_below_me or '').lower() != 'elbereth' and not any(self._melee_ignores_elbereth(m[3]) for m in adj_h) and not agent.character.prop.blind and not agent.character.prop.hallu and hp_low_typo and agent.losing_fight()
        )
        if (not typo_retry_window and bool(adj_h) and inv_ is not None and (inv_.engraving_below_me or '').lower() != 'elbereth' and not any(self._melee_ignores_elbereth(m[3]) for m in adj_h) and not agent.character.prop.blind and not agent.character.prop.hallu and any(getattr(m[3], 'mname', '') in ('water demon', 'Juiblex', 'Yeenoghu')
                        for m in adj_h)):
            typo_retry_window = True
        if not typo_retry_window and prev is not None and prev[0] == here and bl.hitpoints < prev[1] and bl.time - prev[2] <= 3:
            hits = [t for t in self.__dict__.setdefault('_rest_hits', []) if bl.time - t <= 10] + [bl.time]
            self._rest_hits = hits
            if len(hits) >= 2:
                agent._elbereth_block = (here, bl.time + 20)
                self._rest_hits = []
                self._elbereth_resting = False
                self._rest_hp_prev = None
                names = [m[3].mname for m in (adj_h or near)]
                agent.log(f'ELBERETH not protecting us ({len(hits)} hits in 10 turns at {bl.hitpoints}/'
                          f'{bl.max_hitpoints} HP, {names}): fighting instead')
                agent.log(f'ELBERETH shared failed-rest handoff: {mode} yields to survival control')
                return True
        self._rest_hp_prev = (here, bl.hitpoints, bl.time)
        return False


    @Strategy.wrap
    @_hold_loop
    def elbereth_rest(self):
        agent = self.agent
        bl = agent.blstats
        if self.shot_recently():
            self._elbereth_resting = False
            yield False
        resting = self._elbereth_resting
        threshold = ELBERETH_REST_UNTIL if resting else ELBERETH_REST_BELOW
        if not resting and jf_config.SOKO_TOP_REST and agent.current_level().key() == (Level.SOKOBAN, 1):
            # (2026-09-30) the top level's zoo pours out while we fight in its doorway: rest on Elbereth from 60% HP
            # there, not 40% (dev80 s10290: 38/86 = 44% entering the zoo -> engulfed by an ochre jelly, dead)
            top_thr = jf_config.SOKO_TOP_REST
            threshold = max(threshold, top_thr)
        elif (not resting and agent.current_level().key()[0] == Level.SOKOBAN and agent.current_level().key()[1] in (2, 3, 4) and not agent.is_safe_to_pray(500)):
            threshold = max(threshold, 0.55)
        # (2026-10-10) DRAINER_ELBERETH: a level drainer next to us (barrow wight's sword, vampires' bite: AD_DRLI) costs
        # levels for good -- hunt11 s10968 went XL 9 -> 5 trading blows with a barrow wight, then died. They respect
        # Elbereth: rest on it from 90% HP. (Not wraiths: their corpse is a level back.)
        if any(
                getattr(m[3], 'mname', '') in ('barrow wight', 'vampire', 'vampire lord', 'nalfeshnee') and
                max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 2 for m in agent.get_visible_monsters()):
            threshold = max(threshold, 0.9)
        # (2026-09-30) FAST_KILLER_VIGIL: a fast hitter that respects Elbereth (a leocrotta: speed 18, 3 attacks) flees
        # off the rest radius and is back before we can react -- dev64 s10313 walked off its Elbereth at 50/74 HP two
        # turns after 'The leocrotta turns to flee', re-engraved next to it and took 31+19 in one turn (dead). 17 of 44
        # Sokoban deaths today were leocrottas. While one was seen within 20 turns, stay on the engraving (searching
        # keeps it) until HP is 90%+.
        vigil = False
        try:
            import escalation
            for m in agent.get_visible_monsters():
                pm = m[3]
                if getattr(pm, 'mmove', 0) > 12 and not self._ignores_elbereth(pm) and \
                        max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 8 and \
                        not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]:
                    self._fast_hostile_seen = (bl.time, getattr(pm, 'mname', '?'))   # for wipe_hold_elbereth
                if getattr(pm, 'mmove', 0) > 12 and not self._ignores_elbereth(pm) and \
                        max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 8 and \
                        2 * escalation.their_dpt(getattr(pm, 'mname', ''), bl.armor_class) >= bl.hitpoints:
                    self._fast_killer_seen = (bl.time, getattr(pm, 'mname', '?'))
        except Exception:  # noqa: BLE001
            pass
        seen = getattr(self, '_fast_killer_seen', None)
        vigil = seen is not None and bl.time - seen[0] <= 20 and bl.hitpoints < 0.9 * bl.max_hitpoints and \
            (agent.inventory.engraving_below_me or '').lower() == 'elbereth' and not agent.character.prop.blind
        # (2026-10-10) never hold the engraving against something that ignores it (disc134 s10348: 'staying on the
        # engraving' for a panther seen earlier while a Grey-elf -- an @ -- cut it down), nor on hallucinated names
        # (s10352 re-engraved next to 'Dispater')
        ignorer_adj = any(self._ignores_elbereth(m[3]) and max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 1
                          for m in agent.get_visible_monsters())
        if ignorer_adj or agent.character.prop.hallu or self.pyrolisk_gaze_exposed():
            vigil = False
        # (2026-10-10) the engraving got smudged ('[l erc?h' after an ochre jelly engulfed us) with the fast killer
        # next to us: write it again instead of trading blows (hunt4 s10920: 48 -> 0 HP vs a leocrotta in 2 turns)
        fh = getattr(self, '_fast_hostile_seen', None)
        try:
            import escalation as _esc
            # only a fast hitter that can kill us within ~3 turns (hunt6: re-engraved next to a kitten / giant ant
            # it should simply kill, taking hits while writing)
            fk_adj = fh is not None and bl.time - fh[0] <= 2 and any(
                getattr(m[3], 'mname', '') == fh[1] and utils.adjacent((m[1], m[2]), (bl.y, bl.x)) and
                3 * _esc.their_dpt(fh[1], bl.armor_class) >= bl.hitpoints
                for m in agent.get_visible_monsters())
        except Exception:  # noqa: BLE001
            fk_adj = False
        # at most 3 re-engraves per 50 turns, then a 100-turn pause (hunt7: 600 turns re-engraving next to a gray
        # unicorn while HP kept falling -- if writing doesn't stop the damage, fight)
        rh = [t for t in self.__dict__.setdefault('_reengrave_t', []) if bl.time - t <= 50]
        self._reengrave_t = rh
        if len(rh) >= 3:
            self._reengrave_off = bl.time + 100
            self._reengrave_t = []
        if bl.time < getattr(self, '_reengrave_off', -1):
            fk_adj = False
        if fk_adj and not vigil and not ignorer_adj and not agent.character.prop.hallu and bl.hitpoints < 0.6 * bl.max_hitpoints and (agent.inventory.engraving_below_me or '').lower() != 'elbereth' and not agent.elbereth_blocked() and agent.can_engrave() and not agent.character.prop.blind:
            if self._elbereth_rest_damage_blocked(self._near_hostiles(), 'reengrave'):
                yield False
            yield True
            self._elbereth_resting = True
            agent.log(f'ELBERETH vigil: re-engraving next to the {fh[1]} '
                      f'(engraving {(agent.inventory.engraving_below_me or "")!r}, HP {bl.hitpoints}/{bl.max_hitpoints})')
            self._reengrave_t.append(bl.time)
            agent.engrave('Elbereth')
            return
        if vigil:
            if self._elbereth_rest_damage_blocked(self._near_hostiles(), 'vigil'):
                yield False
            if not getattr(self, '_vigil_logged', None) == (seen[1], seen[0] // 20):
                self._vigil_logged = (seen[1], seen[0] // 20)
                agent.log(f'ELBERETH vigil: a {seen[1]} was near {bl.time - seen[0]} turns ago, HP '
                          f'{bl.hitpoints}/{bl.max_hitpoints}: staying on the engraving')
            yield True
            self._elbereth_resting = True
            agent.search()
            return
        # a fast hitter (a leocrotta took a dive from 100 to 14 HP in 6 turns) can't be outrun: hide
        # behind Elbereth as soon as HP falls fast, not only below 40%
        falling = not resting and (self._fast_hp_loss() or self._ttd_low() or agent.losing_fight()) and \
            bl.time >= getattr(self, '_rest_off_until', -1)
        if (bl.hitpoints >= threshold * bl.max_hitpoints and not falling) or \
                agent.current_level().dungeon_number == GEHENNOM:
            self._elbereth_resting = False
            yield False
        if self._dig_escape_action() is not None:
            # a digger digs on its Elbereth instead of resting on it: the hole leaves this level's monsters
            # behind (base-public s0 rested among Medusa-4's snakes, then fought them from the square)
            self._elbereth_resting = False
            yield False
        near = self._near_hostiles()
        # a lone weak monster is better killed than hidden from (engraving gives it a free hit)
        if len(near) == 1 and getattr(near[0][3], 'mlevel', 99) <= 2 and bl.hitpoints >= 6:
            self._elbereth_resting = False
            yield False
        # REST_FIGHT_WEAK: ... at any HP when one blow kills it (makemon difficulty <= 2, not faster than us): the
        # engraving is a sure free attack and a dust typo (1 in 25 letters, 28% per word) another; our swing kills
        # ~3 times in 4. With HOLD_LOOP the rest really holds, and an XL2 at 5/20 HP died engraving twice next to a
        # goblin that the leaked attack used to kill (gc-h3smoke public s4 vs base3)
        # (2026-09-30) blind is fine on our own BURNED Elbereth (lightning blinds; monsters still see the engraving)
        burned_here = getattr(agent, '_burned_elbereth', None) == (agent.current_level().key(), bl.y, bl.x)
        impaired_engrave = False
        if ((agent.current_level().dungeon_number == Level.SOKOBAN)) and not burned_here:
            # engrave.c:1055-1057: dust Elbereth fails 99.6% while hallu, 90% while stunned, 71% while confused.
            pmask = int(getattr(bl, 'prop_mask', 0))
            impaired_engrave = bool(agent.character.prop.hallu) or bool(pmask & nh.BL_MASK_HALLU)
        if not near or any(self._ignores_elbereth(m[3]) for m in near) or self.pyrolisk_gaze_exposed() or \
                (agent.character.prop.blind and not burned_here) or impaired_engrave or agent.character.prop.polymorph:
            self._elbereth_resting = False
            yield False
        engraving = (agent.inventory.engraving_below_me or '').lower()
        if burned_here and agent.character.prop.blind:
            engraving = 'elbereth'   # can't read it blind (engrave.c: sensed only by touch), but we burned it
        if agent.elbereth_blocked() or (engraving != 'elbereth' and not agent.can_engrave()):
            _free_elb = (
                agent.has_free_hand()
                if (callable(getattr(agent, 'has_free_hand', None)))
                else not agent.hands_welded()
            )
            self._elbereth_resting = False
            yield False
        # (bug fix 2026-09-29) Elbereth stalemate: a crowd that respects it waits around us while we're at full HP, and
        # the fast-loss / ttd trigger restarts the rest every step (b22_1 s57657: 7618 restarts over ~6000 turns, then
        # Fainting; rep 10/216 games). After 100 turns of resting at >= 90% HP on one square, that trigger is off for
        # 150 turns: fight from here or walk away (a real HP drop still rests).
        here = (agent.current_level().key(), bl.y, bl.x)
        st = getattr(self, '_full_rest', None)
        if bl.hitpoints >= 0.9 * bl.max_hitpoints:
            if st is None or st[0] != here or bl.time - st[2] > 20:
                st = self._full_rest = [here, bl.time, bl.time]
            st[2] = bl.time
            stalemate_lim = 100
            if (agent.current_level().dungeon_number == Level.SOKOBAN and agent.losing_fight() and any(getattr(m[3], 'mmove', 0) > 12 and not self._ignores_elbereth(m[3]) for m in near)):
                stalemate_lim = 250
            if bl.time - st[1] >= stalemate_lim:
                self._full_rest = None
                self._rest_off_until = bl.time + 150
                self._elbereth_resting = False
                agent.log(f'ELBERETH stalemate: {bl.time - st[1]} turns resting at full HP among '
                          f'{[m[3].mname for m in near][:6]}: no rest trigger for 150 turns')
                yield False
        else:
            self._full_rest = None
        if self._elbereth_rest_damage_blocked(near):
            self._elbereth_resting = False
            yield False
        yield True
        if os.environ.get("JF_REST_TRACE") == "1":
            cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION]) if agent.last_observation is not None else 0
            flags = [n for n, m in (('conf', nh.BL_MASK_CONF), ('stun', nh.BL_MASK_STUN), ('hallu', nh.BL_MASK_HALLU),
                                    ('blind', nh.BL_MASK_BLIND)) if cond & m]
            agent.log(f'REST step: cond={flags} hp={bl.hitpoints}/{bl.max_hitpoints} engr={engraving!r} '
                      f'near={[(m[3].mname, int(m[0])) for m in near]} msg={(agent.message or "")[:90]!r}')
        if not self._elbereth_resting:
            agent.log(f'ELBERETH rest start: {[m[3].mname for m in near]}')
        self._elbereth_resting = True
        self._hold_squares.add((agent.current_level().key(), bl.y, bl.x))
        if engraving != 'elbereth':
            agent.engrave('Elbereth')
            return
        if bl.hunger_state >= Hunger.HUNGRY:
            # (ours) resting on Elbereth is the safe moment to eat; the rest loop never let the (lower-priority) eating
            # strategy run, and bots fainted on their Elbereth square with food rations in the pack
            food = [i for i in agent.edible_carried_food()
                    if not agent.inventory.tin_eating_blocked(i)]
            if food:
                agent.log(f'ELBERETH rest: eating {food[0].text!r} while the monsters keep away')
                agent.inventory.eat(food[0])
                return
            # An eligible corpse under the ward cannot reach the lower-priority
            # floor-eating strategy while this rest holds. Reuse its age, shop,
            # cure-reserve and identity checks, without leaving this square.
            # NetHack 3.6.7: monmove.c:164-184; eat.c:52-53,1606-1624.
            if agent.eat_corpses_from_ground(only_below_me=True).run(return_condition=True):
                agent.log('ELBERETH rest: underfoot corpse handoff completed')
                return
        agent.search()


    WATER_DEMON = None


    @Strategy.wrap
    @_hold_loop
    def water_demon_vigil(self):
        """A water demon released by a fountain dip summons other demons whenever it attacks in melee
        (mhitu.c, 1 in 13): one fetched Yeenoghu within two turns. Demons respect Elbereth and a scared
        monster doesn't melee, so stand on Elbereth (never attacking from it) while one is close."""
        agent = self.agent
        turn = agent.blstats.time
        if 'You unleash a water demon' in agent.message:
            self._demon_vigil_until = turn + (jf_config.DEMON_VIGIL_TURNS)
        if self.shot_recently():
            yield False
        level = agent.current_level()
        if level.dungeon_number == GEHENNOM:
            yield False
        if type(self).WATER_DEMON is None:
            type(self).WATER_DEMON = MON.from_name('water demon')
        y0, x0 = agent.blstats.y, agent.blstats.x
        # DEMON_FIX: hold while a demon is anywhere close, not just within 2 -- at 3+ fight2 threw daggers
        # at it from the Elbereth square, which erases the engraving (jf14 s11: 'Olbereth', then melee)
        radius = jf_config.DEMON_VIGIL_RADIUS
        all_demons = list(zip(*utils.isin(agent.glyphs, [type(self).WATER_DEMON]).nonzero()))
        if not agent.character.prop.hallu and callable(getattr(agent, 'get_visible_monsters', None)):
            pm_e = getattr(getattr(agent, 'monster_tracker', None), 'peaceful_monster_mask', None)
            all_demons = [
                (int(my_d), int(mx_d))
                for _, my_d, mx_d, mon_d, _ in agent.get_visible_monsters()
                if (pm_e is None or not pm_e[my_d, mx_d])
                and getattr(mon_d, 'mname', '') in ('water demon', 'Juiblex', 'Yeenoghu')
            ]
        if turn > self._demon_vigil_until:
            yield False
        demons = [p for p in all_demons if max(abs(p[0] - y0), abs(p[1] - x0)) <= radius]
        if not demons:
            yield False
        engraving = (agent.inventory.engraving_below_me or '').lower()
        # DEMON_FIX: the dip leaves us standing on the fountain, where 'You can't write on the fountain!':
        # the old vigil gave up there and fought -- the demon summoned three more in three turns and an
        # XL7 died at T14764 (jf16 s8). Step off to the free square farthest from the demons first.
        free_fn = getattr(agent, 'has_free_hand', None)
        hero_can_write = (not getattr(agent.character.prop, 'polymorph', False)) and (
            free_fn() if callable(free_fn)
            else not (callable(getattr(agent, 'hands_welded', None)) and agent.hands_welded())
        )
        if not hero_can_write and engraving != 'elbereth':
            yield False
        if engraving != 'elbereth' and (level.objects[y0, x0] in G.FOUNTAIN or not agent.can_engrave()):
            spot = self._demon_step_off(all_demons)
            if spot is None:
                yield False
            yield True
            agent.log(f'DEMON vigil: stepping off the fountain to {spot} to engrave')
            agent.move(*spot)
            return
        if engraving != 'elbereth' and not agent.can_engrave():
            yield False
        yield True
        if engraving != 'elbereth':
            agent.log('DEMON vigil: Elbereth against the water demon')
            agent.engrave('Elbereth')
            if (not agent.character.prop.blind and not agent.character.prop.hallu and (agent.inventory.engraving_below_me or '').lower() != 'elbereth'):
                agent.log(f'DEMON vigil: dust typo {agent.inventory.engraving_below_me!r}, rewriting Elbereth')
                agent.engrave('Elbereth')
            return
        agent.search(1)


    def _demon_step_off(self, demons):
        """An adjacent square we can walk to and engrave on: known floor/corridor (not a fountain, trap,
        door or water), no monster on it; the one farthest from the demons."""
        agent = self.agent
        level = agent.current_level()
        y0, x0 = agent.blstats.y, agent.blstats.x
        best = None
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                y, x = y0 + dy, x0 + dx
                if (dy, dx) == (0, 0) or not (0 <= y < level.walkable.shape[0] and 0 <= x < level.walkable.shape[1]):
                    continue
                terrain = level.objects[y, x]
                if not level.walkable[y, x] or not (terrain in PLAIN_FLOOR or (terrain == -1)) or agent.monster_tracker.monster_mask[y, x] or level.intact_doors[y0, x0] and dy and dx:
                    continue
                far = min((max(abs(p[0] - y), abs(p[1] - x)) for p in demons), default=9)
                if best is None or far > best[0]:
                    best = (far, (y, x))
        return None if best is None else best[1]


    @Strategy.wrap
    def leave_minetown_hallucinating(self):
        """Hallucinating in Minetown every monster looks random, so any fight may hit a peaceful and bring
        the Watch (killing even an angry watchman is murder: Luck -2). Take the nearest stairs out."""
        agent = self.agent
        level = agent.current_level()
        # (bug fix 2026-09-29) Minetown may not be identified yet (disc5 s10106: 3 murders on Mines 3 while hallucinating):
        # dungeon.def puts it on Mines level 3 or 4; a known shop or altar also means town-like peacefuls
        # (fix 2026-09-29) a Mines 3/4 level counts only with town features (doors, fountains, an altar -- Mines fillers have
        # none, see _hunt_level_ok): otherwise hallucinating bots ping-ponged 3 <-> 4 (id2, 130 stair trips)
        town_features = utils.isin(level.objects, G.DOORS, G.FOUNTAIN, G.ALTAR).any()
        maybe_town = level.key() == agent.global_logic.minetown_level or \
            (level.dungeon_number == Level.GNOMISH_MINES and level.level_number in (3, 4) and town_features) or \
            level.shop.any() or bool(level.altars)
        if not agent.character.prop.hallu:
            if getattr(self, '_hallu_left_levels', None):
                self._hallu_left_levels.clear()
            yield False
        if not maybe_town:
            yield False
        if level.dungeon_number == Level.DUNGEONS_OF_DOOM:
            by_h, bx_h = int(agent.blstats.y), int(agent.blstats.x)
            sh_int = getattr(level, 'shop_interior', None)
            in_shop_h = bool(level.shop[by_h, bx_h] or (sh_int is not None and sh_int[by_h, bx_h]))
            inv_h = getattr(agent, 'inventory', None)
            if not in_shop_h and (getattr(inv_h, 'engraving_below_me', None) or '').lower() == 'elbereth':
                yield False
            if level.key() in getattr(self, '_hallu_left_levels', ()):
                yield False
        if (level.dungeon_number != Level.GNOMISH_MINES and (agent.blstats.hitpoints * 3 < agent.blstats.max_hitpoints or agent.blstats.hitpoints < 20)):
            yield False
        dis = agent.bfs()
        if level.key() == (Level.DUNGEONS_OF_DOOM, 1) and \
                utils.isin(level.objects, G.STAIR_UP).any() and \
                getattr(self, '_surface_shop_exit_logged', None) != agent.blstats.time:
            self._surface_shop_exit_logged = agent.blstats.time
            agent.log('HALLU shop escape: exclude surface exit; retain normal survival control')
        _hallu_arr = getattr(self, '_hallu_arrival_stair', None)
        _hallu_arr_cd = 120
        stairs = [(dis[y, x], y, x) for y, x in zip(*utils.isin(level.objects, G.STAIR_UP, G.STAIR_DOWN).nonzero())
                  if (dis[y, x] != -1 and not (
                      level.key() == (Level.DUNGEONS_OF_DOOM, 1) and
                      level.objects[y, x] in G.STAIR_UP) and not (
                      _hallu_arr is not None and _hallu_arr[0] == level.key()
                      and (_hallu_arr[1], _hallu_arr[2]) == (int(y), int(x))
                      and int(agent.blstats.time) - _hallu_arr[3] <= _hallu_arr_cd))]
        # do.c:1124-1136: the surface upstairs exits the dungeon, rather
        # than escaping a shop. Declining its prompt leaves us here; selecting
        # it again starved the scheduler of actual turns in disc194.
        if not stairs:
            yield False
        yield True
        _, y, x = min(stairs)
        if (agent.blstats.y, agent.blstats.x) != (y, x):
            agent.go_to(y, x)
            return
        agent.log('HALLU leaving Minetown')
        _left_key = level.key()
        agent.move('<' if level.objects[y, x] in G.STAIR_UP else '>')
        if agent.current_level().key() != _left_key:
            self.__dict__.setdefault('_hallu_left_levels', set()).add(_left_key)
        self._hallu_arrival_stair = (
            agent.current_level().key(),
            int(agent.blstats.y),
            int(agent.blstats.x),
            int(agent.blstats.time),
        )


    _PASSIVE_SESSILE = frozenset(('brown mold', 'yellow mold', 'green mold', 'red mold', 'shrieker', 'floating eye',
                                  'acid blob', 'gas spore', 'lichen'))


    @Strategy.wrap
    @_hold_loop
    def faint_guard(self):
        """Weak or Fainting, no prayer due yet, and a monster close: stand on Elbereth instead of fighting.

        eat.c newuhs(): the Weak->Fainting transition always faints at once (u.uhs <= WEAK), and every
        later turn faints with rn2(20 - uhunger/10) >= 19 (10%/turn at uhunger -10, 37% at -100), each
        faint lasting 10 - uhunger/10 turns. With no prayer before the 1100-turn gap, 8 of the 18 Dlvl-1
        grind deaths in the HEAD baselines were fainted melee deaths at 63-84 HP (hill orcs public s3/s7,
        a single bat jf14 s6, rothes jf14 s12/jf26 s9, werejackal pack jf25 s14). Scared monsters don't
        melee (monmove.c distfleeck/onscary), so a faint on an Elbereth square is safe from them. Unlike
        FAINT_SHELTER this only holds while a monster is close, so the grind still hunts and eats the rest
        of the time (a lone newt/rat/jackal is still fought: it is food and can't kill us)."""
        agent = self.agent
        bl = agent.blstats
        # FAINT_GUARD_RESCUE: after a failed prayer (the rescue dive) no prayer is coming, but a faint next to a
        # monster still kills before starvation does (base2-jf25 s0/s3: fainted on Dlvl 2-3 of the rescue among
        # a wererat pack / a dwarf zombie and kobold mummy); hold only while the threat is close (no idle hold)
        rescue_guard = (agent.prayer_failed and not self.diving)
        # CAMP_GUARD: a tool-less planned dive (the Mines camp) is guarded like the grind, idle hold included
        _no_prayer_unluck = (
            getattr(agent, '_friday13_unluck', False) and not (int(bl.time) < getattr(agent, '_friday13_luck_safe_until', -1)) and not any(
                i.is_unambiguous() and i.object.name == 'luckstone' and i.status != Item.CURSED
                for i in flatten_items(agent.inventory.items)
            )
        )
        if self.diving and not rescue_guard or bl.hunger_state < Hunger.WEAK or (agent.prayer_failed or _no_prayer_unluck) and not rescue_guard or agent.current_level().dungeon_number == GEHENNOM or agent.character.prop.blind or agent.edible_carried_food():
            yield False
        # a vault guard must be answered and followed (see faint_shelter)
        if utils.isin(agent.glyphs, G.GUARD).any():
            yield False
        if self.shot_recently():
            yield False
        fainting = bl.hunger_state >= Hunger.FAINTING
        # emergency_strategy (above us) prays when the prayer is due; don't hold when it is about to
        if fainting:
            if agent.fainting_prayer_due():
                yield False
        elif agent.is_safe_to_pray(agent._hunger_prayer_gap()) and not agent._eat_before_praying():
            yield False
        y0, x0 = bl.y, bl.x

        def relevant(m):
            # what can't come to us is no threat unless already adjacent, and a passive one not even then
            # (the first version held against a red mold and a floating eye: public s8)
            if getattr(m[3], 'mmove', 12) <= 3:
                return max(abs(m[1] - y0), abs(m[2] - x0)) <= 1 and \
                    getattr(m[3], 'mname', '') not in self._PASSIVE_SESSILE
            return True

        near = [m for m in self._near_hostiles(radius=jf_config.FAINT_GUARD_RADIUS) if relevant(m)]
        # FAINT_GUARD_IDLE: wait out the faints on Elbereth even with nothing in view -- a bat arrived during a
        # faint and killed a 60-HP XL5 before the bot had a conscious turn to react (jf14 s6: 'You stop
        # searching.  The bat misses!  You faint from lack of food.'). From ~30 turns into Weak (the Weak->
        # Fainting faint comes at nutrition 0, ~35-50 turns after Weak begins) until the prayer is due.
        weak_long = self._guard_weak_since is not None and \
            bl.time - self._guard_weak_since >= jf_config.FAINT_GUARD_IDLE_WEAK
        # ... and for a while after holding against a monster: the reactive guard let go when a werejackal
        # fled out of range, the bot walked off its Elbereth and fainted 10 turns later (gc-lf2 public s4)
        idle = (fainting or weak_long or bl.time < self._guard_hold_until) and not rescue_guard
        if idle:
            level = agent.current_level()
            here = level.corpses_to_eat.get((y0, x0), {})
            if any(agent._is_corpse_editable(mid, age) for mid, age in here.items()):
                idle = False   # a meal underfoot: let its existing strategy have it
            elif agent.eat_staple_from_ground().check_condition():
                agent.log('FAINT hold yields to existing underfoot staple meal')
                idle = False
        if (not near and not idle) or any(self._ignores_elbereth(m[3]) for m in near):
            yield False

        def difficulty(m):
            return getattr(m[3], 'difficulty', 99)

        def trivial(m):
            # can't hurt a fainted 50+ HP Valkyrie much and is a meal: newt, jackal, sewer rat, goblin, kobold
            # (makemon difficulty 1, not faster than us)
            return difficulty(m) <= 1 and getattr(m[3], 'mmove', 99) <= 12

        if idle:
            threat = True
        elif fainting:
            # a rescue's faints only get longer (no prayer is coming): a lone newt bit a fainted 44-HP XL5 to death
            # in ~100 turns (rescue agent's SIM jf14 s8), so there a lone trivial monster is fought only above 70%
            fight_above = 0.7 if rescue_guard else 0.5
            threat = not (len(near) == 1 and trivial(near[0]) and bl.hitpoints >= fight_above * bl.max_hitpoints)
        else:
            # Weak: the faint is still up to ~50 turns away; hold only against what a single faint can't
            # afford: a real fighter (difficulty >= 4: hill orc, rothe, giant ant, dwarf, werejackal), a
            # fast biter (bat, giant bat, little dog), or two monsters above difficulty 1. The first version
            # (monster level >= 2) also held against lone iguanas and kobold lords, which a faint survives.
            threat = any(difficulty(m) >= 4 or (difficulty(m) >= 2 and getattr(m[3], 'mmove', 0) > 12)
                         for m in near) or sum(1 for m in near if not trivial(m)) >= 2
            fx = jf_config.FAINT_GUARD_FIGHT_XL
            if threat and fx and bl.experience_level >= fx and bl.hitpoints >= 0.7 * bl.max_hitpoints and \
                    all(difficulty(m) <= bl.experience_level - 3 for m in near):
                # (2026-09-30) hunger loop q11base s97704: Weak at 73/75 HP, XL8, it hid on Elbereth from a rothe, an
                # ape and a raven (all edible, all far below its level) until it fainted -- and died fainted. A strong
                # Weak hero kills its next meal instead of hiding from it
                threat = False
        if not threat:
            yield False
        engraving = (agent.inventory.engraving_below_me or '').lower()
        if engraving != 'elbereth' and (not agent.can_engrave() or agent.elbereth_blocked()):
            yield False
        yield True
        if near:
            self._guard_hold_until = bl.time + 20
        self._hold_squares.add((agent.current_level().key(), bl.y, bl.x))
        if engraving != 'elbereth':
            agent.log(f'FAINT guard ({"Fainting" if fainting else "Weak"}{", idle" if idle else ""}): Elbereth vs '
                      f'{[m[3].mname for m in near]} hp={bl.hitpoints}/{bl.max_hitpoints}')
            agent.log(f'FAINT food: carried nutrition {agent.inventory.carried_nutrition()}, edible carried '
                      f'{[x.text for x in (agent.edible_carried_food() or [])][:3]}')
            agent.engrave('Elbereth')
            return
        # one turn at a time while Fainting: a faint interrupting a counted search is read as a longer faint by
        # the faint-length hunger estimate (dive.update), ~30 nutrition too low at XL 7 (grind-food)
        agent.search(1 if near or fainting else 3)


    @Strategy.wrap
    def wipe_hold_elbereth(self):
        """HOLD_LOOP: once a hold is over (fed and healthy), don't stay on its Elbereth. A scared monster never
        comes to blows and fight2 won't attack from the square (-100), so the grind's search-in-place there
        farmed nothing: grind-food's g15h-public s10 stood on one square from T20000 to T130000 at XL 6, 97
        prayers, then a failed one. Engraving 'x' over it wipes the dust (1 turn); the tour only."""
        agent = self.agent
        bl = agent.blstats
        if self.diving or not self._hold_squares:
            yield False
        here = (agent.current_level().key(), bl.y, bl.x)
        if here not in self._hold_squares:
            yield False
        engraving = (agent.inventory.engraving_below_me or '').lower()
        if engraving != 'elbereth':
            self._hold_squares.discard(here)
            if getattr(self, '_durable_hold_square', None) == here:
                self._durable_hold_square = None
            yield False
        # the holds themselves run above us; don't undo a shelter that is about to be needed again
        if bl.hunger_state >= Hunger.WEAK or bl.hitpoints < ELBERETH_REST_UNTIL * bl.max_hitpoints or \
                agent.character.prop.blind or not agent.can_engrave():
            yield False
        if agent.hostile_near(3):
            # (2026-09-30) Luna autopsy q19 s10306: wiped with a gray unicorn, large cat, vampire bat and gnome mummy
            # around -- the shelter is still needed while they are here
            yield False
        fk = getattr(self, '_fast_hostile_seen', None)
        if fk is not None and bl.time - fk[0] <= 40 and fk[1] in jf_config.WIPE_FAST_NAMES:
            # (bug fix 2026-09-30) not with a fast killer about (dbg127 s10307: wiped at 80/89 = 90%, the vigil's cap,
            # 11 turns later the leocrotta took 71 -> 0 in two turns)
            yield False
        durable = getattr(self, '_durable_hold_square', None) == here
        if durable and self._hold_exit_square() is None:
            # Let ordinary exploration choose its next action rather than
            # repeatedly try an impossible dust overwrite or claim release.
            yield False
        yield True
        if not durable:
            agent.log(f'HOLD over: wiping our Elbereth at {here[1:]}')
            agent.engrave('x')
            if (agent.current_level().key(), agent.blstats.y, agent.blstats.x) != here:
                self._hold_squares.discard(here)
                return
            if agent.character.prop.blind or any(agent.last_observation['misc']):
                return  # deferred/unfinished floor verification is UNKNOWN
            if (agent.inventory.engraving_below_me or '').lower() != 'elbereth':
                self._hold_squares.discard(here)
                return
            if getattr(agent, '_last_engrave_material_refusal', None) != here:
                return
            self._durable_hold_square = here
        # Recheck protection needs after the failed overwrite's actual turn.
        bl = agent.blstats
        if bl.hunger_state >= Hunger.WEAK or bl.hitpoints < ELBERETH_REST_UNTIL * bl.max_hitpoints or \
                agent.hostile_near(3):
            return
        fk = getattr(self, '_fast_hostile_seen', None)
        if fk is not None and bl.time - fk[0] <= 40 and fk[1] in jf_config.WIPE_FAST_NAMES:
            return
        step = self._hold_exit_square()
        if step is None:
            return
        agent.log(f'HOLD over: leaving durable Elbereth at {here[1:]} via {step}')
        agent.move(*step)
        if agent.current_level().key() == here[0] and (agent.blstats.y, agent.blstats.x) == step:
            self._hold_squares.discard(here)
            self._durable_hold_square = None


    def _hold_exit_square(self):
        """One existing BFS edge onto previously visited, currently clear floor."""
        agent = self.agent
        if any(agent.last_observation['misc']) or int(agent.blstats.prop_mask) & (
                nh.BL_MASK_BLIND | nh.BL_MASK_STUN | nh.BL_MASK_CONF | nh.BL_MASK_HALLU):
            return None
        level = agent.current_level()
        distances = agent.bfs()
        floor = G.FLOOR | G.STAIR_UP | G.STAIR_DOWN
        for step in agent.neighbors(agent.blstats.y, agent.blstats.x, shuffle=False):
            if distances[step] == 1 and level.was_on[step] and not level.shop_interior[step] and \
                    agent.glyphs[step] in floor and level.objects[step] not in G.TRAPS:
                return step
        return None


    def _fast_hp_loss(self):
        bl = self.agent.blstats
        recent = [hp for t, hp in self._hp_history if t >= bl.time - RETREAT_WINDOW]
        return bool(recent) and max(recent) - bl.hitpoints >= RETREAT_FAST_LOSS * bl.max_hitpoints


    _DANGER_WANDS = ('teleportation', 'sleep', 'death', 'cold', 'fire', 'lightning', 'striking', 'magic missile',
                     'slow monster')


    @Strategy.wrap
    def wand_danger(self):
        """(ours) JF_WAND_DANGER: when turns-to-death < 4, zap the best identified wand at the most dangerous
        adjacent monster: teleportation first for an Elbereth-ignorer or boss (a minotaur lands elsewhere on the
        level), then sleep, the attack rays, striking (not a ray, so fight_heur's zap never used it), magic
        missile, slow monster. Known-empty wands are skipped. At most once per 3 turns."""
        agent = self.agent
        bl = agent.blstats
        if bl.time - getattr(self, '_wand_last', -99) < 3 or agent.character.prop.polymorph:
            yield False
        # (2026-10-10) hallucinating, monster names are random: hunt3 s1091x zapped its wand of digging down 3 levels in
        # a row (Dlvl 7 -> 9 at XL 8, mid-tour) to 'escape' a yellow dragon, a Grand Master and a winged gargoyle at full HP
        if agent.character.prop.hallu and bl.hitpoints >= bl.max_hitpoints / 2:
            yield False
        try:
            import escalation
        except Exception:  # noqa: BLE001
            yield False
        adj = [m for m in agent.get_visible_monsters() if utils.adjacent((bl.y, bl.x), (m[1], m[2]))]
        if not adj:
            yield False
        # (bug fix 2026-09-29) below the emergency's quaff line with a known healing potion, drink first: rep0 s90627
        # zapped striking at a captain at 7/96 HP and died with a potion of healing in the pack
        if (bl.hitpoints < bl.max_hitpoints / 3 or bl.hitpoints < 8) and any(
                i.is_unambiguous() and i.category == nh.POTION_CLASS and
                i.object.name in ('healing', 'extra healing', 'full healing')
                for i in flatten_items(agent.inventory.items)):
            yield False
        if (((agent.current_level().dungeon_number == Level.SOKOBAN))
                and hasattr(agent, 'prayer_hold_until')
                and agent._critically_low_hp() and agent.is_safe_to_pray(500)):
            yield False
        dpts = [(escalation.their_dpt(getattr(m[3], 'mname', ''), bl.armor_class), m) for m in adj]
        total = sum(d for d, _ in dpts)
        # (ours) JF_WAND_EARLY: zap attack wands well before the last moment (72-game baseline: 28 danger zaps, 1
        # on Dlvl 1-3; 7 deaths at XL<=9 carried an identified attack wand) -- turns-to-death < 8 instead of < 4,
        # and in that early window only the attack wands (no dig-down escape, no teleporting the monster away)
        early_only = False
        _wand_early = ((agent.current_level().dungeon_number != Level.SOKOBAN))
        if total > 0 and _wand_early and 4 <= bl.hitpoints / total < 8:
            early_only = True
        elif total <= 0 or bl.hitpoints / total >= 4:
            yield False
        dpt, target = max(dpts, key=lambda x: x[0])
        tname = getattr(target[3], 'mname', '')
        boss = self._ignores_elbereth(target[3]) or tname in BOSS_MONSTERS
        wands = {}
        for i in agent.inventory.items:
            if i.category != nh.WAND_CLASS or agent.inventory.is_known_empty(i):
                continue
            if i.is_unambiguous():
                wands.setdefault(i.object.name, i)
            elif {o.name for o in i.objs} <= {'death', 'sleep'}:
                # engrave-ID's 'The bugs on the floor stop moving!' group: either one stops the attacker
                wands.setdefault('sleep', i)
        order = [w for w in self._DANGER_WANDS if w in wands and (w != 'teleportation' or boss)]
        from ..combat.fight_heur import simulate_wand_path
        ty, tx = int(target[1]), int(target[2])
        ddy, ddx = int(np.sign(ty - bl.y)), int(np.sign(tx - bl.x))
        vis = agent.get_visible_monsters()

        def _self_hits(w):
            wi = wands[w]
            if (not wi.is_ray_wand()
                    or (w == 'cold' and agent.character.role == Character.VALKYRIE)
                    or (callable(getattr(agent, 'has_reflection', None)) and agent.has_reflection())):
                return 0.0
            try:
                path_hits = list(simulate_wand_path(agent, wi, vis, ddy, ddx))
                if any(isinstance(h, tuple) and p > 0 and h[3].mname in ('silver dragon', 'baby silver dragon')
                       for _, _, h, p in path_hits):
                    return 1.0
                self_p = sum(p for _, _, h, p in path_hits if h == 'self')
                if w in ('death', 'sleep'):
                    empty_reach = 15
                    empty_hits = list(simulate_wand_path(agent, wi, [], ddy, ddx, reach=empty_reach))
                    self_p = max(self_p, sum(p for _, _, h, p in empty_hits if h == 'self'))
                return self_p
            except Exception:  # noqa: BLE001
                return 1.0
        order = [w for w in order if _self_hits(w) < (1e-9 if w in ('death', 'sleep') else 0.05)]
        if early_only:
            # never sleep early: a bounced sleep ray puts a Valkyrie (no sleep resistance) to sleep
            order = [w for w in order if w in ('cold', 'fire', 'lightning', 'striking', 'magic missile')]
            if not order:
                yield False
        if order and bl.hitpoints > max(12, int(0.20 * bl.max_hitpoints)):
            from ..combat.wand_safety import wand_ray_endangers_shop
            _ty_s, _tx_s = int(target[1]), int(target[2])
            _dy_s, _dx_s = int(np.sign(_ty_s - bl.y)), int(np.sign(_tx_s - bl.x))
            _vis_s = agent.get_visible_monsters()
            order = [
                w for w in order
                if not wand_ray_endangers_shop(agent, w, _dy_s, _dx_s, item=wands.get(w), monsters=_vis_s)
            ]
            if not order:
                yield False
        level = agent.current_level()
        solved_soko_top = (
            level.key() == (Level.SOKOBAN, 1) and hasattr(agent, '_soko_top_solved') and bool(agent._soko_top_solved())
        )
        if solved_soko_top and not early_only and 'teleportation' in wands and 'teleportation' not in order:
            # On solved 4:1 zoo (zero holes left), allow teleportation wand against lethal crowds/hitters.
            if (total > 0 and bl.hitpoints / total < 2.5) or len(adj) >= 2:
                order = ['teleportation'] + order
        from ..combat.wand_safety import wand_affects_species
        order = [w for w in order if wand_affects_species(w, target[3])]
        if level.dungeon_number == Level.SOKOBAN:
            # (ours) zap.c bhit(): an IMMEDIATE bolt doesn't stop at the monster (range -= 3) and bhitpile() applies
            # it to every object on its path -- striking fractures a boulder, polymorph/teleportation/make
            # invisible change or move it. Rays (dobuzz) pass boulders untouched. Round 4b: diedInSoko 9 -> 15.
            from ..combat.wand_safety import safe_striking_path, striking_affects_species
            dy, dx = target[1] - bl.y, target[2] - bl.x
            safe_striking = safe_striking_path(agent, dy, dx) and striking_affects_species(target[3])
            allow_soko_tp = solved_soko_top and (safe_striking_path(agent, dy, dx) or bl.hitpoints < 0.5 * bl.max_hitpoints)
            order = [w for w in order if (w not in ('teleportation', 'polymorph', 'make invisible') or (w == 'teleportation' and allow_soko_tp))
                     and (w != 'striking' or safe_striking)]
            if 'slow monster' in order:
                # Never waste a lethal turn zapping slow-monster when surrounded by 2+ hostiles or when
                # Elbereth can stop every adjacent monster (975200186); keep slow-monster if shot_recently
                # or elbereth_blocked prevents Elbereth (975200140).
                can_eng = (hasattr(agent.inventory.items, 'main_hand') and agent.can_engrave()
                           and not self.shot_recently() and not agent.elbereth_blocked())
                if len(adj) >= 2 or (total > 0 and bl.hitpoints / total < 2.5 and can_eng
                                     and not any(self._ignores_elbereth(m[3]) for m in adj)):
                    order = [w for w in order if w != 'slow monster']
            if not order:
                yield False
        elif 'slow monster' in order:
            # Outside Sokoban: also avoid wasting a lethal turn on slow-monster when surrounded
            # by 2+ hostiles or when Elbereth can stop every adjacent monster (979000099).
            can_eng = (hasattr(agent.inventory.items, 'main_hand') and agent.can_engrave()
                       and not self.shot_recently() and not agent.elbereth_blocked())
            if len(adj) >= 2 or (total > 0 and bl.hitpoints / total < 2.5 and can_eng
                                 and not any(self._ignores_elbereth(m[3]) for m in adj)):
                order = [w for w in order if w != 'slow monster']
        # (ours) a wand of digging zapped down is the one escape that works even when held (owlbear): a hole to the
        # next level, instantly. Not in Sokoban (its floors can't be dug) or a shop (the shopkeeper grabs the pack).
        dig_ok = 'digging' in wands and level.dungeon_number != Level.SOKOBAN and \
            not (level.shop[bl.y, bl.x] or level.shop_interior[bl.y, bl.x]) and not self.in_valley()
        if dig_ok:
            # NetHack 3.6.7 zap.c:2958: downward digging ray bounces off stairs/altars/thrones and drops a rock
            # on the hero's head (975200041).
            if not agent._dig_down_possible():
                dig_ok = False
        if dig_ok:
            ms_w = getattr(getattr(agent, 'global_logic', None), 'milestone', None)
            if (getattr(ms_w, 'name', '') == 'FIND_SOKOBAN'
                    and level.dungeon_number == Level.DUNGEONS_OF_DOOM
                    and int(bl.depth) >= 11
                    and bl.hitpoints * 3 >= bl.max_hitpoints):
                dig_ok = False
        if dig_ok and not early_only and not (boss and 'teleportation' in wands):
            _has_atk_wand = any(w in ('cold', 'fire', 'lightning', 'striking', 'magic missile') for w in order)
            if (len(adj) == 1 and not boss and _has_atk_wand and bl.hitpoints * 3 >= bl.max_hitpoints):
                order = order + ['digging']
            else:
                order = ['digging'] + order
        if not order:
            yield False
        if order[0] != 'digging':
            # mon.c:2895-2913: attacking an Elbereth-respecting monster while standing
            # on Elbereth erases the engraving immediately ("You feel like a hypocrite.").
            from ..combat.fight_heur import preserve_critical_elbereth
            zero_dmg_on_elb = (
                order[0] in ('slow monster', 'cancellation', 'opening') and (agent.inventory.engraving_below_me or '').lower() == 'elbereth' and not agent.character.prop.blind and adj and not any(self._ignores_elbereth(m[3]) for m in adj)
            )
            if zero_dmg_on_elb or preserve_critical_elbereth(agent, losing=True):
                if getattr(self, '_wand_elbereth_notice', None) != bl.time:
                    self._wand_elbereth_notice = bl.time
                    agent.log('WAND danger deferred offensive wand: intact Elbereth during critical or losing fight')
                yield False
                return
        yield True
        self._wand_last = bl.time
        wand = wands[order[0]]
        if order[0] == 'digging':
            agent.log(f'WAND danger: zapping {wand.text!r} down to escape {tname} (ttd {bl.hitpoints / total:.1f})')
            agent.zap(wand, '>')
            return
        agent.log(f'WAND danger: zapping {wand.text!r} at {tname} (ttd {bl.hitpoints / total:.1f})')
        jf_log.log(f'WAND danger depth={bl.depth} wand={order[0]} target={tname}')
        agent.zap(wand, agent.calc_direction(bl.y, bl.x, target[1], target[2]))


    @Strategy.wrap
    def scout_arrival(self):
        """(ours) JF_SCOUT: on arriving at Dlvl 10+ while diving, a telepathic hero with a blindfold/towel puts it
        on for a turn: blind + telepathy shows every monster with a mind on the level (display.c: sensemon).
        An Elbereth-ignorer, a boss or a raven flock within SCOUT_RADIUS makes the arrival 'crowded' (retreat up
        the stairs we came down, when we did) and is logged either way."""
        agent = self.agent
        key = agent.current_level().key()
        if getattr(self, '_scout_due', None) != key:
            yield False
        self._scout_due = None
        if not getattr(agent.character, 'telepathic', False) or agent.character.prop.blind or \
                getattr(agent, '_feye_blindfold_stuck', False) or agent.character.prop.polymorph:
            yield False
        tool = next((i for i in agent.inventory.items if i.objs[0].name in ('blindfold', 'towel') and
                     not i.equipped and i.status != i.CURSED), None)
        if tool is None:
            yield False
        yield True
        letter = agent.inventory.items.get_letter(tool)

        def put_on():
            if 'What do you want to put on?' in agent.single_message:
                yield letter

        with agent.atom_operation():
            agent.step(A.Command.PUTON, put_on())
            seen = []
            blind_now = bool(agent.last_observation['blstats'][nh.NLE_BL_CONDITION] & nh.BL_MASK_BLIND)
            put_msg = (agent.message or '')[:80]
            if blind_now:
                # raw map glyphs: get_visible_monsters() keeps only monsters we can path to, and a level we just
                # arrived on is almost unmapped, so every telepathically sensed monster was filtered out
                bl = agent.blstats
                g = agent.last_observation['glyphs']
                for yy, xx in zip(*((g >= nh.GLYPH_MON_OFF) & (g < nh.GLYPH_PET_OFF)).nonzero()):
                    if (int(yy), int(xx)) == (bl.y, bl.x):
                        continue
                    mon = MON.permonst(int(g[yy, xx]))
                    seen.append((max(abs(int(yy) - bl.y), abs(int(xx) - bl.x)), mon.mname, mon))
            agent.inventory.items.update(force=True)
            worn = next((i for i in agent.inventory.items if i.objs[0].name in ('blindfold', 'towel') and i.equipped),
                        None)
            if worn is not None:
                wletter = agent.inventory.items.get_letter(worn)

                def remove():
                    if 'What do you want to remove?' in agent.single_message:
                        yield wletter

                agent.step(A.Command.REMOVE, remove())
            if agent.character.prop.blind:
                agent.log('SCOUT blindfold stuck')
                agent._feye_blindfold_stuck = True
            agent.inventory.items.update(force=True)
        ravens = sum(1 for dist, name, _ in seen if name == 'raven' and dist <= SCOUT_RADIUS)
        danger = [(dist, name) for dist, name, mon in seen if dist <= SCOUT_RADIUS and
                  (self._ignores_elbereth(mon) or name in BOSS_MONSTERS)]
        if ravens >= 3:
            danger.append((0, f'{ravens} ravens'))
        self._scout_danger = (key, danger) if danger else None
        agent.log(f'SCOUT {key}: blind={blind_now} ({put_msg!r}) {len(seen)} minds; danger within {SCOUT_RADIUS}: '
                  f'{sorted(danger)[:6]}')
        jf_log.log(f'SCOUT depth={agent.blstats.depth} minds={len(seen)} danger={sorted(danger)[:6]}')


    def _crowded_arrival(self):
        """Just walked down into a crowd or next to a boss: (level key, stairs above) to retreat to."""
        agent = self.agent
        if self._arrived is None:
            return None
        key, turn, above = self._arrived
        if agent.current_level().key() != key or agent.blstats.time - turn > ARRIVAL_WATCH_TURNS:
            return None
        near = self._near_hostiles(radius=CROWD_RADIUS)
        if self._crowd_retreats.get(above, 0) >= 1:
            return None
        near = [m for m in near if getattr(m[3], 'mlevel', 99) >= 2 or
                getattr(m[3], 'mname', '') in BOSS_MONSTERS]
        if len(near) >= CROWD_SIZE or any(getattr(m[3], 'mname', '') in BOSS_MONSTERS for m in near):
            return above
        sd = getattr(self, '_scout_danger', None)
        if sd is not None and sd[0] == key:
            return above               # (ours) JF_SCOUT: the blindfold look found something we don't fight here
        return None


    @Strategy.wrap
    def retreat_upstairs(self):
        """Low or fast-falling HP (or a crowded arrival): take the up stairs if they are close."""
        agent = self.agent
        bl = agent.blstats
        # a retreat that can't move (a Grey-elf in the way) must not keep pre-empting the fight: an
        # s4 dive 'retreated' 9 times in 2 turns without fighting back and died
        if bl.time < self._retreat_blocked_until:
            yield False
        # the Valley's '<' leads to the castle's east edge, outside the moat, with no way back down but the
        # castle's trap doors
        if self.in_valley():
            yield False
        # the castle's '<' leads onto the level above -- Medusa's, next to her, when she is castle-1 (2 of 61 real
        # castle kits 'petrified by Medusa' in pwc-dp1); the castle depth is banked, the passage needs us here
        if self.castle.castle_key is not None and agent.current_level().key() == self.castle.castle_key:
            yield False   # (also after the castle mode gave up: pwc-dp3 jf27-s0 retreated onto Medusa's level)
        crowd = self._crowded_arrival()
        rb = jf_config.RETREAT_BELOW if jf_config.RETREAT_BELOW is not None else RETREAT_BELOW
        in_trouble = bl.hitpoints < rb * bl.max_hitpoints or self._fast_hp_loss() or self._ttd_low(4.0) or \
            self.agent.losing_fight()
        in_trouble = in_trouble or False
        commit_on = (bl.hitpoints * 10 < bl.max_hitpoints * 3 and (not agent.can_engrave() or agent.losing_fight()))
        pending = getattr(self, '_retreat_commit', None)
        if pending is not None:
            key, target, until = pending
            if key != agent.current_level().key() or bl.time > until or \
                    bl.hitpoints >= rb * bl.max_hitpoints or \
                    (agent.current_level().objects[target] not in G.STAIR_UP):
                self._retreat_commit = pending = None
        if crowd is None and pending is None:
            # Preserve short-circuit evaluation and native behavior; expose why a
            # recently active retreat releases ownership before reaching stairs.
            trigger = rb > 0 and in_trouble
            nearby = self._near_hostiles(radius=3) if trigger else []
            if not trigger or not nearby:
                if bl.time - getattr(agent, '_last_retreat_t', -999) <= 20:
                    agent.log(f'RETREAT release: reason={"no_near_hostiles" if trigger else "not_in_trouble"} '
                              f'pos={(bl.y, bl.x)} hp={bl.hitpoints}/{bl.max_hitpoints}')
                yield False
        if crowd is None and self._dig_escape_action() is not None:
            # digging out under Elbereth beats walking to a '<' with the monsters following (base-jf14 s3 ping-
            # ponged between Medusa-3's ravens and a fire giant upstairs until it died)
            yield False
        if crowd is not None:
            self._avoid_stairs_until[crowd] = bl.time + ARRIVAL_RETREAT_REST
            self._crowd_retreats[crowd] = self._crowd_retreats.get(crowd, 0) + 1
            self._arrived = None
            agent.log(f'RETREAT crowded arrival: {[m[3].mname for m in self._near_hostiles(CROWD_RADIUS)]}')
        level = agent.current_level()
        if (level.dungeon_number == Level.SOKOBAN or bl.depth <= 1):
            yield False
        dis = agent.bfs()
        # fleeing across the level from a faster monster only hands it free hits: on fast HP loss
        # (without low HP) take the stairs only if they are a step or two away
        reach = RETREAT_MAX_DISTANCE if ((crowd is not None or bl.hitpoints < RETREAT_BELOW * bl.max_hitpoints)) else 2
        if crowd is not None and bl.hitpoints >= RETREAT_BELOW * bl.max_hitpoints:
            # a crowd retreat only from (or next to) the '<' we came down: walking back to it through the
            # crowd is what kills (dive-safety, Medusa-3 harness: walking among the ravens)
            reach = 1
        ups = [p for p in zip(*utils.isin(level.objects, G.STAIR_UP).nonzero())
               if 0 <= dis[p] <= reach]
        if self._arrival_square is not None and self._arrival_square[0] == level.key():
            # the '<' we came down onto: the map shows us there, not the stairs (see ARRIVAL_FIX)
            p = self._arrival_square[1]
            if 0 <= dis[p] <= reach and p not in ups:
                ups.append(p)
        if pending is not None:
            if 0 <= dis[pending[1]] <= RETREAT_MAX_DISTANCE:
                ups = [pending[1]]
            else:
                self._retreat_commit = None
                yield False
        if not ups:
            yield False
        yield True
        y, x = min(ups, key=lambda p: dis[p])
        if commit_on:
            until = pending[2] if pending is not None else bl.time + 2 * int(dis[y, x]) + 4
            self._retreat_commit = (level.key(), (y, x), until)
            agent.log(f'RETREAT committed: target={(int(y), int(x))} distance={int(dis[y,x])} until={until}')
        agent.log(f'RETREAT upstairs at hp {bl.hitpoints}/{bl.max_hitpoints}' + (''))
        agent._last_retreat_t = bl.time
        agent._last_retreat_lv = level.key()
        # don't come straight back down the same staircase into the same fight
        if self._arrived is not None and self._arrived[0] == level.key():
            self._avoid_stairs_until[self._arrived[2]] = bl.time + ARRIVAL_RETREAT_REST
        start = (bl.y, bl.x, level.key())
        try:
            if (bl.y, bl.x) != (y, x):
                agent.go_to(y, x, max_steps=1)
            if (agent.blstats.y, agent.blstats.x) == (y, x):
                agent.move('<')
        finally:
            if (agent.blstats.y, agent.blstats.x, agent.current_level().key()) == start:
                self._retreat_blocked_until = agent.blstats.time + 15
                self._retreat_commit = None
            elif agent.current_level().key() != start[2]:
                self._retreat_commit = None
