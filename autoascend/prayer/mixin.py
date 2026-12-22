"""Prayer scheduling, nutrition accounting, and food/corpse eating for Agent."""
import os
import re
from collections import Counter, defaultdict
from functools import partial

import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A

from .. import combat, jf_config, jf_log, objects as O, power, utils
from ..calm_ownership import legacy_allowed
from ..character import Character
from ..exceptions import AgentChangeStrategy, AgentFinished, AgentPanic, RouteUnavailable
from ..glyph import C, G, Hunger, MON, SHOP, SS
from ..item import Item, flatten_items
from ..item.hunger import before_hunger_prayer_meal as _before_hunger_prayer_meal
from ..level import Level
from ..milestone import Milestone
from ..strategy import Strategy


class PrayerHungerMixin:
    def is_safe_to_pray(self, limit=500, certain_death=False):
        # pray.c: 'Since you are in Gehennom, Tyr can't help you' -- nothing is fixed, and unless the alignment
        # record is high the god gets angry (angrygods) -- so no prayer at all there, not even for certain death
        if self.current_level().dungeon_number == 1:
            return False
        if getattr(self, '_sim_no_prayers', False):   # dev only: SIM_RESCUE_PRAYER
            return False
        # hack.c:1884-1886 explicitly reports lasting anger, not a guessed
        # elapsed-time penalty. Preserve the existing certain-death gamble.
        if getattr(self, '_public_divine_anger', False) and not certain_death:
            return False
        # (ours) JF_SOKO_DIGBREAK: a broken Sokoban boulder costs Luck -1 (trap.c sokoban_guilt); praying at Luck < 0
        # angers the god (pray.c can_pray p_type 1 -> angrygods). Luck times out toward 0 at moves % 600 == 0.
        if self.blstats.time < getattr(self, '_luck_penalty_until', -1) and \
                not (certain_death):
            return False
        if getattr(self, '_friday13_unluck', False) and not certain_death:
            # timeout.c:488-505 & you.h:362-363: Friday 13th baseluck=-1 fails every prayer
            # unless offset by a carried non-cursed luckstone (+3) or active Luck-restored window.
            if int(self.blstats.time) < getattr(self, '_friday13_luck_safe_until', -1):
                pass
            else:
                has_luckstone = any(
                    i.is_unambiguous() and i.object.name == 'luckstone' and i.status != Item.CURSED
                    for i in flatten_items(self.inventory.items)
                )
                if not has_luckstone:
                    return False
        # certain_death (stoning, sliming, ...): a prayer that may fail beats dying, so the holds below
        # don't apply (an s10 dive was petrified during its dwarf-hunt hold; half the time the kill
        # hadn't cost any Luck and the prayer would have worked)
        # the dive's dwarf hunt: a peaceful kill may cost Luck -1, and prayers fail while Luck < 0
        if not certain_death and self.blstats.time < self.prayer_hold_until:
            return False
        # after a failed prayer the god stays angry (pray.c: a too-soon prayer sets ugangr, Luck -3):
        # 45 of 46 prayers made within 500 turns of a failure failed again, some summoning a minion
        # ('Thou durst call upon me? Then die, mortal!'); half of those 2000+ turns later worked
        if not certain_death and self.prayer_failed and self.last_prayer_turn is not None and \
                self.blstats.time - self.last_prayer_turn < self.PRAYER_FAILURE_WAIT:
            return False
        # (2026-10-10, midgame_deaths.md) pray.c: a failed prayer leaves u.ugangr > 0 and can_pray() gives p_type 1
        # (angrygods) to every prayer until a sacrifice mollifies the god -- 11 of 13 bots that died mid-prayer had
        # failed one before. Only certain death justifies the gamble.
        zero = getattr(self, '_prayer_timeout_zero_turn', None)
        if zero is not None and (self.last_prayer_turn is None or self.last_prayer_turn < zero):
            return True     # the game told us the timeout is 0 (SACRIFICE_TIMEOUT_SIGNAL)
        return (
                (self.last_prayer_turn is None and self.blstats.time > (100)) or
                (self.last_prayer_turn is not None and self.blstats.time - self.last_prayer_turn > limit)
        )


    # angrygods() messages -- after one of them the god stays angry, so waiting for a safe prayer is pointless
    PRAYER_FAILURE_MESSAGES = ('is displeased', 'is bummed', 'Thou hast angered me', 'Thou must relearn thy lessons',
                               'Thou art arrogant', 'Thou hast strayed', 'Thou durst')


    # prayer timeout is rnz(350) after a successful prayer and hunger is fixed only if it is below 200,
    # so a hunger prayer fails in ~7% of cases after 900 turns but only in ~2% after 1200 turns
    def _tour_gaps_by_xl(self):
        """TOUR_GAPS_BY_XL: [[min_xl, weak_gap, faint_gap], ...] -- the entry with the highest min_xl <= XL (the
        late grind is food-poor: at XL 7 STARVE_DEADLINE fired at gaps 1142-1352 in the 1500/1400 arm)."""
        best = None
        for entry in jf_config.TOUR_GAPS_BY_XL or ():
            if self.blstats.experience_level >= entry[0] and (best is None or entry[0] >= best[0]):
                best = entry
        return best


    def _get_prayer_governor(self):
        gov = getattr(self, '_prayer_governor', None)
        if gov is None:
            from ..prayer_governor import PrayerGovernor
            gov = PrayerGovernor(self)
            self._prayer_governor = gov
        return gov


    def _has_mobile_hostile_near(self, radius=6):
        """True iff any visible non-peaceful mobile hostile is within Chebyshev distance `radius`."""
        return self._get_prayer_governor().has_mobile_hostile_near(radius)


    def _calm_for_prayer_delay(self, *, is_fainting):
        """Delegate calm-delay check to PrayerGovernor."""
        return self._get_prayer_governor().is_calm_for_delay(is_fainting=is_fainting)


    @property
    def SAFE_HUNGER_PRAYER_GAP(self):
        # TOUR_WEAK_PRAYER_GAP: a longer Weak gap in the tour only (the dive has no faint guard);
        # DIVE_WEAK_PRAYER_GAP: a shorter one deep in the dive (castle: a faint beside a troll is worse)
        if not self.global_logic.dive.diving:
            by_xl = self._tour_gaps_by_xl()
            if by_xl is not None:
                gap = by_xl[1]
            elif jf_config.TOUR_WEAK_PRAYER_GAP:
                gap = jf_config.TOUR_WEAK_PRAYER_GAP
            else:
                gap = jf_config.WEAK_PRAYER_GAP
        elif self._dive_tool_hunger_gap():
            gap = self._dive_tool_hunger_gap()
        elif jf_config.DIVE_WEAK_PRAYER_GAP and self.blstats.depth >= jf_config.DIVE_GAP_MIN_DEPTH:
            gap = jf_config.DIVE_WEAK_PRAYER_GAP
        else:
            gap = jf_config.WEAK_PRAYER_GAP
        if jf_config.PRAYER_GOVERNOR_MODE:
            return self._get_prayer_governor().target_gap(is_fainting=False, base_gap=gap)
        return gap


    def _dive_tool_hunger_gap(self):
        """DIVE_TOOL_HUNGER_GAP: the Weak and Fainting prayer gap while digging down (a digging tool carried).
        DIVE_PRAYER_GAP starts the dive 800 turns after the last prayer -- usually a hunger prayer that reset
        nutrition to 900 -- so a food-poor dive is Hungry within ~100 turns and Weak/Fainting at gaps 850-1000,
        where the dive's 1200/1100 rules make it faint for another 100-250 turns among Dlvl 10-20's monsters
        (base5+base5arm: 9 of 73 tool dives Weak before gap 1100, 3 of them killed fainted at Dlvl 10-17).
        A prayer then fails 5.5-7.8% of the time (rnz(350)), and the emergency HP prayer it uses up rarely buys
        depth: 1 of 23 HP prayers in those dives led deeper; the rest died on the same level. Stairs dives
        (no tool) last thousands of turns and keep the long gaps."""
        dive = self.global_logic.dive
        if not jf_config.DIVE_TOOL_HUNGER_GAP or not dive.diving:
            return 0
        if dive.digging_tool() is None:
            return 0
        # the dive's first hunger cycle only (no prayer since the dive began): later cycles -- long camps at the
        # castle pray every ~900-1100 turns for thousands of turns -- keep the long gaps and their lower risk
        start = dive.dive_start_turn
        if self.last_prayer_turn is not None and start is not None and self.last_prayer_turn > start:
            return 0
        return jf_config.DIVE_TOOL_HUNGER_GAP


    def _faint_prayer_gap(self):
        if not self.global_logic.dive.diving:
            by_xl = self._tour_gaps_by_xl()
            if by_xl is not None:
                gap = by_xl[2]
            elif jf_config.TOUR_FAINT_PRAYER_GAP:
                gap = jf_config.TOUR_FAINT_PRAYER_GAP
            else:
                gap = jf_config.FAINT_PRAYER_GAP
        elif self._dive_tool_hunger_gap():
            gap = self._dive_tool_hunger_gap()
        elif jf_config.DIVE_FAINT_PRAYER_GAP and self.blstats.depth >= jf_config.DIVE_GAP_MIN_DEPTH:
            gap = jf_config.DIVE_FAINT_PRAYER_GAP
        else:
            gap = jf_config.FAINT_PRAYER_GAP
        if jf_config.PRAYER_GOVERNOR_MODE:
            return self._get_prayer_governor().target_gap(is_fainting=True, base_gap=gap)
        return gap


    PRAYER_FAILURE_WAIT = 2000


    PRAYER_SUCCESS_MESSAGES = ('is well-pleased', 'is pleased.', 'is satisfied', 'hopeful feeling',
                               'You feel much better', 'stomach feels content')


    def _hunger_threat(self):
        """A hostile close enough to reach us during a faint (THREAT_PRAYER_GAP): within THREAT_RADIUS, able to
        walk up to us (not the stationary / passive-only ones: molds, lichens, floating eyes), and serious:
        difficulty >= THREAT_MIN_DIFFICULTY (hill orc, rothe, giant ant, werejackal: 4), two or more of them,
        one that ignores Elbereth, or our HP below half. A lone iguana (3 tries) at a 1045 gap made a public-7
        prayer fail that the base game made safely at 1101 -- a faint next to one costs little."""
        bl = self.blstats
        near = []
        near_dist = []
        for _, y, x, mon, _ in self.get_visible_monsters():
            d = max(abs(int(y) - bl.y), abs(int(x) - bl.x))
            if d > jf_config.THREAT_RADIUS:
                continue
            if mon.mname in combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS or getattr(mon, 'mmove', 12) <= 3:
                continue
            near.append(mon)
            near_dist.append((mon, d))
        if not near:
            return None
        dive = self.global_logic.dive
        # THREAT_DIFF_GAP: the difficulty trigger only from its own (longer) gap -- a rothe circled a Fainting XL5
        # on Dlvl 3 for 90 turns and hit it during a faint once the dust Elbereth had worn (t31/t32-jf16 s14, gap
        # 1607); at 1300+ a prayer fails ~2%, below that the trigger cost more than it saved (gaps 990-1045)
        diff_ok = not jf_config.THREAT_DIFF_GAP or self.is_safe_to_pray(jf_config.THREAT_DIFF_GAP)
        for mon in near:
            if (diff_ok and getattr(mon, 'difficulty', 0) >= jf_config.THREAT_MIN_DIFFICULTY) or \
                    dive._ignores_elbereth(mon):
                return mon.mname
        # THREAT_NO_ELBERETH: Fainting with no intact Elbereth under us (the guard's dust Elbereth wears off --
        # random wipes ~1/85 per turn over a 600-turn hold, 28% typos per write) and a hostile close: g17h2-jf14
        # s13 (sewer rats on 'F|bereth', HP 31->0) and g15h2-jf14 s13 (a rothe, no engraving left) died fainted
        if bl.hunger_state >= Hunger.FAINTING and (self.inventory.engraving_below_me or '').lower() != 'elbereth':
            close = [mon for mon, d in near_dist if d <= jf_config.THREAT_NE_RADIUS]
            # not a lone newt/gecko/grid bug/sewer rat (the tsmoke-jf14 version prayed at those): something that
            # kills a fainted character -- difficulty >= THREAT_NE_MIN_DIFFICULTY, faster than us, or two of them
            # (g17r-jf14: a hobgoblin, a little dog, a bat each killed from 58-75 HP during 20-25-turn faints)
            serious = [mon for mon in close if getattr(mon, 'difficulty', 0) >= jf_config.THREAT_NE_MIN_DIFFICULTY or
                       getattr(mon, 'mmove', 12) > 12]
            if serious or len(close) >= 2:
                return f'no-elbereth:{(serious or close)[0].mname}'
        if len(near) >= jf_config.THREAT_MIN_COUNT or bl.hitpoints < jf_config.THREAT_HP_FRAC * bl.max_hitpoints:
            return f'{len(near)}x{near[0].mname}'
        return None


    def uhunger_weak_estimate(self):
        """Nutrition left while Weak: eat.c turns Weak when uhunger drops below 50, then -1 per turn (plus one
        per melee attack). None when not Weak."""
        if self._weak_since is None or self.blstats.hunger_state != Hunger.WEAK:
            return None
        return 49 - (self.blstats.time - self._weak_since)


    def threat_prayer_due(self):
        """THREAT_PRAYER_GAP: the hunger prayer comes early (from that gap instead of 1100/1200) when a hostile is
        close while Fainting, or while Weak within THREAT_WEAK_MARGIN nutrition of Fainting.
        Evidence (base-* 37ad93a, 90 games): 9 of the 10 Dlvl-1 deaths were fainted next to ordinary melee
        monsters at gaps 950-1110, waiting for the 1100-turn Fainting rule; 114 of 268 fainting cycles had a
        hostile attack during the faints and 9 of those died (~8%), while rnz(350) fails a prayer 6.2% of the
        time at a 950 gap, 5.5% at 1000 and 3.9% at 1100 -- and the Weak->Fainting transition always faints
        at once (eat.c newuhs), so an approaching monster gets 10+ free turns."""
        if not jf_config.THREAT_PRAYER_GAP or self.prayer_failed or self.global_logic.dive.diving:
            return False
        bl = self.blstats
        if bl.hunger_state < Hunger.WEAK:
            return False
        if bl.hunger_state == Hunger.WEAK:
            est = self.uhunger_weak_estimate()
            if est is None or est > jf_config.THREAT_WEAK_MARGIN:
                return False
        if not self.is_safe_to_pray(jf_config.THREAT_PRAYER_GAP):
            return False
        if (jf_config.PRAYER_GOVERNOR_MODE == 'calm_1250') and bl.hitpoints * 5 >= bl.max_hitpoints * 3 and \
                (self.inventory.engraving_below_me or '').lower() == 'elbereth':
            prop = getattr(self.character, 'prop', None)
            if prop is not None and not (prop.blind or prop.hallu or prop.confusion or prop.stun or prop.polymorph):
                dive = self.global_logic.dive
                shot = callable(getattr(dive, 'shot_recently', None)) and dive.shot_recently()
                pyro = callable(getattr(dive, 'pyrolisk_gaze_exposed', None)) and dive.pyrolisk_gaze_exposed()
                if not shot and not pyro:
                    ignorer_near = any(
                        max(abs(int(my) - bl.y), abs(int(mx) - bl.x)) <= jf_config.THREAT_RADIUS
                        and not self.monster_tracker.peaceful_monster_mask[my, mx]
                        and (dive._ignores_elbereth(mon) or getattr(mon, 'mname', '') in ('pyrolisk', 'cockatrice', 'chickatrice'))
                        for _, my, mx, mon, _ in self.get_visible_monsters()
                    )
                    if not ignorer_near:
                        return False
        threat = self._hunger_threat()
        if threat is None:
            return False
        self._pray_reason = f'hunger-threat {threat} est={self.uhunger_weak_estimate()}'
        return True


    def _post_rescue_hunger_prayer_due(self):
        return False


    def fainting_prayer_due(self):
        """A hunger prayer while Fainting: DT6A/s13 rule (a fixed gap) or the starvation clock."""
        bl = self.blstats
        if bl.hunger_state < Hunger.FAINTING:
            return False
        if self._food_first():
            return False
        if self.threat_prayer_due():
            return True
        if self._paralysis_prayer_due():
            return True
        if self._post_rescue_hunger_prayer_due():
            self._pray_reason = 'post-rescue food-empty Fainting'
            return True
        if self.is_safe_to_pray(self._faint_prayer_gap()):
            return True
        if (not self.prayer_failed and (not (callable(getattr(getattr(self, 'character', None), 'poly_hp_is_buffer', None))
                         and self.character.poly_hp_is_buffer()))):
            # Zero-churn post-HP-prayer fainting rescue (hun>=4, gap 600..899):
            # When fainting with no food, no burned Elbereth, and an adjacent mobile hostile
            # is actively chewing the hero (e.g. bat/goblin/rat after HP prayer left us hungry),
            # praying at gap>=600 (~90-94% safe) beats certain death over 10-25 turn faints.
            if self.is_safe_to_pray(600):
                burned_here = getattr(self, '_burned_elbereth', None) == (
                    self.current_level().key(), bl.y, bl.x
                )
                if not burned_here:
                    try:
                        import escalation as _esc
                    except Exception:  # noqa: BLE001
                        _esc = None
                    adj_dpt = 0.0
                    adj_mobile = False
                    for _, my, mx, mon, _ in self.get_visible_monsters():
                        if self.monster_tracker.peaceful_monster_mask[my, mx]:
                            continue
                        if mon.mname in combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS or getattr(mon, 'mmove', 12) <= 3:
                            continue
                        if max(abs(int(my) - bl.y), abs(int(mx) - bl.x)) <= 1:
                            adj_mobile = True
                            adj_dpt += (
                                _esc.their_dpt(mon.mname, bl.armor_class)
                                if _esc is not None
                                else float(getattr(mon, 'difficulty', 2)) * 2.5
                            )
                    if adj_mobile and (
                            adj_dpt * 5.0 >= bl.hitpoints
                            or bl.hitpoints * 100 < bl.max_hitpoints * 55):
                        self._pray_reason = (
                            f'eg-faint-chew dpt={adj_dpt:.1f} hp={bl.hitpoints}/{bl.max_hitpoints}'
                        )
                        return True
        if not self.prayer_failed:
            # NetHack 3.6.7 eat.c:newuhs: a faint lasts 10 - uhunger/10 (10-25+) helpless turns;
            # pray.c:218 TROUBLE_STARVING outranks HP/polymorph trouble. After an earlier non-feeding
            # HP prayer, praying at gap>=500 (~87% safe) when hurt & adjacent to a mobile hostile,
            # or gap>=700 (~92% safe) when mobile hostiles within d<=2 threaten a lethal 10-25 turn
            # faint without burned Elbereth, avoids certain death from fainting paralysis.
            _cur_lk = None
            try:
                _cur_lk = self.current_level().key()
            except AttributeError:
                _cur_lk = None
            burned_here = _cur_lk is not None and getattr(self, '_burned_elbereth', None) == (
                _cur_lk, bl.y, bl.x
            )
            if not burned_here and self.is_safe_to_pray(500):
                try:
                    import escalation as _esc
                except Exception:  # noqa: BLE001
                    _esc = None
                adj_dpt = 0.0
                near2_dpt = 0.0
                adj_mobile = False
                near2_mobile = False
                for _, my, mx, mon, _ in self.get_visible_monsters():
                    if self.monster_tracker.peaceful_monster_mask[my, mx]:
                        continue
                    if mon.mname in combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS or getattr(mon, 'mmove', 12) <= 3:
                        continue
                    d = max(abs(int(my) - bl.y), abs(int(mx) - bl.x))
                    if d <= 2:
                        dpt_m = (
                            _esc.their_dpt(mon.mname, bl.armor_class)
                            if _esc is not None
                            else float(getattr(mon, 'difficulty', 2)) * 2.5
                        )
                        near2_mobile = True
                        near2_dpt += dpt_m
                        if d <= 1:
                            adj_mobile = True
                            adj_dpt += dpt_m
                # Already hurt & chewed at d<=1: pray from gap>=500
                if adj_mobile and (
                        bl.hitpoints * 100 < bl.max_hitpoints * 55
                        or adj_dpt * 6.0 >= bl.hitpoints):
                    self._pray_reason = (
                        f'faint-chew-500 dpt={adj_dpt:.1f} hp={bl.hitpoints}/{bl.max_hitpoints}'
                    )
                    return True
                # Unprotected faint next to d<=2 hostiles that can kill in a 12-turn faint: pray from gap>=700
                engr_ok = (self.inventory.engraving_below_me or '').lower() == 'elbereth'
                if self.is_safe_to_pray(700) and near2_mobile and (
                        not engr_ok or adj_mobile) and (
                        near2_dpt * 12.0 >= bl.hitpoints or (adj_mobile and adj_dpt >= 3.0)):
                    self._pray_reason = (
                        f'faint-chew-700 d2_dpt={near2_dpt:.1f} hp={bl.hitpoints}/{bl.max_hitpoints}'
                    )
                    return True
        # STARVE_DEADLINE: with long Fainting gaps (1400-1600) a cycle that began with a prayer that fixed no
        # hunger (an HP prayer while Not Hungry) could starve first: eat.c kills below -(100 + 10 * Con)
        if not self.prayer_failed and self._starvation_near():
            self._pray_reason = f'starve-deadline est={self.uhunger_estimate()}'
            return self.is_safe_to_pray(100, certain_death=True)
        return False


    def _starvation_near(self):
        """The uhunger estimate from the last faint's length (or 1/turn since Fainting began, if no faint was
        measured) is within FAINT_ESTIMATE_MARGIN of eat.c's starvation line -(100 + 10 * Con)."""
        bl = self.blstats
        since = self._fainting_since if self._fainting_since is not None else bl.time
        death_line = -(100 + 10 * bl.constitution)
        est = self.uhunger_estimate()
        if est is not None:
            return est <= death_line + jf_config.FAINT_ESTIMATE_MARGIN
        return bl.time >= since + (-death_line) - jf_config.STARVE_MARGIN


    def _paralysis_prayer_due(self):
        """STARVE_UNMEASURED_GAP: Fainting right after a paralysis ended ('You can move again'): the hunger spent
        while helpless is unknown (no faints measured: eat.c newuhs faints only if multi >= 0) and the next freeze
        may come at once. t31-jf16 s12 was frozen by a floating eye three times running (the stall breaker's melee)
        and starved in the third freeze at gap 1167; the default Fainting rule would have prayed at 1136, between
        freezes. (A first version prayed whenever no faint was measured -- that is also every spell whose first
        faint came during an atom operation -- and cut the long gaps back to 1100.)"""
        if not jf_config.STARVE_UNMEASURED_GAP or self.prayer_failed:
            return False
        bl = self.blstats
        if bl.hunger_state < Hunger.FAINTING or bl.time - self._paralysis_end_turn > 3:
            return False
        if not self.is_safe_to_pray(jf_config.STARVE_UNMEASURED_GAP):
            return False
        self._pray_reason = 'paralysis-faint'
        return True


    def uhunger_estimate(self):
        """From the last measured faint (eat.c: a faint lasts 10 - uhunger/10 moves), decayed by one per
        turn since (the worst case). None if no faint was measured during this Fainting spell."""
        m = self._faint_measure
        if m is None or self._fainting_since is None or m[0] < self._fainting_since:
            return None
        turn, est = m
        return est - (self.blstats.time - turn)


    def _hunger_prayer_gap(self):
        # A prayer resets nutrition to 900 and Weak comes ~850 turns later, so DT6A's 1200-turn gap
        # left every Dlvl-1 grind Fainting for hundreds of turns and praying at Fainting on a 400-turn
        # gap (failures, level drain, starvation). With EARLY_FIXES pray at Weak from a 900-turn gap
        # (rnz(350) failure risk ~6%) instead of fainting first.
        # (2026-10-10) 1000: 21% of hunt games had a failed prayer, 15 of 20 first failures at gaps 901-980 (disc128:
        # 750-1000 fail 7%, 1000-1250 4%); 18 of those 20 games died within 3000 turns. STARVE_DEADLINE still prays
        # before eat.c's starvation line.
        return self.SAFE_HUNGER_PRAYER_GAP


    def _food_first(self):
        """Plenty of food carried (e.g. bought): eat it rather than risk a hunger prayer below FOOD_FIRST_GAP
        (1200-1399 gaps fail ~2.7%, Fainting ones at 1000-1099 ~3-5%), keeping the prayer for HP emergencies."""
        return bool(jf_config.FOOD_FIRST_MIN) and \
            self.inventory.carried_nutrition() >= jf_config.FOOD_FIRST_MIN and \
            not self.is_safe_to_pray(jf_config.FOOD_FIRST_GAP)


    def _eat_before_praying(self, *, report=True):
        if self._food_first():
            return True
        # (2026-10-10) a hunger prayer 750-1250 turns after the last fails 2-7% of the time (rnz(350) timeout tail;
        # disc128: ~90 failed hunger prayers in 396 games, each Luck -3 and an angry god for the rest of the game),
        # >= 1500 ~0%. With real food in the pack, eat it instead of taking that risk (hunt2 s1090x prayed Weak at gap
        # 1044 holding a food ration, failed, then ate the ration)
        if self.last_prayer_turn is not None and self.blstats.time - self.last_prayer_turn < 1500:
            if any(item.category == nh.FOOD_CLASS and item.objs and not item.is_glob() and
                   (item.objs[0].name != 'sprig of wolfsbane' or (
                       self.blstats.hunger_state >= Hunger.WEAK
                   )) and not item.is_corpse() and
                   item.status != Item.CURSED for item in flatten_items(self.inventory.items)):
                return True
        # hypothesis: at XL < 5 the emergency prayer is the only answer to a bad fight (an XL2 elite
        # game spent it on hunger at T1350 and died to a goblin at T1660 with nothing left); eat the
        # food we carry instead of praying for hunger while that weak.
        return False


    def _step_off_cross_altar_before_pray(self):
        """Step off a non-coaligned (or unknown-alignment) altar before praying.

        NetHack 3.6.7 src/pray.c:1799 sets p_aligntyp = a_align(u.ux, u.uy) on an altar:
        - Neutral altar for a lawful hero (pray.c:938-940): prints well-pleased and
          returns without fixing hunger/HP, while consuming the prayer cooldown.
        - Opposite-alignment altar (pray.c:1812-1824): flips alignment negative and
          forces prayer failure + divine anger.
        """
        bl = self.blstats
        y0, x0 = int(bl.y), int(bl.x)
        level = self.current_level()
        on_altar = (y0, x0) in level.altars or level.objects[y0, x0] in G.ALTAR
        if not on_altar:
            return False
        altar_align = level.altars.get((y0, x0), Character.UNKNOWN)
        if altar_align == self.character.alignment and altar_align != Character.UNKNOWN:
            return False  # co-aligned altar gives a prayer bonus (pray.c:979)
        if self.character.prop.hallu or (int(getattr(bl, 'prop_mask', 0)) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN)):
            return False
        H, W = level.walkable.shape
        mt = self.monster_tracker
        mons = list(self.get_visible_monsters())
        cands = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y0 + dy, x0 + dx
                if not (0 <= ny < H and 0 <= nx < W):
                    continue
                if not level.walkable[ny, nx]:
                    continue
                if (ny, nx) in level.altars or level.objects[ny, nx] in G.ALTAR:
                    continue
                if level.objects[ny, nx] in G.TRAPS:
                    continue
                if mt.monster_mask[ny, nx] or int(self.glyphs[ny, nx]) in G.INVISIBLE_MON or int(self.glyphs[ny, nx]) in G.BOULDER:
                    continue
                if dy and dx and (level.objects[y0, x0] in G.DOORS or level.objects[ny, nx] in G.DOORS):
                    continue
                if dy and dx and level.dungeon_number == Level.SOKOBAN:
                    if (not level.walkable[y0 + dy, x0] or int(self.glyphs[y0 + dy, x0]) in G.BOULDER) and \
                            (not level.walkable[y0, x0 + dx] or int(self.glyphs[y0, x0 + dx]) in G.BOULDER):
                        continue
                adj_hostiles = sum(1 for _, my, mx, _, _ in mons if max(abs(int(my) - ny), abs(int(mx) - nx)) <= 1)
                is_diag = int(bool(dy and dx))
                cands.append((adj_hostiles, is_diag, ny, nx))
        if not cands:
            return False
        _, _, ny, nx = min(cands)
        self.log(f'PRAY stepping off non-coaligned altar {(y0, x0)} (align={altar_align}) -> {(ny, nx)}')
        try:
            self.move(ny, nx)
            return (int(self.blstats.y), int(self.blstats.x)) != (y0, x0)
        except (AgentPanic, AssertionError) as e:
            self.log(f'PRAY step off altar aborted: {e}')
            return False


    def pray(self):
        self._step_off_cross_altar_before_pray()
        self._last_prayer_left_hungry_turn = None  # interrupted/unclear prayers never inherit eligibility
        hunger0 = self.blstats.hunger_state
        gap = None if self.last_prayer_turn is None else self.blstats.time - self.last_prayer_turn
        self.log(f'PRAY hp={self.blstats.hitpoints}/{self.blstats.max_hitpoints} hunger={self.blstats.hunger_state} '
                 f'gap={gap} reason={self._pray_reason}')
        self._pray_reason = None
        if jf_config.SIM_RESCUE_PRAYER and self.blstats.hunger_state >= Hunger.WEAK and \
                not self.global_logic.dive.diving:
            # dev only (the arena never sets it; ported from rescue's 78a30e1): the Nth tour hunger prayer 'fails'
            # -- it is skipped and no prayer is made again, so every game that gets that far becomes a rescue dive
            self._sim_hunger_prayers = getattr(self, '_sim_hunger_prayers', 0) + 1
            if self._sim_hunger_prayers >= jf_config.SIM_RESCUE_PRAYER:
                self.log('SIM prayer failure: no prayers from here on')
                self._sim_no_prayers = True
                self.prayer_failed = True
                self.last_prayer_turn = self.blstats.time
                self.search()
                return True
        history_len = len(self._message_history)
        hp0, hpmax0 = self.blstats.hitpoints, self.blstats.max_hitpoints
        threats0 = {m[3].mname for m in self.get_visible_monsters() if m[0] <= 5}
        # record the prayer even if the step raises (a were-form prayer that cures lycanthropy raised inside
        # step, the turn was never stored, and the bot prayed again 104 turns later -- angry god, level lost)
        self.last_prayer_turn = self.blstats.time
        self.prayer_count = int(getattr(self, 'prayer_count', 0)) + 1
        if self.blstats.hitpoints * 7 < self.blstats.max_hitpoints or self.blstats.hitpoints < 6:
            self._lowhp_pray_turn = self.blstats.time   # FOF: the fight that forced this prayer is still there
        try:
            self.step(A.Command.PRAY)
        finally:
            self.last_prayer_turn = self.blstats.time
        messages = ' '.join(self._message_history[history_len:] + [self.message])
        wrong_deity = (
            self.character.role == Character.VALKYRIE and self.character.alignment == Character.LAWFUL and ('You begin praying to Odin' in messages or 'You begin praying to Loki' in messages)
        )
        if any(msg in messages for msg in self.PRAYER_FAILURE_MESSAGES):
            self.prayer_failed = True
            if not getattr(self, '_prayer_fail_info', None):
                self._prayer_fail_info = (
                    f"t={int(self.blstats.time)} gap={int(gap) if gap is not None else -1} "
                    f"xl={int(self.blstats.experience_level)} dw={getattr(getattr(self, 'global_logic', None), 'dive', None) and getattr(self.global_logic.dive, '_dwarves_killed', 0)} "
                    f"msg={messages[:110]}"
                )
            outcome = 'FAILED'
        elif wrong_deity:
            # pray.c:938-940: neutral/opposite altar deity does not fix hunger/HP
            outcome = 'wrong_deity'
        elif any(msg in messages for msg in self.PRAYER_SUCCESS_MESSAGES):
            self.prayer_failed = False  # pleased() only runs with the god appeased and Luck >= 0
            if getattr(self, '_friday13_unluck', False):
                t_f13 = int(self.blstats.time)
                self._friday13_luck_safe_until = max(
                    getattr(self, '_friday13_luck_safe_until', -1),
                    ((t_f13 // 600) + 1) * 600,
                )
            else:
                self._friday13_unluck = False
            outcome = 'ok'
            self._elbereth_block = None
            self.__dict__.pop('_elb_fails', None)
        else:
            outcome = 'unclear'
        if outcome == 'ok' and hunger0 == Hunger.HUNGRY and self.blstats.hunger_state == Hunger.HUNGRY:
            self._last_prayer_left_hungry_turn = self.last_prayer_turn
        # (2026-10-10) measurable prayer outcomes (early-game hazard work: failed prayers start most early deaths)
        self.log(f'PRAY result {outcome} gap={gap}: {messages[-140:]!r}')
        # TODO: return value
        return True


    def _weld_prayer_due(self):
        """WELD_PRAY: diving with the hands welded to a two-hander, or to a weapon beside a cursed shield -- exactly
        pray.c's TROUBLE_UNUSEABLE_HANDS (welded(uwep) && !freehand()), a major trouble the prayer fixes; a welded
        one-hander beside an uncursed shield is only minor trouble, which a Luck-0 prayer leaves alone."""
        from ..global_logic import Milestone
        in_scope = self.global_logic.dive.diving or (
            self.global_logic.milestone >= Milestone.FIND_SOKOBAN
        )
        if self.prayer_failed or not in_scope or self.character.prop.polymorph:
            return False
        main = self.inventory.items.main_hand
        if main is None or main.status != Item.CURSED:
            return False
        shield = self.inventory.items.off_hand
        if not (getattr(main.objs[0], 'bi', False) or (shield is not None and shield.status == Item.CURSED)):
            return False
        return self.is_safe_to_pray(jf_config.WELD_PRAY_GAP)


    _NUT_FINISH = re.compile(r"You finish eating (?:the |a |an )?(.+?)[.!]")


    def _nutrition_rate(self):
        """eat.c gethungry(): nutrition used per turn with what we wear (averaged over odd/even turns and moves%20)."""
        worn = {i.objs[0].name for i in self.inventory.items if i.equipped and i.objs and len(i.objs) == 1}
        rings = sum(1 for i in self.inventory.items if i.equipped and i.category == nh.RING_CLASS)
        amulet = any(i.equipped and i.category == nh.AMULET_CLASS for i in self.inventory.items)
        rate = 0.0 if 'slow digestion' in worn else 1.0
        if 'regeneration' in worn:
            rate += 0.5
        if self.blstats.carrying_capacity >= 2:      # Stressed or worse (near_capacity() > SLT_ENCUMBER)
            rate += 0.5
        if 'hunger' in worn:
            rate += 0.5
        if 'conflict' in worn:
            rate += 0.5
        return rate + rings / 20.0 + (1.0 / 20.0 if amulet else 0.0)


    def _food_nutrition(self, what):
        what = what.strip()
        partly = what.startswith('partly eaten ')
        what = what.replace('partly eaten ', '')
        val = None
        if what.endswith(' corpse'):
            mname = what[:-len(' corpse')]
            try:
                val = MON.permonst(MON.from_name(mname)).cnutrit
            except Exception:
                val = None
        else:
            try:
                val = O.from_name(what, nh.FOOD_CLASS).nutrition
            except Exception:
                val = None
            if (what == 'cram ration' and getattr(getattr(self, 'character', None), 'race', None) == Character.DWARF):
                val = 700
        if val is None:
            return None
        return val / 2 if partly else val


    def _nutrition_update(self):
        """(ours) JF_NUTRITION: estimate u.uhunger from the source's rules (eat.c): start 900, gethungry() per turn,
        meals add their nutrition, a hunger prayer resets to 900 (pray.c fix_worst_trouble), and every hunger
        status change re-anchors to newuhs()'s exact threshold (Satiated >1000, Not hungry >150, Hungry >50,
        Weak >0). NUT lines log each anchor's error so the estimate is checked in every game."""
        if not hasattr(self, 'blstats'):
            return
        t = int(self.blstats.time)
        hs = min(int(self.blstats.hunger_state), 4)    # 5 fainted / 6 starved count as Fainting
        st = self.__dict__.get('_nut')
        if st is None:
            st = self._nut = {'est': 900.0, 't': t, 'hs': hs, 'eating_since': None}
        if t > st['t']:
            st['est'] -= (t - st['t']) * self._nutrition_rate()
            st['t'] = t
        msg = self.message or ''
        meal = getattr(self, '_nutrition_food_transaction', None)
        if meal is not None and 'Blecch!  Rotten' in msg:
            meal['rotten'] = True
        if 'Blecch!  Rotten' in msg:
            st['rotten_meal_t'] = t
        if 'tastes' in msg or 'You resume your meal' in msg or 'This food really hits the spot' in msg:
            if st['eating_since'] is None:
                st['eating_since'] = t
        for m in self._NUT_FINISH.finditer(msg):
            what = m.group(1)
            v = self._food_nutrition(what)
            if meal is not None and meal['credited']:
                continue
            if meal is None:
                # Fix atom_operation / post-eat() double-crediting: when eat() returns while
                # self.message still holds the exact same finish line, meal is already None
                # and the old code credited +200/+800 a second time (s975200037, s979000020).
                last_cf = st.get('last_credited_finish')
                if last_cf is not None and last_cf[1] == what and last_cf[2] == msg and t - last_cf[0] <= 20:
                    continue
            if v is not None:
                rotten_resumed = (
                    'You resume your meal' in msg and st.get('rotten_meal_t') is not None and 0 <= t - st['rotten_meal_t'] <= 60
                )
                if meal is not None and meal['full'] and meal['rotten']:
                    # eat.c:1668-1688 quarters a rotten corpse's oeaten;
                    # eat.c:2674-2684 halves ordinary rotten food. Only a full
                    # meal with a public rotten receipt has a known starting value.
                    v = v / 2 if meal['noncorpse'] else int(v) // 4
                    self.log(f'NUT observed rotten full meal: credit={v:g}')
                elif rotten_resumed:
                    is_corp = what.strip().endswith(' corpse')
                    v = int(v) // 4 if is_corp else v / 2
                    st['rotten_meal_t'] = None
                    self.log(f'NUT observed rotten resumed meal: credit={v:g}')
                st['est'] += v
                if meal is not None:
                    meal['credited'] = True
                st['last_credited_finish'] = (t, what, msg)
                if not rotten_resumed and 'Blecch!  Rotten' not in msg:
                    st['rotten_meal_t'] = None
            st['eating_since'] = None
        if ('It contains spinach.' in msg and 'You stop opening' not in msg
                and st.get('last_tin_msg') != (t, msg)):
            st['est'] += 600.0
            st['last_tin_msg'] = (t, msg)
            st['grace_until'] = max(st.get('grace_until', -1), t + 15)
        elif ('You consume ' in msg and 'It contains spinach.' not in msg
                and st.get('last_tin_msg') != (t, msg)):
            st['est'] += 100.0
            st['last_tin_msg'] = (t, msg)
            st['grace_until'] = max(st.get('grace_until', -1), t + 15)
        if st.get('last_pot_msg') != (t, msg):
            if 'This tastes like fruit juice.' in msg or 'That was a refreshing drink.' in msg:
                st['est'] += 50.0
                st['last_pot_msg'] = (t, msg)
                st['grace_until'] = max(st.get('grace_until', -1), t + 15)
            elif 'Ooph!  This tastes like liquid fire!' in msg or 'This tastes like booze.' in msg:
                st['est'] += 40.0
                st['last_pot_msg'] = (t, msg)
                st['grace_until'] = max(st.get('grace_until', -1), t + 15)
        if 'You vomit' in msg and st.get('last_vomit_msg') != (t, msg):
            st['est'] -= 20.0
            st['last_vomit_msg'] = (t, msg)
        if 'You stop eating' in msg:
            st['eating_since'] = None      # partial meal: the next status change re-anchors
        if 'stomach feels content' in msg:
            st['est'] = 900.0
            self.log('NUT prayer fixed hunger: est = 900')
        # eat.c newuhs(): Satiated >1000, Not hungry 151..1000, Hungry 51..150, Weak 1..50, Fainting <= 0. The shown
        # status is a range; a drop from burning (not eating) is exact at the boundary. While eating (and until the
        # status line catches up after a meal or a prayer) the shown status lags, so only raise the estimate then.
        lo = {0: 1001, 1: 151, 2: 51, 3: 1, 4: -10 ** 6}[hs]
        hi = {0: 10 ** 6, 1: 1000, 2: 150, 3: 50, 4: 0}[hs]
        if 'You finish eating' in msg or 'stomach feels content' in msg:
            st['grace_until'] = t + 15
        in_grace = st['eating_since'] is not None or t <= st.get('grace_until', -1)
        if not in_grace:
            # Message-level exact anchors: blstats.hunger_state can lag 1 turn behind the message
            if 'You are beginning to feel hungry.' in msg and st.get('last_msg_anchor') != (t, 2):
                st['est'] = min(st['est'], 150.0)
                st['last_msg_anchor'] = (t, 2)
            elif 'You are beginning to feel weak.' in msg and st.get('last_msg_anchor') != (t, 3):
                st['est'] = min(st['est'], 50.0)
                st['last_msg_anchor'] = (t, 3)
            elif 'You faint from lack of food.' in msg and st.get('last_msg_anchor') != (t, 4):
                st['est'] = min(st['est'], 0.0)
                st['last_msg_anchor'] = (t, 4)
        if hs != st['hs']:
            old = st['hs']
            if hs > old and not in_grace:   # hungrier by burning: exactly at the new state's top
                self.log(f'NUT anchor {old}->{hs}: est {st["est"]:.0f} vs {hi} (err {st["est"] - hi:+.0f})')
                if hs == 4:
                    # On Weak->Fainting the hero faints ~10t immediately, so est is already < 0;
                    # never clamp upward to 0.0.
                    st['est'] = min(st['est'], 0.0)
                else:
                    st['est'] = float(hi)
            st['hs'] = hs
        if st['est'] < lo:
            st['est'] = float(lo)
        elif st['est'] > hi and not in_grace:
            st['est'] = float(hi)


    def nutrition(self):
        """(ours) the JF_NUTRITION estimate of u.uhunger (None when the tracker is off)."""
        st = self.__dict__.get('_nut')
        return None if st is None else st['est']


    @Strategy.wrap
    def eat_staple_from_ground(self, *, _floor_index=None):
        """Use a known owned staple already underfoot during calm hungry travel."""
        if _floor_index is None and not legacy_allowed(self,'eat_staple_from_ground'):
            yield False
        from ..item.hunger import STAPLES
        bl = self.blstats
        if bl.hunger_state not in (Hunger.HUNGRY, Hunger.WEAK, Hunger.FAINTING) or \
                bl.hitpoints != bl.max_hitpoints or bl.prop_mask or bl.carrying_capacity >= 4 or \
                any(self._observation['misc']) or self.character.prop.polymorph or \
                self.hostile_near(6) or bl.time < getattr(self, '_eat_blocked_until', -1):
            yield False
        # Preserve normal carried-meal and last-cure handling. No route search,
        # inventory transfer or sale: eat.c:3088-3104,3142-3169 handles floor food.
        if _floor_index is None and any(not i.is_corpse() for i in self.edible_carried_food()):
            yield False
        food = next((i for index,i in enumerate(self.inventory.items_below_me or [])
                     if (_floor_index is None or index==_floor_index) and i.category == nh.FOOD_CLASS and i.is_unambiguous() and
                     not i.is_corpse() and not i.is_glob() and i.object.name in STAPLES and
                     i.shop_status == Item.NOT_SHOP and i.status != Item.CURSED), None)
        if food is None:
            yield False
        yield True
        self.log(f'FOOD underfoot staple handoff: {food.text!r}')
        self.inventory.eat(food)


    def corpse_appetite(self):
        return self.blstats.hunger_state >= Hunger.NOT_HUNGRY


    def _is_corpse_editable(self, monster_id, age_turn):
        permonst = MON.permonst(monster_id)

        # hypothesis: starving (Weak or worse) with HP to spare, poison (-1d4 Str, -1d15 HP) or acid
        # (-1d15 HP) beats fainting next to a monster -- two XL11 dives died that way in the Mines
        starving = self.blstats.hunger_state >= Hunger.WEAK and self.blstats.hitpoints > 40

        # POISON_EATS: kobolds are ~15% of the grind's corpse nutrition that nobody eats (a pet won't touch them
        # either); eat.c: 4 times in 5 -1d4 Str (18/xx points: barely matters) and -1d15 HP -- fine at high HP
        poison_ok = False

        # (2026-10-10) POISON_RES_SEEK: poison killed several disc133 games (poisoned arrows, spikes, stings: instadeath
        # 1/30, Str loss). eat.c givit: corpses that convey poison resistance (mconveys MR_POISON 0x20: killer bee,
        # soldier ant, scorpion, centipede...) give it ~20-30% per corpse. Until resistant, eat them at decent HP (cost:
        # 1d4 Str 4 times in 5 and 1d15 HP); once resistant, poisonous corpses are harmless.
        poison_res = 'poison resistance' in getattr(self, '_intrinsics_logged', set())
        if permonst.mflags1 & MON.M1_POIS != 0 and (poison_res or (getattr(permonst, 'mconveys', 0) & 0x20 and
                               self.blstats.hitpoints >= max(25, 0.6 * self.blstats.max_hitpoints))):
            poison_ok = True
        if self.character.race != Character.ORC and permonst.mflags1 & MON.M1_POIS != 0 and not starving and \
                not poison_ok:
            return False

        # TODO: read intrinsics
        if permonst.mflags1 & MON.M1_ACID != 0 and not starving:
            return False

        if permonst.mflags2 & MON.M2_WERE != 0:
            return False

        # polymorph
        if monster_id in [MON.id_from_name(name) for name in ['chameleon', 'doppelganger', 'sandestin']]:
            return False

        # remove random intrinsic
        if monster_id in [MON.id_from_name(name) for name in ['disenchanter']]:
            return False

        # hallucination
        if monster_id in [MON.id_from_name(name) for name in ['abbot', 'violet fungus', 'yellow mold']]:
            return False

        # stun
        if monster_id in [MON.id_from_name(name) for name in ['bat', 'giant bat']]:
            return False

        # aggravate monster
        if monster_id in [MON.id_from_name(name) for name in ['dog', 'little dog', 'large dog',
                                                              'kitten', 'housecat', 'large cat']]:
            return False

        # teleportitis
        # if ord(permonst.mlet) in [MON.S_LEPRECHAUN, MON.S_NYMPH]:
        #     return False

        # petrification
        if ord(permonst.mlet) == MON.S_COCKATRICE or monster_id == MON.id_from_name('Medusa'):
            return False

        # temporary prevents movement
        if ord(permonst.mlet) == MON.S_MIMIC:
            return False

        # cannibalism
        race_flag = {
            Character.HUMAN: MON.M2_HUMAN,
            Character.DWARF: MON.M2_DWARF,
            Character.ELF: MON.M2_ELF,
            Character.GNOME: MON.M2_GNOME,
            Character.ORC: 0,
        }[self.character.race]
        if self.character.role == Character.CAVEMAN:
            race_flag = 0
        if permonst.mflags2 & race_flag:
            return False

        # a lycanthrope eating its own were family is a cannibal too (eat.c maybe_cannibal: were_beastie(pm)
        # == u.ulycn): Luck -2..-5 and permanent aggravate monster. Public s13 ate three jackal corpses right
        # after a werejackal bite and its next prayer failed ('Thou art arrogant'), so did jf25 s10's
        if permonst.mname in self.character.were_family():
            return False

        # corpse aging: eat.c taints at rotted = age / (10 + rn2(20)) > 5 (a cursed corpse gets +2) and
        # "rotten" (vomiting, passing out) from rotted > 3 -- 30 turns keeps clear of both
        if self.blstats.time - age_turn >= jf_config.CORPSE_MAX_AGE and \
                monster_id not in [MON.id_from_name('lizard'), MON.id_from_name('lichen')]:
            return False

        return True


    RESERVE_CORPSE_IDS = frozenset(MON.id_from_name(n) for n in ('lichen', 'lizard'))


    def carried_reserve_corpses(self):
        return sum(item.count for item in flatten_items(self.inventory.items)
                   if item.is_corpse() and item.monster_id in self.RESERVE_CORPSE_IDS)


    def reserve_corpse(self, monster_id):
        """LICHEN_RESERVE enables storing lichen without a count cap; capacity still governs.
        Keep a lichen/lizard corpse (they never rot) instead of eating it off the floor while
        not Weak. Eaten at once it only lengthens whatever cycle we are in; carried, eat_from_inventory spends it
        when Weak before a safe prayer gap -- the starved cycles (31% of the base grinds' prayer cycles turned
        Weak 800-899 turns after the last prayer, 26% fainted, and all 9 fainting deaths came in cycles that
        had eaten 0-100 nutrition). We ate ~9 lichen corpses per grind (~1800 nutrition)."""
        # (2026-10-09, doctrine audit gap 2) always carry one lizard corpse -- the stoning cure (eat.c fix_petrification),
        # in the dive too (15 of 396 recent deaths were petrifications)
        if monster_id == MON.from_name('lizard') - nh.GLYPH_MON_OFF and not any(i.is_corpse() and i.monster_id == monster_id for i in flatten_items(self.inventory.items)):
            return True
        if not (jf_config.LICHEN_RESERVE and monster_id in self.RESERVE_CORPSE_IDS and
                self.blstats.hunger_state < Hunger.WEAK and not self.global_logic.dive.diving and
                (monster_id == MON.id_from_name('lichen') or
                 self.carried_reserve_corpses() < jf_config.LICHEN_RESERVE)):
            return False
        # only if the item priority can keep it (it keeps items in order within character.carrying_capacity):
        # a heavy pack left a jf14 lichen corpse neither picked up nor eaten while we walked over it for 400 turns
        try:
            if monster_id == MON.id_from_name('lichen') and self.global_logic.milestone <= Milestone.SOLVE_SOKOBAN:
                # The early pack allocator puts lichen ahead of droppable loot.
                # Do not eat it merely because that loot currently fills the pack.
                lichen_density = MON.permonst(monster_id + nh.GLYPH_MON_OFF).cnutrit / max(
                    MON.permonst(monster_id + nh.GLYPH_MON_OFF).cwt, 1)
                density = self.global_logic.item_priority.early_food_density
                weight = sum(item.weight() for item in flatten_items(self.inventory.items)
                             if not self.inventory._droppable(item) or item.equipped or
                             density(item) is not None and density(item) >= lichen_density)
                return weight + MON.permonst(monster_id + nh.GLYPH_MON_OFF).cwt <= self.character.carrying_capacity
            weight = sum(item.weight() for item in flatten_items(self.inventory.items))
        except Exception:
            return False
        return weight + 2 * MON.permonst(monster_id + nh.GLYPH_MON_OFF).cwt <= self.character.carrying_capacity


    _GIANTS = ('giant', 'stone giant', 'hill giant', 'fire giant', 'frost giant', 'storm giant', 'ettin', 'titan',
               'minotaur')


    def power_corpse_ids(self):
        """(2026-10-09, character_improvement.md #3) POWER_CORPSES: corpses worth a detour whatever the hunger (eat.c
        cpostfx): wraith (+1 XL, 0 nutrition: never chokes), floating eye until telepathic, giants (+Str, gain
        strength) while Str < 18/100 and not Satiated. Only with nothing hostile in view and HP >= 50%."""
        bl = self.blstats
        if self.get_visible_monsters() or bl.hitpoints < 0.5 * bl.max_hitpoints or self.character.prop.hallu or self.character.prop.polymorph:
            return frozenset()
        ids = {MON.id_from_name('wraith')}
        if not getattr(self.character, 'telepathic', False):
            ids.add(MON.id_from_name('floating eye'))
        str_max = bl.strength >= 18 and bl.strength_percentage >= 100 or bl.strength > 18
        if not str_max and bl.hunger_state >= Hunger.NOT_HUNGRY:
            ids.update(MON.id_from_name(n) for n in self._GIANTS if n != 'minotaur')
        return frozenset(ids)


    @utils.debug_log('eat_corpses_from_ground')
    @Strategy.wrap
    def eat_corpses_from_ground(self, only_below_me=True, max_dist=None, max_age=None, only_ids=None, *, _target=None):
        if _target is None and not legacy_allowed(self,'eat_corpses_from_ground'):
            yield False
        if self._defer_soko_corpse():
            yield False
        # max_dist / max_age (CLAIM_CORPSES): only fresh corpses a few steps away
        if self.blstats.time < getattr(self, '_eat_blocked_until', -1):
            yield False
        yielded = False
        level = self.current_level()
        to_eat = []  # (y, x, monster_id)
        trace = getattr(self, '_env_eat_trace', False)
        if trace:
            self.__dict__.setdefault('_eat_calls', []).append((self.blstats.time, only_below_me))
            near = []
            for (cy, cx), mp in level.corpses_to_eat.items():
                if max(abs(cy - self.blstats.y), abs(cx - self.blstats.x)) <= 3:
                    for mid, age in mp.items():
                        why = []
                        if level.shop[cy, cx]: why.append('shop')
                        if self.reserve_corpse(mid): why.append('reserve')
                        if not self._is_corpse_editable(mid, age): why.append('rules/age')
                        if only_below_me and (cy, cx) != (self.blstats.y, self.blstats.x): why.append('not below')
                        if max_dist is not None and max(abs(cy - self.blstats.y), abs(cx - self.blstats.x)) > max_dist:
                            why.append('max_dist')
                        if max_age is not None and self.blstats.time - age > max_age: why.append('max_age')
                        near.append(f'{MON.permonst(mid + nh.GLYPH_MON_OFF).mname}@{int(cy)},{int(cx)} age{self.blstats.time - age}'
                                    f'{"[" + ",".join(why) + "]" if why else "[ok]"}')
            if near:
                self.log(f'EATTRACE call below={only_below_me} max_dist={max_dist} max_age={max_age} '
                         f'hunger={self.blstats.hunger_state} me=({self.blstats.y},{self.blstats.x}) near={near}')

        if only_below_me:
            y, x = self.blstats.y, self.blstats.x
            if (y, x) not in level.corpses_to_eat:
                yield False
            corpse_mapping = level.corpses_to_eat[y, x]
            for monster_id, corpse_age in corpse_mapping.items():
                if level.shop[y, x]:
                    continue
                if self.reserve_corpse(monster_id):
                    continue
                if self._is_corpse_editable(monster_id, corpse_age):
                    to_eat.append((y, x, monster_id))

        else:
            for (y, x), corpse_mapping in level.corpses_to_eat.items():
                if max_dist is not None and max(abs(y - self.blstats.y), abs(x - self.blstats.x)) > max_dist:
                    continue
                for monster_id, corpse_age in corpse_mapping.items():
                    if level.shop[y, x]:
                        continue
                    if max_age is not None and self.blstats.time - corpse_age > max_age:
                        continue
                    if self.reserve_corpse(monster_id):
                        continue
                    if self._is_corpse_editable(monster_id, corpse_age):
                        to_eat.append((y, x, monster_id))

        if only_ids is not None:
            ids = only_ids() if callable(only_ids) else only_ids   # evaluated now (the strategy list is built once)
            to_eat = [e for e in to_eat if e[2] in ids]
        if _target is not None:
            key,y,x,species,born = _target
            to_eat = [e for e in to_eat if tuple(level.key())==tuple(key) and e==(y,x,species)
                      and level.corpses_to_eat.get((y,x),{}).get(species)==born]
        if not to_eat:
            yield False

        dis = self.bfs()
        # (ours) JF_EAT_OLDEST: after a pack kill the nearest-first order let the rest pass CORPSE_MAX_AGE while we ate
        # the first (a hill orc takes ~18 turns, eat.c reqtime 3 + cwt/64): 69% of the real, near, allowed corpses
        # that aged out did so while we ate another. Among corpses within 8 steps, eat the oldest first
        age_of = lambda e: level.corpses_to_eat.get((e[0], e[1]), {}).get(e[2], self.blstats.time)
        order = lambda e: dis[e[0], e[1]]
        cand = to_eat
        to_eat = sorted(filter(lambda e: dis[e[0], e[1]] != -1 and (max_dist is None or dis[e[0], e[1]] <= max_dist),
                               to_eat), key=order)
        if trace:
            self.log(f'EATTRACE pick max_dist={max_dist}: cand={[(int(y), int(x), int(dis[y, x])) for y, x, _ in cand]} '
                     f'-> {[(int(y), int(x)) for y, x, _ in to_eat[:3]]}')
        if not to_eat:
            yield False

        target_y, target_x, monster_id = to_eat[0]

        if (target_y, target_x) != (self.blstats.y, self.blstats.x):
            if not yielded:
                yielded = True
                yield True
            try:
                self.go_to(target_y, target_x, debug_tiles_args=dict(color=(255, 255, 0), is_path=True))
            except AgentPanic as e:
                if trace:
                    self.log(f'EATTRACE go_to ({target_y},{target_x}) interrupted: {str(e)[:80]}')
                raise

        if self._defer_soko_corpse():
            return
        # TODO: checking level.corpses_to_eat again (moving to non-existing corpses often)
        if (target_y, target_x) in level.corpses_to_eat and monster_id in level.corpses_to_eat[target_y, target_x]:
            corpse_age = level.corpses_to_eat[target_y, target_x][monster_id]
            if _target is not None and (tuple(self.current_level().key())!=tuple(_target[0]) or corpse_age!=_target[4]):
                return  # Route/observation changed the selected public corpse binding.
            if level.shop[target_y, target_x]:
                del level.corpses_to_eat[target_y, target_x]
                return
            if trace:
                self.log(f'EATTRACE at ({target_y},{target_x}) age {self.blstats.time - corpse_age}: below='
                         f'{[(i.text[:30], i.count) for i in self.inventory.items_below_me if i.is_corpse()]}')
            for item in self.inventory.items_below_me:
                # a stack of same-kind corpses has one merged (averaged) age we can't know: 'There are 2
                # raven corpses here; eat one?' -> 'Ulch - that meat was tainted!', dead at Dlvl 22
                # EAT_STACKS (B1): our record is the FIRST kill's turn (later kills on the square aren't recorded) and
                # invent.c merged() averages ages by quantity, so the stack is never older than the record
                if item.is_corpse() and item.monster_id == monster_id:
                    if self._is_corpse_editable(monster_id, corpse_age):
                        if not yielded:
                            yielded = True
                            yield True
                        try:
                            self.inventory.eat(item)
                        except (AgentPanic, AssertionError) as e:
                            # (2026-10-10) a stale corpse record (pet ate it, it was picked up...) was retried forever:
                            # disc132 s10. had 529 'no such food ... lichen corpse' panics. Forget it and move on
                            if 'no such food' not in str(e) and 'nested containers' not in str(e):
                                raise
                            level.corpses_to_eat.get((target_y, target_x), {}).pop(monster_id, None)
                            self.log(f'EAT: corpse record at {(target_y, target_x)} was stale, dropped')
                            # eat() leaves the game's 'What do you want to eat? [..]' prompt open (hunt1: the next
                            # keys went into it, 'You don't have that object.')
                            for _ in range(3):
                                if 'want to eat' in (self.single_message or '') + (self.message or ''):
                                    self.step(A.Command.ESC)
                                else:
                                    break
                            self.inventory.get_items_below_me()   # eat() cleared the below-me state: look again
                            return
                        finally:
                            m_eat = (self.message or '').lower()
                            if 'tainted' in m_eat:
                                level.corpses_to_eat.get((target_y, target_x), {}).pop(monster_id, None)
                                self.log(f'EAT: purged tainted corpse id={monster_id} at {(target_y, target_x)}')
                        return

            if not yielded:
                del level.corpses_to_eat[target_y, target_x][monster_id]

        if not yielded:
            yield False


    def carried_meal_proposal(self, *, _meal_ref=None):
        """Pure existing meal policy: public candidate or None, no commands/logs.

        Keep the same grind/reserve/prayer and fallback-food rules. Reporting
        belongs to execution; an assessment may call this repeatedly.
        """
        if not self.inventory.items._inventory_valid:
            return None
        if self.blstats.time < getattr(self, '_eat_blocked_until', -1):
            return None
        if self.blstats.hunger_state < Hunger.HUNGRY:
            return None
        grind = self.global_logic.milestone == self.global_logic.milestone.__class__.BE_ON_FIRST_LEVEL
        diving = self.global_logic.dive.diving or (not grind)
        if _meal_ref is None and not diving and not self.prayer_failed and self.blstats.hunger_state < Hunger.FAINTING and \
                (self.blstats.hunger_state == Hunger.HUNGRY or self.is_safe_to_pray(self.SAFE_HUNGER_PRAYER_GAP)) and \
                not (self.blstats.hunger_state >= Hunger.WEAK and self._eat_before_praying(report=False)):
            return None
        return next((item for item in self.edible_carried_food()
                     if (_meal_ref is None or self.inventory.items.get_letter(item)==_meal_ref)
                     and not self.inventory.tin_eating_blocked(item, report=False)), None)


    @utils.debug_log('eat_from_inventory')
    @Strategy.wrap
    def eat_from_inventory(self, *, _meal_ref=None):
        if _meal_ref is None and not legacy_allowed(self,'eat_from_inventory'):
            yield False
        item = self.carried_meal_proposal(_meal_ref=_meal_ref)
        if (self.blstats.time >= getattr(self, '_eat_blocked_until', -1)
                and self.blstats.hunger_state >= Hunger.HUNGRY):
            if os.environ.get("JF_EAT_DEBUG") == "1" and self.blstats.hunger_state >= Hunger.WEAK:
                self.log(f'EATDBG hunger={self.blstats.hunger_state} food={[str(i) for i in self.edible_carried_food()]}')
        if item is None:
            yield False
        yield True
        # Inventory, hunger and prayer facts may change at the scheduler yield.
        item = self.carried_meal_proposal(_meal_ref=_meal_ref)
        if item is None:
            return
        if item.objs[0].name == 'sprig of wolfsbane':
            self.log(f'HUNGER emergency wolfsbane: hunger={self.blstats.hunger_state}')
        self.inventory.eat(item)


    @utils.debug_log('unload_to_eat')
    @Strategy.wrap
    def unload_to_eat(self):
        """Make carried food usable by reducing the native encumbrance.

        Meals are refused at Overtaxed or worse (eat.c:2458, hack.c:3131-3140).
        The normal-form policy keeps its conservative Burdened target; small
        forms use the fallback only when native encumbrance actually blocks food.
        Keep the lightest meal if surplus food itself is the remaining load.
        """
        bl = self.blstats
        if getattr(self, '_env_unload_debug', False) and bl.carrying_capacity >= 2 and bl.hunger_state >= Hunger.HUNGRY:
            self.log(f'UNLOADDBG cap={bl.carrying_capacity} hunger={bl.hunger_state} food={len(self.edible_carried_food())} '
                     f'items={[(i.text[:20], i.equipped, i.can_be_dropped_from_inventory()) for i in self.inventory.items][:8]}')
        # were_unload preserves every edible item. A small form can still be
        # Overloaded by food alone, so it also needs this last-resort fallback.
        # eat.c:2458 / hack.c:3131-3140 refuse meals at Overtaxed (4), not
        # merely Stressed. In a form, do not discard food below that boundary.
        polymorphed = self.character.prop.polymorph
        if bl.carrying_capacity < (4 if polymorphed else 2) or bl.hunger_state < Hunger.HUNGRY or not self.edible_carried_food():
            yield False
        dig = self.global_logic.dive.digging_tool()
        cand = [i for i in self.inventory.items
                if not i.equipped and i.can_be_dropped_from_inventory() and i.category not in (nh.FOOD_CLASS, nh.COIN_CLASS)
                and not i.is_container() and i is not dig]
        if not cand:
            # xx10456: a were form whose pack is already only gold + food (3 food rations, pears...) is still Overloaded:
            # drop the gold, then the heaviest food, keeping the lightest edible item to eat
            top_items_set = None
            food = sorted(
                (i for i in self.edible_carried_food() if top_items_set is None or i in top_items_set),
                key=lambda i: i.weight(),
            )
            cand = [i for i in self.inventory.items if i.category == nh.COIN_CLASS and i.can_be_dropped_from_inventory()]
            if not cand:
                cand = [i for i in food[1:] if not i.equipped and i.can_be_dropped_from_inventory()]
        if not cand:
            yield False
        yield True
        cand.sort(key=lambda i: -i.weight())
        self.log(f'UNLOAD_TO_EAT capacity {bl.carrying_capacity} small_form={polymorphed}: '
                 f'dropping {cand[0].text!r} ({cand[0].weight()})')
        self.inventory.drop([cand[0]], smart=False)
        if polymorphed:
            # Recover surplus food with the existing were-pile mechanism once
            # normal again, rather than permanently abandoning the reserve.
            pile = (*self.current_level().key(), bl.y, bl.x, bl.time)
            piles = self.__dict__.setdefault('_were_piles', [])
            if not any(p[:4] == pile[:4] for p in piles):
                piles.append(pile)


    _TIN_SMELL = re.compile(r'It smells like (?:the )?([A-Za-z -]+?)\.')


    _BAD_TIN_WORDS = ('cockatrice', 'chickatrice', 'Medusa', 'green slime', 'were', 'little dog', 'large dog',
                      'dogs', 'kitten', 'housecat', 'large cat', 'chameleon', 'doppelganger', 'sandestin',
                      'genetic engineer')


    _CANNIBAL_WORDS = {Character.HUMAN: ('human',),
                       Character.DWARF: ('dwar',), Character.ELF: ('elf', 'elves', 'Woodland-el', 'Green-el',
                                                                    'Grey-el', 'Elvenking'),
                       Character.GNOME: ('gnom',), Character.ORC: ()}


    def _tin_smell_unreliable(self):
        observation = getattr(self, '_observation', None)
        flags = (int(observation['blstats'][nh.NLE_BL_CONDITION])
                 if observation is not None and 'blstats' in observation
                 else int(getattr(getattr(self, 'blstats', None), 'prop_mask', 0)))
        return bool(flags & nh.BL_MASK_HALLU)


    def _bad_tin(self, message):
        # eat.c:1330-1335 randomizes meat smells while hallucinating;
        # footrice smells like "chicken" even without stone resistance.
        # Spinach has its own explicit, non-randomized message (1391-1398).
        if self._tin_smell_unreliable() and 'It contains spinach.' not in message:
            return True
        m = self._TIN_SMELL.search(message)
        if m is None:
            return False
        what = m.group(1)
        if any(w in what for w in self._BAD_TIN_WORDS):
            return True
        if any(w in what for w in ('yellow mold', 'violet fung')):
            return True
        # a lycanthrope's own were family is cannibalism in a tin as well (eat.c maybe_cannibal)
        if any(name in what for name in ('jackal', 'fox', 'coyote', 'rat', 'wolf', 'warg')
                    if any(name in f for f in self.character.were_family())):
            return True
        return any(w in what for w in self._CANNIBAL_WORDS.get(self.character.race, ()))


    def carried_food_nutrition(self):
        """Nominal full-unit nutrition of policy-eligible carried food.

        Corpses use monster nutrition; unidentified types count as zero. This is
        not guaranteed remaining nutrition or survival turns: eat.c:2675-2701
        reduces rotten/partly eaten meals, and gethungry adds conditional drains.
        Container contents may also require extraction before eating.
        """
        total = 0
        for item in self.edible_carried_food():
            if item.is_corpse():
                total += getattr(MON.permonst(item.monster_id + nh.GLYPH_MON_OFF), 'cnutrit', 0) * item.count
            elif item.is_unambiguous():
                total += getattr(item.object, 'nutrition', 0) * item.count
        return total


    def edible_carried_food(self):
        """Ready supported meals first; retain all existing emergency fallbacks."""
        lizard = MON.from_name('lizard') - nh.GLYPH_MON_OFF
        # Keep the last stoning cure normally. Release it while Weak if no other
        # ready meal and no eligible hunger prayer (or a known failed prayer):
        # eat.c:2966-2987 can make the first Fainting transition unconscious.
        keep_lizard = self.blstats.hunger_state < Hunger.FAINTING and sum(i.count for i in flatten_items(self.inventory.items) if i.is_corpse() and i.monster_id == lizard) <= 1
        if keep_lizard and self.blstats.hunger_state == Hunger.WEAK:
            from ..item.hunger import last_lizard_food_due
            keep_lizard = not last_lizard_food_due(self)
        items = list(flatten_items(self.inventory.items))
        food = [item for item in items
                if item.category == nh.FOOD_CLASS and not item.is_glob() and item.objs[0].name != 'sprig of wolfsbane' and
                (not item.is_corpse() or
                 item.monster_id in [MON.from_name(n) - nh.GLYPH_MON_OFF for n in ['lizard', 'lichen']]) and
                not (keep_lizard and item.is_corpse() and item.monster_id == lizard)]
        # objects.c:765: 40 nutrition; eat.c:2191-2194 also cures lycanthropy.
        # Reserve the cure normally, but never exclude our last food while Weak.
        if self.blstats.hunger_state >= Hunger.WEAK:
            food.extend(i for i in items if i.category == nh.FOOD_CLASS and
                        i.objs[0].name == 'sprig of wolfsbane')
        # Use the same public calm-meal contract as the bounded item interface.
        # Inventory letter order must not choose tripe (eat.c:1806-1820) or an
        # old egg (eat.c:1875-1880) ahead of a ready normal meal. Keep fallback
        # foods available, and preserve order within each group.
        from ..item.hunger import _meal_type_refusal
        return sorted(food, key=lambda item: _meal_type_refusal(self, item) is not None)
