"""Semi-MDP Option-Level Pre-Sokoban Macro RL Controller.

Owns the 4 Pre-Sokoban macro decisions strictly when `jf_config.PRESOKO_MACRO_RL_V1`
is True and outside Sokoban (`dnum != Level.SOKOBAN`):
  1. Goal / Floor / Exit (`choose_goal`): true Semi-MDP option commitments (~5-12
     decisions/episode, re-evaluated ONLY on XL gain, gear milestone, Mines completion,
     stagnation, or prayer_failed — never 1-step dithering!).
  2. Hunger Prayer (`hunger_prayer_gap_override`): WAIT_ELBERETH vs PRAY_NOW for
     gap in (900, 1400], preserving STARVE_DEADLINE safety.
  3. Peaceful Dwarf Hunt (`allow_dwarf_hunt`): only queried when a dwarf is visible
     outside Mines (never attacks peaceful dwarves in Mines!).
  4. Excalibur Fountain Dip (`allow_excal_dip`): cached strictly per (xl_bucket, has_pick)
     so XL-up / gear changes immediately unlock dipping, with safe unwielded dipping.

Supported modes (`PRESOKO_MACRO_RL_MODE`):
  - 'policy'         : queries pure-NumPy PreSokoMacroNumpyPolicy (.npz)
  - 'teacher' / 'regime_a_clean' : Pkg34 grind + calm V2 prayer + exact align + Pkg34 Excal
  - 'regime_b_fast'  : Fast progression (D1->D2->D3, exit XL7 or XL6 w/ Excal+AC<=0) + unwielded Excal XL>=6
  - 'regime_c_d2safe': D2-safe grind (D1->D2 only, skips D3) + exit XL7(kit)/XL8 + unwielded Excal XL>=6
  - 'regime_d_mines' : Peaceful Dwarven Mines 1-2 gear-up (XL4-6) + zero dwarf murder + exit XL7 + unwielded Excal XL>=6
  - 'regime_e_excal' : Pkg34 grind + aggressive unwielded Excalibur dipping (XL>=5 even with pick-axe)
"""
from __future__ import annotations

import re
from typing import Any, Optional, Tuple

import numpy as np

from .. import jf_config
from ..glyph import Hunger
from ..item import flatten_items
from ..level import Level
from .features import extract_presoko_features
from .policy import (
    GOAL_ADVANCE_SOKO,
    GOAL_GRIND_D1,
    GOAL_GRIND_D2,
    GOAL_GRIND_D3,
    GOAL_MINES_GEAR,
    GOAL_NAMES,
    HEAD_DWARF,
    HEAD_EXCAL,
    HEAD_GOAL,
    HEAD_PRAY,
    PreSokoMacroNumpyPolicy,
    PreSokoTrajectoryRecorder,
    load_cached_presoko_policy,
)

_KILL_RE = re.compile(r'You (?:kill|destroy) the ([^!.]+)[!.]')
_DWARF_LOSS = {'dwarf': 12, 'dwarf lord': 15, 'dwarf king': 18}
_CHAOTIC_KEYWORDS = (
    'orc', 'goblin', 'kobold', 'imp', 'homunculus', 'quasit', 'tengu',
    'zombie', 'mummy', 'vampire', 'wight', 'wraith', 'lich', 'ghoul',
    'ogre', 'troll', 'ettin', 'giant', 'were', 'gargoyle', 'demon',
    'gremlin', 'leocrotta', 'black unicorn', 'naga', 'elf', 'uruk',
    'bugbear', 'gnoll', 'manes', 'lemure', 'mimic', 'mind flayer',
)

REGIME_MODES = frozenset((
    'teacher',
    'regime_a_clean',
    'regime_b_fast',
    'regime_c_d2safe',
    'regime_d_mines',
    'regime_e_excal',
    'regime_f_xl7kit',
))


class PreSokoMacroRLController:
    """Semi-MDP Option-Level Pre-Sokoban Macro RL owner for one episode."""

    STAGNANT_REVAL_TURNS = 2000
    PRAY_CADENCE_TURNS = 50
    DWARF_CADENCE_TURNS = 200
    MINES_SEARCH_CAP = 750
    MINES_EXPLORE_CAP = 1200

    def __init__(
        self,
        agent: Any,
        *,
        policy: Optional[PreSokoMacroNumpyPolicy] = None,
        mode: str = 'policy',
        deterministic: bool = True,
        temperature: float = 1.0,
        seed: Optional[int] = None,
        recorder: Optional[PreSokoTrajectoryRecorder] = None,
    ) -> None:
        self.agent = agent
        self.policy = policy
        self.mode = mode
        self.deterministic = bool(deterministic)
        self.temperature = float(temperature)
        self.rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        self.recorder = recorder

        # Public message-tracked exact chaotic kill & alignment bookkeeping
        self._msg_idx: int = 0
        self.chaotic_kills: int = 0
        self.exact_align_est: int = 0

        # Progress & Mines option commitment trackers
        self._last_xl: int = 1
        self._last_xl_turn: int = 0
        self.mines_turns: int = 0
        self._last_mines_turn: Optional[int] = None
        self._mines_start_t: Optional[int] = None
        self._mines_entered_t: Optional[int] = None
        self._mines_done: bool = False
        self.dips_tried: int = 0
        self.prayer_count: int = 0
        self._last_counted_lpt: Optional[int] = None

        # Option-level caches (same-turn stable + coherent commitment!)
        self._goal_cache: Optional[Tuple[int, Tuple[int, int, int, int, int, int, int], int]] = None
        self._pray_cache: Optional[Tuple[int, Tuple[int, int, int, int], int]] = None
        self._dwarf_cache: Optional[Tuple[int, int, int, int]] = None
        self._excal_cache: Optional[Tuple[Tuple[int, int], int]] = None

        # Latched once ADVANCE_SOKO is chosen so FIND_SOKOBAN runs cleanly to 4:4
        self.soko_advance_latched: bool = False

    def _kit_flags(self, gl: Any) -> Tuple[int, int, int]:
        items = list(flatten_items(getattr(self.agent.inventory, 'items', None) or ()))
        has_excal = 1 if any('Excalibur' in str(getattr(i, 'text', '')) for i in items) else 0
        has_mith = 1 if any('mithril-coat' in str(getattr(i, 'text', '')).lower() for i in items) else 0
        has_pick = 1 if (gl.dive.carried_digging_tool() is not None) else 0
        return has_excal, has_mith, has_pick

    def _sync_trackers(self) -> None:
        agent = self.agent
        bl = agent.blstats
        t = int(bl.time)
        xl = int(bl.experience_level)
        if xl != self._last_xl:
            self._last_xl = xl
            self._last_xl_turn = t

        lv = agent.current_level()
        if int(getattr(lv, 'dungeon_number', 0)) == Level.GNOMISH_MINES:
            if self._mines_entered_t is None:
                self._mines_entered_t = t
            if self._last_mines_turn is not None and t > self._last_mines_turn:
                self.mines_turns += min(50, t - self._last_mines_turn)
            self._last_mines_turn = t
        else:
            self._last_mines_turn = None

        lpt = getattr(agent, 'last_prayer_turn', None)
        if lpt is not None and lpt != self._last_counted_lpt:
            self._last_counted_lpt = lpt
            self.prayer_count += 1

        hist = getattr(agent, '_message_history', None) or ()
        if self._msg_idx > len(hist):
            self._msg_idx = 0
        if self._msg_idx < len(hist):
            cap = 10 + t // 200
            for msg in hist[self._msg_idx:]:
                if not msg:
                    continue
                for m in _KILL_RE.finditer(msg):
                    name = m.group(1).strip()
                    if name in _DWARF_LOSS:
                        self.exact_align_est -= _DWARF_LOSS[name]
                    elif name != 'it':
                        nl = name.lower()
                        if any(k in nl for k in _CHAOTIC_KEYWORDS):
                            self.chaotic_kills += 1
                            self.exact_align_est = min(cap, self.exact_align_est + 1)
                if 'gets angry!' in msg:
                    self.exact_align_est -= msg.count('gets angry!')
                if 'dip' in msg.lower() and 'fountain' in msg.lower():
                    self.dips_tried += 1
            self._msg_idx = len(hist)

    def _extract_obs(self) -> np.ndarray:
        self._sync_trackers()
        t = int(self.agent.blstats.time)
        return extract_presoko_features(
            self.agent,
            chaotic_kills=self.chaotic_kills,
            exact_align_est=self.exact_align_est,
            turns_since_xl=max(0, t - self._last_xl_turn),
            mines_turns=self.mines_turns,
            dips_tried=self.dips_tried,
            prayer_count=self.prayer_count,
        )

    def _query(self, head_id: int, legal_mask: np.ndarray, regime_action: int) -> int:
        obs = self._extract_obs()
        t = int(self.agent.blstats.time)
        mask = np.asarray(legal_mask, dtype=bool)
        if not mask.any():
            mask = np.ones_like(mask, dtype=bool)
        if not mask[regime_action]:
            regime_action = int(np.argmax(mask))

        if self.mode in REGIME_MODES or self.policy is None:
            act = int(regime_action)
            logp = 0.0
            val = 0.0
        else:
            act, logp, val = self.policy.select_action(
                obs, head_id, mask,
                deterministic=self.deterministic,
                temperature=self.temperature,
                rng=self.rng,
            )

        if self.recorder is not None:
            self.recorder.record(obs, head_id, act, mask, logp, val, t)
        return act

    def _check_mines_option_done(self, gl: Any) -> bool:
        """Termination predicate for an active GOAL_MINES_GEAR commitment."""
        if self._mines_done:
            return True
        bl = self.agent.blstats
        t = int(bl.time)
        ac = int(bl.armor_class)
        xl = int(bl.experience_level)
        pf = bool(getattr(self.agent, 'prayer_failed', False))
        hallu = bool(getattr(getattr(self.agent, 'character', None), 'prop', None) and self.agent.character.prop.hallu)
        _, _, has_pick = self._kit_flags(gl)
        cur = self.agent.current_level()

        if pf or hallu or bl.hunger_state >= Hunger.FAINTING:
            self._mines_done = True
            return True
        if cur.dungeon_number == Level.GNOMISH_MINES and bl.hitpoints < 0.45 * bl.max_hitpoints and not self.agent.is_safe_to_pray(500):
            self._mines_done = True
            return True
        if self._mines_start_t is not None and self._mines_entered_t is None:
            if (t - self._mines_start_t) >= self.MINES_SEARCH_CAP:
                self._mines_done = True
                return True
        if self._mines_entered_t is not None:
            if (self.mines_turns >= self.MINES_EXPLORE_CAP
                    or ac <= -3
                    or (ac <= -2 and has_pick)
                    or xl >= 8):
                self._mines_done = True
                return True
        return False

    def active_mines_target(self, gl: Any) -> Optional[Tuple[int, int]]:
        """Used by GlobalLogic.peaceful_mines_fast_nav() when GOAL_MINES_GEAR is active."""
        if self._goal_cache is None or self.soko_advance_latched:
            return None
        if self._goal_cache[2] != GOAL_MINES_GEAR:
            return None
        if self._check_mines_option_done(gl):
            return None
        return self.goal_to_level(GOAL_MINES_GEAR)

    # ------------------------------------------------------------------
    # Head 0: Semi-MDP Macro Goal / Floor / Exit
    # ------------------------------------------------------------------
    def _regime_goal(self, gl: Any) -> int:
        bl = self.agent.blstats
        xl = int(bl.experience_level)
        ac = int(bl.armor_class)
        t = int(bl.time)
        pf = bool(getattr(self.agent, 'prayer_failed', False))
        has_excal, has_mith, has_pick = self._kit_flags(gl)
        if pf:
            return GOAL_ADVANCE_SOKO

        if self.mode == 'regime_b_fast':
            # Fast progression: D1(XL1-2) -> D2(XL3-4) -> D3(XL5-6), early exit at XL7 (or XL6 w/ Excal & AC<=0)
            if xl >= 7 or (xl == 6 and has_excal and ac <= 0) or t >= 10000:
                return GOAL_ADVANCE_SOKO
            if xl <= 2:
                return GOAL_GRIND_D1
            if xl <= 4:
                return GOAL_GRIND_D2
            return GOAL_GRIND_D3

        if self.mode == 'regime_c_d2safe':
            # D2-safe grind: NEVER camp D3; exit at XL7 if strong (Excal or AC<=0), else XL8
            if xl >= 8 or (xl == 7 and (has_excal or ac <= 0 or t >= 9500)) or t >= 12000:
                return GOAL_ADVANCE_SOKO
            if xl <= 2:
                return GOAL_GRIND_D1
            return GOAL_GRIND_D2

        if self.mode == 'regime_d_mines':
            # Peaceful Dwarven Mines 1-2 gear-up at XL 4-6, then D2 / early exit XL7
            if not self._mines_done and 4 <= xl <= 6 and (ac > -1 or not has_pick) and bl.hitpoints >= 0.72 * bl.max_hitpoints and bl.hunger_state < Hunger.WEAK:
                return GOAL_MINES_GEAR
            if xl >= 7 or (xl == 6 and has_excal and ac <= -1) or t >= 10500:
                return GOAL_ADVANCE_SOKO
            if xl <= 2:
                return GOAL_GRIND_D1
            return GOAL_GRIND_D2

        if self.mode == 'regime_f_xl7kit':
            # RL-discovered kit-conditioned XL 7 exit (Excal + Pick + AC<=-2 + gates_ok),
            # otherwise Pkg34 D1->D3->D2 grind to XL 8 + gates_ok!
            if self._exit_gates_ok(gl):
                if gl.dive.first_level_done() or (xl == 7 and has_excal and has_pick and ac <= -2):
                    return GOAL_ADVANCE_SOKO
            lv = gl._grind_level()
            lv_i = int(lv) if lv is not None else 1
            if lv_i <= 1:
                return GOAL_GRIND_D1
            if lv_i == 2:
                return GOAL_GRIND_D2
            return GOAL_GRIND_D3

        # Default ('teacher' / 'regime_a_clean' / 'regime_e_excal'): Pkg34 grind
        if gl.dive.first_level_done():
            return GOAL_ADVANCE_SOKO
        lv = gl._grind_level()
        lv_i = int(lv) if lv is not None else 1
        if lv_i <= 1:
            return GOAL_GRIND_D1
        if lv_i == 2:
            return GOAL_GRIND_D2
        return GOAL_GRIND_D3

    def _exit_gates_ok(self, gl: Any) -> bool:
        """Pkg34 safety gates before descending from BE_ON_FIRST_LEVEL into D4-D9."""
        dive = gl.dive
        fed = dive.fed_for_dive() if callable(getattr(dive, 'fed_for_dive', None)) else True
        pr = dive.prayer_ready_for_dive() if callable(getattr(dive, 'prayer_ready_for_dive', None)) else True
        hp = dive.hp_ready_for_dive() if callable(getattr(dive, 'hp_ready_for_dive', None)) else True
        return bool(fed and pr and hp)

    def _goal_legal_mask(self, gl: Any) -> np.ndarray:
        bl = self.agent.blstats
        xl = int(bl.experience_level)
        t = int(bl.time)
        pf = bool(getattr(self.agent, 'prayer_failed', False))
        hallu = bool(getattr(getattr(self.agent, 'character', None), 'prop', None) and self.agent.character.prop.hallu)
        gates_ok = self._exit_gates_ok(gl)
        mask = np.array([True, True, True, True, True], dtype=bool)
        if pf or hallu or self._mines_done or xl < 4 or bl.hunger_state >= Hunger.WEAK:
            mask[GOAL_MINES_GEAR] = False
        # Allow ADVANCE_SOKO from XL >= 6 ONLY when Pkg34 fed/prayer/HP gates pass (unless pf or very late turn)
        if not pf and t < 15000:
            if xl < 6 or not gates_ok:
                mask[GOAL_ADVANCE_SOKO] = False
        if pf:
            mask[:] = False
            mask[GOAL_ADVANCE_SOKO] = True
        return mask

    def choose_goal(self, gl: Any) -> int:
        """Semi-MDP goal option commitment during BE_ON_FIRST_LEVEL."""
        if self.soko_advance_latched:
            return GOAL_ADVANCE_SOKO
        self._sync_trackers()
        bl = self.agent.blstats
        t = int(bl.time)
        xl = int(bl.experience_level)
        pf = 1 if getattr(self.agent, 'prayer_failed', False) else 0
        gates_ok = 1 if self._exit_gates_ok(gl) else 0
        ac_strong = 1 if int(bl.armor_class) <= -2 else 0
        has_excal, has_mith, has_pick = self._kit_flags(gl)
        sig = (xl, pf, gates_ok, ac_strong, has_excal, has_mith, has_pick)

        if self._goal_cache is not None:
            t_prev, sig_prev, act_prev = self._goal_cache
            # Strict same-turn caching (zero Cyclic Preempt)
            if t == t_prev:
                return act_prev
            # Active Mines option stays committed until its termination predicate fires!
            if act_prev == GOAL_MINES_GEAR:
                if not self._check_mines_option_done(gl):
                    return GOAL_MINES_GEAR
            else:
                # Re-evaluate ONLY on real state change (XL/PF/gates/Excal/Mithril/Pick) or stagnation!
                if sig == sig_prev and (t - t_prev) < self.STAGNANT_REVAL_TURNS:
                    return act_prev

        mask = self._goal_legal_mask(gl)
        regime_act = self._regime_goal(gl)
        act = self._query(HEAD_GOAL, mask, regime_act)
        if act == GOAL_MINES_GEAR and self._mines_start_t is None:
            self._mines_start_t = t
        self._goal_cache = (t, sig, act)
        if act == GOAL_ADVANCE_SOKO:
            self.soko_advance_latched = True
            gl.dive._grind_exited = True
        self.agent._presoko_last_option = GOAL_NAMES[act]
        self.agent._presoko_last_layer = f'rl_goal:{GOAL_NAMES[act]}'
        return act

    def goal_to_level(self, goal: int) -> Tuple[int, int]:
        if goal == GOAL_GRIND_D1:
            return (Level.DUNGEONS_OF_DOOM, 1)
        if goal == GOAL_GRIND_D2:
            return (Level.DUNGEONS_OF_DOOM, 2)
        if goal == GOAL_GRIND_D3:
            return (Level.DUNGEONS_OF_DOOM, 3)
        if goal == GOAL_MINES_GEAR:
            lv = self.agent.current_level()
            if lv.key() == (Level.GNOMISH_MINES, 2) or (lv.key() == (Level.GNOMISH_MINES, 1) and self.mines_turns >= 400):
                return (Level.GNOMISH_MINES, 2)
            return (Level.GNOMISH_MINES, 1)
        return (Level.SOKOBAN, 4)

    # ------------------------------------------------------------------
    # Head 1: Hunger Prayer (gap in (900, 1400])
    # ------------------------------------------------------------------
    def _regime_pray(self, *, is_fainting: bool, gap: int) -> int:
        calm = self.agent._calm_for_prayer_delay(is_fainting=is_fainting)
        req = 1200 if calm else (900 if is_fainting else 1000)
        return 1 if gap > req else 0

    def hunger_prayer_gap_override(self, *, is_fainting: bool, base_gap: int) -> int:
        agent = self.agent
        if agent.current_level().dungeon_number == Level.SOKOBAN or agent.global_logic.dive.diving:
            return base_gap
        if getattr(agent, 'prayer_failed', False) or getattr(agent, 'last_prayer_turn', None) is None:
            return base_gap
        bl = agent.blstats
        if bl.hunger_state < Hunger.WEAK:
            return base_gap
        t = int(bl.time)
        gap = max(0, t - int(agent.last_prayer_turn))
        if gap <= 900:
            return 900
        if gap > 1400:
            return 1400

        calm = 1 if agent._calm_for_prayer_delay(is_fainting=is_fainting) else 0
        over_1200 = 1 if gap > 1200 else 0
        on_elb = 1 if (getattr(agent.inventory, 'engraving_below_me', '') or '').lower() == 'elbereth' else 0
        sig = (int(bl.hunger_state), calm, over_1200, on_elb)

        def _gap_for_act(a: int) -> int:
            if a == 1:
                return 900 if is_fainting else 1000
            return 1400 if over_1200 else 1200

        if self._pray_cache is not None:
            t_prev, sig_prev, act_prev = self._pray_cache
            if t == t_prev or (sig == sig_prev and (t - t_prev) < self.PRAY_CADENCE_TURNS):
                return _gap_for_act(act_prev)

        mask = np.array([True, True], dtype=bool)
        regime_act = self._regime_pray(is_fainting=is_fainting, gap=gap)
        act = self._query(HEAD_PRAY, mask, regime_act)
        self._pray_cache = (t, sig, act)
        return _gap_for_act(act)

    # ------------------------------------------------------------------
    # Head 2: Peaceful Dwarf Hunt (outside Mines, only when dwarf visible)
    # ------------------------------------------------------------------
    def allow_dwarf_hunt(self, dive: Any, *, witnesses: int = 0) -> bool:
        agent = self.agent
        lv = agent.current_level()
        if lv.dungeon_number in (Level.SOKOBAN, Level.GNOMISH_MINES) or dive.diving:
            return False
        dwarf_glyphs = dive._dwarf_glyphs() if callable(getattr(dive, '_dwarf_glyphs', None)) else None
        if dwarf_glyphs is not None and getattr(agent, 'glyphs', None) is not None:
            from .. import utils
            if not utils.any_in(agent.glyphs, dwarf_glyphs):
                return False
        self._sync_trackers()
        t = int(agent.blstats.time)
        dw = int(getattr(dive, '_dwarves_killed', 0))
        wb = min(int(witnesses), 3)
        if self._dwarf_cache is not None:
            t_prev, dw_prev, wb_prev, act_prev = self._dwarf_cache
            if t == t_prev or (dw == dw_prev and wb == wb_prev and (t - t_prev) < self.DWARF_CADENCE_TURNS):
                return bool(act_prev == 1)

        if self.mode == 'regime_d_mines':
            regime_act = 0  # Strictly zero peaceful dwarf murder in Mines gear-up regime!
        else:
            regime_act = 1 if (self.exact_align_est - 13 * (1 + witnesses) >= 2 and int(agent.blstats.experience_level) >= 6) else 0
        mask = np.array([True, True], dtype=bool)
        if getattr(agent, 'prayer_failed', False) or (witnesses >= 2 and self.exact_align_est - 13 * (1 + witnesses) < 0):
            mask[1] = False
        act = self._query(HEAD_DWARF, mask, regime_act)
        self._dwarf_cache = (t, dw, wb, act)
        return bool(act == 1)

    # ------------------------------------------------------------------
    # Head 3: Excalibur Fountain Dipping (clean per-(xl_bucket, has_pick) cache!)
    # ------------------------------------------------------------------
    def allow_excal_dip(self, gl: Any) -> bool:
        agent = self.agent
        bl = agent.blstats
        if agent.current_level().dungeon_number == Level.SOKOBAN:
            return False
        xl = int(bl.experience_level)
        min_dip_xl = 5 if self.mode == 'regime_e_excal' else (6 if self.mode in ('regime_b_fast', 'regime_c_d2safe', 'regime_d_mines') else 7)
        if xl < min_dip_xl or bl.hunger_state >= Hunger.WEAK or bl.hitpoints < 0.70 * bl.max_hitpoints:
            return False
        # Early XL 5-6 fountain dipping requires safe HP, not Hungry, and no nearby hostiles
        # (prevents D1-2 water moccasin / water demon ambushes while unwielded!)
        if xl < 7:
            if bl.hunger_state >= Hunger.HUNGRY or bl.hitpoints < 0.85 * bl.max_hitpoints:
                return False
            if callable(getattr(agent, 'hostile_near', None)) and agent.hostile_near(4):
                return False
        if jf_config.DEMON_NO_REDIP and bl.time <= gl.dive._demon_vigil_until:
            return False
        if agent.hands_welded():
            return False
        if not gl._excalibur_swords():
            return False
        if getattr(gl, '_doorstep_excal_active', False) and xl >= 7:
            return True

        self._sync_trackers()
        has_pick = 1 if gl.dive.digging_tool() is not None else 0
        sig = (min(xl, 8), has_pick)
        if self._excal_cache is not None and self._excal_cache[0] == sig:
            return bool(self._excal_cache[1] == 1)

        if self.mode == 'regime_e_excal':
            regime_act = 1  # Aggressive unwielded Excalibur from XL >= 5 even with pick-axe!
        elif self.mode == 'regime_f_xl7kit':
            regime_act = 1 if xl >= 7 else 0  # Safe XL >= 7 unwielded Excalibur even with pick-axe (zero XL5-6 water-demon deaths!)
        elif self.mode in ('regime_b_fast', 'regime_c_d2safe', 'regime_d_mines'):
            regime_act = 1 if xl >= 6 else 0  # Unwielded Excalibur from XL >= 6 even with pick-axe!
        else:
            regime_act = 1 if (xl >= 7 and has_pick == 0) else 0
        mask = np.array([True, True], dtype=bool)
        act = self._query(HEAD_EXCAL, mask, regime_act)
        self._excal_cache = (sig, act)
        return bool(act == 1)


def get_presoko_rl_controller(agent: Any) -> Optional[PreSokoMacroRLController]:
    """Lazily instantiate and attach PreSokoMacroRLController to `agent` when enabled."""
    if not jf_config.PRESOKO_MACRO_RL_V1:
        return None
    ctrl = getattr(agent, '_presoko_rl_ctrl', None)
    if ctrl is not None:
        return ctrl
    mode = str(getattr(jf_config, 'PRESOKO_MACRO_RL_MODE', 'policy') or 'policy')
    wpath = str(getattr(jf_config, 'PRESOKO_MACRO_RL_WEIGHTS_PATH', '') or '')
    policy = load_cached_presoko_policy(wpath) if (mode not in REGIME_MODES and wpath) else None
    det = bool(getattr(jf_config, 'PRESOKO_MACRO_RL_DETERMINISTIC', True))
    temp = float(getattr(jf_config, 'PRESOKO_MACRO_RL_TEMPERATURE', 1.0))
    recorder = getattr(agent, '_presoko_rl_recorder', None)
    seed = getattr(agent, '_presoko_rl_rng_seed', None)
    ctrl = PreSokoMacroRLController(
        agent,
        policy=policy,
        mode=mode,
        deterministic=det,
        temperature=temp,
        seed=seed,
        recorder=recorder,
    )
    agent._presoko_rl_ctrl = ctrl
    return ctrl
