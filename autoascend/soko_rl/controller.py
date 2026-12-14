"""Unified Sokoban 4:1 RL Combat Controller, Sidecar Hydration, Reward Tracker, and BC Observer.

Provides:
  - extract_agent_meta(agent) / hydrate_agent_meta(agent, meta):
      Zero-skew ~1 KB sidecar state saved inside ckpt_4_1_s*.npz and restored on replay.
  - Soko41RewardTracker:
      Terminal-dominated, zero-exploit reward function for PPO training.
  - Soko41RLController:
      Single unified Strategy owning 100% of 4:1 combat + active 4:1 <-> 4:2 retreat turns
      (preserving only hard life-support above it).
  - Soko41BCCollector:
      Zero-perturbation observer logging Pkg34 4:1 combat transitions mapped onto actions 0..25.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A

from ..glyph import G, Hunger
from ..level import Level
from ..strategy import Strategy
from .actions import (
    ACT_ELBERETH,
    ACT_MOVE_BASE,
    ACT_PRAY,
    ACT_QUAFF_BUFF,
    ACT_QUAFF_HEAL,
    ACT_SCARE,
    ACT_STAIRS,
    ACT_THROW_RANGED,
    ACT_UNIHORN,
    ACT_WAIT,
    ACT_YIELD_PUZZLE,
    ACT_ZAP_BASE,
    ACT_ZAP_CONTROL,
    DIRS_8,
    NUM_ACTIONS,
    _BUFF_POTION_PRIORITY,
    _CONTROL_WAND_PRIORITY,
    _DAMAGE_WAND_PRIORITY,
    _HEAL_POTION_PRIORITY,
    _next_step_toward_stairs,
    compute_action_mask,
    execute_action,
)
from .features import (
    GRID_CHANNELS,
    GRID_SIZE,
    SCHEMA_SHA256,
    VEC_DIM,
    compute_bfs_to_stairs,
    extract_features,
    find_target_stairs,
)
from .numpy_policy import (
    HIDDEN_DIM,
    NumpySoko41Policy,
    load_soko41_policy_npz,
)

# Passive / sessile monsters that do not pursue across the zoo room
_PASSIVE_ONLY_MONS = frozenset({
    'floating eye', 'gas spore',
    'blue jelly', 'spotted jelly', 'ochre jelly', 'acid blob',
    'brown mold', 'yellow mold', 'green mold', 'red mold',
    'violet fungus', 'shrieker', 'yellow light', 'black light',
})

_KILL_PHRASES = ('You kill ', 'You destroy ', ' is killed', ' dies')

# Map NLE compass action ints -> DIRS_8 index (0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW)
_COMPASS_TO_DIR_IDX: Dict[int, int] = {
    int(A.CompassDirection.N): 0,
    int(A.CompassDirection.NE): 1,
    int(A.CompassDirection.E): 2,
    int(A.CompassDirection.SE): 3,
    int(A.CompassDirection.S): 4,
    int(A.CompassDirection.SW): 5,
    int(A.CompassDirection.W): 6,
    int(A.CompassDirection.NW): 7,
}

# Zero-turn UI/inspection actions ignored by BC observer
_ZERO_TURN_CMDS = frozenset({
    int(A.Command.ESC),
    int(A.Command.WHATIS),
    int(A.Command.LOOK),
    int(A.Command.AUTOPICKUP),
    int(A.Command.INVENTORY),
    int(A.Command.ATTRIBUTES),
    int(A.Command.EXTCMD),
    int(A.MiscAction.MORE),
    ord('0'), ord('1'), ord('2'), ord('3'), ord('4'),
    ord('5'), ord('6'), ord('7'), ord('8'), ord('9'),
    ord(' '), ord('\r'), ord('\n'),
})


# ==============================================================================
# 1. Zero-Skew Checkpoint Sidecar Hydration
# ==============================================================================

def extract_agent_meta(agent) -> Dict[str, Any]:
    """Extract compact (~1 KB) public stateful memory needed for zero-skew 4:1 replay."""
    gl = getattr(agent, 'global_logic', None)
    ch = getattr(agent, 'character', None)
    inv = getattr(agent, 'inventory', None)
    dive = getattr(gl, 'dive', None) if gl is not None else None

    # Locate 4:2 upstair coordinate if already visited
    upstair_42 = getattr(agent, '_soko41_rl_42_upstair_yx', None)
    if upstair_42 is None:
        lv42 = getattr(agent, 'levels', {}).get((Level.SOKOBAN, 2))
        if lv42 is not None:
            ys, xs = np.where(np.isin(lv42.objects, list(G.STAIR_UP)))
            if len(ys) > 0:
                upstair_42 = [int(ys[0]), int(xs[0])]
    elif upstair_42 is not None:
        upstair_42 = [int(upstair_42[0]), int(upstair_42[1])]

    # Serialize known-empty wands (both exact wand_key entries and letters)
    empty_wands_raw = []
    known_empty_letters = []
    if inv is not None:
        for entry in sorted(getattr(inv, 'empty_wands', set()), key=str):
            if isinstance(entry, tuple) and len(entry) == 2:
                empty_wands_raw.append([str(entry[0]), str(entry[1])])
                if entry[0]:
                    known_empty_letters.append(str(entry[0]))
            else:
                empty_wands_raw.append(str(entry))

    # Serialize observed passive intrinsics
    passive_intr = {}
    if ch is not None:
        raw_pi = getattr(ch, 'observed_passive_intrinsics', None)
        if isinstance(raw_pi, dict):
            passive_intr = {str(k): bool(v) for k, v in raw_pi.items()}

    # Milestone timing
    ms_val = int(gl.milestone) if gl is not None and getattr(gl, 'milestone', None) is not None else None
    ms_since = {}
    if gl is not None:
        for k, v in getattr(gl, '_milestone_since', {}).items():
            try:
                ms_since[str(int(k))] = int(v)
            except Exception:
                pass

    cursed_horns = []
    for ref in getattr(agent, '_cursed_horn_refs', set()):
        try:
            cursed_horns.append(str(ref))
        except Exception:
            pass

    # Serialize ItemManager public ID narrowings (price-ID, engrave-tests, allowed names)
    im = getattr(inv, 'item_manager', None) if inv is not None else None
    im_price_range = {}
    im_wand_types = {}
    im_allowed_names = {}
    im_engraved = []
    im_not_bot = []
    if im is not None:
        for g_k, (lo, hi) in getattr(im, '_glyph_to_price_range', {}).items():
            im_price_range[str(int(g_k))] = [float(lo), float(hi)]
        for g_k, objs in getattr(im, '_glyph_to_possible_wand_types', {}).items():
            im_wand_types[str(int(g_k))] = sorted(str(getattr(o, 'name', '')) for o in objs if getattr(o, 'name', ''))
        for g_k, nms in getattr(im, '_glyph_to_allowed_names', {}).items():
            im_allowed_names[str(int(g_k))] = sorted(str(x) for x in nms)
        im_engraved = sorted(int(g_k) for g_k in getattr(im, '_already_engraved_glyphs', set()))
        im_not_bot = sorted(int(g_k) for g_k in getattr(im, '_is_not_bag_of_tricks', set()))

    # Serialize agent.rng state for deterministic replay parity
    rng_state_ser = None
    rng_obj = getattr(agent, 'rng', None)
    if rng_obj is not None and callable(getattr(rng_obj, 'get_state', None)):
        st = rng_obj.get_state()
        rng_state_ser = [str(st[0]), [int(x) for x in st[1]], int(st[2]), int(st[3]), float(st[4])]

    meta: Dict[str, Any] = {
        'schema_version': 1,
        'last_prayer_turn': int(agent.last_prayer_turn) if agent.last_prayer_turn is not None else None,
        'prayer_failed': bool(getattr(agent, 'prayer_failed', False)),
        'prayer_hold_until': int(getattr(agent, 'prayer_hold_until', -1)),
        'luck_penalty_until': int(getattr(agent, '_luck_penalty_until', -1)),
        'public_divine_anger': bool(getattr(agent, '_public_divine_anger', False)),
        'prayer_timeout_zero_turn': (
            int(agent._prayer_timeout_zero_turn)
            if getattr(agent, '_prayer_timeout_zero_turn', None) is not None else None
        ),
        'last_prayer_left_hungry_turn': (
            int(agent._last_prayer_left_hungry_turn)
            if getattr(agent, '_last_prayer_left_hungry_turn', None) is not None else None
        ),
        'observed_passive_intrinsics': passive_intr,
        'telepathic': bool(getattr(ch, 'telepathic', False)) if ch is not None else False,
        'teleportitis': bool(getattr(ch, 'teleportitis', False)) if ch is not None else False,
        'teleport_control': bool(getattr(ch, 'teleport_control', False)) if ch is not None else False,
        'empty_wands': empty_wands_raw,
        'known_empty_inv_letters': sorted(set(known_empty_letters)),
        'scare_labels': sorted(str(x) for x in getattr(inv, 'scare_labels', set())) if inv is not None else [],
        'cursed_horn_refs': sorted(set(cursed_horns)),
        'milestone': ms_val,
        'milestone_since': ms_since,
        'dive_diving': bool(getattr(dive, 'diving', False)) if dive is not None else False,
        'soko_42_upstair_yx': upstair_42,
        'soko_last_push_t': (
            int(gl._soko_last_push_t)
            if gl is not None and getattr(gl, '_soko_last_push_t', None) is not None else None
        ),
        'got_artifact': bool(getattr(agent, '_got_artifact', False)),
        'zoo_prep_done': bool(getattr(agent, '_zoo_prep_done', False)),
        'oracle_level': [int(x) for x in gl.oracle_level] if (gl is not None and gl.oracle_level is not None) else None,
        'minetown_level': [int(x) for x in gl.minetown_level] if (gl is not None and gl.minetown_level is not None) else None,
        'soko_entered_t': (
            int(gl._soko_entered_t)
            if gl is not None and getattr(gl, '_soko_entered_t', None) is not None else None
        ),
        'faint_measure': (
            [int(agent._faint_measure[0]), float(agent._faint_measure[1])]
            if getattr(agent, '_faint_measure', None) is not None else None
        ),
        'weak_since': int(agent._weak_since) if getattr(agent, '_weak_since', None) is not None else None,
        'fainting_since': int(agent._fainting_since) if getattr(agent, '_fainting_since', None) is not None else None,
        'im_price_range': im_price_range,
        'im_wand_types': im_wand_types,
        'im_allowed_names': im_allowed_names,
        'im_engraved': im_engraved,
        'im_not_bot': im_not_bot,
        'rng_state': rng_state_ser,
    }
    return meta


def hydrate_agent_meta(agent, meta: Optional[Dict[str, Any]]) -> None:
    """Restore saved sidecar metadata onto a resumed Agent before agent.main()."""
    from ..global_logic import Milestone

    if meta is None:
        # Even without explicit sidecar (legacy ckpt), default milestone to SOLVE_SOKOBAN when resuming in Sokoban
        gl = getattr(agent, 'global_logic', None)
        if gl is not None:
            gl.milestone = Milestone.SOLVE_SOKOBAN
        return

    if isinstance(meta, (str, bytes)):
        meta = json.loads(meta)
    elif isinstance(meta, np.ndarray):
        meta = json.loads(str(meta.item()))

    if meta.get('last_prayer_turn') is not None:
        agent.last_prayer_turn = int(meta['last_prayer_turn'])
    else:
        agent.last_prayer_turn = None
    agent.prayer_failed = bool(meta.get('prayer_failed', False))
    agent.prayer_hold_until = int(meta.get('prayer_hold_until', -1))
    if meta.get('luck_penalty_until', -1) is not None and int(meta.get('luck_penalty_until', -1)) >= 0:
        agent._luck_penalty_until = int(meta['luck_penalty_until'])
    if meta.get('public_divine_anger'):
        agent._public_divine_anger = True
    if meta.get('prayer_timeout_zero_turn') is not None:
        agent._prayer_timeout_zero_turn = int(meta['prayer_timeout_zero_turn'])
    if meta.get('last_prayer_left_hungry_turn') is not None:
        agent._last_prayer_left_hungry_turn = int(meta['last_prayer_left_hungry_turn'])
    if meta.get('got_artifact'):
        agent._got_artifact = True
    if meta.get('zoo_prep_done'):
        agent._zoo_prep_done = True

    ch = getattr(agent, 'character', None)
    if ch is not None:
        pi = meta.get('observed_passive_intrinsics')
        if isinstance(pi, dict):
            ch.observed_passive_intrinsics = {str(k): bool(v) for k, v in pi.items()}
        ch.telepathic = bool(meta.get('telepathic', False))
        ch.teleportitis = bool(meta.get('teleportitis', False))
        ch.teleport_control = bool(meta.get('teleport_control', False))

    inv = getattr(agent, 'inventory', None)
    if inv is not None:
        ew = set()
        for entry in meta.get('empty_wands', ()):
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                ew.add((str(entry[0]), str(entry[1])))
            else:
                ew.add(str(entry))
        inv.empty_wands = ew
        inv.scare_labels = set(str(x) for x in meta.get('scare_labels', ()))
        # Keep letter fallback if text shifted slightly
        letters = meta.get('known_empty_inv_letters') or []
        if letters:
            agent._hydrated_empty_wand_letters = set(str(c) for c in letters)

        # Hydrate ItemManager public ID narrowings
        im = getattr(inv, 'item_manager', None)
        if im is not None:
            from .. import objects as O
            for g_s, lh in (meta.get('im_price_range') or {}).items():
                im._glyph_to_price_range[int(g_s)] = (float(lh[0]), float(lh[1]))
            for g_s, wnames in (meta.get('im_wand_types') or {}).items():
                objs_set = set()
                for wn in wnames:
                    try:
                        objs_set.add(O.from_name(wn, nh.WAND_CLASS))
                    except Exception:
                        pass
                if objs_set:
                    im._glyph_to_possible_wand_types[int(g_s)] = objs_set
            for g_s, nms in (meta.get('im_allowed_names') or {}).items():
                im._glyph_to_allowed_names[int(g_s)] = set(str(x) for x in nms)
            im._already_engraved_glyphs = set(int(g) for g in (meta.get('im_engraved') or ()))
            im._is_not_bag_of_tricks = set(int(g) for g in (meta.get('im_not_bot') or ()))

    # Hydrate agent.rng state if present
    rng_ser = meta.get('rng_state')
    if rng_ser is not None and getattr(agent, 'rng', None) is not None:
        try:
            agent.rng.set_state((
                str(rng_ser[0]),
                np.asarray(rng_ser[1], dtype=np.uint32),
                int(rng_ser[2]),
                int(rng_ser[3]),
                float(rng_ser[4]),
            ))
        except Exception:
            pass

    if meta.get('cursed_horn_refs'):
        agent._cursed_horn_refs = set(str(x) for x in meta['cursed_horn_refs'])

    gl = getattr(agent, 'global_logic', None)
    if gl is not None:
        ms_raw = meta.get('milestone')
        if ms_raw is not None:
            try:
                gl.milestone = Milestone(int(ms_raw))
            except Exception:
                gl.milestone = Milestone.SOLVE_SOKOBAN
        else:
            gl.milestone = Milestone.SOLVE_SOKOBAN

        ms_since = meta.get('milestone_since') or {}
        for k_s, v_t in ms_since.items():
            try:
                gl._milestone_since[Milestone(int(k_s))] = int(v_t)
            except Exception:
                pass
        if meta.get('soko_last_push_t') is not None:
            gl._soko_last_push_t = int(meta['soko_last_push_t'])
        if meta.get('oracle_level') is not None:
            gl.oracle_level = tuple(int(x) for x in meta['oracle_level'])
        if meta.get('minetown_level') is not None:
            gl.minetown_level = tuple(int(x) for x in meta['minetown_level'])
        if meta.get('soko_entered_t') is not None:
            gl._soko_entered_t = int(meta['soko_entered_t'])
        dive = getattr(gl, 'dive', None)
        if dive is not None:
            dive.diving = bool(meta.get('dive_diving', False))

    if meta.get('faint_measure') is not None:
        fm = meta['faint_measure']
        agent._faint_measure = (int(fm[0]), float(fm[1]))
    if meta.get('weak_since') is not None:
        agent._weak_since = int(meta['weak_since'])
    if meta.get('fainting_since') is not None:
        agent._fainting_since = int(meta['fainting_since'])

    up42 = meta.get('soko_42_upstair_yx')
    if up42 is not None and len(up42) == 2:
        agent._soko41_rl_42_upstair_yx = (int(up42[0]), int(up42[1]))


# ==============================================================================
# 2. Reward Tracker (Terminal-Dominated, Zero-Exploit)
# ==============================================================================

class Soko41RewardTracker:
    """Computes blueprint Section 3.6 rewards:
      - Terminal: +1.00 finish_sokoban, -1.00 death, -0.60 SOKO DROP / timeout
      - Kills on 4:1: +0.025 each, strictly capped at +0.30/episode (12 kills)
      - Potential HP shaping: gamma * Phi(s') - Phi(s), Phi = 0.15 * hp/max_hp
      - Step cost: -0.001 on 4:1, -0.003 on 4:2 when HP >= 85% (else -0.001)
    """

    def __init__(self, gamma: float = 0.99, drop_penalty: float = 0.10) -> None:
        self.gamma = float(gamma)
        self.drop_penalty = float(drop_penalty)
        self.reset()

    def reset(self) -> None:
        self.prev_phi: Optional[float] = None
        self.prev_hp: Optional[float] = None
        self.prev_lkey: Optional[Tuple[int, int]] = None
        self.last_msg_idx: int = 0
        self.kills_41: int = 0
        self.kill_reward_cum: float = 0.0
        self.recent_dmg_taken: float = 0.0
        self.rl_turns_ep: int = 0
        self.turns_on_42: int = 0

    @staticmethod
    def _hp_potential(hp: float, max_hp: float) -> float:
        return 0.05 * float(np.clip(hp / max(1.0, max_hp), 0.0, 1.0))

    def _count_new_kills(self, agent, lkey: Tuple[int, int]) -> int:
        hist = getattr(agent, '_message_history', None) or []
        if self.last_msg_idx > len(hist):
            self.last_msg_idx = 0
        new_msgs = hist[self.last_msg_idx:]
        self.last_msg_idx = len(hist)
        if lkey != (Level.SOKOBAN, 1):
            return 0
        k = 0
        for m in new_msgs:
            for p in _KILL_PHRASES:
                if p in m:
                    k += 1
                    break
        return k

    def on_step_start(self, agent) -> float:
        """Called at the start of a new RL step; returns step reward for the PREVIOUS RL action."""
        bl = agent.blstats
        lkey = agent.current_level().key()
        hp = max(0.0, float(bl.hitpoints))
        max_hp = max(1.0, float(bl.max_hitpoints))
        phi = self._hp_potential(hp, max_hp)

        new_kills = self._count_new_kills(agent, lkey)
        self.kills_41 += new_kills

        if self.prev_phi is None:
            self.prev_phi = phi
            self.prev_hp = hp
            self.prev_lkey = lkey
            self.recent_dmg_taken = 0.0
            return 0.0

        # Damage taken since previous decision
        self.recent_dmg_taken = max(0.0, float(self.prev_hp) - hp)

        # Potential-based HP shaping (zero time-discount penalty when gamma=1.0 -> never punishes Elbereth healing!)
        r = self.gamma * phi - self.prev_phi

        # Small capped 4:1 kill shaping (+0.004/kill, max +0.04/episode)
        if new_kills > 0 and self.kill_reward_cum < 0.04:
            add = min(0.04 - self.kill_reward_cum, 0.004 * new_kills)
            self.kill_reward_cum += add
            r += add

        # Zero step penalty on 4:1 (so patient Elbereth healing is NEVER penalized vs reckless rushing!);
        # small anti-camp penalty strictly on 4:2 when already healthy (HP >= 85%).
        prev_lk = self.prev_lkey or lkey
        if prev_lk == (Level.SOKOBAN, 2) and (hp / max_hp) >= 0.85:
            r -= 0.0005

        self.prev_phi = phi
        self.prev_hp = hp
        self.prev_lkey = lkey
        return float(r)

    def on_episode_end(
        self,
        *,
        finish_sokoban: bool,
        died: bool,
        dropped_or_timeout: bool,
        final_hp: float = 0.0,
        final_max_hp: float = 1.0,
    ) -> float:
        """Compute exact undiscounted P(win)-aligned terminal reward.

        With gamma=1.0 and step_cost(4:1)=0.0:
          - Win = +1.00 (regardless of patient Elbereth healing turns!)
          - Death = 0.00 (no discount-delay incentive to stall!)
          - Drop/timeout = -0.05 (strictly worse than trying to win!)
        """
        r = 0.0
        if self.prev_phi is not None:
            phi_end = self._hp_potential(final_hp, final_max_hp) if finish_sokoban else 0.0
            r += (self.gamma * phi_end if finish_sokoban else 0.0) - self.prev_phi
        if finish_sokoban:
            r += 1.00
        elif dropped_or_timeout:
            r -= self.drop_penalty
        return float(r)


# ==============================================================================
# 3. Shared Combat Activation Predicate (Controller & BC Observer 1-to-1)
# ==============================================================================

def is_hard_life_support_active(agent) -> bool:
    """True when one of the 4 hard life-support guards above RL owns the turn."""
    # 1. Engulfed
    if bool(np.isin(agent.glyphs, list(G.SWALLOW)).any()):
        return True
    # 2. Bear trap
    here_key = (*agent.current_level().key(), int(agent.blstats.y), int(agent.blstats.x))
    if getattr(agent, '_beartrap_at', None) == here_key:
        return True
    # 3. Petrification / sliming / terminal illness emergency
    cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION])
    if cond & (nh.BL_MASK_STONE | nh.BL_MASK_SLIME):
        return True
    # 4. Fainting / Starving with carried food (sustenance_sequence)
    if int(getattr(agent.blstats, 'hunger_state', 1)) >= Hunger.FAINTING:
        try:
            if agent.inventory.items.total_nutrition() > 0:
                return True
        except Exception:
            pass
    return False


def should_rl_control(agent, state: Optional[Dict[str, Any]] = None) -> bool:
    """Exact 4:1 combat + active 4:1 <-> 4:2 retreat trigger predicate.

    Guaranteed 0.00% Pre-Sokoban and 4:4..4:2 churn: returns False on every floor
    except (4, 1) and active (4, 2) retreat.
    """
    level = agent.current_level()
    lkey = level.key()

    if lkey == (Level.SOKOBAN, 1):
        # Returned to 4:1 cleanly -> clear retreat flag
        if getattr(agent, '_soko41_rl_retreated', False):
            agent._soko41_rl_retreated = False
    elif lkey == (Level.SOKOBAN, 2):
        return bool(getattr(agent, '_soko41_rl_retreated', False))
    else:
        return False

    from .. import jf_config as _jfc
    # Yield on specialized 4:1 domain hazards where Pkg34 has exact physical solvers
    if getattr(_jfc, 'SOKO41_RL_HAZARD_YIELD', True):
        gl = getattr(agent, 'global_logic', None)
        dive = getattr(gl, 'dive', None) if gl is not None else None
        try:
            if gl is not None and callable(getattr(gl, '_soko_41_hole_rescue_should_act', None)) and gl._soko_41_hole_rescue_should_act():
                return False
        except Exception:
            pass
        try:
            if dive is not None and callable(getattr(dive, 'pyrolisk_gaze_exposed', None)) and dive.pyrolisk_gaze_exposed():
                return False
        except Exception:
            pass
        try:
            if dive is not None and callable(getattr(dive, 'shot_recently', None)) and dive.shot_recently():
                return False
        except Exception:
            pass

    bl = agent.blstats
    now = int(bl.time)
    hy, hx = int(bl.y), int(bl.x)
    hp = int(bl.hitpoints)
    max_hp = max(1, int(bl.max_hitpoints))

    # Anti-stall & voluntary puzzle yield checks
    yield_until = int(state.get('stall_yield_until', -1)) if state is not None else -1
    force_yield_until = int(state.get('force_yield_until', -1)) if state is not None else -1
    puzzle_yield_until = int(state.get('puzzle_yield_until', -1)) if state is not None else -1

    vis_mons = agent.get_visible_monsters()
    pmask = agent.monster_tracker.peaceful_monster_mask
    sleep_mask = getattr(agent.monster_tracker, 'sleeping_mask', None)
    glyphs = agent.glyphs
    try:
        solved_41 = bool(getattr(agent, '_soko_top_solved', lambda: False)())
    except Exception:
        solved_41 = False
    bfs_cap = 8 if solved_41 else 6
    los_bfs_cap = 12 if solved_41 else 10
    los_cheb_cap = 8 if solved_41 else 7

    has_active_hostile = False
    has_mobile_close = False
    n_close_mobile = 0
    for m in vis_mons:
        bfs_d = int(m[0])
        my, mx = int(m[1]), int(m[2])
        if bfs_d < 0 or pmask[my, mx] or glyphs[my, mx] in G.PETS:
            continue
        mname = getattr(m[3], 'mname', '') or ''
        d_cheb = max(abs(my - hy), abs(mx - hx))
        is_passive = mname in _PASSIVE_ONLY_MONS
        if not is_passive:
            if not solved_41 and bfs_d > 3 and sleep_mask is not None and bool(sleep_mask[my, mx]):
                continue
            if bfs_d <= 1 and d_cheb <= 1:
                has_mobile_close = True
            if bfs_d <= 2 and d_cheb <= 2:
                n_close_mobile += 1
            if bfs_d <= bfs_cap:
                has_active_hostile = True
            elif bfs_d <= los_bfs_cap and d_cheb <= los_cheb_cap and (my == hy or mx == hx or abs(my - hy) == abs(mx - hx)):
                has_active_hostile = True
        else:
            if bfs_d <= 2 and d_cheb <= 2:
                has_active_hostile = True

    # Check strictly adjacent (d_cheb == 1) reachable invisible monster glyph `I`
    # (never d_cheb == 2, which triggers through 1-tile walls/boulders and stale floor `I` markers!)
    if not has_active_hostile:
        H, W = glyphs.shape
        walkable = level.walkable
        objs = level.objects
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                yy, xx = hy + dy, hx + dx
                if not (0 <= yy < H and 0 <= xx < W):
                    continue
                if glyphs[yy, xx] == nh.GLYPH_INVISIBLE and walkable[yy, xx] and objs[yy, xx] not in G.BOULDER:
                    if dy != 0 and dx != 0:
                        b1 = (not walkable[hy + dy, hx]) or (objs[hy + dy, hx] in G.BOULDER)
                        b2 = (not walkable[hy, hx + dx]) or (objs[hy, hx + dx] in G.BOULDER)
                        if b1 and b2:
                            continue
                    has_active_hostile = True
                    break
            if has_active_hostile:
                break

    if now < puzzle_yield_until and not has_mobile_close:
        return False

    if has_active_hostile:
        if state is not None:
            state['last_hostile_turn'] = now
        if now < force_yield_until and (hp * 100 >= max_hp * 45 or not has_mobile_close):
            return False
        if now < yield_until and not has_mobile_close:
            return False
        if getattr(_jfc, 'SOKO41_RL_CRISIS_GATE_V1', False):
            hp_cut = int(getattr(_jfc, 'SOKO41_RL_CRISIS_HP_PCT', 45))
            latch_until = int(state.get('crisis_latch_until', -1)) if state is not None else -1
            if hp_cut <= 30:
                # Tight zero-churn near-death / pack-surrounded rescue gate (leaves ~80% of healthy 4:1 untouched)
                in_crisis = (
                    (hp * 100 <= max_hp * hp_cut and has_mobile_close)
                    or (n_close_mobile >= 3 and hp * 100 <= max_hp * 40)
                )
                latch_len = 10
            else:
                in_crisis = (
                    hp * 100 <= max_hp * hp_cut
                    or (n_close_mobile >= 3 and hp * 100 <= max_hp * 70)
                )
                if not in_crisis:
                    try:
                        if callable(getattr(agent, 'losing_fight', None)) and agent.losing_fight():
                            in_crisis = True
                    except Exception:
                        pass
                latch_len = 20
            if in_crisis:
                if state is not None:
                    state['crisis_latch_until'] = now + latch_len
                return True
            if now < latch_until and (hp * 100 < max_hp * 65 or has_mobile_close):
                return True
            return False
        return True

    # Recent combat recovery: stay in control on 4:1 while HP < 55% within 10 turns of seeing hostiles
    if now < yield_until or now < force_yield_until or now < puzzle_yield_until:
        return False
    if getattr(_jfc, 'SOKO41_RL_CRISIS_GATE_V1', False):
        latch_until = int(state.get('crisis_latch_until', -1)) if state is not None else -1
        if now >= latch_until:
            return False
    last_ht = int(state.get('last_hostile_turn', -1000)) if state is not None else -1000
    if hp * 100 < max_hp * 55 and 0 <= now - last_ht <= 10:
        return True

    return False


# ==============================================================================
# 4. Unified Soko41RLController
# ==============================================================================

class Soko41RLController:
    """Single unified RL combat controller for Sokoban 4:1 + 4:1 <-> 4:2 retreat."""

    def __init__(
        self,
        agent,
        *,
        policy: Optional[NumpySoko41Policy] = None,
        weights_path: Optional[str] = None,
        deterministic: bool = True,
        record_rollout: bool = False,
        rng: Optional[np.random.Generator] = None,
        temperature: float = 1.0,
        gamma: float = 0.99,
        drop_penalty: float = 0.10,
        max_rl_steps_ep: int = 2500,
        entry_router=None,
        aux_policy=None,
        router_threshold: Optional[float] = None,
    ) -> None:
        self.agent = agent
        self.deterministic = bool(deterministic)
        self.record_rollout = bool(record_rollout)
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.temperature = float(temperature)
        self.max_rl_steps_ep = int(max_rl_steps_ep)

        def _resolve_one(raw_p: str) -> Path:
            p = Path(raw_p.strip())
            if not p.is_absolute():
                p = Path(__file__).resolve().parent / p
            return p

        def _load_policy_str(raw_spec: str):
            allow_v2 = (os.environ.get('SOKO41_RL_ALLOW_LEGACY_V2') == '1')
            parts = [s.strip() for s in str(raw_spec).split(',') if s.strip()]
            if len(parts) > 1:
                from .numpy_policy import EnsembleNumpySoko41Policy
                return EnsembleNumpySoko41Policy(
                    tuple(load_soko41_policy_npz(_resolve_one(s), allow_legacy_v2=allow_v2) for s in parts)
                )
            path_obj = _resolve_one(parts[0])
            return load_soko41_policy_npz(path_obj, allow_legacy_v2=allow_v2)

        from .. import jf_config as _jfc
        if policy is not None:
            self.policy = policy
        elif weights_path:
            self.policy = _load_policy_str(str(weights_path))
        else:
            wp = getattr(_jfc, 'SOKO41_RL_WEIGHTS_PATH', '')
            if wp:
                self.policy = _load_policy_str(str(wp))
            else:
                self.policy = None

        # Optional episode-level 4:1 entry router (Pkg34 vs RL, evaluated strictly once)
        self.entry_router = entry_router
        self.aux_policy = aux_policy
        self._router_threshold = router_threshold
        if self.entry_router is None and getattr(_jfc, 'SOKO41_RL_ENTRY_ROUTER_V1', False):
            rp = getattr(_jfc, 'SOKO41_RL_ROUTER_PATH', '')
            if rp:
                from .entry_router import Soko41EntryRouter
                self.entry_router = Soko41EntryRouter.from_npz(_resolve_one(str(rp)))
                if self._router_threshold is None:
                    thr_ov = getattr(_jfc, 'SOKO41_RL_ROUTER_THRESHOLD', None)
                    if thr_ov is not None:
                        self._router_threshold = float(thr_ov)
                if self.aux_policy is None and self.entry_router.needs_aux:
                    aux_p = getattr(_jfc, 'SOKO41_RL_ROUTER_AUX_WEIGHTS_PATH', '')
                    if aux_p:
                        self.aux_policy = _load_policy_str(str(aux_p))
        self._router_decided: bool = False
        self._router_use_rl: bool = True
        self._router_delta: float = 0.0

        self.h: np.ndarray = self.policy.init_hidden() if self.policy is not None else NumpySoko41Policy.init_hidden()
        self.reward_tracker = Soko41RewardTracker(gamma=gamma, drop_penalty=drop_penalty)
        self._trigger_state: Dict[str, Any] = {
            'last_hostile_turn': -1000,
            'stall_yield_until': -1,
            'force_yield_until': -1,
            'puzzle_yield_until': -1,
        }
        self.prev_action: int = -1
        self.prev_action_ok: bool = True
        self._consec_waits: int = 0
        self._stagnant_turns: int = 0
        self._last_progress_kills: int = 0
        self._last_progress_hp: Optional[int] = None
        self._recent_pos: List[Tuple[Tuple[int, int], int, int]] = []
        self._last_rl_game_turn: int = -1000
        self._last_yield_turn: int = -1000
        self._reached_rl_timeout: bool = False

        # Rollout buffer (only populated when record_rollout=True)
        self._pending: Optional[Dict[str, Any]] = None
        self.transitions: List[Dict[str, Any]] = []
        self.action_counts: np.ndarray = np.zeros((NUM_ACTIONS,), dtype=np.int64)

    def reset_hidden(self) -> None:
        self.h = self.policy.init_hidden() if self.policy is not None else NumpySoko41Policy.init_hidden()

    def _evaluate_entry_router_once(self, ag) -> bool:
        """Evaluate episode-level 4:1 router strictly ONCE and latch decision for the entire episode."""
        from .entry_router import extract_router_features
        stair_yx = find_target_stairs(ag)
        stair_dist = compute_bfs_to_stairs(ag, stair_yx)
        mask = compute_action_mask(ag, stair_yx=stair_yx, stair_dist=stair_dist)
        grid, vec = extract_features(
            ag,
            action_mask=mask,
            rl_turns_ep=0,
            turns_on_42=0,
            kills_41=0,
            recent_dmg_taken=0.0,
            prev_action=-1,
            prev_action_ok=True,
            stair_dist=stair_dist,
            stair_yx=stair_yx,
            consec_waits=0,
            stagnant_turns=0,
        )
        feat = extract_router_features(grid, vec, mask, self.policy, self.aux_policy, agent=ag)
        use_rl, delta = self.entry_router.should_route_to_rl(feat, threshold_override=self._router_threshold)
        self._router_decided = True
        self._router_use_rl = bool(use_rl)
        self._router_delta = float(delta)
        return self._router_use_rl

    def should_control(self, agent=None) -> bool:
        ag = self.agent if agent is None else agent
        if self.policy is None:
            return False
        if self.entry_router is not None:
            if self._router_decided:
                if not self._router_use_rl:
                    return False
                return should_rl_control(ag, self._trigger_state)
            lkey = ag.current_level().key()
            if lkey != (Level.SOKOBAN, 1):
                return False
            if self.entry_router.trigger_mode == 'entry_41':
                if getattr(ag, 'in_atom_operation', False):
                    return False
                if not self._evaluate_entry_router_once(ag):
                    return False
                return should_rl_control(ag, self._trigger_state)
            # Default 'first_combat': wait until very first 4:1 combat activation, then decide once!
            if not should_rl_control(ag, self._trigger_state):
                return False
            return self._evaluate_entry_router_once(ag)
        return should_rl_control(ag, self._trigger_state)

    def _close_pending(self, reward: float, done: bool) -> None:
        if self._pending is None:
            return
        self._pending['reward'] = float(reward)
        self._pending['done'] = bool(done)
        self.transitions.append(self._pending)
        self._pending = None

    def step_once(self) -> bool:
        """Execute exactly 1 atomic RL combat decision."""
        agent = self.agent
        bl = agent.blstats
        lkey = agent.current_level().key()
        now = int(bl.time)

        # Reset hidden state if returning to combat after a long calm gap (> 40 turns)
        did_h_reset = False
        if self._last_rl_game_turn >= 0 and (now - self._last_rl_game_turn) > 40 and lkey == (Level.SOKOBAN, 1):
            self.reset_hidden()
            did_h_reset = True
        self._last_rl_game_turn = now

        # Update reward tracker for previous RL action
        step_r = self.reward_tracker.on_step_start(agent)
        if self.record_rollout and self._pending is not None:
            self._close_pending(step_r, done=False)

        # Anti-stall / anti-cycle tracking across 4:1 and 4:1<->4:2 stair-dancing.
        # Reset ONLY on actual kills (not passive HP regen, minor damage, or 4:2 stair hops).
        cur_hp = int(bl.hitpoints)
        max_hp = max(1, int(bl.max_hitpoints))
        hy, hx = int(bl.y), int(bl.x)
        self._recent_pos.append((lkey, hy, hx))
        if len(self._recent_pos) > 24:
            self._recent_pos.pop(0)
        if self.reward_tracker.kills_41 > self._last_progress_kills:
            self._stagnant_turns = 0
            self._last_progress_kills = self.reward_tracker.kills_41
        else:
            self._stagnant_turns += 1
            n_uniq = len(set(self._recent_pos))
            is_pos_loop = (
                len(self._recent_pos) >= 16
                and n_uniq <= 4
                and (
                    (self._stagnant_turns >= 24 and cur_hp * 100 >= max_hp * 70)
                    or self._stagnant_turns >= 50
                )
            )
            is_long_stagnant = (self._stagnant_turns >= 80 and cur_hp * 100 >= max_hp * 60)
            if is_pos_loop or is_long_stagnant:
                self._stagnant_turns = 0
                self._recent_pos.clear()
                self._consec_waits = 0
                self.reset_hidden()
                did_h_reset = True
                self._trigger_state['stall_yield_until'] = now + 35
                self._trigger_state['force_yield_until'] = now + 60
                self._trigger_state['crisis_latch_until'] = -1
                if lkey == (Level.SOKOBAN, 2) and cur_hp * 100 >= max_hp * 70:
                    agent._soko41_rl_retreated = False
        self._last_progress_hp = cur_hp

        self.reward_tracker.rl_turns_ep += 1
        if lkey == (Level.SOKOBAN, 2):
            self.reward_tracker.turns_on_42 += 1

        # Compute BFS once and share between mask, features, and action execution
        stair_yx = find_target_stairs(agent)
        stair_dist = compute_bfs_to_stairs(agent, stair_yx)
        mask = compute_action_mask(agent, stair_yx=stair_yx, stair_dist=stair_dist)

        # Never allow ACT_YIELD_PUZZLE twice on the same game turn (guarantees zero-turn loop impossibility)
        if now <= self._last_yield_turn and bool(np.any(mask[:ACT_YIELD_PUZZLE])):
            mask[ACT_YIELD_PUZZLE] = False

        # Prevent multi-hundred-turn WAIT_SEARCH_1 Elbereth/spawning deadlocks
        if (
            (self._consec_waits >= 10 and cur_hp * 100 >= max_hp * 75)
            or self._consec_waits >= 28
        ):
            if bool(np.any(mask[:ACT_WAIT]) or np.any(mask[ACT_WAIT + 1:])):
                mask[ACT_WAIT] = False

        grid, vec = extract_features(
            agent,
            action_mask=mask,
            rl_turns_ep=self.reward_tracker.rl_turns_ep,
            turns_on_42=self.reward_tracker.turns_on_42,
            kills_41=self.reward_tracker.kills_41,
            recent_dmg_taken=self.reward_tracker.recent_dmg_taken,
            prev_action=self.prev_action,
            prev_action_ok=self.prev_action_ok,
            stair_dist=stair_dist,
            stair_yx=stair_yx,
            consec_waits=self._consec_waits,
            stagnant_turns=self._stagnant_turns,
        )

        h_in = self.h.copy()
        action_id, log_prob, value, h_next = self.policy.select_action(
            grid,
            vec,
            h_in,
            mask,
            deterministic=self.deterministic,
            rng=self.rng,
            temperature=self.temperature,
        )
        self.h = h_next
        self.action_counts[action_id] += 1
        self._consec_waits = (self._consec_waits + 1) if action_id == ACT_WAIT else 0

        if self.record_rollout:
            self._pending = {
                'grid': grid,
                'vec': vec,
                'mask': mask,
                'h_in': h_in,
                'h_reset': bool(did_h_reset),
                'action': int(action_id),
                'log_prob': float(log_prob),
                'value': float(value),
            }

        if action_id == ACT_YIELD_PUZZLE:
            # Zero-turn voluntary handoff to Sokoban puzzle solver (BotHack)
            self._last_yield_turn = now
            self._trigger_state['puzzle_yield_until'] = now + 6
            ok = True
        else:
            ok = execute_action(agent, action_id, stair_yx=stair_yx, stair_dist=stair_dist)
        self.prev_action = int(action_id)
        self.prev_action_ok = bool(ok)

        # Enforce RL step timeout during training rollouts
        if self.record_rollout and self.reward_tracker.rl_turns_ep >= self.max_rl_steps_ep:
            self._reached_rl_timeout = True
            from ..exceptions import AgentFinished
            raise AgentFinished()

        return ok

    def finalize_episode(
        self,
        *,
        finish_sokoban: bool,
        died: bool,
        dropped_or_timeout: bool,
    ) -> List[Dict[str, Any]]:
        """Attach terminal reward to the final RL transition and return episode buffer."""
        if self.record_rollout:
            bl = getattr(self.agent, 'blstats', None)
            f_hp = float(bl.hitpoints) if bl is not None else 0.0
            f_mhp = float(max(1, bl.max_hitpoints)) if bl is not None else 1.0
            term_r = self.reward_tracker.on_episode_end(
                finish_sokoban=finish_sokoban,
                died=died,
                dropped_or_timeout=dropped_or_timeout or self._reached_rl_timeout,
                final_hp=f_hp,
                final_max_hp=f_mhp,
            )
            if self._pending is not None:
                self._close_pending(term_r, done=True)
            elif self.transitions:
                # Episode ended during non-combat (e.g. walked to prize after RL cleared zoo)
                self.transitions[-1]['reward'] = float(self.transitions[-1]['reward'] + term_r)
                self.transitions[-1]['done'] = True
        return self.transitions

    def strategy(self) -> Strategy:
        """Wrap step_once as an AutoAscend Strategy (yields once per turn)."""
        @Strategy.wrap
        def _soko41_rl_step():
            if not self.should_control():
                yield False
                return
            yield True
            self.step_once()

        return _soko41_rl_step()


# ==============================================================================
# 5. Zero-Perturbation BC Expert Observer (Logs Pkg34 4:1 Combat Trajectories)
# ==============================================================================

class Soko41BCCollector:
    """Observes Pkg34 4:1 combat turns without perturbing execution and maps them to 0..25."""

    def __init__(self) -> None:
        self._trigger_state: Dict[str, Any] = {
            'last_hostile_turn': -1000,
            'stall_yield_until': -1,
        }
        self._retreated_42: bool = False
        self._prev_lkey: Optional[Tuple[int, int]] = None
        self._pending: Optional[Dict[str, Any]] = None

        self.rl_turns_ep: int = 0
        self.turns_on_42: int = 0
        self.kills_41: int = 0
        self.last_msg_idx: int = 0
        self.prev_hp: Optional[float] = None
        self.prev_action: int = -1
        self.prev_action_ok: bool = True

        # Recorded valid BC transitions
        self.grids: List[np.ndarray] = []
        self.vecs: List[np.ndarray] = []
        self.masks: List[np.ndarray] = []
        self.actions: List[int] = []
        self.turns: List[int] = []

        # Honest coverage accounting
        self.total_decisions: int = 0
        self.mapped_legal: int = 0
        self.mapped_masked: int = 0
        self.unmapped: int = 0
        self.unmapped_by_tag: Counter = Counter()
        self.masked_by_action: Counter = Counter()
        self.action_hist: np.ndarray = np.zeros((NUM_ACTIONS,), dtype=np.int64)

    def _update_kills(self, agent, lkey: Tuple[int, int]) -> None:
        hist = getattr(agent, '_message_history', None) or []
        if self.last_msg_idx > len(hist):
            self.last_msg_idx = 0
        new_msgs = hist[self.last_msg_idx:]
        self.last_msg_idx = len(hist)
        if lkey == (Level.SOKOBAN, 1):
            for m in new_msgs:
                for p in _KILL_PHRASES:
                    if p in m:
                        self.kills_41 += 1
                        break

    def _should_observe(self, agent) -> bool:
        # Mirror Soko41RLController's exact activation scope (excluding hard life-support)
        if is_hard_life_support_active(agent):
            return False
        prev_flag = getattr(agent, '_soko41_rl_retreated', False)
        agent._soko41_rl_retreated = self._retreated_42
        try:
            return should_rl_control(agent, self._trigger_state)
        finally:
            agent._soko41_rl_retreated = prev_flag

    def on_step_pre(self, agent, action, command_input: bool) -> None:
        """Called in Agent.step() immediately before env.step(action)."""
        if getattr(agent, 'blstats', None) is None or getattr(agent, 'last_observation', None) is None:
            return
        try:
            act_int = int(action)
        except Exception:
            return

        if command_input:
            # Any previous pending command that never advanced a turn was cancelled
            self._pending = None
            if act_int in _ZERO_TURN_CMDS:
                return
            if not self._should_observe(agent):
                return

            level = agent.current_level()
            lkey = level.key()
            bl = agent.blstats
            hy, hx = int(bl.y), int(bl.x)
            hp = float(bl.hitpoints)
            recent_dmg = max(0.0, float(self.prev_hp) - hp) if self.prev_hp is not None else 0.0
            self._update_kills(agent, lkey)

            stair_yx = find_target_stairs(agent)
            stair_dist = compute_bfs_to_stairs(agent, stair_yx)
            mask = compute_action_mask(agent, stair_yx=stair_yx, stair_dist=stair_dist)
            grid, vec = extract_features(
                agent,
                action_mask=mask,
                rl_turns_ep=self.rl_turns_ep,
                turns_on_42=self.turns_on_42,
                kills_41=self.kills_41,
                recent_dmg_taken=recent_dmg,
                prev_action=self.prev_action,
                prev_action_ok=self.prev_action_ok,
                stair_dist=stair_dist,
                stair_yx=stair_yx,
            )

            # Snapshot inventory letter -> (object_name, category)
            inv_map: Dict[str, Tuple[str, int]] = {}
            try:
                for ltr, it in zip(agent.inventory.items.all_letters, agent.inventory.items.all_items):
                    nm = it.object.name if getattr(it, 'is_unambiguous', lambda: False)() else ''
                    inv_map[str(ltr)] = (nm, int(getattr(it, 'category', -1)))
            except Exception:
                pass

            stair_next = _next_step_toward_stairs(agent, stair_yx, stair_dist)
            boulder_dirs = set()
            if lkey == (Level.SOKOBAN, 1) and bool(mask[ACT_YIELD_PUZZLE]):
                objs = level.objects
                glyphs = agent.glyphs
                H, W = objs.shape
                for d_i, (dy, dx) in enumerate(DIRS_8):
                    ny, nx = hy + dy, hx + dx
                    if 0 <= ny < H and 0 <= nx < W:
                        if objs[ny, nx] in G.BOULDER or glyphs[ny, nx] in G.BOULDER:
                            boulder_dirs.add(d_i)
            self._pending = {
                'cmd': act_int,
                'sub_keys': [],
                'turn': int(bl.time),
                'lkey': lkey,
                'hy': hy,
                'hx': hx,
                'hp': hp,
                'grid': grid,
                'vec': vec,
                'mask': mask,
                'inv_map': inv_map,
                'stair_next': stair_next,
                'boulder_dirs': boulder_dirs,
            }
        elif self._pending is not None:
            self._pending['sub_keys'].append(act_int)

    def on_step_post(self, agent, action, obs: Dict[str, Any]) -> None:
        """Called in Agent.step() immediately after env.step(action)."""
        bl_arr = obs['blstats']
        new_lkey = (int(bl_arr[nh.NLE_BL_DNUM]), int(bl_arr[nh.NLE_BL_DLEVEL]))
        new_turn = int(bl_arr[nh.NLE_BL_TIME])
        new_y = int(bl_arr[nh.NLE_BL_Y])
        new_x = int(bl_arr[nh.NLE_BL_X])

        # Track 4:1 -> 4:2 tactical retreat transitions
        if self._prev_lkey == (Level.SOKOBAN, 1) and new_lkey == (Level.SOKOBAN, 2):
            self._retreated_42 = True
            agent._soko41_rl_42_upstair_yx = (new_y, new_x)
        elif new_lkey == (Level.SOKOBAN, 1):
            self._retreated_42 = False
        elif new_lkey[0] != Level.SOKOBAN:
            self._retreated_42 = False
        self._prev_lkey = new_lkey

        if self._pending is None:
            return

        p = self._pending
        turn_advanced = (new_turn > p['turn']) or (new_lkey != p['lkey']) or ((new_y, new_x) != (p['hy'], p['hx']))
        if not turn_advanced:
            return

        # A real game turn completed! Map it to 0..25
        self._pending = None
        self.prev_hp = p['hp']
        self.rl_turns_ep += 1
        if p['lkey'] == (Level.SOKOBAN, 2):
            self.turns_on_42 += 1

        mapped_id, unmapped_tag = self._map_command_to_action(p, new_lkey, (new_y, new_x))
        self.total_decisions += 1

        if mapped_id is None:
            self.unmapped += 1
            self.unmapped_by_tag[unmapped_tag] += 1
            return

        mask = p['mask']
        if (
            0 <= mapped_id < 8
            and not bool(mask[mapped_id])
            and mapped_id in p.get('boulder_dirs', ())
            and bool(mask[ACT_YIELD_PUZZLE])
        ):
            mapped_id = ACT_YIELD_PUZZLE

        if bool(mask[mapped_id]):
            self.mapped_legal += 1
            self.action_hist[mapped_id] += 1
            self.grids.append(p['grid'])
            self.vecs.append(p['vec'])
            self.masks.append(mask)
            self.actions.append(int(mapped_id))
            self.turns.append(int(p['turn']))
            self.prev_action = int(mapped_id)
            self.prev_action_ok = True
        else:
            self.mapped_masked += 1
            self.masked_by_action[mapped_id] += 1

    @staticmethod
    def _first_dir_in_keys(keys: List[int]) -> Optional[int]:
        for k in keys:
            if k in _COMPASS_TO_DIR_IDX:
                return _COMPASS_TO_DIR_IDX[k]
        return None

    @staticmethod
    def _first_inv_item_in_keys(keys: List[int], inv_map: Dict[str, Tuple[str, int]]) -> Tuple[str, int]:
        for k in keys:
            if 32 <= k < 127:
                c = chr(k)
                if c in inv_map:
                    return inv_map[c]
        return ('', -1)

    def _map_command_to_action(
        self,
        p: Dict[str, Any],
        new_lkey: Tuple[int, int],
        new_yx: Tuple[int, int],
    ) -> Tuple[Optional[int], str]:
        cmd = p['cmd']
        sub = p['sub_keys']
        inv_map = p['inv_map']
        stair_next = p['stair_next']
        mask = p['mask']

        # 1. Stairs transition (`>` on 4:1 or `<` on 4:2)
        if cmd in (int(A.MiscDirection.DOWN), int(A.MiscDirection.UP)):
            return ACT_STAIRS, ''

        # 2. Direct movement / melee / open / fight
        if cmd in _COMPASS_TO_DIR_IDX:
            d_idx = _COMPASS_TO_DIR_IDX[cmd]
            dy, dx = DIRS_8[d_idx]
            ty, tx = p['hy'] + dy, p['hx'] + dx
            # On 4:2 retreat, walking along BFS toward `<` maps cleanly to ACT_STAIRS if legal
            if (
                p['lkey'] == (Level.SOKOBAN, 2)
                and stair_next is not None
                and stair_next[0] == 'step'
                and (stair_next[1], stair_next[2]) == (ty, tx)
                and bool(mask[ACT_STAIRS])
            ):
                return ACT_STAIRS, ''
            return ACT_MOVE_BASE + d_idx, ''

        if cmd in (int(A.Command.OPEN), int(A.Command.FIGHT)):
            d_idx = self._first_dir_in_keys(sub)
            if d_idx is not None:
                return ACT_MOVE_BASE + d_idx, ''
            return None, f'cmd_{cmd}_nodir'

        # 3. Wait / Search
        if cmd in (int(A.Command.SEARCH), int(A.MiscDirection.WAIT)):
            return ACT_WAIT, ''

        # 4. Engrave Elbereth
        if cmd == int(A.Command.ENGRAVE):
            chars = ''.join(chr(k) for k in sub if 32 <= k < 127).lower()
            if 'elbereth' in chars or len(sub) >= 1:
                return ACT_ELBERETH, ''
            return None, 'engrave_other'

        # 5. Zap wand
        if cmd == int(A.Command.ZAP):
            nm, _ = self._first_inv_item_in_keys(sub, inv_map)
            d_idx = self._first_dir_in_keys(sub[1:] if len(sub) > 1 else sub)
            if nm in _DAMAGE_WAND_PRIORITY:
                if d_idx is not None:
                    return ACT_ZAP_BASE + d_idx, ''
                return None, f'zap_dmg_{nm}_nodir'
            if nm in _CONTROL_WAND_PRIORITY:
                return ACT_ZAP_CONTROL, ''
            return None, f'zap_{nm or "unknown"}'

        # 6. Throw / Fire
        if cmd in (int(A.Command.THROW), int(A.Command.FIRE)):
            return ACT_THROW_RANGED, ''

        # 7. Quaff potion
        if cmd == int(A.Command.QUAFF):
            nm, _ = self._first_inv_item_in_keys(sub, inv_map)
            if nm in _HEAL_POTION_PRIORITY:
                return ACT_QUAFF_HEAL, ''
            if nm in _BUFF_POTION_PRIORITY:
                return ACT_QUAFF_BUFF, ''
            return None, f'quaff_{nm or "unknown"}'

        # 8. Apply (unicorn horn)
        if cmd == int(A.Command.APPLY):
            nm, _ = self._first_inv_item_in_keys(sub, inv_map)
            if nm == 'unicorn horn':
                return ACT_UNIHORN, ''
            return None, f'apply_{nm or "unknown"}'

        # 9. Pray
        if cmd == int(A.Command.PRAY):
            return ACT_PRAY, ''

        # 10. Drop scare monster
        if cmd in (int(A.Command.DROP), int(A.Command.DROPTYPE)):
            for k in sub:
                if 32 <= k < 127 and chr(k) in inv_map:
                    if inv_map[chr(k)][0] == 'scare monster':
                        return ACT_SCARE, ''
            return None, 'drop_other'

        # 11. Other commands (wield, wear, read, eat, kick, pickup, etc.)
        cmd_names = {
            int(A.Command.WIELD): 'wield',
            int(A.Command.WEAR): 'wear',
            int(A.Command.TAKEOFF): 'takeoff',
            int(A.Command.PUTON): 'puton',
            int(A.Command.REMOVE): 'remove',
            int(A.Command.READ): 'read',
            int(A.Command.EAT): 'eat',
            int(A.Command.KICK): 'kick',
            int(A.Command.PICKUP): 'pickup',
        }
        return None, cmd_names.get(cmd, f'cmd_{cmd}')

    def summary(self) -> Dict[str, Any]:
        tot = max(1, self.total_decisions)
        mapped = self.mapped_legal + self.mapped_masked
        return {
            'total_decisions': self.total_decisions,
            'mapped_legal': self.mapped_legal,
            'mapped_masked': self.mapped_masked,
            'unmapped': self.unmapped,
            'mapping_coverage_pct': round(100.0 * mapped / tot, 2),
            'legal_mapping_pct': round(100.0 * self.mapped_legal / tot, 2),
            'unmapped_by_tag': dict(self.unmapped_by_tag.most_common(20)),
            'masked_by_action': {str(k): int(v) for k, v in self.masked_by_action.most_common(10)},
        }

    def save_episode(self, out_dir: Path, seed: int, finish_sokoban: bool) -> Optional[Path]:
        """Persist episode BC transitions and coverage stats to out_dir/bc_s{seed}.npz."""
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f'bc_s{seed}.npz'
        n = len(self.actions)
        if n > 0:
            grids = np.stack(self.grids, axis=0).astype(np.float16)
            vecs = np.stack(self.vecs, axis=0).astype(np.float32)
            masks = np.stack(self.masks, axis=0).astype(bool)
            actions = np.asarray(self.actions, dtype=np.int16)
            dones = np.zeros((n,), dtype=bool)
            dones[-1] = True
            turns = np.asarray(self.turns, dtype=np.int32)
        else:
            grids = np.zeros((0, GRID_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float16)
            vecs = np.zeros((0, VEC_DIM), dtype=np.float32)
            masks = np.zeros((0, NUM_ACTIONS), dtype=bool)
            actions = np.zeros((0,), dtype=np.int16)
            dones = np.zeros((0,), dtype=bool)
            turns = np.zeros((0,), dtype=np.int32)

        np.savez_compressed(
            out_path,
            schema_sha256=np.array(SCHEMA_SHA256),
            seed=np.int64(seed),
            win=np.bool_(finish_sokoban),
            grids=grids,
            vecs=vecs,
            masks=masks,
            actions=actions,
            dones=dones,
            turns=turns,
            meta_json=np.array(json.dumps(self.summary())),
        )
        return out_path
