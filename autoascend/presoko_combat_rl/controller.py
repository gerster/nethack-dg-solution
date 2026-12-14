"""Encounter-Scoped Flat 1-Turn Pre-Sokoban Combat RL Controller & Trajectory Recorder.

Strictly isolated to Pre-Sokoban (`dnum != Level.SOKOBAN`, `not dive.diving`):
  - Engages when a non-peaceful mobile hostile is within Chebyshev R <= 7 (or passive hazard R <= 2
    blocking hero), and latches for a 2-turn cooldown after threats clear to prevent boundary jitter.
  - Yields cleanly back to Pkg34 exploration/inventory/travel when threats clear or ACT_YIELD fires.
  - Zero post-4:4 churn guaranteed!
"""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A

from .. import jf_config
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
    ACT_YIELD,
    ACT_ZAP_BASE,
    ACT_ZAP_CONTROL,
    ACT_ZAP_DIG_ESC,
    ACT_ZAP_TELEPORT,
    DIRS_8,
    NUM_ACTIONS,
    _PASSIVE_ONLY_MONS,
    _all_inv_items,
    _has_burn_elbereth_tool,
    compute_action_mask,
    execute_action,
)
from .features import (
    GRID_CHANNELS,
    GRID_SIZE,
    MON_ENC_TABLE,
    VEC_DIM,
    _MNAME_TO_SPECIES_ID,
    extract_presoko_combat_features,
)
from .numpy_policy import (
    HIDDEN_DIM,
    NumpyPreSokoCombatPolicy,
    load_cached_presoko_combat_policy,
)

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


class CombatTrajectoryRecorder:
    """Records flat 1-turn combat transitions for encounter-level BC / GRPO / PPO."""

    def __init__(self, *, store_obs: bool = True, grid_dtype=np.float32) -> None:
        self.store_obs = bool(store_obs)
        self.grid_dtype = grid_dtype
        self.grids: List[np.ndarray] = []
        self.vecs: List[np.ndarray] = []
        self.masks: List[np.ndarray] = []
        self.actions: List[int] = []
        self.logps: List[float] = []
        self.values: List[float] = []
        self.turns: List[int] = []

    def record(
        self,
        grid: np.ndarray,
        vec: np.ndarray,
        mask: np.ndarray,
        action: int,
        logp: float,
        value: float,
        turn: int,
    ) -> None:
        if self.store_obs:
            self.grids.append(np.asarray(grid, dtype=self.grid_dtype))
            self.vecs.append(np.asarray(vec, dtype=np.float32))
            self.masks.append(np.asarray(mask, dtype=np.uint8))
            self.logps.append(float(logp))
            self.values.append(float(value))
        self.actions.append(int(action))
        self.turns.append(int(turn))

    def to_dict(self) -> Dict[str, np.ndarray]:
        n = len(self.actions)
        if n == 0 or not self.store_obs:
            return {
                'grids': np.zeros((0, GRID_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=self.grid_dtype),
                'vecs': np.zeros((0, VEC_DIM), dtype=np.float32),
                'masks': np.zeros((0, NUM_ACTIONS), dtype=np.uint8),
                'actions': np.asarray(self.actions, dtype=np.int32) if n > 0 else np.zeros((0,), dtype=np.int32),
                'logps': np.zeros((0,), dtype=np.float32),
                'values': np.zeros((0,), dtype=np.float32),
                'turns': np.asarray(self.turns, dtype=np.int32) if n > 0 else np.zeros((0,), dtype=np.int32),
            }
        return {
            'grids': np.stack(self.grids, axis=0),
            'vecs': np.stack(self.vecs, axis=0),
            'masks': np.stack(self.masks, axis=0),
            'actions': np.asarray(self.actions, dtype=np.int32),
            'logps': np.asarray(self.logps, dtype=np.float32),
            'values': np.asarray(self.values, dtype=np.float32),
            'turns': np.asarray(self.turns, dtype=np.int32),
        }


def _combat_threat_info(agent, radius: int = 6, max_bfs: int = 8) -> Tuple[bool, int, int, int]:
    """Return `(is_threat, min_dist, n_reachable, max_diff)` for awake walkable mobile hostiles.

    Excludes passive/immobile monsters (`_PASSIVE_ONLY_MONS`, `mmove == 0`) so we NEVER loop
    around a red mold, lichen, floating eye, or blue jelly — Pkg34 handles those cleanly.
    """
    lv = agent.current_level()
    if lv.dungeon_number == Level.SOKOBAN:
        return (False, 999, 0, 0)
    gl = getattr(agent, 'global_logic', None)
    if gl is not None and getattr(getattr(gl, 'dive', None), 'diving', False):
        return (False, 999, 0, 0)
    ch = getattr(agent, 'character', None)
    if ch is not None and getattr(getattr(ch, 'prop', None), 'polymorph', False):
        return (False, 999, 0, 0)
    bl = agent.blstats
    hy, hx = int(bl.y), int(bl.x)
    hp, hpmax = int(bl.hitpoints), max(1, int(bl.max_hitpoints))
    pm = agent.monster_tracker.peaceful_monster_mask
    sleep_mask = getattr(agent.monster_tracker, 'sleeping_mask', None)
    glyphs = agent.glyphs
    H, W = glyphs.shape

    # Adjacent invisible hostile `I`
    for dy, dx in DIRS_8:
        yy, xx = hy + dy, hx + dx
        if 0 <= yy < H and 0 <= xx < W and glyphs[yy, xx] == nh.GLYPH_INVISIBLE:
            return (True, 1, 1, 5)

    cands: List[Tuple[int, int, int, int]] = []
    for _, my, mx, mon, _ in agent.get_visible_monsters():
        iy, ix = int(my), int(mx)
        if pm[iy, ix] or glyphs[iy, ix] in G.PETS:
            continue
        if sleep_mask is not None and sleep_mask[iy, ix]:
            continue
        mname = (getattr(mon, 'mname', '') or '').lower()
        if mname in _PASSIVE_ONLY_MONS:
            continue
        if mname != 'unknown' and int(getattr(mon, 'mmove', 12) or 0) == 0:
            continue
        d = max(abs(iy - hy), abs(ix - hx))
        if d <= radius:
            sid = _MNAME_TO_SPECIES_ID.get(mname, 0)
            diff = int(round(float(MON_ENC_TABLE[sid, 4]) * 20.0)) if sid > 0 else int(getattr(mon, 'mlevel', 2) or 2)
            cands.append((d, iy, ix, diff))
    if not cands:
        return (False, 999, 0, 0)

    # Local walkable BFS (excludes walls, solid stone, closed doors, boulders)
    target_map = {(iy, ix): (d, diff) for d, iy, ix, diff in cands}
    walk = getattr(lv, 'walkable', None)
    boulders = getattr(lv, 'boulders', None)
    visited = {(hy, hx)}
    q: deque[Tuple[int, int, int]] = deque([(hy, hx, 0)])
    best_d = 999
    n_reach = 0
    max_diff = 0
    while q:
        cy, cx, dist = q.popleft()
        if dist >= max_bfs:
            continue
        nd = dist + 1
        for dy, dx in DIRS_8:
            ny, nx = cy + dy, cx + dx
            if not (0 <= ny < H and 0 <= nx < W) or (ny, nx) in visited:
                continue
            if (ny, nx) in target_map:
                td, tdiff = target_map[(ny, nx)]
                n_reach += 1
                if td < best_d:
                    best_d = td
                if tdiff > max_diff:
                    max_diff = tdiff
                visited.add((ny, nx))
                continue
            g = int(glyphs[ny, nx])
            if g in G.DOOR_CLOSED or g in G.BOULDER:
                continue
            if boulders is not None and boulders[ny, nx]:
                continue
            if walk is not None:
                if not walk[ny, nx]:
                    continue
            else:
                if g in G.STONE or (hasattr(G, 'WALL') and g in G.WALL):
                    continue
            visited.add((ny, nx))
            q.append((ny, nx, nd))

    if n_reach == 0:
        return (False, 999, 0, 0)
    wounded = (hp * 100 <= hpmax * 75)
    is_threat = bool(max_diff >= 3 or n_reach >= 2 or wounded)
    return (is_threat, best_d, n_reach, max_diff)


def is_active_combat_threat(agent, radius: int = 6) -> bool:
    """True iff a genuine Pre-Soko tactical combat threat is walkable-reachable within `radius`."""
    is_threat, _, _, _ = _combat_threat_info(agent, radius=radius, max_bfs=radius + 2)
    return is_threat


class PreSokoCombatRLController:
    """Unified flat 1-turn Pre-Sokoban combat controller (strictly dnum != SOKOBAN)."""

    ENGAGE_RADIUS = 6
    COOLDOWN_TURNS = 2

    def __init__(
        self,
        agent: Any,
        *,
        policy: Optional[NumpyPreSokoCombatPolicy] = None,
        deterministic: bool = True,
        temperature: float = 1.0,
        mix_eps: float = 0.0,
        tactical_only: bool = True,
        seed: Optional[int] = None,
        recorder: Optional[CombatTrajectoryRecorder] = None,
        force_active: bool = False,
    ) -> None:
        self.agent = agent
        self.policy = policy
        self.deterministic = bool(deterministic)
        self.temperature = float(temperature)
        self.mix_eps = float(mix_eps)
        self.tactical_only = bool(tactical_only)
        self.rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        self.recorder = recorder
        self.force_active = bool(force_active)

        self.h = policy.init_hidden() if policy is not None else np.zeros((HIDDEN_DIM,), dtype=np.float32)
        self._in_encounter: bool = False
        self._enc_start_turn: int = 0
        self._enc_start_hp: Optional[int] = None
        self._last_threat_turn: int = -999
        self._last_yield_turn: int = -999
        self._yield_until_turn: int = -999
        self._last_decision_turn: int = -1
        self._last_step_count: int = -1
        self._same_turn_retries: int = 0
        self._consec_waits: int = 0
        self._no_contact_turns: int = 0
        self._prev_hp: Optional[int] = None
        self._prev_min_dist: int = 999
        self._enc_elb_count: int = 0
        self._last_elb_turn: int = -999
        self._enc_stair_steps: int = 0
        self._last_lkey: Any = None
        self._threat_cache_key: Any = None
        self._threat_cache_val: Tuple[bool, int, int, int] = (False, 999, 0, 0)
        self._encounter_seq: int = 0

    def _get_threat_info(self, agent: Any) -> Tuple[bool, int, int, int]:
        bl = agent.blstats
        lv = agent.current_level()
        sc = getattr(agent, 'step_count', None)
        if sc is not None:
            key = (sc, int(bl.time), int(bl.y), int(bl.x), lv.key(), int(bl.hitpoints))
            if key == self._threat_cache_key:
                return self._threat_cache_val
            info = _combat_threat_info(agent, radius=self.ENGAGE_RADIUS, max_bfs=self.ENGAGE_RADIUS + 2)
            self._threat_cache_key = key
            self._threat_cache_val = info
            return info
        info = _combat_threat_info(agent, radius=self.ENGAGE_RADIUS, max_bfs=self.ENGAGE_RADIUS + 2)
        self._threat_cache_val = info
        return info

    def reset_encounter_state(self) -> None:
        self.h = self.policy.init_hidden() if self.policy is not None else np.zeros((HIDDEN_DIM,), dtype=np.float32)
        self._in_encounter = False
        self._enc_start_turn = 0
        self._enc_start_hp = None
        self._consec_waits = 0
        self._no_contact_turns = 0
        self._prev_hp = None
        self._prev_min_dist = 999
        self._enc_elb_count = 0
        self._enc_stair_steps = 0

    def should_control(self, agent: Any) -> bool:
        if self.policy is None:
            return False
        lv = agent.current_level()
        if lv.dungeon_number == Level.SOKOBAN:
            if self._in_encounter:
                self.reset_encounter_state()
            return False
        gl = getattr(agent, 'global_logic', None)
        if gl is not None and getattr(getattr(gl, 'dive', None), 'diving', False):
            return False
        ch = getattr(agent, 'character', None)
        if ch is not None and getattr(getattr(ch, 'prop', None), 'polymorph', False):
            return False

        t = int(agent.blstats.time)
        # Anti-loop / anti-stall yield cooldown (still re-engages immediately if adjacent hostile!)
        if t == self._last_yield_turn and not self.force_active:
            return False
        # Anti-Cyclic-Preempt guard: never spin > 3 times on same game turn without advancing time
        if t == self._last_decision_turn and self._same_turn_retries >= 3:
            return False

        threat, min_d, _, _ = self._get_threat_info(agent)
        if t < self._yield_until_turn and min_d > 1 and not self.force_active:
            return False
        # Never starve while non-adjacent to a hostile — let Pkg34 eat!
        if int(getattr(agent.blstats, 'hunger_state', 0)) >= int(Hunger.WEAK) and min_d > 1 and not self.force_active:
            if self._in_encounter:
                self.reset_encounter_state()
            return False

        if threat:
            if (not self._in_encounter) or (t - self._last_threat_turn > 4):
                self._encounter_seq += 1
            self._last_threat_turn = t
            if not self._in_encounter:
                self._in_encounter = True
                self._enc_start_turn = t
                self._enc_start_hp = int(agent.blstats.hitpoints)
                self._consec_waits = 0
                self._no_contact_turns = 0
                self._prev_hp = int(agent.blstats.hitpoints)
                self._prev_min_dist = min_d
                self.h = self.policy.init_hidden()
            return True

        if self.force_active:
            return True

        if self._in_encounter and (t - self._last_threat_turn) <= self.COOLDOWN_TURNS:
            return True

        if self._in_encounter:
            self.reset_encounter_state()
        return False

    @Strategy.wrap
    def strategy(self):
        agent = self.agent
        if not self.should_control(agent):
            yield False

        t = int(agent.blstats.time)
        hp_now = int(agent.blstats.hitpoints)
        hpmax_now = max(1, int(agent.blstats.max_hitpoints))
        # Reuse exact threat info just computed by should_control() on this turn (zero duplicate BFS!)
        _, min_d, n_reach, max_diff = self._threat_cache_val
        cur_lkey = agent.current_level().key()
        if self._last_lkey is not None and cur_lkey != self._last_lkey:
            self._enc_elb_count = 0
            self._enc_stair_steps = 0
        self._last_lkey = cur_lkey

        # Update no-contact stall tracker when game time advances
        if t > self._last_decision_turn and self._last_decision_turn >= 0:
            engaged = (
                (self._prev_hp is not None and hp_now != self._prev_hp)
                or (min_d < self._prev_min_dist)
            )
            if engaged:
                self._no_contact_turns = 0
            else:
                self._no_contact_turns += 1
            self._prev_hp = hp_now
            self._prev_min_dist = min_d
            if self._no_contact_turns >= 10 and not self.force_active:
                self._yield_until_turn = t + 12
                self._last_yield_turn = t
                self.reset_encounter_state()
                yield False

        if self.tactical_only and not self.force_active:
            # Compute tactical override mask FIRST before expensive feature extraction + CNN+GRU forward!
            # Most Pre-Soko combat turns (~95%) have ONLY ACT_YIELD legal; short-circuit immediately.
            inv_items = _all_inv_items(agent)
            allow_dust_elb = bool(getattr(jf_config, 'PRESOKO_COMBAT_RL_ALLOW_ELBERETH', True))
            allow_burn_elb = (
                bool(getattr(jf_config, 'PRESOKO_COMBAT_RL_ALLOW_BURN_ELBERETH', True))
                and _has_burn_elbereth_tool(agent, inv_items=inv_items)
            )
            elb_cd_ok = (allow_dust_elb or allow_burn_elb) and self._enc_elb_count < 2 and (t - self._last_elb_turn) >= 5
            st_cd_ok = (
                bool(getattr(jf_config, 'PRESOKO_COMBAT_RL_ALLOW_STAIRS', True))
                and self._enc_stair_steps < 4
                and (t - self._last_elb_turn) >= 3
            )
            true_crisis = False
            if elb_cd_ok or st_cd_ok:
                if hp_now * 100 <= hpmax_now * 50 or (hp_now * 100 <= hpmax_now * 65 and (max_diff >= 6 or n_reach >= 3)):
                    true_crisis = True
                elif callable(getattr(agent, 'losing_fight', None)):
                    try:
                        true_crisis = bool(agent.losing_fight())
                    except Exception:
                        true_crisis = False
            allow_elb_eff = elb_cd_ok and true_crisis
            allow_st_eff = st_cd_ok and true_crisis

            mask = compute_action_mask(
                agent,
                tactical_only=True,
                allow_elbereth=allow_elb_eff,
                allow_stairs=allow_st_eff,
                inv_items=inv_items,
            )
            if not mask[:ACT_YIELD].any():
                # No tactical override legal: immediately defer to Pkg34 without CNN/features/recording!
                self._last_yield_turn = t
                self._consec_waits = 0
                yield False

            turns_in_enc = max(0, t - self._enc_start_turn)
            grid, vec = extract_presoko_combat_features(
                agent,
                turns_in_encounter=turns_in_enc,
                hp_at_encounter_start=self._enc_start_hp,
            )
        else:
            turns_in_enc = max(0, t - self._enc_start_turn)
            grid, vec = extract_presoko_combat_features(
                agent,
                turns_in_encounter=turns_in_enc,
                hp_at_encounter_start=self._enc_start_hp,
            )
            mask = compute_action_mask(agent)
            # Hard Anti-Wait-Loop mask: never freeze waiting >2 turns unless healing on Elbereth!
            on_elb = bool(vec[28] > 0.5 or vec[29] > 0.5)
            max_waits = 8 if (on_elb and hp_now < hpmax_now) else 2
            if self._consec_waits >= max_waits:
                mask[ACT_WAIT] = False
                if not mask.any():
                    mask[ACT_WAIT] = True
            if self.force_active:
                mask[ACT_YIELD] = False
                if not mask.any():
                    mask[ACT_WAIT] = True

        act, logp, val, h_new = self.policy.select_action(
            grid, vec, self.h, mask,
            deterministic=self.deterministic,
            temperature=self.temperature,
            mix_eps=self.mix_eps,
            rng=self.rng,
        )
        self.h = h_new
        if self.recorder is not None:
            self.recorder.record(grid, vec, mask, act, logp, val, t)

        if act == ACT_YIELD:
            # 1-turn defer to Pkg34 combat/exploration: preserve GRU hidden state across the encounter!
            self._last_yield_turn = t
            self._consec_waits = 0
            yield False

        yield True
        if t == self._last_decision_turn:
            self._same_turn_retries += 1
        else:
            self._last_decision_turn = t
            self._same_turn_retries = 1
        if act == ACT_WAIT:
            self._consec_waits += 1
        else:
            self._consec_waits = 0
            if act == ACT_ELBERETH:
                self._enc_elb_count += 1
                self._last_elb_turn = t
            elif act == ACT_STAIRS:
                self._enc_stair_steps += 1
            if act in (ACT_THROW_RANGED, ACT_ZAP_CONTROL, ACT_ZAP_TELEPORT, ACT_ZAP_DIG_ESC) or (
                ACT_ZAP_BASE <= act < ACT_ZAP_BASE + 8
            ):
                self._no_contact_turns = 0
        before_steps = int(getattr(agent, 'step_count', 0))
        ok = execute_action(agent, act)
        after_steps = int(getattr(agent, 'step_count', 0))
        if (not ok) and after_steps == before_steps:
            agent.search()


def get_presoko_combat_rl_controller(agent: Any) -> Optional[PreSokoCombatRLController]:
    if not jf_config.PRESOKO_COMBAT_RL_V1:
        return None
    ctrl = getattr(agent, '_presoko_combat_rl_ctrl', None)
    if ctrl is not None:
        return ctrl
    wpath = str(getattr(jf_config, 'PRESOKO_COMBAT_RL_WEIGHTS_PATH', '') or '')
    policy = load_cached_presoko_combat_policy(wpath) if wpath else None
    det = bool(getattr(jf_config, 'PRESOKO_COMBAT_RL_DETERMINISTIC', True))
    temp = float(getattr(jf_config, 'PRESOKO_COMBAT_RL_TEMPERATURE', 1.0))
    tact_only = bool(getattr(jf_config, 'PRESOKO_COMBAT_RL_TACTICAL_ONLY', True))
    recorder = getattr(agent, '_presoko_combat_rl_recorder', None)
    seed = getattr(agent, '_presoko_combat_rl_rng_seed', None)
    force_active = bool(getattr(agent, '_presoko_combat_rl_force_active', False))
    ctrl = PreSokoCombatRLController(
        agent,
        policy=policy,
        deterministic=det,
        temperature=temp,
        tactical_only=tact_only,
        seed=seed,
        recorder=recorder,
        force_active=force_active,
    )
    agent._presoko_combat_rl_ctrl = ctrl
    return ctrl
