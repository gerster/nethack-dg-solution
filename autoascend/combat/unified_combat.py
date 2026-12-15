"""Unified Stockfish-NNUE Combat Controller (`UnifiedCombatController`).

Clean Strangler-Fig replacement for the multi-layered `fight2` combat override stack:
  legacy:  fight_heur (1-ply) -> TE2 override margin -> post-search MLP override gate
  unified: legal candidate generation -> single 4-ply C++17 Expectimax + in-tree NNUE leaf

Key design:
  - Precomputes the static hidden-layer accumulator `h1_static = b1 + z_static @ W1_static`
    ONCE per combat turn (~3 us in NumPy).
  - Evaluates the 24 dynamic leaf features + 2-layer ReLU MLP directly inside C++17
    `_fasttactical.beam_search_native` (~0.5-1 us per leaf, zero heap allocations,
    exact float32 parity with Python `extract_sim_leaf_features` + `TacticalValueMLP`).

Single config switch: `jf_config.UNIFIED_COMBAT_MODE`
  - ''                : disabled (legacy path untouched)
  - 'parity'          : exact active legacy combat path routed through this controller (0-diff)
  - 'nnue_hybrid'     : Pre-Soko 4-ply C++17 in-tree NNUE (mode=0) replacing post-search MLP gate
  - 'nnue_direct'     : Full Pre-Soko collapse — single unified 4-ply C++17 NNUE search picks
                        directly with zero fight_heur override-margin gating
  - 'nnue_pure_leaf'  : Full Pre-Soko collapse with pure NNUE leaf (mode=1, no quiescence heur)
  - 'nnue_all'        : Unified 4-ply C++17 in-tree NNUE across BOTH Pre-Sokoban and Sokoban
  - 'nnue_all_direct' : Full collapse (zero fight_heur override gating) across ALL branches
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import jf_config
from ..level import Level
from .monster_hp_tracker import MonsterHPTracker
from .public_threat import PASSIVE_PARALYSIS_SPECIES
from .tactical_features import (
    FEATURE_CLAMP_BOUNDS,
    FEATURE_DIM,
    _BOSS_OR_NEMESIS,
    _DRAINER_OR_DISENCHANTER,
    _POISON_INSTAKILL,
    PublicTacticalSnapshot,
    _base_prefix,
    capture_public_tactical_snapshot,
)
from .tactical_mlp import TacticalValueMLP, get_cached_model

VALID_MODES = frozenset((
    'parity',
    'nnue_hybrid',
    'nnue_direct',
    'nnue_pure_leaf',
    'nnue_all',
    'nnue_all_direct',
))

# Exact 24 feature indices that vary across simulated 4-ply leaves (must match _fasttactical.cpp).
NN_DYN_INDICES: Tuple[int, ...] = (
    0,   # hp_norm
    2,   # hp_frac
    26,  # on_escape_stair
    27,  # dist_escape_stair
    28,  # free_walkable_neighbors
    29,  # is_corridor_or_doorway
    30,  # on_intact_elbereth
    42,  # hostiles_r1
    43,  # hostiles_r2
    44,  # hostiles_r6
    45,  # adj_total_dpt_norm
    46,  # adj_dpt_over_hp
    47,  # max_vis_mlevel_norm
    48,  # fast_chaser_r3
    49,  # adj_elbereth_ignorers
    50,  # adj_stalkers
    51,  # vis_zapper_on_ray_line
    52,  # pyrolisk_gaze_exposed
    53,  # unresisted_poison_instakill_r3
    54,  # adj_passive_paralysis
    55,  # vis_drainer_or_disenchanter
    56,  # vis_boss_or_nemesis
    57,  # sum_static_species_hp_r3_log
    58,  # current_fight_outlook
)
_NN_DYN_SET = frozenset(NN_DYN_INDICES)
# Remaining 36 state indices (0..59 minus NN_DYN_INDICES) are constant across the 4-ply tree.
NN_STATIC_INDICES: Tuple[int, ...] = tuple(i for i in range(60) if i not in _NN_DYN_SET)


@dataclass(frozen=True)
class PreparedNNWeights:
    """Per-model cached float32 arrays for zero-alloc C++17 NNUE leaf evaluation."""
    w1_static: np.ndarray    # (36, H1) contiguous float32
    b1: np.ndarray           # (H1,) contiguous float32
    mean_static: np.ndarray  # (36,) float32
    inv_std_static: np.ndarray  # (36,) float32
    lo_static: np.ndarray    # (36,) float32
    hi_static: np.ndarray    # (36,) float32

    w1_dyn: np.ndarray       # (24, H1) contiguous float32
    mean_dyn: np.ndarray     # (24,) contiguous float32
    inv_std_dyn: np.ndarray  # (24,) contiguous float32
    lo_dyn: np.ndarray       # (24,) contiguous float32
    hi_dyn: np.ndarray       # (24,) contiguous float32

    w2: np.ndarray           # (H1, H2) contiguous float32
    b2: np.ndarray           # (H2,) contiguous float32
    w3: np.ndarray           # (H2, O) contiguous float32
    b3: np.ndarray           # (O,) contiguous float32
    clip_z: float


_PREPARED_CACHE: Dict[int, PreparedNNWeights] = {}


def prepare_nn_weights(model: TacticalValueMLP) -> Optional[PreparedNNWeights]:
    """Build and cache static/dynamic split weight arrays for a 68-dim state-only MLP."""
    if model.w1.shape[0] != FEATURE_DIM:
        return None
    key = id(model)
    cached = _PREPARED_CACHE.get(key)
    if cached is not None:
        return cached

    s_idx = np.array(NN_STATIC_INDICES, dtype=np.int64)
    d_idx = np.array(NN_DYN_INDICES, dtype=np.int64)
    lo_all = FEATURE_CLAMP_BOUNDS[:, 0].astype(np.float32)
    hi_all = FEATURE_CLAMP_BOUNDS[:, 1].astype(np.float32)
    mean_all = np.asarray(model.mean, dtype=np.float32)
    inv_std_all = (1.0 / np.asarray(model.std, dtype=np.float32)).astype(np.float32)

    prep = PreparedNNWeights(
        w1_static=np.ascontiguousarray(model.w1[s_idx], dtype=np.float32),
        b1=np.ascontiguousarray(model.b1, dtype=np.float32),
        mean_static=np.ascontiguousarray(mean_all[s_idx], dtype=np.float32),
        inv_std_static=np.ascontiguousarray(inv_std_all[s_idx], dtype=np.float32),
        lo_static=np.ascontiguousarray(lo_all[s_idx], dtype=np.float32),
        hi_static=np.ascontiguousarray(hi_all[s_idx], dtype=np.float32),
        w1_dyn=np.ascontiguousarray(model.w1[d_idx], dtype=np.float32),
        mean_dyn=np.ascontiguousarray(mean_all[d_idx], dtype=np.float32),
        inv_std_dyn=np.ascontiguousarray(inv_std_all[d_idx], dtype=np.float32),
        lo_dyn=np.ascontiguousarray(lo_all[d_idx], dtype=np.float32),
        hi_dyn=np.ascontiguousarray(hi_all[d_idx], dtype=np.float32),
        w2=np.ascontiguousarray(model.w2, dtype=np.float32),
        b2=np.ascontiguousarray(model.b2, dtype=np.float32),
        w3=np.ascontiguousarray(model.w3, dtype=np.float32),
        b3=np.ascontiguousarray(model.b3, dtype=np.float32),
        clip_z=float(model.clip_z),
    )
    _PREPARED_CACHE[key] = prep
    return prep


def build_nn_pack(
    model: TacticalValueMLP,
    snap: PublicTacticalSnapshot,
    mon_statics: Sequence[Any],
    *,
    nn_mode: int = 0,
    w_surv: float = 40.0,
    w_hp: float = 12.0,
    surv_anchor: float = 0.85,
) -> Optional[Tuple]:
    """Precompute the 14-tuple `nn_pack` for `_fasttactical.beam_search_native`.

    Computes `h1_static = b1 + z_static @ W1_static` ONCE per turn (~3 us), so every
    leaf evaluation inside the 4-ply C++ tree runs in <1 us with zero allocations.
    """
    prep = prepare_nn_weights(model)
    if prep is None:
        return None

    prefix = _base_prefix(snap)
    # Build the 36 static features (0..41 minus 7 dynamic, plus feature 59 = turns_in_encounter_log).
    static_raw = np.empty(36, dtype=np.float32)
    # Indices in NN_STATIC_INDICES are 35 items from 0..41, followed by index 59.
    for out_i, feat_i in enumerate(NN_STATIC_INDICES):
        if feat_i < 42:
            static_raw[out_i] = prefix[feat_i]
        else:
            # feat_i == 59: turns_in_encounter_log
            static_raw[out_i] = math.log1p(float(snap.turns_in_encounter + 4))

    static_c = np.clip(static_raw, prep.lo_static, prep.hi_static)
    z_static = np.clip((static_c - prep.mean_static) * prep.inv_std_static, -prep.clip_z, prep.clip_z)
    h1_static = np.ascontiguousarray(prep.b1 + z_static @ prep.w1_static, dtype=np.float32)

    zapper_names = {m.mname for m in snap.monsters if m.is_zapper}
    mon_meta = [
        (
            int(ms.level),
            bool(ms.name in zapper_names),
            bool(ms.name in _POISON_INSTAKILL),
            bool(ms.name in PASSIVE_PARALYSIS_SPECIES),
            bool(ms.name in _DRAINER_OR_DISENCHANTER),
            bool(ms.name in _BOSS_OR_NEMESIS),
        )
        for ms in mon_statics
    ]

    sw = np.ascontiguousarray(snap.seen_walkable, dtype=bool) if snap.seen_walkable is not None else None
    esc_stairs = [(int(sy), int(sx)) for sy, sx in list(snap.seen_escape_stairs)[:8]]

    scalars = (
        int(nn_mode),
        float(prep.clip_z),
        float(max(1, snap.max_hp)),
        float(prefix[27]),
        float(prefix[28]),
        float(prefix[29]),
        bool(snap.has_reflection),
        bool(snap.has_poison_res),
        float(w_surv),
        float(w_hp),
        float(surv_anchor),
    )
    return (
        scalars,
        h1_static,
        prep.w1_dyn,
        prep.mean_dyn,
        prep.inv_std_dyn,
        prep.lo_dyn,
        prep.hi_dyn,
        prep.w2,
        prep.b2,
        prep.w3,
        prep.b3,
        sw,
        esc_stairs,
        mon_meta,
    )


def resolve_value_net(in_soko: bool) -> Optional[TacticalValueMLP]:
    """Load the configured calibrated TacticalValueMLP for the current branch."""
    if in_soko:
        path = (
            str(getattr(jf_config, 'UNIFIED_COMBAT_SOKO_NN_PATH', '') or '')
            or str(getattr(jf_config, 'UNIFIED_COMBAT_NN_PATH', '') or '')
            or str(getattr(jf_config, 'P30_MLP_SOKO_PATH', '') or '')
            or str(getattr(jf_config, 'P30_MLP_PRE_PATH', '') or '')
        )
    else:
        path = (
            str(getattr(jf_config, 'UNIFIED_COMBAT_NN_PATH', '') or '')
            or str(getattr(jf_config, 'P30_MLP_PRE_PATH', '') or '')
        )
    if not path:
        return None
    return get_cached_model(path)


class UnifiedCombatController:
    """Single clean combat selector replacing stacked fight_heur/TE2/MLP override gates."""

    def __init__(self, mode: str) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f'Invalid UNIFIED_COMBAT_MODE={mode!r}; expected one of {sorted(VALID_MODES)}')
        self.mode = mode

    def choose(
        self,
        agent: Any,
        monsters: List[Tuple],
        actions: List[Tuple[float, Tuple]],
        *,
        allow_attack_all: bool = False,
    ) -> Tuple[float, Tuple, List[Tuple[float, Tuple]]]:
        """Select `(priority, best_action, actions)` for the current `fight2` turn."""
        priority, best_action = max(actions, key=lambda x: x[0])
        if not actions or not monsters:
            return priority, best_action, actions

        from .tactical_engine_v2 import augment_candidates_v2, choose_action_v2

        hp_tr = getattr(agent, '_te2_hp_tracker', None)
        if hp_tr is None:
            hp_tr = agent._te2_hp_tracker = MonsterHPTracker()

        if self.mode == 'parity':
            in_soko = agent.current_level().dungeon_number == Level.SOKOBAN
            if jf_config.TACTICAL_ENGINE_V2 and (
                jf_config.TACTICAL_ENGINE_V2_SOKO
                or jf_config.TACTICAL_ENGINE_V2_SOKO_RESCUE
                or not in_soko
            ):
                cand_actions = augment_candidates_v2(agent, monsters, actions) if not allow_attack_all else actions
                te2_res = choose_action_v2(agent, monsters, cand_actions, hp_tracker=hp_tr)
                if te2_res is not None:
                    best_idx, _b_sc, _h_sc, dbg = te2_res
                    old_act = best_action[0] if best_action is not None else None
                    priority, best_action = cand_actions[best_idx]
                    actions = cand_actions
                    if old_act != best_action[0] and getattr(agent, '_te2_log_t', -1) != agent.blstats.time:
                        agent._te2_log_t = agent.blstats.time
                        agent.log(dbg)
            return priority, best_action, actions

        # Unified Stockfish-NNUE modes:
        in_soko = agent.current_level().dungeon_number == Level.SOKOBAN
        cand_actions = augment_candidates_v2(agent, monsters, actions) if not allow_attack_all else actions

        all_branches = self.mode in ('nnue_all', 'nnue_all_direct')
        direct_select = self.mode in ('nnue_direct', 'nnue_pure_leaf', 'nnue_all_direct')
        nn_mode = 1 if self.mode == 'nnue_pure_leaf' else 0

        if in_soko and not all_branches:
            # Keep Sokoban strictly in zero-churn rescue mode while testing Pre-Soko collapse.
            te2_res = choose_action_v2(agent, monsters, cand_actions, hp_tracker=hp_tr)
        else:
            te2_res = choose_action_v2(
                agent,
                monsters,
                cand_actions,
                hp_tracker=hp_tr,
                unified_nnue=True,
                unified_direct=direct_select,
                unified_nn_mode=nn_mode,
                unified_all_branches=all_branches,
            )

        if te2_res is not None:
            best_idx, _b_sc, _h_sc, dbg = te2_res
            old_act = best_action[0] if best_action is not None else None
            priority, best_action = cand_actions[best_idx]
            actions = cand_actions
            if old_act != best_action[0] and getattr(agent, '_te2_log_t', -1) != agent.blstats.time:
                agent._te2_log_t = agent.blstats.time
                agent.log(dbg)
        return priority, best_action, actions
