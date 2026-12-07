"""Package 31 v2 strictly player-visible 120-dim tactical combat feature schema.

Extends v1's 60 state features with:
- Block F (36 dims, indices 60..95): Explicit Top-4 Threat Slots (9 features each:
  present, dist_norm, dpt_hp_ratio, burst95_hp_ratio, speed_ratio, ttk_norm,
  ignores_elbereth, ranged_los_or_zapper, special_danger).
- Block G (16 dims, indices 96..111): Exact Escape Geometry, Tempo & Survival Kit
  (dead-end, 2-way chokepoint, outspeed_all_r3, any_faster_r2, stair_margin,
  stair_blocked_by_stalker, r2_dpt_hp, r2_burst_hp, elbereth_eff_frac_r2,
  heal_hp_budget_frac, prayer_gap_norm, prayer_failed_flag, has_excalibur,
  has_fire_res, n_monsters_r3_norm, min_dist_hostile_norm).
- Block E (8 dims, indices 112..119): Action family one-hot + projection deltas
  (zeroed out automatically when `state_only=True` for unconfounded leaf value V(s')).

Zero-peeking contract: reads ONLY public blstats, publicly seen tiles, visible
monster glyphs / static NetHack 3.6.7 species profiles, publicly unambiguous
inventory items, and public combat history.
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Sequence, Tuple

import nle.nethack as nh
import numpy as np

from .combat_physics import get_profile, hero_speed, monster_damage_stats
from .tactical_features import (
    FEATURE_CLAMP_BOUNDS,
    FEATURE_NAMES,
    PASSIVE_PARALYSIS_SPECIES,
    PublicTacticalSnapshot,
    _BOSS_OR_NEMESIS,
    _DRAINER_OR_DISENCHANTER,
    _POISON_INSTAKILL,
    _base_prefix,
    _threat_block_at,
    extract_action_features,
    extract_sim_leaf_features,
)

FEATURE_SCHEMA_VERSION_V2 = 'tactical_leaf_v2_d120'
STATE_DIM_V2 = 112
FEATURE_DIM_V2 = 120

_SLOT_FEATS = (
    'present',
    'dist_norm',
    'dpt_hp_ratio',
    'burst95_hp_ratio',
    'speed_ratio',
    'ttk_norm',
    'ignores_elbereth',
    'ranged_los',
    'special_danger',
)

FEATURE_NAMES_V2: Tuple[str, ...] = (
    FEATURE_NAMES[:60]
    + tuple(f'm{k}_{fn}' for k in range(4) for fn in _SLOT_FEATS)
    + (
        'is_dead_end',
        'is_chokepoint_2way',
        'can_outspeed_all_r3',
        'any_faster_r2',
        'turns_to_stair_norm',
        'stair_blocked_by_stalker',
        'total_r2_dpt_hp_ratio',
        'total_r2_burst_hp_ratio',
        'elbereth_eff_frac_r2',
        'heal_hp_budget_frac',
        'prayer_gap_norm',
        'prayer_failed_flag',
        'has_excalibur',
        'has_fire_res',
        'n_monsters_r3_norm',
        'min_dist_hostile_norm',
    )
    + FEATURE_NAMES[60:68]
)
assert len(FEATURE_NAMES_V2) == FEATURE_DIM_V2

FEATURE_SCHEMA_SHA256_V2 = hashlib.sha256(
    (FEATURE_SCHEMA_VERSION_V2 + ':' + ','.join(FEATURE_NAMES_V2)).encode('utf-8')
).hexdigest()[:16]

_CLAMP_V2_LIST: List[Tuple[float, float]] = list(FEATURE_CLAMP_BOUNDS[:60].tolist())
for _k in range(4):
    _CLAMP_V2_LIST.extend([
        (0.0, 1.0),   # present
        (0.0, 1.0),   # dist_norm
        (0.0, 3.0),   # dpt_hp_ratio
        (0.0, 4.0),   # burst95_hp_ratio
        (0.0, 3.0),   # speed_ratio
        (0.0, 1.5),   # ttk_norm
        (0.0, 1.0),   # ignores_elbereth
        (0.0, 1.0),   # ranged_los
        (0.0, 1.0),   # special_danger
    ])
_CLAMP_V2_LIST.extend([
    (0.0, 1.0),   # is_dead_end
    (0.0, 1.0),   # is_chokepoint_2way
    (0.0, 1.0),   # can_outspeed_all_r3
    (0.0, 1.0),   # any_faster_r2
    (0.0, 2.0),   # turns_to_stair_norm
    (0.0, 1.0),   # stair_blocked_by_stalker
    (0.0, 5.0),   # total_r2_dpt_hp_ratio
    (0.0, 6.0),   # total_r2_burst_hp_ratio
    (0.0, 1.0),   # elbereth_eff_frac_r2
    (0.0, 3.0),   # heal_hp_budget_frac
    (0.0, 3.0),   # prayer_gap_norm
    (0.0, 1.0),   # prayer_failed_flag
    (0.0, 1.0),   # has_excalibur
    (0.0, 1.0),   # has_fire_res
    (0.0, 1.5),   # n_monsters_r3_norm
    (0.0, 1.0),   # min_dist_hostile_norm
])
_CLAMP_V2_LIST.extend(FEATURE_CLAMP_BOUNDS[60:68].tolist())
FEATURE_CLAMP_BOUNDS_V2 = np.array(_CLAMP_V2_LIST, dtype=np.float32)
assert FEATURE_CLAMP_BOUNDS_V2.shape == (FEATURE_DIM_V2, 2)

_STONING_SPECIES = frozenset({'cockatrice', 'chickatrice', 'Medusa'})
_HEAL_POTION_HP = {
    'healing': 24.0,
    'extra healing': 55.0,
    'full healing': 200.0,
}


def clamp_features_v2(X: np.ndarray) -> np.ndarray:
    lo = FEATURE_CLAMP_BOUNDS_V2[:, 0]
    hi = FEATURE_CLAMP_BOUNDS_V2[:, 1]
    return np.clip(X, lo, hi).astype(np.float32, copy=False)


def _extract_hero_kit_v2(agent) -> Tuple[float, float, float, float, float, float]:
    """Return strictly public (h_spd, heal_hp_budget_frac, prayer_gap_norm, prayer_failed, has_excal, has_fire_res)."""
    bl = agent.blstats
    max_hp = float(max(1, int(getattr(bl, 'max_hitpoints', 1))))
    try:
        h_spd = float(max(6.0, hero_speed(agent)))
    except Exception:  # noqa: BLE001
        h_spd = 18.0 if getattr(agent, '_fast_intrinsic', False) else 12.0

    heal_hp = 0.0
    has_excal = 0.0
    inv = getattr(agent, 'inventory', None)
    items = getattr(inv, 'items', None) or ()
    for it in items:
        text = str(getattr(it, 'text', '') or '')
        if 'Excalibur' in text:
            has_excal = 1.0
        cat = getattr(it, 'category', None)
        if cat == nh.POTION_CLASS and callable(getattr(it, 'is_unambiguous', None)) and it.is_unambiguous():
            oname = getattr(getattr(it, 'object', None), 'name', None)
            if oname in _HEAL_POTION_HP:
                cnt = int(getattr(it, 'count', 1) or 1)
                heal_hp += min(max_hp, _HEAL_POTION_HP[oname]) * cnt
    heal_frac = min(3.0, heal_hp / max_hp)

    turn = int(getattr(bl, 'time', 0))
    last_pray = getattr(agent, 'last_prayer_time', None)
    if last_pray is None:
        last_pray = getattr(agent, '_last_prayer_time', -1000)
    try:
        gap = max(0, turn - int(last_pray))
    except Exception:  # noqa: BLE001
        gap = 1000
    prayer_gap_norm = min(3.0, gap / 1000.0)
    prayer_failed = 1.0 if getattr(agent, 'prayer_failed', False) else 0.0

    ch = getattr(agent, 'character', None)
    known_intr = set()
    if ch is not None and callable(getattr(ch, 'known_passive_intrinsics', None)):
        try:
            known_intr = set(ch.known_passive_intrinsics())
        except Exception:  # noqa: BLE001
            known_intr = set()
    logged_intr = set(getattr(agent, '_intrinsics_logged', ()))
    has_fire_res = 1.0 if ('fire resistance' in known_intr or 'fire resistance' in logged_intr) else 0.0
    return h_spd, heal_frac, prayer_gap_norm, prayer_failed, has_excal, has_fire_res


def _fill_blocks_fg(
    row: np.ndarray,
    *,
    py: int,
    px: int,
    hp: float,
    free_neighbors: int,
    dist_escape_stair: float,
    h_spd: float,
    melee_dpt: float,
    has_poison_res: bool,
    has_reflection: bool,
    heal_frac: float,
    prayer_gap_norm: float,
    prayer_failed: float,
    has_excal: float,
    has_fire_res: float,
    mon_records: Sequence[Tuple[int, int, str, float, float, float, float, bool, bool, float, bool]],
) -> None:
    """Populate Block F (60..95) and Block G (96..111) in-place from normalized monster records.

    Each mon_record is:
      (my, mx, mname, m_speed, dpt_eff, burst95, rem_hp, respects_elb, is_stalker, ranged_dpt, ranged_los)
    """
    hp_safe = max(1.0, float(hp))
    melee_safe = max(2.0, float(melee_dpt))

    scored: List[Tuple[float, Tuple[float, ...]]] = []
    max_spd_r3 = 0.0
    any_faster_r2 = 0.0
    stair_blocked_stalker = 0.0
    r2_dpt = 0.0
    r2_burst = 0.0
    r2_cnt = 0
    r2_elb_resp = 0
    r3_cnt = 0
    min_dist = 12

    for my, mx, mname, m_spd, dpt_eff, b95, rem_hp, resp_elb, is_stalk, r_dpt, r_los in mon_records:
        d = max(abs(my - py), abs(mx - px))
        if d < min_dist:
            min_dist = d
        if d <= 3:
            r3_cnt += 1
            if m_spd > max_spd_r3:
                max_spd_r3 = m_spd
        if d <= 2:
            r2_cnt += 1
            r2_dpt += dpt_eff
            r2_burst += b95
            if resp_elb:
                r2_elb_resp += 1
            if m_spd > h_spd:
                any_faster_r2 = 1.0
        if d <= 1 and is_stalk:
            stair_blocked_stalker = 1.0

        ign_elb = 0.0 if resp_elb else 1.0
        ranged_flag = 1.0 if (r_los or (r_dpt > 0.0 and d <= 8)) else 0.0
        spec_danger = 1.0 if (
            (not has_poison_res and mname in _POISON_INSTAKILL)
            or (mname in PASSIVE_PARALYSIS_SPECIES)
            or (mname in _STONING_SPECIES)
            or (mname in _DRAINER_OR_DISENCHANTER)
            or (mname in _BOSS_OR_NEMESIS)
            or (is_stalk and d <= 2)
        ) else 0.0

        priority = ((2.0 if d <= 1 else 1.0) * (dpt_eff + 0.6 * r_dpt + 8.0 * spec_danger + 4.0 * ign_elb + 1.0)) / (
            1.0 + 0.45 * max(0, d - 1)
        )
        slot_vec = (
            1.0,
            min(12.0, float(d)) / 12.0,
            min(3.0, dpt_eff / hp_safe),
            min(4.0, b95 / hp_safe),
            min(3.0, m_spd / max(1.0, h_spd)),
            min(1.5, (max(0.0, rem_hp) / melee_safe) / 10.0),
            ign_elb,
            ranged_flag,
            spec_danger,
        )
        scored.append((priority, slot_vec))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    row[60:96] = 0.0
    for k in range(min(4, len(scored))):
        row[60 + k * 9:60 + (k + 1) * 9] = scored[k][1]

    row[96] = 1.0 if free_neighbors <= 1 else 0.0
    row[97] = 1.0 if free_neighbors == 2 else 0.0
    row[98] = 1.0 if (r3_cnt == 0 or h_spd > max_spd_r3) else 0.0
    row[99] = any_faster_r2
    row[100] = min(2.0, max(0.0, float(dist_escape_stair)) / 10.0)
    row[101] = stair_blocked_stalker
    row[102] = min(5.0, r2_dpt / hp_safe)
    row[103] = min(6.0, r2_burst / hp_safe)
    row[104] = (r2_elb_resp / float(r2_cnt)) if r2_cnt > 0 else 1.0
    row[105] = heal_frac
    row[106] = prayer_gap_norm
    row[107] = prayer_failed
    row[108] = has_excal
    row[109] = has_fire_res
    row[110] = min(1.5, r3_cnt / 10.0)
    row[111] = min(12.0, float(min_dist)) / 12.0


def extract_action_features_v2(
    agent,
    snap: PublicTacticalSnapshot,
    actions: Sequence[tuple],
) -> np.ndarray:
    """Extract (K, 120) float32 v2 feature matrix for K fight2 candidate action tuples."""
    k = len(actions)
    if k == 0:
        return np.zeros((0, FEATURE_DIM_V2), dtype=np.float32)

    v1 = extract_action_features(snap, actions)  # (K, 68)
    out = np.zeros((k, FEATURE_DIM_V2), dtype=np.float32)
    out[:, :60] = v1[:, :60]
    out[:, 112:120] = v1[:, 60:68]

    h_spd, heal_frac, prayer_gap_norm, prayer_failed, has_excal, has_fire_res = _extract_hero_kit_v2(agent)
    ac = int(snap.ac)
    res_set = set()
    if snap.has_poison_res:
        res_set.add('poison')
    if has_fire_res > 0.5:
        res_set.add('fire')
    if snap.has_reflection:
        res_set.add('reflection')

    # Precompute static species physics once per visible monster
    res_frozen = frozenset(res_set)
    mon_records = []
    for m in snap.monsters:
        prof = get_profile(m.mname)
        m_spd = float(prof.speed if prof is not None else max(3, m.mmove))
        if prof is not None:
            dpt_s, b95_s, _spec = monster_damage_stats(
                m.mname, hero_ac=ac, h_speed=h_spd, resists=res_frozen,
            )
            dpt_eff = float(dpt_s)
            b95 = float(b95_s)
            r_dpt = 0.0
            for atype, dtype, n_d, s_d in getattr(prof, 'attacks', ()):
                if atype in ('GAZE', 'BREA', 'SPIT', 'MAGC') and n_d > 0 and s_d > 0:
                    r_dpt += 0.5 * n_d * (s_d + 1) * (m_spd / max(1.0, h_spd))
        else:
            dpt_eff = float(m.dpt)
            b95 = float(m.dpt) * 1.6
            r_dpt = 0.0
        r_los = bool(
            (m.is_zapper and not snap.has_reflection)
            or (m.mname == 'pyrolisk' and snap.pyrolisk_gaze_exposed)
            or (r_dpt > 0.0)
        )
        mon_records.append((
            m.y, m.x, m.mname, m_spd, dpt_eff, b95, float(m.avg_hp),
            not m.ignores_elbereth, m.is_stalker, r_dpt, r_los,
        ))

    for i, act in enumerate(actions):
        py, px = snap.y, snap.x
        if act[0] == 'move' and len(act) >= 3:
            py = snap.y + int(act[1])
            px = snap.x + int(act[2])
        fn = int(round(float(out[i, 28]) * 8.0))
        d_st = float(out[i, 27]) * 20.0
        _fill_blocks_fg(
            out[i],
            py=py, px=px, hp=float(snap.hp),
            free_neighbors=fn, dist_escape_stair=d_st,
            h_spd=h_spd, melee_dpt=float(snap.est_melee_dpt),
            has_poison_res=snap.has_poison_res, has_reflection=snap.has_reflection,
            heal_frac=heal_frac, prayer_gap_norm=prayer_gap_norm,
            prayer_failed=prayer_failed, has_excal=has_excal, has_fire_res=has_fire_res,
            mon_records=mon_records,
        )

    return clamp_features_v2(out)


def extract_sim_leaf_features_v2(
    agent,
    snap: PublicTacticalSnapshot,
    leaf_states: Sequence,
    ctx,
) -> np.ndarray:
    """Project K 4-ply simulated TE2 SimStates into (K, 120) state-only v2 feature vectors.

    Zero-peeking: uses ONLY the root PublicTacticalSnapshot, public hero kit,
    and simulated 4-ply leaf coordinates, HP, Elbereth, and surviving monsters.
    Block E (112..119) is strictly zeroed to match state_only=True v2 MLPs.
    """
    k = len(leaf_states)
    if k == 0:
        return np.zeros((0, FEATURE_DIM_V2), dtype=np.float32)

    v1 = extract_sim_leaf_features(snap, leaf_states, ctx)  # (K, 68)
    out = np.zeros((k, FEATURE_DIM_V2), dtype=np.float32)
    out[:, :60] = v1[:, :60]

    h_spd, heal_frac, prayer_gap_norm, prayer_failed, has_excal, has_fire_res = _extract_hero_kit_v2(agent)
    mon_statics = ctx.mon_statics
    zapper_names = {m.mname for m in snap.monsters if m.is_zapper}
    opaque = ctx.opaque

    for i, st in enumerate(leaf_states):
        py, px = int(st.hy), int(st.hx)
        hp_leaf = max(0.0, float(st.hp))
        eff_h_spd = float(max(1.0, ctx.h_speed * getattr(st, 'h_speed_mult', 1.0)))
        fn = int(round(float(out[i, 28]) * 8.0))
        d_st = float(out[i, 27]) * 20.0

        mon_records = []
        for my, mx, m_idx, rem_hp, _en, dis_t in st.monsters:
            ms = mon_statics[m_idx]
            m_spd = float(ms.speed * (0.67 if dis_t == -2 else 1.0))
            spd_r = m_spd / eff_h_spd
            dpt_eff = float(ms.exp_dmg_act * spd_r)
            if dis_t > 0:
                dpt_eff *= 0.25
            b95 = float(ms.burst95_act * max(1.0, math.ceil(spd_r)))
            r_dpt = 0.0 if dis_t == -1 else float(ms.ranged_dmg_act * spd_r)
            dy, dx = my - py, mx - px
            d = max(abs(dy), abs(dx))
            r_los = False
            if ms.name in zapper_names and not snap.has_reflection and d <= 8:
                if dy == 0 or dx == 0 or abs(dy) == abs(dx):
                    r_los = True
            elif ms.is_pyrolisk and d <= 8:
                if opaque is None:
                    r_los = True
                else:
                    from .public_threat import couldsee_clear_path
                    if couldsee_clear_path(opaque, (my, mx), (py, px)):
                        r_los = True
            elif r_dpt > 0.0 and d <= 8:
                r_los = True

            mon_records.append((
                my, mx, ms.name, m_spd, dpt_eff, b95, float(rem_hp),
                bool(ms.respects_elbereth), bool(ms.is_stalker), r_dpt, r_los,
            ))

        _fill_blocks_fg(
            out[i],
            py=py, px=px, hp=hp_leaf,
            free_neighbors=fn, dist_escape_stair=d_st,
            h_spd=eff_h_spd, melee_dpt=float(ctx.melee_dmg),
            has_poison_res=snap.has_poison_res, has_reflection=snap.has_reflection,
            heal_frac=heal_frac, prayer_gap_norm=prayer_gap_norm,
            prayer_failed=prayer_failed, has_excal=has_excal, has_fire_res=has_fire_res,
            mon_records=mon_records,
        )

    return clamp_features_v2(out)
