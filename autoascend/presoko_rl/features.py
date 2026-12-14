"""Strictly public 36-dim state representation for Pre-Sokoban Macro RL."""
from __future__ import annotations

import hashlib
import math
from typing import Tuple

import nle.nethack as nh
import numpy as np

from .. import combat
from ..glyph import G, Hunger
from ..item import flatten_items
from ..level import Level

PRESOKO_SCHEMA_VERSION = 'presoko_macro_rl_v1_d36'

PRESOKO_FEAT_NAMES: Tuple[str, ...] = (
    # Hero vitals (8)
    'xl_norm',
    'depth_norm',
    'in_mines',
    'hp_frac',
    'max_hp_norm',
    'ac_norm',
    'hunger_norm',
    'turn_norm',
    # Prayer & alignment state (8)
    'prayer_gap_norm',
    'rnz350_fail_prob',
    'prayer_count_norm',
    'prayer_failed',
    'dw_killed_norm',
    'chaotic_kills_norm',
    'exact_align_est_norm',
    'timeout_reset_known',
    # Local threats & safety (7)
    'h_r1_norm',
    'h_r3_norm',
    'h_r6_norm',
    'fastest_h6_spd_norm',
    'has_ignorer_r6',
    'on_elbereth',
    'can_engrave',
    # Kit & progression (9)
    'has_excal',
    'has_plain_lsword',
    'has_pick',
    'has_mithril',
    'carried_food_norm',
    'heal_pots_norm',
    'atk_wands_norm',
    'fountain_known',
    'oracle_known',
    # Progress & stagnation (4)
    'turns_since_xl_norm',
    'mines_turns_norm',
    'dips_tried_norm',
    'hunger_margin_norm',
)

PRESOKO_FEAT_DIM = len(PRESOKO_FEAT_NAMES)
assert PRESOKO_FEAT_DIM == 36

PRESOKO_SCHEMA_SHA256 = hashlib.sha256(
    (PRESOKO_SCHEMA_VERSION + ':' + ','.join(PRESOKO_FEAT_NAMES)).encode('utf-8')
).hexdigest()[:16]

_PASSIVE_SESSILE = frozenset((
    'brown mold', 'yellow mold', 'green mold', 'red mold',
    'shrieker', 'floating eye', 'acid blob', 'gas spore', 'lichen',
))
_HEAL_POTIONS = frozenset(('healing', 'extra healing', 'full healing'))
_ATK_WANDS = frozenset(('death', 'fire', 'cold', 'lightning', 'magic missile', 'striking', 'sleep'))

# Precompute exact NetHack 3.6.7 rnd.c rnz(350) tail probabilities for gap in [0, 2400].
_RNZ_K_PROBS = ((1, 3.0 / 4.0), (2, 3.0 / 16.0), (3, 3.0 / 64.0), (4, 3.0 / 256.0), (5, 1.0 / 256.0))
_RNZ_U = np.arange(1000, dtype=np.int64)


def exact_rnz350_major_fail_prob(gap: float) -> float:
    """Exact NetHack 3.6.7 P(rnz(350) > gap + 200) for major-trouble prayer (pray.c:1220,1819)."""
    if gap <= 0.0:
        return 1.0
    T = int(gap) + 200
    if T >= 3500:
        return 0.0
    pf = 0.0
    for k, pk in _RNZ_K_PROBS:
        lo = (350 * 1000 * k) // 1000
        hi = (350 * 1999 * k) // 1000
        if T < lo:
            pf += 0.5 * pk
        elif T < hi:
            vals = (350 * (1000 + _RNZ_U) * k) // 1000
            pf += 0.5 * pk * float(np.mean(vals > T))
    # Also handle the downward branch (x = 350*1000 // tmp <= 350) when T < 350
    if T < 350:
        for k, pk in _RNZ_K_PROBS:
            vals = (350 * 1000) // ((1000 + _RNZ_U) * k)
            pf += 0.5 * pk * float(np.mean(vals > T))
    return float(min(1.0, max(0.0, pf)))


def extract_presoko_features(
    agent,
    *,
    chaotic_kills: int = 0,
    exact_align_est: int = 0,
    turns_since_xl: int = 0,
    mines_turns: int = 0,
    dips_tried: int = 0,
    prayer_count: int = 0,
) -> np.ndarray:
    """Extract strictly public 36-dim float32 feature vector for Pre-Sokoban Macro RL."""
    bl = agent.blstats
    turn = int(getattr(bl, 'time', 0))
    xl = int(getattr(bl, 'experience_level', 1))
    depth = int(getattr(bl, 'depth', 1))
    hp = int(getattr(bl, 'hitpoints', 1))
    max_hp = max(1, int(getattr(bl, 'max_hitpoints', 1)))
    ac = int(getattr(bl, 'armor_class', 10))
    hunger = int(getattr(bl, 'hunger_state', 1))
    y0, x0 = int(bl.y), int(bl.x)

    lv = agent.current_level()
    dnum = int(getattr(lv, 'dungeon_number', 0))
    in_mines = 1.0 if dnum == Level.GNOMISH_MINES else 0.0

    # Prayer & alignment
    lpt = getattr(agent, 'last_prayer_turn', None)
    zero_t = getattr(agent, '_prayer_timeout_zero_turn', None)
    timeout_reset = bool(zero_t is not None and (lpt is None or int(lpt) < int(zero_t)))
    if lpt is None:
        gap = float(max(0, turn))
        p_rnz = 0.0 if turn > 100 else 1.0
    elif timeout_reset:
        gap = 2000.0
        p_rnz = 0.0
    else:
        gap = float(max(0, turn - int(lpt)))
        p_rnz = exact_rnz350_major_fail_prob(gap)
    pf = 1.0 if getattr(agent, 'prayer_failed', False) else 0.0
    gl = getattr(agent, 'global_logic', None)
    dive = getattr(gl, 'dive', None) if gl is not None else None
    dw_killed = int(getattr(dive, '_dwarves_killed', 0)) if dive is not None else 0

    # Local mobile threats & safety
    h1 = 0
    h3 = 0
    h6 = 0
    fastest_spd = 0.0
    has_ignorer = 0.0
    pm = getattr(getattr(agent, 'monster_tracker', None), 'peaceful_monster_mask', None)
    for m in agent.get_visible_monsters():
        my, mx, mon = int(m[1]), int(m[2]), m[3]
        if (my, mx) == (y0, x0):
            continue
        if pm is not None and pm[my, mx]:
            continue
        d = max(abs(my - y0), abs(mx - x0))
        if d > 6:
            continue
        mname = getattr(mon, 'mname', '')
        mmove = float(getattr(mon, 'mmove', 12))
        if mname in _PASSIVE_SESSILE or mname in combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS or mmove <= 3:
            continue
        h6 += 1
        if d <= 3:
            h3 += 1
        if d <= 1:
            h1 += 1
        if mmove > fastest_spd:
            fastest_spd = mmove
        if dive is not None and dive._ignores_elbereth(mon):
            has_ignorer = 1.0

    inv = getattr(agent, 'inventory', None)
    on_elb = 1.0 if (getattr(inv, 'engraving_below_me', '') or '').lower() == 'elbereth' else 0.0
    can_eng = 1.0 if (callable(getattr(agent, 'can_engrave', None)) and agent.can_engrave()) else 0.0

    # Kit & progression
    has_excal = 0.0
    has_plain_ls = 0.0
    has_pick = 0.0
    has_mithril = 0.0
    heal_pots = 0
    atk_wands = 0
    all_items = list(flatten_items(getattr(inv, 'items', None) or ())) if inv is not None else []
    for it in all_items:
        txt = str(getattr(it, 'text', '') or '')
        low = txt.lower()
        cnt = int(getattr(it, 'count', 1) or 1)
        if 'Excalibur' in txt:
            has_excal = 1.0
        if 'pick-axe' in low or 'mattock' in low:
            has_pick = 1.0
        if 'mithril-coat' in low:
            has_mithril = 1.0
        unamb = bool(callable(getattr(it, 'is_unambiguous', None)) and it.is_unambiguous())
        oname = getattr(getattr(it, 'object', None), 'name', '') if unamb else ''
        if unamb and oname == 'long sword' and 'Excalibur' not in txt and not getattr(it, 'artifact', False):
            has_plain_ls = 1.0
        cat = getattr(it, 'category', None)
        if cat == nh.POTION_CLASS and oname in _HEAL_POTIONS:
            heal_pots += cnt
        elif cat == nh.WAND_CLASS and oname in _ATK_WANDS and not (inv is not None and inv.is_known_empty(it)):
            atk_wands += 1

    carried_nut = float(inv.carried_nutrition()) if (inv is not None and callable(getattr(inv, 'carried_nutrition', None))) else 0.0

    # Known fountain on any visited main-dungeon level & Oracle known
    fountain_known = 0.0
    levels = getattr(agent, 'levels', None) or {}
    for k, lv_i in levels.items():
        if isinstance(k, tuple) and k[0] == Level.DUNGEONS_OF_DOOM:
            objs = getattr(lv_i, 'objects', None)
            if objs is not None and np.isin(objs, list(G.FOUNTAIN)).any():
                fountain_known = 1.0
                break
    oracle_known = 1.0 if (gl is not None and getattr(gl, 'oracle_level', None) is not None) else 0.0

    # Hunger margin estimate (positive = safe, near 0 = approaching faint/starve)
    if hunger == Hunger.WEAK and callable(getattr(agent, 'uhunger_weak_estimate', None)):
        est = agent.uhunger_weak_estimate()
        hunger_margin = float(est) / 50.0 if est is not None else 0.5
    elif hunger >= Hunger.FAINTING and callable(getattr(agent, 'uhunger_estimate', None)):
        est = agent.uhunger_estimate()
        con = int(getattr(bl, 'constitution', 16))
        death_line = -(100 + 10 * con)
        if est is not None:
            hunger_margin = float(est - death_line) / float(-death_line)
        else:
            since = getattr(agent, '_fainting_since', None)
            elapsed = max(0, turn - int(since)) if since is not None else 0
            hunger_margin = float(-death_line - elapsed) / float(-death_line)
    else:
        hunger_margin = 1.0

    vec = np.array([
        np.clip(xl / 12.0, 0.0, 2.0),
        np.clip(depth / 10.0, 0.0, 2.0),
        in_mines,
        np.clip(hp / float(max_hp), 0.0, 1.2),
        np.clip(max_hp / 100.0, 0.0, 2.0),
        np.clip(ac / 10.0, -2.5, 1.5),
        np.clip(hunger / 5.0, 0.0, 1.2),
        np.clip(turn / 20000.0, 0.0, 2.5),

        np.clip(gap / 1500.0, 0.0, 2.0),
        np.clip(p_rnz, 0.0, 1.0),
        np.clip(prayer_count / 10.0, 0.0, 2.5),
        pf,
        np.clip(dw_killed / 4.0, 0.0, 2.0),
        np.clip(chaotic_kills / 20.0, 0.0, 2.5),
        np.clip(exact_align_est / 30.0, -1.5, 2.0),
        1.0 if timeout_reset else 0.0,

        np.clip(h1 / 3.0, 0.0, 2.0),
        np.clip(h3 / 5.0, 0.0, 2.0),
        np.clip(h6 / 6.0, 0.0, 2.0),
        np.clip(fastest_spd / 18.0, 0.0, 2.0),
        has_ignorer,
        on_elb,
        can_eng,

        has_excal,
        has_plain_ls,
        has_pick,
        has_mithril,
        np.clip(carried_nut / 1000.0, 0.0, 2.5),
        np.clip(heal_pots / 3.0, 0.0, 2.0),
        np.clip(atk_wands / 3.0, 0.0, 2.0),
        fountain_known,
        oracle_known,

        np.clip(turns_since_xl / 4000.0, 0.0, 2.5),
        np.clip(mines_turns / 1500.0, 0.0, 2.0),
        np.clip(dips_tried / 8.0, 0.0, 2.0),
        np.clip(hunger_margin, -0.5, 1.5),
    ], dtype=np.float32)
    return vec
