"""Gen-2 Exact-Physics 4-Ply Beam-Expectimax Tactical Combat Engine (TacticalEngineV2).

Stockfish-inspired tactical search for NetHack 3.6.7 (100% public observations):
- Uses exact NetHack 3.6.7 monster attack dice, speed, AC, and resistances (combat_physics.py)
- Uses persistent public-observation monster HP estimates (monster_hp_tracker.py)
- Simulates true 12-tick NetHack energy-clock movement & attack cadence (exact speed-18 kiting)
- Full multi-ply action continuations (melee, ranged, wand zap, 8-dir legal movement,
  corridor chokepoint pulling, dust/burn Elbereth, waiting on Elbereth, and stair escape)
- Tail-risk burst survival evaluation (penalizes 95th-percentile 1-turn burst deaths,
  especially when a safe prayer is available)
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import nle.nethack as nh
import numpy as np

from .. import jf_config
from ..glyph import G, MON
from ..level import Level
from .combat_physics import (
    can_step_legal,
    clear_ray,
    get_profile,
    hero_melee_damage,
    hero_ranged_damage,
    hero_resistances,
    hero_speed,
    monster_damage_stats,
    walkable_degree,
)
from .monster_hp_tracker import MonsterHPTracker
from .public_threat import couldsee_clear_path
try:
    from . import _fasttactical as _FT
except Exception:
    _FT = None

_DIRS8: Tuple[Tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)

_M2_STALK = 0x01000000
_PASSIVE_ONLY_RANGED = frozenset({'floating eye', 'gas spore', 'blue jelly', 'spotted jelly', 'ochre jelly'})
_CANCELLABLE_THREATS = frozenset({
    'pyrolisk', 'cockatrice', 'chickatrice', 'fire elemental',
    'floating eye', 'gelatinous cube', 'black pudding', 'brown pudding',
    'mountain nymph', 'wood nymph', 'water nymph',
    'vampire', 'vampire lord', 'wraith',
    'shocking sphere', 'flaming sphere', 'freezing sphere',
})
_SOKO_APEX_THREATS = frozenset({
    'pyrolisk', 'cockatrice', 'chickatrice', 'fire elemental',
    'leocrotta', 'mumak', 'ogre lord', 'troll', 'rock troll', 'ice troll',
    'water troll', 'black pudding', 'minotaur', 'mind flayer',
    'master mind flayer', 'Elvenking', 'elf-lord', 'floating eye',
    'gelatinous cube', 'black unicorn', 'winged gargoyle',
})


def _build_glyph_lut(glyph_set) -> np.ndarray:
    mx = max((int(g) for g in glyph_set), default=0) + 1
    lut = np.zeros(max(mx, 6144), dtype=bool)
    for g in glyph_set:
        ig = int(g)
        if 0 <= ig < len(lut):
            lut[ig] = True
    return lut


_DOOR_LUT = _build_glyph_lut(G.DOORS)
_CLOSED_DOOR_LUT = _build_glyph_lut(G.DOOR_CLOSED)
_WALL_OR_CLOSED_LUT = _build_glyph_lut(G.WALL | G.DOOR_CLOSED)
_RAY_WAND_SET = frozenset(('fire', 'cold', 'lightning', 'magic missile', 'sleep', 'death', 'teleportation'))
_TRANSPARENT_LUT = _build_glyph_lut(G.FLOOR | G.STAIR_UP | G.STAIR_DOWN | G.TRAPS)
_BOULDER_LUT = _build_glyph_lut(G.BOULDER)
_STAIR_UP_LUT = _build_glyph_lut(G.STAIR_UP)
_STAIR_DOWN_LUT = _build_glyph_lut(G.STAIR_DOWN)


def _precompute_deg_map(walkable: np.ndarray, boulders: Optional[np.ndarray]) -> np.ndarray:
    """Vectorized 8-neighbor walkable degree map (replaces ~1500 Python walkable_degree calls/turn)."""
    free = (walkable & ~boulders).astype(np.int8) if boulders is not None else walkable.astype(np.int8)
    H, W = free.shape
    p = np.zeros((H + 2, W + 2), dtype=np.int8)
    p[1:H + 1, 1:W + 1] = free
    return (
        p[0:H, 0:W] + p[0:H, 1:W + 1] + p[0:H, 2:W + 2]
        + p[1:H + 1, 0:W] + p[1:H + 1, 2:W + 2]
        + p[2:H + 2, 0:W] + p[2:H + 2, 1:W + 1] + p[2:H + 2, 2:W + 2]
    )


@dataclass(frozen=True)
class MonStatic:
    """Static per-decision physical profile of a single tracked hostile monster."""
    name: str
    speed: float
    ac: int
    level: int
    exp_dmg_act: float      # Expected melee damage per single monster action
    burst95_act: float      # Conservative 95th-pct melee burst per single action
    special_act: float      # Equivalent HP danger per action (poison/stone/drain/blind/engulf)
    ranged_dmg_act: float   # Expected ranged/gaze damage per action when non-adjacent in LOS
    ranged_burst_act: float
    respects_elbereth: bool
    is_stalker: bool
    is_feye: bool
    is_spore: bool
    is_pyrolisk: bool
    resists: frozenset
    max_hp: float
    is_cancellable: bool = False


@dataclass(frozen=True)
class SimContext:
    """Read-only board & hero physics context shared across a single 4-ply search."""
    H: int
    W: int
    walkable: np.ndarray
    doors: np.ndarray
    boulders: Optional[np.ndarray]
    objects: np.ndarray
    h_speed: float
    hp_max: float
    melee_dmg: float
    ranged_dmg: float
    ranged_range: int
    ammo_count: int
    can_ranged: bool
    can_engrave: bool
    engrave_prob: float       # 1.0 for burn/marker, 0.72 for dust
    pray_ok: bool
    in_soko: bool
    stairs_dist: Optional[np.ndarray]   # BFS distance to nearest usable stairs, or None
    usable_stairs_mask: Optional[np.ndarray]
    zoo_choke_wall_x: Optional[int]     # If set (e.g. 48 on Soko 4:1), heavily penalize x <= wall_x
    mon_statics: Tuple[MonStatic, ...]
    # Best available offensive wand summary for multi-ply continuation (optional)
    best_wand_name: str = ''
    best_wand_dmg: float = 0.0
    best_wand_cost: float = 12.0
    deg_map: Optional[np.ndarray] = None
    opaque: Optional[np.ndarray] = None
    avail_wands: Tuple[str, ...] = ()
    soko_zoo_v1: bool = False


@dataclass(slots=True)
class SimState:
    """Compact mutable/copyable search node state."""
    hy: int
    hx: int
    hp: float
    p_dead: float
    elbereth: float
    escaped: bool
    resource_cost: float
    # Tuple of (my, mx, m_idx, rem_hp, energy, disabled_turns)
    # disabled_turns: >0 asleep turns, -1 canceled (specials/ranged off), -2 slowed (0.67x speed)
    monsters: Tuple[Tuple[int, int, int, float, float, int], ...]
    root_killed_dmg: float = 0.0
    root_kills: int = 0
    h_speed_mult: float = 1.0


def _wand_effect(wand_name: str, mon_resists: frozenset, mname: str) -> Tuple[float, int, float]:
    """Return (expected_damage, disable_code, resource_cost) of zapping wand_name at a monster."""
    nm = (wand_name or '').lower()
    if nm == 'death':
        if 'undead' in mon_resists or 'demon' in mon_resists or 'zombie' in mname or 'vampire' in mname or 'mummy' in mname:
            return (0.0, 0, 18.0)
        if (jf_config.P35_WAVE_A_V1 or jf_config.COMBAT_SURVIVAL_V1) and any(
            k in mname for k in ('wraith', 'lich', 'ghost', 'shade', 'wight', 'skeleton', 'golem', 'demon', 'devil', 'imp', 'quasit', 'homunculus', 'manes', 'succubus', 'incubus', 'erinys', 'balrog', 'nalfeshnee', 'hezrou', 'vrock', 'marilith', 'pit fiend')
        ):
            return (0.0, 0, 18.0)
        return (999.0, 0, 18.0)
    if nm == 'teleportation':
        return (999.0, 0, 15.0)
    if nm == 'fire':
        return (0.0 if 'fire' in mon_resists else 21.0, 0, 10.0)
    if nm == 'cold':
        if 'cold' in mon_resists:
            return (0.0, 0, 10.0)
        return (32.0 if mname == 'fire elemental' else 21.0, 0, 10.0)
    if nm == 'lightning':
        elec_res = ('elec' in mon_resists) or ((jf_config.P35_WAVE_A_V1 or jf_config.COMBAT_SURVIVAL_V1) and 'shock' in mon_resists)
        return (0.0 if elec_res else 21.0, 0, 10.0)
    if nm == 'striking':
        return (13.0, 0, 7.5)
    if nm == 'magic missile':
        return (7.5, 0, 7.5)
    if nm == 'sleep':
        if 'sleep' in mon_resists:
            return (0.0, 0, 8.0)
        return (0.0, 6, 8.0)
    if nm == 'cancellation':
        if mname in _CANCELLABLE_THREATS:
            return (0.0, -1, 9.0)
        return (0.0, 0, 12.0)
    if nm == 'slow monster':
        return (0.0, -2, 8.0)
    if nm == 'digging':
        return (0.0, 0, 20.0)
    return (12.0, 0, 11.0)


def _burst_death_prob(hp_before: float, mean_dmg: float, burst95_dmg: float) -> float:
    """Smooth probability of dying from a single turn's damage distribution (mean, p95)."""
    if hp_before <= 0.0:
        return 1.0
    if burst95_dmg <= 0.0:
        return 0.0
    if mean_dmg >= hp_before:
        # Mean alone kills or nearly kills us
        excess = (mean_dmg - hp_before) / max(3.0, 0.35 * mean_dmg)
        return min(0.99, 0.55 + 0.44 * math.tanh(excess))
    if burst95_dmg < hp_before * 0.85:
        return 0.0
    # Interpolate tail risk cleanly between 0.85*hp and hp (where p95 >= hp means >=5% death chance!)
    sigma = max(2.0, (burst95_dmg - mean_dmg) / 1.645)
    z = (hp_before - mean_dmg) / sigma
    # Normal tail approximation: P(N(0,1) >= z) = 0.5 * erfc(z / sqrt(2))
    p = 0.5 * math.erfc(z / 1.41421356237)
    return max(0.0, min(0.99, p))


def _greedy_monster_step(
    my: int,
    mx: int,
    hy: int,
    hx: int,
    occupied: set,
    ctx: SimContext,
) -> Tuple[int, int]:
    """Advance monster 1 legal NetHack tile toward (hy, hx), avoiding occupied squares."""
    best_y, best_x = my, mx
    best_key = (max(abs(my - hy), abs(mx - hx)), abs(my - hy) + abs(mx - hx))
    for dy, dx in _DIRS8:
        ny, nx = my + dy, mx + dx
        if (ny, nx) == (hy, hx) or (ny, nx) in occupied:
            continue
        if not can_step_legal(my, mx, ny, nx, ctx.walkable, ctx.doors, ctx.boulders, ctx.H, ctx.W):
            continue
        k = (max(abs(ny - hy), abs(nx - hx)), abs(ny - hy) + abs(nx - hx))
        if k < best_key:
            best_key = k
            best_y, best_x = ny, nx
    return best_y, best_x


def simulate_ply(state: SimState, action: Tuple, ctx: SimContext) -> SimState:
    """Advance SimState by exactly 1 hero action + exact 12-tick monster energy-clock response."""
    if state.escaped or state.hp <= 0.0:
        return state

    hy, hx = state.hy, state.hx
    hp = state.hp
    p_dead = state.p_dead
    elb = state.elbereth
    escaped = False
    res_cost = state.resource_cost
    dmg_done = state.root_killed_dmg
    kills = state.root_kills
    h_speed_mult = state.h_speed_mult

    # Mutable list of monsters: [my, mx, m_idx, rem_hp, energy, disabled]
    mons = [list(m) for m in state.monsters]
    act_kind = action[0]

    # --- 1. Execute Hero Action ---
    if act_kind == 'stairs':
        # Climbing usable stairs immediately exits the encounter safely
        return SimState(
            hy=hy, hx=hx, hp=hp, p_dead=p_dead, elbereth=0.0,
            escaped=True, resource_cost=res_cost,
            monsters=state.monsters, root_killed_dmg=dmg_done, root_kills=kills,
            h_speed_mult=h_speed_mult,
        )

    elif act_kind == 'move':
        _, dy, dx = action
        ny, nx = hy + int(dy), hx + int(dx)
        if can_step_legal(hy, hx, ny, nx, ctx.walkable, ctx.doors, ctx.boulders, ctx.H, ctx.W):
            # Cannot walk onto a living monster
            if not any(m[0] == ny and m[1] == nx and m[3] > 0.0 for m in mons):
                hy, hx = ny, nx
                elb = 0.0

    elif act_kind == 'melee' or act_kind == 'kick':
        _, dy, dx = action
        ty, tx = hy + int(dy), hx + int(dx)
        elb = 0.0  # Attacking in NetHack forfeits Elbereth protection (mon.c:2895)
        for m in mons:
            if m[0] == ty and m[1] == tx and m[3] > 0.0:
                ms = ctx.mon_statics[m[2]]
                if ms.is_feye:
                    # Absolute safety: never melee floating eye
                    p_dead = min(0.99, p_dead + 0.85)
                    break
                # Slight AC adjustment relative to average AC 5
                ac_scale = max(0.55, min(1.35, 1.0 + 0.04 * (ms.ac - 5)))
                hit_dmg = ctx.melee_dmg * ac_scale * (0.6 if act_kind == 'kick' else 1.0)
                dealt = min(m[3], hit_dmg)
                m[3] -= hit_dmg
                dmg_done += dealt
                if m[3] <= 0.0:
                    kills += 1
                    if ms.is_spore:
                        # Gas spore death explosion: 4d6 (mean 14, max 24)
                        p_burst = _burst_death_prob(hp, 14.0, 22.0)
                        p_dead = 1.0 - (1.0 - p_dead) * (1.0 - p_burst)
                        hp -= 14.0
                break

    elif act_kind == 'ranged':
        _, dy, dx = action
        sy = 0 if dy == 0 else (1 if dy > 0 else -1)
        sx = 0 if dx == 0 else (1 if dx > 0 else -1)
        elb = 0.0
        # Preserve 12-missile Sokoban quiver (don't burn scarce daggers unless kiting saves real HP)
        res_cost += (2.8 if ctx.ammo_count <= 12 else 1.2)
        # Hit first living monster along the ray within ranged_range
        cy, cx = hy + sy, hx + sx
        for step_i in range(ctx.ranged_range):
            if not (0 <= cy < ctx.H and 0 <= cx < ctx.W) or not ctx.walkable[cy, cx]:
                break
            hit_m = None
            for m in mons:
                if m[0] == cy and m[1] == cx and m[3] > 0.0:
                    hit_m = m
                    break
            if hit_m is not None:
                ms = ctx.mon_statics[hit_m[2]]
                ac_scale = max(0.60, min(1.30, 1.0 + 0.035 * (ms.ac - 5)))
                hit_dmg = ctx.ranged_dmg * ac_scale
                dealt = min(hit_m[3], hit_dmg)
                hit_m[3] -= hit_dmg
                dmg_done += dealt
                if hit_m[3] <= 0.0:
                    kills += 1
                    if ms.is_spore and step_i == 0:
                        p_burst = _burst_death_prob(hp, 14.0, 22.0)
                        p_dead = 1.0 - (1.0 - p_dead) * (1.0 - p_burst)
                        hp -= 14.0
                break
            cy += sy
            cx += sx

    elif act_kind == 'zap':
        dy, dx = int(action[1]), int(action[2])
        sy = 0 if dy == 0 else (1 if dy > 0 else -1)
        sx = 0 if dx == 0 else (1 if dx > 0 else -1)
        elb = 0.0
        wand_name = ''
        if len(action) >= 4 and action[3] is not None:
            _w = action[3]
            if callable(getattr(_w, 'is_unambiguous', None)):
                if _w.is_unambiguous():
                    wand_name = getattr(_w.object, 'name', '')
                elif {o.name for o in getattr(_w, 'objs', ())} == {'sleep', 'death'}:
                    wand_name = 'sleep'
            else:
                wobj = getattr(_w, 'object', None)
                wand_name = getattr(wobj, 'name', '') if wobj is not None else str(_w)
        else:
            wand_name = ctx.best_wand_name
        is_ray = wand_name in ('fire', 'cold', 'lightning', 'magic missile', 'sleep', 'death', 'teleportation')
        max_r = 7 if is_ray else 6
        cy, cx = hy + sy, hx + sx
        charged = False
        for _ in range(max_r):
            if not (0 <= cy < ctx.H and 0 <= cx < ctx.W) or not ctx.walkable[cy, cx]:
                break
            for m in mons:
                if m[0] == cy and m[1] == cx and m[3] > 0.0:
                    ms = ctx.mon_statics[m[2]]
                    wdmg, wdis, wcost = _wand_effect(wand_name, ms.resists, ms.name)
                    if not charged:
                        res_cost += wcost
                        charged = True
                    if wdmg > 0.0:
                        dealt = min(m[3], wdmg)
                        m[3] -= wdmg
                        dmg_done += dealt
                        if m[3] <= 0.0:
                            kills += 1
                    if wdis > 0:
                        m[5] = max(m[5], wdis)
                    elif wdis < 0 and m[5] <= 0:
                        m[5] = wdis
                    if not is_ray:
                        cy = -999
                        break
            if cy == -999:
                break
            cy += sy
            cx += sx
        if not charged:
            res_cost += 12.0

    elif act_kind == 'quaff':
        pot = action[1] if len(action) >= 2 else None
        pobj = getattr(pot, 'object', None)
        pname = (getattr(pobj, 'name', '') if pobj is not None else str(pot or '')).lower()
        if pname == 'full healing':
            hp = ctx.hp_max
            res_cost += 14.0
        elif pname == 'extra healing':
            hp = min(ctx.hp_max, hp + 40.0)
            res_cost += 11.0
        elif pname == 'healing':
            hp = min(ctx.hp_max, hp + 18.0)
            res_cost += 8.0
        elif pname == 'speed':
            h_speed_mult = max(h_speed_mult, 1.5)
            res_cost += 7.0
        else:
            res_cost += 10.0

    elif act_kind == 'elbereth':
        elb = max(elb, ctx.engrave_prob)
        res_cost += 3.5

    elif act_kind in ('wait', 'bait'):
        # Mild natural regeneration while waiting safely
        if elb > 0.5:
            hp = min(ctx.hp_max, hp + 0.35)

    elif act_kind == 'pickup':
        # Picking up thrown projectiles underfoot preserves Sokoban quiver (never treat as a penalty!)
        res_cost -= 6.0

    elif act_kind == 'go_to':
        # Simulate 1 legal step toward the go_to target instead of treating as a no-op
        ty, tx = int(action[1]), int(action[2])
        sy = 0 if ty == hy else (1 if ty > hy else -1)
        sx = 0 if tx == hx else (1 if tx > hx else -1)
        ny, nx = hy + sy, hx + sx
        if can_step_legal(hy, hx, ny, nx, ctx.walkable, ctx.doors, ctx.boulders, ctx.H, ctx.W):
            if not any(m[0] == ny and m[1] == nx and m[3] > 0.0 for m in mons):
                hy, hx = ny, nx
                elb = 0.0

    # Remove dead monsters
    mons = [m for m in mons if m[3] > 0.0]

    # --- 2. Advance Monsters on Exact 12-Tick NetHack Energy Clock ---
    occupied = {(m[0], m[1]) for m in mons}
    total_mean_dmg = 0.0
    total_special = 0.0
    total_burst_var = 0.0
    total_burst_lin = 0.0

    eff_h_speed = ctx.h_speed * h_speed_mult
    for m in mons:
        ms = ctx.mon_statics[m[2]]
        if m[5] > 0:
            m[5] -= 1
            continue
        canceled = (m[5] == -1)
        m_spd = ms.speed * (0.67 if m[5] == -2 else 1.0)
        m[4] += 12.0 * (m_spd / eff_h_speed)
        while m[4] >= 12.0:
            m[4] -= 12.0
            dist = max(abs(m[0] - hy), abs(m[1] - hx))
            if dist == 1:
                # Adjacent: attacks hero unless held by Elbereth
                elb_leak = (1.0 - elb) if ms.respects_elbereth else 1.0
                if elb_leak > 0.01:
                    md = ms.exp_dmg_act * elb_leak
                    mb = ms.burst95_act * elb_leak
                    total_mean_dmg += md
                    if not canceled:
                        total_special += ms.special_act * elb_leak
                    # Combine independent monster variance accurately while keeping tail conservative
                    sd = max(0.0, (mb - md) / 1.645)
                    total_burst_var += sd * sd
                    total_burst_lin = max(total_burst_lin, mb)
            elif dist > 1:
                # Check ranged / gaze attack if applicable
                if not canceled and ms.ranged_dmg_act > 0.0 and dist <= 7:
                    if ms.is_pyrolisk:
                        pyro_los = (
                            couldsee_clear_path(ctx.opaque, (m[0], m[1]), (hy, hx))
                            if (ctx.soko_zoo_v1 and ctx.opaque is not None)
                            else True
                        )
                    else:
                        pyro_los = False
                    if pyro_los or (not ms.is_pyrolisk and clear_ray(ctx.walkable, ctx.objects, m[0], m[1], hy, hx, max_range=7)):
                        total_mean_dmg += ms.ranged_dmg_act
                        sd_r = max(0.0, (ms.ranged_burst_act - ms.ranged_dmg_act) / 1.645)
                        total_burst_var += sd_r * sd_r
                # Move 1 legal step closer unless scared off by Elbereth when close
                if not (dist <= 2 and ms.respects_elbereth and elb >= 0.70):
                    occupied.discard((m[0], m[1]))
                    ny, nx = _greedy_monster_step(m[0], m[1], hy, hx, occupied, ctx)
                    m[0], m[1] = ny, nx
                    occupied.add((ny, nx))

    if total_mean_dmg > 0.0 or total_special > 0.0:
        combined_burst95 = max(total_burst_lin, total_mean_dmg + 1.645 * math.sqrt(total_burst_var))
        p_turn_die = _burst_death_prob(hp, total_mean_dmg, combined_burst95)
        p_dead = 1.0 - (1.0 - p_dead) * (1.0 - p_turn_die)
        hp -= (total_mean_dmg + 0.55 * total_special)
        if hp <= 0.0:
            p_dead = max(p_dead, 0.98)

    return SimState(
        hy=hy,
        hx=hx,
        hp=hp,
        p_dead=p_dead,
        elbereth=elb,
        escaped=escaped,
        resource_cost=res_cost,
        monsters=tuple(tuple(m) for m in mons),
        root_killed_dmg=dmg_done,
        root_kills=kills,
        h_speed_mult=h_speed_mult,
    )


def evaluate_leaf(state: SimState, ctx: SimContext) -> float:
    """Physically grounded leaf evaluation in HP-equivalent units."""
    # 1. Dominant survival penalty (extra steep when a free safe prayer is waiting!)
    death_w = 460.0 if ctx.pray_ok else 360.0
    score = -death_w * state.p_dead
    if state.hp <= 0.0:
        return score - 120.0 + 0.2 * state.root_killed_dmg

    # 2. Clean escape via usable stairs
    if state.escaped:
        # Small retreat reluctance so we don't flee easily winnable fights,
        # but overwhelmingly preferred over risky/lethal fights!
        reluctance = 26.0 if ctx.in_soko else 18.0
        return score + state.hp - reluctance - state.resource_cost + 0.6 * state.root_killed_dmg

    # 3. Sokoban 4:1 zoo chokepoint safety wall
    if ctx.zoo_choke_wall_x is not None and state.hx <= ctx.zoo_choke_wall_x:
        score -= 120.0

    # 4. Quiescence estimate for remaining alive monsters after the 4-ply horizon
    alive = state.monsters
    if not alive:
        # All visible threats eliminated!
        return score + state.hp + 28.0 + 12.0 * state.root_kills + 0.7 * state.root_killed_dmg - state.resource_cost

    deg = int(ctx.deg_map[state.hy, state.hx]) if ctx.deg_map is not None else walkable_degree(ctx.walkable, ctx.boulders, state.hy, state.hx)
    # In a corridor (deg <= 2), at most 1-2 monsters can hit simultaneously!
    max_engaged = max(1, min(len(alive), deg))

    # Compute per-monster DPT & remaining turns to kill
    threat_list = []
    tot_rem_turns = 0.0
    all_slower = True
    any_ignorer = False
    min_dist = 99
    eff_h_speed = ctx.h_speed * state.h_speed_mult
    for my, mx, m_idx, rem_hp, _en, dis_t in alive:
        ms = ctx.mon_statics[m_idx]
        d = max(abs(my - state.hy), abs(mx - state.hx))
        if d < min_dist:
            min_dist = d
        m_spd = ms.speed * (0.67 if dis_t == -2 else 1.0)
        if m_spd >= eff_h_speed:
            all_slower = False
        if not ms.respects_elbereth:
            any_ignorer = True
        if ms.is_feye or ms.is_spore:
            continue
        spd_r = m_spd / eff_h_speed
        spec_eff = 0.0 if dis_t == -1 else ms.special_act
        dpt = (ms.exp_dmg_act + 0.55 * spec_eff) * spd_r
        ranged_eff = 0.0 if dis_t == -1 else ms.ranged_dmg_act
        if ranged_eff > 0.0 and ms.is_pyrolisk and ctx.soko_zoo_v1 and ctx.opaque is not None:
            if not couldsee_clear_path(ctx.opaque, (my, mx), (state.hy, state.hx)):
                ranged_eff = 0.0
        ranged_dpt = ranged_eff * spd_r
        ttk = rem_hp / max(2.0, ctx.melee_dmg)
        if dis_t > 0:
            dpt *= 0.25
        threat_list.append((dpt, ms.burst95_act * max(1.0, math.ceil(spd_r)), ranged_dpt, ttk, d))
        tot_rem_turns += ttk

    # Sort highest-DPT monsters into the engaged melee slots
    threat_list.sort(key=lambda x: x[0], reverse=True)
    engaged_dpt = sum(t[0] for t in threat_list[:max_engaged])
    # Non-engaged ranged monsters still contribute ranged damage
    ranged_extra = sum(t[2] for t in threat_list[max_engaged:])

    # Discount remaining damage ONLY if hero can genuinely kite with ranged ammo!
    # Running away without ranged ammo does NOT reduce total damage needed to kill (prevents horizon-effect dancing).
    kite_factor = 1.0
    if all_slower and ctx.can_ranged and ctx.ammo_count >= 3 and min_dist >= 2:
        kite_factor = 0.30

    # Elbereth protects while healing when genuinely hurt (<55% HP) or surviving a losing fight,
    # NOT as a stall loop at 60-100% HP!
    hp_frac = state.hp / max(1.0, ctx.hp_max)
    raw_rem_dmg = (engaged_dpt * kite_factor + ranged_extra) * min(20.0, tot_rem_turns)
    if state.elbereth >= 0.70 and not any_ignorer:
        if hp_frac < 0.55 or (state.hp - raw_rem_dmg) < 0.20 * ctx.hp_max:
            heal_gain = min(ctx.hp_max - state.hp, 0.45 * ctx.hp_max) * state.elbereth
            est_rem_dmg = max(0.0, raw_rem_dmg - heal_gain)
            if state.hp - raw_rem_dmg < 0.12 * ctx.hp_max:
                est_rem_dmg *= (1.0 - 0.50 * state.elbereth)
        else:
            # Healthy in a winnable fight: sitting on Elbereth wastes food/turns
            est_rem_dmg = raw_rem_dmg + 8.0
    else:
        est_rem_dmg = raw_rem_dmg

    proj_end_hp = state.hp - est_rem_dmg

    # Additional tail-burst risk if 1-turn burst threatens remaining HP
    top_burst = sum(t[1] for t in threat_list[:max_engaged] if t[4] <= 2)
    if state.elbereth >= 0.70 and not any_ignorer:
        top_burst *= (1.0 - state.elbereth)
    if top_burst >= state.hp * 0.85 and state.hp > 0:
        leaf_p_die = _burst_death_prob(state.hp, engaged_dpt * (1.0 - state.elbereth if not any_ignorer else 1.0), top_burst)
        score -= (0.50 * death_w) * leaf_p_die

    if proj_end_hp <= 0.0:
        score += proj_end_hp * 2.0 - 35.0
    else:
        score += proj_end_hp

    # Positional geometry bonuses:
    # (a) Corridor chokepoint advantage when facing >= 2 melee threats
    if len(threat_list) >= 2 and deg <= 2:
        score += 10.0 * (len(threat_list) - 1)
    # (b) Dead-end trap penalty when cornered with losing outlook & no Elbereth/stairs
    on_stairs = bool(ctx.usable_stairs_mask is not None and ctx.usable_stairs_mask[state.hy, state.hx])
    if deg <= 1 and not on_stairs and state.elbereth < 0.70 and proj_end_hp < 0.45 * ctx.hp_max:
        score -= 18.0
    # (c) Stair proximity bonus when the fight is dangerous/losing!
    if ctx.stairs_dist is not None and proj_end_hp < 0.45 * ctx.hp_max:
        sd = int(ctx.stairs_dist[state.hy, state.hx])
        if 0 <= sd <= 6:
            urgency = min(1.0, (0.45 * ctx.hp_max - proj_end_hp) / max(10.0, 0.45 * ctx.hp_max))
            score += urgency * (24.0 - 3.5 * sd)

    # Progress & resource accounting
    score += 0.85 * state.root_killed_dmg + 14.0 * state.root_kills - state.resource_cost
    return score


def _expand_continuation_actions(state: SimState, ctx: SimContext) -> List[Tuple]:
    """Compact tactical continuation set (<=8 actions) for plies 1..3."""
    if state.escaped or state.hp <= 0.0 or not state.monsters:
        return []

    hy, hx = state.hy, state.hx
    occupied = {(m[0], m[1]) for m in state.monsters}
    cands: List[Tuple] = []

    # 1. Climb stairs if standing on usable stairs and no adjacent stalker
    if ctx.usable_stairs_mask is not None and ctx.usable_stairs_mask[hy, hx]:
        if not any(
            ctx.mon_statics[m[2]].is_stalker and max(abs(m[0] - hy), abs(m[1] - hx)) <= 1
            for m in state.monsters
        ):
            cands.append(('stairs', 'esc'))

    # 2. Best adjacent melee (highest DPT/HP ratio, never floating eye or unsafe spore)
    best_melee = None
    best_m_val = -1e9
    for my, mx, m_idx, rem_hp, _en, _dis in state.monsters:
        if max(abs(my - hy), abs(mx - hx)) == 1:
            ms = ctx.mon_statics[m_idx]
            if ms.is_feye:
                continue
            if ms.is_spore and state.hp <= 24.0:
                continue
            val = (ms.exp_dmg_act + 0.5 * ms.special_act + 1.0) / max(3.0, rem_hp)
            if val > best_m_val:
                best_m_val = val
                best_melee = ('melee', my - hy, mx - hx)
    if best_melee is not None:
        cands.append(best_melee)

    # 3. Best clear-ray ranged shot (if hero has ranged weapon & ammo)
    if ctx.can_ranged and ctx.ammo_count > 0:
        best_r = None
        best_r_val = -1e9
        for my, mx, m_idx, rem_hp, _en, _dis in state.monsters:
            ms = ctx.mon_statics[m_idx]
            d = max(abs(my - hy), abs(mx - hx))
            if 1 <= d <= ctx.ranged_range and (my == hy or mx == hx or abs(my - hy) == abs(mx - hx)):
                if clear_ray(ctx.walkable, ctx.objects, hy, hx, my, mx, max_range=ctx.ranged_range):
                    val = (ms.exp_dmg_act + ms.ranged_dmg_act + 1.0) / max(3.0, rem_hp)
                    if val > best_r_val:
                        best_r_val = val
                        sy = 0 if my == hy else (1 if my > hy else -1)
                        sx = 0 if mx == hx else (1 if mx > hx else -1)
                        best_r = ('ranged', sy, sx)
        if best_r is not None:
            cands.append(best_r)

    # 4. Best offensive wand zap(s) (if available)
    wand_names = ctx.avail_wands if (ctx.soko_zoo_v1 and ctx.avail_wands) else ((ctx.best_wand_name,) if ctx.best_wand_name else ())
    if wand_names:
        best_z = None
        best_z_val = 0.0
        for wnm in wand_names[:3]:
            for my, mx, m_idx, rem_hp, _en, dis_t in state.monsters:
                ms = ctx.mon_statics[m_idx]
                d = max(abs(my - hy), abs(mx - hx))
                if 1 <= d <= 6 and (my == hy or mx == hx or abs(my - hy) == abs(mx - hx)):
                    if clear_ray(ctx.walkable, ctx.objects, hy, hx, my, mx, max_range=6):
                        wdmg, wdis, _ = _wand_effect(wnm, ms.resists, ms.name)
                        if wdis < 0 and dis_t == wdis:
                            continue
                        eff = min(rem_hp, wdmg) + (12.0 if wdis > 0 else (18.0 if wdis == -1 and ms.is_cancellable else (10.0 if wdis == -2 and ms.speed >= 12.0 else 0.0)))
                        if eff > best_z_val:
                            best_z_val = eff
                            sy = 0 if my == hy else (1 if my > hy else -1)
                            sx = 0 if mx == hx else (1 if mx > hx else -1)
                            best_z = ('zap', sy, sx, wnm)
        if best_z is not None:
            cands.append(best_z)

    # 5. Smart 1-step moves: best kite/retreat, best corridor chokepoint, best stair step
    legal_moves = []
    for dy, dx in _DIRS8:
        ny, nx = hy + dy, hx + dx
        if (ny, nx) in occupied:
            continue
        if can_step_legal(hy, hx, ny, nx, ctx.walkable, ctx.doors, ctx.boulders, ctx.H, ctx.W):
            if ctx.zoo_choke_wall_x is not None and nx <= ctx.zoo_choke_wall_x:
                continue
            legal_moves.append((dy, dx, ny, nx))

    if legal_moves:
        picked_moves = set()
        dm = ctx.deg_map
        # Precompute (min_dist_to_mons, deg, dy, dx, ny, nx) once per legal move
        scored_mv = []
        for dy, dx, ny, nx in legal_moves:
            md = 99
            for m in state.monsters:
                d = abs(ny - m[0])
                dxm = abs(nx - m[1])
                if dxm > d:
                    d = dxm
                if d < md:
                    md = d
            dg = int(dm[ny, nx]) if dm is not None else walkable_degree(ctx.walkable, ctx.boulders, ny, nx)
            scored_mv.append((md, dg, dy, dx, ny, nx))

        # (a) Best kite / retreat tile (maximize min distance to dangerous monsters)
        best_ret = max(scored_mv, key=lambda mv: (mv[0], -mv[1]))
        picked_moves.add((best_ret[2], best_ret[3]))

        # (b) Best corridor chokepoint tile (lowest walkable degree >= 2)
        best_cor = min(scored_mv, key=lambda mv: (mv[1] if mv[1] >= 2 else 9, -mv[0]))
        picked_moves.add((best_cor[2], best_cor[3]))

        # (c) Best step toward usable stairs (if stairs within 7 steps)
        if ctx.stairs_dist is not None:
            best_st = min(
                scored_mv,
                key=lambda mv: int(ctx.stairs_dist[mv[4], mv[5]]) if ctx.stairs_dist[mv[4], mv[5]] >= 0 else 999,
            )
            sd = int(ctx.stairs_dist[best_st[4], best_st[5]])
            if 0 <= sd <= 7:
                picked_moves.add((best_st[2], best_st[3]))

        for dy, dx in picked_moves:
            cands.append(('move', dy, dx))

    # 6. Engrave Elbereth or wait on Elbereth
    if state.elbereth >= 0.70:
        cands.append(('wait',))
    elif ctx.can_engrave and any(ctx.mon_statics[m[2]].respects_elbereth for m in state.monsters):
        cands.append(('elbereth',))

    return cands


def beam_expectimax_search(
    root_state: SimState,
    root_actions: Sequence[Tuple],
    ctx: SimContext,
    depth: int = 4,
    beam_width: int = 3,
    leaf_scorer=None,
    nn_pack=None,
) -> List[Tuple[float, SimState]]:
    """Evaluate each root action with a `depth`-ply beam-expectimax search.

    When `leaf_scorer` is provided (callable mapping Sequence[SimState] -> np.ndarray
    of HP-equivalent NN leaf bonuses), every ply's generated states are batch-scored
    in one vectorized pure-NumPy call before beam pruning.

    Returns a list of (best_leaf_score, best_leaf_state) aligned 1-to-1 with `root_actions`.
    """
    if ctx.deg_map is None:
        ctx = SimContext(
            **{**ctx.__dict__, 'deg_map': _precompute_deg_map(ctx.walkable, ctx.boulders)}
        )

    if (_FT is not None and leaf_scorer is None
            and len(ctx.mon_statics) <= 16 and len(root_state.monsters) <= 16
            and ctx.H * ctx.W <= 4096):
        # Native Apple M4 C++17 beam-expectimax search (exact float64 parity, ~80x faster)
        wand_to_id: Dict[str, int] = {}
        wand_list: List[str] = []

        def _reg_wand(wnm: str) -> int:
            w = (wnm or '').lower()
            idx = wand_to_id.get(w)
            if idx is None:
                idx = len(wand_list)
                wand_to_id[w] = idx
                wand_list.append(w)
            return idx

        cont_w_raw = ctx.avail_wands if (ctx.soko_zoo_v1 and ctx.avail_wands) else ((ctx.best_wand_name,) if ctx.best_wand_name else ())
        cont_wand_ids = [_reg_wand(w) for w in cont_w_raw[:3]]

        enc_acts: List[Tuple[int, int, int, int]] = []
        for act in root_actions:
            ak = act[0]
            if ak == 'stairs':
                enc_acts.append((0, 0, 0, 0))
            elif ak == 'move':
                enc_acts.append((1, int(act[1]), int(act[2]), 0))
            elif ak == 'melee':
                enc_acts.append((2, int(act[1]), int(act[2]), 0))
            elif ak == 'kick':
                enc_acts.append((3, int(act[1]), int(act[2]), 0))
            elif ak == 'ranged':
                enc_acts.append((4, int(act[1]), int(act[2]), 0))
            elif ak == 'zap':
                if len(act) >= 4 and act[3] is not None:
                    _w = act[3]
                    if callable(getattr(_w, 'is_unambiguous', None)):
                        if _w.is_unambiguous():
                            wnm = getattr(_w.object, 'name', '')
                        elif {o.name for o in getattr(_w, 'objs', ())} == {'sleep', 'death'}:
                            wnm = 'sleep'
                        else:
                            wnm = ''
                    else:
                        wobj = getattr(_w, 'object', None)
                        wnm = getattr(wobj, 'name', '') if wobj is not None else str(_w)
                else:
                    wnm = ctx.best_wand_name
                enc_acts.append((5, int(act[1]), int(act[2]), _reg_wand(wnm)))
            elif ak == 'quaff':
                pot = act[1] if len(act) >= 2 else None
                pobj = getattr(pot, 'object', None)
                pname = (getattr(pobj, 'name', '') if pobj is not None else str(pot or '')).lower()
                pcode = 0 if pname == 'full healing' else (1 if pname == 'extra healing' else (2 if pname == 'healing' else (3 if pname == 'speed' else 4)))
                enc_acts.append((6, pcode, 0, 0))
            elif ak == 'elbereth':
                enc_acts.append((7, 0, 0, 0))
            elif ak in ('wait', 'bait'):
                enc_acts.append((8, 0, 0, 0))
            elif ak == 'pickup':
                enc_acts.append((9, 0, 0, 0))
            elif ak == 'go_to':
                enc_acts.append((10, int(act[1]), int(act[2]), 0))
            else:
                enc_acts.append((11, 0, 0, 0))

        if len(wand_list) <= 16:
            wk = np.ascontiguousarray(ctx.walkable, dtype=bool)
            dr = np.ascontiguousarray(ctx.doors, dtype=bool)
            bl = np.ascontiguousarray(ctx.boulders, dtype=bool) if ctx.boulders is not None else None
            objs_c = np.clip(ctx.objects, 0, len(_WALL_OR_CLOSED_LUT) - 1)
            rp = np.ascontiguousarray(wk & ~_WALL_OR_CLOSED_LUT[objs_c], dtype=bool)
            dm = np.ascontiguousarray(ctx.deg_map, dtype=np.int8)
            sd = np.ascontiguousarray(ctx.stairs_dist, dtype=np.int16) if ctx.stairs_dist is not None else None
            us = np.ascontiguousarray(ctx.usable_stairs_mask, dtype=bool) if ctx.usable_stairs_mask is not None else None
            op = np.ascontiguousarray(ctx.opaque, dtype=bool) if ctx.opaque is not None else None

            ms_list = [
                (
                    float(ms.speed), int(ms.ac), float(ms.exp_dmg_act), float(ms.burst95_act),
                    float(ms.special_act), float(ms.ranged_dmg_act), float(ms.ranged_burst_act),
                    bool(ms.respects_elbereth), bool(ms.is_stalker), bool(ms.is_feye),
                    bool(ms.is_spore), bool(ms.is_pyrolisk), bool(ms.is_cancellable),
                )
                for ms in ctx.mon_statics
            ]
            wand_is_ray = [w in _RAY_WAND_SET for w in wand_list]
            wand_eff_flat = [
                _wand_effect(w, ms.resists, ms.name)
                for w in wand_list
                for ms in ctx.mon_statics
            ]
            ctx_scalars = (
                float(ctx.h_speed), float(ctx.hp_max), float(ctx.melee_dmg), float(ctx.ranged_dmg),
                int(ctx.ranged_range), int(ctx.ammo_count), bool(ctx.can_ranged), bool(ctx.can_engrave),
                float(ctx.engrave_prob), bool(ctx.pray_ok), bool(ctx.in_soko),
                (None if ctx.zoo_choke_wall_x is None else int(ctx.zoo_choke_wall_x)),
                bool(ctx.soko_zoo_v1),
            )
            root_tup = (
                int(root_state.hy), int(root_state.hx), float(root_state.hp), float(root_state.p_dead),
                float(root_state.elbereth), bool(root_state.escaped), float(root_state.resource_cost),
                root_state.monsters, float(root_state.root_killed_dmg), int(root_state.root_kills),
                float(root_state.h_speed_mult),
            )
            if nn_pack is not None:
                raw_res = _FT.beam_search_native(
                    root_tup, enc_acts, wk, dr, bl, rp, dm, sd, us, op,
                    ctx_scalars, ms_list, wand_is_ray, wand_eff_flat, cont_wand_ids,
                    int(depth), int(beam_width), nn_pack,
                )
            else:
                raw_res = _FT.beam_search_native(
                    root_tup, enc_acts, wk, dr, bl, rp, dm, sd, us, op,
                    ctx_scalars, ms_list, wand_is_ray, wand_eff_flat, cont_wand_ids,
                    int(depth), int(beam_width),
                )
            return [(float(sc), SimState(*st_t)) for sc, st_t in raw_res]

    def _score_states(states: List[SimState]) -> List[Tuple[float, SimState]]:
        base_sc = [evaluate_leaf(st, ctx) for st in states]
        if leaf_scorer is not None and states:
            bonuses = leaf_scorer(states)
            return [(base_sc[idx] + float(bonuses[idx]), states[idx]) for idx in range(len(states))]
        return list(zip(base_sc, states))

    # Ply-1 pass over all root actions first so clearly dominated moves skip deep expansion
    st1_list = [simulate_ply(root_state, act, ctx) for act in root_actions]
    ply1: List[Tuple[float, SimState]] = _score_states(st1_list)

    if depth <= 1 or not ply1:
        return ply1

    best_p1 = max(sc for sc, _ in ply1)
    # Keep top-6 root candidates (plus all non-move tactical options & anything within 45 pts of best_p1)
    ranked_idx = sorted(range(len(root_actions)), key=lambda i: ply1[i][0], reverse=True)
    expand_set = set(ranked_idx[:6])
    for i, act in enumerate(root_actions):
        if act[0] != 'move' or ply1[i][0] >= best_p1 - 45.0:
            expand_set.add(i)

    results: List[Tuple[float, SimState]] = list(ply1)
    for i in expand_set:
        sc1, st1 = ply1[i]
        if st1.escaped or st1.hp <= 0.0 or not st1.monsters:
            continue

        frontier: List[SimState] = [st1]
        best_val = sc1
        best_st = st1

        for _ply in range(1, depth):
            child_states: List[SimState] = []
            for st in frontier:
                if st.escaped or st.hp <= 0.0 or not st.monsters:
                    child_states.append(st)
                    continue
                cands = _expand_continuation_actions(st, ctx)
                if not cands:
                    child_states.append(st)
                    continue
                for ca in cands:
                    child_states.append(simulate_ply(st, ca, ctx))
            if not child_states:
                break
            next_nodes = _score_states(child_states)
            next_nodes.sort(key=lambda pair: pair[0], reverse=True)
            best_val, best_st = next_nodes[0]
            frontier = [st for _, st in next_nodes[:beam_width]]

        results[i] = (best_val, best_st)
    return results


def _bfs_from_sources(
    walkable: np.ndarray,
    doors: np.ndarray,
    boulders: Optional[np.ndarray],
    sources: List[Tuple[int, int]],
    max_dist: int = 8,
) -> np.ndarray:
    """Fast local BFS (capped at max_dist) from stair tiles for stair-escape guidance."""
    if _FT is not None and walkable.shape[0] * walkable.shape[1] <= 4096:
        wk = np.ascontiguousarray(walkable, dtype=bool)
        dr = np.ascontiguousarray(doors, dtype=bool)
        bl = np.ascontiguousarray(boulders, dtype=bool) if boulders is not None else None
        return _FT.bfs_from_sources(wk, dr, bl, list(sources), int(max_dist))
    H, W = walkable.shape
    dist = np.full((H, W), -1, dtype=np.int16)
    q = []
    for sy, sx in sources:
        dist[sy, sx] = 0
        q.append((sy, sx, 0))
    head = 0
    while head < len(q):
        y, x, d = q[head]
        head += 1
        if d >= max_dist:
            continue
        nd = d + 1
        for dy, dx in _DIRS8:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < H and 0 <= nx < W) or dist[ny, nx] != -1:
                continue
            if can_step_legal(ny, nx, y, x, walkable, doors, boulders, H, W):
                dist[ny, nx] = nd
                q.append((ny, nx, nd))
    return dist


def _usable_stairs(agent) -> Tuple[List[Tuple[int, int]], Optional[np.ndarray]]:
    """Return usable escape stairs on the current level (matching NetHack & Sokoban rules)."""
    bl = agent.blstats
    if agent.character.prop.blind or agent.character.prop.polymorph or agent.in_pit():
        return [], None
    if int(bl.time) < getattr(agent, '_te2_stair_cd_until', -1):
        return [], None
    level = agent.current_level()
    soko = level.dungeon_number == Level.SOKOBAN
    # Never flee out of Sokoban via stairs (causes Sokoban floor-state/drop churn)
    if soko:
        return [], None
    top = level.key() == (Level.DUNGEONS_OF_DOOM, 1)
    objs = level.objects
    H, W = objs.shape
    mask = np.zeros((H, W), dtype=bool)
    coords: List[Tuple[int, int]] = []
    # Check nearby stairs (within Chebyshev 9 of hero to stay O(1) fast)
    hy, hx = int(bl.y), int(bl.x)
    y0, y1 = max(0, hy - 9), min(H, hy + 10)
    x0, x1 = max(0, hx - 9), min(W, hx + 10)
    sub = objs[y0:y1, x0:x1]
    sub_clipped = np.clip(sub, 0, len(_STAIR_DOWN_LUT) - 1)
    hits = _STAIR_DOWN_LUT[sub_clipped] | (_STAIR_UP_LUT[sub_clipped] if (not top and not soko) else False)
    if hits.any():
        for ry, rx in np.argwhere(hits):
            sy, sx = y0 + int(ry), x0 + int(rx)
            mask[sy, sx] = True
            coords.append((sy, sx))
    return coords, (mask if coords else None)


def _ranged_attack_stats(prof, resists: frozenset) -> Tuple[float, float]:
    """Expected and p95 ranged/gaze damage per monster action."""
    if prof is None:
        return (0.0, 0.0)
    if prof.name == 'pyrolisk':
        return (0.0, 0.0) if 'fire' in resists else (7.0, 12.0)
    mean_r = 0.0
    max_r = 0.0
    for atype, dkind, n, d in prof.attacks:
        if atype not in ('brea', 'spit', 'magc'):
            continue
        if dkind == 'fire' and 'fire' in resists:
            continue
        if dkind == 'cold' and 'cold' in resists:
            continue
        if dkind == 'elec' and 'elec' in resists:
            continue
        if n > 0 and d > 0:
            # Breath/spell monsters don't use ranged every single turn (~35% chance)
            m = 0.35 * n * (d + 1.0) / 2.0
            mean_r += m
            max_r += float(n * d)
    return (mean_r, min(max_r, mean_r + 0.65 * max_r))


def augment_candidates_v2(agent, monsters: List[Tuple], actions: List[Tuple[float, Tuple]]) -> List[Tuple[float, Tuple]]:
    """Safely expand fight2's candidate list with stair escape, surplus dangerous-monster
    ranged shots (above 4-missile Sokoban floor), and defensive Elbereth when legal."""
    from . import fight_heur

    bl = agent.blstats
    hy, hx = int(bl.y), int(bl.x)
    level = agent.current_level()
    out = list(actions)
    existing_kinds = {a[1][0] for a in out}
    existing_acts = {a[1] for a in out if a[1][0] in ('ranged', 'stairs', 'elbereth')}

    # 1. Usable stairs directly underfoot (no adjacent stalker)
    coords, stair_mask = _usable_stairs(agent)
    if stair_mask is not None and stair_mask[hy, hx]:
        stalker_adj = any(
            (getattr(m[3], 'mflags2', 0) & _M2_STALK) and max(abs(int(m[1]) - hy), abs(int(m[2]) - hx)) <= 1
            for m in monsters
        )
        if not stalker_adj:
            direction = 'up' if level.objects[hy, hx] in G.STAIR_UP else 'down'
            act = ('stairs', direction)
            if act not in existing_acts:
                out.append((-5.0, act))
                existing_acts.add(act)

    # 2. Surplus ranged shots against truly lethal threats (strictly respects SOKO_AMMO_HOARD_V2 12-missile quiver!)
    if ('ranged' not in existing_kinds
            and not agent.character.prop.polymorph
            and not agent.character.prop.hallu
            and not fight_heur.missiles_risk_the_watch(agent)):
        launcher, ammo = agent.inventory.get_best_ranged_set()
        n_thrown = sum(i.count for i in agent.inventory.items if i.is_thrown_projectile())
        hp_frac = float(bl.hitpoints) / float(max(1, bl.max_hitpoints))
        if ammo is not None and (launcher is not None or n_thrown > 6):
            h_spd = hero_speed(agent)
            res = hero_resistances(agent)
            hero_ac = int(bl.armor_class)
            has_dangerous = False
            for m in monsters:
                if max(abs(int(m[1]) - hy), abs(int(m[2]) - hx)) < 2:
                    continue
                dpt, b95, spec = monster_damage_stats(m[3].mname, hero_ac, h_spd, res)
                # Strictly preserve 12-missile Sokoban quiver (only augment above 12 thrown missiles or with a launcher)
                if launcher is not None or (n_thrown > 12 and (dpt >= 8.0 or b95 >= 16.0 or spec >= 8.0)):
                    has_dangerous = True
                    break
            if has_dangerous:
                for dy, dx in _DIRS8:
                    rpr = fight_heur.ranged_priority(agent, dy, dx, monsters, _ranged_set=(launcher, ammo))
                    if rpr is not None:
                        _, ty, tx, _ = rpr
                        if max(abs(int(ty) - hy), abs(int(tx) - hx)) < 2:
                            continue
                        act = ('ranged', dy, dx)
                        if act not in existing_acts:
                            out.append((float(rpr[0]), act))
                            existing_acts.add(act)

    # 3. Defensive Elbereth ONLY when genuinely hurt (<55% HP) or facing lethal burst risk
    hp_frac_e = float(bl.hitpoints) / float(max(1, bl.max_hitpoints))
    _te2_elb_imp = (
        jf_config.P35_WAVE_A_V1 and (
            bool(int(getattr(bl, 'prop_mask', 0)) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN))
            or bool(getattr(agent.global_logic, 'dive', None) and (
                agent.global_logic.dive.shot_recently() or agent.global_logic.dive.pyrolisk_gaze_exposed()
            ))
        )
    )
    if ('elbereth' not in existing_kinds
            and not _te2_elb_imp
            and (agent.inventory.engraving_below_me or '').lower() != 'elbereth'
            and not agent.character.prop.blind
            and not agent.character.prop.hallu
            and not agent.elbereth_blocked()
            and agent.can_engrave()):
        dive = getattr(agent.global_logic, 'dive', None)
        h_spd_e = hero_speed(agent)
        res_e = hero_resistances(agent)
        hero_ac_e = int(bl.armor_class)
        need_elb = False
        for m in monsters:
            if max(abs(int(m[1]) - hy), abs(int(m[2]) - hx)) <= 3 and (dive is None or not dive._ignores_elbereth(m[3])):
                if hp_frac_e < 0.55:
                    need_elb = True
                    break
                _, b95_e, _ = monster_damage_stats(m[3].mname, hero_ac_e, h_spd_e, res_e)
                if b95_e >= 0.45 * float(bl.hitpoints):
                    need_elb = True
                    break
        if need_elb:
            out.append((-2.0, ('elbereth',)))

    # 3b. P35_TE2_ZAPPER_WAND_V1: crisis <=40% HP charged wand of sleep candidate (zero-churn: only when hurt & ray safe)
    if (jf_config.P35_TE2_ZAPPER_WAND_V1
            and hp_frac_e <= 0.40
            and not agent.character.prop.polymorph
            and not agent.character.prop.hallu
            and not fight_heur.missiles_risk_the_watch(agent)):
        sleep_wands = [
            it for it in getattr(agent.inventory, 'items', ())
            if getattr(it, 'category', None) == nh.WAND_CLASS
            and getattr(it, 'is_unambiguous', lambda: False)()
            and getattr(getattr(it, 'object', None), 'name', '') == 'sleep'
            and not agent.inventory.is_known_empty(it)
            and getattr(it, 'comment', '') != 'EMPT'
            and not (callable(getattr(it, 'has_known_empty_charges', None)) and it.has_known_empty_charges())
        ]
        if sleep_wands:
            from .wand_safety import wand_affects_species
            sw = sleep_wands[0]
            vis_sw = agent.get_visible_monsters()
            existing_zaps = {(a[1][1], a[1][2],
                              a[1][3].object.name if (callable(getattr(a[1][3], 'is_unambiguous', None)) and a[1][3].is_unambiguous()) else '')
                             for a in out if a[1][0] == 'zap' and len(a[1]) >= 4 and a[1][3] is not None}
            for dy, dx in _DIRS8:
                if (dy, dx, 'sleep') in existing_zaps:
                    continue
                if not agent.wand_ray_self_safe(sw, 'sleep', dy, dx, vis_sw):
                    continue
                hit_set = set()
                unsafe_sw = False
                for ty, tx, hit_obj, p_hit in fight_heur.simulate_wand_path(agent, sw, monsters, dy, dx):
                    if hit_obj in ('pet', 'peaceful', 'self') and p_hit > 0:
                        unsafe_sw = True
                        break
                    if isinstance(hit_obj, tuple) and p_hit > 0 and wand_affects_species('sleep', hit_obj[3]):
                        hit_set.add((ty, tx, hit_obj))
                if hit_set and not unsafe_sw:
                    out.append((-4.0, ('zap', dy, dx, sw, hit_set)))
                    existing_zaps.add((dy, dx, 'sleep'))

    # 4. Sokoban Track 3b / P32 Full-Agency 4:1 Zoo Candidates (100% dnum==4):
    # Add healing/speed potions, escape steps on passive stall, and (under P32_SOKO41_LIGHTSPEED_AGENCY_V1)
    # all safe charged offensive/tactical wands so C++17 lightspeed has full tactical agency in 4:1.
    ls_agency_41 = bool(jf_config.P32_SOKO41_LIGHTSPEED_AGENCY_V1 and level.key() == (Level.SOKOBAN, 1))
    if (jf_config.P30_TE2_ZOO_SEARCH_V1 or jf_config.P32_LIGHTSPEED_SIM_V1 or ls_agency_41) and level.dungeon_number == Level.SOKOBAN:
        if not agent.character.prop.polymorph and not agent.character.prop.hallu:
            # 4a. Emergency healing (and speed) potions inside Sokoban
            heal_cut_41 = 0.48 if ls_agency_41 else 0.40
            if 'quaff' not in existing_kinds and hp_frac_e < heal_cut_41:
                heal_rank = {'full healing': 3, 'extra healing': 2, 'healing': 1}
                best_heal = None
                best_heal_key = (-1, -1)
                for it in getattr(agent.inventory, 'items', ()):
                    if not getattr(it, 'is_unambiguous', lambda: False)():
                        continue
                    obj = getattr(it, 'object', None)
                    nm = getattr(obj, 'name', '') if obj is not None else ''
                    cursed = (getattr(it, 'buc', None) == -1) or ('cursed' in (getattr(it, 'text', '') or '').lower() and 'uncursed' not in (getattr(it, 'text', '') or '').lower())
                    if nm in heal_rank:
                        if cursed and hp_frac_e >= 0.25:
                            continue
                        k = (0 if cursed else 1, heal_rank[nm])
                        if k > best_heal_key:
                            best_heal_key = k
                            best_heal = it
                if best_heal is not None:
                    out.append((-1e6 if ls_agency_41 else -3.0, ('quaff', best_heal)))

            # 4b. Legal 1-step escape moves when fight_heur fell back to passive wait/bait (e.g. black pudding stall)
            if 'move' not in existing_kinds and ('wait' in existing_kinds or 'bait' in existing_kinds):
                walkable = np.asarray(level.walkable, dtype=bool)
                objs = np.asarray(level.objects, dtype=np.int16)
                H, W = walkable.shape
                doors = _DOOR_LUT[np.clip(objs, 0, len(_DOOR_LUT) - 1)]
                glyphs = np.asarray(agent.glyphs, dtype=np.int16)
                boulders = _BOULDER_LUT[np.clip(glyphs, 0, len(_BOULDER_LUT) - 1)]
                mon_pos = {(int(m[1]), int(m[2])) for m in monsters}
                for dy, dx in _DIRS8:
                    ny, nx = hy + dy, hx + dx
                    if (ny, nx) in mon_pos:
                        continue
                    if can_step_legal(hy, hx, ny, nx, walkable, doors, boulders, H, W):
                        out.append((-1e6 if ls_agency_41 else -6.0, ('move', dy, dx)))

            # 4c. P32_SOKO41_LIGHTSPEED_AGENCY_V1: expose ALL safe charged offensive/tactical wands along
            # clear rays in Sokoban 4:1 when hurt, losing, or stalled so C++17 lightspeed can evaluate them!
            if ls_agency_41 and (hp_frac_e < 0.60 or agent.losing_fight() or 'wait' in existing_kinds or 'bait' in existing_kinds):
                from .wand_safety import safe_striking_path, wand_affects_species
                _LS_WANDS = frozenset({
                    'fire', 'cold', 'lightning', 'magic missile', 'death',
                    'sleep', 'striking', 'cancellation', 'slow monster',
                })
                existing_zaps = {
                    (int(a[1][1]), int(a[1][2]), id(a[1][3]))
                    for a in out if a[1][0] == 'zap' and len(a[1]) >= 4
                }
                # Collect distinct clear rays to visible hostiles within dist <= 8
                ray_targets: Dict[Tuple[int, int], List[Tuple]] = {}
                walk_w = np.asarray(level.walkable, dtype=bool)
                H_w, W_w = walk_w.shape
                for m in monsters:
                    my, mx = int(m[1]), int(m[2])
                    dy_m, dx_m = my - hy, mx - hx
                    dist_m = max(abs(dy_m), abs(dx_m))
                    if dist_m == 0 or dist_m > 8:
                        continue
                    if dy_m == 0 or dx_m == 0 or abs(dy_m) == abs(dx_m):
                        sy = 0 if dy_m == 0 else (1 if dy_m > 0 else -1)
                        sx = 0 if dx_m == 0 else (1 if dx_m > 0 else -1)
                        if clear_ray(hy, hx, my, mx, walk_w, H_w, W_w):
                            ray_targets.setdefault((sy, sx), []).append(m)
                if ray_targets:
                    inv_items_w = getattr(agent.inventory, 'items', ())
                    for it in inv_items_w:
                        if not getattr(it, 'is_unambiguous', lambda: False)():
                            continue
                        if not getattr(it, 'is_wand', lambda: False)():
                            continue
                        if agent.inventory.is_known_empty(it) or getattr(it, 'comment', '') == 'EMPT':
                            continue
                        if callable(getattr(it, 'has_known_empty_charges', None)) and it.has_known_empty_charges():
                            continue
                        wobj = getattr(it, 'object', None)
                        wnm = getattr(wobj, 'name', '') if wobj is not None else ''
                        if wnm not in _LS_WANDS:
                            continue
                        for (sy, sx), t_mons in ray_targets.items():
                            if (sy, sx, id(it)) in existing_zaps:
                                continue
                            if wnm == 'striking' and not safe_striking_path(agent, sy, sx):
                                continue
                            # Skip if no monster on this ray is affected by this wand
                            if wnm in ('fire', 'cold', 'sleep', 'death', 'striking'):
                                if not any(wand_affects_species(wnm, m[3]) for m in t_mons):
                                    continue
                            elif wnm == 'cancellation':
                                if not any(m[3].mname in _CANCELLABLE_THREATS for m in t_mons):
                                    continue
                            tset = {(int(m[1]), int(m[2]), m) for m in t_mons}
                            # -1e6 priority so heur_idx ALWAYS stays baseline's exact choice unless lightspeed explicitly overrides!
                            out.append((-1e6, ('zap', sy, sx, it, tset)))
                            existing_zaps.add((sy, sx, id(it)))

    return out


def choose_action_v2(
    agent,
    monsters: List[Tuple],
    actions: List[Tuple[float, Tuple]],
    hp_tracker: Optional[MonsterHPTracker] = None,
    *,
    unified_nnue: bool = False,
    unified_direct: bool = False,
    unified_nn_mode: int = 0,
    unified_all_branches: bool = False,
) -> Optional[Tuple[int, float, float, str]]:
    """Run TacticalEngineV2 on a non-trivial combat turn.

    Returns (chosen_action_index, chosen_score, heur_best_score, debug_summary)
    or None if the fight is trivial (fast-path skip).
    """
    if not actions or len(actions) < 2 or not monsters:
        return None
    # Never feed hallucinated fake monster species (e.g. "Vlad the Impaler" on D2) into exact physics
    if agent.character.prop.hallu:
        return None

    bl = agent.blstats
    hy, hx = int(bl.y), int(bl.x)
    hp = float(bl.hitpoints)
    hp_max = float(max(1, bl.max_hitpoints))
    hero_ac = int(bl.armor_class)
    h_spd = hero_speed(agent)
    resists = hero_resistances(agent)
    level = agent.current_level()
    in_soko = (level.dungeon_number == Level.SOKOBAN)
    dive = getattr(agent.global_logic, 'dive', None)

    # Sync public-observation MonsterHPTracker
    hp_map: Dict[Tuple[int, int], Tuple[float, float]] = {}
    if hp_tracker is not None:
        last_dmg = float(getattr(agent, '_te2_last_dmg', 0.0))
        last_pos = getattr(agent, '_te2_last_tpos', None)
        hp_map = hp_tracker.sync_and_estimate(
            level_key=level.key(),
            turn=int(bl.time),
            visible_monsters=monsters,
            last_action_dmg=last_dmg,
            last_target_pos=last_pos,
            last_message=str(getattr(agent, 'message', '') or ''),
        )

    # Select up to 6 closest / highest-threat visible monsters within dist <= 8
    scored_m = []
    max_b95 = 0.0
    sum_dpt = 0.0
    any_special = False
    any_ranged_mon = False

    obs_zapper = None
    if jf_config.P35_TE2_ZAPPER_WAND_V1 and not agent.has_reflection():
        try:
            from ..ranged_knowledge import recent as _recent_zapper
            zp_info = _recent_zapper(agent)
            if zp_info is not None and (int(bl.time) - int(zp_info[2])) <= 15:
                obs_zapper = zp_info
        except Exception:  # noqa: BLE001
            obs_zapper = None

    for m in monsters:
        _, my, mx, mon, _ = m
        my, mx = int(my), int(mx)
        dist = max(abs(my - hy), abs(mx - hx))
        if dist > 8:
            continue
        mname = mon.mname
        prof = get_profile(mname)
        dpt, b95, spec = monster_damage_stats(mname, hero_ac, h_spd, resists)
        r_dmg, r_b95 = _ranged_attack_stats(prof, resists)
        if obs_zapper is not None and mname == obs_zapper[0]:
            zw = obs_zapper[1]
            z_mean, z_b95 = 0.0, 0.0
            if zw == 'death':
                z_mean, z_b95 = 999.0, 999.0
            elif zw == 'sleep':
                if 'sleep' not in resists:
                    z_mean, z_b95 = 25.0, 40.0
            elif zw == 'fire':
                if 'fire' not in resists:
                    z_mean, z_b95 = 21.0, 32.0
            elif zw == 'cold':
                if 'cold' not in resists:
                    z_mean, z_b95 = 21.0, 32.0
            elif zw == 'lightning':
                if 'elec' not in resists:
                    z_mean, z_b95 = 21.0, 32.0
            elif zw == 'striking':
                z_mean, z_b95 = 13.0, 24.0
            elif zw == 'magic missile':
                z_mean, z_b95 = 7.5, 14.0
            if z_mean > r_dmg:
                r_dmg = z_mean
            if z_b95 > r_b95:
                r_b95 = z_b95
        if b95 > max_b95:
            max_b95 = b95
        sum_dpt += dpt + r_dmg
        if spec >= 4.0 or mname in _PASSIVE_ONLY_RANGED:
            any_special = True
        if r_dmg > 0.0:
            any_ranged_mon = True
        priority_key = (dpt + r_dmg + 0.5 * spec + 0.25 * b95) / max(1.0, float(dist))
        scored_m.append((priority_key, my, mx, mon, prof, dpt, b95, spec, r_dmg, r_b95))

    if not scored_m:
        return None

    # Surgical activation gate: skip trivial D1-D3 XP grinding (zero early-game churn!)
    # Activate ONLY when genuinely hurt, facing meaningful burst/DPT relative to HP, or special/ranged threats.
    soko_zoo_v1 = bool(in_soko and jf_config.P30_TE2_ZOO_SEARCH_V1)
    heur_idx0 = max(range(len(actions)), key=lambda i: actions[i][0])
    heur_kind0 = actions[heur_idx0][1][0]
    soko_passive_stall = (soko_zoo_v1 or (in_soko and jf_config.P32_SOKO41_LIGHTSPEED_AGENCY_V1)) and heur_kind0 in ('wait', 'bait') and any(
        max(abs(m[1] - hy), abs(m[2] - hx)) <= 1 for m in scored_m
    )
    is_nontrivial = (
        hp < 0.65 * hp_max
        or max_b95 >= max(14.0, 0.25 * hp)
        or sum_dpt >= max(6.5, 0.14 * hp)
        or any_special
        or any_ranged_mon
        or soko_passive_stall
    )
    if not is_nontrivial:
        return None

    scored_m.sort(key=lambda x: x[0], reverse=True)
    top_m = scored_m[:6]

    mon_statics: List[MonStatic] = []
    init_mons: List[Tuple[int, int, int, float, float, int]] = []
    for idx, (_, my, mx, mon, prof, dpt, b95, spec, r_dmg, r_b95) in enumerate(top_m):
        mname = mon.mname
        m_spd = float(prof.speed if prof is not None else max(3, getattr(mon, 'mmove', 12) or 12))
        spd_r = max(0.1, m_spd / h_spd)
        # Convert per-hero-turn stats back to exact per-monster-action stats for the 12-tick clock
        exp_act = dpt / spd_r
        burst_acts = max(1.0, math.ceil(spd_r))
        b95_act = b95 / burst_acts
        spec_act = spec / spd_r
        respects = True if dive is None else (not dive._ignores_elbereth(mon))
        is_stalk = bool(getattr(mon, 'mflags2', 0) & _M2_STALK)
        est_hp, max_hp = hp_map.get((my, mx), (MonsterHPTracker.initial_hp(mname, getattr(mon, 'mlevel', 1)), MonsterHPTracker.initial_hp(mname, getattr(mon, 'mlevel', 1))))
        mon_statics.append(MonStatic(
            name=mname,
            speed=m_spd,
            ac=int(prof.ac if prof is not None else getattr(mon, 'ac', 5)),
            level=int(prof.level if prof is not None else getattr(mon, 'mlevel', 1)),
            exp_dmg_act=exp_act,
            burst95_act=b95_act,
            special_act=spec_act,
            ranged_dmg_act=r_dmg,
            ranged_burst_act=r_b95,
            respects_elbereth=respects,
            is_stalker=is_stalk,
            is_feye=(mname == 'floating eye'),
            is_spore=(mname == 'gas spore'),
            is_pyrolisk=(mname == 'pyrolisk'),
            resists=(prof.resists if prof is not None else frozenset()),
            max_hp=max_hp,
            is_cancellable=(mname in _CANCELLABLE_THREATS),
        ))
        # Initialize energy at 6.0 (half-tick average phase) so even slower monsters threaten realistically
        init_mons.append((my, mx, idx, float(est_hp), 6.0, 0))

    walkable = np.asarray(level.walkable, dtype=bool)
    objs = np.asarray(level.objects, dtype=np.int16)
    H, W = walkable.shape
    objs_c = np.clip(objs, 0, len(_DOOR_LUT) - 1)
    doors = _DOOR_LUT[objs_c]
    glyphs = np.asarray(agent.glyphs, dtype=np.int16)
    boulders = _BOULDER_LUT[np.clip(glyphs, 0, len(_BOULDER_LUT) - 1)] if in_soko else None
    opaque = None
    if soko_zoo_v1:
        opaque = ((~walkable) & (~_TRANSPARENT_LUT[objs_c])) | _CLOSED_DOOR_LUT[objs_c]
        if boulders is not None:
            opaque = opaque | boulders
    deg_map = _precompute_deg_map(walkable, boulders)

    stair_coords, stair_mask = _usable_stairs(agent)
    stairs_dist = _bfs_from_sources(walkable, doors, boulders, stair_coords, max_dist=8) if stair_coords else None

    # Hero weapon / ranged / wand physics
    # CRITICAL: Only enable simulated ranged continuations when ranged is ACTUALLY permitted right now
    # (prevents phantom-dagger melee->move dancing when SOKO_AMMO_HOARD_V2 reserves daggers!).
    m_dmg = hero_melee_damage(agent, target_ac=5)
    has_ranged_act = any(a[1][0] == 'ranged' for a in actions)
    r_dmg, r_rng, r_ammo = hero_ranged_damage(agent, target_ac=5)
    ranged_permitted_now = (r_ammo is not None) or has_ranged_act
    if r_ammo is None and has_ranged_act:
        launcher, ammo = agent.inventory.get_best_ranged_set()
        if ammo is not None:
            r_ammo = ammo
            xl = max(1, int(bl.experience_level))
            r_dmg = max(4.5, 4.5 + 0.25 * xl)
            r_rng = 6
    ammo_cnt = int(getattr(r_ammo, 'count', 0)) if r_ammo is not None else 0

    best_w_name = ''
    best_w_dmg = 0.0
    avail_wands_list: List[str] = []
    avail_wands_seen = set()
    for _, act in actions:
        if act[0] == 'zap' and len(act) >= 4 and act[3] is not None:
            _w = act[3]
            if callable(getattr(_w, 'is_unambiguous', None)):
                wnm = getattr(_w.object, 'name', '') if _w.is_unambiguous() else (
                    'sleep' if {o.name for o in getattr(_w, 'objs', ())} == {'sleep', 'death'} else ''
                )
            else:
                wobj = getattr(_w, 'object', None)
                wnm = getattr(wobj, 'name', '') if wobj is not None else ''
            if wnm and wnm not in avail_wands_seen:
                avail_wands_seen.add(wnm)
                avail_wands_list.append(wnm)
            wd, wdis, _ = _wand_effect(wnm, frozenset(), '')
            eff = wd + (15.0 if wdis > 0 else (14.0 if wdis < 0 else 0.0))
            if eff > best_w_dmg:
                best_w_dmg = eff
                best_w_name = wnm

    # Check if standing on intact Elbereth or able to burn-engrave
    cur_elb = 1.0 if (agent.inventory.engraving_below_me or '').lower() == 'elbereth' else 0.0
    can_eng = bool(
        not agent.character.prop.blind
        and not agent.character.prop.hallu
        and not ((jf_config.P35_WAVE_A_V1 or (jf_config.EARLY_MECH_FIXES_V1 and not in_soko)) and bool(
            int(getattr(bl, 'prop_mask', 0)) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN)
        ))
        and not (jf_config.P35_WAVE_A_V1 and bool(
            dive is not None and (dive.shot_recently() or dive.pyrolisk_gaze_exposed())
        ))
        and not agent.elbereth_blocked()
        and agent.can_engrave()
    )
    # Check if hero carries a burn/permanent engraving tool (athame, wand of fire/lightning)
    eng_prob = 0.72
    try:
        for it in agent.inventory.items:
            if it.is_unambiguous() and it.object.name in ('athame', 'fire', 'lightning'):
                if it.object.name == 'athame' or not agent.inventory.is_known_empty(it):
                    eng_prob = 0.96
                    break
    except Exception:  # noqa: BLE001
        pass

    pray_ok = False
    try:
        pray_ok = bool(not getattr(agent, 'prayer_failed', False) and agent.is_safe_to_pray(500))
    except Exception:  # noqa: BLE001
        pass

    # Preserve Sokoban 4:1 zoo chokepoint safety wall (matches fight_heur.py:1047-1050)
    zoo_wall_x = None
    if jf_config.SOKO_ZOO_CHOKE_HOLD_V1 and level.key() == (Level.SOKOBAN, 1) and hx in (49, 50) and 10 <= hy <= 18:
        if any(m[1] <= 48 for m in init_mons):
            zoo_wall_x = 49 if hx == 50 else 48

    ctx = SimContext(
        H=H,
        W=W,
        walkable=walkable,
        doors=doors,
        boulders=boulders,
        objects=objs,
        h_speed=h_spd,
        hp_max=hp_max,
        melee_dmg=m_dmg,
        ranged_dmg=r_dmg,
        ranged_range=max(1, r_rng),
        ammo_count=ammo_cnt,
        can_ranged=(ranged_permitted_now and r_dmg > 0.0 and ammo_cnt > 0),
        can_engrave=can_eng,
        engrave_prob=eng_prob,
        pray_ok=pray_ok,
        in_soko=in_soko,
        stairs_dist=stairs_dist,
        usable_stairs_mask=stair_mask,
        zoo_choke_wall_x=zoo_wall_x,
        mon_statics=tuple(mon_statics),
        best_wand_name=best_w_name,
        best_wand_dmg=best_w_dmg,
        deg_map=deg_map,
        opaque=opaque,
        avail_wands=tuple(avail_wands_list),
        soko_zoo_v1=soko_zoo_v1,
    )

    root_state = SimState(
        hy=hy,
        hx=hx,
        hp=hp,
        p_dead=0.0,
        elbereth=cur_elb,
        escaped=False,
        resource_cost=0.0,
        monsters=tuple(init_mons),
    )

    # Evaluate all root actions with 4-ply beam-expectimax
    root_acts = [a[1] for a in actions]
    intree_scorer = None
    nn_pack = None
    search_bw = 3
    snap_shared = None
    if unified_nnue and len(actions) >= 2 and not agent.character.prop.hallu:
        from .unified_combat import build_nn_pack, resolve_value_net
        u_model = resolve_value_net(in_soko=in_soko)
        if u_model is not None:
            from .tactical_features import capture_public_tactical_snapshot
            snap_shared = capture_public_tactical_snapshot(agent, monsters=monsters)
            nn_pack = build_nn_pack(
                u_model,
                snap_shared,
                mon_statics,
                nn_mode=int(unified_nn_mode),
                w_surv=float(jf_config.UNIFIED_COMBAT_W_SURV),
                w_hp=float(jf_config.UNIFIED_COMBAT_W_HP),
                surv_anchor=float(jf_config.UNIFIED_COMBAT_SURV_ANCHOR),
            )
    elif jf_config.P31_TE2_INTREE_3HEAD_V1 and len(actions) >= 2 and not agent.character.prop.hallu:
        # Activate in-tree NN only on genuinely contested/dangerous fights (0% overhead on trivial fights)
        min_m_dist = min((max(abs(m[0] - hy), abs(m[1] - hx)) for m in init_mons), default=99)
        if hp < 0.78 * hp_max or len(init_mons) >= 2 or min_m_dist <= 2:
            in_soko41_it = in_soko and (level.key() == (Level.SOKOBAN, 1))
            if in_soko41_it and jf_config.P31_MLP_SOKO41_PATH:
                it_path = jf_config.P31_MLP_SOKO41_PATH
            else:
                it_path = jf_config.P31_MLP_SOKO_PATH if in_soko else jf_config.P31_MLP_PRE_PATH
            if it_path:
                from .tactical_mlp import get_cached_model
                it_model = get_cached_model(it_path)
                if it_model is not None:
                    from .tactical_features import capture_public_tactical_snapshot, extract_sim_leaf_features
                    snap_shared = capture_public_tactical_snapshot(agent, monsters=monsters)
                    w_s = float(jf_config.P31_TE2_INTREE_W_SURV)
                    w_w = float(jf_config.P31_TE2_INTREE_W_WIN)
                    use_v2_it = (it_model.w1.shape[0] == 120)
                    if use_v2_it:
                        from .tactical_features_v2 import extract_sim_leaf_features_v2
                    search_bw = max(3, int(jf_config.P31_TE2_INTREE_BEAM_WIDTH))

                    def _intree_leaf_scorer(states):
                        X_l = (
                            extract_sim_leaf_features_v2(agent, snap_shared, states, ctx)
                            if use_v2_it else extract_sim_leaf_features(snap_shared, states, ctx)
                        )
                        rps, _rhp, rpw = it_model.predict_batch_3head(X_l)
                        bon = np.zeros(len(states), dtype=np.float32)
                        for idx_s, st_s in enumerate(states):
                            if st_s.hp <= 0.0:
                                pt = 0.0
                            elif st_s.escaped:
                                pt = max(0.0, 1.0 - float(st_s.p_dead)) * 0.999
                            elif not st_s.monsters:
                                pt = max(0.0, 1.0 - float(st_s.p_dead)) * 0.995
                            else:
                                pt = max(0.0, 1.0 - float(st_s.p_dead)) * float(rps[idx_s])
                            b_val = w_s * (pt - 0.85)
                            if rpw is not None and w_w != 0.0:
                                b_val += w_w * (float(rpw[idx_s]) - 0.35)
                            bon[idx_s] = b_val
                        return bon

                    intree_scorer = _intree_leaf_scorer

    sim_out = beam_expectimax_search(
        root_state, root_acts, ctx, depth=4, beam_width=search_bw,
        leaf_scorer=intree_scorer, nn_pack=nn_pack,
    )

    heur_idx = max(range(len(actions)), key=lambda i: actions[i][0])
    best_idx = max(range(len(actions)), key=lambda i: (sim_out[i][0], actions[i][0]))
    h_score, h_st = sim_out[heur_idx]
    b_score, b_st = sim_out[best_idx]

    if unified_direct:
        # Full collapse: unified 4-ply C++17 NNUE search picks directly without fight_heur
        # override-margin gating (retain only the two hard domain safety guards).
        if best_idx != heur_idx:
            h_kind = actions[heur_idx][1][0]
            b_kind = actions[best_idx][1][0]
            if h_kind == 'pickup' and h_st.p_dead < 0.03 and hp >= 0.40 * hp_max:
                best_idx = heur_idx
                b_score = h_score
            elif (h_kind == 'elbereth'
                    and b_kind in ('melee', 'kick')
                    and hp < 0.35 * hp_max
                    and not (b_st.root_kills >= 1 and b_st.p_dead < 0.01)):
                best_idx = heur_idx
                b_score = h_score
    elif best_idx != heur_idx:
        # Require meaningful improvement to override baseline (prevents noisy twitching & protects safe pickups/Elbereth)
        h_kind = actions[heur_idx][1][0]
        b_kind = actions[best_idx][1][0]
        # Inside Sokoban with SOKO_RESCUE mode (TACTICAL_ENGINE_V2_SOKO=False):
        if in_soko and not jf_config.TACTICAL_ENGINE_V2_SOKO and not unified_all_branches:
            if soko_zoo_v1:
                # Strictly zero-churn Sokoban rescue: keep the exact Package 29 p_dead>=0.08 rescue gate
                # AND rescue passive wait/bait stalls next to an adjacent damaging threat (e.g. black pudding).
                surv_cut = (h_st.p_dead >= 0.08 and b_st.p_dead <= h_st.p_dead - 0.05 and b_score >= h_score + 6.0)
                pyro_exp = bool(dive is not None and hasattr(dive, 'pyrolisk_gaze_exposed') and dive.pyrolisk_gaze_exposed())
                intact_safe_elb = (
                    cur_elb >= 0.99 and not pyro_exp
                    and not any(
                        not ms.respects_elbereth and max(abs(m[0] - hy), abs(m[1] - hx)) <= 1
                        for m, ms in zip(init_mons, mon_statics)
                    )
                )
                stall_cut = (
                    h_kind in ('wait', 'bait')
                    and not intact_safe_elb
                    and any(max(abs(m[0] - hy), abs(m[1] - hx)) <= 1 for m in init_mons)
                    and b_st.p_dead <= h_st.p_dead
                    and b_score >= h_score + 12.0
                )
                if not (surv_cut or stall_cut):
                    best_idx = heur_idx
                    b_score = h_score
            elif not (h_st.p_dead >= 0.08 and b_st.p_dead <= h_st.p_dead - 0.05 and b_score >= h_score + 6.0):
                best_idx = heur_idx
                b_score = h_score
        # Never override safe underfoot ammo pickup (preserves Sokoban quiver!)
        elif h_kind == 'pickup' and h_st.p_dead < 0.03 and hp >= 0.40 * hp_max:
            best_idx = heur_idx
            b_score = h_score
        # Never override baseline's emergency Elbereth into a risky melee swing at low HP
        elif (h_kind == 'elbereth'
                and b_kind in ('melee', 'kick')
                and hp < 0.35 * hp_max
                and not (b_st.root_kills >= 1 and b_st.p_dead < 0.01)):
            best_idx = heur_idx
            b_score = h_score
        else:
            risk_cut = (h_st.p_dead >= 0.06 and b_st.p_dead <= h_st.p_dead - 0.04)
            margin = 10.0 if h_st.p_dead < 0.03 else 4.0
            if not risk_cut and b_score < h_score + margin:
                best_idx = heur_idx
                b_score = h_score

    # Optional 4-ply simulated leaf neural-net survival gate (skipped when unified_nnue already scored in-tree):
    use_p31_v2 = bool(jf_config.P31_TE2_NN_LEAF_V2)
    if (not unified_nnue) and (use_p31_v2 or jf_config.P30_TE2_NN_LEAF_GATE_V1) and len(actions) >= 2 and not agent.character.prop.hallu:
        in_soko41 = in_soko and (level.key() == (Level.SOKOBAN, 1))
        if use_p31_v2:
            if in_soko41 and (jf_config.P31_MLP_SOKO41_PATH or float(jf_config.P31_MLP_SOKO41_GATE_CUT) > 0.0):
                nn_cut = float(jf_config.P31_MLP_SOKO41_GATE_CUT) if float(jf_config.P31_MLP_SOKO41_GATE_CUT) > 0.0 else float(jf_config.P31_MLP_SOKO_GATE_CUT)
                nn_delta = float(jf_config.P31_MLP_SOKO41_GATE_DELTA) if float(jf_config.P31_MLP_SOKO41_GATE_CUT) > 0.0 else float(jf_config.P31_MLP_SOKO_GATE_DELTA)
                nn_path = jf_config.P31_MLP_SOKO41_PATH or jf_config.P31_MLP_SOKO_PATH
            else:
                nn_cut = float(jf_config.P31_MLP_SOKO_GATE_CUT if in_soko else jf_config.P31_MLP_PRE_GATE_CUT)
                nn_delta = float(jf_config.P31_MLP_SOKO_GATE_DELTA if in_soko else jf_config.P31_MLP_PRE_GATE_DELTA)
                nn_path = jf_config.P31_MLP_SOKO_PATH if in_soko else jf_config.P31_MLP_PRE_PATH
        else:
            if in_soko41 and (jf_config.P30_MLP_SOKO41_PATH or float(jf_config.P30_MLP_SOKO41_GATE_CUT) > 0.0):
                nn_cut = float(jf_config.P30_MLP_SOKO41_GATE_CUT) if float(jf_config.P30_MLP_SOKO41_GATE_CUT) > 0.0 else float(jf_config.P30_MLP_SOKO_GATE_CUT)
                nn_delta = float(jf_config.P30_MLP_SOKO41_GATE_DELTA) if float(jf_config.P30_MLP_SOKO41_GATE_CUT) > 0.0 else float(jf_config.P30_MLP_SOKO_GATE_DELTA)
                nn_path = jf_config.P30_MLP_SOKO41_PATH or jf_config.P30_MLP_SOKO_PATH or jf_config.TACTICAL_VALUE_MLP_PATH
            else:
                nn_cut = float(jf_config.P30_MLP_SOKO_GATE_CUT if in_soko else jf_config.P30_MLP_PRE_GATE_CUT)
                nn_delta = float(jf_config.P30_MLP_SOKO_GATE_DELTA if in_soko else jf_config.P30_MLP_PRE_GATE_DELTA)
                nn_path = (jf_config.P30_MLP_SOKO_PATH if in_soko else jf_config.P30_MLP_PRE_PATH) or jf_config.TACTICAL_VALUE_MLP_PATH
        blend_w = float(jf_config.P31_TE2_INSEARCH_BLEND_WEIGHT) if use_p31_v2 else 0.0
        if (nn_cut > 0.0 or blend_w > 0.0) and nn_path:
            from .tactical_mlp import get_cached_model
            nn_model = get_cached_model(nn_path)
            if nn_model is not None:
                from .tactical_features import capture_public_tactical_snapshot, extract_sim_leaf_features
                snap_nn = snap_shared if snap_shared is not None else capture_public_tactical_snapshot(agent, monsters=monsters)
                leaf_states = [pair[1] for pair in sim_out]
                if nn_model.w1.shape[0] == 120:
                    from .tactical_features_v2 import extract_sim_leaf_features_v2
                    X_leaves = extract_sim_leaf_features_v2(agent, snap_nn, leaf_states, ctx)
                else:
                    X_leaves = extract_sim_leaf_features(snap_nn, leaf_states, ctx)
                raw_ps, raw_hp, raw_pw = nn_model.predict_batch_3head(X_leaves)
                p_tot = np.empty(len(leaf_states), dtype=np.float32)
                for idx_l, st_l in enumerate(leaf_states):
                    if st_l.hp <= 0.0:
                        p_tot[idx_l] = 0.0
                    elif st_l.escaped:
                        p_tot[idx_l] = max(0.0, 1.0 - float(st_l.p_dead)) * 0.999
                    elif not st_l.monsters:
                        p_tot[idx_l] = max(0.0, 1.0 - float(st_l.p_dead)) * 0.995
                    else:
                        p_tot[idx_l] = max(0.0, 1.0 - float(st_l.p_dead)) * float(raw_ps[idx_l])
                cur_pt = float(p_tot[best_idx])
                cur_st = leaf_states[best_idx]
                cur_kind = actions[best_idx][1][0]
                safe_pickup = (cur_kind == 'pickup' and cur_st.p_dead < 0.03 and hp >= 0.40 * hp_max)
                if not safe_pickup and nn_cut > 0.0 and (1.0 - cur_pt) >= nn_cut:
                    alpha_hp_nn = float(jf_config.P30_MLP_GATE_ALPHA_HP)
                    max_win_drop = float(jf_config.P31_TE2_ROOT_MAX_WIN_DROP) if (use_p31_v2 and raw_pw is not None) else 1.0
                    cur_pw = float(raw_pw[best_idx]) if raw_pw is not None else 0.5
                    eligible = [
                        i for i in range(len(actions))
                        if leaf_states[i].p_dead <= cur_st.p_dead + 0.03
                        and (raw_pw is None or float(raw_pw[i]) >= cur_pw - max_win_drop)
                    ]
                    if eligible:
                        nn_best = max(
                            eligible,
                            key=lambda i: (
                                float(p_tot[i])
                                + (0.25 * float(raw_pw[i]) if raw_pw is not None else 0.0)
                                + alpha_hp_nn * float(np.clip(raw_hp[i], -1.0, 0.5)),
                                sim_out[i][0],
                            ),
                        )
                        if nn_best != best_idx and float(p_tot[nn_best]) >= cur_pt + nn_delta:
                            old_k = actions[best_idx][1][0]
                            best_idx = nn_best
                            b_score = sim_out[best_idx][0]
                            if getattr(agent, '_te2_nn_log_t', -1) != bl.time:
                                agent._te2_nn_log_t = bl.time
                                agent.log(
                                    f'TE2_NN_LEAF override {old_k}->{actions[best_idx][1][0]} '
                                    f'(p_tot {cur_pt:.3f}->{float(p_tot[best_idx]):.3f}, '
                                    f'hp={hp:.0f}/{hp_max:.0f})'
                                )
                elif not safe_pickup and blend_w > 0.0 and (1.0 - cur_pt) >= 0.12:
                    # Risk-bounded smooth leaf-score blending on non-trivial Pre-Soko / Sokoban fights
                    eligible = [
                        i for i in range(len(actions))
                        if leaf_states[i].p_dead <= cur_st.p_dead + 0.02
                    ]
                    if eligible:
                        b_idx = max(
                            eligible,
                            key=lambda i: (sim_out[i][0] + blend_w * float(p_tot[i]), float(p_tot[i])),
                        )
                        if b_idx != best_idx and (sim_out[b_idx][0] + blend_w * float(p_tot[b_idx])) >= (sim_out[best_idx][0] + blend_w * cur_pt + 6.0):
                            best_idx = b_idx
                            b_score = sim_out[best_idx][0]

    # Package 32 opt-in Tier-2 C++17 nethack_lightspeed deep belief-state search (default False)
    ls_enabled = bool(jf_config.P32_LIGHTSPEED_SIM_V1 or jf_config.P32_SOKO41_LIGHTSPEED_AGENCY_V1)
    if ls_enabled and len(actions) >= 2 and not agent.character.prop.hallu:
        soko41 = (in_soko and level.key() == (Level.SOKOBAN, 1))
        allow_ls = soko41 if (jf_config.P32_LIGHTSPEED_SOKO_ONLY or not jf_config.P32_LIGHTSPEED_SIM_V1) else True
        if allow_ls:
            # Tier-2 trigger: only fire on genuine multi-threat, low-HP, or Sokoban 4:1 zoo turns
            cur_st_ls = sim_out[best_idx][1]
            is_high_stakes = (
                soko41
                or cur_st_ls.p_dead >= 0.03
                or hp < 0.65 * hp_max
                or len(init_mons) >= 2
            )
            if is_high_stakes:
                try:
                    from .lightspeed import evaluate_te2_candidates

                    # Unsolved Sokoban guard: protect boulders strictly until all pits/holes are solved
                    soko_unsolved = False
                    if in_soko:
                        if soko41 and callable(getattr(agent, '_soko_top_solved', None)):
                            soko_unsolved = not bool(agent._soko_top_solved())
                        else:
                            pits_mask = getattr(level, 'objects', None)
                            if pits_mask is not None:
                                soko_unsolved = bool(np.any(np.isin(pits_mask, list(G.TRAPS))))
                    te2_act_tuples = [a[1] for a in actions]
                    ls_seed = (int(bl.time) * 2654435761 + int(hy) * 97 + int(hx)) & 0xFFFFFFFFFFFFFFFF
                    ls_res = evaluate_te2_candidates(
                        ctx,
                        root_state,
                        te2_act_tuples,
                        agent,
                        level,
                        soko_unsolved=soko_unsolved,
                        num_worlds=int(jf_config.P32_LIGHTSPEED_NUM_WORLDS),
                        max_plies=int(jf_config.P32_LIGHTSPEED_MAX_PLIES),
                        rollout_beam=int(jf_config.P32_LIGHTSPEED_ROLLOUT_BEAM),
                        seed=ls_seed,
                    )
                    if ls_res is not None:
                        ls_best, ls_evals = ls_res
                        cur_ev = ls_evals[best_idx]
                        # Never pick an action that shatters a boulder in unsolved Sokoban
                        safe_idxs = [i for i, e in enumerate(ls_evals) if e.p_boulder_break == 0.0]
                        if safe_idxs:
                            cand_best = max(safe_idxs, key=lambda i: ls_evals[i].score)
                            cand_ev = ls_evals[cand_best]
                            if jf_config.P32_SOKO41_LIGHTSPEED_AGENCY_V1 and not jf_config.P32_LIGHTSPEED_SIM_V1:
                                # Strict zero-churn agency rescue: override ONLY on lethal risk (>=0.08 -> -0.08+)
                                # OR on an unsafe passive wait/bait stall (e.g. black pudding on Elbereth or pyrolisk gaze).
                                cur_kind_ls = actions[best_idx][1][0]
                                pyro_exp_ls = bool(dive is not None and hasattr(dive, 'pyrolisk_gaze_exposed') and dive.pyrolisk_gaze_exposed())
                                adj_ignorer_ls = any(
                                    not ms.respects_elbereth and max(abs(m[0] - hy), abs(m[1] - hx)) <= 1
                                    for m, ms in zip(init_mons, mon_statics)
                                )
                                surv_override = (
                                    cur_ev.p_dead >= 0.08
                                    and (cur_ev.p_dead - cand_ev.p_dead) >= 0.08
                                )
                                score_override = (
                                    cur_kind_ls in ('wait', 'bait')
                                    and (adj_ignorer_ls or pyro_exp_ls)
                                    and cand_ev.p_dead <= cur_ev.p_dead
                                    and (cand_ev.score - cur_ev.score) >= 20.0
                                )
                            else:
                                surv_override = (
                                    cur_ev.p_dead >= float(jf_config.P32_LIGHTSPEED_MIN_PDEAD)
                                    and (cur_ev.p_dead - cand_ev.p_dead) >= float(jf_config.P32_LIGHTSPEED_MIN_PDEAD_DROP)
                                )
                                score_override = (
                                    cand_ev.p_dead <= cur_ev.p_dead + 0.01
                                    and (cand_ev.score - cur_ev.score) >= float(jf_config.P32_LIGHTSPEED_MIN_SCORE_GAIN)
                                )
                            if os.environ.get('NHLS_DEBUG'):
                                import sys as _sys
                                print(
                                    f"[NHLS] T{bl.time} ({hy},{hx}) hp={hp:.0f}/{hp_max:.0f} "
                                    f"cur={actions[best_idx][1][0]}(pd={cur_ev.p_dead:.2f},sc={cur_ev.score:.1f}) "
                                    f"cand={actions[cand_best][1][0]}(pd={cand_ev.p_dead:.2f},sc={cand_ev.score:.1f}) "
                                    f"ovr={cand_best != best_idx and (surv_override or score_override)}",
                                    file=_sys.stderr, flush=True,
                                )
                            if cand_best != best_idx and (surv_override or score_override):
                                old_k = actions[best_idx][1][0]
                                best_idx = cand_best
                                b_score = sim_out[best_idx][0]
                                if getattr(agent, '_te2_ls_log_t', -1) != bl.time:
                                    agent._te2_ls_log_t = bl.time
                                    agent.log(
                                        f'TE2_LIGHTSPEED override {old_k}->{actions[best_idx][1][0]} '
                                        f'(p_dead {cur_ev.p_dead:.2f}->{cand_ev.p_dead:.2f}, '
                                        f'sc {cur_ev.score:.1f}->{cand_ev.score:.1f}, hp={hp:.0f}/{hp_max:.0f})'
                                    )
                except Exception as _exc:  # noqa: BLE001
                    if os.environ.get('NHLS_DEBUG'):
                        import sys as _sys, traceback as _tb
                        print(f"[NHLS_ERR] {_exc!r}", file=_sys.stderr, flush=True)
                        _tb.print_exc(file=_sys.stderr)

    # Record expected damage & target pos for MonsterHPTracker on next turn
    chosen_act = actions[best_idx][1]
    if chosen_act[0] in ('melee', 'kick'):
        agent._te2_last_dmg = m_dmg * (0.6 if chosen_act[0] == 'kick' else 1.0)
        agent._te2_last_tpos = (hy + int(chosen_act[1]), hx + int(chosen_act[2]))
    elif chosen_act[0] == 'ranged':
        agent._te2_last_dmg = r_dmg
        sy = 0 if chosen_act[1] == 0 else (1 if chosen_act[1] > 0 else -1)
        sx = 0 if chosen_act[2] == 0 else (1 if chosen_act[2] > 0 else -1)
        tpos = None
        for my, mx, *_ in init_mons:
            dy, dx = my - hy, mx - hx
            if (dy == 0 and sy == 0 and dx * sx > 0) or (dx == 0 and sx == 0 and dy * sy > 0) or (abs(dy) == abs(dx) and dy * sy > 0 and dx * sx > 0):
                tpos = (my, mx)
                break
        agent._te2_last_tpos = tpos
    else:
        agent._te2_last_dmg = 0.0
        agent._te2_last_tpos = None

    dbg = (
        f"TE2 {actions[heur_idx][1][0]}({h_score:.1f})->{chosen_act[0]}({b_score:.1f}) "
        f"hp={hp:.0f}/{hp_max:.0f} spd={h_spd:.0f} n={len(init_mons)}"
    )
    return best_idx, b_score, h_score, dbg
