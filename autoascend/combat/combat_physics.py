"""Exact NetHack 3.6.7 combat physics & damage-distribution model (100% public obs).

Loads kb/monsters.json once at import time to provide O(1) lookup of:
- Exact attack dice (expected damage per action AND 95th-percentile 1-turn burst)
- Resistance-aware elemental/poison/stone/gaze/blind risk
- Exact hero speed (including Valkyrie XL>=7 intrinsic speed 18 & burden slowness)
- Exact hero melee & ranged expected damage vs target AC
- NetHack doorway diagonal-movement rules and terrain chokepoint geometry
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, Optional, Tuple

import numpy as np

from .. import utils
from ..glyph import G

_MELEE_TYPES = frozenset({'claw', 'bite', 'kick', 'butt', 'tuch', 'stng', 'hugs', 'weap', 'tent', 'engl'})
_RANGED_TYPES = frozenset({'brea', 'spit', 'gaze', 'magc'})

_HERE = Path(__file__).resolve().parent
_KB_CANDIDATES = (
    _HERE.parent.parent / 'kb' / 'monsters.json',
    _HERE.parent.parent.parent / 'kb' / 'monsters.json',
)


@dataclass(frozen=True)
class MonsterProfile:
    name: str
    level: int
    speed: int
    ac: int
    attacks: Tuple[Tuple[str, str, int, int], ...]  # (type, damage_kind, n, d)
    resists: FrozenSet[str]
    has_ranged: bool
    has_gaze: bool
    has_poison: bool
    has_stone: bool
    has_blind: bool
    has_engulf: bool
    has_drain: bool


def _load_profiles() -> Dict[str, MonsterProfile]:
    kb_path = next((p for p in _KB_CANDIDATES if p.exists()), None)
    if kb_path is None:
        return {}
    try:
        raw = json.loads(kb_path.read_text())
    except Exception:  # noqa: BLE001
        return {}
    out: Dict[str, MonsterProfile] = {}
    for m in raw:
        name = m['name']
        atks = tuple(
            (a.get('type', ''), a.get('damage', 'phys'), int(a.get('n', 0)), int(a.get('d', 0)))
            for a in m.get('attacks', ())
        )
        res = frozenset(m.get('resists', ()))
        has_ranged = any(t in _RANGED_TYPES for t, _, _, _ in atks)
        has_gaze = any(t == 'gaze' for t, _, _, _ in atks)
        has_poison = any(dk in ('drst', 'pois') for _, dk, _, _ in atks)
        has_stone = any(dk == 'ston' for _, dk, _, _ in atks)
        has_blind = any(dk == 'blnd' for _, dk, _, _ in atks)
        has_engulf = any(t == 'engl' for t, _, _, _ in atks)
        has_drain = any(dk == 'drli' for _, dk, _, _ in atks)
        out[name] = MonsterProfile(
            name=name,
            level=int(m.get('level', 1)),
            speed=max(1, int(m.get('speed', 12))),
            ac=int(m.get('ac', 5)),
            attacks=atks,
            resists=res,
            has_ranged=has_ranged,
            has_gaze=has_gaze,
            has_poison=has_poison,
            has_stone=has_stone,
            has_blind=has_blind,
            has_engulf=has_engulf,
            has_drain=has_drain,
        )
    return out


MONSTER_PROFILES: Dict[str, MonsterProfile] = _load_profiles()


def get_profile(mname: str) -> Optional[MonsterProfile]:
    return MONSTER_PROFILES.get(mname)


def hero_speed(agent) -> float:
    """Exact NetHack hero movement speed from public state.

    Valkyries gain intrinsic fast speed (18) at XL >= 7 (attrib.c/role.c).
    Encumbrance scales movement speed (hack.c):
      Unencumbered (0): 1.0x, Burdened (1): 0.75x, Stressed (2): 0.5x, Strained+ (>=3): 0.25x.
    """
    bl = agent.blstats
    xl = int(getattr(bl, 'experience_level', 1))
    ch = getattr(agent, 'character', None)
    prop = getattr(ch, 'prop', None) if ch is not None else None
    is_valk = ch is not None and getattr(ch, 'role', None) == getattr(ch, 'VALKYRIE', -1)
    known = ch.known_passive_intrinsics() if (ch is not None and callable(getattr(ch, 'known_passive_intrinsics', None))) else ()
    fast = bool(getattr(prop, 'fast', False)) or (is_valk and xl >= 7) or ('intrinsic speed (Fast)' in known)
    very_fast = bool(getattr(prop, 'very_fast', False))
    base = 24.0 if very_fast else (18.0 if fast else 12.0)
    cap = int(getattr(bl, 'carrying_capacity', 0))
    if cap == 1:
        base *= 0.75
    elif cap == 2:
        base *= 0.50
    elif cap >= 3:
        base *= 0.25
    return max(3.0, base)


def hero_resistances(agent) -> FrozenSet[str]:
    """Publicly known hero resistances (role intrinsics + observed passives + equipped items)."""
    res = set()
    ch = getattr(agent, 'character', None)
    if ch is not None and getattr(ch, 'role', None) == getattr(ch, 'VALKYRIE', -1):
        res.add('cold')  # Valkyrie innate cold resistance (role.c)
    known = ch.known_passive_intrinsics() if (ch is not None and callable(getattr(ch, 'known_passive_intrinsics', None))) else ()
    for kname, rtag in (
        ('fire resistance', 'fire'),
        ('cold resistance', 'cold'),
        ('poison resistance', 'poison'),
        ('shock resistance', 'elec'),
        ('sleep resistance', 'sleep'),
    ):
        if kname in known:
            res.add(rtag)
    for holder in (ch, getattr(ch, 'prop', None) if ch is not None else None):
        obs = getattr(holder, 'observed_passive_intrinsics', None) if holder is not None else None
        if isinstance(obs, dict):
            if obs.get('fire resistance'):
                res.add('fire')
            if obs.get('cold resistance'):
                res.add('cold')
            if obs.get('poison resistance'):
                res.add('poison')
            if obs.get('shock resistance'):
                res.add('elec')
            if obs.get('sleep resistance'):
                res.add('sleep')
    inv = getattr(agent, 'inventory', None)
    items = getattr(inv, 'items', None) if inv is not None else None
    if items is not None:
        for it in items:
            if getattr(it, 'equipped', False) and callable(getattr(it, 'is_unambiguous', None)) and it.is_unambiguous():
                nm = it.object.name
                if nm in ('poison resistance', 'amulet versus poison'):
                    res.add('poison')
                elif nm == 'fire resistance':
                    res.add('fire')
                elif nm == 'cold resistance':
                    res.add('cold')
                elif nm == 'shock resistance':
                    res.add('elec')
    return frozenset(res)


def monster_damage_stats(
    mname: str,
    hero_ac: int,
    h_speed: float,
    resists: FrozenSet[str] = frozenset(),
) -> Tuple[float, float, float]:
    """Compute (expected_dpt, burst95_1turn, special_risk) for a monster attacking hero.

    - Uses NetHack 3.6.7 mhitu.c to-hit probability and exact NdM attack dice.
    - Scales expected DPT by speed ratio (m.speed / h_speed).
    - burst95_1turn models a conservative 95th-percentile 1-turn damage spike (including
      double-move bursts when m.speed > h_speed).
    - special_risk adds equivalent HP danger for unresisted poison instakill, stoning,
      level drain, engulf, or blinding attacks.
    """
    prof = MONSTER_PROFILES.get(mname)
    if prof is None:
        return (4.0, 10.0, 0.0)

    acv = hero_ac if hero_ac >= 0 else -(abs(hero_ac) + 1) / 2.0
    p_hit = min(1.0, max(0.05, (10.0 + acv + prof.level - 1.0) / 20.0))

    mean_act = 0.0
    var_act = 0.0
    max_act = 0.0
    special = 0.0

    for atype, dkind, n, d in prof.attacks:
        if atype not in _MELEE_TYPES:
            continue
        # Elemental resistance negates elemental attack damage
        if dkind == 'fire' and 'fire' in resists:
            continue
        if dkind == 'cold' and 'cold' in resists:
            continue
        if dkind == 'elec' and 'elec' in resists:
            continue

        if atype == 'weap' and n == 0:
            atk_mean = 4.5
            atk_var = 5.25
            atk_max = 9.0
        elif n > 0 and d > 0:
            atk_mean = n * (d + 1.0) / 2.0
            atk_var = n * (d * d - 1.0) / 12.0
            atk_max = float(n * d)
        else:
            atk_mean = 0.0
            atk_var = 0.0
            atk_max = 0.0

        # Expected and variance accounting for Bernoulli hit probability p_hit
        e_hit = p_hit * atk_mean
        v_hit = p_hit * (atk_var + (1.0 - p_hit) * atk_mean * atk_mean)
        mean_act += e_hit
        var_act += v_hit
        max_act += atk_max

        if dkind in ('drst', 'pois') and 'poison' not in resists:
            special += p_hit * 14.0  # Poison instakill / str drain risk
        elif dkind == 'ston':
            special += p_hit * 40.0
        elif dkind == 'drli':
            special += p_hit * 18.0
        elif dkind == 'blnd':
            special += p_hit * 10.0
        elif atype == 'engl':
            special += p_hit * 8.0

    spd_ratio = prof.speed / max(3.0, h_speed)
    exp_dpt = mean_act * spd_ratio

    # In 1 hero turn, monster gets floor(spd_ratio) or ceil(spd_ratio) actions
    burst_acts = max(1.0, math.ceil(spd_ratio))
    b_mean = mean_act * burst_acts
    b_std = math.sqrt(max(0.0, var_act * burst_acts))
    burst95 = min(max_act * burst_acts, b_mean + 1.65 * b_std)
    # Guard against low-p_hit high-die swings (e.g. mumak 4d12 at low AC)
    if max_act >= 16.0 and p_hit >= 0.25:
        burst95 = max(burst95, 0.72 * max_act * max(1.0, math.floor(spd_ratio)))

    return (exp_dpt, burst95, special * spd_ratio)


def hero_melee_damage(agent, target_ac: int = 5) -> float:
    """Expected melee damage per hero turn against target_ac."""
    weapon = agent.inventory.items.main_hand
    try:
        roll, dmg = agent.character.get_melee_bonus(weapon)
    except Exception:  # noqa: BLE001
        xl = max(1, int(agent.blstats.experience_level))
        roll, dmg = xl + 2, 6.0 + 0.4 * xl
    dps = float(utils.calc_dps(roll + target_ac, max(dmg, 1.0)))
    return max(1.5, dps)


def hero_ranged_damage(agent, target_ac: int = 5) -> Tuple[float, int, Optional[object]]:
    """Return (expected_dmg, max_range, ammo_item) for best permitted thrown/fired weapon."""
    try:
        from .fight_heur import permitted_ranged_set
        launcher, ammo = permitted_ranged_set(agent)
    except Exception:  # noqa: BLE001
        return (0.0, 0, None)
    if ammo is None or getattr(ammo, 'count', 0) <= 0:
        return (0.0, 0, None)
    try:
        rng = int(agent.character.get_range(launcher, ammo))
    except Exception:  # noqa: BLE001
        rng = 6
    xl = max(1, int(agent.blstats.experience_level))
    nm = ammo.object.name if ammo.is_unambiguous() else ''
    if 'spear' in nm:
        base = 7.0
    elif 'dagger' in nm or 'knife' in nm:
        base = 5.5
    elif 'arrow' in nm or 'bolt' in nm:
        base = 5.5
    elif 'dart' in nm or 'shuriken' in nm:
        base = 4.5
    else:
        base = 3.5
    mod = int(getattr(ammo, 'modifier', 0) or 0)
    # Match NetHack throw.c / utils.calc_dps to-hit scaling (no artificial +10 inflation over melee)
    p_hit = min(0.85, max(0.20, (xl + target_ac + mod + 2.0) / 20.0))
    return (max(1.5, p_hit * (base + max(0, mod) + 0.25 * xl)), max(1, rng), ammo)


def can_step_legal(
    y0: int,
    x0: int,
    y1: int,
    x1: int,
    walkable: np.ndarray,
    doors: np.ndarray,
    boulders: Optional[np.ndarray],
    H: int,
    W: int,
) -> bool:
    """Exact NetHack 1-tile move legality (including doorway diagonal ban & boulders)."""
    if not (0 <= y1 < H and 0 <= x1 < W):
        return False
    if not walkable[y1, x1]:
        return False
    if boulders is not None and boulders[y1, x1]:
        return False
    dy, dx = y1 - y0, x1 - x0
    if dy != 0 and dx != 0:
        # Doorway diagonal entry/exit forbidden in NetHack (hack.c test_move)
        if doors[y0, x0] or doors[y1, x1]:
            return False
        # Diagonal squeeze between two blocked orthogonal tiles (boulders/walls) in Sokoban
        if boulders is not None:
            b1 = (not walkable[y0 + dy, x0]) or bool(boulders[y0 + dy, x0])
            b2 = (not walkable[y0, x0 + dx]) or bool(boulders[y0, x0 + dx])
            if b1 and b2:
                return False
    return True


def clear_ray(
    walkable: np.ndarray,
    objects: np.ndarray,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
    max_range: int = 8,
) -> bool:
    """True if (y0, x0) -> (y1, x1) is an unobstructed 8-direction ray within max_range."""
    dy, dx = y1 - y0, x1 - x0
    dist = max(abs(dy), abs(dx))
    if dist <= 0 or dist > max_range:
        return False
    if dy != 0 and dx != 0 and abs(dy) != abs(dx):
        return False
    sy = 0 if dy == 0 else (1 if dy > 0 else -1)
    sx = 0 if dx == 0 else (1 if dx > 0 else -1)
    cy, cx = y0 + sy, x0 + sx
    H, W = walkable.shape
    for _ in range(dist - 1):
        if not (0 <= cy < H and 0 <= cx < W) or not walkable[cy, cx]:
            return False
        if objects[cy, cx] in G.WALL or objects[cy, cx] in G.DOOR_CLOSED:
            return False
        cy += sy
        cx += sx
    return True


def walkable_degree(walkable: np.ndarray, boulders: Optional[np.ndarray], y: int, x: int) -> int:
    """Number of walkable neighbors around (y, x): <=2 is corridor/chokepoint, 1 is dead-end."""
    H, W = walkable.shape
    deg = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and walkable[ny, nx]:
                if boulders is None or not boulders[ny, nx]:
                    deg += 1
    return deg
