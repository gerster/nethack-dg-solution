"""Public-observation ego-centric features + full 384x24 NetHack monster encyclopedia for Pre-Soko Combat RL.

Produces:
  - grid: float32 array (25, 21, 21) centered on hero (hy, hx)
      ch0..23 : continuous terrain, stairs, Elbereth, dynamic monster physics, rays, chokes
      ch24    : lossless monster species ID (0=none, 1..381=mnum+1, 382=GLYPH_INVISIBLE, 383=Warning)
  - vec:  float32 array (64,) hero vitals, statuses, prayer state, full wand/potion kit, encounter summary
  - static MON_ENC_TABLE: float32 (384, 24) exact NetHack kb/monsters.json attributes (resistances,
    attack types, level, AC, speed, MR, difficulty, Elbereth-ignorer) for zero-shot rare-monster detail.
"""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import nle.nethack as nh
import numpy as np

from .. import ranged_knowledge
try:
    from .. import _fastgrid as _FG
except Exception:
    _FG = None
from ..combat.combat_physics import (
    get_profile,
    hero_melee_damage,
    hero_ranged_damage,
    hero_resistances,
    hero_speed,
    monster_damage_stats,
)
from ..combat.monster_hp_tracker import MonsterHPTracker
from ..glyph import G, Hunger, SS
from ..item import flatten_items
from ..level import Level
from ..presoko_rl.features import exact_rnz350_major_fail_prob

GRID_SIZE = 21
GRID_HALF = GRID_SIZE // 2
GRID_CONT_CHANNELS = 24
GRID_SPECIES_CHANNEL = 24
GRID_CHANNELS = 25
MON_VOCAB_SIZE = 384   # 0=none, 1..381=mnum+1, 382=GLYPH_INVISIBLE, 383=Warning
MON_ENC_DIM = 24       # Static kb/monsters.json encyclopedia features per species
MON_EMB_DIM = 16       # Learned species residual embedding dim
MON_FUSED_DIM = 32     # 16 (projected encyclopedia) + 16 (learned species residual)
CONV_IN_CHANNELS = GRID_CONT_CHANNELS + MON_FUSED_DIM  # 24 + 32 = 56
VEC_DIM = 64

SCHEMA_VERSION = 'presoko_combat_rl_v1_g25x21x21_m384enc24e16_v64_a29'
SCHEMA_SHA256 = hashlib.sha256(SCHEMA_VERSION.encode('utf-8')).hexdigest()[:16]

_DIRS_8: Tuple[Tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, 1), (1, 1),
    (1, 0), (1, -1), (0, -1), (-1, -1),
)

_ELBERETH_IGNORING_NAMES = frozenset({
    'minotaur', 'elf', 'woodland-elf', 'green-elf', 'grey-elf', 'elf-lord', 'elvenking',
    'human', 'soldier', 'sergeant', 'lieutenant', 'captain', 'watchman', 'watch captain',
    'shopkeeper', 'guard', 'prisoner', 'oracle', 'aligned priest', 'high priest',
    'nurse', 'rogue', 'archeologist', 'barbarian', 'caveman', 'cavewoman',
    'healer', 'knight', 'monk', 'priest', 'priestess', 'ranger', 'samurai', 'tourist',
    'valkyrie', 'wizard', 'angel', 'aleax', 'archon', 'couatl', 'ki-rin',
    'floating eye', 'gas spore', 'yellow light', 'black light',
    'blue jelly', 'spotted jelly', 'ochre jelly', 'acid blob',
    'brown mold', 'yellow mold', 'green mold', 'red mold', 'shrieker', 'violet fungus',
})

_PASSIVE_HAZARD_NAMES = frozenset({
    'floating eye', 'gas spore', 'cockatrice', 'chickatrice',
    'blue jelly', 'spotted jelly', 'ochre jelly', 'acid blob',
    'brown mold', 'yellow mold', 'green mold', 'red mold',
    'freezing sphere', 'flaming sphere', 'shocking sphere',
})

_AURA_THREAT_NAMES = frozenset({
    'cockatrice', 'chickatrice', 'gas spore', 'pyrolisk',
    'mind flayer', 'master mind flayer',
    'water nymph', 'mountain nymph', 'wood nymph', 'rust monster', 'disenchanter',
})

_DAMAGE_WANDS = frozenset({'death', 'fire', 'cold', 'lightning', 'magic missile', 'striking'})
_CONTROL_WANDS = frozenset({'sleep', 'slow monster', 'cancellation'})
_BURN_ELB_WANDS = frozenset({'fire', 'lightning', 'digging'})
_HEAL_FULL = frozenset({'full healing'})
_HEAL_EXTRA = frozenset({'extra healing'})
_HEAL_BASE = frozenset({'healing'})
_BUFF_POTIONS = frozenset({'speed', 'see invisible', 'gain ability'})

_MNAME_TO_SPECIES_ID: Dict[str, int] = {}
for _mi in range(int(nh.NUMMONS)):
    try:
        _nm = (nh.permonst(_mi).mname or '').lower()
        if _nm and _nm not in _MNAME_TO_SPECIES_ID:
            _MNAME_TO_SPECIES_ID[_nm] = _mi + 1
    except Exception:
        pass


def _build_monster_encyclopedia_table() -> np.ndarray:
    """Build exact static (384, 24) float32 monster attribute table from kb/monsters.json."""
    table = np.zeros((MON_VOCAB_SIZE, MON_ENC_DIM), dtype=np.float32)
    here = Path(__file__).resolve().parent
    kb_candidates = (
        here.parent.parent / 'kb' / 'monsters.json',
        here.parent.parent.parent / 'kb' / 'monsters.json',
    )
    kb_path = next((p for p in kb_candidates if p.exists()), None)
    if kb_path is not None:
        raw = json.loads(kb_path.read_text())
        for m in raw:
            mid = int(m.get('id', -1))
            if not (0 <= mid < 381):
                continue
            sid = mid + 1
            name = (m.get('name') or '').lower()
            res = set(m.get('resists') or ())
            atks = m.get('attacks') or ()
            atk_types = {a.get('type', '') for a in atks}
            atk_dams = {a.get('damage', '') for a in atks}
            v = table[sid]
            # Core stats (6)
            v[0] = np.clip(float(m.get('level', 1)) / 20.0, 0.0, 2.0)
            v[1] = np.clip(float(m.get('speed', 12)) / 24.0, 0.0, 2.0)
            v[2] = np.clip(float(m.get('ac', 5)) / 10.0, -1.5, 1.5)
            v[3] = np.clip(float(m.get('mr', 0)) / 100.0, 0.0, 1.5)
            v[4] = np.clip(float(m.get('difficulty', 1)) / 20.0, 0.0, 2.0)
            v[5] = np.clip(float(m.get('size', 2)) / 5.0, 0.0, 1.5)
            # Resistances / immunities for exact wand targeting (7)
            v[6] = 1.0 if 'fire' in res else 0.0
            v[7] = 1.0 if 'cold' in res else 0.0
            v[8] = 1.0 if 'sleep' in res else 0.0
            v[9] = 1.0 if 'elec' in res else 0.0
            v[10] = 1.0 if 'poison' in res else 0.0
            v[11] = 1.0 if 'acid' in res else 0.0
            v[12] = 1.0 if 'disint' in res else 0.0
            # Special attack / danger capabilities (11)
            v[13] = 1.0 if ('drst' in atk_dams or 'pois' in atk_dams) else 0.0
            v[14] = 1.0 if ('parl' in atk_dams or 'stun' in atk_dams) else 0.0
            v[15] = 1.0 if 'drli' in atk_dams else 0.0
            v[16] = 1.0 if (name.startswith('were') or 'were' in name) else 0.0
            v[17] = 1.0 if ('stgd' in atk_dams or 'stli' in atk_dams) else 0.0
            v[18] = 1.0 if ('rust' in atk_dams or 'corr' in atk_dams or 'acid' in atk_dams) else 0.0
            v[19] = 1.0 if 'engl' in atk_types else 0.0
            v[20] = 1.0 if bool(atk_types & {'brea', 'spit', 'magc'}) else 0.0
            v[21] = 1.0 if 'gaze' in atk_types else 0.0
            v[22] = 1.0 if ('slep' in atk_dams or 'conf' in atk_dams or 'blnd' in atk_dams) else 0.0
            v[23] = 1.0 if (name in _ELBERETH_IGNORING_NAMES or name.startswith(('giant ', 'elf')) and 'elf' in name) else 0.0

    # 382: GLYPH_INVISIBLE generic hostile prior
    table[382, 0] = 0.35
    table[382, 1] = 0.50
    table[382, 4] = 0.35
    # 383: Valkyrie Warning glyph
    table[383, 0] = 0.40
    table[383, 1] = 0.50
    table[383, 4] = 0.40
    return table


MON_ENC_TABLE: np.ndarray = _build_monster_encyclopedia_table()


def _species_id_for_tile(glyph: int, mon: Optional[object]) -> int:
    if mon is not None:
        mnum = getattr(mon, 'mnum', None)
        if mnum is not None:
            mi = int(mnum)
            if 0 <= mi < 381:
                return mi + 1
        mn = (getattr(mon, 'mname', '') or '').lower()
        if mn in _MNAME_TO_SPECIES_ID:
            return _MNAME_TO_SPECIES_ID[mn]
    if glyph == nh.GLYPH_INVISIBLE:
        return 382
    if glyph in G.INVISIBLE_MON:
        return 383
    return 0


def _ensure_hp_tracker(agent) -> MonsterHPTracker:
    tr = getattr(agent, '_presoko_combat_hp_tracker', None)
    if tr is None:
        tr = MonsterHPTracker()
        agent._presoko_combat_hp_tracker = tr
    return tr


def _tile_elbereth_level(agent, y: int, x: int) -> float:
    bl = agent.blstats
    if int(bl.y) == y and int(bl.x) == x:
        engr = (getattr(agent.inventory, 'engraving_below_me', '') or '').lower()
        if 'elbereth' in engr:
            # Check burned/permanent engraving via known engraving type if tracked
            etype = str(getattr(agent.inventory, 'engraving_type_below_me', '') or '').lower()
            if any(k in etype for k in ('burn', 'engrav', 'semi', 'perm')):
                return 1.0
            return 0.5
    lv = agent.current_level()
    em = getattr(lv, 'elbereth_tiles', None)
    if em and (y, x) in em:
        return 1.0 if em[(y, x)] == 'perm' else 0.5
    return 0.0


_DOOR_CLOSED_TUPLE = tuple(G.DOOR_CLOSED)
_ONES_MASK_CACHE: Dict[Tuple[int, int], np.ndarray] = {}
_EXP_DIST_LUT = np.exp(-np.arange(32, dtype=np.float32) / 8.0)


def _bfs_to_glyphs(level, targets: Set[int], max_dist: int = 30) -> Tuple[np.ndarray, int]:
    objs = level.objects
    walk = level.walkable
    H, W = objs.shape

    n_t = len(targets)
    if n_t == 0:
        return np.full((H, W), -1, dtype=np.int16), 999
    if n_t == 1:
        t0 = next(iter(targets))
        tmask = (objs == t0)
    elif n_t == 2:
        t0, t1 = targets
        tmask = (objs == t0) | (objs == t1)
    else:
        tmask = np.isin(objs, list(targets))

    ys, xs = np.nonzero(tmask)
    if ys.size == 0:
        return np.full((H, W), -1, dtype=np.int16), 999

    if _FG is not None and H * W <= 4096:
        passable = walk | tmask
        for dc in _DOOR_CLOSED_TUPLE:
            passable |= (objs == dc)
        if passable.dtype != np.bool_ or not passable.flags.c_contiguous:
            passable = np.ascontiguousarray(passable, dtype=np.bool_)
        ones = _ONES_MASK_CACHE.get((H, W))
        if ones is None:
            ones = np.ones((H, W), dtype=np.bool_)
            _ONES_MASK_CACHE[(H, W)] = ones
        dist32 = _FG.bfs(int(ys[0]), int(xs[0]), passable, ones, True)
        if ys.size > 1:
            for k in range(1, ys.size):
                dk = _FG.bfs(int(ys[k]), int(xs[k]), passable, ones, True)
                better = (dk >= 0) & ((dist32 < 0) | (dk < dist32))
                if better.any():
                    dist32 = np.where(better, dk, dist32)
        if max_dist >= 0:
            dist32[dist32 > max_dist] = -1
        return dist32.astype(np.int16), 0

    dist = np.full((H, W), -1, dtype=np.int16)
    q = collections.deque()
    for k in range(ys.size):
        y, x = int(ys[k]), int(xs[k])
        dist[y, x] = 0
        q.append((y, x))
    while q:
        cy, cx = q.popleft()
        nd = int(dist[cy, cx]) + 1
        if nd > max_dist:
            continue
        for dy, dx in _DIRS_8:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < H and 0 <= nx < W and dist[ny, nx] == -1:
                if walk[ny, nx] or objs[ny, nx] in G.DOOR_CLOSED or objs[ny, nx] in targets:
                    dist[ny, nx] = nd
                    q.append((ny, nx))
    return dist, 0


def _monster_ignores_elbereth(agent, mon) -> bool:
    gl = getattr(agent, 'global_logic', None)
    dive = getattr(gl, 'dive', None) if gl is not None else None
    if dive is not None and callable(getattr(dive, '_ignores_elbereth', None)):
        try:
            return bool(dive._ignores_elbereth(mon))
        except Exception:
            pass
    mname = (getattr(mon, 'mname', '') or '').lower()
    return mname in _ELBERETH_IGNORING_NAMES


def extract_presoko_combat_features(
    agent,
    *,
    turns_in_encounter: int = 0,
    hp_at_encounter_start: Optional[int] = None,
    exact_align_est: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (grid[25, 21, 21], vec[64]) strictly from public observations."""
    bl = agent.blstats
    lv = agent.current_level()
    lkey = lv.key()
    hy, hx = int(bl.y), int(bl.x)
    hp = max(1, int(bl.hitpoints))
    max_hp = max(1, int(bl.max_hitpoints))
    ac = int(bl.armor_class)
    xl = int(bl.experience_level)
    depth = int(bl.depth)
    turn = int(bl.time)
    hunger = int(bl.hunger_state)
    cap = int(getattr(bl, 'carrying_capacity', 0))

    h_spd = hero_speed(agent)
    resists = hero_resistances(agent)
    melee_dpt = max(1.5, hero_melee_damage(agent, target_ac=4))
    ranged_dpt = 0.0
    try:
        r_info = hero_ranged_damage(agent, target_ac=4)
        ranged_dpt = float(r_info[0]) if isinstance(r_info, tuple) else float(r_info)
    except Exception:
        ranged_dpt = 0.0

    up_dist_map, _ = _bfs_to_glyphs(lv, set(G.STAIR_UP), max_dist=30)
    dn_dist_map, _ = _bfs_to_glyphs(lv, set(G.STAIR_DOWN), max_dist=30)
    st_up_here = int(up_dist_map[hy, hx]) if (0 <= hy < up_dist_map.shape[0] and 0 <= hx < up_dist_map.shape[1] and up_dist_map[hy, hx] >= 0) else 30
    st_dn_here = int(dn_dist_map[hy, hx]) if (0 <= hy < dn_dist_map.shape[0] and 0 <= hx < dn_dist_map.shape[1] and dn_dist_map[hy, hx] >= 0) else 30

    vis_mons = agent.get_visible_monsters()
    hp_tracker = _ensure_hp_tracker(agent)
    hp_map = hp_tracker.sync_and_estimate(
        level_key=lkey,
        turn=turn,
        visible_monsters=vis_mons,
        last_message=str(getattr(agent, 'message', '') or ''),
    )

    zapper_info = ranged_knowledge.recent(agent)
    zapper_name = zapper_info[0].lower() if zapper_info is not None else ''

    mon_by_pos: Dict[Tuple[int, int], Tuple] = {}
    for m in vis_mons:
        mon_by_pos[(int(m[1]), int(m[2]))] = m

    pm = agent.monster_tracker.peaceful_monster_mask
    objs = lv.objects
    glyphs = agent.glyphs
    walkable = lv.walkable
    H, W = objs.shape

    grid = np.zeros((GRID_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float32)

    adj_hostiles = 0
    vis_hostiles = 0
    sum_adj_dpt = 0.0
    sum_adj_b95 = 0.0
    max_vis_b95 = 0.0
    min_hostile_bfs = 15.0
    los_ranged_count = 0
    ranged_positions = []
    aura_positions = []
    hostile_positions = []

    for (my, mx), m in mon_by_pos.items():
        if pm[my, mx] or glyphs[my, mx] in G.PETS:
            continue
        mon = m[3]
        mname = (getattr(mon, 'mname', 'unknown') or 'unknown').lower()
        vis_hostiles += 1
        hostile_positions.append((my, mx))
        bfs_d = int(m[0])
        if bfs_d >= 0 and float(bfs_d) < min_hostile_bfs:
            min_hostile_bfs = float(bfs_d)
        d_cheb = max(abs(my - hy), abs(mx - hx))
        dpt, b95, spec = monster_damage_stats(mname, ac, h_spd, resists)
        tb95 = b95 + 0.5 * spec
        if tb95 > max_vis_b95:
            max_vis_b95 = tb95
        if d_cheb <= 1:
            adj_hostiles += 1
            sum_adj_dpt += dpt + 0.35 * spec
            sum_adj_b95 += tb95
        prof = get_profile(mname)
        is_ranged = (prof is not None and (prof.has_ranged or prof.has_gaze)) or (zapper_name and zapper_name in mname)
        if is_ranged:
            ranged_positions.append((my, mx))
            if d_cheb <= 12:
                dy, dx = my - hy, mx - hx
                if dy == 0 or dx == 0 or abs(dy) == abs(dx):
                    los_ranged_count += 1
        if mname in _AURA_THREAT_NAMES:
            aura_positions.append((my, mx))

    has_refl = bool(callable(getattr(agent, 'has_reflection', None)) and agent.has_reflection())

    # ch20: 8-dir ranged/wand line-of-fire from hostiles
    if ranged_positions:
        ray_val = 0.4 if has_refl else 1.0
        for rmy, rmx in ranged_positions:
            for rdy, rdx in _DIRS_8:
                cy, cx = rmy, rmx
                for _ in range(12):
                    cy += rdy
                    cx += rdx
                    if not (0 <= cy < H and 0 <= cx < W):
                        break
                    co = objs[cy, cx]
                    if co in G.WALL or co in G.STONE or co in G.DOOR_CLOSED or co in G.BOULDER:
                        break
                    lgy, lgx = cy - hy + GRID_HALF, cx - hx + GRID_HALF
                    if 0 <= lgy < GRID_SIZE and 0 <= lgx < GRID_SIZE:
                        if ray_val > grid[20, lgy, lgx]:
                            grid[20, lgy, lgx] = ray_val

    # ch19: 8-dir hero-ray toward any visible hostile
    for rdy, rdx in _DIRS_8:
        cy, cx = hy, hx
        ray_tiles = []
        hit_hostile = False
        for _ in range(10):
            cy += rdy
            cx += rdx
            if not (0 <= cy < H and 0 <= cx < W):
                break
            co = objs[cy, cx]
            if co in G.WALL or co in G.STONE or co in G.DOOR_CLOSED or co in G.BOULDER:
                break
            ray_tiles.append((cy - hy + GRID_HALF, cx - hx + GRID_HALF))
            if (cy, cx) in mon_by_pos and not pm[cy, cx] and glyphs[cy, cx] not in G.PETS:
                hit_hostile = True
                break
        if hit_hostile:
            for lgy, lgx in ray_tiles:
                if 0 <= lgy < GRID_SIZE and 0 <= lgx < GRID_SIZE:
                    grid[19, lgy, lgx] = 1.0

    # ch22: 1-tile aura around special-threat monsters
    for amy, amx in aura_positions:
        for ady in (-1, 0, 1):
            for adx in (-1, 0, 1):
                if ady == 0 and adx == 0:
                    continue
                lgy, lgx = (amy + ady) - hy + GRID_HALF, (amx + adx) - hx + GRID_HALF
                if 0 <= lgy < GRID_SIZE and 0 <= lgx < GRID_SIZE:
                    grid[22, lgy, lgx] = max(grid[22, lgy, lgx], 0.5)

    sleeping_mask = getattr(agent.monster_tracker, 'sleeping_mask', None)
    fleeing_mask = getattr(agent.monster_tracker, 'fleeing_mask', None)

    for gy in range(GRID_SIZE):
        y = hy + gy - GRID_HALF
        if not (0 <= y < H):
            grid[1, gy, :] = 1.0
            continue
        for gx in range(GRID_SIZE):
            x = hx + gx - GRID_HALF
            if not (0 <= x < W):
                grid[1, gy, gx] = 1.0
                continue
            o = objs[y, x]
            g = glyphs[y, x]
            is_walk = bool(walkable[y, x])
            if is_walk:
                grid[0, gy, gx] = 1.0
                # ch18: corridor/choke indicator
                wn = 0
                for ddy, ddx in _DIRS_8:
                    ny, nx = y + ddy, x + ddx
                    if 0 <= ny < H and 0 <= nx < W and walkable[ny, nx]:
                        wn += 1
                if wn <= 2:
                    grid[18, gy, gx] = 1.0
                elif wn <= 3:
                    grid[18, gy, gx] = 0.5
            elif o in G.DOOR_CLOSED:
                grid[1, gy, gx] = 0.5
            else:
                grid[1, gy, gx] = 1.0

            if o in G.TRAPS:
                grid[2, gy, gx] = 1.0
            elif o in G.FOUNTAIN or o in G.ALTAR:
                grid[2, gy, gx] = 0.25
            if o in G.STAIR_UP or g in G.STAIR_UP:
                grid[3, gy, gx] = 1.0
            if o in G.STAIR_DOWN or g in G.STAIR_DOWN:
                grid[4, gy, gx] = 1.0
            ud = int(up_dist_map[y, x])
            if ud >= 0:
                grid[5, gy, gx] = _EXP_DIST_LUT[ud] if ud < 32 else float(np.exp(-ud / 8.0))
            dd = int(dn_dist_map[y, x])
            if dd >= 0:
                grid[6, gy, gx] = _EXP_DIST_LUT[dd] if dd < 32 else float(np.exp(-dd / 8.0))
            grid[7, gy, gx] = _tile_elbereth_level(agent, y, x)

            pos_yx = (y, x)
            mon_for_sid = None
            if pos_yx in mon_by_pos:
                m = mon_by_pos[pos_yx]
                mon = m[3]
                mon_for_sid = mon
                if bool(pm[y, x]) or (g in G.PETS):
                    grid[17, gy, gx] = 1.0
                else:
                    mname = (getattr(mon, 'mname', 'unknown') or 'unknown').lower()
                    dpt, b95, spec = monster_damage_stats(mname, ac, h_spd, resists)
                    prof = get_profile(mname)
                    m_spd = float(prof.speed) if prof is not None else 12.0
                    est_hp, _ = hp_map.get(pos_yx, (MonsterHPTracker.initial_hp(mname, int(getattr(mon, 'mlevel', 1) or 1)), 20.0))

                    grid[8, gy, gx] = 1.0
                    grid[9, gy, gx] = float(np.clip((dpt + 0.35 * spec) / max_hp, 0.0, 2.0))
                    grid[10, gy, gx] = float(np.clip((b95 + 0.5 * spec) / hp, 0.0, 2.0))
                    grid[11, gy, gx] = float(np.clip(m_spd / max(3.0, h_spd), 0.0, 3.0))
                    grid[12, gy, gx] = float(np.clip((est_hp / melee_dpt) / 10.0, 0.0, 2.0))
                    if _monster_ignores_elbereth(agent, mon):
                        grid[13, gy, gx] = 1.0
                    if (prof is not None and (prof.has_ranged or prof.has_gaze)) or (zapper_name and zapper_name in mname):
                        grid[14, gy, gx] = 1.0
                    if mname in _PASSIVE_HAZARD_NAMES:
                        grid[15, gy, gx] = 1.0
                    if mname in _AURA_THREAT_NAMES:
                        grid[22, gy, gx] = 1.0
                    if sleeping_mask is not None and sleeping_mask[y, x]:
                        grid[16, gy, gx] = 1.0
                    elif fleeing_mask is not None and fleeing_mask[y, x]:
                        grid[16, gy, gx] = 0.5
            elif g == nh.GLYPH_INVISIBLE:
                grid[8, gy, gx] = 0.5
                grid[9, gy, gx] = float(np.clip(6.0 / max_hp, 0.0, 2.0))
                grid[10, gy, gx] = float(np.clip(14.0 / hp, 0.0, 2.0))
                grid[11, gy, gx] = 1.0
                grid[12, gy, gx] = 0.4
                grid[21, gy, gx] = 1.0
            elif g in G.INVISIBLE_MON:
                grid[21, gy, gx] = 0.5

            grid[GRID_SPECIES_CHANNEL, gy, gx] = float(_species_id_for_tile(int(g), mon_for_sid))

    # ch23: hero center + 1-step safe escape tiles (walkable, no hostile adjacent)
    grid[23, GRID_HALF, GRID_HALF] = 1.0
    exits_unblocked = 0
    for ddy, ddx in _DIRS_8:
        ny, nx = hy + ddy, hx + ddx
        if 0 <= ny < H and 0 <= nx < W and walkable[ny, nx]:
            if (ny, nx) not in mon_by_pos:
                exits_unblocked += 1
                if not any(max(abs(ny - mmy), abs(nx - mmx)) <= 1 for mmy, mmx in hostile_positions):
                    grid[23, GRID_HALF + ddy, GRID_HALF + ddx] = 0.5

    # Inventory / kit features
    inv = getattr(agent, 'inventory', None)
    items = list(flatten_items(getattr(inv, 'items', None) or ())) if inv is not None else []
    has_excal = 0.0
    ranged_ammo = 0
    dmg_w_cnt = 0
    w_fire = w_cold = w_elec = w_mm = w_strike = w_death = 0.0
    w_sleep = w_ctrl_other = w_tele = w_dig = w_burn_elb = 0.0
    hp_full = hp_extra = hp_base = 0
    has_buff_pot = 0.0
    has_unihorn = 0.0
    has_scare = 0.0

    for it in items:
        txt = str(getattr(it, 'text', '') or '')
        cnt = int(getattr(it, 'count', 1) or 1)
        if 'Excalibur' in txt:
            has_excal = 1.0
        if not (callable(getattr(it, 'is_unambiguous', None)) and it.is_unambiguous()):
            continue
        nm = getattr(getattr(it, 'object', None), 'name', '')
        cat = getattr(it, 'category', None)
        if cat == nh.WAND_CLASS and not (inv is not None and inv.is_known_empty(it)):
            if nm in _DAMAGE_WANDS:
                dmg_w_cnt += 1
            if nm == 'fire':
                w_fire = 1.0
            elif nm == 'cold':
                w_cold = 1.0
            elif nm == 'lightning':
                w_elec = 1.0
            elif nm == 'magic missile':
                w_mm = 1.0
            elif nm == 'striking':
                w_strike = 1.0
            elif nm == 'death':
                w_death = 1.0
            if nm == 'sleep':
                w_sleep = 1.0
            elif nm in ('slow monster', 'cancellation'):
                w_ctrl_other = 1.0
            if nm == 'teleportation':
                w_tele = 1.0
            if nm == 'digging':
                w_dig = 1.0
            if nm in _BURN_ELB_WANDS:
                w_burn_elb = 1.0
        elif cat == nh.POTION_CLASS:
            if nm in _HEAL_FULL:
                hp_full += cnt
            elif nm in _HEAL_EXTRA:
                hp_extra += cnt
            elif nm in _HEAL_BASE:
                hp_base += cnt
            elif nm in _BUFF_POTIONS:
                has_buff_pot = 1.0
        elif cat == nh.TOOL_CLASS and nm == 'unicorn horn':
            has_unihorn = 1.0
        elif cat == nh.SCROLL_CLASS and nm == 'scare monster':
            has_scare = 1.0
        elif cat == nh.WEAPON_CLASS and ('dagger' in nm or nm in ('dart', 'shuriken', 'spear', 'elven spear', 'orcish spear', 'dwarvish spear')) and not getattr(it, 'equipped', False):
            ranged_ammo += cnt

    # Statuses & prayer
    prop = getattr(getattr(agent, 'character', None), 'prop', None)
    cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION]) if getattr(agent, 'last_observation', None) is not None else 0
    is_blind = 1.0 if ((cond & nh.BL_MASK_BLIND) or bool(getattr(prop, 'blind', False))) else 0.0
    is_conf = 1.0 if ((cond & nh.BL_MASK_CONF) or bool(getattr(prop, 'confusion', False))) else 0.0
    is_stun = 1.0 if ((cond & nh.BL_MASK_STUN) or bool(getattr(prop, 'stun', False))) else 0.0
    is_hallu = 1.0 if ((cond & nh.BL_MASK_HALLU) or bool(getattr(prop, 'hallu', False))) else 0.0
    is_sick = 1.0 if bool(cond & (nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL)) else 0.0
    hands_welded = 1.0 if (callable(getattr(agent, 'hands_welded', None)) and agent.hands_welded()) else 0.0
    can_eng = 1.0 if (callable(getattr(agent, 'can_engrave', None)) and agent.can_engrave()) else 0.0

    lpt = getattr(agent, 'last_prayer_turn', None)
    pf = 1.0 if getattr(agent, 'prayer_failed', False) else 0.0
    pgap = 2000 if lpt is None else max(0, turn - int(lpt))
    p_rnz = 0.0 if lpt is None else exact_rnz350_major_fail_prob(pgap)
    safe_p900 = 1.0 if (pf == 0.0 and callable(getattr(agent, 'is_safe_to_pray', None)) and agent.is_safe_to_pray(900)) else 0.0
    safe_p1200 = 1.0 if (pf == 0.0 and callable(getattr(agent, 'is_safe_to_pray', None)) and agent.is_safe_to_pray(1200)) else 0.0

    if hunger == Hunger.WEAK and callable(getattr(agent, 'uhunger_weak_estimate', None)):
        est = agent.uhunger_weak_estimate()
        h_margin = float(est) / 50.0 if est is not None else 0.5
    elif hunger >= Hunger.FAINTING:
        h_margin = 0.0
    else:
        h_margin = 1.0

    hp_lost = float(max(0, (hp_at_encounter_start if hp_at_encounter_start is not None else max_hp) - hp)) / float(max_hp)
    in_corr = float(grid[18, GRID_HALF, GRID_HALF])

    vec = np.array([
        # Vitals (12)
        np.clip(hp / float(max_hp), 0.0, 1.2),
        np.clip(hp / 100.0, 0.0, 2.0),
        np.clip(max_hp / 100.0, 0.0, 2.0),
        np.clip(ac / 10.0, -2.5, 1.5),
        np.clip(xl / 12.0, 0.0, 2.0),
        np.clip(depth / 10.0, 0.0, 2.0),
        1.0 if int(lv.dungeon_number) == Level.GNOMISH_MINES else 0.0,
        np.clip(turn / 20000.0, 0.0, 2.5),
        np.clip(h_spd / 24.0, 0.0, 1.5),
        np.clip(cap / 4.0, 0.0, 1.5),
        np.clip(hunger / 5.0, 0.0, 1.2),
        np.clip(h_margin, -0.5, 1.5),
        # Statuses & resistances (10)
        is_blind,
        is_conf,
        is_stun,
        is_hallu,
        is_sick,
        hands_welded,
        1.0 if has_refl else 0.0,
        1.0 if 'poison' in resists else 0.0,
        1.0 if 'fire' in resists else 0.0,
        1.0 if 'magic' in resists else 0.0,
        # Prayer state (6)
        pf,
        np.clip(pgap / 1500.0, 0.0, 2.0),
        np.clip(p_rnz, 0.0, 1.0),
        safe_p900,
        safe_p1200,
        np.clip(exact_align_est / 30.0, -1.5, 2.0),
        # Tactical kit (23)
        has_excal,
        np.clip(melee_dpt / 30.0, 0.0, 2.0),
        np.clip(ranged_dpt / 20.0, 0.0, 2.0),
        np.clip(ranged_ammo / 10.0, 0.0, 2.0),
        np.clip(dmg_w_cnt / 4.0, 0.0, 2.0),
        w_fire, w_cold, w_elec, w_mm, w_strike, w_death,
        w_sleep, w_ctrl_other, w_tele, w_dig, w_burn_elb,
        np.clip(hp_full / 3.0, 0.0, 2.0),
        np.clip(hp_extra / 3.0, 0.0, 2.0),
        np.clip(hp_base / 3.0, 0.0, 2.0),
        has_buff_pot,
        has_unihorn,
        has_scare,
        float(grid[7, GRID_HALF, GRID_HALF]),
        # Encounter threat & escape summary (13)
        can_eng,
        np.clip(adj_hostiles / 4.0, 0.0, 2.0),
        np.clip(vis_hostiles / 8.0, 0.0, 2.0),
        np.clip(sum_adj_dpt / float(max_hp), 0.0, 2.0),
        np.clip(sum_adj_b95 / float(hp), 0.0, 3.0),
        np.clip(max_vis_b95 / float(hp), 0.0, 3.0),
        np.clip(min_hostile_bfs / 10.0, 0.0, 2.0),
        np.clip(los_ranged_count / 3.0, 0.0, 2.0),
        np.clip(st_up_here / 15.0, 0.0, 2.0),
        np.clip(st_dn_here / 15.0, 0.0, 2.0),
        np.clip(turns_in_encounter / 40.0, 0.0, 2.5),
        np.clip(hp_lost, 0.0, 1.5),
        in_corr * 0.5 + (exits_unblocked / 16.0),
    ], dtype=np.float32)
    assert vec.shape == (VEC_DIM,), f'Expected {VEC_DIM}, got {vec.shape}'
    return grid, vec
