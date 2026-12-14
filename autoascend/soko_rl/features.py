"""Public-observation ego-centric semantic features for Sokoban 4:1 Combat RL (v4).

Produces:
  - grid: float32 array of shape (31, 21, 21) centered on hero (hy, hx)
      ch0..25 : v3 continuous semantic terrain / threat / hazard channels
      ch26..29: read-only BotHack 4:1 solver overlay (stance, target boulder, walk/landing corridor, blocker/mimic alert)
      ch30    : lossless monster species ID (0=none, 1..381=mnum+1, 382=GLYPH_INVISIBLE, 383=Warning)
  - vec:  float32 array of shape (76,) hero vitals, kit, statuses, threat & context

100% public observation contract: uses ONLY NLE public obs, AutoAscend public map/inventory
memory, combat_physics.py (kb/monsters.json), MonsterHPTracker, ranged_knowledge.py, and
read-only BotHack Sokoban solver state.
"""
from __future__ import annotations

import collections
import hashlib
from typing import Dict, Optional, Set, Tuple

import nle.nethack as nh
import numpy as np

from ..combat.combat_physics import (
    get_profile,
    hero_melee_damage,
    hero_ranged_damage,
    hero_resistances,
    hero_speed,
    monster_damage_stats,
)
from ..combat.monster_hp_tracker import MonsterHPTracker
from ..combat.public_threat import couldsee_clear_path
from ..glyph import G, SS
from ..item import flatten_items
from ..level import Level
from .. import ranged_knowledge

GRID_SIZE = 21
GRID_HALF = GRID_SIZE // 2
GRID_CONT_CHANNELS = 30
GRID_SPECIES_CHANNEL = 30
GRID_CHANNELS = 31
MON_VOCAB_SIZE = 384   # 0=padding, 1..381=mnum+1, 382=GLYPH_INVISIBLE, 383=Warning
MON_EMB_DIM = 16
CONV_IN_CHANNELS = GRID_CONT_CHANNELS + MON_EMB_DIM  # 30 + 16 = 46
VEC_DIM = 76

SCHEMA_VERSION = 'soko41_rl_v4_g31x21x21_m384e16_v76_a27'
SCHEMA_SHA256 = hashlib.sha256(SCHEMA_VERSION.encode('utf-8')).hexdigest()[:16]

# Exact lowercase monster name -> species ID (1..381) lookup for fallback / synthetic tests
_MNAME_TO_SPECIES_ID: Dict[str, int] = {}
for _m_i in range(int(nh.NUMMONS)):
    try:
        _mn = (nh.permonst(_m_i).mname or '').lower()
        if _mn and _mn not in _MNAME_TO_SPECIES_ID:
            _MNAME_TO_SPECIES_ID[_mn] = _m_i + 1
    except Exception:
        pass

_SOKO41_PRIZE_BH = {
    'soko-4a': ((42, 15), (42, 17), (42, 19)),
    'soko-4b': ((42, 14), (42, 16), (42, 18)),
}

# Monsters that ignore Elbereth in NetHack 3.6.7 (monmove.c) — stored lowercase for exact matching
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

_SPECIAL_THREAT_NAMES = frozenset({
    'cockatrice', 'chickatrice', 'floating eye', 'gas spore', 'pyrolisk',
    'mind flayer', 'master mind flayer',
    'water nymph', 'mountain nymph', 'wood nymph', 'leprechaun',
    'rust monster', 'disenchanter',
})

_AURA_THREAT_NAMES = frozenset({
    'cockatrice', 'chickatrice', 'gas spore', 'pyrolisk',
})

_DIRS_8 = (
    (-1, 0), (-1, 1), (0, 1), (1, 1),
    (1, 0), (1, -1), (0, -1), (-1, -1),
)

_HEAL_FULL = frozenset({'full healing'})
_HEAL_EXTRA = frozenset({'extra healing'})
_HEAL_BASE = frozenset({'healing'})
_BUFF_POTIONS = frozenset({'speed', 'see invisible', 'gain ability'})
_DAMAGE_WANDS = frozenset({'death', 'fire', 'cold', 'lightning', 'magic missile', 'striking'})
_CONTROL_WANDS = frozenset({'sleep', 'teleportation', 'slow monster', 'cancellation'})


def find_target_stairs(agent) -> Optional[Tuple[int, int]]:
    """Locate `>` on Sokoban 4:1 or `<` on Sokoban 4:2 (or memorized 4:2 `<` fallback)."""
    level = agent.current_level()
    lkey = level.key()
    target_glyphs = G.STAIR_DOWN if lkey == (Level.SOKOBAN, 1) else G.STAIR_UP
    objs = level.objects
    glyphs = agent.glyphs
    H, W = objs.shape
    for y in range(H):
        for x in range(W):
            if objs[y, x] in target_glyphs or glyphs[y, x] in target_glyphs:
                return (int(y), int(x))
    if lkey == (Level.SOKOBAN, 2):
        saved = getattr(agent, '_soko41_rl_42_upstair_yx', None)
        if saved is not None:
            return (int(saved[0]), int(saved[1]))
    return None


def compute_bfs_to_stairs(agent, stair_yx: Optional[Tuple[int, int]]) -> np.ndarray:
    """Compute shortest walkable 8-dir BFS distance to stair_yx (inf where unreachable)."""
    level = agent.current_level()
    walkable = level.walkable
    objs = level.objects
    glyphs = agent.glyphs
    H, W = walkable.shape
    dist = np.full((H, W), 999.0, dtype=np.float32)
    if stair_yx is None:
        return dist
    sy, sx = stair_yx
    if not (0 <= sy < H and 0 <= sx < W):
        return dist

    doors = np.isin(objs, list(G.DOOR_OPENED)) | np.isin(objs, list(G.DOOR_CLOSED))

    dist[sy, sx] = 0.0
    q = collections.deque([(sy, sx)])
    while q:
        cy, cx = q.popleft()
        nd = dist[cy, cx] + 1.0
        c_door = bool(doors[cy, cx])
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = cy + dy, cx + dx
                if not (0 <= ny < H and 0 <= nx < W):
                    continue
                if dist[ny, nx] <= nd:
                    continue
                if not walkable[ny, nx]:
                    # Allow stepping through unlocked closed doors along retreat path
                    if objs[ny, nx] not in G.DOOR_CLOSED and glyphs[ny, nx] not in G.DOOR_CLOSED:
                        continue
                if objs[ny, nx] in G.BOULDER or glyphs[ny, nx] in G.BOULDER:
                    continue
                if dy != 0 and dx != 0:
                    if c_door or bool(doors[ny, nx]):
                        continue
                dist[ny, nx] = nd
                q.append((ny, nx))
    return dist


def _monster_ignores_elbereth(mon) -> bool:
    mname = (getattr(mon, 'mname', '') or '').lower()
    if mname in _ELBERETH_IGNORING_NAMES:
        return True
    # Check NetHack monster symbol / flags if available
    try:
        from ..glyph.monflag import M2_HUMAN, M2_ELF
        mf2 = int(getattr(mon, 'mflags2', 0) or 0)
        if mf2 & (M2_HUMAN | M2_ELF):
            return True
    except Exception:
        pass
    mlet = getattr(mon, 'mlet', None)
    if mlet == '@' or mname.startswith('were'):
        return True
    return False


def _estimate_wand_charges(item) -> float:
    """Public charge estimate for a non-empty wand."""
    ch = getattr(item, 'charges', None)
    if ch is not None and ch >= 0:
        return float(ch)
    # Unidentified charge count: conservative estimate based on observed zaps
    zapped = int(getattr(item, 'used_count', 0) or 0)
    return float(max(1, 5 - zapped))


def _tile_elbereth_level(agent, level, y: int, x: int) -> float:
    """1.0 for burned/permanent Elbereth or scare monster, 0.5 for dust Elbereth, 0.0 otherwise."""
    try:
        burned = getattr(agent, '_burned_elbereth', None)
        is_burned_here = (
            burned == (level.key(), y, x)
            or (isinstance(burned, set) and ((y, x) in burned or (level.key(), y, x) in burned))
        )
        # Check standing tile engraving first
        if y == int(agent.blstats.y) and x == int(agent.blstats.x):
            eng = (getattr(agent.inventory, 'engraving_below_me', '') or '').lower()
            if 'elbereth' in eng:
                if is_burned_here:
                    return 1.0
                return 0.5
        if is_burned_here:
            return 1.0
        # Check floor items for scroll of scare monster
        for it in level.items[y, x]:
            if getattr(it, 'is_unambiguous', lambda: False)() and getattr(it.object, 'name', '') == 'scare monster':
                return 1.0
    except Exception:
        pass
    return 0.0


def _ensure_hp_tracker(agent) -> MonsterHPTracker:
    tr = getattr(agent, '_soko41_hp_tracker', None)
    if tr is None:
        tr = MonsterHPTracker()
        agent._soko41_hp_tracker = tr
    return tr


def _extract_species_id(glyph_val: int, mon_obj=None) -> int:
    """Lossless monster species ID in 0..383:
      0      = no monster (padding_idx)
      1..381 = exact NLE mnum + 1 (normal, pet, detected, ridden)
      382    = nh.GLYPH_INVISIBLE (762)
      383    = G.INVISIBLE_MON Warning glyphs (5589..5594)
    """
    gi = int(glyph_val)
    if nh.glyph_is_monster(gi):
        mnum = int(nh.glyph_to_mon(gi))
        if 0 <= mnum < int(nh.NUMMONS):
            return mnum + 1
    if mon_obj is not None:
        mname = (getattr(mon_obj, 'mname', '') or '').lower()
        sid = _MNAME_TO_SPECIES_ID.get(mname, 0)
        if sid > 0:
            return sid
    if gi == int(nh.GLYPH_INVISIBLE):
        return 382
    if gi in G.INVISIBLE_MON:
        return 383
    return 0


def _in_41_east_prize_corridor(y: int, x: int) -> bool:
    return (x == 50 and 4 <= y <= 19) or (y, x) in ((15, 49), (16, 49))


def _resolve_bothack_tag_readonly(agent, level, gl) -> Optional[str]:
    """Read-only Sokoban 4:1 layout tag ('soko-4a' or 'soko-4b') with zero state mutation."""
    lkey = level.key()
    if lkey != (Level.SOKOBAN, 1):
        return None
    if gl is not None:
        tag = gl.__dict__.get('_bh_tags', {}).get(lkey)
        if tag in _SOKO41_PRIZE_BH:
            return str(tag)
    try:
        from ..bothack_soko_data import DATA
        obs = getattr(agent, 'last_observation', None)
        tty = obs.get('tty_chars') if isinstance(obs, dict) else None
        if tty is not None:
            lines = [
                bytes(r).decode(errors='replace').replace('\0', ' ').replace('`', '8')
                for r in tty
            ]
            for row_y, pat, t in DATA['recog']:
                if 0 <= row_y < len(lines) and lines[row_y].startswith(pat):
                    if t in _SOKO41_PRIZE_BH:
                        return str(t)
    except Exception:
        pass
    try:
        from ..soko_maps import BOTHACK_LAYOUT_TAGS, exact_wall_layout
        wall_mask = np.isin(level.objects, list(G.WALL))
        name = exact_wall_layout(wall_mask, 1)
        if name is not None:
            t = BOTHACK_LAYOUT_TAGS.get(name)
            if t in _SOKO41_PRIZE_BH:
                return str(t)
    except Exception:
        pass
    return None


def _compute_bothack_solver_overlay(
    agent,
    level,
    solved_41: bool,
    hy: int,
    hx: int,
) -> Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]], Set[Tuple[int, int]], Set[Tuple[int, int]]]:
    """Pure read-only BotHack 4:1 solver overlay (zero mutation on agent or global_logic).

    Returns (stance_tiles, target_boulder_tiles, corridor_tiles, suspect_tiles) in NLE (y, x) coords:
      - ch26: stance_tiles (active push-from tile (ay-1, ax), or unwalked prize squares when solved_41)
      - ch27: target_boulder_tiles (active solver target boulder tile (by-1, bx))
      - ch28: corridor_tiles (active solver boulder walk corridor + landing tile (bx+ux, by+uy))
      - ch29: suspect_tiles (0.5 on suspected mimic boulders) + 1.0 on hostiles blocking corridor/prize
    """
    empty: Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]], Set[Tuple[int, int]], Set[Tuple[int, int]]] = (
        set(), set(), set(), set()
    )
    lkey = level.key()
    if lkey != (Level.SOKOBAN, 1):
        return empty
    gl = getattr(agent, 'global_logic', None)
    tag = _resolve_bothack_tag_readonly(agent, level, gl)
    if tag is None:
        return empty

    if solved_41:
        prize_bh = _SOKO41_PRIZE_BH[tag]
        walked = gl.__dict__.get('_bh_prize_walked', ()) if gl is not None else ()
        stance_tiles = {(int(py) - 1, int(px)) for (px, py) in prize_bh if (px, py) not in walked}
        return stance_tiles, set(), set(), set()

    try:
        from ..bothack_soko_data import DATA
        from ..soko_push_memory import real_boulders

        glyphs = agent.glyphs
        b_now = np.isin(glyphs, list(G.BOULDER))
        known = gl.__dict__.get('_soko_known_b', {}).get(lkey) if gl is not None else None
        if known is not None and getattr(known, 'shape', None) == b_now.shape:
            mon_mask = getattr(agent.monster_tracker, 'monster_mask', None)
            inv_mask = np.isin(glyphs, list(G.INVISIBLE_MON))
            hidden = (mon_mask | inv_mask) if mon_mask is not None else inv_mask
            bmap = np.where(hidden, known, b_now)
            if 0 <= hy < bmap.shape[0] and 0 <= hx < bmap.shape[1]:
                bmap = bmap.copy()
                bmap[hy, hx] = False
        else:
            bmap = b_now

        glyph_b = {(int(x), int(y) + 1) for y, x in zip(*bmap.nonzero())}
        init = DATA.get('initial_boulders', {}).get(tag)
        moved = set(gl.__dict__.get('_bh_moved', {}).get(lkey, ())) if gl is not None else set()
        landed = set(gl.__dict__.get('_bh_landed', {}).get(lkey, ())) if gl is not None else set()
        hits = gl.__dict__.get('_bh_mimic_hits', {}).get(lkey, {}) if gl is not None else {}

        real_b = set(real_boulders(glyph_b, init, moved, landed))
        suspects = glyph_b - real_b
        for q in [q for q in suspects if hits.get(q, 0) >= 3]:
            landed.add(q)
            real_b.add(q)
            suspects.discard(q)

        prep = getattr(gl, '_resource_preparation', None) if gl is not None else None
        retired_offset = (
            int(prep.stage_count_offset(lkey, {(y - 1, x) for x, y in real_b}))
            if (prep is not None and callable(getattr(prep, 'stage_count_offset', None)))
            else 0
        )
        n = len(real_b) + retired_offset
        if tag == 'soko-4a' and (30, 15) in real_b:
            n += 100
        sols = DATA['solutions'][tag]
        sol = sols.get(str(n), sols.get(n))
        if sol is None and suspects:
            real_b |= suspects
            suspects = set()
            n = len(real_b) + retired_offset + (100 if (tag == 'soko-4a' and (30, 15) in real_b) else 0)
            sol = sols.get(str(n), sols.get(n))

        suspect_tiles = {(int(sy) - 1, int(sx)) for (sx, sy) in suspects}
        if sol is None:
            return set(), set(), set(), suspect_tiles

        pushed = gl.__dict__.get('_bh_pushed', {}).get(lkey, {}) if gl is not None else {}
        lf = gl.__dict__.get('_bh_last_fill', {}).get(lkey, 0) if gl is not None else 0

        def _in_order(a, b) -> bool:
            return lf <= pushed.get(a, -1) <= pushed.get(b, -2)

        def _sgn(v: int) -> int:
            return (v > 0) - (v < 0)

        for (sx, sy), (dx_, dy_) in zip(sol[0::2], sol[1::2]):
            ux, uy = _sgn(dx_ - sx), _sgn(dy_ - sy)
            if (dx_ + ux, dy_ + uy) in real_b or _in_order((sx, sy), (dx_, dy_)):
                continue
            steps_w = max(abs(dx_ - sx), abs(dy_ - sy))
            walk = [(sx + ux * k, sy + uy * k) for k in range(steps_w + 1)]
            pair = next(((a, b) for a, b in zip(walk, walk[1:]) if b in real_b or not _in_order(a, b)), None)
            if pair is None:
                continue
            (ax, ay), (bx, by) = pair
            stance_tiles = {(int(ay) - 1, int(ax))}
            target_boulder_tiles = {(int(by) - 1, int(bx))}
            corridor_tiles = (
                {(int(wy) - 1, int(wx)) for (wx, wy) in walk}
                | {(int(dy_ + uy) - 1, int(dx_ + ux)), (int(by + uy) - 1, int(bx + ux))}
            )
            return stance_tiles, target_boulder_tiles, corridor_tiles, suspect_tiles

        return set(), set(), set(), suspect_tiles
    except Exception:
        return empty


def extract_features(
    agent,
    *,
    action_mask: Optional[np.ndarray] = None,
    rl_turns_ep: int = 0,
    turns_on_42: int = 0,
    kills_41: int = 0,
    recent_dmg_taken: float = 0.0,
    prev_action: int = -1,
    prev_action_ok: bool = True,
    stair_dist: Optional[np.ndarray] = None,
    stair_yx: Optional[Tuple[int, int]] = None,
    consec_waits: int = 0,
    stagnant_turns: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (grid[31, 21, 21], vec[76]) float32 features from public agent state."""
    level = agent.current_level()
    lkey = level.key()
    bl = agent.blstats
    hy, hx = int(bl.y), int(bl.x)
    H, W = level.objects.shape

    hp = max(1.0, float(bl.hitpoints))
    max_hp = max(1.0, float(bl.max_hitpoints))
    ac = int(bl.armor_class)
    xl = int(bl.experience_level)
    h_spd = hero_speed(agent)
    resists = hero_resistances(agent)
    melee_dpt = max(1.5, hero_melee_damage(agent, target_ac=4))

    if stair_yx is None:
        stair_yx = find_target_stairs(agent)
    if stair_dist is None:
        stair_dist = compute_bfs_to_stairs(agent, stair_yx)

    vis_mons = agent.get_visible_monsters()
    hp_tracker = _ensure_hp_tracker(agent)
    hp_map = hp_tracker.sync_and_estimate(
        level_key=lkey,
        turn=int(bl.time),
        visible_monsters=vis_mons,
        last_message=str(getattr(agent, 'message', '') or ''),
    )

    zapper_info = ranged_knowledge.recent(agent)
    zapper_name = zapper_info[0].lower() if zapper_info is not None else ''

    # Index visible monsters by (y, x)
    mon_by_pos: Dict[Tuple[int, int], Tuple] = {}
    for m in vis_mons:
        mon_by_pos[(int(m[1]), int(m[2]))] = m

    peaceful_mask = agent.monster_tracker.peaceful_monster_mask
    objs = level.objects
    glyphs = agent.glyphs
    walkable = level.walkable

    grid = np.zeros((GRID_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float32)

    adj_hostiles = 0
    vis_hostiles = 0
    sum_adj_dpt = 0.0
    sum_adj_burst95 = 0.0
    los_ranged_count = 0
    min_hostile_bfs = 15.0
    max_vis_b95 = 0.0
    pyrolisk_positions = []
    ranged_positions = []
    aura_positions = []

    # Global monster threat summary over entire level
    for (my, mx), m in mon_by_pos.items():
        if peaceful_mask[my, mx] or glyphs[my, mx] in G.PETS:
            continue
        mon = m[3]
        mname = (getattr(mon, 'mname', 'unknown') or 'unknown').lower()
        vis_hostiles += 1
        bfs_d = int(m[0])
        if bfs_d >= 0 and float(bfs_d) < min_hostile_bfs:
            min_hostile_bfs = float(bfs_d)
        d_cheb = max(abs(my - hy), abs(mx - hx))
        dpt, b95, spec = monster_damage_stats(mname, ac, h_spd, resists)
        threat_b95 = b95 + 0.5 * spec
        if threat_b95 > max_vis_b95:
            max_vis_b95 = threat_b95
        if d_cheb <= 1:
            adj_hostiles += 1
            sum_adj_dpt += dpt + 0.35 * spec
            sum_adj_burst95 += threat_b95
        prof = get_profile(mname)
        is_ranged = (prof is not None and prof.has_ranged) or (zapper_name and zapper_name in mname)
        if is_ranged:
            ranged_positions.append((my, mx))
            if d_cheb <= 12:
                dy, dx = my - hy, mx - hx
                if dy == 0 or dx == 0 or abs(dy) == abs(dx):
                    los_ranged_count += 1
        if mname == 'pyrolisk':
            pyrolisk_positions.append((my, mx))
        if mname in _AURA_THREAT_NAMES:
            aura_positions.append((my, mx))

    has_refl_now = bool(callable(getattr(agent, 'has_reflection', None)) and agent.has_reflection())
    prop_now = agent.character.prop
    cond_now = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION])
    hero_blind_now = bool((cond_now & nh.BL_MASK_BLIND) or prop_now.blind)

    # Precompute opaque map only when a hostile pyrolisk is visible (0ms cost otherwise)
    pyro_opaque = None
    if pyrolisk_positions:
        objs_arr = np.asarray(objs, dtype=np.int16)
        glyphs_arr = np.asarray(glyphs, dtype=np.int16)
        pyro_opaque = (
            (~walkable & ~np.isin(objs_arr, list(G.FLOOR | G.STAIR_UP | G.STAIR_DOWN | G.TRAPS)))
            | np.isin(objs_arr, list(G.DOOR_CLOSED))
            | np.isin(glyphs_arr, list(G.BOULDER))
        )

    # Precompute ch23: 8-dir zapper / breath / ranged line-of-fire tiles in local 21x21 window
    if ranged_positions:
        ray_val = 0.4 if has_refl_now else 1.0
        for rmy, rmx in ranged_positions:
            for rdy, rdx in _DIRS_8:
                cy, cx = rmy, rmx
                for _ in range(14):
                    cy += rdy
                    cx += rdx
                    if not (0 <= cy < H and 0 <= cx < W):
                        break
                    co = objs[cy, cx]
                    cg = glyphs[cy, cx]
                    if co in G.WALL or co in G.STONE or co in G.DOOR_CLOSED or co in G.BOULDER or cg in G.BOULDER:
                        break
                    lgy = cy - hy + GRID_HALF
                    lgx = cx - hx + GRID_HALF
                    if 0 <= lgy < GRID_SIZE and 0 <= lgx < GRID_SIZE:
                        if ray_val > grid[23, lgy, lgx]:
                            grid[23, lgy, lgx] = ray_val

    # Precompute ch25 1-tile danger aura around cockatrice / chickatrice / gas spore / pyrolisk
    for amy, amx in aura_positions:
        for ady in (-1, 0, 1):
            for adx in (-1, 0, 1):
                if ady == 0 and adx == 0:
                    continue
                lgy = (amy + ady) - hy + GRID_HALF
                lgx = (amx + adx) - hx + GRID_HALF
                if 0 <= lgy < GRID_SIZE and 0 <= lgx < GRID_SIZE:
                    if 0.5 > grid[25, lgy, lgx]:
                        grid[25, lgy, lgx] = 0.5

    adj_invisible_hostile = False

    solved_41 = False
    try:
        solved_41 = (lkey == (Level.SOKOBAN, 1) and bool(getattr(agent, '_soko_top_solved', lambda: False)()))
    except Exception:
        pass

    stance_tiles, target_boulder_tiles, corridor_tiles, suspect_tiles = _compute_bothack_solver_overlay(
        agent, level, solved_41, hy, hx
    )
    blocker_watch_tiles = stance_tiles | target_boulder_tiles | corridor_tiles

    # Fill ego-centric 21x21 local grid (ch0..25 v3 + ch26..29 BotHack overlay + ch30 species ID)
    for gy in range(GRID_SIZE):
        y = hy + gy - GRID_HALF
        if not (0 <= y < H):
            continue
        for gx in range(GRID_SIZE):
            x = hx + gx - GRID_HALF
            if not (0 <= x < W):
                continue

            grid[21, gy, gx] = 1.0  # in_bounds
            o = objs[y, x]
            g = glyphs[y, x]

            is_boulder = (o in G.BOULDER) or (g in G.BOULDER)
            is_door_closed = (o in G.DOOR_CLOSED) or (g in G.DOOR_CLOSED)
            is_hole = (o in G.TRAPS) or (g in G.TRAPS)
            is_walk = bool(walkable[y, x]) and not is_boulder and not is_door_closed

            if is_walk:
                grid[0, gy, gx] = 1.0
            else:
                grid[1, gy, gx] = 1.0
            if is_boulder:
                grid[2, gy, gx] = 1.0
            if is_hole:
                grid[3, gy, gx] = 1.0
            if is_door_closed:
                grid[4, gy, gx] = 1.0
            if o in G.STAIR_DOWN or g in G.STAIR_DOWN:
                grid[5, gy, gx] = 1.0
            if o in G.STAIR_UP or g in G.STAIR_UP:
                grid[6, gy, gx] = 1.0

            elb = _tile_elbereth_level(agent, level, y, x)
            if elb > 0.0:
                grid[7, gy, gx] = elb

            # ch22: Exact NetHack couldsee() pyrolisk fiery gaze exposure on walkable tiles
            if pyro_opaque is not None and is_walk:
                if any(couldsee_clear_path(pyro_opaque, (y, x), ppos) for ppos in pyrolisk_positions):
                    grid[22, gy, gx] = 0.3 if (hero_blind_now or 'fire' in resists) else 1.0

            # ch26..29: Read-only BotHack 4:1 solver overlay
            pos_yx = (y, x)
            if pos_yx in stance_tiles:
                grid[26, gy, gx] = 1.0
            if pos_yx in target_boulder_tiles:
                grid[27, gy, gx] = 1.0
            if pos_yx in corridor_tiles:
                grid[28, gy, gx] = 1.0
            if pos_yx in suspect_tiles:
                grid[29, gy, gx] = 0.5

            # Monster channels + ch30 lossless species ID (0..383)
            mon_for_species = None
            is_hostile_here = False
            if pos_yx in mon_by_pos:
                m = mon_by_pos[pos_yx]
                mon = m[3]
                mon_for_species = mon
                is_peaceful = bool(peaceful_mask[y, x]) or (g in G.PETS)
                if is_peaceful:
                    grid[17, gy, gx] = 1.0
                else:
                    is_hostile_here = True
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
                    if _monster_ignores_elbereth(mon):
                        grid[13, gy, gx] = 1.0
                    if (prof is not None and (prof.has_ranged or prof.has_gaze)) or (zapper_name and zapper_name in mname):
                        grid[14, gy, gx] = 1.0
                    if mname in _PASSIVE_HAZARD_NAMES:
                        grid[15, gy, gx] = 1.0
                    if mname in _SPECIAL_THREAT_NAMES:
                        grid[25, gy, gx] = 1.0
                    # Sleeping / fleeing check via monster_tracker if tracked
                    try:
                        if hasattr(agent.monster_tracker, 'sleeping_mask') and agent.monster_tracker.sleeping_mask[y, x]:
                            grid[16, gy, gx] = 1.0
                    except Exception:
                        pass
            elif g == nh.GLYPH_INVISIBLE:
                # Real remembered/unseen invisible hostile (`I`), strictly excluding Valkyrie Warning glyphs!
                is_hostile_here = True
                grid[8, gy, gx] = 0.5
                grid[9, gy, gx] = float(np.clip(6.0 / max_hp, 0.0, 2.0))
                grid[10, gy, gx] = float(np.clip(14.0 / hp, 0.0, 2.0))
                grid[11, gy, gx] = 1.0
                grid[12, gy, gx] = 0.4
                grid[24, gy, gx] = 1.0
                if is_walk and max(abs(y - hy), abs(x - hx)) == 1:
                    adj_invisible_hostile = True
            elif g in G.INVISIBLE_MON:
                # Valkyrie Warning glyph (5589..5594): expose on dedicated ch24=0.5 without faking ch8..12 monster!
                grid[24, gy, gx] = 0.5

            if is_hostile_here and lkey == (Level.SOKOBAN, 1):
                if pos_yx in blocker_watch_tiles or _in_41_east_prize_corridor(y, x):
                    grid[29, gy, gx] = 1.0

            sp_id = _extract_species_id(g, mon_for_species)
            if sp_id > 0:
                grid[GRID_SPECIES_CHANNEL, gy, gx] = float(sp_id)

            # Floor loot / edible corpse
            if g in G.BODIES or len(level.items[y, x]) > 0:
                grid[18, gy, gx] = 1.0

            # BFS distance to stairs
            sd = float(stair_dist[y, x])
            grid[19, gy, gx] = float(np.clip(sd / 30.0, 0.0, 1.0)) if sd < 900.0 else 1.0

            # Chokepoint degree: 1 - walkable_neighbors / 8
            if is_walk:
                wn = 0
                for ddy in (-1, 0, 1):
                    for ddx in (-1, 0, 1):
                        if ddy == 0 and ddx == 0:
                            continue
                        ny, nx = y + ddy, x + ddx
                        if 0 <= ny < H and 0 <= nx < W and walkable[ny, nx]:
                            if objs[ny, nx] not in G.BOULDER and glyphs[ny, nx] not in G.BOULDER:
                                wn += 1
                grid[20, gy, gx] = float(1.0 - wn / 8.0)

    # --- 76-dim Hero / Kit / Tactical Summary Vector ---
    vec = np.zeros((VEC_DIM,), dtype=np.float32)

    # Vitals (0..7)
    vec[0] = float(np.clip(hp / max_hp, 0.0, 1.0))
    vec[1] = float(np.clip(hp / 100.0, 0.0, 2.5))
    vec[2] = float(np.clip(max_hp / 150.0, 0.0, 2.5))
    vec[3] = float(np.clip(-ac / 15.0, -1.0, 2.0))
    vec[4] = float(np.clip(xl / 15.0, 0.0, 2.0))
    vec[5] = float(np.clip(h_spd / 24.0, 0.0, 1.5))
    vec[6] = float(np.clip(int(getattr(bl, 'hunger_state', 1)) / 5.0, 0.0, 1.2))
    vec[7] = float(np.clip(int(getattr(bl, 'carrying_capacity', 0)) / 4.0, 0.0, 1.25))

    # Statuses & Context (8..24)
    cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION])
    prop = agent.character.prop
    vec[8] = 1.0 if (cond & nh.BL_MASK_BLIND) or prop.blind else 0.0
    vec[9] = 1.0 if (cond & nh.BL_MASK_CONF) or prop.confusion else 0.0
    vec[10] = 1.0 if (cond & nh.BL_MASK_STUN) or prop.stun else 0.0
    vec[11] = 1.0 if (cond & nh.BL_MASK_HALLU) or prop.hallu else 0.0
    vec[12] = 1.0 if getattr(prop, 'paralyzed', False) else 0.0
    vec[13] = 1.0 if h_spd >= 18.0 else 0.0
    vec[14] = 1.0 if h_spd >= 24.0 else 0.0
    vec[15] = 1.0 if bool(np.isin(glyphs, list(G.SWALLOW)).any()) else 0.0
    _in_pit_fn = getattr(agent, 'in_pit', None)
    vec[16] = 1.0 if (bool(_in_pit_fn()) if callable(_in_pit_fn) else bool(_in_pit_fn)) else 0.0
    hero_elb = _tile_elbereth_level(agent, level, hy, hx)
    vec[17] = 1.0 if hero_elb >= 0.9 else 0.0
    vec[18] = 1.0 if 0.1 < hero_elb < 0.9 else 0.0
    vec[19] = 1.0 if (stair_yx is not None and stair_yx == (hy, hx)) else 0.0
    vec[20] = 1.0 if lkey == (Level.SOKOBAN, 2) else 0.0
    vec[21] = 1.0 if solved_41 else 0.0

    # Inventory scan (public items only)
    all_items = list(flatten_items(agent.inventory.items))
    has_excal = False
    has_lizard = False
    has_refl = has_refl_now
    has_mr = False
    heal_n = 0
    xheal_n = 0
    fheal_n = 0
    buff_n = 0
    unihorn_n = 0
    scare_n = 0
    atk_wand_ch = 0.0
    ctrl_wand_ch = 0.0

    for it in all_items:
        txt = str(getattr(it, 'text', '') or '')
        if 'Excalibur' in txt:
            has_excal = True
        if 'lizard corpse' in txt.lower():
            has_lizard = True
        if not getattr(it, 'is_unambiguous', lambda: False)():
            continue
        nm = getattr(it.object, 'name', '') or ''
        cnt = int(getattr(it, 'count', 1) or 1)
        if getattr(it, 'equipped', False):
            pw = getattr(it.object, 'power', None)
            if pw is not None:
                from .. import objects as O
                if pw == O.REFLECTING:
                    has_refl = True
                if pw == O.ANTIMAGIC:
                    has_mr = True
        cat = getattr(it, 'category', None)
        if cat == nh.POTION_CLASS:
            if nm in _HEAL_BASE:
                heal_n += cnt
            elif nm in _HEAL_EXTRA:
                xheal_n += cnt
            elif nm in _HEAL_FULL:
                fheal_n += cnt
            elif nm in _BUFF_POTIONS:
                buff_n += cnt
        elif cat == nh.TOOL_CLASS and nm == 'unicorn horn' and getattr(it, 'status', None) != getattr(it, 'CURSED', -99):
            unihorn_n += cnt
        elif cat == nh.SCROLL_CLASS and nm == 'scare monster':
            scare_n += cnt
        elif cat == nh.WAND_CLASS and nm in _DAMAGE_WANDS and not agent.inventory.is_known_empty(it) and getattr(it, 'comment', '') != 'EMPT' and not (callable(getattr(it, 'has_known_empty_charges', None)) and it.has_known_empty_charges()):
            atk_wand_ch += _estimate_wand_charges(it)
        elif cat == nh.WAND_CLASS and nm in _CONTROL_WANDS and not agent.inventory.is_known_empty(it) and getattr(it, 'comment', '') != 'EMPT' and not (callable(getattr(it, 'has_known_empty_charges', None)) and it.has_known_empty_charges()):
            ctrl_wand_ch += _estimate_wand_charges(it)

    vec[22] = 1.0 if has_excal else 0.0
    vec[23] = 1.0 if has_refl else 0.0
    vec[24] = 1.0 if has_mr else 0.0

    # Resistances (25..29)
    vec[25] = 1.0 if 'fire' in resists else 0.0
    vec[26] = 1.0 if 'cold' in resists else 0.0
    vec[27] = 1.0 if 'poison' in resists else 0.0
    vec[28] = 1.0 if 'elec' in resists else 0.0
    vec[29] = 1.0 if 'sleep' in resists else 0.0

    # Kit counts (30..40)
    _, _, ammo = hero_ranged_damage(agent, target_ac=4)
    ranged_ammo = int(getattr(ammo, 'count', 0) or 0) if ammo is not None else 0
    prayer_safe = bool(not getattr(agent, 'prayer_failed', False) and agent.is_safe_to_pray(500))
    last_pray = getattr(agent, 'last_prayer_turn', None)
    turns_since_pray = (int(bl.time) - int(last_pray)) if last_pray is not None else 2000

    vec[30] = float(np.clip(heal_n / 5.0, 0.0, 2.0))
    vec[31] = float(np.clip(xheal_n / 5.0, 0.0, 2.0))
    vec[32] = float(np.clip(fheal_n / 3.0, 0.0, 2.0))
    vec[33] = float(np.clip(buff_n / 3.0, 0.0, 2.0))
    vec[34] = 1.0 if unihorn_n > 0 else 0.0
    vec[35] = float(np.clip(scare_n / 3.0, 0.0, 2.0))
    vec[36] = float(np.clip(atk_wand_ch / 15.0, 0.0, 2.0))
    vec[37] = float(np.clip(ctrl_wand_ch / 10.0, 0.0, 2.0))
    vec[38] = float(np.clip(ranged_ammo / 15.0, 0.0, 2.0))
    vec[39] = 1.0 if prayer_safe else 0.0
    vec[40] = float(np.clip(turns_since_pray / 1500.0, 0.0, 2.0))

    # Immediate Threat & Episode Progress (41..51)
    hero_stair_d = float(stair_dist[hy, hx])
    vec[41] = float(np.clip(adj_hostiles / 8.0, 0.0, 1.0))
    vec[42] = float(np.clip(vis_hostiles / 15.0, 0.0, 2.0))
    vec[43] = float(np.clip(sum_adj_dpt / hp, 0.0, 3.0))
    vec[44] = float(np.clip(sum_adj_burst95 / hp, 0.0, 3.0))
    vec[45] = float(np.clip(los_ranged_count / 5.0, 0.0, 2.0))
    vec[46] = float(np.clip(hero_stair_d / 30.0, 0.0, 1.0)) if hero_stair_d < 900.0 else 1.0
    vec[47] = float(np.clip(rl_turns_ep / 500.0, 0.0, 2.0))
    vec[48] = float(np.clip(turns_on_42 / 100.0, 0.0, 2.0))
    vec[49] = float(np.clip(recent_dmg_taken / max_hp, 0.0, 2.0))
    vec[50] = float(np.clip(kills_41 / 20.0, 0.0, 2.0))
    vec[51] = 1.0 if prev_action_ok else 0.0

    # Action Mask & Prev Action Feedback (52..63)
    if action_mask is not None and len(action_mask) >= 26:
        vec[52] = float(np.mean(action_mask[0:8]))   # frac legal move/melee
        vec[53] = float(np.any(action_mask[8:16]))   # any damage wand legal
        vec[54] = float(action_mask[16])             # throw ranged legal
        vec[55] = float(action_mask[17])             # control wand legal
        vec[56] = float(action_mask[18])             # elbereth legal
        vec[57] = float(action_mask[20])             # heal potion legal
        vec[58] = float(action_mask[22])             # unihorn legal
        vec[59] = float(action_mask[23])             # pray legal
        vec[60] = float(action_mask[24])             # stair retreat/return legal
        vec[61] = float(action_mask[25])             # scare monster legal
    vec[62] = float(prev_action / 26.0) if prev_action >= 0 else -0.1
    vec[63] = 1.0 if ranged_knowledge.lethal_ray_warning(agent) else 0.0

    # v2 Domain-Hazard & Self-Awareness Context (64..71)
    gl_obj = getattr(agent, 'global_logic', None)
    dive_obj = getattr(gl_obj, 'dive', None) if gl_obj is not None else None
    pyro_exp = False
    shot_rec = False
    losing_f = False
    try:
        if dive_obj is not None and callable(getattr(dive_obj, 'pyrolisk_gaze_exposed', None)):
            pyro_exp = bool(dive_obj.pyrolisk_gaze_exposed())
    except Exception:
        pass
    if not pyro_exp and grid[22, GRID_HALF, GRID_HALF] > 0.5:
        pyro_exp = True
    try:
        if dive_obj is not None and callable(getattr(dive_obj, 'shot_recently', None)):
            shot_rec = bool(dive_obj.shot_recently())
    except Exception:
        pass
    try:
        if callable(getattr(agent, 'losing_fight', None)):
            losing_f = bool(agent.losing_fight())
    except Exception:
        pass
    if not adj_invisible_hostile:
        msg_l = str(getattr(agent, 'message', '') or '').lower()
        if 'it hits' in msg_l or 'it misses' in msg_l or 'invisible' in msg_l:
            adj_invisible_hostile = True

    vec[64] = 1.0 if pyro_exp else 0.0
    vec[65] = float(grid[23, GRID_HALF, GRID_HALF])
    vec[66] = 1.0 if shot_rec else 0.0
    vec[67] = 1.0 if adj_invisible_hostile else 0.0
    vec[68] = 1.0 if has_lizard else 0.0
    vec[69] = 1.0 if losing_f else 0.0
    vec[70] = float(np.clip(consec_waits / 15.0, 0.0, 1.0))
    vec[71] = float(np.clip(stagnant_turns / 40.0, 0.0, 1.0))

    # v3 Sokoban Puzzle Progress & Global Threat Horizon (72..75)
    vec[72] = float(action_mask[26]) if (action_mask is not None and len(action_mask) >= 27) else 0.0
    if lkey == (Level.SOKOBAN, 1) and not solved_41:
        n_boulders = int((np.isin(objs, list(G.BOULDER)) | np.isin(glyphs, list(G.BOULDER))).sum())
        vec[73] = float(np.clip(n_boulders / 18.0, 0.0, 1.0))
    else:
        vec[73] = 0.0
    vec[74] = float(np.clip(min_hostile_bfs / 15.0, 0.0, 1.0))
    vec[75] = float(np.clip(max_vis_b95 / hp, 0.0, 3.0))

    return grid, vec
