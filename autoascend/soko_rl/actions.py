"""27 Atomic Semantic 1-Turn Combat Actions + Hard Tier-1 Safety Mask for Sokoban 4:1 RL.

Action IDs:
  0..7   MOVE_OR_MELEE[N, NE, E, SE, S, SW, W, NW]
  8..15  ZAP_DAMAGE_WAND[N, NE, E, SE, S, SW, W, NW]
  16     THROW_BEST_RANGED
  17     ZAP_CONTROL_WAND_BEST
  18     ENGRAVE_ELBERETH
  19     WAIT_SEARCH_1
  20     QUAFF_BEST_HEALING
  21     QUAFF_COMBAT_BUFF
  22     APPLY_UNIHORN
  23     PRAY
  24     STAIR_RETREAT_OR_RETURN
  25     DROP_SCARE_MONSTER
  26     YIELD_TO_SOKO_SOLVER
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A

from ..character import Character
from ..combat.combat_physics import clear_ray, hero_ranged_damage, monster_damage_stats, hero_speed, hero_resistances
from ..combat.fight_heur import simulate_wand_path
from ..combat.wand_safety import safe_striking_path, wand_affects_species
from ..glyph import G, Hunger, SS
from ..item import Item, flatten_items
from ..level import Level
from .features import compute_bfs_to_stairs, find_target_stairs, _tile_elbereth_level

DIRS_8: Tuple[Tuple[int, int], ...] = (
    (-1, 0),   # 0: N
    (-1, 1),   # 1: NE
    (0, 1),    # 2: E
    (1, 1),    # 3: SE
    (1, 0),    # 4: S
    (1, -1),   # 5: SW
    (0, -1),   # 6: W
    (-1, -1),  # 7: NW
)

DIR_NAMES = ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')
DIR_TO_IDX: Dict[Tuple[int, int], int] = {d: i for i, d in enumerate(DIRS_8)}

ACT_MOVE_BASE = 0
ACT_ZAP_BASE = 8
ACT_THROW_RANGED = 16
ACT_ZAP_CONTROL = 17
ACT_ELBERETH = 18
ACT_WAIT = 19
ACT_QUAFF_HEAL = 20
ACT_QUAFF_BUFF = 21
ACT_UNIHORN = 22
ACT_PRAY = 23
ACT_STAIRS = 24
ACT_SCARE = 25
ACT_YIELD_PUZZLE = 26
NUM_ACTIONS = 27

ACTION_NAMES: Tuple[str, ...] = (
    *(f'MOVE_OR_MELEE_{d}' for d in DIR_NAMES),
    *(f'ZAP_DMG_{d}' for d in DIR_NAMES),
    'THROW_BEST_RANGED',
    'ZAP_CONTROL_WAND_BEST',
    'ENGRAVE_ELBERETH',
    'WAIT_SEARCH_1',
    'QUAFF_BEST_HEALING',
    'QUAFF_COMBAT_BUFF',
    'APPLY_UNIHORN',
    'PRAY',
    'STAIR_RETREAT_OR_RETURN',
    'DROP_SCARE_MONSTER',
    'YIELD_TO_SOKO_SOLVER',
)

_DAMAGE_WAND_PRIORITY = ('death', 'fire', 'cold', 'lightning', 'magic missile', 'striking')
# Sokoban is noteleport, so wand of teleportation has zero effect on monsters in Sokoban!
_CONTROL_WAND_PRIORITY = ('sleep', 'slow monster', 'cancellation')
_HEAL_POTION_PRIORITY = ('full healing', 'extra healing', 'healing')
_BUFF_POTION_PRIORITY = ('speed', 'see invisible', 'gain ability')


def _soko41_solved(agent) -> bool:
    try:
        return (
            agent.current_level().key() == (Level.SOKOBAN, 1)
            and bool(getattr(agent, '_soko_top_solved', lambda: False)())
        )
    except Exception:
        return False


def _wearing_gloves(agent) -> bool:
    try:
        return getattr(agent.inventory.items, 'gloves', None) is not None
    except Exception:
        return False


def _wielding_weapon(agent) -> bool:
    try:
        return getattr(agent.inventory.items, 'main_hand', None) is not None
    except Exception:
        return False


def _iter_main_then_bag_items(agent):
    """Yield main-pack items first, then bagged items, so 1-turn combat never unpacks duplicates."""
    main = list(getattr(agent.inventory.items, 'all_items', ()))
    seen = {id(it) for it in main}
    for it in main:
        yield it
    for it in flatten_items(agent.inventory.items):
        if id(it) not in seen:
            seen.add(id(it))
            yield it


def _is_wand_empty(agent, it) -> bool:
    if agent.inventory.is_known_empty(it) or getattr(it, 'comment', '') == 'EMPT':
        return True
    if callable(getattr(it, 'has_known_empty_charges', None)) and it.has_known_empty_charges():
        return True
    return False


def _has_prayer_trouble(agent) -> bool:
    """True iff NetHack pray.c considers the hero in major/minor trouble worthy of prayer."""
    bl = agent.blstats
    cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION])
    if cond & (nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL):
        return True
    if int(getattr(bl, 'hunger_state', 1)) >= Hunger.WEAK:
        return True
    crit_fn = getattr(agent, '_critically_low_hp', None)
    if callable(crit_fn):
        return bool(crit_fn())
    hp = int(bl.hitpoints)
    maxhp = int(bl.max_hitpoints)
    return hp <= 5 or hp * 6 <= maxhp


def _wand_safe_in_dir(agent, wand_item, dy: int, dx: int, vis_mons: list) -> bool:
    """Tier-1 safety check for zapping wand_item along (dy, dx).

    Enforces:
      - No self-bounce for ray wands (INCLUDING death and sleep, empty-reach=15)
      - No hitting silver dragons with bouncing rays
      - No striking boulders on unsolved Sokoban 4:1
      - No hitting peacefuls/pets
    """
    wname = wand_item.object.name if wand_item.is_unambiguous() else ''
    if wname == 'striking':
        if not safe_striking_path(agent, dy, dx):
            return False
        return True

    # Ray / bolt path check
    if not wand_item.is_ray_wand():
        # Non-ray beam (e.g. teleportation, slow monster, cancellation): check no peaceful in path
        level = agent.current_level()
        H, W = level.objects.shape
        y, x = int(agent.blstats.y), int(agent.blstats.x)
        pmask = agent.monster_tracker.peaceful_monster_mask
        for _ in range(13):
            y += dy
            x += dx
            if not (0 <= y < H and 0 <= x < W):
                break
            if level.objects[y, x] in G.WALL or level.objects[y, x] in G.STONE:
                break
            if pmask[y, x] or agent.glyphs[y, x] in G.PETS:
                return False
            if any(int(m[1]) == y and int(m[2]) == x for m in vis_mons):
                return True
        return True

    # Ray wand (death, sleep, fire, cold, lightning, magic missile)
    has_refl = bool(callable(getattr(agent, 'has_reflection', None)) and agent.has_reflection())
    is_cold_valk = (wname == 'cold' and getattr(agent.character, 'role', None) == Character.VALKYRIE)
    pmask = agent.monster_tracker.peaceful_monster_mask
    try:
        path_hits = list(simulate_wand_path(agent, wand_item, vis_mons, dy, dx))
    except Exception:
        return False

    # Never hit peacefuls/pets or silver dragons
    for hy_p, hx_p, h, p in path_hits:
        if p <= 0:
            continue
        if isinstance(h, tuple):
            my, mx = int(h[1]), int(h[2])
            if pmask[my, mx] or agent.glyphs[my, mx] in G.PETS:
                return False
            if getattr(h[3], 'mname', '') in ('silver dragon', 'baby silver dragon') and not (is_cold_valk or has_refl):
                return False

    if is_cold_valk or has_refl:
        return True

    self_p = sum(p for _, _, h, p in path_hits if h == 'self')
    # Hard Tier-1 invariant: check empty-corridor reach=15 for death & sleep rays!
    if wname in ('death', 'sleep'):
        try:
            empty_hits = list(simulate_wand_path(agent, wand_item, [], dy, dx, reach=15))
            self_p = max(self_p, sum(p for _, _, h, p in empty_hits if h == 'self'))
        except Exception:
            return False
        return self_p < 1e-9

    return self_p < 0.05


def _first_hostile_on_ray(agent, dy: int, dx: int, vis_mons: list, max_range: int = 12):
    """Return first visible hostile monster along (dy, dx) before wall/closed door/peaceful."""
    level = agent.current_level()
    objs = level.objects
    glyphs = agent.glyphs
    pmask = agent.monster_tracker.peaceful_monster_mask
    H, W = objs.shape
    mon_pos = {(int(m[1]), int(m[2])): m for m in vis_mons}

    y, x = int(agent.blstats.y), int(agent.blstats.x)
    for _ in range(max_range):
        y += dy
        x += dx
        if not (0 <= y < H and 0 <= x < W):
            return None
        o = objs[y, x]
        if o in G.WALL or o in G.STONE or o in G.DOOR_CLOSED or glyphs[y, x] in G.DOOR_CLOSED:
            return None
        if pmask[y, x] or glyphs[y, x] in G.PETS:
            return None
        if (y, x) in mon_pos:
            return mon_pos[(y, x)]
    return None


def _select_damage_wand_for_dir(agent, dy: int, dx: int, vis_mons: list):
    """Return best safe non-empty damage wand item for ray (dy, dx), or None."""
    if agent.character.prop.blind or agent.character.prop.hallu:
        return None
    if int(getattr(agent.blstats, 'carrying_capacity', 0)) >= 4:
        return None
    target = _first_hostile_on_ray(agent, dy, dx, vis_mons, max_range=12)
    if target is None:
        return None
    mon = target[3]

    by_name: Dict[str, object] = {}
    for it in _iter_main_then_bag_items(agent):
        if getattr(it, 'category', None) != nh.WAND_CLASS:
            continue
        if not getattr(it, 'is_unambiguous', lambda: False)():
            continue
        nm = getattr(it.object, 'name', '') or ''
        if nm not in _DAMAGE_WAND_PRIORITY:
            continue
        if _is_wand_empty(agent, it):
            continue
        if nm not in by_name:
            by_name[nm] = it

    for nm in _DAMAGE_WAND_PRIORITY:
        wi = by_name.get(nm)
        if wi is None:
            continue
        if not wand_affects_species(nm, mon):
            continue
        if _wand_safe_in_dir(agent, wi, dy, dx, vis_mons):
            return wi
    return None


def _select_control_wand_and_dir(agent, vis_mons: list) -> Optional[Tuple[object, int, int]]:
    """Return (wand_item, dy, dx) for best safe control wand against highest-threat hostile."""
    if agent.character.prop.blind or agent.character.prop.hallu:
        return None
    if int(getattr(agent.blstats, 'carrying_capacity', 0)) >= 4:
        return None
    by_name: Dict[str, object] = {}
    for it in _iter_main_then_bag_items(agent):
        if getattr(it, 'category', None) != nh.WAND_CLASS:
            continue
        if not getattr(it, 'is_unambiguous', lambda: False)():
            continue
        nm = getattr(it.object, 'name', '') or ''
        if nm not in _CONTROL_WAND_PRIORITY:
            continue
        if _is_wand_empty(agent, it):
            continue
        if nm not in by_name:
            by_name[nm] = it
    if not by_name:
        return None

    bl = agent.blstats
    ac = int(bl.armor_class)
    h_spd = hero_speed(agent)
    resists = hero_resistances(agent)

    # Rank rays by highest-threat first hostile
    ray_targets = []
    for dy, dx in DIRS_8:
        t = _first_hostile_on_ray(agent, dy, dx, vis_mons, max_range=10)
        if t is None:
            continue
        mname = getattr(t[3], 'mname', 'unknown') or 'unknown'
        dpt, b95, spec = monster_damage_stats(mname, ac, h_spd, resists)
        dist = max(abs(int(t[1]) - int(bl.y)), abs(int(t[2]) - int(bl.x)))
        score = (dpt + 0.5 * b95 + spec) / max(1.0, float(dist))
        ray_targets.append((score, dy, dx, t))
    ray_targets.sort(key=lambda r: r[0], reverse=True)

    for nm in _CONTROL_WAND_PRIORITY:
        wi = by_name.get(nm)
        if wi is None:
            continue
        # Only teleportation on solved 4:1 or when emergency adjacent threat
        for _, dy, dx, t in ray_targets:
            if not wand_affects_species(nm, t[3]):
                continue
            if _wand_safe_in_dir(agent, wi, dy, dx, vis_mons):
                return (wi, dy, dx)
    return None


def _select_ranged_target(agent, vis_mons: list) -> Optional[Tuple[object, object, int, int]]:
    """Return (launcher, ammo, ty, tx) for best unobstructed ranged throw/fire target."""
    if agent.character.prop.blind or agent.character.prop.hallu or agent.character.prop.polymorph:
        return None
    if int(getattr(agent.blstats, 'carrying_capacity', 0)) >= 4:
        return None
    try:
        from ..combat.fight_heur import missiles_risk_the_watch
        if missiles_risk_the_watch(agent):
            return None
    except Exception:
        pass
    launcher, ammo = None, None
    try:
        if callable(getattr(agent.inventory, 'get_best_ranged_set', None)):
            launcher, ammo = agent.inventory.get_best_ranged_set()
    except Exception:
        launcher, ammo = None, None
    dmg, max_rng, h_ammo = hero_ranged_damage(agent, target_ac=4)
    if ammo is None:
        ammo = h_ammo
    if ammo is None or getattr(ammo, 'count', 0) <= 0:
        return None

    hy, hx = int(agent.blstats.y), int(agent.blstats.x)
    ac = int(agent.blstats.armor_class)
    h_spd = hero_speed(agent)
    resists = hero_resistances(agent)
    pmask = agent.monster_tracker.peaceful_monster_mask

    best = None
    best_score = -1.0
    throw_range = min(12, max(8, int(max_rng) if max_rng > 0 else 8))
    for dy, dx in DIRS_8:
        t = _first_hostile_on_ray(agent, dy, dx, vis_mons, max_range=throw_range)
        if t is None:
            continue
        ty, tx = int(t[1]), int(t[2])
        if pmask[ty, tx] or agent.glyphs[ty, tx] in G.PETS:
            continue
        mname = getattr(t[3], 'mname', 'unknown') or 'unknown'
        dpt, b95, spec = monster_damage_stats(mname, ac, h_spd, resists)
        dist = max(abs(ty - hy), abs(tx - hx))
        # Prioritize floating eyes / gas spores / high-threat targets at range >= 2
        bonus = 25.0 if mname in ('floating eye', 'gas spore', 'cockatrice', 'chickatrice') else 0.0
        score = bonus + (dpt + 0.5 * b95 + spec) / max(1.0, float(dist))
        if score > best_score:
            best_score = score
            best = (launcher, ammo, ty, tx)
    return best


def _select_potion(agent, priority: Tuple[str, ...]):
    by_name: Dict[str, object] = {}
    for it in _iter_main_then_bag_items(agent):
        if getattr(it, 'category', None) != nh.POTION_CLASS:
            continue
        if not getattr(it, 'is_unambiguous', lambda: False)():
            continue
        nm = getattr(it.object, 'name', '') or ''
        if nm in priority and nm not in by_name:
            by_name[nm] = it
    for nm in priority:
        if nm in by_name:
            return by_name[nm]
    return None


def _select_unihorn(agent):
    if agent.character.prop.polymorph or int(agent.blstats.carrying_capacity) >= 4:
        return None
    cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION])
    own_blind = any(
        getattr(i, 'equipped', False) and getattr(i, 'objs', None)
        and i.objs[0].name in getattr(agent, '_FEYE_TOOLS', ('blindfold', 'towel'))
        for i in agent.inventory.items
    )
    trouble = cond & (nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU | nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL)
    if (cond & nh.BL_MASK_BLIND) and not own_blind:
        trouble |= nh.BL_MASK_BLIND
    if not trouble:
        return None
    main_items = list(getattr(agent.inventory.items, 'all_items', ()))
    main_ids = {id(i) for i in main_items}
    try:
        from ..item_id_horn import known_noncursed_owned_horns, _owned_horns
        horn = next((item for _, item in known_noncursed_owned_horns(agent) if id(item) in main_ids), None)
        if horn is None:
            bad_h = getattr(agent, '_cursed_horn_refs', set())
            horn = next((
                item for ref, item in _owned_horns(agent)
                if id(item) in main_ids and item.status != Item.CURSED and ref not in bad_h
            ), None)
        if horn is None:
            horn = next((item for _, item in known_noncursed_owned_horns(agent)), None)
        return horn
    except Exception:
        for it in _iter_main_then_bag_items(agent):
            if getattr(it, 'is_unambiguous', lambda: False)() and getattr(it.object, 'name', '') == 'unicorn horn':
                if getattr(it, 'status', None) != Item.CURSED:
                    return it
    return None


def _select_scare_scroll(agent):
    for it in _iter_main_then_bag_items(agent):
        if getattr(it, 'category', None) != nh.SCROLL_CLASS:
            continue
        if getattr(it, 'is_unambiguous', lambda: False)() and getattr(it.object, 'name', '') == 'scare monster':
            return it
    return None


def _can_engrave_elbereth(agent) -> bool:
    """Hard Tier-1 safety gate for engraving Elbereth (fixes blind/impaired/pit/water bugs)."""
    cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION])
    prop = agent.character.prop
    if (cond & (nh.BL_MASK_BLIND | nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU)):
        return False
    if prop.blind or prop.confusion or prop.stun or prop.hallu or getattr(prop, 'levitation', False):
        return False
    in_pit_fn = getattr(agent, 'in_pit', None)
    if (bool(in_pit_fn()) if callable(in_pit_fn) else bool(in_pit_fn)):
        return False
    can_eng_fn = getattr(agent, 'can_engrave', None)
    if callable(can_eng_fn) and not can_eng_fn():
        return False
    elb_blk_fn = getattr(agent, 'elbereth_blocked', None)
    if callable(elb_blk_fn) and elb_blk_fn():
        return False
    level = agent.current_level()
    hy, hx = int(agent.blstats.y), int(agent.blstats.x)
    o = level.objects[hy, hx]
    wet = getattr(agent, '_wet_glyphs', frozenset({SS.S_pool, SS.S_water, SS.S_lava}))
    if o in G.TRAPS or o in wet or o == SS.S_ice:
        return False
    # Don't waste a turn re-engraving on top of fresh burned/permanent Elbereth or scare monster
    if _tile_elbereth_level(agent, level, hy, hx) >= 0.9:
        return False
    # Also don't re-engrave if dust Elbereth is already intact below us
    if 'elbereth' in (getattr(agent.inventory, 'engraving_below_me', '') or '').strip().lower():
        return False
    return True


def _next_step_toward_stairs(agent, stair_yx: Optional[Tuple[int, int]], stair_dist: np.ndarray) -> Optional[Tuple[str, int, int]]:
    """Return ('stairs', hy, hx) if standing on target stairs, else ('step', ny, nx) along safe BFS."""
    if stair_yx is None:
        return None
    hy, hx = int(agent.blstats.y), int(agent.blstats.x)
    cap = int(getattr(agent.blstats, 'carrying_capacity', 0))
    lkey = agent.current_level().key()
    if (hy, hx) == stair_yx:
        if lkey == (Level.SOKOBAN, 2) and cap >= 4:
            return None
        if cap >= 5:
            return None
        return ('stairs', hy, hx)

    level = agent.current_level()
    H, W = level.objects.shape
    if stair_dist[hy, hx] >= 900.0:
        return None
    objs = level.objects
    glyphs = agent.glyphs
    pmask = agent.monster_tracker.peaceful_monster_mask
    vis_pos = {(int(m[1]), int(m[2])): m for m in agent.get_visible_monsters()}
    doors = np.isin(objs, list(G.DOOR_OPENED)) | np.isin(objs, list(G.DOOR_CLOSED))

    best = None
    best_d = float(stair_dist[hy, hx])
    for dy, dx in DIRS_8:
        ny, nx = hy + dy, hx + dx
        if not (0 <= ny < H and 0 <= nx < W):
            continue
        if dy != 0 and dx != 0 and (bool(doors[hy, hx]) or bool(doors[ny, nx])):
            continue
        if objs[ny, nx] in G.BOULDER or glyphs[ny, nx] in G.BOULDER:
            continue
        if pmask[ny, nx] or glyphs[ny, nx] in G.PETS:
            continue
        # Don't blindly step onto a floating eye / lethal gas spore during stair retreat
        if (ny, nx) in vis_pos:
            mname = getattr(vis_pos[(ny, nx)][3], 'mname', '') or ''
            if mname == 'floating eye' and not agent.character.prop.blind:
                continue
            if mname == 'gas spore' and int(agent.blstats.hitpoints) <= 36:
                continue
        d = float(stair_dist[ny, nx])
        if d < best_d:
            best_d = d
            best = ('step', ny, nx)
    return best


def compute_action_mask(
    agent,
    *,
    stair_yx: Optional[Tuple[int, int]] = None,
    stair_dist: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return boolean mask of shape (26,) with True = legal & Tier-1 safe."""
    mask = np.zeros((NUM_ACTIONS,), dtype=bool)
    level = agent.current_level()
    objs = level.objects
    glyphs = agent.glyphs
    walkable = level.walkable
    H, W = objs.shape
    hy, hx = int(agent.blstats.y), int(agent.blstats.x)
    hp = int(agent.blstats.hitpoints)
    max_hp = int(agent.blstats.max_hitpoints)
    is_blind = bool(agent.character.prop.blind)
    gloves = _wearing_gloves(agent)
    solved_41 = _soko41_solved(agent)

    vis_mons = agent.get_visible_monsters()
    mon_by_pos = {(int(m[1]), int(m[2])): m for m in vis_mons}
    pmask = agent.monster_tracker.peaceful_monster_mask
    doors = np.isin(objs, list(G.DOOR_OPENED)) | np.isin(objs, list(G.DOOR_CLOSED))
    soko_boulders_mask = None
    try:
        gl = getattr(agent, 'global_logic', None)
        if gl is not None and callable(getattr(gl, 'soko_boulders', None)) and level.dungeon_number == Level.SOKOBAN:
            soko_boulders_mask = gl.soko_boulders()
    except Exception:
        soko_boulders_mask = None
    try:
        from ..door_reach import zoo_entry_ready as _zoo_entry_ready
    except Exception:
        _zoo_entry_ready = None

    # 0..7: MOVE_OR_MELEE
    for idx, (dy, dx) in enumerate(DIRS_8):
        ny, nx = hy + dy, hx + dx
        if not (0 <= ny < H and 0 <= nx < W):
            continue
        o = objs[ny, nx]
        g = glyphs[ny, nx]
        is_closed_door = (o in G.DOOR_CLOSED) or (g in G.DOOR_CLOSED)
        is_boulder = (
            (o in G.BOULDER)
            or (g in G.BOULDER)
            or (soko_boulders_mask is not None and bool(soko_boulders_mask[ny, nx]))
        )

        if is_boulder:
            # Never break/push boulders during 4:1 combat
            continue

        if not walkable[ny, nx] and not is_closed_door:
            continue

        if is_closed_door and _zoo_entry_ready is not None:
            try:
                if not _zoo_entry_ready(agent, (ny, nx)):
                    continue
            except Exception:
                pass

        # Diagonal doorway legality
        if dy != 0 and dx != 0:
            if bool(doors[hy, hx]) or bool(doors[ny, nx]):
                continue
            # Sokoban diagonal boulder/wall squeeze check
            b1 = (not walkable[hy + dy, hx]) or (objs[hy + dy, hx] in G.BOULDER) or (glyphs[hy + dy, hx] in G.BOULDER)
            b2 = (not walkable[hy, hx + dx]) or (objs[hy, hx + dx] in G.BOULDER) or (glyphs[hy, hx + dx] in G.BOULDER)
            if b1 and b2:
                continue

        # Never step/melee into peaceful or pet
        if pmask[ny, nx] or g in G.PETS:
            continue

        # Hard Tier-1 melee suicide vetoes
        if (ny, nx) in mon_by_pos:
            mname = getattr(mon_by_pos[(ny, nx)][3], 'mname', '') or ''
            if mname == 'floating eye' and not is_blind:
                continue
            if mname == 'gas spore' and hp <= 36:
                continue
            if mname in ('cockatrice', 'chickatrice') and not gloves and not _wielding_weapon(agent):
                continue
        elif o in G.TRAPS and not solved_41:
            # Avoid stepping into Sokoban holes when unsolved
            continue

        mask[ACT_MOVE_BASE + idx] = True

    # 8..15: ZAP_DAMAGE_WAND
    for idx, (dy, dx) in enumerate(DIRS_8):
        if _select_damage_wand_for_dir(agent, dy, dx, vis_mons) is not None:
            mask[ACT_ZAP_BASE + idx] = True

    # 16: THROW_BEST_RANGED
    if _select_ranged_target(agent, vis_mons) is not None:
        mask[ACT_THROW_RANGED] = True

    # 17: ZAP_CONTROL_WAND_BEST
    if _select_control_wand_and_dir(agent, vis_mons) is not None:
        mask[ACT_ZAP_CONTROL] = True

    # 18: ENGRAVE_ELBERETH (veto if adjacent mobile threats exist and ALL of them ignore Elbereth)
    if _can_engrave_elbereth(agent):
        from .features import _monster_ignores_elbereth
        adj_mobile = []
        for (my, mx), m in mon_by_pos.items():
            if pmask[my, mx] or glyphs[my, mx] in G.PETS:
                continue
            if max(abs(my - hy), abs(mx - hx)) <= 1:
                mn = (getattr(m[3], 'mname', '') or '').lower()
                if mn not in (
                    'floating eye', 'gas spore', 'yellow light', 'black light',
                    'blue jelly', 'spotted jelly', 'ochre jelly', 'acid blob',
                    'brown mold', 'yellow mold', 'green mold', 'red mold', 'shrieker', 'violet fungus',
                ):
                    adj_mobile.append(m[3])
        if not adj_mobile or not all(_monster_ignores_elbereth(mon) for mon in adj_mobile):
            mask[ACT_ELBERETH] = True

    # 19: WAIT_SEARCH_1 (legal fallback, vetoed if an adjacent mobile hostile can hit/hiss for free:
    # either it ignores Elbereth / is a cockatrice, OR hero has NO intact Elbereth/scare on current tile!)
    hero_has_elb = (_tile_elbereth_level(agent, level, hy, hx) > 0.1)
    adj_free_hit_threat = False
    for (my, mx), m in mon_by_pos.items():
        if pmask[my, mx] or glyphs[my, mx] in G.PETS:
            continue
        if max(abs(my - hy), abs(mx - hx)) <= 1:
            mon = m[3]
            mn = (getattr(mon, 'mname', '') or '').lower()
            if mn in ('cockatrice', 'chickatrice'):
                adj_free_hit_threat = True
                break
            if mn not in (
                'floating eye', 'gas spore', 'yellow light', 'black light',
                'blue jelly', 'spotted jelly', 'ochre jelly', 'acid blob',
                'brown mold', 'yellow mold', 'green mold', 'red mold', 'shrieker', 'violet fungus',
            ):
                from .features import _monster_ignores_elbereth
                if _monster_ignores_elbereth(mon) or not hero_has_elb:
                    adj_free_hit_threat = True
                    break
    mask[ACT_WAIT] = True

    # 20: QUAFF_BEST_HEALING
    if hp < max_hp and _select_potion(agent, _HEAL_POTION_PRIORITY) is not None:
        mask[ACT_QUAFF_HEAL] = True

    # 21: QUAFF_COMBAT_BUFF
    buff_pot = _select_potion(agent, _BUFF_POTION_PRIORITY)
    if buff_pot is not None:
        bname = buff_pot.object.name
        if not (bname == 'speed' and hero_speed(agent) >= 24.0):
            mask[ACT_QUAFF_BUFF] = True

    # 22: APPLY_UNIHORN
    if _select_unihorn(agent) is not None:
        mask[ACT_UNIHORN] = True

    # 23: PRAY (only when safe AND NetHack pray.c recognizes trouble, so exploration never angers Tyr)
    if (
        not getattr(agent, 'prayer_failed', False)
        and agent.is_safe_to_pray(500)
        and _has_prayer_trouble(agent)
    ):
        mask[ACT_PRAY] = True

    # 24: STAIR_RETREAT_OR_RETURN
    if stair_yx is None:
        stair_yx = find_target_stairs(agent)
    if stair_dist is None:
        stair_dist = compute_bfs_to_stairs(agent, stair_yx)
    if _next_step_toward_stairs(agent, stair_yx, stair_dist) is not None:
        mask[ACT_STAIRS] = True

    # 25: DROP_SCARE_MONSTER
    if _select_scare_scroll(agent) is not None and _tile_elbereth_level(agent, level, hy, hx) < 0.9:
        mask[ACT_SCARE] = True

    # 26: YIELD_TO_SOKO_SOLVER (legal on unsolved 4:1 when no adjacent mobile/invisible hostile)
    if level.key() == (Level.SOKOBAN, 1) and not solved_41:
        adj_block = False
        for (my, mx), m in mon_by_pos.items():
            if pmask[my, mx] or glyphs[my, mx] in G.PETS:
                continue
            if int(m[0]) <= 1 and max(abs(my - hy), abs(mx - hx)) <= 1:
                mn = (getattr(m[3], 'mname', '') or '').lower()
                if mn not in (
                    'floating eye', 'gas spore', 'yellow light', 'black light',
                    'blue jelly', 'spotted jelly', 'ochre jelly', 'acid blob',
                    'brown mold', 'yellow mold', 'green mold', 'red mold', 'shrieker', 'violet fungus',
                ):
                    adj_block = True
                    break
        if not adj_block:
            for dy, dx in DIRS_8:
                yy, xx = hy + dy, hx + dx
                if 0 <= yy < H and 0 <= xx < W and glyphs[yy, xx] == nh.GLYPH_INVISIBLE and walkable[yy, xx]:
                    adj_block = True
                    break
        if not adj_block:
            mask[ACT_YIELD_PUZZLE] = True

    # Apply adj_free_hit_threat veto on ACT_WAIT only when at least one alternative action is legal
    if adj_free_hit_threat and bool(np.any(mask[:ACT_WAIT]) or np.any(mask[ACT_WAIT + 1:])):
        mask[ACT_WAIT] = False

    return mask


def execute_action(
    agent,
    action_id: int,
    *,
    stair_yx: Optional[Tuple[int, int]] = None,
    stair_dist: Optional[np.ndarray] = None,
) -> bool:
    """Execute one atomic semantic action through AutoAscend's command layer.

    Returns True if a real game action succeeded without fallback, False if it fell back to search().
    """
    level = agent.current_level()
    hy, hx = int(agent.blstats.y), int(agent.blstats.x)
    vis_mons = agent.get_visible_monsters()
    mon_by_pos = {(int(m[1]), int(m[2])): m for m in vis_mons}

    if ACT_MOVE_BASE <= action_id < ACT_MOVE_BASE + 8:
        dy, dx = DIRS_8[action_id - ACT_MOVE_BASE]
        ny, nx = hy + dy, hx + dx
        o = level.objects[ny, nx]
        g = agent.glyphs[ny, nx]
        if (ny, nx) in mon_by_pos or g in G.INVISIBLE_MON or g in G.MONS or g in G.SWALLOW:
            if agent.wield_best_melee_weapon():
                return True
            if g in G.MONS or g in G.INVISIBLE_MON or g in G.SWALLOW:
                return bool(agent.melee_attack(ny, nx))
        if g in G.DOOR_CLOSED:
            agent.open_door(ny, nx)
            return True
        agent.move(ny, nx)
        return True

    if ACT_ZAP_BASE <= action_id < ACT_ZAP_BASE + 8:
        dy, dx = DIRS_8[action_id - ACT_ZAP_BASE]
        wi = _select_damage_wand_for_dir(agent, dy, dx, vis_mons)
        if wi is not None:
            d = agent.calc_direction(hy, hx, hy + dy, hx + dx, allow_nonunit_distance=True)
            agent.zap(wi, d)
            return True
        agent.search()
        return False

    if action_id == ACT_THROW_RANGED:
        sel = _select_ranged_target(agent, vis_mons)
        if sel is not None:
            launcher, ammo, ty, tx = sel
            if launcher is not None and not launcher.equipped:
                if agent.inventory.wield(launcher):
                    return True
            d = agent.calc_direction(hy, hx, ty, tx, allow_nonunit_distance=True)
            agent.fire(ammo, d)
            return True
        agent.search()
        return False

    if action_id == ACT_ZAP_CONTROL:
        sel = _select_control_wand_and_dir(agent, vis_mons)
        if sel is not None:
            wi, dy, dx = sel
            d = agent.calc_direction(hy, hx, hy + dy, hx + dx, allow_nonunit_distance=True)
            agent.zap(wi, d)
            return True
        agent.search()
        return False

    if action_id == ACT_ELBERETH:
        if _can_engrave_elbereth(agent):
            agent.engrave('Elbereth')
            return True
        agent.search()
        return False

    if action_id == ACT_WAIT:
        agent.search()
        return True

    if action_id == ACT_QUAFF_HEAL:
        pot = _select_potion(agent, _HEAL_POTION_PRIORITY)
        if pot is not None:
            agent.inventory.quaff(pot)
            return True
        agent.search()
        return False

    if action_id == ACT_QUAFF_BUFF:
        pot = _select_potion(agent, _BUFF_POTION_PRIORITY)
        if pot is not None:
            agent.inventory.quaff(pot)
            return True
        agent.search()
        return False

    if action_id == ACT_UNIHORN:
        horn = _select_unihorn(agent)
        if horn is not None:
            if horn not in agent.inventory.items.all_items:
                agent.inventory.move_to_inventory(horn)
                return True
            letter = agent.inventory.items.get_letter(horn)
            if letter:
                agent._unihorn_turn = agent.blstats.time
                with agent.atom_operation():
                    agent.step(A.Command.APPLY)
                    if 'What do you want to use or apply' in (agent.single_message or agent.message or ''):
                        agent.type_text(letter)
                return True
        agent.search()
        return False

    if action_id == ACT_PRAY:
        if (
            not getattr(agent, 'prayer_failed', False)
            and agent.is_safe_to_pray(500)
            and _has_prayer_trouble(agent)
        ):
            agent.pray()
            return True
        agent.search()
        return False

    if action_id == ACT_STAIRS:
        if stair_yx is None:
            stair_yx = find_target_stairs(agent)
        if stair_dist is None:
            stair_dist = compute_bfs_to_stairs(agent, stair_yx)
        nxt = _next_step_toward_stairs(agent, stair_yx, stair_dist)
        if nxt is not None:
            kind, ny, nx = nxt
            if kind == 'stairs':
                lkey = level.key()
                if lkey == (Level.SOKOBAN, 1):
                    with agent.atom_operation():
                        agent.step(A.MiscDirection.DOWN)
                    new_lv = agent.current_level()
                    if new_lv.key() == (Level.SOKOBAN, 2):
                        agent._soko41_rl_retreated = True
                        arr_yx = (int(agent.blstats.y), int(agent.blstats.x))
                        agent._soko41_rl_42_upstair_yx = arr_yx
                        level.stair_destination[(hy, hx)] = (new_lv.key(), arr_yx)
                        new_lv.stair_destination[arr_yx] = (lkey, (hy, hx))
                    return True
                else:
                    with agent.atom_operation():
                        agent.step(A.MiscDirection.UP)
                    new_lv = agent.current_level()
                    if new_lv.key() == (Level.SOKOBAN, 1):
                        agent._soko41_rl_retreated = False
                        arr_yx = (int(agent.blstats.y), int(agent.blstats.x))
                        level.stair_destination[(hy, hx)] = (new_lv.key(), arr_yx)
                        new_lv.stair_destination[arr_yx] = (lkey, (hy, hx))
                    return True
            else:
                g = agent.glyphs[ny, nx]
                if (ny, nx) in mon_by_pos or g in G.INVISIBLE_MON or g in G.MONS or g in G.SWALLOW:
                    if agent.wield_best_melee_weapon():
                        return True
                    if g in G.MONS or g in G.INVISIBLE_MON or g in G.SWALLOW:
                        return bool(agent.melee_attack(ny, nx))
                if g in G.DOOR_CLOSED:
                    agent.open_door(ny, nx)
                    return True
                agent.move(ny, nx)
                return True
        agent.search()
        return False

    if action_id == ACT_SCARE:
        scr = _select_scare_scroll(agent)
        if scr is not None:
            agent.inventory.drop(scr, counts=1)
            return True
        agent.search()
        return False

    if action_id == ACT_YIELD_PUZZLE:
        # Zero-turn handoff to Sokoban puzzle solver (controller sets puzzle_yield_until)
        return True

    agent.search()
    return False
