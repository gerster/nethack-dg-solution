"""29 Flat 1-Turn Semantic Combat Actions + Hard Tier-1 Safety Mask for Pre-Sokoban Combat RL.

Action IDs:
  0..7   MOVE_OR_MELEE[N, NE, E, SE, S, SW, W, NW]
  8..15  ZAP_DAMAGE_WAND[N, NE, E, SE, S, SW, W, NW]
  16     THROW_BEST_RANGED
  17     ZAP_CONTROL_WAND (sleep / slow monster / cancellation)
  18     ZAP_TELEPORT_WAND (Pre-Soko lifesaver: banishes lethal monster along clear ray!)
  19     ZAP_DIGGING_ESCAPE (zaps wand of digging downward '>' when cornered)
  20     ENGRAVE_ELBERETH (uses AutoAscend burn/dust Elbereth)
  21     WAIT_SEARCH_1
  22     QUAFF_HEAL
  23     QUAFF_BUFF
  24     APPLY_UNIHORN
  25     PRAY
  26     STAIR_ESCAPE (takes '<' or '>' on stair, else 1-step BFS toward nearest stair)
  27     DROP_SCARE_MONSTER
  28     YIELD_TO_EXPLORE (hands back to Pkg34 exploration when threats are clear)
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A

from ..combat.combat_physics import clear_ray, get_profile, hero_ranged_damage, hero_speed
from ..combat.wand_safety import safe_striking_path, wand_affects_species
from ..glyph import G, Hunger, SS
from ..item import Item, flatten_items
from ..level import Level
from .features import _bfs_to_glyphs, _monster_ignores_elbereth, _tile_elbereth_level

DIRS_8: Tuple[Tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, 1), (1, 1),
    (1, 0), (1, -1), (0, -1), (-1, -1),
)
DIR_NAMES = ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')
DIR_TO_IDX = {d: i for i, d in enumerate(DIRS_8)}

ACT_MOVE_BASE = 0
ACT_ZAP_BASE = 8
ACT_THROW_RANGED = 16
ACT_ZAP_CONTROL = 17
ACT_ZAP_TELEPORT = 18
ACT_ZAP_DIG_ESC = 19
ACT_ELBERETH = 20
ACT_WAIT = 21
ACT_QUAFF_HEAL = 22
ACT_QUAFF_BUFF = 23
ACT_UNIHORN = 24
ACT_PRAY = 25
ACT_STAIRS = 26
ACT_SCARE = 27
ACT_YIELD = 28
NUM_ACTIONS = 29

ACTION_NAMES: Tuple[str, ...] = (
    *(f'MOVE_OR_MELEE_{d}' for d in DIR_NAMES),
    *(f'ZAP_DMG_{d}' for d in DIR_NAMES),
    'THROW_BEST_RANGED',
    'ZAP_CONTROL_WAND',
    'ZAP_TELEPORT_WAND',
    'ZAP_DIGGING_ESCAPE',
    'ENGRAVE_ELBERETH',
    'WAIT_SEARCH_1',
    'QUAFF_HEAL',
    'QUAFF_BUFF',
    'APPLY_UNIHORN',
    'PRAY',
    'STAIR_ESCAPE',
    'DROP_SCARE_MONSTER',
    'YIELD_TO_EXPLORE',
)

_DAMAGE_WAND_PRIORITY = ('death', 'fire', 'cold', 'lightning', 'magic missile', 'striking')
_DAMAGE_WAND_SET = frozenset(_DAMAGE_WAND_PRIORITY)
_CONTROL_WAND_PRIORITY = ('sleep', 'slow monster', 'cancellation')
_CONTROL_WAND_SET = frozenset(_CONTROL_WAND_PRIORITY)
_HEAL_POTION_PRIORITY = ('full healing', 'extra healing', 'healing')
_HEAL_POTION_SET = frozenset(_HEAL_POTION_PRIORITY)
_BUFF_POTION_PRIORITY = ('speed', 'see invisible', 'gain ability')
_BUFF_POTION_PRIO_MAP = {nm: idx for idx, nm in enumerate(_BUFF_POTION_PRIORITY)}
_RAY_BOUNCE_WANDS = frozenset(('fire', 'cold', 'lightning', 'magic missile', 'death'))
_PASSIVE_ONLY_MONS = frozenset({
    'floating eye', 'gas spore', 'yellow light', 'black light',
    'blue jelly', 'spotted jelly', 'ochre jelly', 'acid blob',
    'brown mold', 'yellow mold', 'green mold', 'red mold', 'shrieker', 'violet fungus',
})
_RANGED_AMMO_NAMES = frozenset({
    'dagger', 'orcish dagger', 'elven dagger', 'silver dagger', 'athame',
    'dart', 'shuriken', 'spear', 'orcish spear', 'elven spear', 'dwarvish spear', 'silver spear',
})


def _all_inv_items(agent) -> List[Item]:
    inv = getattr(agent, 'inventory', None)
    if inv is None:
        return []
    return list(flatten_items(getattr(inv, 'items', None) or ()))


def _wielding_weapon(agent) -> bool:
    for it in _all_inv_items(agent):
        if getattr(it, 'equipped', False) and callable(getattr(it, 'is_weapon', None)) and it.is_weapon():
            return True
    return False


def _wearing_gloves(agent) -> bool:
    for it in _all_inv_items(agent):
        if getattr(it, 'equipped', False) and 'gloves' in str(getattr(it, 'text', '') or '').lower():
            return True
    return False


def _first_monster_on_ray(agent, dy: int, dx: int, vis_mons, max_range: int = 8) -> Optional[Tuple[int, int, int, object, bool]]:
    """Return (dist, my, mx, mon, is_peaceful) for first monster along ray (dy, dx), or None."""
    lv = agent.current_level()
    hy, hx = int(agent.blstats.y), int(agent.blstats.x)
    objs = lv.objects
    H, W = objs.shape
    pm = agent.monster_tracker.peaceful_monster_mask
    glyphs = agent.glyphs
    mon_by_pos = {(int(m[1]), int(m[2])): m[3] for m in vis_mons}
    cy, cx = hy, hx
    for step in range(1, max_range + 1):
        cy += dy
        cx += dx
        if not (0 <= cy < H and 0 <= cx < W):
            return None
        co = objs[cy, cx]
        if co in G.WALL or co in G.STONE or co in G.DOOR_CLOSED or co in G.BOULDER:
            return None
        if (cy, cx) in mon_by_pos:
            is_p = bool(pm[cy, cx]) or (glyphs[cy, cx] in G.PETS)
            return (step, cy, cx, mon_by_pos[(cy, cx)], is_p)
    return None


def _select_damage_wand_for_dir(agent, dy: int, dx: int, vis_mons) -> Optional[Item]:
    hit = _first_monster_on_ray(agent, dy, dx, vis_mons, max_range=7)
    if hit is None:
        return None
    dist, my, mx, mon, is_p = hit
    if is_p:
        return None
    mname = (getattr(mon, 'mname', '') or '').lower()
    inv = agent.inventory
    wands = []
    for it in _all_inv_items(agent):
        if it.is_unambiguous() and it.category == nh.WAND_CLASS and not inv.is_known_empty(it):
            nm = it.object.name
            if nm in _DAMAGE_WAND_PRIORITY:
                wands.append((nm, it))
    if not wands:
        return None
    for prio in _DAMAGE_WAND_PRIORITY:
        for nm, it in wands:
            if nm != prio:
                continue
            if not wand_affects_species(nm, mon):
                continue
            if nm == 'striking' and not safe_striking_path(agent, dy, dx):
                continue
            # Avoid ray bounce-back into self when adjacent to a wall
            if nm in ('fire', 'cold', 'lightning', 'magic missile', 'death'):
                lv = agent.current_level()
                hy, hx = int(agent.blstats.y), int(agent.blstats.x)
                # Never fire bounceable ray at a wall directly behind adjacent target if dist <= 1 and wall at dist 2
                w2y, w2x = hy + 2 * dy, hx + 2 * dx
                if dist == 1 and (not (0 <= w2y < lv.objects.shape[0] and 0 <= w2x < lv.objects.shape[1]) or lv.objects[w2y, w2x] in G.WALL or lv.objects[w2y, w2x] in G.STONE):
                    if nm == 'death' or (nm != 'cold'):  # Valkyrie has innate cold resistance
                        continue
            return it
    return None


def _select_control_wand_and_dir(agent, vis_mons) -> Optional[Tuple[Item, int, int]]:
    inv = agent.inventory
    wands = [
        (it.object.name, it)
        for it in _all_inv_items(agent)
        if it.is_unambiguous() and it.category == nh.WAND_CLASS and not inv.is_known_empty(it)
        and it.object.name in _CONTROL_WAND_PRIORITY
    ]
    if not wands:
        return None
    best = None
    best_score = -1.0
    for dy, dx in DIRS_8:
        hit = _first_monster_on_ray(agent, dy, dx, vis_mons, max_range=7)
        if hit is None or hit[4]:
            continue
        dist, _, _, mon, _ = hit
        mname = (getattr(mon, 'mname', '') or '').lower()
        if mname in _PASSIVE_ONLY_MONS:
            continue
        prof = get_profile(mname)
        diff = float(prof.level) if prof is not None else 2.0
        for prio_idx, prio in enumerate(_CONTROL_WAND_PRIORITY):
            for nm, it in wands:
                if nm == prio and wand_affects_species(nm, mon):
                    score = diff * 10.0 - dist - prio_idx * 2.0
                    if score > best_score:
                        best_score = score
                        best = (it, dy, dx)
    return best


def _select_teleport_wand_and_dir(agent, vis_mons) -> Optional[Tuple[Item, int, int]]:
    inv = agent.inventory
    tele = next(
        (it for it in _all_inv_items(agent)
         if it.is_unambiguous() and it.category == nh.WAND_CLASS
         and not inv.is_known_empty(it) and it.object.name == 'teleportation'),
        None,
    )
    if tele is None:
        return None
    best = None
    best_score = -1.0
    for dy, dx in DIRS_8:
        hit = _first_monster_on_ray(agent, dy, dx, vis_mons, max_range=7)
        if hit is None or hit[4]:
            continue
        dist, _, _, mon, _ = hit
        mname = (getattr(mon, 'mname', '') or '').lower()
        if mname in _PASSIVE_ONLY_MONS:
            continue
        prof = get_profile(mname)
        diff = float(prof.level) if prof is not None else 2.0
        score = diff * 10.0 - dist * 2.0
        if score > best_score:
            best_score = score
            best = (tele, dy, dx)
    return best


def _select_dig_wand(agent) -> Optional[Item]:
    if int(agent.blstats.depth) >= 12 or agent.current_level().dungeon_number == Level.SOKOBAN:
        return None
    inv = agent.inventory
    return next(
        (it for it in _all_inv_items(agent)
         if it.is_unambiguous() and it.category == nh.WAND_CLASS
         and not inv.is_known_empty(it) and it.object.name == 'digging'),
        None,
    )


def _select_ranged_target(agent, vis_mons) -> Optional[Tuple[Optional[Item], Item, int, int]]:
    ammo = None
    for it in _all_inv_items(agent):
        if it.is_unambiguous() and it.category == nh.WEAPON_CLASS and not getattr(it, 'equipped', False):
            if it.object.name in _RANGED_AMMO_NAMES and it.status != Item.CURSED:
                ammo = it
                break
    if ammo is None:
        return None
    best = None
    best_score = -1e9
    for dy, dx in DIRS_8:
        hit = _first_monster_on_ray(agent, dy, dx, vis_mons, max_range=6)
        if hit is None or hit[4]:
            continue
        dist, my, mx, mon, _ = hit
        if dist < 2:
            continue
        mname = (getattr(mon, 'mname', '') or '').lower()
        prof = get_profile(mname)
        diff = float(prof.level) if prof is not None else 2.0
        score = diff * 5.0 - dist
        if score > best_score:
            best_score = score
            best = (None, ammo, my, mx)
    return best


def _select_potion(agent, prios: Tuple[str, ...]) -> Optional[Item]:
    items = _all_inv_items(agent)
    for p in prios:
        for it in items:
            if it.is_unambiguous() and it.category == nh.POTION_CLASS and it.object.name == p:
                return it
    return None


def _select_unihorn(agent) -> Optional[Item]:
    prop = getattr(getattr(agent, 'character', None), 'prop', None)
    cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION]) if getattr(agent, 'last_observation', None) is not None else 0
    needs = bool(
        (cond & (nh.BL_MASK_BLIND | nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU | nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL))
        or getattr(prop, 'blind', False) or getattr(prop, 'confusion', False)
        or getattr(prop, 'stun', False) or getattr(prop, 'hallu', False)
    )
    if not needs:
        return None
    for it in _all_inv_items(agent):
        if it.is_unambiguous() and it.category == nh.TOOL_CLASS and it.object.name == 'unicorn horn' and it.status != Item.CURSED:
            return it
    return None


def _select_scare_scroll(agent) -> Optional[Item]:
    for it in _all_inv_items(agent):
        if it.is_unambiguous() and it.category == nh.SCROLL_CLASS and it.object.name == 'scare monster':
            return it
    return None


def _can_engrave_elbereth(agent) -> bool:
    if not (callable(getattr(agent, 'can_engrave', None)) and agent.can_engrave()):
        return False
    prop = getattr(getattr(agent, 'character', None), 'prop', None)
    cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION]) if getattr(agent, 'last_observation', None) is not None else 0
    if ((cond & (nh.BL_MASK_BLIND | nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU))
            or getattr(prop, 'blind', False) or getattr(prop, 'confusion', False)
            or getattr(prop, 'stun', False) or getattr(prop, 'hallu', False)):
        return False
    lv = agent.current_level()
    hy, hx = int(agent.blstats.y), int(agent.blstats.x)
    if lv.objects[hy, hx] in (G.FOUNTAIN | G.SINK):
        return False
    return True


def _has_burn_elbereth_tool(agent, inv_items: Optional[List[Item]] = None) -> bool:
    """True iff hero carries a fire/lightning wand (non-empty) or athame for permanent burned Elbereth."""
    inv = agent.inventory
    items = inv_items if inv_items is not None else _all_inv_items(agent)
    for it in items:
        if not it.is_unambiguous():
            continue
        if it.category == nh.WAND_CLASS and not inv.is_known_empty(it) and it.object.name in ('fire', 'lightning'):
            return True
        if it.category == nh.WEAPON_CLASS and it.object.name == 'athame':
            return True
    return False


def _has_prayer_trouble(agent) -> bool:
    bl = agent.blstats
    hp, max_hp = int(bl.hitpoints), max(1, int(bl.max_hitpoints))
    # NetHack pray.c MAJOR HP trouble ONLY: hp <= 5 OR hp * 7 <= max_hp (never burn timeout on minor HP!)
    if hp <= 5 or hp * 7 <= max_hp:
        return True
    if int(bl.hunger_state) >= Hunger.FAINTING:
        return True
    cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION]) if getattr(agent, 'last_observation', None) is not None else 0
    if bool(cond & (nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL)):
        return True
    return False


def _next_step_toward_nearest_stair(agent) -> Optional[Tuple[str, int, int]]:
    """Return ('<', hy, hx), ('>', hy, hx), or ('move', ny, nx) toward nearest reachable stair (prefers '<')."""
    lv = agent.current_level()
    hy, hx = int(agent.blstats.y), int(agent.blstats.x)
    objs = lv.objects
    glyphs = agent.glyphs
    H, W = objs.shape
    if objs[hy, hx] in G.STAIR_UP or glyphs[hy, hx] in G.STAIR_UP:
        if int(agent.blstats.depth) > 1 or lv.dungeon_number == Level.GNOMISH_MINES:
            return ('<', hy, hx)
    if objs[hy, hx] in G.STAIR_DOWN or glyphs[hy, hx] in G.STAIR_DOWN:
        return ('>', hy, hx)

    # Prefer up stair if reachable and not Dlvl 1 main dungeon; else down stair
    targets = []
    if int(agent.blstats.depth) > 1 or lv.dungeon_number == Level.GNOMISH_MINES:
        targets.append(set(G.STAIR_UP))
    targets.append(set(G.STAIR_DOWN))

    pm = agent.monster_tracker.peaceful_monster_mask
    walk = lv.walkable
    for tset in targets:
        dmap, _ = _bfs_to_glyphs(lv, tset, max_dist=25)
        cur_d = int(dmap[hy, hx])
        if cur_d <= 0:
            continue
        best_step = None
        best_d = cur_d
        for dy, dx in DIRS_8:
            ny, nx = hy + dy, hx + dx
            if not (0 <= ny < H and 0 <= nx < W):
                continue
            # Doorway diagonal rule
            if dy != 0 and dx != 0:
                if objs[hy, hx] in G.DOOR_OPENED or objs[ny, nx] in G.DOOR_OPENED:
                    continue
            if not (walk[ny, nx] or objs[ny, nx] in G.DOOR_CLOSED):
                continue
            if pm[ny, nx] or glyphs[ny, nx] in G.PETS:
                continue
            nd = int(dmap[ny, nx])
            if 0 <= nd < best_d:
                best_d = nd
                best_step = ('move', ny, nx)
        if best_step is not None:
            return best_step
    return None


def _first_monster_on_ray_fast(
    hy: int,
    hx: int,
    dy: int,
    dx: int,
    objs,
    H: int,
    W: int,
    pm,
    glyphs,
    mon_by_pos: dict,
    max_range: int = 7,
) -> Optional[Tuple[int, int, int, object, bool]]:
    cy, cx = hy, hx
    for step in range(1, max_range + 1):
        cy += dy
        cx += dx
        if not (0 <= cy < H and 0 <= cx < W):
            return None
        co = objs[cy, cx]
        if co in G.WALL or co in G.STONE or co in G.DOOR_CLOSED or co in G.BOULDER:
            return None
        m = mon_by_pos.get((cy, cx))
        if m is not None:
            is_p = bool(pm[cy, cx]) or (glyphs[cy, cx] in G.PETS)
            return (step, cy, cx, m[3], is_p)
    return None


def compute_action_mask(
    agent,
    *,
    tactical_only: bool = False,
    allow_elbereth: bool = True,
    allow_stairs: bool = True,
    inv_items: Optional[List[Item]] = None,
) -> np.ndarray:
    """Compute exact 29-dim boolean legal-action mask with Tier-1 safety vetoes.

    When `tactical_only=True`, skips routine MOVE/THROW/WAIT computation; when
    `allow_elbereth=False` or `allow_stairs=False`, skips their expensive checks/BFS.
    """
    mask = np.zeros((NUM_ACTIONS,), dtype=bool)
    lv = agent.current_level()
    bl = agent.blstats
    hy, hx = int(bl.y), int(bl.x)
    hp, max_hp = int(bl.hitpoints), max(1, int(bl.max_hitpoints))
    objs = lv.objects
    H, W = objs.shape

    # Single-pass inventory scan (replaces up to 16 redundant flatten_items() passes!)
    inv = getattr(agent, 'inventory', None)
    items = inv_items if inv_items is not None else _all_inv_items(agent)
    gloves = False
    wep = False
    dmg_wands: List[str] = []
    ctrl_wands: List[str] = []
    has_tele_wand = False
    has_dig_wand = False
    has_heal_pot = False
    best_buff_prio = 999
    best_buff_name: Optional[str] = None
    has_unihorn = False
    has_scare = False
    has_ranged_ammo = False

    for it in items:
        if not tactical_only and getattr(it, 'equipped', False):
            if (not wep) and callable(getattr(it, 'is_weapon', None)) and it.is_weapon():
                wep = True
            if (not gloves) and 'gloves' in str(getattr(it, 'text', '') or '').lower():
                gloves = True
        if not (callable(getattr(it, 'is_unambiguous', None)) and it.is_unambiguous()):
            continue
        cat = it.category
        nm = it.object.name
        if cat == nh.WAND_CLASS:
            if inv is None or not inv.is_known_empty(it):
                if nm in _DAMAGE_WAND_SET:
                    dmg_wands.append(nm)
                if nm in _CONTROL_WAND_SET:
                    ctrl_wands.append(nm)
                if nm == 'teleportation':
                    has_tele_wand = True
                elif nm == 'digging':
                    has_dig_wand = True
        elif cat == nh.POTION_CLASS:
            if nm in _HEAL_POTION_SET:
                has_heal_pot = True
            else:
                bp_idx = _BUFF_POTION_PRIO_MAP.get(nm)
                if bp_idx is not None and bp_idx < best_buff_prio:
                    best_buff_prio = bp_idx
                    best_buff_name = nm
        elif cat == nh.TOOL_CLASS:
            if nm == 'unicorn horn' and it.status != Item.CURSED:
                has_unihorn = True
        elif cat == nh.SCROLL_CLASS:
            if nm == 'scare monster':
                has_scare = True
        elif (not tactical_only) and (not has_ranged_ammo) and cat == nh.WEAPON_CLASS:
            if (not getattr(it, 'equipped', False)) and nm in _RANGED_AMMO_NAMES and it.status != Item.CURSED:
                has_ranged_ammo = True

    dig_possible = (
        has_dig_wand
        and hp * 100 <= max_hp * 65
        and int(bl.depth) < 12
        and lv.dungeon_number != Level.SOKOBAN
    )
    need_rays = bool(dmg_wands or ctrl_wands or has_tele_wand or ((not tactical_only) and has_ranged_ammo))
    need_mons = bool((not tactical_only) or need_rays or dig_possible or allow_elbereth)

    mon_by_pos: dict = {}
    glyphs = None
    pm = None
    if need_mons:
        glyphs = agent.glyphs
        pm = agent.monster_tracker.peaceful_monster_mask
        vis_mons = agent.get_visible_monsters()
        mon_by_pos = {(int(m[1]), int(m[2])): m for m in vis_mons}

    prop = getattr(getattr(agent, 'character', None), 'prop', None)
    cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION]) if getattr(agent, 'last_observation', None) is not None else 0

    if not tactical_only:
        walk = lv.walkable
        is_blind = bool((cond & nh.BL_MASK_BLIND) or (prop is not None and prop.blind))
        # 0..7: MOVE_OR_MELEE
        for idx, (dy, dx) in enumerate(DIRS_8):
            ny, nx = hy + dy, hx + dx
            if not (0 <= ny < H and 0 <= nx < W):
                continue
            o = objs[ny, nx]
            g = glyphs[ny, nx]
            if dy != 0 and dx != 0:
                if objs[hy, hx] in G.DOOR_OPENED or o in G.DOOR_OPENED:
                    continue
            if not (walk[ny, nx] or o in G.DOOR_CLOSED or (ny, nx) in mon_by_pos):
                continue
            if pm[ny, nx] or g in G.PETS:
                continue
            if (ny, nx) in mon_by_pos:
                mname = (getattr(mon_by_pos[(ny, nx)][3], 'mname', '') or '').lower()
                if mname == 'floating eye' and not is_blind:
                    continue
                if mname == 'gas spore' and hp <= 36:
                    continue
                if mname in ('cockatrice', 'chickatrice') and not gloves and not wep:
                    continue
            mask[ACT_MOVE_BASE + idx] = True

    if need_rays and mon_by_pos:
        # Compute 8-dir ray hits ONCE and reuse across damage, control, teleport, and ranged checks
        dmg_wands_ordered = [p for p in _DAMAGE_WAND_PRIORITY if p in dmg_wands] if dmg_wands else ()
        ctrl_wands_ordered = [p for p in _CONTROL_WAND_PRIORITY if p in ctrl_wands] if ctrl_wands else ()
        for idx, (dy, dx) in enumerate(DIRS_8):
            hit = _first_monster_on_ray_fast(hy, hx, dy, dx, objs, H, W, pm, glyphs, mon_by_pos, max_range=7)
            if hit is None or hit[4]:
                continue
            dist, _, _, mon, _ = hit
            # 8..15: ZAP_DAMAGE_WAND
            if dmg_wands_ordered:
                for nm in dmg_wands_ordered:
                    if not wand_affects_species(nm, mon):
                        continue
                    if nm == 'striking' and not safe_striking_path(agent, dy, dx):
                        continue
                    if nm in _RAY_BOUNCE_WANDS and dist == 1:
                        w2y, w2x = hy + 2 * dy, hx + 2 * dx
                        if not (0 <= w2y < H and 0 <= w2x < W) or objs[w2y, w2x] in G.WALL or objs[w2y, w2x] in G.STONE:
                            if nm == 'death' or nm != 'cold':
                                continue
                    mask[ACT_ZAP_BASE + idx] = True
                    break
            # 16: THROW_BEST_RANGED
            if (not tactical_only) and has_ranged_ammo and (not mask[ACT_THROW_RANGED]) and 2 <= dist <= 6:
                mask[ACT_THROW_RANGED] = True
            # 17/18: ZAP_CONTROL_WAND / ZAP_TELEPORT_WAND
            if (ctrl_wands_ordered and not mask[ACT_ZAP_CONTROL]) or (has_tele_wand and not mask[ACT_ZAP_TELEPORT]):
                mname = (getattr(mon, 'mname', '') or '').lower()
                if mname not in _PASSIVE_ONLY_MONS:
                    if ctrl_wands_ordered and not mask[ACT_ZAP_CONTROL]:
                        for nm in ctrl_wands_ordered:
                            if wand_affects_species(nm, mon):
                                mask[ACT_ZAP_CONTROL] = True
                                break
                    if has_tele_wand and not mask[ACT_ZAP_TELEPORT]:
                        mask[ACT_ZAP_TELEPORT] = True

    adj_mobile = []
    near_mobile = []
    if dig_possible or allow_elbereth or (not tactical_only):
        for (my, mx), m in mon_by_pos.items():
            if pm[my, mx] or glyphs[my, mx] in G.PETS:
                continue
            d = max(abs(my - hy), abs(mx - hx))
            if d > 5:
                continue
            mn = (getattr(m[3], 'mname', '') or '').lower()
            if mn in _PASSIVE_ONLY_MONS:
                continue
            near_mobile.append(m[3])
            if d <= 1:
                adj_mobile.append(m[3])

    in_shop = False
    if dig_possible or allow_stairs:
        in_shop = bool(
            (hasattr(lv, 'shop') and lv.shop[hy, hx])
            or (hasattr(lv, 'shop_interior') and lv.shop_interior[hy, hx])
        )

    # 19: ZAP_DIGGING_ESCAPE
    if dig_possible and (not in_shop) and adj_mobile:
        mask[ACT_ZAP_DIG_ESC] = True

    # 20: ENGRAVE_ELBERETH & 21: WAIT_SEARCH_1
    hero_elb_lvl = -1.0
    if allow_elbereth:
        hero_elb_lvl = _tile_elbereth_level(agent, hy, hx)
        if hero_elb_lvl < 0.45 and _can_engrave_elbereth(agent):
            adj_ign = any(_monster_ignores_elbereth(agent, mon) for mon in adj_mobile)
            all_near_ign = bool(near_mobile) and all(_monster_ignores_elbereth(agent, mon) for mon in near_mobile)
            if (not adj_ign) and (not all_near_ign):
                mask[ACT_ELBERETH] = True

    adj_free_hit = False
    if not tactical_only:
        if hero_elb_lvl < 0.0:
            hero_elb_lvl = _tile_elbereth_level(agent, hy, hx)
        hero_elb = hero_elb_lvl > 0.1
        adj_free_hit = any(_monster_ignores_elbereth(agent, mon) or not hero_elb for mon in adj_mobile)
        mask[ACT_WAIT] = True

    # 22: QUAFF_HEAL
    if hp < max_hp and has_heal_pot:
        mask[ACT_QUAFF_HEAL] = True

    # 23: QUAFF_BUFF
    if best_buff_name is not None and not (best_buff_name == 'speed' and hero_speed(agent) >= 24.0):
        mask[ACT_QUAFF_BUFF] = True

    # 24: APPLY_UNIHORN
    if has_unihorn:
        needs_uh = bool(
            (cond & (nh.BL_MASK_BLIND | nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU | nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL))
            or getattr(prop, 'blind', False) or getattr(prop, 'confusion', False)
            or getattr(prop, 'stun', False) or getattr(prop, 'hallu', False)
        )
        if needs_uh:
            mask[ACT_UNIHORN] = True

    # 25: PRAY (check cheap _has_prayer_trouble before is_safe_to_pray!)
    if (not getattr(agent, 'prayer_failed', False)) and _has_prayer_trouble(agent) and agent.is_safe_to_pray(1000):
        mask[ACT_PRAY] = True

    # 26: STAIR_ESCAPE
    if allow_stairs and (not in_shop) and _next_step_toward_nearest_stair(agent) is not None:
        mask[ACT_STAIRS] = True

    # 27: DROP_SCARE_MONSTER
    if has_scare:
        if hero_elb_lvl < 0.0:
            hero_elb_lvl = _tile_elbereth_level(agent, hy, hx)
        if hero_elb_lvl < 0.9:
            mask[ACT_SCARE] = True

    # 28: YIELD / DEFER_TO_PKG34 (always legal 1-turn defer to Pkg34 combat/exploration)
    mask[ACT_YIELD] = True

    if not tactical_only:
        if adj_free_hit and bool(np.any(mask[:ACT_WAIT]) or np.any(mask[ACT_WAIT + 1:])):
            mask[ACT_WAIT] = False
        if not mask.any():
            mask[ACT_WAIT] = True
    return mask


def execute_action(agent, action_id: int) -> bool:
    """Execute one flat 1-turn semantic action cleanly via AutoAscend's command layer."""
    lv = agent.current_level()
    hy, hx = int(agent.blstats.y), int(agent.blstats.x)
    vis_mons = agent.get_visible_monsters()
    mon_by_pos = {(int(m[1]), int(m[2])): m for m in vis_mons}

    if ACT_MOVE_BASE <= action_id < ACT_MOVE_BASE + 8:
        dy, dx = DIRS_8[action_id - ACT_MOVE_BASE]
        ny, nx = hy + dy, hx + dx
        g = agent.glyphs[ny, nx]
        if (ny, nx) in mon_by_pos or g in G.INVISIBLE_MON or g in G.MONS or g in G.SWALLOW:
            if agent.wield_best_melee_weapon():
                return True
            if g in G.MONS or g in G.INVISIBLE_MON or g in G.SWALLOW:
                return bool(agent.melee_attack(ny, nx))
        if g in G.DOOR_CLOSED or lv.objects[ny, nx] in G.DOOR_CLOSED:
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
            _, ammo, ty, tx = sel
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

    if action_id == ACT_ZAP_TELEPORT:
        sel = _select_teleport_wand_and_dir(agent, vis_mons)
        if sel is not None:
            wi, dy, dx = sel
            d = agent.calc_direction(hy, hx, hy + dy, hx + dx, allow_nonunit_distance=True)
            agent.zap(wi, d)
            return True
        agent.search()
        return False

    if action_id == ACT_ZAP_DIG_ESC:
        wi = _select_dig_wand(agent)
        if wi is not None:
            agent.zap(wi, A.MiscDirection.DOWN)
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
        if not getattr(agent, 'prayer_failed', False) and agent.is_safe_to_pray(1000) and _has_prayer_trouble(agent):
            agent.pray()
            return True
        agent.search()
        return False

    if action_id == ACT_STAIRS:
        st = _next_step_toward_nearest_stair(agent)
        if st is not None:
            kind, ty, tx = st
            if kind in ('<', '>'):
                agent.move(kind)
                return True
            g = agent.glyphs[ty, tx]
            if agent.monster_tracker.peaceful_monster_mask[ty, tx] or g in G.PETS:
                agent.search()
                return False
            if g in G.DOOR_CLOSED or lv.objects[ty, tx] in G.DOOR_CLOSED:
                agent.open_door(ty, tx)
                return True
            if (ty, tx) in mon_by_pos or g in G.MONS or g in G.INVISIBLE_MON:
                if agent.wield_best_melee_weapon():
                    return True
                return bool(agent.melee_attack(ty, tx))
            agent.move(ty, tx)
            return True
        agent.search()
        return False

    if action_id == ACT_SCARE:
        sc = _select_scare_scroll(agent)
        if sc is not None:
            agent.inventory.drop(sc)
            return True
        agent.search()
        return False

    # ACT_YIELD handled by controller (returns False to yield cleanly to Pkg34!)
    return False
