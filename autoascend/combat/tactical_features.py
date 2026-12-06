"""Strictly player-visible tactical feature extractor for the Leaf Value MLP.

Zero-peeking contract:
- Reads ONLY public observation state (`blstats`, `glyphs`, `level.seen` /
  `level.walkable` on seen tiles, publicly observed intrinsics/conditions,
  publicly unambiguous inventory items/BUC, and static NetHack 3.6.7 species
  tables via `MON.permonst` and `escalation.their_dpt`).
- Never accesses NLE internals, RNG seeds, unexplored map tiles, hidden
  monster HP/sleep/inventory, or unidentified item identity/BUC.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Sequence

import nle.nethack as nh
import numpy as np

from ..glyph import G, MON
from ..glyph.monflag import M2_STALK
from ..level import Level
from ..utils import adjacent
from .public_threat import GAZE_FIRE_SPECIES, PASSIVE_PARALYSIS_SPECIES

FEATURE_SCHEMA_VERSION = 'tactical_v1_d68'

FEATURE_NAMES: tuple[str, ...] = (
    # Block A: Hero vitals, status & public intrinsics (20)
    'hp_norm',
    'max_hp_norm',
    'hp_frac',
    'pw_frac',
    'ac_norm',
    'xl_norm',
    'str_norm',
    'dex_norm',
    'con_norm',
    'hunger_state',
    'burden_tier',
    'is_fast',
    'is_blind',
    'is_stunned',
    'is_confused',
    'is_hallu',
    'is_polymorphed',
    'in_pit_or_engulfed',
    'has_reflection',
    'has_poison_res',
    # Block B: Branch, depth & local spatial geometry (10)
    'depth_norm',
    'in_doom',
    'in_mines',
    'in_sokoban',
    'in_soko_41',
    'in_gehennom_or_castle',
    'on_escape_stair',
    'dist_escape_stair',
    'free_walkable_neighbors',
    'is_corridor_or_doorway',
    # Block C: Tactical recovery & combat resources (12)
    'on_intact_elbereth',
    'can_engrave_dust',
    'has_burn_elbereth_wand',
    'elbereth_blocked',
    'pray_safe_500',
    'pray_desperate_250',
    'known_heal_potions_log',
    'known_attack_ray_wands_log',
    'known_escape_items_log',
    'ranged_ammo_log',
    'est_melee_dpt_norm',
    'hurt_or_shot_recently',
    # Block D: Local public threat summary at projected (y', x') (18)
    'hostiles_r1',
    'hostiles_r2',
    'hostiles_r6',
    'adj_total_dpt_norm',
    'adj_dpt_over_hp',
    'max_vis_mlevel_norm',
    'fast_chaser_r3',
    'adj_elbereth_ignorers',
    'adj_stalkers',
    'vis_zapper_on_ray_line',
    'pyrolisk_gaze_exposed',
    'unresisted_poison_instakill_r3',
    'adj_passive_paralysis',
    'vis_drainer_or_disenchanter',
    'vis_boss_or_nemesis',
    'sum_static_species_hp_r3_log',
    'current_fight_outlook',
    'turns_in_encounter_log',
    # Block E: Candidate action projection deltas (8)
    'act_melee_kick',
    'act_ranged_zap',
    'act_move',
    'act_elbereth_wait',
    'act_other',
    'act_erases_intact_elbereth',
    'act_delta_adj_dpt_norm',
    'act_est_target_dmg_frac',
)

FEATURE_DIM = len(FEATURE_NAMES)
assert FEATURE_DIM == 68, f'Expected 68 features, got {FEATURE_DIM}'

FEATURE_SCHEMA_SHA256 = hashlib.sha256(
    (FEATURE_SCHEMA_VERSION + ':' + ','.join(FEATURE_NAMES)).encode('utf-8')
).hexdigest()[:16]

# Explicit pre-standardization clamp bounds (lo, hi) for outlier stability.
FEATURE_CLAMP_BOUNDS: np.ndarray = np.array([
    # Block A (20)
    (0.0, 4.0),    # hp_norm (/200)
    (0.0, 4.0),    # max_hp_norm (/200)
    (0.0, 1.2),    # hp_frac
    (0.0, 1.2),    # pw_frac
    (-4.0, 2.0),   # ac_norm (/10, clamped [-40, 20])
    (0.0, 1.5),    # xl_norm (/30)
    (0.0, 1.5),    # str_norm (/25)
    (0.0, 1.5),    # dex_norm (/25)
    (0.0, 1.5),    # con_norm (/25)
    (0.0, 5.0),    # hunger_state
    (0.0, 5.0),    # burden_tier
    (0.0, 1.0),    # is_fast
    (0.0, 1.0),    # is_blind
    (0.0, 1.0),    # is_stunned
    (0.0, 1.0),    # is_confused
    (0.0, 1.0),    # is_hallu
    (0.0, 1.0),    # is_polymorphed
    (0.0, 1.0),    # in_pit_or_engulfed
    (0.0, 1.0),    # has_reflection
    (0.0, 1.0),    # has_poison_res
    # Block B (10)
    (0.0, 1.5),    # depth_norm (/50)
    (0.0, 1.0),    # in_doom
    (0.0, 1.0),    # in_mines
    (0.0, 1.0),    # in_sokoban
    (0.0, 1.0),    # in_soko_41
    (0.0, 1.0),    # in_gehennom_or_castle
    (0.0, 1.0),    # on_escape_stair
    (0.0, 1.0),    # dist_escape_stair (/20, clamped)
    (0.0, 1.0),    # free_walkable_neighbors (/8)
    (0.0, 1.0),    # is_corridor_or_doorway
    # Block C (12)
    (0.0, 1.0),    # on_intact_elbereth
    (0.0, 1.0),    # can_engrave_dust
    (0.0, 1.0),    # has_burn_elbereth_wand
    (0.0, 1.0),    # elbereth_blocked
    (0.0, 1.0),    # pray_safe_500
    (0.0, 1.0),    # pray_desperate_250
    (0.0, 3.0),    # known_heal_potions_log
    (0.0, 3.0),    # known_attack_ray_wands_log
    (0.0, 3.0),    # known_escape_items_log
    (0.0, 5.0),    # ranged_ammo_log
    (0.0, 3.0),    # est_melee_dpt_norm (/30)
    (0.0, 1.0),    # hurt_or_shot_recently
    # Block D (18)
    (0.0, 8.0),    # hostiles_r1
    (0.0, 15.0),   # hostiles_r2
    (0.0, 25.0),   # hostiles_r6
    (0.0, 6.0),    # adj_total_dpt_norm (/50)
    (0.0, 10.0),   # adj_dpt_over_hp
    (0.0, 2.0),    # max_vis_mlevel_norm (/30)
    (0.0, 1.0),    # fast_chaser_r3
    (0.0, 8.0),    # adj_elbereth_ignorers
    (0.0, 8.0),    # adj_stalkers
    (0.0, 1.0),    # vis_zapper_on_ray_line
    (0.0, 1.0),    # pyrolisk_gaze_exposed
    (0.0, 1.0),    # unresisted_poison_instakill_r3
    (0.0, 1.0),    # adj_passive_paralysis
    (0.0, 1.0),    # vis_drainer_or_disenchanter
    (0.0, 1.0),    # vis_boss_or_nemesis
    (0.0, 7.0),    # sum_static_species_hp_r3_log
    (-2.0, 1.0),   # current_fight_outlook
    (0.0, 6.0),    # turns_in_encounter_log
    # Block E (8)
    (0.0, 1.0),    # act_melee_kick
    (0.0, 1.0),    # act_ranged_zap
    (0.0, 1.0),    # act_move
    (0.0, 1.0),    # act_elbereth_wait
    (0.0, 1.0),    # act_other
    (0.0, 1.0),    # act_erases_intact_elbereth
    (-4.0, 4.0),   # act_delta_adj_dpt_norm (/50)
    (0.0, 2.0),    # act_est_target_dmg_frac
], dtype=np.float32)

_POISON_INSTAKILL = frozenset({
    'soldier ant', 'killer bee', 'queen bee', 'water moccasin', 'pit viper',
    'snake', 'giant spider', 'scorpion', 'centipede', 'rabid rat',
})
_DRAINER_OR_DISENCHANTER = frozenset({
    'barrow wight', 'wraith', 'vampire', 'vampire lord', 'nalfeshnee',
    'disenchanter', 'rust monster', 'mind flayer', 'master mind flayer',
})
_BOSS_OR_NEMESIS = frozenset({
    'minotaur', 'leocrotta', 'owlbear', 'rock troll', 'troll', 'ice troll',
    'ogre king', 'ogre lord', 'captain', 'lieutenant', 'medusa', 'Lord Surtur',
    'Master Kaen', 'Ashikaga Takauji', 'Nalzok', 'Wizard of Yendor',
    'arch-lich', 'master lich', 'demilich', 'titan',
})
_HEAL_POTIONS = frozenset({'healing', 'extra healing', 'full healing'})
_ATTACK_RAY_WANDS = frozenset({'death', 'fire', 'cold', 'lightning', 'magic missile', 'sleep', 'striking'})
_ESCAPE_WANDS = frozenset({'teleportation', 'digging'})
_ESCAPE_SCROLLS = frozenset({'teleportation', 'scare monster'})


@dataclass(frozen=True)
class PublicMonster:
    y: int
    x: int
    mname: str
    mlevel: int
    mmove: int
    dpt: float
    avg_hp: float
    ignores_elbereth: bool
    is_stalker: bool
    is_zapper: bool


@dataclass(frozen=True)
class PublicTacticalSnapshot:
    """Frozen, strictly player-visible tactical state snapshot."""
    turn: int
    y: int
    x: int
    hp: int
    max_hp: int
    pw: int
    max_pw: int
    ac: int
    xl: int
    str_eff: int
    dex: int
    con: int
    hunger_state: int
    burden_tier: int
    is_fast: bool
    is_blind: bool
    is_stunned: bool
    is_confused: bool
    is_hallu: bool
    is_polymorphed: bool
    in_pit_or_engulfed: bool
    has_reflection: bool
    has_poison_res: bool
    depth: int
    branch: int
    level_num: int
    on_escape_stair: bool
    dist_escape_stair: float
    free_walkable_neighbors: int
    is_corridor_or_doorway: bool
    on_intact_elbereth: bool
    can_engrave_dust: bool
    has_burn_elbereth_wand: bool
    elbereth_blocked: bool
    pray_safe_500: bool
    pray_desperate_250: bool
    known_heal_potions: int
    known_attack_ray_wands: int
    known_escape_items: int
    ranged_ammo: int
    est_melee_dpt: float
    hurt_or_shot_recently: bool
    pyrolisk_gaze_exposed: bool
    current_fight_outlook: float
    turns_in_encounter: int
    monsters: tuple[PublicMonster, ...]
    # Public seen walkable mask (only True where seen & walkable) for neighbor queries
    seen_walkable: np.ndarray | None = None
    seen_escape_stairs: frozenset[tuple[int, int]] = frozenset()


def _safe_dpt(mname: str, ac: int) -> float:
    try:
        import escalation
        return float(escalation.their_dpt(mname, ac))
    except Exception:  # noqa: BLE001
        return 0.0


def _static_avg_hp(mlevel: int) -> float:
    # NetHack 3.6.7 makemon.c: average HP is ~4.5 * max(1, mlevel) (d8 per HD).
    return max(4.5, 4.5 * float(max(1, mlevel)))


def _is_usable_escape_stair(dungeon_number: int, level_number: int, obj_val: int) -> bool:
    if obj_val in G.STAIR_DOWN:
        return True
    if obj_val in G.STAIR_UP:
        if dungeon_number == Level.SOKOBAN:
            return False  # In Sokoban '<' goes deeper toward 4:1, '>' escapes.
        if dungeon_number == Level.DUNGEONS_OF_DOOM and level_number == 1:
            return False  # Dlvl 1 '<' exits the dungeon.
        return True
    return False


def _estimate_public_melee_dpt(agent) -> float:
    """Rough public melee DPT from XL, Str, and unambiguously identified wielded weapon."""
    bl = agent.blstats
    str_eff = int(getattr(bl, 'strength_percentage', 16))
    xl = int(getattr(bl, 'experience_level', 1))
    # Baseline Valkyrie starting long sword / dagger + Str/XL scaling.
    base = 6.0 + max(0, str_eff - 15) * 0.6 + min(xl, 14) * 0.5
    inv = getattr(agent, 'inventory', None)
    items = getattr(inv, 'items', None)
    main = getattr(items, 'main_hand', None) if items is not None else None
    if main is not None:
        text = str(getattr(main, 'text', '') or '')
        if 'Excalibur' in text or 'Mjollnir' in text or 'Grayswandir' in text:
            base += 10.0
        elif callable(getattr(main, 'is_unambiguous', None)) and main.is_unambiguous():
            name = getattr(getattr(main, 'object', None), 'name', '')
            if name in ('long sword', 'katana', 'broad sword', 'war hammer', 'dwarvish mattock'):
                base += 3.0
        ench = getattr(main, 'enchantment', None)
        if isinstance(ench, (int, float)) and -5 <= ench <= 10:
            base += float(ench)
    return max(1.0, float(base))


def capture_public_tactical_snapshot(
    agent,
    monsters: Sequence | None = None,
    dis: np.ndarray | None = None,
    turns_in_encounter: int = 0,
) -> PublicTacticalSnapshot:
    """Capture a strictly player-visible tactical snapshot with zero hidden-state reads."""
    bl = agent.blstats
    y0, x0 = int(bl.y), int(bl.x)
    hp = int(bl.hitpoints)
    max_hp = max(1, int(bl.max_hitpoints))
    pw = int(getattr(bl, 'energy', 0))
    max_pw = max(1, int(getattr(bl, 'max_energy', 1)))
    ac = int(getattr(bl, 'armor_class', 10))
    xl = int(getattr(bl, 'experience_level', 1))
    str_eff = int(getattr(bl, 'strength_percentage', 16))
    dex = int(getattr(bl, 'dexterity', 10))
    con = int(getattr(bl, 'constitution', 10))
    hunger = int(getattr(bl, 'hunger_state', 1))
    burden = int(getattr(bl, 'carrying_capacity', 0))
    turn = int(bl.time)
    depth = int(getattr(bl, 'depth', 1))

    ch = getattr(agent, 'character', None)
    prop = getattr(ch, 'prop', None)
    is_blind = bool(getattr(prop, 'blind', False))
    is_stunned = bool(getattr(prop, 'stun', False))
    is_confused = bool(getattr(prop, 'confusion', False))
    is_hallu = bool(getattr(prop, 'hallu', False))
    is_poly = bool(getattr(prop, 'polymorph', False))

    known_intr = set()
    if ch is not None and callable(getattr(ch, 'known_passive_intrinsics', None)):
        try:
            known_intr = set(ch.known_passive_intrinsics())
        except Exception:  # noqa: BLE001
            known_intr = set()
    is_fast = bool(
        getattr(agent, '_fast_intrinsic', False)
        or 'intrinsic speed (Fast)' in known_intr
        or 'speed' in known_intr
    )
    has_reflection = bool(callable(getattr(agent, 'has_reflection', None)) and agent.has_reflection())
    has_poison_res = ('poison resistance' in known_intr) or (
        'poison resistance' in getattr(agent, '_intrinsics_logged', ())
    )

    glyphs = np.asarray(agent.glyphs)
    engulfed = bool(np.isin(glyphs, tuple(G.SWALLOW)).any()) if hasattr(G, 'SWALLOW') else False
    in_pit = bool(callable(getattr(agent, 'in_pit', None)) and agent.in_pit())
    in_pit_or_engulfed = engulfed or in_pit

    lv = agent.current_level()
    branch, level_num = int(lv.dungeon_number), int(lv.level_number)
    seen = np.asarray(getattr(lv, 'seen', np.ones_like(lv.walkable, dtype=bool)), dtype=bool)
    walkable = np.asarray(lv.walkable, dtype=bool)
    objs = np.asarray(lv.objects)
    # Zero-peeking: only ever inspect terrain on publicly seen tiles.
    seen_walkable = seen & walkable
    h, w = seen_walkable.shape

    free_neighbors = 0
    wall_neighbors = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y0 + dy, x0 + dx
            if 0 <= ny < h and 0 <= nx < w and seen_walkable[ny, nx]:
                free_neighbors += 1
            else:
                wall_neighbors += 1
    here_obj = int(objs[y0, x0]) if (0 <= y0 < h and 0 <= x0 < w and seen[y0, x0]) else -1
    is_corridor_or_doorway = (wall_neighbors >= 5) or (here_obj in G.DOORS)

    seen_escape_stairs: set[tuple[int, int]] = set()
    if objs.dtype == np.int16:
        from .. import utils as _aa_utils
        stair_mask = seen & _aa_utils.isin(objs, G.STAIR_UP, G.STAIR_DOWN)
    else:
        stair_mask = seen & (np.isin(objs, tuple(G.STAIR_UP)) | np.isin(objs, tuple(G.STAIR_DOWN)))
    stair_ys, stair_xs = np.where(stair_mask)
    for sy, sx in zip(stair_ys, stair_xs):
        sy_i, sx_i = int(sy), int(sx)
        if _is_usable_escape_stair(branch, level_num, int(objs[sy_i, sx_i])):
            seen_escape_stairs.add((sy_i, sx_i))
    on_escape_stair = (y0, x0) in seen_escape_stairs
    dist_escape = 20.0
    if on_escape_stair:
        dist_escape = 0.0
    elif seen_escape_stairs:
        if dis is not None:
            ds = [int(dis[sq]) for sq in seen_escape_stairs if int(dis[sq]) >= 0]
            if ds:
                dist_escape = float(min(20, min(ds)))
        else:
            dist_escape = float(min(20, min(max(abs(sy - y0), abs(sx - x0)) for sy, sx in seen_escape_stairs)))

    inv = getattr(agent, 'inventory', None)
    engr_below = str(getattr(inv, 'engraving_below_me', '') or '').lower()
    on_intact_elbereth = (engr_below == 'elbereth')
    can_engrave_dust = bool(callable(getattr(agent, 'can_engrave', None)) and agent.can_engrave())
    has_burn_wand = bool(callable(getattr(agent, '_elbereth_wand', None)) and agent._elbereth_wand() is not None)
    elbereth_blocked = bool(callable(getattr(agent, 'elbereth_blocked', None)) and agent.elbereth_blocked())
    pray_safe_500 = bool(callable(getattr(agent, 'is_safe_to_pray', None)) and agent.is_safe_to_pray(500))
    pray_desp_250 = bool(callable(getattr(agent, 'is_safe_to_pray', None)) and agent.is_safe_to_pray(250))

    known_heal = 0
    known_attack_wands = 0
    known_escape = 0
    ranged_ammo = 0
    items_iter = getattr(inv, 'items', None) or ()
    is_known_empty = getattr(inv, 'is_known_empty', lambda _w: False)
    for it in items_iter:
        cnt = int(getattr(it, 'count', 1) or 1)
        cat = getattr(it, 'category', None)
        unamb = bool(callable(getattr(it, 'is_unambiguous', None)) and it.is_unambiguous())
        oname = getattr(getattr(it, 'object', None), 'name', None) if unamb else None
        if unamb and getattr(it, 'equipped', False) and oname in ('poison resistance', 'amulet versus poison'):
            has_poison_res = True
        if cat == nh.POTION_CLASS and oname in _HEAL_POTIONS:
            known_heal += cnt
        elif cat == nh.WAND_CLASS:
            empty = (
                bool(is_known_empty(it))
                or getattr(it, 'comment', '') == 'EMPT'
                or bool(callable(getattr(it, 'has_known_empty_charges', None)) and it.has_known_empty_charges())
            )
            if not empty:
                if oname in _ATTACK_RAY_WANDS:
                    known_attack_wands += 1
                elif oname in _ESCAPE_WANDS:
                    known_escape += 1
                elif getattr(it, 'objs', None) and {o.name for o in it.objs} <= {'death', 'sleep'}:
                    known_attack_wands += 1
        elif cat == nh.SCROLL_CLASS and oname in _ESCAPE_SCROLLS:
            known_escape += cnt
        if callable(getattr(it, 'is_thrown_projectile', None)) and it.is_thrown_projectile():
            ranged_ammo += cnt

    dive = getattr(getattr(agent, 'global_logic', None), 'dive', None)
    hurt_rec = bool(callable(getattr(agent, '_hurt_recently', None)) and agent._hurt_recently(3))
    shot_rec = bool(dive is not None and callable(getattr(dive, 'shot_recently', None)) and dive.shot_recently())
    pyro_exp = bool(dive is not None and callable(getattr(dive, 'pyrolisk_gaze_exposed', None)) and dive.pyrolisk_gaze_exposed())

    # Active public zapper tracking (message-observed only).
    zap_info = getattr(agent, '_zapper', None)
    zap_lv = getattr(agent, '_zapper_level', None)
    active_zapper_name = None
    if zap_info is not None and zap_lv == (branch, level_num) and turn - int(zap_info[2]) <= 30:
        active_zapper_name = str(zap_info[0])

    if monsters is None:
        raw_mons = agent.fight_monsters() if callable(getattr(agent, 'fight_monsters', None)) else agent.get_visible_monsters()
    else:
        raw_mons = monsters
    peaceful_mask = getattr(getattr(agent, 'monster_tracker', None), 'peaceful_monster_mask', None)
    ignores_elb_fn = getattr(dive, '_melee_ignores_elbereth', lambda _m: False) if dive is not None else (lambda _m: False)

    pub_mons: list[PublicMonster] = []
    for entry in (raw_mons or ()):
        _, my, mx, mon = entry[0], int(entry[1]), int(entry[2]), entry[3]
        if (my, mx) == (y0, x0):
            continue
        if peaceful_mask is not None and peaceful_mask[my, mx]:
            continue
        if is_hallu:
            # During hallucination monster species glyphs are unreliable; treat generically.
            mname = 'unknown'
            mlevel = max(1, xl)
            mmove = 12
            dpt = 4.0
            ign = False
            stalk = False
        else:
            mname = str(getattr(mon, 'mname', 'unknown'))
            mlevel = int(getattr(mon, 'mlevel', 1))
            mmove = int(getattr(mon, 'mmove', 12))
            dpt = _safe_dpt(mname, ac)
            ign = bool(ignores_elb_fn(mon))
            stalk = bool(getattr(mon, 'mflags2', 0) & M2_STALK)
        pub_mons.append(PublicMonster(
            y=my, x=mx, mname=mname, mlevel=mlevel, mmove=mmove,
            dpt=dpt, avg_hp=_static_avg_hp(mlevel),
            ignores_elbereth=ign, is_stalker=stalk,
            is_zapper=(active_zapper_name is not None and mname == active_zapper_name),
        ))

    try:
        o = agent.fight_outlook(raw_mons) if callable(getattr(agent, 'fight_outlook', None)) else None
        outlook = float(o) if o is not None else 0.5
    except Exception:  # noqa: BLE001
        outlook = 0.5

    return PublicTacticalSnapshot(
        turn=turn, y=y0, x=x0, hp=hp, max_hp=max_hp, pw=pw, max_pw=max_pw,
        ac=ac, xl=xl, str_eff=str_eff, dex=dex, con=con,
        hunger_state=hunger, burden_tier=burden,
        is_fast=is_fast, is_blind=is_blind, is_stunned=is_stunned,
        is_confused=is_confused, is_hallu=is_hallu, is_polymorphed=is_poly,
        in_pit_or_engulfed=in_pit_or_engulfed,
        has_reflection=has_reflection, has_poison_res=has_poison_res,
        depth=depth, branch=branch, level_num=level_num,
        on_escape_stair=on_escape_stair, dist_escape_stair=dist_escape,
        free_walkable_neighbors=free_neighbors, is_corridor_or_doorway=is_corridor_or_doorway,
        on_intact_elbereth=on_intact_elbereth, can_engrave_dust=can_engrave_dust,
        has_burn_elbereth_wand=has_burn_wand, elbereth_blocked=elbereth_blocked,
        pray_safe_500=pray_safe_500, pray_desperate_250=pray_desp_250,
        known_heal_potions=known_heal, known_attack_ray_wands=known_attack_wands,
        known_escape_items=known_escape, ranged_ammo=ranged_ammo,
        est_melee_dpt=_estimate_public_melee_dpt(agent),
        hurt_or_shot_recently=(hurt_rec or shot_rec),
        pyrolisk_gaze_exposed=pyro_exp,
        current_fight_outlook=outlook,
        turns_in_encounter=int(max(0, turns_in_encounter)),
        monsters=tuple(pub_mons),
        seen_walkable=seen_walkable,
        seen_escape_stairs=frozenset(seen_escape_stairs),
    )


def _threat_block_at(snap: PublicTacticalSnapshot, py: int, px: int) -> tuple[float, ...]:
    """Compute the 18-dim Block D threat vector at projected hero position (py, px)."""
    r1 = r2 = r6 = 0
    adj_dpt = 0.0
    max_ml = 0
    fast_r3 = 0.0
    adj_ign = 0
    adj_stalk = 0
    zapper_line = 0.0
    poison_r3 = 0.0
    adj_para = 0.0
    drainer = 0.0
    boss = 0.0
    sum_hp_r3 = 0.0

    for m in snap.monsters:
        dy = m.y - py
        dx = m.x - px
        d = max(abs(dy), abs(dx))
        if d <= 6:
            r6 += 1
        if d <= 2:
            r2 += 1
        if d <= 3:
            sum_hp_r3 += m.avg_hp
            if m.mmove > 12:
                fast_r3 = 1.0
            if not snap.has_poison_res and m.mname in _POISON_INSTAKILL:
                poison_r3 = 1.0
        if d <= 1:
            r1 += 1
            adj_dpt += m.dpt
            if m.ignores_elbereth:
                adj_ign += 1
            if m.is_stalker:
                adj_stalk += 1
            if m.mname in PASSIVE_PARALYSIS_SPECIES:
                adj_para = 1.0
        if m.mlevel > max_ml:
            max_ml = m.mlevel
        if m.is_zapper and not snap.has_reflection and d <= 8:
            if dy == 0 or dx == 0 or abs(dy) == abs(dx):
                zapper_line = 1.0
        if m.mname in _DRAINER_OR_DISENCHANTER:
            drainer = 1.0
        if m.mname in _BOSS_OR_NEMESIS:
            boss = 1.0

    hp_safe = float(max(1, snap.hp))
    return (
        float(r1),
        float(r2),
        float(r6),
        adj_dpt / 50.0,
        adj_dpt / hp_safe,
        float(max_ml) / 30.0,
        fast_r3,
        float(adj_ign),
        float(adj_stalk),
        zapper_line,
        1.0 if snap.pyrolisk_gaze_exposed else 0.0,
        poison_r3,
        adj_para,
        drainer,
        boss,
        math.log1p(sum_hp_r3),
        snap.current_fight_outlook,
        math.log1p(float(snap.turns_in_encounter)),
    )


def _base_prefix(snap: PublicTacticalSnapshot) -> np.ndarray:
    """Blocks A+B+C (42 dims) for the current snapshot."""
    in_doom = 1.0 if snap.branch == Level.DUNGEONS_OF_DOOM else 0.0
    in_mines = 1.0 if snap.branch == Level.GNOMISH_MINES else 0.0
    in_soko = 1.0 if snap.branch == Level.SOKOBAN else 0.0
    in_soko_41 = 1.0 if (snap.branch == Level.SOKOBAN and snap.level_num == 1) else 0.0
    in_geh = 1.0 if (snap.branch == 1 or snap.depth >= 25) else 0.0
    return np.array([
        # Block A (20)
        snap.hp / 200.0,
        snap.max_hp / 200.0,
        snap.hp / float(max(1, snap.max_hp)),
        snap.pw / float(max(1, snap.max_pw)),
        snap.ac / 10.0,
        snap.xl / 30.0,
        snap.str_eff / 25.0,
        snap.dex / 25.0,
        snap.con / 25.0,
        float(snap.hunger_state),
        float(snap.burden_tier),
        1.0 if snap.is_fast else 0.0,
        1.0 if snap.is_blind else 0.0,
        1.0 if snap.is_stunned else 0.0,
        1.0 if snap.is_confused else 0.0,
        1.0 if snap.is_hallu else 0.0,
        1.0 if snap.is_polymorphed else 0.0,
        1.0 if snap.in_pit_or_engulfed else 0.0,
        1.0 if snap.has_reflection else 0.0,
        1.0 if snap.has_poison_res else 0.0,
        # Block B (10)
        snap.depth / 50.0,
        in_doom,
        in_mines,
        in_soko,
        in_soko_41,
        in_geh,
        1.0 if snap.on_escape_stair else 0.0,
        snap.dist_escape_stair / 20.0,
        snap.free_walkable_neighbors / 8.0,
        1.0 if snap.is_corridor_or_doorway else 0.0,
        # Block C (12)
        1.0 if snap.on_intact_elbereth else 0.0,
        1.0 if snap.can_engrave_dust else 0.0,
        1.0 if snap.has_burn_elbereth_wand else 0.0,
        1.0 if snap.elbereth_blocked else 0.0,
        1.0 if snap.pray_safe_500 else 0.0,
        1.0 if snap.pray_desperate_250 else 0.0,
        math.log1p(float(snap.known_heal_potions)),
        math.log1p(float(snap.known_attack_ray_wands)),
        math.log1p(float(snap.known_escape_items)),
        math.log1p(float(snap.ranged_ammo)),
        snap.est_melee_dpt / 30.0,
        1.0 if snap.hurt_or_shot_recently else 0.0,
    ], dtype=np.float32)


def clamp_features(X: np.ndarray) -> np.ndarray:
    """Apply explicit per-feature outlier clamps before z-score standardization."""
    lo = FEATURE_CLAMP_BOUNDS[:, 0]
    hi = FEATURE_CLAMP_BOUNDS[:, 1]
    return np.clip(X, lo, hi).astype(np.float32, copy=False)


def extract_base_features(snap: PublicTacticalSnapshot) -> np.ndarray:
    """Extract the 68-dim float32 feature vector for the current state (neutral action)."""
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    vec[:42] = _base_prefix(snap)
    vec[42:60] = np.asarray(_threat_block_at(snap, snap.y, snap.x), dtype=np.float32)
    # Block E = zeros for base state
    return clamp_features(vec)


def extract_sim_leaf_features(
    snap: PublicTacticalSnapshot,
    leaf_states: Sequence,
    ctx,
) -> np.ndarray:
    """Project K 4-ply simulated TE2 SimStates into (K, 68) state-only feature vectors.

    Zero-peeking: uses ONLY the root PublicTacticalSnapshot plus simulated leaf
    coordinates, HP, Elbereth state, and surviving simulated monsters from TE2.
    Block E (action dims 60..67) is zeroed to match state_only=True leaf value MLPs.
    """
    k = len(leaf_states)
    if k == 0:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)

    prefix = _base_prefix(snap)
    out = np.zeros((k, FEATURE_DIM), dtype=np.float32)
    sw = snap.seen_walkable
    h, w = sw.shape if sw is not None else (0, 0)
    max_hp = float(max(1, snap.max_hp))
    mon_statics = ctx.mon_statics
    h_spd = float(max(1.0, ctx.h_speed))

    # Map original public monster attributes (is_zapper, etc.) by name for leaf projection
    zapper_names = {m.mname for m in snap.monsters if m.is_zapper}

    for i, st in enumerate(leaf_states):
        row = out[i]
        row[:42] = prefix
        hp_leaf = max(0.0, float(st.hp))
        py, px = int(st.hy), int(st.hx)
        row[0] = hp_leaf / 200.0
        row[2] = hp_leaf / max_hp

        # Update spatial features (Block B) at leaf position
        row[26] = 1.0 if (py, px) in snap.seen_escape_stairs else 0.0
        if snap.seen_escape_stairs:
            d_st = min(20, min(max(abs(sy - py), abs(sx - px)) for sy, sx in snap.seen_escape_stairs))
            row[27] = d_st / 20.0
        if sw is not None:
            fn = 0
            wn = 0
            for ddy in (-1, 0, 1):
                for ddx in (-1, 0, 1):
                    if ddy == 0 and ddx == 0:
                        continue
                    ny, nx = py + ddy, px + ddx
                    if 0 <= ny < h and 0 <= nx < w and sw[ny, nx]:
                        fn += 1
                    else:
                        wn += 1
            row[28] = fn / 8.0
            row[29] = 1.0 if wn >= 5 else 0.0
        row[30] = 1.0 if float(st.elbereth) >= 0.70 else 0.0

        # Recompute Block D threat features from surviving simulated monsters
        r1 = r2 = r6 = 0
        adj_dpt = 0.0
        max_ml = 0
        fast_r3 = 0.0
        adj_ign = 0
        adj_stalk = 0
        zapper_line = 0.0
        poison_r3 = 0.0
        adj_para = 0.0
        drainer = 0.0
        boss = 0.0
        sum_hp_r3 = 0.0
        pyro_exp = 0.0

        for my, mx, m_idx, rem_hp, _en, _dis in st.monsters:
            ms = mon_statics[m_idx]
            dy = my - py
            dx = mx - px
            d = max(abs(dy), abs(dx))
            mname = ms.name
            if d <= 6:
                r6 += 1
            if d <= 2:
                r2 += 1
            if d <= 3:
                sum_hp_r3 += max(0.0, float(rem_hp))
                if ms.speed > 12.0:
                    fast_r3 = 1.0
                if not snap.has_poison_res and mname in _POISON_INSTAKILL:
                    poison_r3 = 1.0
            if d <= 1:
                r1 += 1
                adj_dpt += ms.exp_dmg_act * (ms.speed / h_spd)
                if not ms.respects_elbereth:
                    adj_ign += 1
                if ms.is_stalker:
                    adj_stalk += 1
                if mname in PASSIVE_PARALYSIS_SPECIES:
                    adj_para = 1.0
            if ms.level > max_ml:
                max_ml = ms.level
            if mname in zapper_names and not snap.has_reflection and d <= 8:
                if dy == 0 or dx == 0 or abs(dy) == abs(dx):
                    zapper_line = 1.0
            if ms.is_pyrolisk and d <= 8:
                if ctx.opaque is None:
                    pyro_exp = 1.0
                else:
                    from .public_threat import couldsee_clear_path
                    if couldsee_clear_path(ctx.opaque, (my, mx), (py, px)):
                        pyro_exp = 1.0
            if mname in _DRAINER_OR_DISENCHANTER:
                drainer = 1.0
            if mname in _BOSS_OR_NEMESIS:
                boss = 1.0

        hp_safe = max(1.0, hp_leaf)
        est_rem = adj_dpt * max(1.0, sum_hp_r3 / max(2.0, float(ctx.melee_dmg)))
        leaf_outlook = max(-1.0, min(1.0, (hp_leaf - est_rem) / max_hp))
        row[42:60] = (
            float(r1),
            float(r2),
            float(r6),
            adj_dpt / 50.0,
            adj_dpt / hp_safe,
            float(max_ml) / 30.0,
            fast_r3,
            float(adj_ign),
            float(adj_stalk),
            zapper_line,
            pyro_exp,
            poison_r3,
            adj_para,
            drainer,
            boss,
            math.log1p(sum_hp_r3),
            leaf_outlook,
            math.log1p(float(snap.turns_in_encounter + 4)),
        )

    return clamp_features(out)


def action_family_id(action: tuple) -> int:
    """Map a fight2 action tuple to a compact int family ID (0..4)."""
    kind = action[0]
    if kind in ('melee', 'kick'):
        return 0
    if kind in ('ranged', 'zap'):
        return 1
    if kind == 'move':
        return 2
    if kind in ('elbereth', 'wait', 'bait'):
        return 3
    return 4


def extract_action_features(
    snap: PublicTacticalSnapshot,
    actions: Sequence[tuple],
) -> np.ndarray:
    """Extract (K, 68) float32 feature matrix for K fight2 candidate action tuples."""
    k = len(actions)
    if k == 0:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)

    prefix = _base_prefix(snap)
    base_threat = _threat_block_at(snap, snap.y, snap.x)
    base_adj_dpt = base_threat[3] * 50.0
    out = np.empty((k, FEATURE_DIM), dtype=np.float32)
    sw = snap.seen_walkable
    h, w = sw.shape if sw is not None else (0, 0)

    mon_by_pos = {(m.y, m.x): m for m in snap.monsters}

    for i, act in enumerate(actions):
        kind = act[0]
        row = out[i]
        row[:42] = prefix
        py, px = snap.y, snap.x
        threat_vec = base_threat

        if kind == 'move' and len(act) >= 3:
            py = snap.y + int(act[1])
            px = snap.x + int(act[2])
            threat_vec = _threat_block_at(snap, py, px)
            # Update spatial features (Block B) for projected tile (py, px)
            row[26] = 1.0 if (py, px) in snap.seen_escape_stairs else 0.0
            if snap.seen_escape_stairs:
                d_st = min(20, min(max(abs(sy - py), abs(sx - px)) for sy, sx in snap.seen_escape_stairs))
                row[27] = d_st / 20.0
            if sw is not None:
                fn = 0
                wn = 0
                for ddy in (-1, 0, 1):
                    for ddx in (-1, 0, 1):
                        if ddy == 0 and ddx == 0:
                            continue
                        ny, nx = py + ddy, px + ddx
                        if 0 <= ny < h and 0 <= nx < w and sw[ny, nx]:
                            fn += 1
                        else:
                            wn += 1
                row[28] = fn / 8.0
                row[29] = 1.0 if wn >= 5 else 0.0
            # Moving off an Elbereth square loses Elbereth protection.
            row[30] = 0.0

        row[42:60] = threat_vec
        proj_adj_dpt = threat_vec[3] * 50.0

        # Block E: action family one-hot + projection deltas
        row[60:68] = 0.0
        fam = action_family_id(act)
        row[60 + fam] = 1.0

        # Erasing Elbereth: attacking/zapping from intact Elbereth smudges it (mon.c:2895)
        erases_elb = 0.0
        est_dmg_frac = 0.0
        if kind in ('melee', 'kick') and len(act) >= 3:
            ty, tx = snap.y + int(act[1]), snap.x + int(act[2])
            tgt = mon_by_pos.get((ty, tx))
            if snap.on_intact_elbereth and (tgt is None or not tgt.ignores_elbereth):
                erases_elb = 1.0
            if tgt is not None:
                est_dmg_frac = min(2.0, snap.est_melee_dpt / max(1.0, tgt.avg_hp))
        elif kind in ('ranged', 'zap') and len(act) >= 3:
            if snap.on_intact_elbereth:
                erases_elb = 1.0
            dy, dx = int(act[1]), int(act[2])
            # Approximate first monster along ray direction
            best_tgt = None
            best_d = 99
            for m in snap.monsters:
                mdy, mdx = m.y - snap.y, m.x - snap.x
                if mdy == 0 and mdx == 0:
                    continue
                if np.sign(mdy) == np.sign(dy) and np.sign(mdx) == np.sign(dx):
                    if dy == 0 or dx == 0 or abs(mdy) == abs(mdx):
                        d = max(abs(mdy), abs(mdx))
                        if d < best_d:
                            best_d = d
                            best_tgt = m
            if best_tgt is not None:
                dmg = 22.0 if kind == 'zap' else max(4.0, snap.est_melee_dpt * 0.65)
                est_dmg_frac = min(2.0, dmg / max(1.0, best_tgt.avg_hp))
        elif kind == 'move' and snap.on_intact_elbereth:
            erases_elb = 1.0
        elif kind == 'elbereth' and not snap.elbereth_blocked:
            # 1-ply afterstate projection: engraving Elbereth puts us on intact Elbereth.
            row[30] = 1.0

        if erases_elb > 0.0:
            row[30] = 0.0

        row[65] = erases_elb
        row[66] = (proj_adj_dpt - base_adj_dpt) / 50.0
        row[67] = est_dmg_frac

    return clamp_features(out)


def compute_sample_weight(snap: PublicTacticalSnapshot) -> float:
    """Upweight deadly/boss/Sokoban-4:1 encounters (2.5x) and mid-tier threats (1.5x)."""
    hp_safe = float(max(1, snap.hp))
    adj_dpt = sum(m.dpt for m in snap.monsters if adjacent((m.y, m.x), (snap.y, snap.x)))
    fast_r3 = any(m.mmove > 12 and max(abs(m.y - snap.y), abs(m.x - snap.x)) <= 3 for m in snap.monsters)
    boss_vis = any(m.mname in _BOSS_OR_NEMESIS for m in snap.monsters)
    poison_r3 = (not snap.has_poison_res) and any(
        m.mname in _POISON_INSTAKILL and max(abs(m.y - snap.y), abs(m.x - snap.x)) <= 3
        for m in snap.monsters
    )
    zapper_vis = any(m.is_zapper for m in snap.monsters) and not snap.has_reflection

    if (
        (snap.branch == Level.SOKOBAN and snap.level_num == 1)
        or snap.branch == 1
        or snap.depth >= 25
        or boss_vis
        or (adj_dpt / hp_safe) >= 0.25
        or fast_r3
        or poison_r3
        or zapper_vis
    ):
        return 2.5
    max_ml = max((m.mlevel for m in snap.monsters), default=0)
    if (
        snap.branch == Level.SOKOBAN
        or snap.branch == Level.GNOMISH_MINES
        or (snap.hp / float(max(1, snap.max_hp))) < 0.60
        or max_ml >= snap.xl - 1
    ):
        return 1.5
    return 1.0
