"""Strictly player-visible Macro Value Ensemble (HistGradientBoosting + Ridge/Logistic).

Scores discrete Sokoban-critical macro decisions (e.g., exiting D1-D3 grind at
XL 6/7/8/9 vs grinding longer) via counterfactual delta:
    delta_V = V_macro(state, option=1) - V_macro(state, option=0)

Zero-peeking contract: reads ONLY public blstats, publicly observed intrinsics,
and publicly unambiguous inventory items.
"""
from __future__ import annotations

import hashlib
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import nle.nethack as nh
import numpy as np

from .level import Level

MACRO_SCHEMA_VERSION = 'macro_soko_v1_d34'

MACRO_FEATURE_NAMES: tuple[str, ...] = (
    'xl_norm',
    'hp_norm',
    'max_hp_norm',
    'hp_frac',
    'ac_norm',
    'str_norm',
    'dex_norm',
    'con_norm',
    'gold_log',
    'turn_log',
    'depth_norm',
    'max_depth_norm',
    'milestone_id',
    'has_excalibur',
    'weapon_ench_norm',
    'has_pickaxe',
    'has_mithril_or_better',
    'has_shield',
    'has_reflection',
    'has_mr',
    'has_poison_res',
    'has_fire_res',
    'has_fast',
    'has_telepathy',
    'carried_food_cnt_log',
    'heal_potions_log',
    'attack_wands_log',
    'escape_items_log',
    'ranged_ammo_log',
    'scroll_earth_cnt',
    'pray_safe_500',
    'oracle_found',
    'soko_entered',
    # Counterfactual action indicator: 1.0 = exit grind / advance to Sokoban now, 0.0 = keep grinding
    'action_advance_soko',
)

MACRO_FEATURE_DIM = len(MACRO_FEATURE_NAMES)
assert MACRO_FEATURE_DIM == 34

MACRO_SCHEMA_SHA256 = hashlib.sha256(
    (MACRO_SCHEMA_VERSION + ':' + ','.join(MACRO_FEATURE_NAMES)).encode('utf-8')
).hexdigest()[:16]

_HEAL_POTIONS = frozenset({'healing', 'extra healing', 'full healing'})
_ATTACK_WANDS = frozenset({'death', 'fire', 'cold', 'lightning', 'magic missile', 'sleep', 'striking'})
_ESCAPE_WANDS = frozenset({'teleportation', 'digging'})
_ESCAPE_SCROLLS = frozenset({'teleportation', 'scare monster'})
_GOOD_BODY_ARMOR = frozenset({
    'dwarvish mithril-coat', 'elven mithril-coat', 'gray dragon scale mail',
    'silver dragon scale mail', 'red dragon scale mail', 'black dragon scale mail',
    'white dragon scale mail', 'blue dragon scale mail', 'green dragon scale mail',
    'plate mail', 'crystal plate mail', 'banded mail', 'splint mail',
})


def extract_macro_features(agent, *, action_advance_soko: float = 0.0) -> np.ndarray:
    """Extract strictly public 34-dim float32 macro state vector."""
    bl = agent.blstats
    xl = int(getattr(bl, 'experience_level', 1))
    hp = int(getattr(bl, 'hitpoints', 1))
    max_hp = max(1, int(getattr(bl, 'max_hitpoints', 1)))
    ac = int(getattr(bl, 'armor_class', 10))
    str_eff = int(getattr(bl, 'strength_percentage', 16))
    dex = int(getattr(bl, 'dexterity', 10))
    con = int(getattr(bl, 'constitution', 10))
    gold = max(0, int(getattr(bl, 'gold', 0)))
    turn = max(0, int(getattr(bl, 'time', 0)))
    depth = int(getattr(bl, 'depth', 1))

    levels = getattr(agent, 'levels', {}) or {}
    max_depth = max([depth] + [int(k[1]) for k in levels if k[0] == Level.DUNGEONS_OF_DOOM])
    gl = getattr(agent, 'global_logic', None)
    milestone = int(getattr(gl, 'milestone', 1)) if gl is not None else 1
    oracle_found = 1.0 if (gl is not None and getattr(gl, 'oracle_level', None) is not None) else 0.0
    soko_entered = 1.0 if any(k[0] == Level.SOKOBAN for k in levels) else 0.0

    ch = getattr(agent, 'character', None)
    known_intr = set()
    if ch is not None and callable(getattr(ch, 'known_passive_intrinsics', None)):
        try:
            known_intr = set(ch.known_passive_intrinsics())
        except Exception:  # noqa: BLE001
            known_intr = set()
    logged_intr = set(getattr(agent, '_intrinsics_logged', ()))
    all_intr = known_intr | logged_intr

    has_fast = 1.0 if (getattr(agent, '_fast_intrinsic', False) or 'intrinsic speed (Fast)' in all_intr or 'speed' in all_intr) else 0.0
    has_poison_res = 1.0 if 'poison resistance' in all_intr else 0.0
    has_fire_res = 1.0 if 'fire resistance' in all_intr else 0.0
    has_telepathy = 1.0 if (getattr(ch, 'telepathic', False) or 'telepathy' in all_intr) else 0.0
    has_reflection = 1.0 if (callable(getattr(agent, 'has_reflection', None)) and agent.has_reflection()) else 0.0
    has_mr = 0.0

    has_excalibur = 0.0
    weapon_ench = 0.0
    has_pickaxe = 0.0
    has_mithril = 0.0
    has_shield = 0.0
    food_cnt = 0
    heal_cnt = 0
    atk_wands = 0
    esc_items = 0
    ranged_ammo = 0
    earth_cnt = 0

    inv = getattr(agent, 'inventory', None)
    items = getattr(inv, 'items', None) or ()
    is_known_empty = getattr(inv, 'is_known_empty', lambda _w: False)
    for it in items:
        cnt = int(getattr(it, 'count', 1) or 1)
        cat = getattr(it, 'category', None)
        text = str(getattr(it, 'text', '') or '')
        unamb = bool(callable(getattr(it, 'is_unambiguous', None)) and it.is_unambiguous())
        oname = getattr(getattr(it, 'object', None), 'name', None) if unamb else None
        eq = bool(getattr(it, 'equipped', False))
        if 'Excalibur' in text:
            has_excalibur = 1.0
        if eq and getattr(items, 'main_hand', None) is it:
            ench = getattr(it, 'enchantment', None)
            if isinstance(ench, (int, float)) and -5 <= ench <= 10:
                weapon_ench = float(ench)
        if unamb and oname in ('pick-axe', 'dwarvish mattock'):
            has_pickaxe = 1.0
        if eq and unamb and oname in _GOOD_BODY_ARMOR:
            has_mithril = 1.0
        if eq and unamb and oname in ('cloak of magic resistance', 'gray dragon scale mail', 'gray dragon scales'):
            has_mr = 1.0
        if eq and unamb and oname in ('poison resistance', 'amulet versus poison'):
            has_poison_res = 1.0
        if eq and getattr(items, 'off_hand', None) is it:
            has_shield = 1.0
        if cat == nh.FOOD_CLASS:
            food_cnt += cnt
        elif cat == nh.POTION_CLASS and oname in _HEAL_POTIONS:
            heal_cnt += cnt
        elif cat == nh.WAND_CLASS:
            empty = (
                bool(is_known_empty(it))
                or getattr(it, 'comment', '') == 'EMPT'
                or bool(callable(getattr(it, 'has_known_empty_charges', None)) and it.has_known_empty_charges())
            )
            if not empty:
                if oname in _ATTACK_WANDS or (getattr(it, 'objs', None) and {o.name for o in it.objs} <= {'death', 'sleep'}):
                    atk_wands += 1
                elif oname in _ESCAPE_WANDS:
                    esc_items += 1
        elif cat == nh.SCROLL_CLASS:
            if oname in _ESCAPE_SCROLLS:
                esc_items += cnt
            elif oname == 'earth':
                earth_cnt += cnt
        if callable(getattr(it, 'is_thrown_projectile', None)) and it.is_thrown_projectile():
            ranged_ammo += cnt

    pray_safe = 1.0 if (callable(getattr(agent, 'is_safe_to_pray', None)) and agent.is_safe_to_pray(500)) else 0.0

    vec = np.array([
        np.clip(xl / 20.0, 0.0, 1.5),
        np.clip(hp / 200.0, 0.0, 3.0),
        np.clip(max_hp / 200.0, 0.0, 3.0),
        np.clip(hp / float(max_hp), 0.0, 1.2),
        np.clip(ac / 10.0, -4.0, 2.0),
        np.clip(str_eff / 25.0, 0.0, 1.5),
        np.clip(dex / 25.0, 0.0, 1.5),
        np.clip(con / 25.0, 0.0, 1.5),
        math.log1p(float(gold)),
        math.log1p(float(turn)),
        np.clip(depth / 30.0, 0.0, 2.0),
        np.clip(max_depth / 30.0, 0.0, 2.0),
        float(milestone) / 7.0,
        has_excalibur,
        np.clip(weapon_ench / 10.0, -0.5, 1.0),
        has_pickaxe,
        has_mithril,
        has_shield,
        has_reflection,
        has_mr,
        has_poison_res,
        has_fire_res,
        has_fast,
        has_telepathy,
        math.log1p(float(food_cnt)),
        math.log1p(float(heal_cnt)),
        math.log1p(float(atk_wands)),
        math.log1p(float(esc_items)),
        math.log1p(float(ranged_ammo)),
        float(min(5, earth_cnt)),
        pray_safe,
        oracle_found,
        soko_entered,
        float(action_advance_soko),
    ], dtype=np.float32)
    return vec


@dataclass
class MacroValueEnsemble:
    """Blended HistGradientBoosting + Ridge/Logistic counterfactual value model."""
    hgb_win: Any
    hgb_prog: Any
    lin_win: Any
    lin_prog: Any
    mean: np.ndarray
    std: np.ndarray
    w_win: float = 0.6
    w_hgb: float = 0.5
    schema_sha256: str = MACRO_SCHEMA_SHA256

    def _std_x(self, X: np.ndarray) -> np.ndarray:
        z = (np.asarray(X, dtype=np.float32) - self.mean) / self.std
        return np.clip(z, -8.0, 8.0)

    def predict_value(self, X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float32))
        Z = self._std_x(X2)
        p_hgb = self.hgb_win.predict_proba(X2)[:, 1]
        r_hgb = np.clip(self.hgb_prog.predict(X2), 0.0, 1.0)
        p_lin = self.lin_win.predict_proba(Z)[:, 1]
        r_lin = np.clip(self.lin_prog.predict(Z), 0.0, 1.0)
        p = self.w_hgb * p_hgb + (1.0 - self.w_hgb) * p_lin
        r = self.w_hgb * r_hgb + (1.0 - self.w_hgb) * r_lin
        return (self.w_win * p + (1.0 - self.w_win) * r).astype(np.float32)

    def counterfactual_delta(self, state_opt: np.ndarray, state_base: np.ndarray) -> float:
        vals = self.predict_value(np.stack([state_opt, state_base], axis=0))
        return float(vals[0] - vals[1])

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('wb') as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> 'MacroValueEnsemble':
        with Path(path).open('rb') as f:
            obj = pickle.load(f)
        if getattr(obj, 'schema_sha256', None) != MACRO_SCHEMA_SHA256:
            raise ValueError('MacroValueEnsemble schema mismatch')
        return obj


@dataclass
class MacroValueMLP:
    """Portable pure-NumPy Macro Value MLP (.npz, zero sklearn pickle dependency)."""
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    w3: np.ndarray
    b3: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    w_win: float = 0.65
    schema_sha256: str = MACRO_SCHEMA_SHA256

    def _std_x(self, X: np.ndarray) -> np.ndarray:
        z = (np.asarray(X, dtype=np.float32) - self.mean) / self.std
        return np.clip(z, -8.0, 8.0)

    def predict_value(self, X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float32))
        z = self._std_x(X2)
        h1 = np.maximum(0.0, z @ self.w1 + self.b1)
        h2 = np.maximum(0.0, h1 @ self.w2 + self.b2)
        out = h2 @ self.w3 + self.b3
        p_win = 1.0 / (1.0 + np.exp(-np.clip(out[:, 0], -20.0, 20.0)))
        r_prog = np.clip(out[:, 1], 0.0, 1.0)
        return (self.w_win * p_win + (1.0 - self.w_win) * r_prog).astype(np.float32)

    def counterfactual_delta(self, state_opt: np.ndarray, state_base: np.ndarray) -> float:
        vals = self.predict_value(np.stack([state_opt, state_base], axis=0))
        return float(vals[0] - vals[1])

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            w1=self.w1.astype(np.float32), b1=self.b1.astype(np.float32),
            w2=self.w2.astype(np.float32), b2=self.b2.astype(np.float32),
            w3=self.w3.astype(np.float32), b3=self.b3.astype(np.float32),
            mean=self.mean.astype(np.float32), std=self.std.astype(np.float32),
            w_win=np.array([float(self.w_win)], dtype=np.float32),
            schema_sha256=np.array([self.schema_sha256]),
        )

    @classmethod
    def load(cls, path: str | Path) -> 'MacroValueMLP':
        d = np.load(Path(path), allow_pickle=False)
        sha = str(d['schema_sha256'][0])
        if sha != MACRO_SCHEMA_SHA256:
            raise ValueError(f'MacroValueMLP schema mismatch: {sha} != {MACRO_SCHEMA_SHA256}')
        return cls(
            w1=d['w1'].astype(np.float32), b1=d['b1'].astype(np.float32),
            w2=d['w2'].astype(np.float32), b2=d['b2'].astype(np.float32),
            w3=d['w3'].astype(np.float32), b3=d['b3'].astype(np.float32),
            mean=d['mean'].astype(np.float32), std=d['std'].astype(np.float32),
            w_win=float(d['w_win'][0]),
            schema_sha256=sha,
        )


_MACRO_CACHE: Dict[str, Any] = {}


def get_cached_macro_model(path: str) -> Any:
    if not path:
        return None
    if path not in _MACRO_CACHE:
        p = Path(path)
        if not p.is_absolute() and not p.exists():
            p = Path(__file__).resolve().parent / path
        if not p.exists():
            _MACRO_CACHE[path] = None
        elif p.suffix == '.npz':
            _MACRO_CACHE[path] = MacroValueMLP.load(p)
        else:
            _MACRO_CACHE[path] = MacroValueEnsemble.load(p)
    return _MACRO_CACHE[path]
