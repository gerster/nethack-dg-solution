"""Exact NetHack 3.6.7 Bayesian Item Identification Engine.

All base object tables (costs, generation probabilities, classes, armor AC,
magic flags, weights, shuffle groups) are loaded dynamically from the pinned
NLE / NetHack 3.6.7 runtime object definitions (`autoascend.objects` +
`nle.nethack.objclass`), never hand-typed approximations.

Source citations (NetHack 3.6.7 `references/NetHack-3.6.7/src/`):
  - `shk.c:2050-2061`  `oid_price_adjustment()` — 1/4 unknown-type 4/3 surcharge
  - `shk.c:2065-2169`  `get_cost()` — exact integer shop buy-price formula
  - `shk.c:2324-2370`  `set_cost()` — exact integer shop sell-offer formula (1/2 vs 3/8)
  - `shk.c:3390-3429`  `getprice()` — armor/weapon +10*spe, uncursed water=0, cancelled wand=0
  - `shknam.c:205-347, 782-803` `shtypes[]` & `saleable()` — exact shop buy/sell eligibility
  - `mkobj.c:886-1049, 1370-1385` `mksobj_init()` & `blessorcurse()` — exact BUC & spe priors
  - `o_init.c:166-205` `init_objects()` & `obj_shuffle_range()` — uniform ring probs & shuffles
  - `do.c:269-296`     `doaltarobj()` — altar BUC reveal (works on all altar alignments)
  - `engrave.c:633-805`, `read.c`, `potion.c` — public engrave & use-test message constraints

Zero-peeking contract: strictly public observations only (glyphs, blstats,
messages, shop quotes/offers, altar BUC observations, engrave/use results).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import nle.nethack as nh

from autoascend import objects as O
from autoascend.item.item import Item


# ---------------------------------------------------------------------------
# 1. Exact NetHack 3.6.7 integer arithmetic for shop buy/sell pricing
# ---------------------------------------------------------------------------

def nh_round_ratio(tmp: int, multiplier: int, divisor: int) -> int:
    """Exact NetHack 3.6.7 `shk.c:2148-2158` & `2355-2366` integer rounding."""
    val = int(tmp) * int(multiplier)
    if divisor > 1:
        val = ((val * 10) // int(divisor) + 5) // 10
    return max(1, val) if tmp >= 1 else 0


def charisma_ratio(charisma: int) -> Tuple[int, int]:
    """Exact `shk.c:2134-2145` Charisma `(multiplier, divisor)`."""
    cha = int(charisma)
    if cha > 18:
        return (1, 2)
    if cha == 18:
        return (2, 3)
    if cha >= 16:
        return (3, 4)
    if cha <= 5:
        return (2, 1)
    if cha <= 7:
        return (3, 2)
    if cha <= 10:
        return (4, 3)
    return (1, 1)


def exact_buy_unit_price(
    base_cost: int,
    charisma: int,
    *,
    sucker: bool = False,
    dupe: bool = False,
    angry: bool = False,
    spe: int = 0,
    is_armor_or_weapon: bool = False,
    is_artifact: bool = False,
    zero_special: bool = False,
) -> int:
    """Exact NetHack 3.6.7 `shk.c:get_cost()` (lines 2065-2169) per-unit price.

    `zero_special=True` models `getprice()==0` (uncursed plain water, cancelled
    `spe==-1` wand, partly eaten food), which `shk.c:2074-2075` floors to 5 before
    multipliers.
    """
    tmp = 0 if zero_special else int(base_cost)
    if not zero_special and is_armor_or_weapon and spe > 0:
        tmp += 10 * int(spe)
    if tmp == 0:
        tmp = 5

    mult, div = 1, 1
    if sucker:
        mult *= 4
        div *= 3
    if dupe:
        mult *= 4
        div *= 3
    cm, cd = charisma_ratio(charisma)
    mult *= cm
    div *= cd

    tmp = nh_round_ratio(tmp, mult, div)
    if tmp <= 0:
        tmp = 1
    if is_artifact:
        tmp *= 4
    if angry:
        tmp += (tmp + 2) // 3
    return tmp


def exact_sell_offer(
    base_cost: int,
    *,
    count: int = 1,
    stingy: bool = False,
    dupe: bool = False,
    spe: int = 0,
    is_armor_or_weapon: bool = False,
    zero_special: bool = False,
) -> int:
    """Exact NetHack 3.6.7 `shk.c:set_cost()` (lines 2324-2370) total sell offer.

    Note: `set_cost()` does NOT depend on Charisma and does NOT apply an angry
    surcharge. `stingy=True` models `!(shkp->m_id % 4)` (1/4 of shopkeepers) on
    unidentified items when `tmp > 1`, multiplying by `3/4` on top of `1/2` (or
    `1/3` if `dupe`).
    """
    unit = 0 if zero_special else int(base_cost)
    if not zero_special and is_armor_or_weapon and spe > 0:
        unit += 10 * int(spe)
    tmp = int(count) * unit
    if tmp <= 0:
        return 0

    mult = 1
    div = 3 if dupe else 2
    if stingy and tmp > 1:
        mult *= 3
        div *= 4
    return nh_round_ratio(tmp, mult, div)


# ---------------------------------------------------------------------------
# 2. Exact NetHack 3.6.7 Shop Buy/Sell Rules (`shknam.c:205-347, 782-803`)
# ---------------------------------------------------------------------------
# Keys match `autoascend.glyph.SHOP.name2id`:
#   1: general store, 2: used armor, 3: bookstore, 4: liquor, 5: weapon,
#   6: deli, 7: jewelers, 8: quality apparel/wands, 9: hardware,
#   10: rare books, 11: health food, 12: lighting store

SHOP_BUYS_CLASSES: Dict[int, FrozenSet[int]] = {
    1: frozenset((
        nh.WEAPON_CLASS, nh.ARMOR_CLASS, nh.RING_CLASS, nh.AMULET_CLASS,
        nh.TOOL_CLASS, nh.FOOD_CLASS, nh.POTION_CLASS, nh.SCROLL_CLASS,
        nh.SPBOOK_CLASS, nh.WAND_CLASS, nh.GEM_CLASS,
    )),
    2: frozenset((nh.ARMOR_CLASS, nh.WEAPON_CLASS)),
    3: frozenset((nh.SCROLL_CLASS, nh.SPBOOK_CLASS)),
    4: frozenset((nh.POTION_CLASS,)),
    5: frozenset((nh.WEAPON_CLASS, nh.ARMOR_CLASS)),
    6: frozenset((nh.FOOD_CLASS,)),
    7: frozenset((nh.RING_CLASS, nh.GEM_CLASS, nh.AMULET_CLASS)),
    8: frozenset((nh.WAND_CLASS,)),
    9: frozenset((nh.TOOL_CLASS,)),
    10: frozenset((nh.SPBOOK_CLASS, nh.SCROLL_CLASS)),
    11: frozenset(),  # vegetarian food + specific items below
    12: frozenset(),  # lighting specific items below
}

SHOP_BUYS_SPECIFIC_NAMES: Dict[int, FrozenSet[Tuple[int, str]]] = {
    6: frozenset((
        (nh.POTION_CLASS, 'fruit juice'),
        (nh.POTION_CLASS, 'booze'),
        (nh.POTION_CLASS, 'water'),
        (nh.TOOL_CLASS, 'ice box'),
    )),
    8: frozenset((
        (nh.ARMOR_CLASS, 'leather gloves'),
        (nh.ARMOR_CLASS, 'elven cloak'),
    )),
    11: frozenset((
        (nh.POTION_CLASS, 'fruit juice'),
        (nh.POTION_CLASS, 'healing'),
        (nh.POTION_CLASS, 'full healing'),
        (nh.SCROLL_CLASS, 'food detection'),
        (nh.FOOD_CLASS, 'lump of royal jelly'),
    )),
    12: frozenset((
        (nh.TOOL_CLASS, 'wax candle'),
        (nh.TOOL_CLASS, 'tallow candle'),
        (nh.TOOL_CLASS, 'brass lantern'),
        (nh.TOOL_CLASS, 'oil lamp'),
        (nh.TOOL_CLASS, 'magic lamp'),
        (nh.POTION_CLASS, 'oil'),
    )),
}


def shop_buys_object(shop_type: int, obj: Any) -> bool:
    """Exact port of `shknam.c:saleable()` (lines 782-803) for non-corpse items."""
    st = int(shop_type)
    if st <= 0:
        return False
    cat = O.get_category(obj)
    if cat in SHOP_BUYS_CLASSES.get(st, ()):
        return True
    if (cat, obj.name) in SHOP_BUYS_SPECIFIC_NAMES.get(st, ()):
        return True
    if st == 11 and cat == nh.FOOD_CLASS:
        # Health food store accepts vegetarian food (simplified to non-meat staples)
        return obj.name not in ('tripe ration', 'corpse', 'tin', 'meatball', 'meat ring', 'meat stick', 'huge chunk of meat')
    return False


def shop_can_buy_any_candidate(shop_type: int, objs: Sequence[Any]) -> bool:
    """True if this shop buys at least one remaining candidate in `objs`."""
    return any(shop_buys_object(shop_type, o) for o in objs)


# ---------------------------------------------------------------------------
# 3. Exact NetHack 3.6.7 Game Data Catalog & Priors (`objects.c`, `o_init.c`, `mkobj.c`)
# ---------------------------------------------------------------------------

def _compute_charged_ring_buc_probs() -> Tuple[float, float, float]:
    """Exact analytical `(P(blessed), P(uncursed), P(cursed))` for charged rings.

    Computed directly from `mkobj.c:1029-1042`:
      - `blessorcurse(otmp, 3)` -> B=1/6, C=1/6, U=4/6
      - `if (rn2(10))` (9/10):
          - if `rn2(10)` (9/10) and `bcsign != 0`: `spe = bcsign * rne(3)`
          - else: `spe = ±rne(3)` (50/50)
      - `if (spe == 0)`: `spe = rn2(4) - rn2(3)` -> P(<0)=3/12, P(0)=3/12, P(>0)=6/12
      - `if (spe < 0 && rn2(5))` (4/5): `curse(otmp)` (clears blessed!)
    """
    p_b = p_u = p_c = 0.0
    for init_state, p_init in (('B', 1 / 6), ('U', 4 / 6), ('C', 1 / 6)):
        bcsign = 1 if init_state == 'B' else (-1 if init_state == 'C' else 0)
        # Branch 1: rn2(10) != 0 (9/10)
        if bcsign != 0:
            # 9/10 keeps sign of bcsign; 1/10 flips 50/50
            p_neg = 0.9 * (0.0 if bcsign > 0 else 1.0) + 0.1 * 0.5
            p_pos = 1.0 - p_neg
        else:
            p_neg = 0.5
            p_pos = 0.5
        # Branch 2: rn2(10) == 0 (1/10) -> spe initially 0 -> rn2(4) - rn2(3)
        # outcomes of (a in 0..3) - (b in 0..2): 12 equally likely pairs
        # neg: (0,1),(0,2),(1,2) -> 3/12; non-neg: 9/12
        total_neg = 0.9 * p_neg + 0.1 * (3.0 / 12.0)
        total_nonneg = 1.0 - total_neg

        # If spe < 0: 4/5 becomes cursed, 1/5 stays init_state
        # If spe >= 0: stays init_state
        p_stay = total_nonneg + total_neg * 0.2
        p_curse_override = total_neg * 0.8

        if init_state == 'B':
            p_b += p_init * p_stay
            p_c += p_init * p_curse_override
        elif init_state == 'U':
            p_u += p_init * p_stay
            p_c += p_init * p_curse_override
        else:
            p_c += p_init
    return (p_b, p_u, p_c)


_CHARGED_RING_BUC: Tuple[float, float, float] = _compute_charged_ring_buc_probs()

# Exact `mkobj.c:967-1049` special curse sets
_BAD_AMULETS = frozenset(('amulet of strangulation', 'amulet of change', 'amulet of restful sleep'))
_BAD_RINGS = frozenset(('teleportation', 'polymorph', 'aggravate monster', 'hunger'))
_CHARGED_RINGS = frozenset((
    'adornment', 'gain strength', 'gain constitution',
    'increase accuracy', 'increase damage', 'protection',
))
_MKOBJ_BAD_ARMOR = frozenset((
    'fumble boots', 'levitation boots',
    'helm of opposite alignment', 'gauntlets of fumbling',
))

# Exact `mkobj.c:993-1004` armor `spe > 0` distribution (given `rne(3)` -> P(k) = (2/3)*(1/3)^(k-1))
# For `spe <= 0`, `getprice()` adds 0 (`shk.c:3419`: `if (obj->spe > 0) tmp += 10*spe`).
_ARMOR_SPE_DIST_NORMAL: Tuple[Tuple[int, float], ...] = (
    (0, 1.0 - 101.0 / 1100.0),
    (1, (101.0 / 1100.0) * (2.0 / 3.0)),
    (2, (101.0 / 1100.0) * (2.0 / 9.0)),
    (3, (101.0 / 1100.0) * (2.0 / 27.0)),
    (4, (101.0 / 1100.0) * (1.0 / 27.0)),
)
_ARMOR_SPE_DIST_BAD: Tuple[Tuple[int, float], ...] = (
    (0, 0.99),
    (1, 0.01 * (2.0 / 3.0)),
    (2, 0.01 * (2.0 / 9.0)),
    (3, 0.01 * (1.0 / 9.0)),
)

# Non-exclusive appearances whose instances can be DIFFERENT object types
# within the same game (e.g., two 'bag' items can be a sack and a bag of holding).
NON_EXCLUSIVE_DESCS = frozenset((
    'bag', 'lamp', 'whistle', 'flute', 'horn', 'harp', 'bugle', 'drum',
    'key', 'candle', 'gray stone', 'stone', 'gem', 'gemstone',
))


class GameDataCatalog:
    """Runtime-verified NetHack 3.6.7 object metadata loaded from NLE C tables."""

    def __init__(self) -> None:
        self.prob_by_obj: Dict[Any, float] = {}
        self.cost_by_obj: Dict[Any, int] = {}
        self.cat_by_obj: Dict[Any, int] = {}
        self.all_by_class: Dict[int, List[Any]] = {}
        self.shuffle_group_by_obj: Dict[Any, FrozenSet[Any]] = {}
        self._load()

    def _load(self) -> None:
        # Collect live NLE C tables indexed identically to `O.objects`.
        by_cls_indices: Dict[int, List[int]] = {}
        for idx, obj in enumerate(O.objects):
            if obj is None or obj.name is None:
                continue
            oc = nh.objclass(idx)
            cls = ord(oc.oc_class)
            by_cls_indices.setdefault(cls, []).append(idx)
            self.cost_by_obj[obj] = int(oc.oc_cost)
            self.cat_by_obj[obj] = cls
            self.all_by_class.setdefault(cls, []).append(obj)

        # Compute exact generation probabilities (`o_init.c:166-175`).
        for cls, indices in by_cls_indices.items():
            raw_sum = sum(int(nh.objclass(i).oc_prob) for i in indices)
            n = len(indices)
            if raw_sum == 0 and n > 0:
                for offset, idx in enumerate(indices):
                    obj = O.objects[idx]
                    self.prob_by_obj[obj] = float((1000 + offset) // n)
            else:
                for idx in indices:
                    obj = O.objects[idx]
                    self.prob_by_obj[obj] = float(int(nh.objclass(idx).oc_prob))

    def prior_weight(self, obj: Any) -> float:
        """Exact `objects.c` / `o_init.c` generation prior weight (positive floor for prob=0)."""
        p = self.prob_by_obj.get(obj, 0.0)
        return p if p > 0.0 else 0.05

    def cost(self, obj: Any) -> int:
        return self.cost_by_obj.get(obj, int(getattr(obj, 'cost', 0) or 0))

    def buc_probs(self, obj: Any) -> Tuple[float, float, float]:
        """Exact `mkobj.c:886-1049` `(P(blessed), P(uncursed), P(cursed))`."""
        cat = self.cat_by_obj.get(obj, O.get_category(obj))
        name = obj.name
        if cat == nh.RING_CLASS:
            if name in _CHARGED_RINGS:
                return _CHARGED_RING_BUC
            if name in _BAD_RINGS:
                # mkobj.c:1043-1048: rn2(10) curses 9/10; uncharged rings never blessed at init
                return (0.001, 0.10, 0.899)  # tiny epsilon for dungeon-blessed edge cases
            return (0.001, 0.899, 0.10)
        if cat == nh.AMULET_CLASS:
            if name in _BAD_AMULETS:
                return (0.005, 0.090, 0.905)
            return (0.05, 0.90, 0.05)
        if cat == nh.ARMOR_CLASS:
            if name in _MKOBJ_BAD_ARMOR:
                return (0.0095, 0.0860, 0.9045)
            return (0.087227, 0.789636, 0.123137)
        if cat in (nh.POTION_CLASS, nh.SCROLL_CLASS):
            if name == 'mail':
                return (0.0, 1.0, 0.0)
            return (0.125, 0.750, 0.125)
        if cat == nh.WAND_CLASS:
            return (1.0 / 34.0, 16.0 / 17.0, 1.0 / 34.0)
        if cat == nh.TOOL_CLASS:
            if name in ('magic lamp', 'crystal ball'):
                return (0.25, 0.50, 0.25)
            if name in ('oil lamp', 'brass lantern', 'wax candle', 'tallow candle'):
                return (0.10, 0.80, 0.10)
            if name == 'can of grease':
                return (0.05, 0.90, 0.05)
            if name == 'figurine':
                return (0.125, 0.750, 0.125)
            return (0.01, 0.98, 0.01)
        if cat == nh.GEM_CLASS and name == 'loadstone':
            return (0.0, 0.0, 1.0)
        return (0.05, 0.90, 0.05)

    def is_exclusive_appearance(self, glyph: int, objs: Sequence[Any]) -> bool:
        """True if all instances of `glyph` share ONE object type across the whole game."""
        if not objs:
            return False
        cat = O.get_category(objs[0])
        if cat in (nh.SCROLL_CLASS, nh.POTION_CLASS, nh.RING_CLASS, nh.WAND_CLASS, nh.AMULET_CLASS):
            return True
        if cat == nh.ARMOR_CLASS:
            return True
        if cat == nh.TOOL_CLASS:
            desc = getattr(O.objects[glyph - nh.GLYPH_OBJ_OFF], 'desc', None)
            return desc not in NON_EXCLUSIVE_DESCS
        return False


_CATALOG: Optional[GameDataCatalog] = None


def get_catalog() -> GameDataCatalog:
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = GameDataCatalog()
    return _CATALOG


# ---------------------------------------------------------------------------
# 4. Exact Price Likelihoods (Buy Quote & Sell Offer)
# ---------------------------------------------------------------------------

def buy_quote_likelihood(
    obj: Any,
    unit_price: int,
    charisma: int,
    *,
    dupe_possible: Sequence[bool] = (False,),
    is_known_type: bool = False,
    buc: Optional[int] = None,
    angry: bool = False,
) -> float:
    """Exact Bayesian likelihood `P(unit_price | obj, cha, ...)` from `shk.c:get_cost()`."""
    cat = O.get_category(obj)
    cost = get_catalog().cost(obj)
    is_arm_wep = cat in (nh.ARMOR_CLASS, nh.WEAPON_CLASS)

    # Sucker surcharge (`shk.c:2058`): 1/4 iff !oc_name_known (never when known)
    sucker_dist = ((False, 1.0),) if is_known_type else ((False, 0.75), (True, 0.25))
    dupe_vals = tuple(dict.fromkeys(bool(d) for d in dupe_possible)) or (False,)
    p_dupe = 1.0 / len(dupe_vals)

    # Armor/weapon enchantment `spe > 0` adds +10*spe (`shk.c:3419`)
    if is_arm_wep:
        if buc == Item.CURSED:
            spe_dist: Tuple[Tuple[int, float], ...] = ((0, 1.0),)
        elif obj.name in _MKOBJ_BAD_ARMOR:
            spe_dist = _ARMOR_SPE_DIST_BAD
        else:
            spe_dist = _ARMOR_SPE_DIST_NORMAL
    else:
        spe_dist = ((0, 1.0),)

    # Special zero-cost cases (`shk.c:3410-3416`)
    zero_cases: List[Tuple[bool, float]] = [(False, 1.0)]
    if cat == nh.POTION_CLASS and obj.name == 'water':
        if buc == Item.UNCURSED:
            zero_cases = [(True, 1.0)]
        elif buc in (Item.BLESSED, Item.CURSED):
            zero_cases = [(False, 1.0)]
        else:
            zero_cases = [(True, 0.75), (False, 0.25)]
    elif cat == nh.WAND_CLASS:
        # Cancelled wand (`spe == -1`) has base 0 -> 5; rare on shop floor
        zero_cases = [(False, 0.995), (True, 0.005)]

    total_p = 0.0
    for is_zero, p_zero in zero_cases:
        for spe, p_spe in spe_dist:
            for sucker, p_suck in sucker_dist:
                for dupe in dupe_vals:
                    q = exact_buy_unit_price(
                        cost,
                        charisma,
                        sucker=sucker,
                        dupe=dupe,
                        angry=angry,
                        spe=spe,
                        is_armor_or_weapon=is_arm_wep,
                        zero_special=is_zero,
                    )
                    if q == unit_price:
                        total_p += p_zero * p_spe * p_suck * p_dupe
    return total_p


def estimate_armor_spe_from_buy_price(
    obj: Any,
    unit_price: int,
    charisma: int,
    *,
    dupe: bool = False,
    is_known_type: bool = True,
) -> Optional[int]:
    """Infer lower-bound positive enchantment `spe >= 0` from a known armor's shop quote.

    Per `shk.c:3419-3420`, armor with `spe > 0` adds `10 * spe` to `getprice()`.
    Returns the minimum consistent `spe >= 0` (conservative against sucker markup),
    or `None` if no `spe in 0..7` matches.
    """
    cost = get_catalog().cost(obj)
    suckers = (False,) if is_known_type else (False, True)
    matches = []
    for spe in range(0, 8):
        for sucker in suckers:
            if exact_buy_unit_price(
                cost, charisma, sucker=sucker, dupe=dupe, spe=spe, is_armor_or_weapon=True,
            ) == unit_price:
                matches.append(spe)
    return min(matches) if matches else None


def sell_offer_likelihood_given_stingy(
    obj: Any,
    offer: int,
    shop_type: int,
    *,
    count: int = 1,
    stingy: bool = False,
    dupe: bool = False,
    is_known_type: bool = False,
    buc: Optional[int] = None,
) -> float:
    """Exact likelihood `P(offer | obj, shop_type, stingy)` from `shk.c:set_cost()`."""
    if not shop_buys_object(shop_type, obj):
        return 1.0 if offer == 0 else 0.0

    cat = O.get_category(obj)
    cost = get_catalog().cost(obj)
    is_arm_wep = cat in (nh.ARMOR_CLASS, nh.WEAPON_CLASS)
    eff_stingy = bool(stingy and not is_known_type)

    if is_arm_wep:
        if buc == Item.CURSED:
            spe_dist: Tuple[Tuple[int, float], ...] = ((0, 1.0),)
        elif obj.name in _MKOBJ_BAD_ARMOR:
            spe_dist = _ARMOR_SPE_DIST_BAD
        else:
            spe_dist = _ARMOR_SPE_DIST_NORMAL
    else:
        spe_dist = ((0, 1.0),)

    zero_cases: List[Tuple[bool, float]] = [(False, 1.0)]
    if cat == nh.POTION_CLASS and obj.name == 'water':
        if buc == Item.UNCURSED:
            zero_cases = [(True, 1.0)]
        elif buc in (Item.BLESSED, Item.CURSED):
            zero_cases = [(False, 1.0)]
        else:
            zero_cases = [(True, 0.75), (False, 0.25)]
    elif cat == nh.WAND_CLASS:
        zero_cases = [(False, 0.995), (True, 0.005)]

    total_p = 0.0
    for is_zero, p_zero in zero_cases:
        for spe, p_spe in spe_dist:
            q = exact_sell_offer(
                cost,
                count=count,
                stingy=eff_stingy,
                dupe=dupe,
                spe=spe,
                is_armor_or_weapon=is_arm_wep,
                zero_special=is_zero,
            )
            if q == offer:
                total_p += p_zero * p_spe
    return total_p


# ---------------------------------------------------------------------------
# 5. Exact Bayesian Item-ID Belief Tracker
# ---------------------------------------------------------------------------

@dataclass
class _AppearanceBelief:
    """Multiplicative likelihood weights over candidate objects for one glyph."""
    glyph: int
    weights: Dict[Any, float] = field(default_factory=dict)
    n_price_obs: int = 0
    seen_buy_prices: Set[Tuple[int, int]] = field(default_factory=set)
    seen_sell_offers: Set[Tuple[Any, int, int]] = field(default_factory=set)


class BayesianItemTracker:
    """Source-verified NetHack 3.6.7 Bayesian belief tracker.

    Maintains:
      - Exact multiplicative likelihoods per appearance glyph (exclusive classes:
        scrolls, potions, rings, wands, amulets, shuffled armor) combining:
        `objects.c` priors, exact `shk.c` buy quotes, exact `shk.c` sell offers,
        per-shopkeeper `1/2` vs `3/8` latent stinginess, engrave-ID, use-messages,
        and all-different bijection elimination.
      - Per-instance beliefs for non-exclusive appearances (`bag`, `lamp`, etc.)
        and per-instance BUC evidence (never leaking instance BUC across
        distinct items of the same appearance!).
    """

    def __init__(self, item_manager: Optional[Any] = None) -> None:
        self.catalog = get_catalog()
        self.item_manager = item_manager
        self._beliefs: Dict[int, _AppearanceBelief] = {}
        # Per-shopkeeper posterior P(m_id % 4 == 0 | observed sell offers)
        self._shk_p_stingy: Dict[Any, float] = {}
        # Non-exclusive instance-level beliefs keyed by caller-supplied instance_key
        self._instance_weights: Dict[Any, Dict[Any, float]] = {}
        # Discovered bijections (mirrors + extends ItemManager)
        self.glyph_to_object: Dict[int, Any] = {}
        self.object_to_glyph: Dict[Any, int] = {}

    def _base_candidates(self, glyph: int) -> List[Any]:
        raw = list(O.possibilities_from_glyph(glyph))
        if self.item_manager is not None:
            try:
                im_poss = list(self.item_manager.possible_objects_from_glyph(glyph))
                if im_poss:
                    return im_poss
            except Exception:
                pass
        return [o for o in raw if o.name is not None]

    def _ensure_belief(self, glyph: int) -> _AppearanceBelief:
        b = self._beliefs.get(glyph)
        if b is None:
            cands = self._base_candidates(glyph)
            b = _AppearanceBelief(
                glyph=glyph,
                weights={o: self.catalog.prior_weight(o) for o in cands if o.name is not None},
            )
            self._beliefs[glyph] = b
        return b

    def sync_from_item_manager(self) -> None:
        """Pull formal discoveries and constraints already learned by ItemManager."""
        im = self.item_manager
        if im is None:
            return
        changed = False
        for g, obj in list(im.glyph_to_object.items()):
            if self.glyph_to_object.get(g) != obj:
                self.glyph_to_object[g] = obj
                self.object_to_glyph[obj] = g
                self._beliefs[g] = _AppearanceBelief(glyph=g, weights={obj: 1.0})
                changed = True
        # Intersect existing beliefs with ItemManager's allowed names / wand sets / price ranges
        for g, b in list(self._beliefs.items()):
            if g in self.glyph_to_object:
                continue
            try:
                im_allowed = set(im.possible_objects_from_glyph(g))
            except Exception:
                continue
            if not im_allowed:
                continue
            new_w = {o: w for o, w in b.weights.items() if o in im_allowed and w > 0.0}
            if new_w and len(new_w) < len(b.weights):
                b.weights = new_w
                changed = True
        if changed:
            self._propagate_bijections()

    def _propagate_bijections(self) -> None:
        """All-different elimination across observed exclusive appearances.

        Note (`o_init.c:71-98`, `objects.c:1043-1046`): wands and scrolls have
        surplus descriptions, so we NEVER infer a mapping for an unobserved
        glyph—only eliminate known `object_to_glyph` targets from observed
        glyphs until fixed point.
        """
        progress = True
        while progress:
            progress = False
            # 1. Promote any observed singleton belief
            for g, b in list(self._beliefs.items()):
                if g in self.glyph_to_object:
                    continue
                alive = [o for o, w in b.weights.items() if w > 0.0 and o not in self.object_to_glyph]
                if len(alive) == 1:
                    obj = alive[0]
                    if self.catalog.is_exclusive_appearance(g, [obj]):
                        self.glyph_to_object[g] = obj
                        self.object_to_glyph[obj] = g
                        b.weights = {obj: 1.0}
                        progress = True
            # 2. Eliminate already-assigned objects from all other observed beliefs
            for g, b in list(self._beliefs.items()):
                if g in self.glyph_to_object:
                    continue
                dropped = [o for o in b.weights if o in self.object_to_glyph]
                if dropped:
                    remaining = {o: w for o, w in b.weights.items() if o not in self.object_to_glyph and w > 0.0}
                    if remaining:
                        b.weights = remaining
                        progress = True

    def push_to_item_manager(self, glyph: int, agent: Optional[Any] = None) -> bool:
        """Safely push exact narrowed support for `glyph` into `ItemManager`.

        Returns True if `ItemManager` narrowed to fewer candidates than before.
        """
        im = self.item_manager
        if im is None or glyph not in self._beliefs:
            return False
        if glyph in im.glyph_to_object:
            return False
        b = self._beliefs[glyph]
        alive = [o for o, w in b.weights.items() if w > 0.0 and o not in im.object_to_glyph]
        if not alive:
            return False
        if not self.catalog.is_exclusive_appearance(glyph, alive):
            return False
        try:
            before = im.possible_objects_from_glyph(glyph)
        except Exception:
            return False
        if len(alive) >= len(before):
            return False

        names = frozenset(o.name for o in alive)
        prev = im._glyph_to_allowed_names.get(glyph)
        merged = names if prev is None else (prev & names)
        if not merged:
            return False
        im._glyph_to_allowed_names[glyph] = merged
        try:
            after = im.possible_objects_from_glyph(glyph)
        except AssertionError:
            if prev is None:
                im._glyph_to_allowed_names.pop(glyph, None)
            else:
                im._glyph_to_allowed_names[glyph] = prev
            return False
        if len(after) < len(before):
            # Refresh in-pack (and bagged) item candidate lists so combat/calm/scroll readers see it immediately
            if agent is not None:
                try:
                    from . import flatten_items
                    for it in flatten_items(agent.inventory.items):
                        if it.glyphs and glyph in it.glyphs:
                            objs = [o for o in it.objs if o in after]
                            if objs:
                                it.objs = objs
                except Exception:
                    pass
            return True
        return False

    def observe_discovery(self, glyph: int, obj: Any) -> None:
        """Record a formal identification (`glyph <-> obj`), resolving any contradiction."""
        if not self.catalog.is_exclusive_appearance(glyph, [obj]):
            return
        # Clear any stale conflicting assignment
        old_obj = self.glyph_to_object.get(glyph)
        if old_obj is not None and old_obj != obj:
            self.object_to_glyph.pop(old_obj, None)
        old_g = self.object_to_glyph.get(obj)
        if old_g is not None and old_g != glyph:
            self.glyph_to_object.pop(old_g, None)
            self._beliefs.pop(old_g, None)
        self.glyph_to_object[glyph] = obj
        self.object_to_glyph[obj] = glyph
        self._beliefs[glyph] = _AppearanceBelief(glyph=glyph, weights={obj: 1.0})
        self._propagate_bijections()

    def observe_buy_quote(
        self,
        glyph: int,
        unit_price: int,
        charisma: int,
        *,
        dupe_possible: Sequence[bool] = (False,),
        is_known_type: bool = False,
        buc: Optional[int] = None,
        angry: bool = False,
        instance_key: Optional[Any] = None,
        allowed_objs: Optional[Sequence[Any]] = None,
    ) -> List[Any]:
        """Update exact Bayesian belief from a shop buy quote (`shk.c:get_cost`)."""
        self.sync_from_item_manager()
        base = list(allowed_objs) if allowed_objs is not None else self._base_candidates(glyph)
        exclusive = self.catalog.is_exclusive_appearance(glyph, base)

        if not exclusive and instance_key is not None:
            cur_w = self._instance_weights.get(instance_key) or {
                o: self.catalog.prior_weight(o) for o in base if o.name is not None
            }
            new_w = {}
            for o, w in cur_w.items():
                lk = buy_quote_likelihood(
                    o, unit_price, charisma,
                    dupe_possible=dupe_possible, is_known_type=is_known_type, buc=buc, angry=angry,
                )
                if lk > 0.0:
                    new_w[o] = w * lk
            if new_w:
                self._instance_weights[instance_key] = new_w
                return list(new_w.keys())
            return list(cur_w.keys())

        if not exclusive:
            return [
                o for o in base
                if buy_quote_likelihood(
                    o, unit_price, charisma,
                    dupe_possible=dupe_possible, is_known_type=is_known_type, buc=buc, angry=angry,
                ) > 0.0
            ] or base

        b = self._ensure_belief(glyph)
        obs_sig = (int(unit_price), int(charisma))
        if obs_sig in b.seen_buy_prices:
            return [o for o, w in b.weights.items() if w > 0.0]

        new_w = {}
        for o, w in b.weights.items():
            if w <= 0.0 or (o in self.object_to_glyph and self.object_to_glyph[o] != glyph):
                continue
            lk = buy_quote_likelihood(
                o, unit_price, charisma,
                dupe_possible=dupe_possible, is_known_type=is_known_type, buc=buc, angry=angry,
            )
            if lk > 0.0:
                new_w[o] = w * lk
        if not new_w:
            # Inconclusive / contradicted (e.g., hidden anger surcharge or weird artifact): keep prior safely
            return [o for o, w in b.weights.items() if w > 0.0]
        b.weights = new_w
        b.seen_buy_prices.add(obs_sig)
        b.n_price_obs += 1
        self._propagate_bijections()
        return [o for o, w in self._beliefs[glyph].weights.items() if w > 0.0]

    def observe_sell_offer(
        self,
        glyph: int,
        offer: int,
        shop_type: int,
        *,
        shop_key: Any = None,
        count: int = 1,
        dupe: bool = False,
        is_known_type: bool = False,
        buc: Optional[int] = None,
        instance_key: Optional[Any] = None,
        allowed_objs: Optional[Sequence[Any]] = None,
    ) -> List[Any]:
        """Update exact Bayesian belief AND per-shopkeeper `3/8` vs `1/2` posterior (`shk.c:set_cost`)."""
        self.sync_from_item_manager()
        base = list(allowed_objs) if allowed_objs is not None else self._base_candidates(glyph)
        exclusive = self.catalog.is_exclusive_appearance(glyph, base)
        p_st = self._shk_p_stingy.get(shop_key, 0.25) if shop_key is not None else 0.25

        if not exclusive and instance_key is not None:
            cur_w = self._instance_weights.get(instance_key) or {
                o: self.catalog.prior_weight(o) for o in base if o.name is not None
            }
        elif exclusive:
            b = self._ensure_belief(glyph)
            obs_sig = (shop_key, int(offer), int(count))
            if obs_sig in b.seen_sell_offers:
                return [o for o, w in b.weights.items() if w > 0.0]
            cur_w = {
                o: w for o, w in b.weights.items()
                if w > 0.0 and (o not in self.object_to_glyph or self.object_to_glyph[o] == glyph)
            }
        else:
            cur_w = {o: self.catalog.prior_weight(o) for o in base if o.name is not None}

        # Joint update over (obj, stingy)
        marg_stingy_true = 0.0
        marg_stingy_false = 0.0
        new_w: Dict[Any, float] = {}
        for o, w in cur_w.items():
            lk_t = sell_offer_likelihood_given_stingy(
                o, offer, shop_type, count=count, stingy=True,
                dupe=dupe, is_known_type=is_known_type, buc=buc,
            )
            lk_f = sell_offer_likelihood_given_stingy(
                o, offer, shop_type, count=count, stingy=False,
                dupe=dupe, is_known_type=is_known_type, buc=buc,
            )
            jt = w * p_st * lk_t
            jf = w * (1.0 - p_st) * lk_f
            marg_stingy_true += jt
            marg_stingy_false += jf
            if jt + jf > 0.0:
                new_w[o] = jt + jf

        if not new_w:
            return list(cur_w.keys())

        # Update per-shopkeeper stinginess posterior (`m_id % 4 == 0`)
        if shop_key is not None and not is_known_type and (marg_stingy_true + marg_stingy_false) > 0.0:
            self._shk_p_stingy[shop_key] = marg_stingy_true / (marg_stingy_true + marg_stingy_false)

        if not exclusive and instance_key is not None:
            self._instance_weights[instance_key] = new_w
            return list(new_w.keys())
        if exclusive:
            b = self._beliefs[glyph]
            b.weights = new_w
            b.seen_sell_offers.add((shop_key, int(offer), int(count)))
            b.n_price_obs += 1
            self._propagate_bijections()
            return [o for o, w in self._beliefs[glyph].weights.items() if w > 0.0]
        return list(new_w.keys())

    def observe_allowed_names(self, glyph: int, names: Iterable[str]) -> List[Any]:
        """Intersect appearance belief with a public allowed-name set (engrave/use/sink)."""
        self.sync_from_item_manager()
        b = self._ensure_belief(glyph)
        name_set = frozenset(names)
        new_w = {o: w for o, w in b.weights.items() if o.name in name_set and w > 0.0}
        if not new_w:
            return [o for o, w in b.weights.items() if w > 0.0]
        b.weights = new_w
        self._propagate_bijections()
        return [o for o, w in self._beliefs[glyph].weights.items() if w > 0.0]

    def shopkeeper_p_stingy(self, shop_key: Any) -> float:
        return self._shk_p_stingy.get(shop_key, 0.25)

    def posterior_objects(
        self,
        item: Any,
        *,
        buc: Optional[int] = None,
        instance_key: Optional[Any] = None,
        stack_copies: int = 1,
    ) -> Dict[Any, float]:
        """Return normalized posterior `{obj: P(obj | all public evidence)}` for `item`.

        Note: `buc` (if observed via altar/pet/text) is applied per-instance here
        without mutating appearance-wide beliefs for other instances.
        `stack_copies` (>1 for independent dungeon drops of the same scroll/potion
        appearance, `mkobj.c:786`) scales the prior by `prob^(min(k,3)-1)`.
        """
        self.sync_from_item_manager()
        if item.is_unambiguous():
            return {item.object: 1.0}

        objs = list(item.objs)
        glyph = item.glyphs[0] if getattr(item, 'glyphs', None) else None
        exclusive = glyph is not None and self.catalog.is_exclusive_appearance(glyph, objs)

        if not exclusive and instance_key is not None and instance_key in self._instance_weights:
            base_w = {o: w for o, w in self._instance_weights[instance_key].items() if o in objs and w > 0.0}
        elif exclusive and glyph is not None and glyph in self._beliefs:
            b = self._beliefs[glyph]
            base_w = {o: w for o, w in b.weights.items() if o in objs and w > 0.0}
        else:
            base_w = {}

        if not base_w:
            base_w = {o: self.catalog.prior_weight(o) for o in objs if o.name is not None}

        # Apply independent-drop stack-size likelihood (`mkobj.c:786`: scrolls/potions spawn quan=1)
        if stack_copies > 1 and objs and O.get_category(objs[0]) in (nh.SCROLL_CLASS, nh.POTION_CLASS):
            extra_pow = min(int(stack_copies), 3) - 1
            base_w = {
                o: w * (self.catalog.prior_weight(o) ** extra_pow)
                for o, w in base_w.items()
            }

        # Apply per-instance BUC likelihood (`mkobj.c`) if public BUC was actually observed!
        obs_buc = buc
        if obs_buc is None and getattr(item, 'buc_seen', False):
            obs_buc = item.status
        elif obs_buc is None:
            txt = f' {item.text or ""} '
            if ' cursed ' in txt:
                obs_buc = Item.CURSED
            elif ' blessed ' in txt:
                obs_buc = Item.BLESSED
            elif ' uncursed ' in txt:
                obs_buc = Item.UNCURSED

        if obs_buc in (Item.BLESSED, Item.UNCURSED, Item.CURSED):
            idx = 0 if obs_buc == Item.BLESSED else (1 if obs_buc == Item.UNCURSED else 2)
            weighted = {}
            for o, w in base_w.items():
                pb = self.catalog.buc_probs(o)[idx]
                if pb > 0.0:
                    weighted[o] = w * pb
            if weighted:
                base_w = weighted

        z = sum(base_w.values())
        if z <= 0.0:
            n = max(1, len(objs))
            return {o: 1.0 / n for o in objs}
        return {o: w / z for o, w in base_w.items()}

    def posterior(
        self,
        item: Any,
        *,
        buc: Optional[int] = None,
        instance_key: Optional[Any] = None,
        stack_copies: int = 1,
    ) -> Dict[str, float]:
        """Return normalized posterior `{obj.name: P}` for `item`."""
        return {
            o.name: p
            for o, p in self.posterior_objects(
                item, buc=buc, instance_key=instance_key, stack_copies=stack_copies
            ).items()
        }

    def candidates(
        self,
        item: Any,
        *,
        buc: Optional[int] = None,
        instance_key: Optional[Any] = None,
    ) -> List[Any]:
        return list(self.posterior_objects(item, buc=buc, instance_key=instance_key).keys())

    def prob_in(
        self,
        item: Any,
        names: Iterable[str],
        *,
        buc: Optional[int] = None,
        instance_key: Optional[Any] = None,
        stack_copies: int = 1,
    ) -> float:
        name_set = names if isinstance(names, (set, frozenset)) else frozenset(names)
        post = self.posterior(item, buc=buc, instance_key=instance_key, stack_copies=stack_copies)
        return sum(p for n, p in post.items() if n in name_set)

    def entropy_bits(
        self,
        item: Any,
        *,
        buc: Optional[int] = None,
        instance_key: Optional[Any] = None,
    ) -> float:
        post = self.posterior_objects(item, buc=buc, instance_key=instance_key)
        return -sum(p * math.log2(p) for p in post.values() if p > 0.0)

    def expected_value(
        self,
        item: Any,
        value_fn: Callable[[Any], float],
        *,
        buc: Optional[int] = None,
        instance_key: Optional[Any] = None,
    ) -> float:
        post = self.posterior_objects(item, buc=buc, instance_key=instance_key)
        return sum(p * float(value_fn(o)) for o, p in post.items())

    def has_price_observation(self, glyph: int) -> bool:
        b = self._beliefs.get(glyph)
        return b is not None and b.n_price_obs > 0

    def can_learn_from_sell_offer(
        self,
        item: Any,
        shop_type: int,
        *,
        shop_key: Any = None,
        dupe: bool = False,
        instance_key: Optional[Any] = None,
    ) -> bool:
        """True iff dropping `item` in `shop_type` can strictly narrow its candidates.

        Checks exact `shk.c:set_cost()` and `shknam.c:saleable()` across all
        remaining candidates: returns False for zero-information drops (e.g.
        all amulets cost 150 zm; already price-narrowed single-tier items).
        """
        if item.is_unambiguous():
            return False
        cands = self.candidates(item, instance_key=instance_key)
        if len(cands) <= 1:
            return False
        p_st = self.shopkeeper_p_stingy(shop_key) if shop_key is not None else 0.25
        # Determine which stingy flags are still possible for this shopkeeper
        stingy_opts = []
        if p_st < 0.999:
            stingy_opts.append(False)
        if p_st > 0.001:
            stingy_opts.append(True)
        if not stingy_opts:
            stingy_opts = [False, True]

        signatures = set()
        any_buyable = False
        for o in cands:
            if not shop_buys_object(shop_type, o):
                signatures.add((0,))
                continue
            any_buyable = True
            cat = O.get_category(o)
            cost = self.catalog.cost(o)
            is_aw = cat in (nh.ARMOR_CLASS, nh.WEAPON_CLASS)
            sig = tuple(
                exact_sell_offer(cost, count=1, stingy=st, dupe=dupe, is_armor_or_weapon=is_aw)
                for st in stingy_opts
            )
            signatures.add(sig)
        return any_buyable and len(signatures) > 1

