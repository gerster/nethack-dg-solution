"""Clean Strangler-Fig Bayesian Item-ID, Shop, Altar & Pack Economy Engine.

Unifies:
  1. Exact NetHack 3.6.7 Bayesian Item-ID (`autoascend/item/bayesian_id.py`)
  2. Explicit State-Conditioned Lawful Dwarven Valkyrie Target Kit & Marginal-EV
     Acquisition Strategy (`TargetKitStrategy` / `HeroEconomyState`)
  3. Strangler-Fig Execution Controller (`ItemEconomyController`) behind a
     single default-off config switch: `jf_config.ITEM_ECONOMY_MODE`.

Modes (`jf_config.ITEM_ECONOMY_MODE`):
  - ''                : disabled (exact `ec57ab2` baseline untouched)
  - 'parity'          : routed through this module with exact legacy behavior (0-diff)
  - 'price_id'        : exact `shk.c` buy/sell Bayesian ID + 0-turn all-class adjacent
                        far-look sweep + safe in-shop pre-Soko sell-price-ID +
                        price-safe scroll-read unlock + Bayesian VoI IDMENU ranking
  - 'shop_buy'        : 'price_id' + state-conditioned Target Kit shop buying
                        (identify, enchant/remove-curse, magic lamp, 500zm wands,
                        AC armor upgrades, key potions/wands/tools with food reserve)
  - 'altar_buc'       : per-instance altar BUC-testing on any reachable altar
                        (including FIND_SOKOBAN transit) + lightweight magic armor
                        collection + cursed-gear unlock
  - 'pack_deploy'     : Bayesian QUAFF_TEST conservation (protect healing/speed/
                        gain-level & skip hazard price tiers) + calm/Sokoban
                        4:4..4:1 pack deployment & bag-unpacking
  - 'price_id_altar'  : 'price_id' + 'altar_buc'
  - 'price_id_deploy' : 'price_id' + 'pack_deploy'
  - 'shop_altar'      : 'shop_buy' + 'altar_buc'
  - 'soko_only'       : 0.00% Pre-Sokoban diff; inside Sokoban 4:4..4:1 unlocks
                        calm_items, Bayesian VoI IDMENU, known good ring/amulet
                        equipping, price-safe (<=80zm) scroll reads, bag unpacking
  - 'zero_churn'      : stage-gated Zero-Churn full economy (v1)
  - 'v2'              : refined Zero-Churn Economy Engine (with doorstep shop return)
  - 'v3'              : Zero-Preemption-Churn Economy Engine: ZERO new preemptions
                        in global_strategy, ZERO cadence shifts, piggybacks 0-turn
                        D1-D3 passive farlook ONLY on existing legacy quotes,
                        unlocks full Bayesian Price-ID / VoI IDMENU / in-shop
                        Target Kit buying (pick-axe safe inside shop) / corridor &
                        Sokoban safe <=80zm scrolls / known ring & amulet equip /
                        pack_deploy / per-instance altar BUC on existing hooks only
  - 'v4'              : Pure-Signal Zero-Churn Economy Engine (distilled from
                        102-seed non-blind causal hook attribution): 100.00%
                        bit-identical D1-D3 grind (drops 50/50 quaff_blocked &
                        altar_buc churn); keeps all >63%-win-share post-grind &
                        Sokoban levers (deferred price-ID flush, sell-price-ID,
                        in-shop Target Kit buying, scroll_stack3 + <=80zm safe
                        scrolls, Bayesian VoI IDMENU, Sokoban calm_items, known
                        ring/amulet equipping, weight-guarded bag unpacking)
  - 'soko_pure'       : 0.000% Pre-Sokoban diff: passively records D1-D8 shop
                        buy quotes into private tracker (zero ItemManager writes,
                        zero farlook/cadence shifts before Sokoban); flushes &
                        deploys calm_items, fixed VoI IDMENU, known ring/amulet
                        equip, <=80zm safe scrolls, bag unpack, and calm wand
                        engrave-ID ONLY inside Sokoban 4:4..4:1
  - 'soko_stack3'     : Ultra-high-parity mode (~75% bit-identical, 100% identical
                        D1-D3): soko_pure + ONLY post-grind scroll_stack>=3
                        (89.5% win share) & fixed VoI IDMENU (71.4%) — zero
                        farlook, zero sell_test, zero shop_buy, zero flush churn
  - 'v5'              : Zero-Cadence-Churn Full Economy: soko_pure + zero-farlook
                        private-tracker Pre-Soko scroll_stack2 (>=2 copies before
                        identify known), sell-price-ID, fixed VoI IDMENU, and
                        zero-farlook Tier-S in-shop buying (both D1-D3 & post-grind)
  - 'v6'              : Laser-Pure Zero-Cadence-Churn Economy (distilled from
                        v4+v5 213-seed non-blind attribution): 100.00% bit-identical
                        D1-D3 grind, zero farlook cadence shifts, zero eager
                        flush_deferred D4-D7 noise; keeps ONLY >66%-win-share
                        levers: scroll_stack>=3 (89.5%), post-grind sell-price-ID
                        (73.1%), fixed VoI IDMENU (71.4%), post-grind in-shop
                        Tier-S buying, and Sokoban 4:4..4:1 calm_items / bag unpack
  - 'baseline'        : Clean, un-gated Turn-1-to-Endgame NetHack 3.6.7 Item-ID,
                        Shop, Altar & Pack Economy Baseline (zero RNG-dodging
                        deferral): always-on exact shk.c/objects.c Bayesian belief
                        tracker, pick-axe bag-stashing + doorstep shop access,
                        walk-in shop sell-ID + shelf sweep + Target Kit buying
                        (no mundane D1-D3 junk armor), exact objects.c potion
                        safety (allows 100zm heals, protects 200zm polymorph/FH &
                        250zm acid & 50zm sickness), smart altar BUC-testing +
                        lightweight magic armor collection, scroll_stack>=3 +
                        <=80zm safe reads, fixed VoI IDMENU, calm Sokoban 4:4..4:1
                        deployment + 4:1 wand engrave-ID
  - 'full'            : all 4 economic levers active from Turn 1 (ungated)

Zero-peeking contract: strictly public observations only (glyphs, blstats,
messages, shop quotes/offers, altar BUC observations, engrave/use results).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import nle.nethack as nh
import numpy as np

from . import jf_config
from . import objects as O
from . import utils
from .character import Character
from .glyph import G, Hunger
from .item import Item, flatten_items
from .item.bayesian_id import (
    BayesianItemTracker,
    estimate_armor_spe_from_buy_price,
    get_catalog,
    shop_buys_object,
)
from .level import Level


VALID_MODES: FrozenSet[str] = frozenset((
    'parity',
    'price_id',
    'shop_buy',
    'altar_buc',
    'pack_deploy',
    'price_id_altar',
    'price_id_deploy',
    'shop_altar',
    'soko_only',
    'soko_pure',
    'soko_stack3',
    'zero_churn',
    'v2',
    'v3',
    'v4',
    'v5',
    'v6',
    'baseline',
    'full',
))


def current_mode(mode: Optional[str] = None) -> str:
    resolved = str(
        mode if mode is not None else getattr(jf_config, 'ITEM_ECONOMY_MODE', '') or ''
    ).strip().lower()
    if resolved and resolved not in VALID_MODES:
        raise ValueError(
            f'Unknown ITEM_ECONOMY_MODE={resolved!r}; expected one of {sorted(VALID_MODES)}'
        )
    return resolved


def is_in_sokoban(agent: Any = None) -> bool:
    if agent is None:
        return False
    try:
        return agent.current_level().dungeon_number == Level.SOKOBAN
    except Exception:
        return False


def is_post_grind(agent: Any = None) -> bool:
    """True once out of D1-D3 BE_ON_FIRST_LEVEL grind (FIND_SOKOBAN, SOLVE_SOKOBAN, Mines, Dive)."""
    if agent is None:
        return True
    if is_in_sokoban(agent):
        return True
    gl = getattr(agent, 'global_logic', None)
    if gl is None:
        return True
    from .global_logic import Milestone
    return gl.milestone != Milestone.BE_ON_FIRST_LEVEL


def passive_buy_quote_enabled(*, mode: Optional[str] = None) -> bool:
    """True when exact `shk.c` buy quotes should be recorded into `BayesianItemTracker`."""
    m = current_mode(mode)
    return m in (
        'price_id', 'shop_buy', 'price_id_altar', 'price_id_deploy',
        'shop_altar', 'soko_pure', 'soko_stack3', 'zero_churn',
        'v2', 'v3', 'v4', 'v5', 'v6', 'baseline', 'full',
    )


def top_level_dig_check_enabled(*, mode: Optional[str] = None) -> bool:
    """True when `agent._carries_digging_tool()` uses exact NetHack 3.6.7 `invent.c:1236` top-level check."""
    return current_mode(mode) == 'baseline'


def walk_in_shop_sell_id_enabled(*, mode: Optional[str] = None) -> bool:
    """True when the controller may walk into mapped shops to sell-price-ID & shop (stashing pick-axe)."""
    return current_mode(mode) == 'baseline'


def farlook_sweep_enabled(agent: Any = None, *, mode: Optional[str] = None) -> bool:
    """True when active 0-turn all-class adjacent shop far-look sweep owns `inspect_shop_prices`."""
    m = current_mode(mode)
    if m in ('soko_pure', 'soko_stack3', 'v5', 'v6'):
        return False  # zero extra farlook() calls -> zero Strategy.every(N) cadence shifts!
    return price_id_enabled(agent, mode=m)


def passive_farlook_enabled(agent: Any = None, *, mode: Optional[str] = None) -> bool:
    """True when 0-turn pure-passive D1-D3 far-look records into tracker without mutating ItemManager."""
    return current_mode(mode) == 'v2' and not is_post_grind(agent)


def passive_farlook_standalone(*, mode: Optional[str] = None) -> bool:
    """Only `v2` triggers standalone `yield True` for passive far-look; `v3`/`v4`/`v5`/`v6` never do."""
    return current_mode(mode) == 'v2'


def eager_flush_enabled(agent: Any = None, *, mode: Optional[str] = None) -> bool:
    """True when passive tracker beliefs should mutate `ItemManager` directly.

    Under `soko_pure`, `soko_stack3`, `v5`, and `v6`, `ItemManager` is NEVER mutated before entering Sokoban
    (eliminating noisy D4-D7 `flush_deferred` trajectory churn); hooks consult
    `self.tracker` directly and flush into `ItemManager` cleanly upon entering 4:4.
    """
    m = current_mode(mode)
    if m in ('soko_pure', 'soko_stack3', 'v5', 'v6'):
        return is_in_sokoban(agent)
    return price_id_enabled(agent, mode=m)


def sell_price_id_enabled(agent: Any = None, *, mode: Optional[str] = None) -> bool:
    """True when pre-Soko in-shop sell-price-ID hook should run."""
    m = current_mode(mode)
    if m in ('soko_only', 'soko_pure', 'soko_stack3'):
        return False
    return price_id_enabled(agent, mode=m)


def price_id_enabled(agent: Any = None, *, mode: Optional[str] = None) -> bool:
    m = current_mode(mode)
    if m == 'soko_pure':
        return is_in_sokoban(agent)
    if m in ('soko_stack3', 'zero_churn', 'v2', 'v3', 'v4', 'v5', 'v6'):
        return is_post_grind(agent)
    return m in ('price_id', 'shop_buy', 'price_id_altar', 'price_id_deploy', 'shop_altar', 'baseline', 'full')


def global_read_scrolls_enabled(agent: Any = None, *, mode: Optional[str] = None) -> bool:
    """True if `global_strategy` should also preempt for `read_unknown_scrolls` outside `dive.diving`."""
    m = current_mode(mode)
    if m in ('soko_pure', 'soko_stack3', 'v3', 'v4', 'v5', 'v6'):
        return False  # zero global_strategy preemption churn!
    return price_id_enabled(agent, mode=m)


def global_altar_hook_enabled(*, mode: Optional[str] = None) -> bool:
    """True if `global_strategy` should add an extra `identify_items_on_altar` preempt."""
    m = current_mode(mode)
    if m in ('soko_pure', 'soko_stack3', 'v3', 'v4', 'v5', 'v6'):
        return False
    return altar_buc_enabled(mode=m)


def idmenu_voi_enabled(agent: Any = None, *, mode: Optional[str] = None) -> bool:
    m = current_mode(mode)
    if m in ('soko_only', 'soko_pure'):
        return is_in_sokoban(agent)
    if m in ('soko_stack3', 'zero_churn', 'v2', 'v3', 'v4', 'v5', 'v6'):
        return is_post_grind(agent)
    return m in ('price_id', 'shop_buy', 'price_id_altar', 'price_id_deploy', 'shop_altar', 'baseline', 'full')


def shop_buy_enabled(agent: Any = None, *, mode: Optional[str] = None) -> bool:
    m = current_mode(mode)
    if m in ('soko_pure', 'soko_stack3'):
        return False
    if m in ('zero_churn', 'v3', 'v4', 'v6'):
        return is_post_grind(agent)
    if m == 'v5':
        # Zero outside detours: ONLY when ALREADY standing inside shop_interior (D1-D3 & post-grind)
        if agent is None:
            return True
        try:
            lv = agent.current_level()
            bl = agent.blstats
            return bool(lv.shop_interior[bl.y, bl.x])
        except Exception:
            return False
    if m == 'v2':
        if is_post_grind(agent):
            return True
        # On D1-D3: ONLY when ALREADY standing inside shop_interior (0 outside detours!)
        if agent is None:
            return True
        try:
            lv = agent.current_level()
            bl = agent.blstats
            return bool(lv.shop_interior[bl.y, bl.x])
        except Exception:
            return False
    return m in ('shop_buy', 'shop_altar', 'baseline', 'full')


def altar_buc_enabled(agent: Any = None, *, mode: Optional[str] = None) -> bool:
    m = current_mode(mode)
    if m in ('soko_pure', 'soko_stack3', 'v4', 'v5', 'v6'):
        return False  # dropped after 102-seed attribution showed 12G/12L (50.0%) noise
    if m in ('zero_churn', 'v2', 'v3'):
        return is_post_grind(agent)
    return m in ('altar_buc', 'price_id_altar', 'shop_altar', 'baseline', 'full')


def pack_deploy_enabled(agent: Any = None, *, mode: Optional[str] = None) -> bool:
    m = current_mode(mode)
    if m in ('soko_only', 'soko_pure', 'soko_stack3'):
        return is_in_sokoban(agent)
    if m in ('v4', 'v5', 'v6'):
        return is_post_grind(agent)  # 0% D1-D3 diff; full Sokoban calm_items & bag unpack post-grind!
    return m in ('pack_deploy', 'price_id_deploy', 'zero_churn', 'v2', 'v3', 'baseline', 'full')


def quaff_guard_enabled(agent: Any = None, *, mode: Optional[str] = None) -> bool:
    """True when Bayesian QUAFF_TEST guard filters blind potion trials."""
    m = current_mode(mode)
    if m in ('soko_pure', 'soko_stack3', 'v4', 'v5', 'v6'):
        return False  # dropped after 102-seed attribution showed 8G/8L (50.0%) first-trigger churn
    return pack_deploy_enabled(agent, mode=m)


def soko_equip_enabled(agent: Any = None, *, mode: Optional[str] = None) -> bool:
    """Known good amulet/ring equipping & price-safe scroll reads inside `calm_items`."""
    m = current_mode(mode)
    if m in ('soko_only', 'soko_pure', 'soko_stack3'):
        return is_in_sokoban(agent)
    if m in ('zero_churn', 'v2', 'v3', 'v4', 'v5', 'v6'):
        return is_post_grind(agent)
    if m == 'baseline':
        return True
    if m in ('pack_deploy', 'price_id_deploy', 'full'):
        return is_in_sokoban(agent)
    return False


def use_fast_cadence(*, mode: Optional[str] = None) -> bool:
    """Only ungated legacy experimental modes shift `global_strategy` polling cadences."""
    return current_mode(mode) in (
        'price_id', 'shop_buy', 'price_id_altar', 'price_id_deploy', 'shop_altar', 'full',
    )


# ---------------------------------------------------------------------------
# 1. Explicit Lawful Dwarven Valkyrie Target Kit & Marginal-EV Strategy
# ---------------------------------------------------------------------------

# Tier C: Hazardous / trap items never to buy or blind-equip.
HAZARD_ARMOR: FrozenSet[str] = frozenset((
    'fumble boots', 'levitation boots', 'gauntlets of fumbling',
    'helm of opposite alignment', 'dunce cap', 'cornuthaum',
))
HAZARD_AMULETS: FrozenSet[str] = frozenset((
    'amulet of strangulation', 'amulet of restful sleep', 'amulet of change',
))
HAZARD_RINGS: FrozenSet[str] = frozenset((
    'hunger', 'aggravate monster', 'polymorph', 'teleportation',
))
HAZARD_SCROLLS: FrozenSet[str] = frozenset((
    'destroy armor', 'amnesia', 'punishment', 'fire', 'create monster', 'stinking cloud',
))
HAZARD_POTIONS: FrozenSet[str] = frozenset((
    'paralysis', 'sleeping', 'sickness', 'acid', 'polymorph', 'blindness',
    'hallucination', 'confusion', 'booze', 'oil',
))

# Safe scroll price tiers (objects.c exact: 20, 50, 60, 80 — zero destroy armor / amnesia / punishment!)
SAFE_SCROLL_NAMES: FrozenSet[str] = frozenset((
    'identify', 'light', 'enchant weapon', 'blank paper',
    'enchant armor', 'remove curse', 'mail',
))

# Good magic armor appearances worth collecting (lightweight, high-EV once BUC/ID'd)
COLLECTIBLE_MAGIC_ARMOR_SLOTS: FrozenSet[int] = frozenset((
    O.ARM_BOOTS, O.ARM_GLOVES, O.ARM_CLOAK, O.ARM_HELM,
))


@dataclass
class HeroEconomyState:
    """Public-only snapshot of hero kit & economic state for marginal-EV scoring."""
    stage: str                          # 'pre_soko', 'soko', 'post_soko'
    depth: int
    xl: int
    ac: int
    gold: int
    charisma: int
    carried_nutrition: int
    weight_used: int
    weight_cap: int
    free_slots: int
    has_excalibur: bool
    has_fast: bool
    has_poison_res: bool
    has_fire_res: bool
    has_reflection: bool
    has_magic_res: bool
    has_telepathy: bool
    has_unicorn_horn: bool
    has_bag_of_holding: bool
    has_blindfold_or_towel: bool
    has_slow_digestion: bool
    has_free_action: bool
    worn_ac_by_slot: Dict[int, int]     # AutoAscend convention: more negative = better (e.g. -6 mithril)
    worn_hard_helm: bool
    cursed_worn_slots: Set[int]         # armor slots currently locked by a cursed worn piece
    cursed_weapon: bool
    cursed_accessory: bool
    has_two_handed_weapon: bool
    owned_counts: Dict[Tuple[int, str], int]
    unknown_pack_count: int
    max_unknown_voi_estimate: float = 0.0
    worn_armor_over_enchant_limit: bool = False
    wielded_weapon_modifier: Optional[int] = None
    has_lamp: bool = False
    in_mines: bool = False

    @property
    def any_cursed_worn(self) -> bool:
        return bool(self.cursed_worn_slots) or self.cursed_weapon or self.cursed_accessory

    @property
    def suit_locked_by_cursed_cloak(self) -> bool:
        return O.ARM_CLOAK in self.cursed_worn_slots

    def food_gold_reserve(self, *, for_identify: bool = False) -> int:
        """Dynamic zorkmid reserve preserved for emergency shop food."""
        if self.carried_nutrition >= 1200:
            return 0
        if self.carried_nutrition >= 800:
            return 30 if for_identify else 50
        return 60 if for_identify else 80

    def spendable_gold(self, *, for_identify: bool = False) -> int:
        return max(0, self.gold - self.food_gold_reserve(for_identify=for_identify))

    def can_carry(self, unit_weight: int) -> bool:
        return self.free_slots >= 2 and (self.weight_used + max(0, int(unit_weight))) <= self.weight_cap


def build_hero_economy_state(agent: Any) -> HeroEconomyState:
    """Build a 100% public `HeroEconomyState` from `agent`."""
    bl = agent.blstats
    inv = agent.inventory
    lv = agent.current_level()
    gl = getattr(agent, 'global_logic', None)
    from .global_logic import Milestone
    ms = getattr(gl, 'milestone', Milestone.BE_ON_FIRST_LEVEL) if gl is not None else Milestone.BE_ON_FIRST_LEVEL
    if lv.dungeon_number == Level.SOKOBAN:
        stage = 'soko'
    elif ms > Milestone.SOLVE_SOKOBAN or getattr(agent, '_soko_prize_logged', False):
        stage = 'post_soko'
    else:
        stage = 'pre_soko'

    all_items = list(flatten_items(inv.items))
    top_items = list(inv.items)

    owned_counts: Dict[Tuple[int, str], int] = {}
    has_excal = False
    has_unihorn = False
    has_boh = False
    has_blind = False
    has_lamp = False
    has_refl = False
    has_mr = False
    has_sd = False
    has_fa = False
    has_pr_gear = False
    has_fr_gear = False
    has_esp_gear = False
    unknown_pack_n = 0

    for it in all_items:
        if it.shop_status != Item.NOT_SHOP:
            continue
        txt = it.text or ''
        if 'Excalibur' in txt:
            has_excal = True
        if not it.is_unambiguous():
            if (it.category == nh.TOOL_CLASS and it.status != Item.CURSED
                    and 'cursed' not in txt.replace('uncursed', '')
                    and it.objs and {o.name for o in it.objs}.issubset({'oil lamp', 'magic lamp', 'brass lantern'})):
                has_lamp = True
            if it.category in (nh.SCROLL_CLASS, nh.POTION_CLASS, nh.RING_CLASS,
                               nh.WAND_CLASS, nh.AMULET_CLASS, nh.TOOL_CLASS, nh.ARMOR_CLASS):
                unknown_pack_n += 1
            continue
        nm = it.object.name
        k = (it.category, nm)
        owned_counts[k] = owned_counts.get(k, 0) + max(1, int(it.count or 1))
        non_cursed = it.status != Item.CURSED and 'cursed' not in txt.replace('uncursed', '')
        if it.category == nh.TOOL_CLASS:
            if nm == 'unicorn horn' and non_cursed:
                has_unihorn = True
            elif nm == 'bag of holding' and non_cursed:
                has_boh = True
            elif nm in ('blindfold', 'towel') and non_cursed:
                has_blind = True
            elif nm in ('oil lamp', 'brass lantern', 'magic lamp') and non_cursed:
                has_lamp = True
        elif it.category == nh.AMULET_CLASS and it.equipped:
            if nm == 'amulet of reflection':
                has_refl = True
            elif nm == 'amulet versus poison':
                has_pr_gear = True
            elif nm == 'amulet of ESP':
                has_esp_gear = True
        elif it.category == nh.RING_CLASS and it.equipped:
            if nm == 'slow digestion':
                has_sd = True
            elif nm == 'free action':
                has_fa = True
            elif nm == 'poison resistance':
                has_pr_gear = True
            elif nm == 'fire resistance':
                has_fr_gear = True
        elif it.category == nh.ARMOR_CLASS and it.equipped:
            if nm in ('silver dragon scale mail', 'silver dragon scales', 'shield of reflection'):
                has_refl = True
            elif nm in ('gray dragon scale mail', 'gray dragon scales', 'cloak of magic resistance'):
                has_mr = True
            elif nm == 'helm of telepathy':
                has_esp_gear = True

    worn_ac_by_slot: Dict[int, int] = {}
    cursed_worn_slots: Set[int] = set()
    worn_hard_helm = False
    over_enchant = False
    for it in top_items:
        if it.is_armor() and it.equipped:
            slot = int(it.objs[0].sub)
            ac = it.get_ac() if it.is_unambiguous() else max(it.ac_for_object(o) for o in it.objs)
            worn_ac_by_slot[slot] = ac
            txt = it.text or ''
            if it.status == Item.CURSED or 'cursed' in txt.replace('uncursed', ''):
                cursed_worn_slots.add(slot)
            if slot == O.ARM_HELM and all(
                o.sub == O.ARM_HELM and O.IRON <= getattr(o, 'metal', 0) <= O.MITHRIL for o in it.objs
            ):
                worn_hard_helm = True
            lim = 5 if 'elven' in txt else 3
            if it.modifier is not None and it.modifier > lim:
                over_enchant = True

    main = inv.items.main_hand
    cursed_wep = bool(main is not None and (
        main.status == Item.CURSED or 'cursed' in (main.text or '').replace('uncursed', '')
    ))
    two_handed = bool(main is not None and getattr(main.objs[0], 'bi', False))
    cursed_acc = any(
        it.equipped and it.category in (nh.RING_CLASS, nh.AMULET_CLASS)
        and (it.status == Item.CURSED or 'cursed' in (it.text or '').replace('uncursed', ''))
        for it in top_items
    )

    prop = agent.character.prop
    _known_intr_fn = getattr(agent.character, 'known_passive_intrinsics', None)
    known_intr = _known_intr_fn() if callable(_known_intr_fn) else set()
    has_fast = bool(
        getattr(agent, '_fast_intrinsic', False)
        or 'intrinsic speed (Fast)' in known_intr
        or getattr(prop, 'fast', False)
        or bl.experience_level >= 7  # Valkyries gain intrinsic speed at XL 7 (role.c)
    )
    has_poison_res = bool('poison resistance' in known_intr or getattr(prop, 'poison_resistance', False) or has_pr_gear)
    has_fire_res = bool('fire resistance' in known_intr or getattr(prop, 'fire_resistance', False) or has_fr_gear)
    has_telepathy = bool(
        getattr(agent.character, 'telepathy', False)
        or getattr(prop, 'telepathy', False)
        or has_esp_gear
    )

    weight_cap = inv._shop_gear_weight_cap() if hasattr(inv, '_shop_gear_weight_cap') else 600
    wep_mod = main.modifier if (main is not None and main.is_weapon()) else None

    return HeroEconomyState(
        stage=stage,
        depth=int(bl.depth),
        xl=int(bl.experience_level),
        ac=int(bl.armor_class),
        gold=int(bl.gold),
        charisma=int(bl.charisma),
        carried_nutrition=int(inv.carried_nutrition()),
        weight_used=int(inv.items.total_weight),
        weight_cap=int(weight_cap),
        free_slots=int(inv.items.free_slots()),
        has_excalibur=has_excal,
        has_fast=has_fast,
        has_poison_res=has_poison_res,
        has_fire_res=has_fire_res,
        has_reflection=has_refl,
        has_magic_res=has_mr,
        has_telepathy=has_telepathy,
        has_unicorn_horn=has_unihorn,
        has_bag_of_holding=has_boh,
        has_blindfold_or_towel=has_blind,
        has_slow_digestion=has_sd,
        has_free_action=has_fa,
        worn_ac_by_slot=worn_ac_by_slot,
        worn_hard_helm=worn_hard_helm,
        cursed_worn_slots=cursed_worn_slots,
        cursed_weapon=cursed_wep,
        cursed_accessory=cursed_acc,
        has_two_handed_weapon=two_handed,
        owned_counts=owned_counts,
        unknown_pack_count=unknown_pack_n,
        worn_armor_over_enchant_limit=over_enchant,
        wielded_weapon_modifier=wep_mod,
        has_lamp=has_lamp,
        in_mines=(lv.dungeon_number == Level.GNOMISH_MINES),
    )


class TargetKitStrategy:
    """Explicit Lawful Dwarven Valkyrie Target Kit & State-Conditioned EV Model.

    Values are calibrated in **zorkmid-equivalent marginal utility** (`EV_zm`)
    so buying decisions compare `E[marginal_ev(item | state)]` directly against
    the shopkeeper's exact quoted `unit_price` (with ROI threshold & food reserve).

    Explicit Priority Hierarchy (Valkyrie, Pre-Soko → Sokoban → Mines' End / Castle):
      - **Tier S (EV 400–1200):** Wishing / magic lamp / GDSM / SDSM / cloak of MR /
        amulet of reflection (if missing) / amulet of life saving / speed boots /
        gauntlets of power / bag of holding (if missing) / wand of death.
      - **Tier A (EV 140–380):** Major AC armor upgrades (mithril-coat, cloak of
        protection/displacement, hard iron helm, empty-slot gloves/boots/cloak),
        scroll of identify (scaled by pack unknowns), scroll of enchant armor,
        scroll of remove curse (HUGE spike when wearing cursed gear!), scroll of
        enchant weapon (scaled by Excalibur), full/extra healing & gain level
        potions, unicorn horn (1st), slow digestion / free action / poison-res
        rings, digging / sleep / cold / fire / lightning wands, scare monster.
      - **Tier B (EV 50–135):** Plain healing / speed / gain ability potions,
        magic mapping / teleportation / charging / genocide scrolls, protection /
        +damage / regeneration / warning rings, striking / magic missile /
        teleportation wands, oilskin sack, magic marker, blindfold/towel (1st).
      - **Tier C (EV <= 0):** Cursed/trap armor (`HAZARD_ARMOR`), bad amulets,
        bad rings, hazard scrolls, hazard potions, redundant duplicates.
    """

    @staticmethod
    def slot_can_accept_armor(slot: int, state: HeroEconomyState) -> bool:
        if slot in state.cursed_worn_slots:
            return False
        if slot == O.ARM_SHIELD and state.has_two_handed_weapon:
            return False
        if slot == O.ARM_GLOVES and state.cursed_weapon:
            return False
        if slot in (O.ARM_SUIT, O.ARM_SHIRT) and (
            O.ARM_CLOAK in state.cursed_worn_slots or (state.cursed_weapon and state.has_two_handed_weapon)
        ):
            return False
        if slot == O.ARM_SHIRT and O.ARM_SUIT in state.cursed_worn_slots:
            return False
        return True

    @classmethod
    def marginal_ev(
        cls,
        obj: Any,
        state: HeroEconomyState,
        *,
        spe: int = 0,
        buc: Optional[int] = None,
        for_buying: bool = False,
    ) -> float:
        """Compute state-conditioned marginal utility (in zorkmid-equivalents) of `obj`."""
        if obj is None or obj.name is None:
            return 0.0
        if buc == Item.CURSED:
            # Cursed items have negative value unless it's a scroll of identify or artifact/wish
            if not (O.get_category(obj) == nh.SCROLL_CLASS and obj.name == 'identify'):
                return -50.0 if for_buying else 0.0

        cat = O.get_category(obj)
        nm = obj.name
        owned = state.owned_counts.get((cat, nm), 0)

        # ---- ARMOR ----
        if cat == nh.ARMOR_CLASS:
            if nm in HAZARD_ARMOR:
                return -200.0
            slot = int(obj.sub)
            # In AutoAscend, obj.ac is negative (mithril = -6, leather = -2); more negative = better.
            cand_ac = int(obj.ac) - max(0, int(spe))
            cur_ac = state.worn_ac_by_slot.get(slot, 0)
            ac_gain = cur_ac - cand_ac  # positive = strictly better AC

            # Special intrinsic/extrinsic armor bonuses
            bonus = 0.0
            if nm == 'gray dragon scale mail' and not state.has_magic_res:
                bonus += 700.0
            elif nm == 'silver dragon scale mail' and not state.has_reflection:
                bonus += 700.0
            elif nm == 'cloak of magic resistance' and not state.has_magic_res:
                bonus += 600.0
            elif nm == 'shield of reflection' and not state.has_reflection and not state.has_two_handed_weapon:
                bonus += 450.0
            elif nm == 'speed boots':
                bonus += 320.0 if not state.has_fast else 180.0
            elif nm == 'gauntlets of power':
                bonus += 340.0
            elif nm == 'gauntlets of dexterity':
                bonus += 180.0
            elif nm == 'cloak of protection':
                bonus += 140.0  # MC3 + AC3
            elif nm == 'cloak of displacement':
                bonus += 150.0
            elif nm == 'oilskin cloak':
                bonus += 80.0   # MC3 + grab immunity
            elif nm == 'elven cloak':
                bonus += 65.0   # stealth + MC3
            elif nm == 'helm of brilliance':
                bonus += 150.0
            elif nm == 'helm of telepathy' and not state.has_telepathy:
                bonus += 220.0
            elif nm in ('jumping boots', 'water walking boots', 'elven boots', 'kicking boots'):
                bonus += 60.0
            elif slot == O.ARM_HELM and not state.worn_hard_helm and O.IRON <= getattr(obj, 'metal', 0) <= O.MITHRIL:
                bonus += 70.0  # falling-rock protection!

            # Marginal value per point of AC improvement scales strongly when AC is still poor!
            per_ac = 105.0 if state.ac >= 2 else (85.0 if state.ac >= -2 else 65.0)
            ac_val = max(0, ac_gain) * per_ac if ac_gain > 0 else 0.0

            # Weight penalty for ultra-heavy suits (plate mail=450, splint=400 vs mithril=150)
            wt = int(getattr(obj, 'wt', 0) or 0)
            if slot == O.ARM_SUIT and wt >= 350 and ac_gain < 3:
                ac_val *= 0.6

            total = ac_val + bonus
            if total <= 0.0:
                return 0.0
            if not cls.slot_can_accept_armor(slot, state):
                # Still worth holding for post-remove-curse if it's a huge upgrade (mithril/MR/etc.), not buying cheap junk
                return total * (0.15 if for_buying else 0.45)
            if for_buying and getattr(obj, 'mgc', 0) == 0 and bonus < 50.0 and nm not in (
                'dwarvish mithril-coat', 'elven mithril-coat',
            ):
                # Never blow shop gold on mundane non-magic +0 armor (Mines dwarves drop free mithril/helm/boots!)
                if slot == O.ARM_SUIT and spe <= 0:
                    return 0.0
                if buc is None and ac_gain <= 2 and spe <= 0:
                    return total * 0.25
            elif for_buying and buc is None and getattr(obj, 'mgc', 0) == 0 and ac_gain <= 1 and bonus < 50.0:
                return total * 0.45
            return total

        # ---- SCROLLS ----
        if cat == nh.SCROLL_CLASS:
            if nm in HAZARD_SCROLLS:
                return -120.0 if for_buying else 0.0
            if nm == 'identify':
                # Dynamic value: huge when carrying unidentified items, diminishing once >3 stocked
                if state.unknown_pack_count <= 0:
                    return 60.0 if owned < 2 else 25.0
                scale = min(4, state.unknown_pack_count) / 2.0
                base = 170.0 + 40.0 * scale
                return base if owned < 3 else base * 0.5
            if nm == 'enchant armor':
                if state.worn_armor_over_enchant_limit:
                    return 90.0
                return 260.0 if state.ac >= -2 else 210.0
            if nm == 'remove curse':
                if state.any_cursed_worn:
                    # Massive spike when cursed cloak locks ARM_SUIT or cursed gear worn!
                    return 380.0 if state.suit_locked_by_cursed_cloak else 290.0
                return 160.0 if owned == 0 else (95.0 if owned == 1 else 30.0)
            if nm == 'enchant weapon':
                if state.wielded_weapon_modifier is not None and state.wielded_weapon_modifier >= 5:
                    return 40.0
                return 230.0 if state.has_excalibur else 145.0
            if nm == 'scare monster':
                return 190.0 if owned < 2 else 60.0
            if nm == 'charging':
                return 220.0 if owned < 2 else 80.0
            if nm == 'genocide':
                return 280.0 if owned < 2 else 120.0
            if nm == 'teleportation':
                return 135.0 if owned < 2 else 45.0
            if nm == 'magic mapping':
                return 120.0 if owned < 2 else 40.0
            if nm == 'earth':
                return 110.0 if (state.stage != 'post_soko' and owned < 2) else 25.0
            return 10.0

        # ---- POTIONS ----
        if cat == nh.POTION_CLASS:
            if nm in HAZARD_POTIONS:
                return -100.0 if for_buying else 0.0
            if nm == 'full healing':
                return 340.0
            if nm == 'extra healing':
                return 240.0 if owned < 4 else 160.0
            if nm == 'gain level':
                return 320.0
            if nm == 'healing':
                return 135.0 if owned < 3 else 75.0
            if nm == 'speed':
                return 175.0 if not state.has_fast else 95.0
            if nm == 'gain ability':
                return 185.0
            if nm == 'restore ability':
                return 75.0 if owned < 1 else 20.0
            if nm == 'see invisible':
                return 70.0 if owned < 1 else 15.0
            if nm == 'levitation':
                return 90.0 if (state.stage == 'post_soko' and owned < 2) else 25.0
            if nm == 'water' and buc == Item.BLESSED:
                return 180.0
            return 5.0

        # ---- WANDS ----
        if cat == nh.WAND_CLASS:
            if nm == 'wishing':
                return 1200.0
            if nm == 'death':
                return 550.0
            if nm == 'digging':
                return 280.0 if owned < 2 else 110.0
            if nm == 'sleep':
                return 250.0 if owned < 2 else 120.0
            if nm in ('cold', 'fire', 'lightning'):
                # Valkyrie is cold-resistant -> cold wand is bounce-proof!
                base = 240.0 if nm == 'cold' else 220.0
                return base if owned < 2 else 110.0
            if nm == 'teleportation':
                return 230.0 if owned < 2 else 90.0
            if nm == 'speed monster':
                return 220.0 if (not state.has_fast and owned < 1) else 25.0
            if nm in ('magic missile', 'striking'):
                return 175.0 if owned < 2 else 75.0
            if nm == 'polymorph':
                return 150.0 if owned < 1 else 45.0
            if nm == 'cancellation':
                return 110.0 if owned < 1 else 30.0
            return 10.0

        # ---- RINGS ----
        if cat == nh.RING_CLASS:
            if nm in HAZARD_RINGS:
                return -150.0 if for_buying else 0.0
            if nm == 'slow digestion':
                return 340.0 if not state.has_slow_digestion and owned == 0 else 20.0
            if nm == 'free action':
                return 330.0 if not state.has_free_action and owned == 0 else 20.0
            if nm == 'poison resistance':
                return 260.0 if not state.has_poison_res and owned == 0 else 20.0
            if nm == 'regeneration':
                return 230.0 if owned == 0 else 20.0
            if nm == 'protection':
                return 210.0 + max(0, spe) * 70.0
            if nm == 'increase damage':
                return 185.0 + max(0, spe) * 40.0
            if nm == 'fire resistance':
                return 190.0 if not state.has_fire_res and owned == 0 else 20.0
            if nm == 'levitation':
                return 210.0 if owned == 0 else 20.0
            if nm in ('gain strength', 'gain constitution', 'increase accuracy'):
                return 140.0 + max(0, spe) * 35.0
            if nm in ('warning', 'see invisible', 'shock resistance', 'conflict', 'teleport control'):
                return 135.0 if owned == 0 else 15.0
            if nm == 'searching':
                return 80.0 if owned == 0 else 10.0
            return 10.0

        # ---- AMULETS ----
        if cat == nh.AMULET_CLASS:
            if nm in HAZARD_AMULETS:
                return -250.0 if for_buying else 0.0
            if nm == 'amulet of reflection':
                return 650.0 if not state.has_reflection else 80.0
            if nm == 'amulet of life saving':
                return 600.0
            if nm == 'amulet of ESP':
                return 260.0 if not state.has_telepathy and owned == 0 else 40.0
            if nm == 'amulet versus poison':
                return 240.0 if not state.has_poison_res and owned == 0 else 30.0
            if nm == 'amulet of magical breathing':
                return 120.0 if owned == 0 else 20.0
            return 15.0

        # ---- TOOLS ----
        if cat == nh.TOOL_CLASS:
            if nm == 'magic lamp':
                return 850.0
            if nm == 'unicorn horn':
                return 340.0 if not state.has_unicorn_horn else 40.0
            if nm == 'bag of holding':
                return 420.0 if not state.has_bag_of_holding else 40.0
            if nm == 'magic marker':
                return 260.0 if owned < 2 else 100.0
            if nm in ('blindfold', 'towel'):
                return 180.0 if not state.has_blindfold_or_towel else 15.0
            if nm == 'oilskin sack':
                return 130.0 if (not state.has_bag_of_holding and owned == 0) else 20.0
            if nm == 'skeleton key' or nm == 'lock pick':
                return 0.0 if for_buying else (40.0 if owned == 0 else 5.0)
            if (jf_config.MINETOWN_EARLY_PROG_V1
                    and (jf_config.MINES_ROUTE_MODE != 'main_plus_rescue' or state.in_mines)
                    and not state.has_lamp):
                if nm == 'brass lantern':
                    return 95.0
                if nm == 'oil lamp':
                    return 65.0
            return 5.0

        return 0.0

    @classmethod
    def expected_buy_ev(
        cls,
        item: Any,
        unit_price: int,
        state: HeroEconomyState,
        tracker: BayesianItemTracker,
        *,
        instance_key: Optional[Any] = None,
    ) -> Tuple[float, float, str]:
        """Return `(expected_ev, net_margin, reason)` for buying 1 unit of shop `item`.

        Uses exact Bayesian posterior over `item` (including inferred armor `spe`
        from the shop quote!). Enforces strict positive EV margin over `unit_price`.
        """
        if unit_price <= 0:
            return (0.0, -999.0, 'invalid_price')
        # Note: Item.unit_weight() returns 100000 sentinel for unchecked containers (bags/boxes);
        # use real NetHack object weight (`max(o.wt)`) so shop bags of holding aren't rejected!
        real_wt = max((int(getattr(o, 'wt', 0) or 0) for o in item.objs), default=0) if item.is_possible_container() else item.unit_weight(with_content=False)
        if not state.can_carry(real_wt):
            return (0.0, -999.0, 'overweight_or_slots')
        if item.status == Item.CURSED or 'cursed' in (item.text or '').replace('uncursed', ''):
            if not (item.is_unambiguous() and item.category == nh.SCROLL_CLASS and item.object.name == 'identify'):
                return (0.0, -999.0, 'cursed')
        if item.category == nh.WAND_CLASS and (':0)' in (item.text or '') or ':-1)' in (item.text or '')):
            return (0.0, -999.0, 'empty_wand')

        post = tracker.posterior_objects(item, instance_key=instance_key)
        # Never blindly buy an item with high hazard probability (>15%)
        p_hazard = sum(
            p for o, p in post.items()
            if (O.get_category(o) == nh.ARMOR_CLASS and o.name in HAZARD_ARMOR)
            or (O.get_category(o) == nh.AMULET_CLASS and o.name in HAZARD_AMULETS)
            or (O.get_category(o) == nh.RING_CLASS and o.name in HAZARD_RINGS)
            or (O.get_category(o) == nh.SCROLL_CLASS and o.name in HAZARD_SCROLLS)
            or (O.get_category(o) == nh.POTION_CLASS and o.name in HAZARD_POTIONS)
        )
        if p_hazard > 0.15:
            return (0.0, -999.0, f'hazard_p={p_hazard:.2f}')

        # Special identify reserve rule
        is_certain_id = (
            len(post) == 1
            and next(iter(post)).name == 'identify'
            and item.category == nh.SCROLL_CLASS
        )
        budget = state.spendable_gold(for_identify=is_certain_id)
        if unit_price > budget:
            return (0.0, -999.0, 'over_budget')

        obs_buc = item.status if getattr(item, 'buc_seen', False) else None
        ev = 0.0
        top_o = None
        top_p = -1.0
        for o, p in post.items():
            if p > top_p:
                top_p, top_o = p, o
            spe = 0
            if O.get_category(o) == nh.ARMOR_CLASS:
                if item.modifier is not None:
                    spe = int(item.modifier)
                elif item.is_unambiguous():
                    est = estimate_armor_spe_from_buy_price(o, unit_price, state.charisma, is_known_type=True)
                    if est is not None:
                        spe = est
            ev += p * cls.marginal_ev(o, state, spe=spe, buc=obs_buc, for_buying=True)

        # Require clean positive ROI (`ev >= max(unit_price * 1.15, unit_price + 20)`)
        min_ev = max(unit_price * 1.15, unit_price + 20.0)
        margin = ev - min_ev
        top_nm = top_o.name if top_o is not None else 'unknown'
        reason = f'{top_nm}(p={top_p:.2f},ev={ev:.0f},price={unit_price})'
        return (ev, margin, reason)

    @classmethod
    def identify_voi(
        cls,
        item: Any,
        state: HeroEconomyState,
        tracker: BayesianItemTracker,
        *,
        stack_copies: int = 1,
        instance_key: Optional[Any] = None,
    ) -> float:
        """Expected Value of Information (VoI) of identifying `item` with a scroll of identify.

        High VoI = high-value item that is CURRENTLY UNUSABLE until identified
        (e.g., 500zm wand, 80zm enchant/remove-curse scroll stack, 200zm/300zm
        potion stack, 200zm ring, unknown amulet, 100zm bag, unknown magic armor).
        Low VoI = already narrowed to low-value tier (50zm light scroll, 50zm
        booze/juice potion, 100zm junk ring) or already unambiguously known.
        """
        cat = item.category
        if item.is_unambiguous():
            # Already known type: only modest VoI for charge/enchantment check on key wands/numeric rings
            if cat == nh.WAND_CLASS and Item.parse_charge_counts(item.uses) is None:
                nm = item.object.name
                return 35.0 if nm in ('wishing', 'death', 'digging', 'sleep', 'cold', 'fire', 'lightning') else 8.0
            if cat == nh.RING_CLASS and item.modifier is None and item.object.name in (
                'protection', 'increase damage', 'increase accuracy', 'gain strength', 'gain constitution'
            ):
                return 55.0
            if cat == nh.TOOL_CLASS and item.object.name == 'magic marker' and Item.parse_charge_counts(item.uses) is None:
                return 30.0
            return 0.0

        if cat == nh.ARMOR_CLASS and getattr(item, 'equipped', False):
            return 0.0  # never waste scroll of identify on already-worn armor (e.g. iron shoes / orcish helm)
        if cat == nh.TOOL_CLASS:
            obj_names = {o.name for o in (item.objs or ())}
            if not (obj_names & {'magic lamp', 'bag of holding', 'magic marker'}):
                return 0.0

        post = tracker.posterior_objects(item, instance_key=instance_key, stack_copies=stack_copies)
        if len(post) <= 1:
            return 0.0

        # Expected actionable upside: sum over positive-EV candidates (things we'd actually use/equip once ID'd)
        pos_ev = sum(p * max(0.0, cls.marginal_ev(o, state, for_buying=False)) for o, p in post.items())
        # Stack multiplier: identifying a stack of 2-3 scrolls/potions unlocks ALL copies at once!
        copies = max(1, int(stack_copies))
        mult = 1.0 + 0.35 * min(copies - 1, 3) if cat in (nh.SCROLL_CLASS, nh.POTION_CLASS) else 1.0
        # Slight bonus for items that CANNOT be safely use-tested (amulets, rings, 100zm bags, magic armor, 300zm potions)
        hard_to_test_bonus = 1.0
        if cat in (nh.AMULET_CLASS, nh.RING_CLASS, nh.ARMOR_CLASS):
            hard_to_test_bonus = 1.20
        elif cat == nh.TOOL_CLASS:
            hard_to_test_bonus = 1.25  # bag of holding vs bag of tricks, magic lamp vs oil lamp
        elif cat == nh.WAND_CLASS:
            # Already engrave-narrowed wands (e.g. death/sleep, tele/cancel/invis, 500zm) have huge VoI
            hard_to_test_bonus = 1.15
        elif cat == nh.SCROLL_CLASS:
            # 80zm enchant/remove-curse or 100zm scare/tele/mapping stacks are huge unlocks!
            hard_to_test_bonus = 1.15
        elif cat == nh.POTION_CLASS:
            # Protected 200zm (full healing/speed/polymorph) & 300zm (gain level/ability/paralysis) potions
            # cannot be safely blind-quaffed; boost VoI so scroll of identify actually unlocks them!
            p_high_tier = sum(
                p for o, p in post.items()
                if o.name in ('full healing', 'speed', 'gain level', 'gain ability')
            )
            if p_high_tier >= 0.30:
                hard_to_test_bonus = 1.25
        return pos_ev * mult * hard_to_test_bonus


# ---------------------------------------------------------------------------
# 2. Strangler-Fig Economy Controller (`ItemEconomyController`)
# ---------------------------------------------------------------------------

class ItemEconomyController:
    """Single owner of Bayesian Item-ID, Shop, Altar & Pack Economy decisions."""

    # Shop categories to far-look at 0 game turns when standing adjacent inside a shop
    _QUOTE_CATS = (
        nh.SCROLL_CLASS, nh.POTION_CLASS, nh.RING_CLASS, nh.WAND_CLASS,
        nh.TOOL_CLASS, nh.ARMOR_CLASS, nh.AMULET_CLASS,
    )

    def __init__(self, agent: Any, mode: Optional[str] = None) -> None:
        self.agent = agent
        self.mode: str = current_mode(mode)
        self.tracker = BayesianItemTracker(agent.inventory.item_manager)
        self._altar_tested_instances: Set[Tuple[int, str, str]] = set()
        self._sell_tried_keys: Set[Tuple[Any, Any]] = set()
        self._shop_buy_blocked: Dict[Tuple[Any, int, int], Tuple[int, int]] = {}
        self._shop_buy_count: Dict[Any, int] = {}
        self._shop_quoted_tiles: Dict[Tuple[Any, int, int], Dict[str, Any]] = {}
        self._deferred_push_glyphs: Set[int] = set()
        self._rejected_amulet_glyphs: Set[int] = set()
        self._soko_read_labels: Set[str] = set()
        self._altar_trip_count: Dict[Any, int] = {}
        self._passive_farlooked: Set[Tuple[Any, int, int, int]] = set()
        self._shop_doorstep_tried: Set[Any] = set()
        self._shop_walk_in_tried: Set[Any] = set()
        self._soko_engrave_bad_tiles: Dict[Tuple[Any, int, int], int] = {}

    def flush_deferred_beliefs(self) -> int:
        """Push any passively recorded beliefs into `ItemManager` when eager flushing is active."""
        if not self._deferred_push_glyphs or not eager_flush_enabled(self.agent, mode=self.mode):
            return 0
        pushed = 0
        for g in list(self._deferred_push_glyphs):
            if self.tracker.push_to_item_manager(g, agent=self.agent):
                pushed += 1
        self._deferred_push_glyphs.clear()
        return pushed

    @property
    def active(self) -> bool:
        return bool(self.mode)

    @property
    def is_parity(self) -> bool:
        return self.mode == 'parity'

    def _dupe_possible(self) -> Tuple[bool, ...]:
        a = self.agent
        items = a.inventory.items
        if (a.character.role == Character.TOURIST and a.blstats.experience_level < 15) or \
                (items.shirt is not None and items.suit is None and items.cloak is None) or \
                (items.helm is not None and items.helm.is_unambiguous()
                 and items.helm.object == O.from_name('dunce cap')):
            return (True,)
        if items.helm is not None and any(o.name == 'dunce cap' for o in items.helm.objs):
            return (False, True)
        return (False,)

    # ---- Hook 1: Exact Bayesian Buy-Quote Inference (`item_manager._buy_price_identification`) ----

    def on_buy_quote(self, item: Any, *, level_key: Any = None, pos: Optional[Tuple[int, int]] = None) -> bool:
        """Feed a public `FOR_SALE` quote into `BayesianItemTracker` and push exact narrowing."""
        if not passive_buy_quote_enabled(mode=self.mode):
            return False
        if item.shop_status != Item.FOR_SALE or not item.glyphs or len(item.glyphs) != 1:
            return False
        if not item.price or item.count < 1 or item.price % item.count != 0:
            return False
        if item.category not in self._QUOTE_CATS:
            return False

        unit_price = int(item.price) // int(item.count)
        glyph = item.glyphs[0]
        cha = int(self.agent.blstats.charisma)
        dupe_opts = self._dupe_possible()
        is_known = bool(item.is_unambiguous())
        obs_buc = item.status if getattr(item, 'buc_seen', False) else None
        inst_key = (level_key, pos, glyph) if (level_key is not None and pos is not None) else None

        self.tracker.observe_buy_quote(
            glyph,
            unit_price,
            cha,
            dupe_possible=dupe_opts,
            is_known_type=is_known,
            buc=obs_buc,
            instance_key=inst_key,
            allowed_objs=item.objs,
        )
        if not eager_flush_enabled(self.agent, mode=self.mode):
            # Zero-churn passive recording: defer ItemManager narrowing until eager flush stage
            self._deferred_push_glyphs.add(glyph)
            return False
        self.flush_deferred_beliefs()
        return self.tracker.push_to_item_manager(glyph, agent=self.agent)

    # ---- Hook 2: Zero-Turn All-Class Adjacent Shop Far-Look Sweep ----

    def shop_quote_candidates(self) -> List[Tuple[int, int, int, int, Any]]:
        """Public adjacent shop tiles across ALL valuable classes (`pager.c:223` distu<=2).

        Zero turns, zero movement, zero gold spent. Covers scrolls, potions, rings,
        wands, tools (bags/lamps/horns), armor, and amulets.
        """
        a = self.agent
        inv = a.inventory
        level = a.current_level()
        bl = a.blstats
        if (a.character.prop.blind or a.character.prop.hallu
                or not level.shop_interior[bl.y, bl.x]
                or (a.monster_tracker.monster_mask & ~a.monster_tracker.peaceful_monster_mask).any()):
            return []

        ctx = inv.item_id_shop_quote_context()
        tried = inv.__dict__.setdefault('_shop_quote_attempts', {})
        unavail = inv.__dict__.get('_shop_quote_unavailable', {})
        quotes = inv.__dict__.get('_shop_quotes', {})
        candidates = []
        prio_map = {
            nh.SCROLL_CLASS: 0, nh.TOOL_CLASS: 1, nh.WAND_CLASS: 2,
            nh.POTION_CLASS: 3, nh.ARMOR_CLASS: 4, nh.RING_CLASS: 5, nh.AMULET_CLASS: 6,
        }
        for y, x in a.neighbors(bl.y, bl.x, shuffle=False):
            glyph = int(a.glyphs[y, x])
            if glyph not in G.NORMAL_OBJECTS or not level.shop_interior[y, x]:
                continue
            cat = ord(nh.objclass(nh.glyph_to_obj(glyph)).oc_class)
            if cat not in self._QUOTE_CATS:
                continue
            cached = quotes.get((level.key(), int(y), int(x)))
            if cached is not None and cached['glyph'] == glyph and cached.get('context') == ctx:
                continue
            key = (level.key(), int(y), int(x), glyph, int(bl.charisma))
            uv = unavail.get(key)
            if uv is not None and uv['context'] == ctx and uv['until'] > bl.time:
                continue
            if tried.get(key, -1000) + 100 > bl.time:
                continue
            # Always quote unidentified appearances; ALSO quote known armor/tools/consumables when shop_buy is enabled!
            n_poss = len(inv.item_manager.possible_objects_from_glyph(glyph))
            if n_poss <= 1 and not shop_buy_enabled(a, mode=self.mode):
                continue
            candidates.append((prio_map.get(cat, 9), int(y), int(x), glyph, key))
        return candidates

    def has_passive_shop_targets(self) -> bool:
        """Pure read: True iff un-observed adjacent shop tiles exist for 0-turn passive far-look."""
        if not passive_farlook_enabled(self.agent, mode=self.mode):
            return False
        a = self.agent
        level = a.current_level()
        bl = a.blstats
        if (a.character.prop.blind or a.character.prop.hallu
                or not level.shop_interior[bl.y, bl.x]
                or (a.monster_tracker.monster_mask & ~a.monster_tracker.peaceful_monster_mask).any()):
            return False
        lkey = level.key()
        for y, x in a.neighbors(bl.y, bl.x, shuffle=False):
            glyph = int(a.glyphs[y, x])
            if glyph not in G.NORMAL_OBJECTS or not level.shop_interior[y, x]:
                continue
            cat = ord(nh.objclass(nh.glyph_to_obj(glyph)).oc_class)
            if cat in self._QUOTE_CATS and (lkey, int(y), int(x), glyph) not in self._passive_farlooked:
                return True
        return False

    def passive_observe_adjacent_shop_tiles(self) -> int:
        """0-turn pure-passive far-look on D1-D3: feeds tracker + deferred glyphs ONLY.

        Never mutates `ItemManager`, `inv.items`, or `inv._shop_quotes`, so D1-D3
        behavior stays 100% unchanged while memorizing every D1-D3 shop floor item
        for instant flushing upon entering `FIND_SOKOBAN`.
        """
        if not passive_farlook_enabled(self.agent, mode=self.mode):
            return 0
        a = self.agent
        inv = a.inventory
        level = a.current_level()
        bl = a.blstats
        if (a.character.prop.blind or a.character.prop.hallu
                or not level.shop_interior[bl.y, bl.x]
                or (a.monster_tracker.monster_mask & ~a.monster_tracker.peaceful_monster_mask).any()):
            return 0
        lkey = level.key()
        seen = 0
        for y, x in a.neighbors(bl.y, bl.x, shuffle=False):
            glyph = int(a.glyphs[y, x])
            if glyph not in G.NORMAL_OBJECTS or not level.shop_interior[y, x]:
                continue
            cat = ord(nh.objclass(nh.glyph_to_obj(glyph)).oc_class)
            if cat not in self._QUOTE_CATS:
                continue
            pkey = (lkey, int(y), int(x), glyph)
            if pkey in self._passive_farlooked:
                continue
            self._passive_farlooked.add(pkey)
            text = a.farlook(int(y), int(x))
            quote = inv.item_manager.shop_quote_text(text)
            if quote is None:
                continue
            try:
                quoted = inv.item_manager.get_item_from_text(quote, glyph=glyph, position=(int(y), int(x)))
            except Exception:
                continue
            self.on_buy_quote(quoted, level_key=lkey, pos=(int(y), int(x)))
            if quoted.shop_status == Item.FOR_SALE and quoted.price and quoted.count >= 1:
                self._shop_quoted_tiles[(lkey, int(y), int(x))] = dict(
                    glyph=glyph, text=quote, turn=int(bl.time),
                    unit_price=int(quoted.price) // max(1, int(quoted.count or 1)),
                    count=int(quoted.count or 1),
                )
            seen += 1
        return seen

    def quote_all_adjacent_shop_tiles(self) -> bool:
        """Quote all unquoted adjacent shop tiles in one 0-turn sweep."""
        if not farlook_sweep_enabled(self.agent, mode=self.mode):
            return False
        self.flush_deferred_beliefs()
        cands = self.shop_quote_candidates()
        if not cands:
            return False
        a = self.agent
        inv = a.inventory
        level = a.current_level()
        bl = a.blstats
        ctx = inv.item_id_shop_quote_context()
        did_any = False
        for _, y, x, glyph, key in sorted(cands)[:8]:
            inv.__dict__.setdefault('_shop_quote_attempts', {})[key] = int(bl.time)
            text = a.farlook(y, x)
            quote = inv.item_manager.shop_quote_text(text)
            if quote is None:
                inv.__dict__.setdefault('_shop_quote_unavailable', {})[key] = dict(
                    glyph=glyph, position_yx=[y, x], turn=int(bl.time),
                    until=int(bl.time) + 1000, context=ctx, reason='no_public_sale_price',
                )
                continue
            try:
                quoted = inv.item_manager.get_item_from_text(quote, glyph=glyph, position=(y, x))
            except Exception:
                continue
            inv.item_manager._buy_price_identification((quoted,))
            self.on_buy_quote(quoted, level_key=level.key(), pos=(y, x))
            rec = dict(
                glyph=glyph, text=quote, turn=int(bl.time), context=ctx,
                unit_price=(int(quoted.price) // max(1, int(quoted.count or 1))) if quoted.price else 0,
                count=int(quoted.count or 1),
            )
            inv.__dict__.setdefault('_shop_quotes', {})[(level.key(), y, x)] = rec
            self._shop_quoted_tiles[(level.key(), y, x)] = rec
            for it in inv.items:
                if it.glyphs and glyph in it.glyphs:
                    inv.item_manager.update_possible_objects(it)
            did_any = True
        return did_any

    # ---- Hook 3: Safe Pre-Sokoban In-Shop Sell-Price-ID ----

    def sell_price_id_candidates(self, shop_type: int) -> List[Any]:
        """Select owned, unequipped pack items that strictly gain information from `shop_type`."""
        if not sell_price_id_enabled(self.agent, mode=self.mode):
            return []
        self.flush_deferred_beliefs()
        a = self.agent
        inv = a.inventory
        lkey = a.current_level().key()
        dupe = self._dupe_possible() == (True,)
        if self._dupe_possible() == (False, True):
            return []  # ambiguous dunce cap: skip sell-price-ID cleanly

        prio_cat = {
            nh.SCROLL_CLASS: 0, nh.TOOL_CLASS: 1, nh.POTION_CLASS: 2,
            nh.RING_CLASS: 3, nh.WAND_CLASS: 4, nh.ARMOR_CLASS: 5,
        }
        out = []
        for it in inv.items:
            if it.equipped or it.is_unambiguous() or it.shop_status != Item.NOT_SHOP:
                continue
            if it.category not in prio_cat or not it.glyphs:
                continue
            # Never drop non-empty containers or unpaid/cursed-stuck items
            if it.category == nh.TOOL_CLASS and it.is_possible_container() and ' empty ' not in f' {it.text} ':
                continue
            if not it.can_be_dropped_from_inventory():
                continue
            g = it.glyphs[0]
            exclusive = self.tracker.catalog.is_exclusive_appearance(g, it.objs)
            tkey = (lkey, g if exclusive else (g, inv.items.get_letter(it)))
            if tkey in self._sell_tried_keys or (lkey, g) in inv._sell_tested:
                continue
            inst_key = None if exclusive else ('inv', inv.items.get_letter(it), g)
            if not self.tracker.can_learn_from_sell_offer(
                it, shop_type, shop_key=lkey, dupe=dupe, instance_key=inst_key
            ):
                continue
            out.append((prio_cat[it.category], -int(it.count or 1), it, tkey, inst_key))
        out.sort(key=lambda row: (row[0], row[1]))
        return [(row[2], row[3], row[4]) for row in out]

    def record_sell_test_result(
        self, item: Any, prompts: Sequence[str], shop_type: int,
        *, tkey: Any, inst_key: Any = None,
    ) -> None:
        """Update exact `BayesianItemTracker` + `ItemManager` from sell-offer prompt."""
        a = self.agent
        inv = a.inventory
        lkey = a.current_level().key()
        self._sell_tried_keys.add(tkey)
        g = item.glyphs[0]
        if self.tracker.catalog.is_exclusive_appearance(g, item.objs):
            inv._sell_tested.add((lkey, g))

        offer = None
        for p in prompts:
            m = inv._SELL_OFFER.search(p)
            if m and not m.group(1):
                offer = int(m.group(2))
                break
        if offer is None:
            # Check for explicit 'seems uninterested' (`shk.c:3077`) — eliminates saleable candidates!
            if 'seems uninterested' in (a.message or ''):
                self.tracker.observe_sell_offer(
                    g, 0, shop_type, shop_key=lkey, count=1,
                    dupe=(self._dupe_possible() == (True,)),
                    instance_key=inst_key, allowed_objs=item.objs,
                )
                self.tracker.push_to_item_manager(g, agent=a)
            return

        obs_buc = item.status if getattr(item, 'buc_seen', False) else None
        self.tracker.observe_sell_offer(
            g, offer, shop_type, shop_key=lkey, count=1,
            dupe=(self._dupe_possible() == (True,)),
            is_known_type=False, buc=obs_buc,
            instance_key=inst_key, allowed_objs=item.objs,
        )
        self.tracker.push_to_item_manager(g, agent=a)
        # Also mirror into legacy `_sell_record` when exclusive so legacy caches stay consistent
        if self.tracker.catalog.is_exclusive_appearance(g, item.objs):
            inv._sell_record(item, prompts)

    # ---- Hook 4: State-Conditioned Target Kit Shop Buying ----

    def _top_digging_tools(self) -> List[Any]:
        """NetHack 3.6.7 shk.c:626 & invent.c:1236: carrying() checks top-level invent only."""
        return [
            it for it in self.agent.inventory.items
            if any(o.name in ('pick-axe', 'dwarvish mattock') for o in it.objs)
        ]

    def _find_safe_stash_bag(self) -> Optional[Any]:
        """Find a safe non-cursed carried bag (`sack`, `oilskin sack`, `bag of holding`) to stash a pick-axe.

        Per NetHack 3.6.7 `shk.c:626` + `invent.c:1236`, `carrying(PICK_AXE)` checks top-level `invent`
        only — stashing a pick-axe in a bag lets the hero walk straight into any shop with 0 floor risk!
        """
        for it in self.agent.inventory.items:
            if not it.is_container() or not it.is_unambiguous() or it.shop_status == Item.UNPAID:
                continue
            if it.object.name not in ('sack', 'oilskin sack', 'bag of holding'):
                continue
            if it.status == Item.CURSED or 'cursed' in (it.text or '').replace('uncursed', ''):
                continue
            if it.content is None or getattr(it.content, 'locked', False):
                continue
            return it
        return None

    def _can_stash_or_drop_dig_tools(self, lv: Any, dis: Optional[Any] = None) -> bool:
        """True iff carried top-level digging tools can be safely bagged or dropped outside a shop doorway."""
        dig_tools = self._top_digging_tools()
        if not dig_tools:
            return True
        if not all(
            it.can_be_dropped_from_inventory()
            and it.status != Item.CURSED
            and 'cursed' not in (it.text or '').replace('uncursed', '')
            for it in dig_tools
        ):
            return False
        if self._find_safe_stash_bag() is not None:
            return True
        if lv.key() in self._shop_doorstep_tried:
            return False
        if dis is None:
            return True
        return self._find_shop_drop_tile(lv, dis) is not None

    def _stash_dig_tools_in_bag(self, bag: Any) -> List[Any]:
        """Put all top-level digging tools into `bag` (unwielding first if needed). Returns stashed list."""
        a = self.agent
        inv = a.inventory
        dig_now = self._top_digging_tools()
        if not dig_now:
            return []
        # If wielding a digging tool, switch to best melee weapon first so it can be bagged cleanly
        wep = inv.items.main_hand
        if wep is not None and any(wep is d for d in dig_now):
            if wep.status == Item.CURSED or a.hands_welded():
                return []
            best_w = inv.get_best_melee_weapon(
                items=[i for i in inv.items if i not in dig_now],
                allow_unknown_status=False,
            )
            try:
                if best_w is not None:
                    inv.wield(best_w)
                else:
                    inv.wield(None)
                inv.items.update(force=True)
            except Exception:
                return []
            dig_now = self._top_digging_tools()
            bag = self._find_safe_stash_bag()
            if not dig_now or bag is None:
                return []
        try:
            a.log(f'ITEM_ECON bag-stashing {[i.text for i in dig_now]} into {bag.text!r} for shop visit')
            inv.use_container(bag, dig_now, [])
            inv.items.update(force=True)
            return dig_now if not self._top_digging_tools() else []
        except Exception:
            return []

    def _restore_bagged_dig_tools(self) -> None:
        """Pull stashed pick-axe / mattock back out to top-level inventory after shop visit."""
        a = self.agent
        inv = a.inventory
        top_ids = {id(i) for i in inv.items}
        for it in list(flatten_items(inv.items)):
            if id(it) not in top_ids and any(o.name in ('pick-axe', 'dwarvish mattock') for o in it.objs):
                try:
                    inv.move_to_inventory(it)
                    inv.items.update(force=True)
                except Exception:
                    pass

    def _find_shop_drop_tile(self, lv: Any, dis: Any) -> Optional[Tuple[int, int]]:
        """Find a safe walkable non-shop tile 1 step OUTSIDE a shop doorway (`shk.c:3905`).

        Per `shk.c:3905`, Fast heroes cannot drop a pick-axe ON the doorway tile itself;
        dropping 1 tile outside the doorway (not in `lv.shop`) lets us enter cleanly.
        """
        a = self.agent
        door_tiles = list(zip(*(lv.shop & ~lv.shop_interior).nonzero()))
        if not door_tiles:
            return None
        mons_y, mons_x = utils.isin(a.glyphs, G.MONS).nonzero()
        mons_pts = [(int(my), int(mx)) for my, mx in zip(mons_y, mons_x)
                    if (int(my), int(mx)) != (int(a.blstats.y), int(a.blstats.x))]
        best = None
        for dy, dx in door_tiles:
            for ny, nx in a.neighbors(int(dy), int(dx), shuffle=False):
                ny, nx = int(ny), int(nx)
                if lv.shop[ny, nx] or lv.shop_interior[ny, nx] or not lv.walkable[ny, nx]:
                    continue
                if dis[ny, nx] < 0 or dis[ny, nx] > 35:
                    continue
                obj_g = lv.objects[ny, nx]
                if obj_g not in G.FLOOR or obj_g in G.DOORS or obj_g in G.TRAPS:
                    continue
                if any(max(abs(my - ny), abs(mx - nx)) <= 3 for my, mx in mons_pts):
                    continue
                if best is None or int(dis[ny, nx]) < best[0]:
                    best = (int(dis[ny, nx]), ny, nx)
        return (best[1], best[2]) if best is not None else None

    def _shop_buy_safe(self) -> bool:
        a = self.agent
        inv = a.inventory
        bl = a.blstats
        lv = a.current_level()
        in_interior = bool(lv.shop_interior[bl.y, bl.x])
        dig_tools = self._top_digging_tools()
        carries_top_dig = bool(dig_tools)
        can_handle_dig = False
        if not in_interior and carries_top_dig:
            if self.mode == 'baseline':
                can_handle_dig = self._can_stash_or_drop_dig_tools(lv)
            elif self.mode == 'v2' and is_post_grind(a) and lv.key() not in self._shop_doorstep_tried:
                can_handle_dig = all(
                    it.can_be_dropped_from_inventory()
                    and it.status != Item.CURSED
                    and 'cursed' not in (it.text or '').replace('uncursed', '')
                    for it in dig_tools
                )
        if (not shop_buy_enabled(a, mode=self.mode)
                or bl.gold < 20
                or lv.dungeon_number == Level.SOKOBAN
                or not lv.shop_interior.any()
                or bl.hunger_state >= Hunger.WEAK
                or bl.hitpoints < 0.7 * bl.max_hitpoints
                or int(bl.carrying_capacity) != 0
                or inv.items.free_slots() < 2
                or a.in_atom_operation
                or a.character.prop.blind or a.character.prop.hallu or a.character.prop.polymorph
                or (int(a.last_observation['blstats'][nh.NLE_BL_CONDITION])
                    & (nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU | nh.BL_MASK_LEV))
                or (a.character.teleportitis and not a.character.teleport_control)
                or getattr(a, '_shop_debt', False)
                or (not in_interior and carries_top_dig and not can_handle_dig)
                or inv._food_shop_busy()
                or any(i.shop_status == Item.UNPAID for i in flatten_items(inv.items))):
            return False
        if self._shop_buy_count.get(lv.key(), 0) >= 8:
            return False
        return True

    def select_shop_purchase(self) -> Optional[Tuple[float, int, int, int, int, str]]:
        """Select highest-margin Target Kit shop purchase on the current level.

        Returns `(score, y, x, glyph, unit_price, reason)` or `None`.
        Under `baseline`: works from Turn 1 both inside AND stepping into a mapped shop
        (`dis <= 30`, no hostiles nearby), using bag-stashing or doorstep drop for pick-axe!
        """
        if not self._shop_buy_safe():
            return None
        if price_id_enabled(self.agent, mode=self.mode):
            self.flush_deferred_beliefs()
        a = self.agent
        inv = a.inventory
        lv = a.current_level()
        bl = a.blstats
        in_interior = bool(lv.shop_interior[bl.y, bl.x])
        post_grind = is_post_grind(a)
        carries_top_dig = bool(self._top_digging_tools())
        if not in_interior:
            if self.mode == 'baseline':
                if a.hostile_near(5):
                    return None
            elif self.mode != 'v2' or not post_grind or a.hostile_near(6):
                return None
        else:
            if not utils.isin(a.glyphs, G.SHOPKEEPER).any():
                return None

        state = build_hero_economy_state(a)
        dis = a.bfs()
        lkey = lv.key()
        if not in_interior and carries_top_dig:
            if self.mode == 'baseline':
                if not self._can_stash_or_drop_dig_tools(lv, dis):
                    return None
            elif self._find_shop_drop_tile(lv, dis) is None:
                return None

        best: Optional[Tuple[float, int, int, int, int, str]] = None
        max_dist = 999 if in_interior else (30 if self.mode == 'baseline' else 35)
        if in_interior:
            if self.mode == 'baseline':
                min_margin = 15.0
                min_ev = 0.0
            elif self.mode in ('v5', 'v6'):
                min_margin = 20.0 if post_grind else 40.0
                min_ev = 0.0 if post_grind else 140.0
            else:
                min_margin = 0.0 if post_grind else 60.0
                min_ev = 0.0 if post_grind else 140.0
        else:
            if self.mode == 'baseline':
                min_margin = 40.0 if carries_top_dig else 25.0
                min_ev = 120.0 if carries_top_dig else 0.0
            else:
                min_margin = 80.0 if carries_top_dig else 40.0
                min_ev = 140.0 if carries_top_dig else 0.0

        # Gather all public priced FOR_SALE candidates from `lv.items`, `_shop_quotes`, AND `_shop_quoted_tiles`!
        seen_tiles: Set[Tuple[int, int, int]] = set()
        cand_items: List[Tuple[int, int, Any, int]] = []

        for y, x in zip(*(lv.shop_interior & (lv.item_count > 0)).nonzero()):
            y, x = int(y), int(x)
            if dis[y, x] < 0 or dis[y, x] > max_dist or self._shop_buy_blocked.get((lkey, y, x), (0, -1))[1] > bl.time:
                continue
            for it in (lv.items[y, x] or ()):
                if it.shop_status != Item.FOR_SALE or not it.price or it.count < 1:
                    continue
                unit = math.ceil(int(it.price) / max(1, int(it.count or 1)))
                g = it.glyphs[0] if it.glyphs else -1
                if g < 0:
                    continue
                seen_tiles.add((y, x, g))
                cand_items.append((y, x, it, unit))

        # Include fresh 0-turn far-look quotes AND memorized D1-D3 passive quotes on this level!
        ctx = inv.item_id_shop_quote_context()
        quote_sources = [
            (inv.__dict__.get('_shop_quotes', {}), True),
            (self._shop_quoted_tiles, False),
        ]
        for qdict, check_age in quote_sources:
            for (qk, qy, qx), rec in list(qdict.items()):
                if qk != lkey:
                    continue
                if check_age and (bl.time - rec['turn'] > 150 or rec.get('context') != ctx):
                    continue
                if dis[qy, qx] < 0 or dis[qy, qx] > max_dist or self._shop_buy_blocked.get((lkey, qy, qx), (0, -1))[1] > bl.time:
                    continue
                g = int(rec['glyph'])
                if (qy, qx, g) in seen_tiles:
                    continue
                if in_interior and int(a.glyphs[qy, qx]) != g and (qy, qx) != (bl.y, bl.x):
                    continue
                try:
                    it = inv.item_manager.get_item_from_text(rec['text'], glyph=g, position=(qy, qx))
                except Exception:
                    continue
                if it.shop_status != Item.FOR_SALE or not it.price or it.count < 1:
                    continue
                unit = math.ceil(int(it.price) / max(1, int(it.count or 1)))
                seen_tiles.add((qy, qx, g))
                cand_items.append((qy, qx, it, unit))

        for y, x, it, unit in cand_items:
            g = it.glyphs[0]
            inst_key = (lkey, (y, x), g)
            ev, margin, reason = TargetKitStrategy.expected_buy_ev(
                it, unit, state, self.tracker, instance_key=inst_key
            )
            if margin <= min_margin or ev < min_ev:
                continue
            score = margin - float(dis[y, x]) * 3.0
            if best is None or score > best[0]:
                best = (score, y, x, g, unit, reason)
        return best

    def _buy_one_at_tile(self, y: int, x: int, glyph: int, lv: Any) -> bool:
        """Walk to `(y, x)`, re-observe fresh arrival price (`shk.c:2078-2126`), buy 1, pay."""
        a = self.agent
        inv = a.inventory
        lkey = lv.key()
        bkey = (lkey, y, x)

        if (a.blstats.y, a.blstats.x) != (y, x):
            try:
                a.go_to(y, x)
            except Exception:
                fails = self._shop_buy_blocked.get(bkey, (0, -1))[0] + 1
                self._shop_buy_blocked[bkey] = (fails, int(a.blstats.time) + (2000 if fails >= 2 else 100))
                return False
            if a.current_level() is not lv or (a.blstats.y, a.blstats.x) != (y, x):
                fails = self._shop_buy_blocked.get(bkey, (0, -1))[0] + 1
                self._shop_buy_blocked[bkey] = (fails, int(a.blstats.time) + (2000 if fails >= 2 else 100))
                return False

        inv.get_items_below_me()
        matches = [
            i for i in (inv.items_below_me or ())
            if i.shop_status == Item.FOR_SALE and i.glyphs == [glyph] and i.price and i.count >= 1
        ]
        if not matches:
            self._shop_quoted_tiles.pop(bkey, None)
            self._shop_buy_blocked[bkey] = (2, int(a.blstats.time) + 1000)
            return False

        target = matches[0]
        unit = math.ceil(int(target.price) / max(1, int(target.count or 1)))
        # Re-evaluate at fresh arrival price (`docs/identify_arrival_repricing.md`)
        self.on_buy_quote(target, level_key=lkey, pos=(y, x))
        state = build_hero_economy_state(a)
        ev, margin, fresh_reason = TargetKitStrategy.expected_buy_ev(
            target, unit, state, self.tracker, instance_key=(lkey, (y, x), glyph)
        )
        if margin <= 0.0:
            self._shop_buy_blocked[bkey] = (2, int(a.blstats.time) + 500)
            return False

        gold_before = int(a.blstats.gold)
        a.log(f'ITEM_ECON buy {fresh_reason} for {unit} (gold {gold_before}) at {(y, x)}')
        with a.atom_operation():
            inv.pickup(target, 1)
            inv.items.update(force=True)
            inv.pay_or_drop_unpaid(max_total=int(unit))
            inv.items.update(force=True)
        spent = gold_before - int(a.blstats.gold)
        if spent > 0:
            self._shop_buy_count[lkey] = self._shop_buy_count.get(lkey, 0) + 1
            return True
        fails = self._shop_buy_blocked.get(bkey, (0, -1))[0] + 1
        self._shop_buy_blocked[bkey] = (fails, int(a.blstats.time) + (2000 if fails >= 2 else 200))
        return False

    def execute_shop_purchase(self, plan: Tuple[float, int, int, int, int, str]) -> bool:
        """Execute purchase; safely bag-stash (preferred) or doorstep-drop pick-axe if needed."""
        _, y, x, glyph, quoted_unit, reason = plan
        a = self.agent
        inv = a.inventory
        lv = a.current_level()
        lkey = lv.key()
        bkey = (lkey, y, x)
        in_interior = bool(lv.shop_interior[a.blstats.y, a.blstats.x])
        dig_tools = self._top_digging_tools() if not in_interior else []

        if not dig_tools:
            return self._buy_one_at_tile(y, x, glyph, lv)

        # Preferred under 'baseline': stash pick-axe inside a safe carried bag (0 floor risk, invent.c:1236)!
        bag = self._find_safe_stash_bag() if self.mode == 'baseline' else None
        if bag is not None:
            stashed = self._stash_dig_tools_in_bag(bag)
            if stashed:
                try:
                    ok = self._buy_one_at_tile(y, x, glyph, lv)
                    if ok and a.current_level() is lv and lv.shop_interior[a.blstats.y, a.blstats.x]:
                        self.quote_all_adjacent_shop_tiles()
                        for _ in range(3):
                            nxt = self.select_shop_purchase()
                            if nxt is None:
                                break
                            if not self._buy_one_at_tile(nxt[1], nxt[2], nxt[3], lv):
                                break
                    return ok
                finally:
                    if a.current_level() is lv and lv.shop_interior[a.blstats.y, a.blstats.x]:
                        # Step out or restore pick-axe safely (if still inside shop, pull out ONLY after leaving?
                        # Actually pulling out inside a shop does NOT anger shopkeeper, shk.c only checks entry!)
                        pass
                    self._restore_bagged_dig_tools()

        drop_pos = self._find_shop_drop_tile(lv, a.bfs())
        if drop_pos is None:
            self._shop_buy_blocked[bkey] = (2, int(a.blstats.time) + 1000)
            return False
        # Strict 1 doorstep-drop attempt per level key: guarantees zero retry loops!
        self._shop_doorstep_tried.add(lkey)
        dy, dx = drop_pos
        dropped_any = False
        try:
            if (a.blstats.y, a.blstats.x) != (dy, dx):
                try:
                    a.go_to(dy, dx)
                except Exception:
                    self._shop_buy_blocked[bkey] = (2, int(a.blstats.time) + 1000)
                    return False
            if a.current_level() is not lv or (a.blstats.y, a.blstats.x) != (dy, dx):
                self._shop_buy_blocked[bkey] = (2, int(a.blstats.time) + 1000)
                return False
            dig_now = self._top_digging_tools()
            if dig_now:
                a.log(f'ITEM_ECON doorstep drop {[i.text for i in dig_now]} at {(dy, dx)} for {reason}')
                inv.drop(dig_now)
                inv.items.update(force=True)
                dropped_any = True
            if self._top_digging_tools():
                self._shop_buy_blocked[bkey] = (2, int(a.blstats.time) + 1000)
                return False
            ok = self._buy_one_at_tile(y, x, glyph, lv)
            # While already inside without pick-axe, grab up to 2 more positive-EV items in one trip!
            if ok and a.current_level() is lv and lv.shop_interior[a.blstats.y, a.blstats.x]:
                for _ in range(2):
                    nxt = self.select_shop_purchase()
                    if nxt is None:
                        break
                    if not self._buy_one_at_tile(nxt[1], nxt[2], nxt[3], lv):
                        break
            return ok
        finally:
            if dropped_any and a.current_level() is lv:
                try:
                    if (a.blstats.y, a.blstats.x) != (dy, dx):
                        a.go_to(dy, dx)
                    if a.current_level() is lv and (a.blstats.y, a.blstats.x) == (dy, dx):
                        inv.get_items_below_me()
                        for it in list(inv.items_below_me or ()):
                            if it.shop_status == Item.NOT_SHOP and any(
                                o.name in ('pick-axe', 'dwarvish mattock') for o in it.objs
                            ):
                                inv.pickup(it)
                        inv.items.update(force=True)
                except Exception:
                    pass

    def select_walk_in_sell_shop(self) -> Optional[Tuple[int, int, int]]:
        """Under `baseline`, select a mapped shop on this level to walk into for batch sell-ID + shopping.

        Returns `(ty, tx, shop_type)` for an empty non-doorway floor tile inside the shop, or `None`.
        Fires at most once per level key (`_shop_walk_in_tried`) when carrying >= 2 learnable unknown
        items (or >= 1 unknown scroll/ring/wand/bag/lamp) so Minetown & Main Dungeon shops actually get used!
        """
        if not walk_in_shop_sell_id_enabled(mode=self.mode):
            return None
        a = self.agent
        inv = a.inventory
        lv = a.current_level()
        bl = a.blstats
        lkey = lv.key()
        if (lkey in self._shop_walk_in_tried
                or lv.dungeon_number == Level.SOKOBAN
                or (not lv.shop_interior.any() and not getattr(lv, 'refused_doors', None))
                or lv.shop_interior[bl.y, bl.x]
                or bl.hunger_state >= Hunger.WEAK
                or bl.hitpoints < 0.75 * bl.max_hitpoints
                or int(bl.carrying_capacity) != 0
                or inv.items.free_slots() < 2
                or a.in_atom_operation
                or a.character.prop.blind or a.character.prop.hallu or a.character.prop.polymorph
                or (a.character.teleportitis and not a.character.teleport_control)
                or getattr(a, '_shop_debt', False)
                or inv._food_shop_busy()
                or a.hostile_near(5)
                or any(i.shop_status == Item.UNPAID for i in flatten_items(inv.items))):
            return None
        dis = a.bfs()
        # Case 1: Refused shop doorway (shopkeeper refused us for pick-axe before mapping shop_interior/shop_type!)
        ref_doors = getattr(lv, 'refused_doors', None)
        if ref_doors:
            unknown_val = sum(
                1 for it in inv.items
                if not it.equipped and not it.is_unambiguous() and it.shop_status == Item.NOT_SHOP
                and it.category in (nh.SCROLL_CLASS, nh.POTION_CLASS, nh.RING_CLASS, nh.WAND_CLASS, nh.TOOL_CLASS)
            )
            if unknown_val >= 2 or int(bl.gold) >= 80:
                can_bag = self._find_safe_stash_bag() is not None
                can_drop = (
                    lkey not in self._shop_doorstep_tried
                    and all(
                        it.can_be_dropped_from_inventory()
                        and it.status != Item.CURSED
                        and 'cursed' not in (it.text or '').replace('uncursed', '')
                        for it in self._top_digging_tools()
                    )
                )
                if can_bag or can_drop:
                    hh, ww = dis.shape
                    best_ref = None
                    for (dy, dx), (iy, ix) in list(ref_doors.items()):
                        oy, ox = int(dy - iy), int(dx - ix)
                        sy, sx = int(dy + iy), int(dx + ix)
                        if not (0 <= oy < hh and 0 <= ox < ww and 0 <= sy < hh and 0 <= sx < ww):
                            continue
                        if dis[oy, ox] < 0 or dis[oy, ox] > 25 or lv.shop_interior[oy, ox]:
                            continue
                        if best_ref is None or int(dis[oy, ox]) < best_ref[0]:
                            best_ref = (int(dis[oy, ox]), int(sy), int(sx), 0, (oy, ox), (int(dy), int(dx)))
                    if best_ref is not None:
                        return (best_ref[1], best_ref[2], best_ref[3], best_ref[4], best_ref[5])

        if not lv.shop_interior.any():
            return None
        if not self._can_stash_or_drop_dig_tools(lv, dis):
            return None
        # Find reachable empty non-doorway floor tiles inside mapped shops (`shk.c` costly_spot)
        doors = utils.isin(lv.objects, G.DOORS) | lv.intact_doors
        near_door = np.zeros_like(lv.shop_interior)
        for dy, dx in zip(*doors.nonzero()):
            near_door[max(0, dy - 1):dy + 2, max(0, dx - 1):dx + 2] = True
        free = lv.shop_interior & (lv.item_count == 0) & ~near_door
        # If pick-axe currently blocks BFS through refused_doors, check if we have a stash bag or drop tile
        # and inspect shop types directly across all mapped interior squares
        shop_types = sorted({int(lv.shop_type[y, x]) for y, x in zip(*lv.shop_interior.nonzero()) if int(lv.shop_type[y, x]) > 0})
        best = None
        for stype in shop_types:
            cands = self.sell_price_id_candidates(stype)
            high_val = [c for c in cands if c[0].category in (nh.SCROLL_CLASS, nh.RING_CLASS, nh.WAND_CLASS, nh.TOOL_CLASS)]
            if len(cands) < 2 and not high_val:
                continue
            st_free = free & (lv.shop_type == stype)
            if not st_free.any():
                continue
            pts = list(zip(*st_free.nonzero()))
            # Prefer reachable points when not currently blocked by refused_doors
            if not self._top_digging_tools():
                pts = [(int(y), int(x)) for y, x in pts if 0 <= dis[y, x] <= 28]
            else:
                # Approximate distance by Chebyshev to nearest shop interior tile
                pts = [(int(y), int(x)) for y, x in pts if max(abs(int(y) - int(bl.y)), abs(int(x) - int(bl.x))) <= 25]
            if not pts:
                continue
            ty, tx = min(pts, key=lambda p: (dis[p] if dis[p] >= 0 else 999, abs(p[0] - bl.y) + abs(p[1] - bl.x)))
            score = len(cands) * 10 + len(high_val) * 15 - (abs(ty - int(bl.y)) + abs(tx - int(bl.x)))
            if best is None or score > best[0]:
                best = (score, ty, tx, stype)
        return (best[1], best[2], best[3]) if best is not None else None

    def execute_walk_in_shop_visit(self, target: Tuple[Any, ...]) -> bool:
        """Walk into a mapped or refused shop (stashing pick-axe in bag or at doorway), batch sell-ID + sweep + buy."""
        ty, tx, stype = target[0], target[1], target[2]
        explicit_drop = target[3] if len(target) >= 4 else None
        door_pos = target[4] if len(target) >= 5 else None
        a = self.agent
        inv = a.inventory
        lv = a.current_level()
        lkey = lv.key()
        self._shop_walk_in_tried.add(lkey)
        dig_tools = self._top_digging_tools()

        bag_stashed = False
        drop_pos = None
        dropped_any = False
        try:
            if dig_tools:
                bag = self._find_safe_stash_bag()
                if bag is not None and self._stash_dig_tools_in_bag(bag):
                    bag_stashed = True
                else:
                    drop_pos = explicit_drop if explicit_drop is not None else self._find_shop_drop_tile(lv, a.bfs())
                    if drop_pos is None:
                        return False
                    self._shop_doorstep_tried.add(lkey)
                    dy, dx = drop_pos
                    if (a.blstats.y, a.blstats.x) != (dy, dx):
                        a.go_to(dy, dx)
                    if a.current_level() is not lv or (a.blstats.y, a.blstats.x) != (dy, dx):
                        return False
                    dig_now = self._top_digging_tools()
                    if dig_now:
                        a.log(f'ITEM_ECON doorstep drop {[i.text for i in dig_now]} at {(dy, dx)} for sell-ID visit')
                        inv.drop(dig_now)
                        inv.items.update(force=True)
                        dropped_any = True
                    if self._top_digging_tools():
                        return False

            # Step through doorway if this was a refused shop so NetHack greets us & maps shop_interior/shop_type!
            if door_pos is not None:
                try:
                    a.go_to(door_pos[0], door_pos[1])
                except Exception:
                    return False
                if a.current_level() is not lv:
                    return False
            # Now step onto an interior floor square (not right on top of the shopkeeper!)
            if not lv.shop_interior[a.blstats.y, a.blstats.x]:
                dis2 = a.bfs()
                # Prefer a reachable empty interior tile away from the door; fallback to `(ty, tx)`
                cand_tile = None
                if lv.shop_interior.any():
                    doors = utils.isin(lv.objects, G.DOORS) | lv.intact_doors
                    near_door = np.zeros_like(lv.shop_interior)
                    for ddy, ddx in zip(*doors.nonzero()):
                        near_door[max(0, ddy - 1):ddy + 2, max(0, ddx - 1):ddx + 2] = True
                    free_in = lv.shop_interior & (lv.item_count == 0) & ~near_door & (dis2 >= 0)
                    if free_in.any():
                        cand_tile = min(zip(*free_in.nonzero()), key=lambda p: dis2[p])
                    else:
                        any_in = lv.shop_interior & (dis2 >= 0)
                        if any_in.any():
                            cand_tile = min(zip(*any_in.nonzero()), key=lambda p: dis2[p])
                dest_y, dest_x = (int(cand_tile[0]), int(cand_tile[1])) if cand_tile is not None else (int(ty), int(tx))
                try:
                    a.go_to(dest_y, dest_x)
                except Exception:
                    return False
            if a.current_level() is not lv or not lv.shop_interior[a.blstats.y, a.blstats.x]:
                return False

            # 1. Sweep all adjacent shop shelf prices at 0 game turns!
            self.quote_all_adjacent_shop_tiles()
            # 2. Batch sell-price-ID up to 6 carried items on a clean empty shop square!
            cur_stype = int(lv.shop_type[a.blstats.y, a.blstats.x]) or stype
            did_any = False
            if cur_stype > 0 and lv.item_count[a.blstats.y, a.blstats.x] == 0:
                for _ in range(6):
                    if a.current_level() is not lv or not lv.shop_interior[a.blstats.y, a.blstats.x]:
                        break
                    if a.hostile_near(3) or getattr(a, '_shop_debt', False):
                        break
                    cands = self.sell_price_id_candidates(cur_stype)
                    if not cands:
                        break
                    econ_item, econ_tkey, econ_inst_key = cands[0]
                    prompts = inv._sell_test(econ_item)
                    self.record_sell_test_result(
                        econ_item, prompts, cur_stype,
                        tkey=econ_tkey, inst_key=econ_inst_key,
                    )
                    inv.get_items_below_me()
                    mine = [i for i in (inv.items_below_me or ()) if i.shop_status == Item.NOT_SHOP]
                    if mine:
                        inv.pickup(mine)
                    inv.items.update(force=True)
                    did_any = True
            # 3. While already inside, buy up to 3 positive-EV Target Kit upgrades!
            for _ in range(3):
                if a.current_level() is not lv or not lv.shop_interior[a.blstats.y, a.blstats.x]:
                    break
                plan = self.select_shop_purchase()
                if plan is None:
                    break
                if not self._buy_one_at_tile(plan[1], plan[2], plan[3], lv):
                    break
                did_any = True
            return did_any
        except Exception:
            return False
        finally:
            if bag_stashed:
                self._restore_bagged_dig_tools()
            elif dropped_any and drop_pos is not None and a.current_level() is lv:
                dy, dx = drop_pos
                try:
                    if (a.blstats.y, a.blstats.x) != (dy, dx):
                        a.go_to(dy, dx)
                    if a.current_level() is lv and (a.blstats.y, a.blstats.x) == (dy, dx):
                        inv.get_items_below_me()
                        for it in list(inv.items_below_me or ()):
                            if it.shop_status == Item.NOT_SHOP and any(
                                o.name in ('pick-axe', 'dwarvish mattock') for o in it.objs
                            ):
                                inv.pickup(it)
                        inv.items.update(force=True)
                except Exception:
                    pass

    # ---- Hook 5: Exact Bayesian Scroll-Read Unlock & IDMENU VoI Targeting ----

    def scroll_safe_from_destroy_armor(self, scroll: Any, *, stack_copies: int = 1) -> bool:
        """True iff `scroll` is safe to read while wearing armor.

        Under `price_id`+ (or `zero_churn` post-grind):
          - Any scroll whose exact Bayesian support excludes `destroy armor`
            (e.g., price-ID'd to `20/50/60/80 zm`!) is 100% safe.
          - Any scroll stack of `>= 3` copies outside Sokoban (`P(identify) >= 0.55`,
            `P(destroy armor) <= 0.015`) when `identify` is not yet discovered is
            also unlocked (massive positive EV vs 1.1% risk).
        """
        if not price_id_enabled(self.agent, mode=self.mode):
            return False
        self.flush_deferred_beliefs()
        post = self.tracker.posterior(scroll, stack_copies=stack_copies)
        p_da = post.get('destroy armor', 0.0)
        if p_da <= 0.0:
            return True
        # Outside Sokoban before identify is discovered:
        #   - v5: stack >= 2 (exact objects.c: P(identify|2)=44.07%, P(destroy armor|2)=2.75%)
        #   - v4/v3/v2/zero_churn: stack >= 3 (P(identify|3)=69.65%, P(destroy armor|3)=1.09%)
        id_obj = O.from_name('identify', nh.SCROLL_CLASS)
        if (id_obj not in self.agent.inventory.item_manager.object_to_glyph
                and self.agent.current_level().dungeon_number != Level.SOKOBAN):
            if self.mode == 'v5':
                if stack_copies >= 2 and p_da <= 0.030 and post.get('identify', 0.0) >= 0.40:
                    return True
            elif stack_copies >= 3 and p_da <= 0.015 and post.get('identify', 0.0) >= 0.55:
                return True
        return False

    _HIGH_VOI_MAGIC_ARMOR: FrozenSet[str] = frozenset((
        'speed boots', 'water walking boots', 'jumping boots',
        'gauntlets of power', 'gauntlets of dexterity',
        'cloak of magic resistance', 'cloak of displacement', 'cloak of protection',
        'helm of brilliance', 'helm of telepathy',
    ))
    _HIGH_VOI_TOOLS: FrozenSet[str] = frozenset((
        'magic lamp', 'bag of holding',
    ))

    def is_high_voi_id_candidate(self, item: Any) -> bool:
        """True iff `item` warrants triggering a known `scroll of identify`."""
        if item.is_unambiguous():
            return False
        cat = item.category
        if cat in (nh.RING_CLASS, nh.WAND_CLASS, nh.AMULET_CLASS, nh.POTION_CLASS, nh.SCROLL_CLASS):
            return True
        if cat == nh.TOOL_CLASS:
            return bool({o.name for o in (item.objs or ())} & self._HIGH_VOI_TOOLS)
        if cat == nh.ARMOR_CLASS and not getattr(item, 'equipped', False):
            return bool({o.name for o in (item.objs or ())} & self._HIGH_VOI_MAGIC_ARMOR)
        return False

    def scroll_stack_copies(self, scroll: Any) -> int:
        if not scroll.glyphs:
            return int(getattr(scroll, 'count', 1) or 1)
        g = scroll.glyphs[0]
        return sum(
            int(getattr(j, 'count', 1) or 1)
            for j in flatten_items(self.agent.inventory.items)
            if j.category == nh.SCROLL_CLASS and j.glyphs and j.glyphs[0] == g
        )

    def identify_menu_choice(self, listed_letters: Set[str]) -> Optional[str]:
        """Rank listed `IDMENU` candidates by exact Bayesian Value of Information (VoI)."""
        if not idmenu_voi_enabled(self.agent, mode=self.mode):
            return None
        self.flush_deferred_beliefs()
        a = self.agent
        state = build_hero_economy_state(a)
        best: Optional[Tuple[float, str]] = None
        for it in a.inventory.items:
            try:
                let = a.inventory.items.get_letter(it)
            except Exception:
                continue
            if let not in listed_letters:
                continue
            copies = self.scroll_stack_copies(it) if it.category == nh.SCROLL_CLASS else int(it.count or 1)
            voi = TargetKitStrategy.identify_voi(it, state, self.tracker, stack_copies=copies)
            if best is None or voi > best[0]:
                best = (voi, let)
        if best is not None and best[0] > 0.0:
            return best[1]
        return None

    # ---- Hook 6: Per-Instance Altar BUC-Testing & Lightweight Magic Armor Collection ----

    def altar_untested_items(self) -> List[Any]:
        """Per-instance unknown-BUC droppable items worth altar BUC-testing (`do.c:271-296`)."""
        if not altar_buc_enabled(self.agent, mode=self.mode):
            return []
        self.flush_deferred_beliefs()
        a = self.agent
        out = []
        prio_cat = {
            nh.ARMOR_CLASS: 0, nh.AMULET_CLASS: 1, nh.RING_CLASS: 2,
            nh.TOOL_CLASS: 3, nh.SCROLL_CLASS: 4, nh.POTION_CLASS: 5,
            nh.WAND_CLASS: 6,
        }
        if self.mode not in ('v2', 'v3', 'baseline'):
            prio_cat[nh.WEAPON_CLASS] = 7
        for it in flatten_items(a.inventory.items):
            if not it.can_be_dropped_from_inventory() or it.category == nh.COIN_CLASS:
                continue
            if it.shop_status != Item.NOT_SHOP:
                continue
            if getattr(it, 'buc_seen', False):
                continue
            # Weapons/wands with known modifier/uses are implicitly uncursed (`objnam.c:1025-1045`)
            if it.category == nh.WEAPON_CLASS and it.modifier is not None:
                continue
            if it.category == nh.WAND_CLASS and Item.parse_charge_counts(it.uses) is not None:
                continue
            # Never drop an already-identified scroll of scare monster (pickup turns it to dust!)
            if it.category == nh.SCROLL_CLASS and it.is_unambiguous() and it.object.name == 'scare monster':
                continue
            # Skip low-value plain tools (whistles/mirrors/tin openers) on altar trips
            if self.mode in ('v2', 'v3', 'baseline') and it.category == nh.TOOL_CLASS:
                if it.is_unambiguous() and it.object.name not in (
                    'bag of holding', 'oilskin sack', 'unicorn horn', 'magic lamp', 'magic marker', 'blindfold', 'towel'
                ):
                    continue
            # Prioritize gear, accessories, and consumables; skip plain food/rocks/gems unless needed
            if it.category not in prio_cat:
                continue
            let = ''
            try:
                if it in a.inventory.items.all_items:
                    let = a.inventory.items.get_letter(it)
            except Exception:
                pass
            sig = (it.glyphs[0] if it.glyphs else -1, let, it.text or '')
            if sig in self._altar_tested_instances:
                continue
            out.append((prio_cat[it.category], it, sig))
        out.sort(key=lambda r: r[0])
        return [(r[1], r[2]) for r in out]

    def should_altar_trip(self, min_dist: int, econ_pairs: Sequence[Tuple[Any, Any]]) -> bool:
        """Batch & distance gate preventing low-EV cross-level altar backtracking."""
        if not econ_pairs:
            return False
        if self.mode not in ('v2', 'v3', 'baseline'):
            return True
        if min_dist <= 0:
            return True  # already standing on the altar: free 1-turn drop/pickup!
        lkey = self.agent.current_level().key()
        if self._altar_trip_count.get(lkey, 0) >= 2:
            return False
        if min_dist <= 2:
            return True
        max_d = 15 if self.mode == 'baseline' else 12
        if min_dist > max_d:
            return False
        # Medium distance: require at least 1 high-EV gear/accessory item OR >=3-4 untested consumables
        has_high_ev = any(
            it.category in (nh.ARMOR_CLASS, nh.AMULET_CLASS, nh.RING_CLASS, nh.TOOL_CLASS)
            for it, _ in econ_pairs
        )
        min_cons = 4 if self.mode == 'baseline' else 3
        return has_high_ev or len(econ_pairs) >= min_cons

    def record_altar_trip(self) -> None:
        lkey = self.agent.current_level().key()
        self._altar_trip_count[lkey] = self._altar_trip_count.get(lkey, 0) + 1

    def mark_altar_tested(self, sigs: Iterable[Tuple[int, str, str]]) -> None:
        self._altar_tested_instances.update(sigs)

    def should_collect_unid_magic_armor(self, item: Any) -> bool:
        """True iff `item` is lightweight unidentified magic armor worth carrying to altar/ID."""
        if self.mode == 'v3' or not altar_buc_enabled(self.agent, mode=self.mode):
            return False
        if self.mode in ('v2', 'baseline') and is_in_sokoban(self.agent):
            return False
        if not item.is_armor() or item.is_unambiguous() or item.equipped:
            return False
        if item.shop_status != Item.NOT_SHOP or item.status == Item.CURSED:
            return False
        # Exclude conical hats (100% dunce cap / cornuthaum — useless for Valkyrie!)
        names = {o.name for o in item.objs}
        if names <= HAZARD_ARMOR:
            return False
        slot = int(item.objs[0].sub)
        if slot not in COLLECTIBLE_MAGIC_ARMOR_SLOTS:
            return False
        wt = item.unit_weight(with_content=False)
        if wt > 35:
            return False
        if self.mode in ('v2', 'baseline'):
            inv = self.agent.inventory.items
            if inv.total_weight + wt > 480:
                return False
            cap = 2 if self.mode == 'baseline' else 1
            carried_unid_ma = sum(
                1 for i in flatten_items(inv)
                if i is not item and i.is_armor() and not i.is_unambiguous() and not i.equipped
                and int(i.objs[0].sub) in COLLECTIBLE_MAGIC_ARMOR_SLOTS
            )
            if carried_unid_ma >= cap:
                return False
        return True

    # ---- Hook 7: Smart Bayesian `QUAFF_TEST` Conservation & Sokoban Calm Deployment ----

    def allow_blind_quaff_test(self, potion: Any) -> bool:
        """Exact NetHack 3.6.7 `objects.c` Bayesian guard on blind `QUAFF_TEST`."""
        if not quaff_guard_enabled(self.agent, mode=self.mode):
            return True
        if not potion.glyphs:
            return True
        g = potion.glyphs[0]
        copies = sum(
            int(getattr(j, 'count', 1) or 1)
            for j in flatten_items(self.agent.inventory.items)
            if j.category == nh.POTION_CLASS and j.glyphs and j.glyphs[0] == g
        )
        post = self.tracker.posterior(potion, stack_copies=copies)
        if self.mode == 'baseline':
            # Exact objects.c potion tiers:
            #   100zm (healing/extra healing/restore ability/sleeping/confusion/hallu): SAFE on Elbereth -> ALLOW!
            #   200zm (polymorph destroys armor! + full healing/speed): BLOCK while armored or singleton FH/speed!
            #   250zm (acid/oil): BLOCK!
            #   50zm  (sickness/booze/juice/see invis): BLOCK if sickness possible without poison res or unicorn horn!
            #   300zm (paralysis/gain level/gain ability): BLOCK singleton / high paralysis risk without free action!
            a = self.agent
            # Exact objects.c + shk.c: unpriced P(polymorph)=1.09%, 200zm quote ({150,200}) P=3.0%, 267zm ({200}) P=8.1%
            wearing_armor = any(i.is_armor() and i.equipped for i in a.inventory.items)
            if wearing_armor and post.get('polymorph', 0.0) >= 0.025:
                return False
            if post.get('acid', 0.0) >= 0.15:
                return False
            has_uhorn = any(
                i.category == nh.TOOL_CLASS and i.is_unambiguous() and i.object.name == 'unicorn horn'
                and i.status != Item.CURSED
                for i in flatten_items(a.inventory.items)
            )
            _known_intr_fn = getattr(a.character, 'known_passive_intrinsics', None)
            known_intr = _known_intr_fn() if callable(_known_intr_fn) else set()
            has_pois = bool(
                'poison resistance' in known_intr
                or getattr(a.character.prop, 'poison_resistance', False)
                or any(
                    i.equipped and i.is_unambiguous() and i.object.name in ('amulet versus poison', 'poison resistance')
                    for i in a.inventory.items
                )
            )
            if not (has_pois or has_uhorn) and post.get('sickness', 0.0) >= 0.15:
                return False
            if copies == 1 and (post.get('full healing', 0.0) + post.get('speed', 0.0)) >= 0.30:
                return False
            has_fa = any(
                i.category == nh.RING_CLASS and i.equipped and i.is_unambiguous() and i.object.name == 'free action'
                for i in a.inventory.items
            )
            if not has_fa and post.get('paralysis', 0.0) >= 0.25 and (
                copies == 1 or a.blstats.hitpoints < 0.9 * a.blstats.max_hitpoints
            ):
                return False
            return True
        # Legacy experimental modes
        p_nasty = sum(post.get(n, 0.0) for n in ('paralysis', 'sickness', 'acid', 'polymorph', 'blindness'))
        if p_nasty >= 0.25:
            return False
        p_precious = sum(post.get(n, 0.0) for n in ('full healing', 'gain level', 'speed', 'extra healing'))
        if copies == 1 and p_precious >= 0.25:
            return False
        return True

    def allow_soko_calm_items(self) -> bool:
        """Enable safe calm-turn deployment inside Sokoban 4:4..4:1."""
        return pack_deploy_enabled(self.agent, mode=self.mode)

    _GOOD_AMULET_ORDER: Tuple[str, ...] = (
        'amulet of reflection',
        'amulet of life saving',
        'amulet of ESP',
        'amulet versus poison',
    )

    def select_known_amulet_to_wear(self) -> Optional[Any]:
        """Select highest-priority unambiguously known non-cursed amulet when neck is empty."""
        if not soko_equip_enabled(self.agent, mode=self.mode):
            return None
        a = self.agent
        if a.character.prop.polymorph:
            return None
        if any(i.category == nh.AMULET_CLASS and i.equipped for i in a.inventory.items):
            return None
        best = None
        for it in flatten_items(a.inventory.items):
            if it.category != nh.AMULET_CLASS or it.equipped or not it.is_unambiguous():
                continue
            if it.shop_status != Item.NOT_SHOP:
                continue
            if it.status == Item.CURSED or 'cursed' in (it.text or '').replace('uncursed', ''):
                continue
            g = it.glyphs[0] if it.glyphs else -1
            if g in self._rejected_amulet_glyphs:
                continue
            nm = it.object.name
            if nm not in self._GOOD_AMULET_ORDER:
                continue
            prio = self._GOOD_AMULET_ORDER.index(nm)
            if best is None or prio < best[0]:
                best = (prio, it)
        return best[1] if best is not None else None

    def mark_amulet_rejected(self, amulet: Any) -> None:
        if amulet.glyphs:
            self._rejected_amulet_glyphs.add(amulet.glyphs[0])

    def select_known_ring_to_wear(self, gl: Any) -> Optional[Any]:
        """Select highest-priority unambiguously known non-cursed good ring (zero blind trials)."""
        if not soko_equip_enabled(self.agent, mode=self.mode):
            return None
        a = self.agent
        if a.character.prop.polymorph or a.hands_welded():
            return None
        gloves = a.inventory.items.gloves
        if gloves is not None and (gloves.status == Item.CURSED or 'cursed' in (gloves.text or '').replace('uncursed', '')):
            return None
        worn = [i for i in a.inventory.items if i.category == nh.RING_CLASS and i.equipped]
        if len(worn) >= 2:
            return None
        worn_names = {i.object.name for i in worn if i.is_unambiguous()}
        all_rings = [
            i for i in flatten_items(a.inventory.items)
            if i.category == nh.RING_CLASS and not i.equipped and i.is_unambiguous()
            and i.shop_status == Item.NOT_SHOP
            and i.status != Item.CURSED and 'cursed' not in (i.text or '').replace('uncursed', '')
            and not (i.glyphs and i.glyphs[0] in getattr(gl, '_ring_rejected', ()))
        ]
        if not all_rings:
            return None
        cands = gl._known_ring_candidates(all_rings, worn_names)
        if not cands:
            return None
        return min(cands, key=lambda c: c[0])[1]

    def select_soko_safe_scroll(self, worn_over_limit: bool = False) -> Optional[Tuple[Any, str]]:
        """Pick an unidentified scroll proven 100% in `SAFE_SCROLL_NAMES` (`<=80 zm`).

        Zero risk of earth (boulders), teleport, destroy armor, create monster, fire,
        punishment, or amnesia: ONLY {identify, light, enchant weapon, blank paper,
        enchant armor, remove curse, mail} narrowed via exact shop price-ID.
        Under `v2`, fires in BOTH `FIND_SOKOBAN`+ AND Sokoban (even in corridors!).
        """
        if not soko_equip_enabled(self.agent, mode=self.mode):
            return None
        if self.mode not in ('v2', 'v3', 'v4', 'v5', 'v6', 'baseline') and not is_in_sokoban(self.agent):
            return None
        self.flush_deferred_beliefs()
        a = self.agent
        bl = a.blstats
        if bl.hitpoints < 0.85 * bl.max_hitpoints:
            return None
        wep = a.inventory.items.main_hand
        wep_over = bool(wep is not None and wep.is_weapon() and wep.modifier is not None and wep.modifier >= 6)
        best = None
        for it in flatten_items(a.inventory.items):
            if it.category != nh.SCROLL_CLASS or it.is_unambiguous() or it.shop_status != Item.NOT_SHOP:
                continue
            txt = it.text or ''
            if 'labeled' not in txt:
                continue
            if it.status == Item.CURSED or 'cursed' in txt.replace('uncursed', ''):
                continue
            look = txt.split(' (')[0].split(' ', 1)[-1]
            if look in self._soko_read_labels:
                continue
            names = {o.name for o in (it.objs or ())}
            t_names = {o.name for o in self.tracker.candidates(it)}
            eff = names & t_names if (names and t_names) else (names or t_names)
            if not eff or not (eff <= SAFE_SCROLL_NAMES):
                continue
            if 'enchant armor' in eff and worn_over_limit:
                continue
            if 'enchant weapon' in eff and wep_over:
                continue
            # Prefer 20zm (identify) > 80zm (enchant armor/remove curse) > 60zm (enchant weapon) > 50zm (light)
            if 'identify' in eff:
                prio = 0
            elif 'enchant armor' in eff or 'remove curse' in eff:
                prio = 1
            elif 'enchant weapon' in eff:
                prio = 2
            else:
                prio = 3
            key = (prio, -int(it.count or 1))
            if best is None or key < best[0]:
                best = (key, it, look)
        return (best[1], best[2]) if best is not None else None

    def mark_soko_scroll_read(self, look: str) -> None:
        self._soko_read_labels.add(look)

    def select_soko_engrave_wand(self) -> Optional[Any]:
        """Select one un-engraved unidentified wand to engrave-ID on a clean Sokoban floor tile.

        `wand_engrave_identify()` only runs inside `item_management_strategy`, which is bypassed
        while `solve_sokoban_strategy` drives Sokoban 4:4..4:1 — leaving Sokoban floor wands
        unidentified right before the 4:1 zoo. Strict zero-churn: ONLY inside Sokoban when calm,
        clean empty floor/stair tile, never overwriting Elbereth, 1-turn engrave-ID per wand.
        """
        if self.mode == 'baseline':
            # Under 'baseline', engrave-ID Sokoban wands ONLY on 4:1 (zero boulder-push interference on 4:4..4:2!)
            if self.agent.current_level().key() != (Level.SOKOBAN, 1):
                return None
        elif self.mode not in ('soko_stack3', 'v6') or not is_in_sokoban(self.agent):
            return None
        a = self.agent
        bl = a.blstats
        lv = a.current_level()
        if (a.character.prop.polymorph or a.character.prop.blind or a.hands_welded()
                or not a.can_engrave() or bl.hitpoints < 0.7 * bl.max_hitpoints):
            return None
        if lv.objects[bl.y, bl.x] not in (G.FLOOR | G.STAIR_UP | G.STAIR_DOWN):
            return None
        if lv.item_count[bl.y, bl.x] > 0:
            return None
        if 'elbereth' in (a.inventory.engraving_below_me or '').lower():
            return None
        tkey = (lv.key(), int(bl.y), int(bl.x))
        if self._soko_engrave_bad_tiles.get(tkey, -1) > int(bl.time):
            return None
        im = a.inventory.item_manager
        engraved = getattr(im, '_already_engraved_glyphs', set())
        for it in a.inventory.items:
            if it.category != nh.WAND_CLASS or it.is_unambiguous() or it.shop_status != Item.NOT_SHOP:
                continue
            if not it.glyphs or len(it.glyphs) != 1 or it.glyphs[0] in engraved:
                continue
            if it.comment == 'EMPT' or a.inventory.is_known_empty(it):
                continue
            if callable(getattr(it, 'has_known_empty_charges', None)) and it.has_known_empty_charges():
                continue
            return it
        return None

    def mark_soko_engrave_tile_blocked(self) -> None:
        a = self.agent
        tkey = (a.current_level().key(), int(a.blstats.y), int(a.blstats.x))
        self._soko_engrave_bad_tiles[tkey] = int(a.blstats.time) + 200


def get_controller(agent: Any) -> Optional[ItemEconomyController]:
    """Return or lazily construct the per-agent `ItemEconomyController` when active."""
    mode = current_mode()
    if not mode:
        return None
    if getattr(getattr(agent, 'inventory', None), 'item_manager', None) is None:
        return None
    ctrl = getattr(agent, '_item_economy_ctrl', None)
    if ctrl is None or ctrl.mode != mode:
        ctrl = agent._item_economy_ctrl = ItemEconomyController(agent, mode=mode)
    return ctrl
