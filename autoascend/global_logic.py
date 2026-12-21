from enum import IntEnum, auto

import os
import json
import re
import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A

from . import objects as O
from . import soko_solver
from . import utils
from . import jf_config
from . import power
from . import castle_power
from .character import Character
from .dive_logic import DiveLogic
from .food_excursion import FoodExcursion
from .exceptions import AgentChangeStrategy, AgentFinished, AgentPanic
from .glyph import Hunger, G, MON, SS
from .item import Item, flatten_items
from .item.enchantment import armor_enchantment_targets
from .item.hunger import STAPLES as _HUNGER_STAPLES
from .item.item_priority_base import ItemPriorityBase
from . import item_values as _item_values
from .equipment_policy import blocked_by_cursed_armor as _blocked_by_cursed_armor
from .level import Level
from .strategy import Strategy
from .calm_ownership import migrated, legacy_allowed, recovery_ready

_BOH_OBJ = O.from_name('bag of holding')
_HEAL_POTION_OBJS = frozenset((
    O.from_name('healing', nh.POTION_CLASS),
    O.from_name('extra healing', nh.POTION_CLASS),
    O.from_name('full healing', nh.POTION_CLASS),
))
_LICHEN_MON_ID = MON.id_from_name('lichen')
_LICHEN_CNUTRIT = MON.permonst(_LICHEN_MON_ID + nh.GLYPH_MON_OFF).cnutrit
_LIZARD_MON_ID = MON.from_name('lizard') - nh.GLYPH_MON_OFF
_SPLIT_READY_NAMES = frozenset((
    'sleep', 'striking', 'cold', 'fire', 'lightning', 'magic missile', 'digging', 'teleportation',
    'healing', 'extra healing', 'full healing',
))
_BOH_LIKE_NAMES = frozenset(('bag of holding', 'oilskin sack'))
_HORN_RANK_MAP = {Item.BLESSED: 0, Item.UNCURSED: 1, Item.UNKNOWN: 2, Item.CURSED: 3}
_RANGED_KEEP_ROLES = frozenset((Character.RANGER, Character.ROGUE, Character.SAMURAI, Character.TOURIST))
_CANCELLATION_WAND_OBJ = O.from_name('cancellation', nh.WAND_CLASS)
_SPLIT_CATS_1 = frozenset((nh.POTION_CLASS, nh.RING_CLASS, nh.AMULET_CLASS, nh.WAND_CLASS, nh.SCROLL_CLASS, nh.TOOL_CLASS))
_SPLIT_CATS_2 = frozenset((nh.WEAPON_CLASS, nh.ARMOR_CLASS, nh.TOOL_CLASS, nh.FOOD_CLASS, nh.GEM_CLASS,
                           nh.AMULET_CLASS, nh.RING_CLASS, nh.POTION_CLASS, nh.SCROLL_CLASS, nh.SPBOOK_CLASS, nh.WAND_CLASS))


class ItemPriority(ItemPriorityBase):
    MAX_NUMBER_OF_ITEMS = 26 * 2 - 1  # + coin slot, one slot should be left for item arranging
    def __init__(self, agent):
        self.agent = agent
        self._take_sacrificial_corpses = False
        self._drop_gold_till_turn = -float('inf')
        self._split_cache = {}

    def split(self, items, forced_items, weight_capacity):
        if self._take_sacrificial_corpses or len(items) + len(forced_items) > 80:
            return super().split(items, forced_items, weight_capacity)
        ag = self.agent
        bl = ag.blstats
        gl = ag.global_logic
        ch = ag.character
        inv = ag.inventory
        it = inv.items
        dive = getattr(gl, 'dive', None)
        here_shop = bool(jf_config.SHOP_RULES and ag.current_level().shop[bl.y, bl.x])
        sk = getattr(ch, 'skill_levels', None)
        sk_b = sk.tobytes() if hasattr(sk, 'tobytes') else (tuple(sk) if sk is not None else None)
        pet_ok = getattr(ag, '_pet_ok', None)
        buc_r = getattr(ag, '_item_buc_receipts', None)
        ep_intr = None
        if jf_config.SHARED_ARMOR_POLICY is True:
            getter = getattr(ch, 'known_passive_intrinsics', None)
            ep_intr = frozenset(getter()) if callable(getter) else None
        key = (
            weight_capacity,
            gl.milestone,
            bool(dive.diving) if dive is not None else False,
            bool(dive.keep_digging_tool()) if dive is not None else False,
            bool(dive.mattock_digger()) if dive is not None else False,
            bool(getattr(ag, '_boh_cursed', False)),
            self._drop_gold_till_turn < bl.time,
            here_shop,
            tuple(id(x) for x in inv.items_below_me) if here_shop else (),
            ch.role,
            ch.alignment,
            int(bl.strength),
            int(bl.strength_percentage),
            int(bl.dexterity),
            int(bl.experience_level),
            int(bl.dungeon_number) == Level.SOKOBAN,
            int(bl.carrying_capacity) == 0,
            sk_b,
            os.environ.get("JF_SOKO_ROCKS") == "1",
            os.environ.get("JF_ARMOR_RISK") == "1",
            id(getattr(it, 'main_hand', None)),
            id(getattr(it, 'suit', None)),
            id(getattr(it, 'cloak', None)),
            tuple(getattr(it, 'all_letters', ())),
            frozenset(pet_ok) if pet_ok else (),
            (len(buc_r), int(bl.time)) if buc_r else None,
            ep_intr,
            tuple(
                (id(x), x.status, x.equipped, x.shop_status, x.count, x.modifier, x.text,
                 x.dmg_bonus, x.to_hit_bonus, tuple(x.objs), getattr(x, 'buc_seen', False),
                 x.monster_id, x.content is not None, x.glyphs[0] if x.glyphs else None)
                for x in items
            ),
            tuple(
                (id(x), x.status, x.equipped, x.shop_status, x.count, x.modifier, x.text,
                 x.dmg_bonus, x.to_hit_bonus, tuple(x.objs), getattr(x, 'buc_seen', False),
                 x.monster_id, x.content is not None, x.glyphs[0] if x.glyphs else None)
                for x in forced_items
            ),
        )
        hit = self._split_cache.get(key)
        if hit is not None:
            return {k: list(v) for k, v in hit.items()}
        res = super().split(items, forced_items, weight_capacity)
        if len(self._split_cache) >= 16:
            self._split_cache.clear()
        self._split_cache[key] = {k: list(v) for k, v in res.items()}
        return res

    _GOAL_NAMES = frozenset(('unicorn horn', 'magic marker', 'magic lamp', 'bag of holding', 'oilskin sack',
                             'amulet of life saving', 'amulet of reflection', 'amulet of ESP', 'amulet versus poison',
                             'slow digestion', 'free action', 'levitation', 'teleport control', 'conflict',
                             'poison resistance', 'regeneration', 'blindfold', 'towel', 'lizard corpse'))
    _GOAL_WANDS = frozenset(('digging', 'sleep', 'teleportation', 'cold', 'fire', 'lightning', 'wishing', 'striking',
                             'magic missile', 'speed monster'))

    @staticmethod
    def early_food_density(item):
        """Known staples and nonrotting lichen, using public type/weight only."""
        if item.is_corpse() and item.monster_id == _LICHEN_MON_ID:
            return _LICHEN_CNUTRIT / max(item.unit_weight(), 1)
        if item.is_food() and not item.is_corpse() and item.is_unambiguous() and item.object.name in _HUNGER_STAPLES:
            return item.nutrition_per_weight()
        return None

    def _split(self, items, forced_items, weight_capacity):
        remaining_weight = weight_capacity
        ret_inv = {}
        for item in forced_items:
            remaining_weight -= item.weight()
            ret_inv[item] = item.count

        ret_bag = {}
        bag = None
        use_boh = False

        _ready = _SPLIT_READY_NAMES

        def add_item(item, count=None, to_bag=False):
            nonlocal ret_inv, ret_bag, remaining_weight
            assert isinstance(item, Item)
            # (2026-10-09) ITEM_USE: fight/escape items stay in the main pack -- out of a bag they cost turns we don't
            # have mid-fight (iusm1: the bot tried to zap a wand that sat in its bag)
            if to_bag and jf_config.ITEM_USE and item.is_unambiguous() and item.objs[0].name in _ready and \
                    item.category in (nh.WAND_CLASS, nh.POTION_CLASS, nh.SCROLL_CLASS):
                to_bag = False
            if to_bag and bag is not None and item is not bag:
                ret = ret_bag
            else:
                ret = ret_inv

            if remaining_weight < 0 or \
                    (ret is ret_inv and len(ret) >= ItemPriority.MAX_NUMBER_OF_ITEMS):  # TODO: coin slot
                return

            how_many_already_total = ret_inv.get(item, 0) + ret_bag.get(item, 0)
            how_many_already = ret.get(item, 0)
            unit_weight = item.unit_weight(with_content=False)
            # weightless items (e.g. wraith corpses) would make this an infinite count
            # mkobj.c:1436-1452: compare bag allocations against compressed
            # capacity. Blessed known holding bags quarter, uncursed halve.
            # Per-addition ceiling remains conservative across rounding groups.
            compression = (4 if bag.is_unambiguous() and bag.object.name == 'bag of holding'
                           and bag.status == Item.BLESSED else 2) if ret is ret_bag and use_boh else 1
            max_to_add = item.count if unit_weight <= 0 else int(remaining_weight * compression // unit_weight)
            if count is not None:
                max_to_add = min(max_to_add, count)
            ret[item] = min(item.count, how_many_already_total + max_to_add) - (how_many_already_total - how_many_already)
            w = item.unit_weight(with_content=False) * (ret[item] - how_many_already)
            if compression > 1:
                w = (w + compression - 1) // compression
            remaining_weight -= w

        # Early survival food precedes discretionary loot. Equipped/nondroppable
        # items were allocated above; arrange_items drops displaced gear before pickup.
        if self.agent.global_logic.milestone <= Milestone.SOLVE_SOKOBAN and not self.agent.global_logic.dive.diving:
            for item in items:
                if item.equipped:
                    add_item(item)
            # Preserve denser staple food instead of exchanging an800nutrition
            # ration for a200nutrition lichen (objects.c:779; monst.c lichen).
            early_food = [(self.early_food_density(item), item) for item in items]
            for density, item in sorted((x for x in early_food if x[0] is not None), key=lambda x: -x[0]):
                add_item(item)

        boh = _BOH_OBJ
        boh_on = jf_config.BAG_OF_HOLDING and not getattr(self.agent, '_boh_cursed', False)
        for item in items:
            if item.is_container() and item.status in (Item.UNCURSED, Item.BLESSED) and item.objs[0].desc == 'bag':
                if boh_on and (item.is_unambiguous() and item.object == boh or
                               all(o.name in _BOH_LIKE_NAMES for o in item.objs)):
                    bag = item  # the bag of holding wins over a sack
                elif bag is None:
                    bag = item  # TODO: select the best
        if bag is not None:
            add_item(bag)
        # (2026-10-10) price-ID'd (100 zm, so not a sack) and not a bag of tricks (looted without a bite): a bag of
        # holding 4 times in 5 (objects.c probs 20 vs oilskin sack 5); an oilskin sack only gets our weight model wrong
        boh_like = bag is not None and all(o.name in _BOH_LIKE_NAMES for o in bag.objs)
        use_boh = boh_on and bag is not None and (boh_like or (bag.is_unambiguous() and bag.object == boh))

        def boh_ok(item):
            """BAG_OF_HOLDING: identified potions/scrolls/wands that are safe in the bag (pickup.c mbag_explodes:
            cancellation, bags of holding and tricks blow it up) and not needed in a hurry."""
            if not use_boh or not item.is_unambiguous() or item.equipped or item.is_container():
                return False
            name = item.object.name
            _econ_pd_bag = False
            if jf_config.ITEM_ECONOMY_MODE:
                from .item_economy import pack_deploy_enabled as _econ_pd_bag_fn
                _econ_pd_bag = _econ_pd_bag_fn(self.agent)
            if item.category == nh.POTION_CLASS:
                if _econ_pd_bag and name == 'speed':
                    return False
                return name not in ('healing', 'extra healing', 'full healing')
            if item.category == nh.SCROLL_CLASS:
                if _econ_pd_bag and name == 'scare monster':
                    return False
                return name not in ('teleportation', 'remove curse')
            if item.category == nh.WAND_CLASS:
                if _econ_pd_bag and name in ('striking', 'teleportation'):
                    return False
                return name not in ('cancellation', 'digging', 'sleep') and not item.is_offensive_usable_wand()
            return False

        if self._drop_gold_till_turn < self.agent.blstats.time:
            here_shop = jf_config.SHOP_RULES and self.agent.current_level().shop[self.agent.blstats.y, self.agent.blstats.x]
            for item in items:
                if item.category == nh.COIN_CLASS:
                    # SHOP_RULES (shk.c): gold on a shop floor is the shopkeeper's -- picking it up is debt ('Your debt
                    # increases by 1 zorkmid.  $ - a gold piece.' in dev12 before the Kops came)
                    if here_shop and item in self.agent.inventory.items_below_me:
                        continue
                    add_item(item)

        blocked_armor = []
        for allow_unknown_status in [False, True]:
            item = self.agent.inventory.get_best_melee_weapon(items=forced_items + items,
                                                              allow_unknown_status=allow_unknown_status)
            if item is not None:
                add_item(item)

            # TOOL_KEEP_FIRST: the digging tool before the armor set (a splint mail pushed a pick-axe out)
            dive_ = getattr(self.agent.global_logic, 'dive', None)
            if jf_config.TOOL_KEEP_FIRST and not allow_unknown_status and dive_ is not None and \
                    dive_.keep_digging_tool():
                tool = dive_.best_digging_tool(forced_items + items)
                if tool is not None:
                    add_item(tool)

            no_shield = dive_ is not None and dive_.mattock_digger()
            for item in self.agent.inventory.get_best_armorset(items=forced_items + items,
                                                               allow_unknown_status=allow_unknown_status):
                if item is not None and not (no_shield and getattr(item.objs[0], 'sub', None) == O.ARM_SHIELD):
                    if jf_config.PACK_DEFER_BLOCKED_ARMOR and not item.equipped:
                        if _blocked_by_cursed_armor(self.agent, item):
                            # do_wear.c:2371-2384,2467-2495: known cursed
                            # incumbents/layers prevent this transition. Later
                            # ordinary allocations may still retain the spare.
                            if item not in blocked_armor:
                                blocked_armor.append(item)
                            continue
                    add_item(item)

        # the dive digs down with a pick-axe: keep one (the tour drops them for lighter loot)
        dive = getattr(self.agent.global_logic, 'dive', None)
        if dive is not None and dive.keep_digging_tool():
            tool = dive.best_digging_tool(forced_items + items)
            if tool is not None:
                add_item(tool)

        # power: boots that may be levitation or water walking boots, for the Castle's moat (never worn before)
        if jf_config.KEEP_MAGIC_BOOTS:
            for item in sorted(items, key=lambda i: i.unit_weight(with_content=False)):
                if power.is_passage_boots(item) and not item.equipped:
                    add_item(item)

        is_ranged_role = self.agent.character.role in _RANGED_KEEP_ROLES
        for item in items:
            if item.is_unambiguous():
                if item.object in _HEAL_POTION_OBJS:
                    add_item(item)

                if is_ranged_role and (item.is_launcher() or item.is_fired_projectile()):
                    add_item(item)

        if self.agent.character.alignment == Character.LAWFUL:
            for item in sorted(filter(lambda i: i.objs[0].name == 'long sword', items),
                               key=lambda i: -utils.calc_dps(*self.agent.character.get_melee_bonus(i))):
                add_item(item)
                break

        if ((jf_config.MINES_LAMP_V1 or self.agent.global_logic._mines_prog_active())
                and self.agent.global_logic.milestone <= Milestone.SOLVE_SOKOBAN):
            from .mines_progression import is_lamp_item, lamp_priority_key
            lamps = [i for i in items if is_lamp_item(i) and i.status != Item.CURSED
                     and i.shop_status == Item.NOT_SHOP]
            if lamps:
                lamps.sort(key=lamp_priority_key, reverse=True)
                add_item(lamps[0], count=1)

        # power (KEEP_POTIONS): in 23 of 90 base games potion types were dropped for good, mostly for daggers
        # and the dive's pick-axe/mattock (the pack is full: plate mail 450 + tool 100-120). Each unknown potion
        # is levitation 4.6% of the time, the likeliest Castle passage. While diving (digging, few fights):
        # food first, then the passage candidates, then the thrown weapons.
        if jf_config.KEEP_POTIONS and dive is not None and dive.diving:
            for item in sorted(filter(lambda i: i.is_food() and not i.is_corpse(), items),
                               key=lambda x: -x.nutrition_per_weight() - 1000 * (x.objs[0].name == 'sprig of wolfsbane')):
                add_item(item)
            for item in sorted(filter(power.is_passage_candidate, items),
                               key=lambda i: i.unit_weight(with_content=False)):
                add_item(item)

        # (2026-10-09, docs/item_goals.md #1) GOAL_KEEP: goal items ahead of daggers and food -- disc102/103 lost a
        # carried unicorn horn in 37 of 72 runs, a wand of digging in 30 of 85 (no drop logged, pack full of daggers)
        if jf_config.GOAL_KEEP:
            # (2026-10-10) item_values.VALUE: one strategic-value table decides what the pack keeps first -- everything
            # scored >= 6 (horn, digging, healing, enchant scrolls, good rings/amulets...), highest value first, ahead
            # of daggers and food
            keep = [(_item_values.value(i), i) for i in items]
            deferred_gear = []
            armor_seen = {i.object.name for i, n in ret_inv.items() if n and i.is_armor() and i.is_unambiguous()}
            horns_kept = sum(n for i, n in ret_inv.items() if i.is_unambiguous() and i.object.name == 'unicorn horn')
            def goal_key(t):
                v, item = t
                horn_rank = (_HORN_RANK_MAP.get(item.status, 2)
                             if jf_config.GOAL_DUPLICATES_AFTER_FOOD and item.is_unambiguous() and item.object.name == 'unicorn horn' else 0)
                return (-v, item.unit_weight(with_content=False), horn_rank)
            for v, item in sorted((t for t in keep if t[0] >= 6), key=goal_key):
                if item.is_corpse() and v < 8:
                    continue      # corpses rot; only the lizard is kept here (lichens go with the food reserve)
                if jf_config.GOAL_DUPLICATES_AFTER_FOOD and item.is_unambiguous():
                    if item.object.name == 'unicorn horn' and not ret_inv.get(item, 0):
                        if horns_kept >= 2:
                            deferred_gear.append(item)
                            continue
                        add_item(item, count=min(item.count, 2 - horns_kept))
                        horns_kept += ret_inv.get(item, 0)
                        if ret_inv.get(item, 0) < item.count:
                            deferred_gear.append(item)
                        continue
                    if item.is_armor() and item.object.name in armor_seen and not ret_inv.get(item, 0):
                        deferred_gear.append(item)
                        continue
                add_item(item)
                if item.is_armor() and item.is_unambiguous() and ret_inv.get(item, 0):
                    armor_seen.add(item.object.name)
        thrown_left = jf_config.GOAL_DAGGER_CAP if jf_config.GOAL_KEEP else None
        for item in sorted(filter(lambda i: i.is_thrown_projectile(), items),
                           key=lambda i: -utils.calc_dps(*self.agent.character.get_ranged_bonus(None, i))):
            if thrown_left is None:
                add_item(item)
            elif thrown_left > 0:
                add_item(item, count=min(item.count, thrown_left))
                thrown_left -= min(item.count, thrown_left)
        # (ours) JF_SOKO_ROCKS: up to 8 plain rocks as Sokoban ammo (NetHack wiki: 'get stones from the main dungeon
        # if you have nothing else'); only identified 'rock' -- a gray stone may be a loadstone. OFF by default:
        # carried rocks became fight2's ranged weapon everywhere (soko33: 8 entered vs 14, early deaths to orcs)
        if os.environ.get("JF_SOKO_ROCKS") == "1" and self.agent.global_logic.milestone <= Milestone.SOLVE_SOKOBAN:
            for item in filter(lambda i: i.is_unambiguous() and i.objs[0].name == 'rock', items):
                add_item(item, count=min(item.count, 8))

        for item in sorted(filter(lambda i: i.is_food() and not i.is_corpse(), items),
                           key=lambda x: -x.nutrition_per_weight() - 1000 * (x.objs[0].name == 'sprig of wolfsbane')):
            add_item(item)

        # Lichen corpses never rot (NetHack 3.6.7 src/eat.c:52-53).
        # Use the normal food weight/slot budget, not LICHEN_RESERVE as a collection cap.
        for item in items:
            if item.is_corpse() and item.monster_id == _LICHEN_MON_ID:
                add_item(item)

        if jf_config.KEEP_LIZARD:
            # (2026-10-09, doctrine audit gap 2) one lizard corpse is always kept: the stoning cure
            liz = next((i for i in items if i.is_corpse() and i.monster_id == _LIZARD_MON_ID), None)
            if liz is not None:
                add_item(liz, count=1)

        if jf_config.LICHEN_RESERVE:
            # a never-rotting food reserve (lichen, lizard corpses) for the Weak spells before a safe prayer
            # (agent.reserve_corpse): eaten by eat_from_inventory, like found rations
            left = jf_config.LICHEN_RESERVE
            for item in filter(lambda i: i.is_corpse() and i.monster_id in self.agent.RESERVE_CORPSE_IDS, items):
                if left <= 0:
                    break
                add_item(item, count=left)
                left -= min(item.count, left)

        if jf_config.GOAL_KEEP and jf_config.GOAL_DUPLICATES_AFTER_FOOD:
            for item in deferred_gear:
                add_item(item)  # keep useful spares if capacity remains after food
            if deferred_gear and not getattr(self.agent, '_duplicate_goal_logged', False):
                self.agent.log('PACK deferred surplus goal gear until after food: ' +
                               '; '.join(i.text for i in deferred_gear))
                self.agent._duplicate_goal_logged = True

        for item in blocked_armor:
            add_item(item)  # future spare, after strategic resources and food

        if self._take_sacrificial_corpses:
            for item in filter(self.agent.global_logic.can_sacrify, items):
                add_item(item)

        # TODO: take nh.COIN_CLASS once shopping is implemented.
        # You have to drop all coins not to be attacked by a vault guard

        sorted_by_weight = sorted(items, key=lambda i: i.unit_weight(with_content=False))
        for item in sorted_by_weight:
            if item.category in _SPLIT_CATS_1:
                if (not isinstance(item.objs[0], O.Container) or not item.is_chest()) and \
                        not item.is_possible_container():
                    to_bag = _CANCELLATION_WAND_OBJ not in item.objs and \
                             not item.is_offensive_usable_wand()
                    to_bag = to_bag and boh_ok(item)
                    if (jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_PARALYSIS_DROP_V1) \
                            and not to_bag and item.category == nh.POTION_CLASS \
                            and item.is_unambiguous() and item.object.name == 'paralysis' \
                            and item.shop_status == Item.NOT_SHOP:
                        continue  # Never carry loose potion of paralysis in main pack where fire boils it (s039)
                    if not item.is_container():  # remove condition to pick up bags
                        add_item(item, to_bag=to_bag)

        for item in sorted_by_weight:
            if item.category in _SPLIT_CATS_2 and not isinstance(item.objs[0], O.Container) and not item.is_corpse():
                if item.status == Item.UNKNOWN:
                    if (jf_config.SOKO_LOCAL_ROCKS or jf_config.SOKO_AMMO_HOARD_V2) and item.is_unambiguous() and item.object.name == 'rock':
                        continue  # The bounded reserve below owns even unknown-BUC plain rocks.
                    to_bag = _CANCELLATION_WAND_OBJ not in item.objs and \
                             not item.is_offensive_usable_wand()
                    to_bag = to_bag and boh_ok(item)
                    if (jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_PARALYSIS_DROP_V1) \
                            and not to_bag and item.category == nh.POTION_CLASS \
                            and item.is_unambiguous() and item.object.name == 'paralysis' \
                            and item.shop_status == Item.NOT_SHOP:
                        continue
                    if not item.is_container():  # remove condition to pick up bags
                        add_item(item, to_bag=to_bag)

        if jf_config.ITEM_ECONOMY_MODE:
            from .item_economy import altar_buc_enabled, get_controller as _get_econ_ctrl
            if altar_buc_enabled(self.agent):
                _econ_sp = _get_econ_ctrl(self.agent)
                if _econ_sp is not None:
                    for item in sorted_by_weight:
                        if _econ_sp.should_collect_unid_magic_armor(item):
                            add_item(item, count=1)

        # The old global JF_SOKO_ROCKS experiment changed early combat. Keep
        # this reserve inside Sokoban and allocate it LAST, never over food or
        # escape equipment. zap.c:4740-4743 creates usable plain-rock fragments.
        if (jf_config.SOKO_LOCAL_ROCKS or jf_config.SOKO_AMMO_HOARD_V2) and self.agent.blstats.dungeon_number == Level.SOKOBAN and \
                self.agent.global_logic.milestone <= Milestone.SOLVE_SOKOBAN:
            rocks = [i for i in items if i.is_unambiguous() and i.object.name == 'rock' and
                     i.shop_status == Item.NOT_SHOP]
            held = sum(n for i, n in ret_inv.items() if i.is_thrown_projectile() or
                       (i.is_unambiguous() and i.object.name == 'rock'))
            target_total = 12 if jf_config.SOKO_AMMO_HOARD_V2 else 8
            left = min(8, max(0, target_total - held))
            for item in rocks:
                if left <= 0:
                    break
                before = ret_inv.get(item, 0)
                add_item(item, count=min(left, item.count - before))
                left -= ret_inv.get(item, 0) - before

        r = {None: [ret_inv.get(item, 0) for item in items]}
        if bag is not None:
            r[bag] = [ret_bag.get(item, 0) for item in items]
        for item in items:
            if item.is_container() and item is not bag and ret_inv.get(item, 0) != 0:
                r[item] = [0 for _ in items]
        return r


class Milestone(IntEnum):
    BE_ON_FIRST_LEVEL = auto()
    FIND_GNOMISH_MINES = auto()
    # FIND_LIGHT_GNOMISH_MINES = auto()
    # FARM_LIGHT_GNOMISH_MINES = auto()
    FIND_MINETOWN = auto()
    FIND_SOKOBAN = auto()
    SOLVE_SOKOBAN = auto()
    FIND_MINES_END = auto()
    GO_DOWN = auto() # TODO




class GlobalLogic:
    def __init__(self, agent):
        self.agent = agent
        self.milestone = Milestone(1)
        self.step_completion_log = {}  # Milestone -> (step, turn)

        self.item_priority = ItemPriority(self.agent)

        self.oracle_level = None
        self.minetown_level = None

        self._got_artifact = False
        self._milestone_since = {}   # milestone -> turn it began (jf_config.MINES_SEARCH_TURNS)
        self._stall_anchor = None    # (level key, (y, x), turn, milestone) the tour has kept close to
        self._pick_trip_start = None
        self._pick_trip_done = False
        self.mines_not_found = False

        self.dive = DiveLogic(agent)
        self.food_excursion = FoodExcursion(self)
        self._ring_rejected = set()   # per game (the class-level set leaked rejections between games in a worker)

    def _get_mines_prog(self):
        ctrl = self.__dict__.get('_mines_prog_ctrl')
        if ctrl is None:
            from .mines_progression import MinesProgressionController
            ctrl = MinesProgressionController(self)
            self._mines_prog_ctrl = ctrl
        return ctrl

    def _mines_prog_active(self) -> bool:
        return bool(jf_config.MINETOWN_EARLY_PROG_V1 and self._get_mines_prog().is_mines_trip_active())

    def _soko_budget_expired(self, since):
        """(ours) JF_SOKO_IDLE_BUDGET: the solve budget counts idle turns only -- while boulders still move, keep
        solving (w4s 216 games: 16 hit the 8000-turn budget mid-solve, several on the top level, then spent
        3000-7000 turns failing to walk back out past their own boulders). Out after 2000 turns without a push
        (and the normal budget spent), or at 25000 total."""
        t = self.agent.blstats.time
        if jf_config.SOKO_DROP_ELIM_V13 and self.agent.current_level().key() == (Level.SOKOBAN, 1):
            if callable(getattr(self.agent, '_soko_top_solved', None)) and self.agent._soko_top_solved():
                return False
            return t - since > 60000
        if jf_config.SOKO_41_NO_BUDGET_QUIT_V1 and getattr(self.agent.current_level(), 'dungeon_number', None) == Level.SOKOBAN:
            return t - since > 30000
        cap = int(os.environ.get("JF_SOKO_SOLVE_TURNS", 8000))
        # (2026-09-29) the top level holds the prize and comes last: 3 of 6 sok3 games that reached it quit on the budget.
        # There, allow SOKO_TOP_EXTRA more turns while pushes still happen (last push < 2000 turns ago)
        if self.agent.current_level().key() == (Level.SOKOBAN, 1) and (
                t - max(since, getattr(self, '_soko_last_push_t', since)) < 2000 or
                (jf_config.SOKO_SOLVE_RECOVERY_V2 and self.agent._soko_top_solved())):
            cap += jf_config.SOKO_TOP_EXTRA
        if (jf_config.SOKO_WAND_CONSERVE_V1
                and self.agent.current_level().key() == (Level.SOKOBAN, 1)
                and self.agent._soko_top_solved()):
            return t - since > max(cap, 25000)
        if os.environ.get("JF_SOKO_IDLE_BUDGET") == "1":
            last = max(since, getattr(self, '_soko_last_push_t', since))
            if jf_config.SOKO_SOLVE_RECOVERY_V2 and self.agent._soko_top_solved():
                return t - since > max(cap, 25000)
            return (t - since > cap and t - last > 2000) or t - since > 25000
        return t - since > cap

    def _soko_budget_out(self):
        if not getattr(self, '_soko_budget_hit', False):
            self._soko_budget_hit = True
            self.agent.log(f'SOKO DROP {self.agent.current_level().key()} reason=solve budget')
        return True

    def _soko_return_check(self):
        """(ours) JF_SOKO_RETURN: Sokoban left unfinished (a dropped level, the solve budget) -> once, at XL
        JF_SOKO_RETURN_XL and no deeper than JF_SOKO_RETURN_MAXDL, stop the dive and go back to finish it
        (the top level's prize: an amulet of reflection or a bag of holding)."""
        if not getattr(self.agent, '_env_soko_return', False) or getattr(self, '_soko_returned', False):
            return
        if self.milestone < Milestone.FIND_MINES_END or \
                not (getattr(self, '_soko_dropped', None) or getattr(self, '_soko_budget_hit', False)):
            return
        bl = self.agent.blstats
        lv = self.agent.current_level()
        if bl.experience_level < int(os.environ.get("JF_SOKO_RETURN_XL", 12)) or \
                bl.depth > int(os.environ.get("JF_SOKO_RETURN_MAXDL", 16)) or \
                lv.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES) or self.dive.rescue:
            return
        self._soko_returned = True
        self.agent.log(f'SOKO RETURN at XL {bl.experience_level} Dlvl {bl.depth}: going back to finish Sokoban '
                       f'(dropped {sorted(getattr(self, "_soko_dropped", set()))})')
        self.milestone = Milestone.FIND_SOKOBAN
        self.dive.diving = False
        self._stall_anchor = None
        self._soko_stall_retries = 0
        self._soko_budget_hit = False
        for k in (Milestone.FIND_SOKOBAN, Milestone.SOLVE_SOKOBAN):
            self._milestone_since.pop(k, None)
        old_blocks = len(self.__dict__.get('_bh_block', {}))
        if old_blocks:
            self.agent.log(f'SOKO RETURN resets {old_blocks} old blocked-push ages and bounded shot budgets')
        for attr in ('_soko_push_tries', '_soko_waits', '_soko_lr_fails', '_bh_block', '_bh_zapped'):
            self.__dict__.pop(attr, None)
        # This is the single, bounded return with potentially new equipment.
        # Old wall-clock ages/shot budgets must not instantly abandon the same
        # push after thousands of turns elsewhere. Preserve peaceful refusals.
        self._bh_thrown = {k: v for k, v in self.__dict__.get('_bh_thrown', {}).items() if v >= 99}

    def update(self):
        self.dive.update()
        self._soko_return_check()

        if not self.agent.character.prop.hallu:
            # (ours) JF_SOKO_FIND: the Oracle's level also announces itself by sound (sounds.c dosounds, oracle
            # branch) or by its centre's fountains, long before the Oracle herself is in view
            lv = self.agent.current_level()
            if getattr(self.agent, '_env_soko_find', False) and self.oracle_level is None and \
                    lv.dungeon_number == Level.DUNGEONS_OF_DOOM and 5 <= lv.level_number <= 9 and \
                    (any(t in (self.agent.message or '') for t in ('a strange wind', 'convulsive ravings',
                                                                  'snoring snakes', 'No more woodchucks', 'a loud ZOT'))
                     or int(utils.isin(lv.objects, G.FOUNTAIN).sum()) >= 4):
                self.oracle_level = lv.key()
                self.agent.log(f'SOKO Oracle level identified: {lv.key()}')
            if utils.isin(self.agent.glyphs, G.ORACLE).any():
                if self.oracle_level is None:
                    self.oracle_level = self.agent.current_level().key()
                elif self.oracle_level != self.agent.current_level().key():
                    self.oracle_level = self.agent.current_level().key()   # (ours) a real sighting overrides a guess

            if self.agent.current_level().dungeon_number == Level.GNOMISH_MINES and \
                    utils.isin(self.agent.glyphs, G.SHOPKEEPER).any():
                if self.minetown_level is None:
                    self.minetown_level = self.agent.current_level().key()
                elif jf_config.MINETOWN_EARLY_PROG_V1:
                    self.minetown_level = self.agent.current_level().key()
                else:
                    assert self.minetown_level == self.agent.current_level().key()
            if jf_config.MINETOWN_EARLY_PROG_V1:
                self._get_mines_prog().on_step_update()


    def _stop_after_soko(self):
        """(2026-09-30) JF_STOP_AFTER_SOKO=1 (dev runs only): end the game once the tour is past Sokoban -- the funnel
        runs don't need the dive, and it doubled their length. #quit, then answer the prompts."""
        if os.environ.get("JF_STOP_AFTER_SOKO") != "1" or self.milestone <= Milestone.SOLVE_SOKOBAN or \
                getattr(self, '_stopping', False):
            return
        self._stopping = True
        self.agent.log(f'STOP after Sokoban (JF_STOP_AFTER_SOKO): quitting at milestone {self.milestone.name}')
        try:
            with self.agent.atom_operation():
                self.agent.step(A.Command.QUIT)
                for _ in range(6):
                    m = (self.agent.single_message or '') + (self.agent.message or '')
                    if 'Really quit' in m:
                        self.agent.step('y')
                    elif 'possessions identified' in m or 'DYWYPI' in m:
                        self.agent.step('q')
                    else:
                        self.agent.step(A.Command.ESC)
        except Exception as e:  # noqa: BLE001 -- the episode is over
            self.agent.log(f'STOP: {type(e).__name__}')

    def _stuck_quit(self):
        """(2026-10-10) STUCK_QUIT: a game stuck on one level for STUCK_QUIT_TURNS turns is lost (disc122 s11135 walled itself
        in on Sokoban's bottom level and searched 1.28M turns -- slow digestion meant it never starved), and it held every
        batch for ~40 minutes. #quit it."""
        if not jf_config.STUCK_QUIT_TURNS or getattr(self, '_stopping', False):
            return
        # continuous time on this level since we last arrived (dive.turns_on_level counts from the FIRST visit:
        # disc128 quit 29/396 games the moment a dive walked back onto Dlvl 2-3 it had first seen 30000 turns earlier)
        key, t = self.agent.current_level().key(), self.agent.blstats.time
        if getattr(self, '_stuck_key', None) != key:
            self._stuck_key, self._stuck_since = key, t
            return
        if t - self._stuck_since < jf_config.STUCK_QUIT_TURNS:
            return
        self._stopping = True
        self.agent.log(f'STUCK quit: {t - self._stuck_since} turns on {key}')
        try:
            with self.agent.atom_operation():
                self.agent.step(A.Command.QUIT)
                for _ in range(6):
                    m = (self.agent.single_message or '') + (self.agent.message or '')
                    if 'Really quit' in m:
                        self.agent.step('y')
                    elif 'possessions identified' in m or 'DYWYPI' in m:
                        self.agent.step('q')
                    else:
                        self.agent.step(A.Command.ESC)
        except Exception as e:  # noqa: BLE001 -- the episode is over
            self.agent.log(f'STUCK quit: {type(e).__name__}')

    @utils.debug_log('soko_rocks')
    @Strategy.wrap
    def soko_rocks(self):
        """Pick only an approved underfoot fragment/projectile reserve; never detour."""
        agent = self.agent
        bl = agent.blstats
        inv = agent.inventory
        v2 = bool(jf_config.SOKO_AMMO_HOARD_V2)
        if not (jf_config.SOKO_LOCAL_ROCKS or v2) or bl.dungeon_number != Level.SOKOBAN or \
                self.milestone > Milestone.SOLVE_SOKOBAN or \
                (bl.hitpoints * 4 < bl.max_hitpoints * 3 if v2 else bl.hitpoints != bl.max_hitpoints) or \
                (bl.hunger_state > Hunger.HUNGRY if v2 else bl.hunger_state > Hunger.NOT_HUNGRY) or \
                bl.prop_mask or bl.carrying_capacity or \
                agent.character.prop.polymorph or any(agent._observation['misc']):
            yield False
        below = inv.items_below_me or []
        rocks = [i for i in below if i.is_unambiguous() and
                 (i.object.name == 'rock' or (v2 and i.is_thrown_projectile())) and
                 i.shop_status == Item.NOT_SHOP and not inv.dropped_here(i)]
        if not rocks or any(i.category == nh.FOOD_CLASS and i.shop_status == Item.NOT_SHOP for i in below):
            yield False
        mt = agent.monster_tracker
        for y in range(max(0, int(bl.y)-1), min(agent.glyphs.shape[0], int(bl.y)+2)):
            for x in range(max(0, int(bl.x)-1), min(agent.glyphs.shape[1], int(bl.x)+2)):
                if mt.monster_mask[y, x] and not mt.peaceful_monster_mask[y, x]:
                    glyph = agent.glyphs[y, x]
                    if not MON.is_monster(glyph) or MON.permonst(glyph).mmove > 3:
                        yield False
        forced = [i for i in flatten_items(inv.items) if not inv._droppable(i)]
        free = [i for i in flatten_items(inv.items) if inv._droppable(i)]
        pool = free + rocks
        split = self.item_priority.split(pool, forced, agent.character.carrying_capacity)
        counts = split[None][len(free):]
        chosen = [(i, int(n)) for i, n in zip(rocks, counts) if n > 0]
        if not chosen:
            yield False
        if jf_config.SOKO_STALL_FEYE_FIX_V1:
            rtries = self.__dict__.setdefault('_soko_rocks_tries', {})
            rk = (agent.current_level().key(), int(bl.y), int(bl.x))
            if rtries.get(rk, 0) >= 3:
                yield False
        yield True
        if jf_config.SOKO_STALL_FEYE_FIX_V1:
            rtries[rk] = rtries.get(rk, 0) + 1
        agent.log(f'SOKO local ammo reserve: pickup {[(i.object.name, n) for i, n in chosen]} after food/gear priority')
        inv.pickup([i for i, _ in chosen], counts=[n for _, n in chosen])

    @utils.debug_log('soko_food')
    @Strategy.wrap
    def soko_food(self):
        """SOKO_GATHER: walk to and pick up non-corpse food lying in Sokoban (David: 'there's usually food in sok').
        Food only: the full gather_items (dev103) ping-ponged with the solver on soko1 for 1500 turns (s10324: off ->
        prize, on -> stall). Each square is tried at most twice."""
        agent = self.agent
        lv = agent.current_level()
        tries = self.__dict__.setdefault('_soko_food_tries', {})
        dis = agent.bfs()
        here = (int(agent.blstats.y), int(agent.blstats.x))
        holes = set(getattr(lv, 'soko_holes', ()) or ())
        cand = []
        for y, x in zip(*((lv.item_count != 0) & (dis >= 0) & ~lv.shop_interior).nonzero()):
            q = (int(y), int(x))
            if q in holes or tries.get((lv.key(), q), 0) >= 2 or int(agent.glyphs[q]) in G.BOULDER:
                continue
            if any(i.is_glob() for i in lv.items[q]):
                skipped = self.__dict__.setdefault('_soko_glob_skipped', set())
                if (lv.key(), q) not in skipped:
                    skipped.add((lv.key(), q))
                    agent.log(f'FOOD SAFETY skipping Sokoban glob at {q}: freshness unknown')
            if any(i.category == nh.FOOD_CLASS and i.objs and not i.is_glob() and 'corpse' not in i.objs[0].name and
                   not agent.inventory.dropped_here(i, q) for i in lv.items[q]):
                cand.append(q)
        if not cand:
            yield False
        yield True
        q = min(cand, key=lambda c: dis[c])
        tries[(lv.key(), q)] = tries.get((lv.key(), q), 0) + 1
        if q != here:
            agent.go_to(*q)
        if (int(agent.blstats.y), int(agent.blstats.x)) == q:
            food = [i for i in agent.inventory.items_below_me if i.category == nh.FOOD_CLASS and i.objs and
                    not i.is_glob() and 'corpse' not in i.objs[0].name]
            if food:
                agent.log(f'SOKO_GATHER picking up {[i.text for i in food]}')
                agent.inventory.pickup(food)
                tries[(lv.key(), q)] = 2

    @utils.debug_log('soko_blind_wait')
    @Strategy.wrap
    def soko_blind_wait(self):
        """SOKO_BLIND_WAIT (2026-09-30): blinded in Sokoban (not by our own blindfold) -- engrave Elbereth once on this
        square (engraving works blind; we just can't read it back) and wait the blindness out instead of fighting
        what we can't see. dbg149 s10347: a yellow light blinded it in the top-level zoo, it hit an unseen black
        pudding ('It divides as you hit it!') and fell 83 -> 34 HP in ten turns, then died."""
        agent = self.agent
        bl = agent.blstats
        if not jf_config.SOKO_BLIND_WAIT or not agent.character.prop.blind or \
                agent.current_level().dungeon_number != Level.SOKOBAN or \
                any(i.equipped and i.objs and i.objs[0].name in ('blindfold', 'towel') for i in agent.inventory.items):
            yield False
        # only while nothing is hurting us: under attack (or below half HP) the fight / prayer / last resort decide --
        # dbg150 s10336 searched at 3 HP while a giant rat and a large kobold killed it
        hurt = agent._hurt_recently(2) if hasattr(agent, '_hurt_recently') else False
        if hurt or bl.hitpoints < 0.5 * bl.max_hitpoints or agent.hostile_near(1):
            yield False
        yield True
        here = (agent.current_level().key(), int(bl.y), int(bl.x))
        if getattr(self, '_blind_engraved', None) != here and agent.can_engrave():
            agent.log(f'SOKO_BLIND_WAIT blind at {here[1:]}, hp {bl.hitpoints}/{bl.max_hitpoints}: Elbereth, then waiting')
            self._blind_engraved = here
            try:
                agent.engrave('Elbereth')
            except (AgentPanic, AssertionError):
                agent.search()
            return
        agent.search(3)

    @utils.debug_log('soko_top_retreat')
    @Strategy.wrap
    def soko_top_retreat(self):
        """SOKO_TOP_RETREAT (see solve_sokoban_strategy): on the top level at low HP, down the stairs to the solved
        level below. A survival preempt beside retreat_upstairs: the fight logic runs before the solver at low HP
        (dbg137: the solver-side version never fired)."""
        agent = self.agent
        bl = agent.blstats
        lv0 = agent.current_level()
        lv0_key = lv0.key()
        in_lower_soko = (jf_config.SOKO_LOWER_COMBAT_V1 and lv0_key[0] == Level.SOKOBAN
                         and lv0_key[1] in (2, 3, 4))
        if self.milestone != Milestone.SOLVE_SOKOBAN or (lv0_key != (Level.SOKOBAN, 1) and not in_lower_soko):
            yield False
        if in_lower_soko:
            if (bl.time >= getattr(self, '_soko_stair_escape_until', -1)
                    and not agent.character.prop.polymorph
                    and bl.carrying_capacity < 4):
                from .glyph.monflag import M2_STALK
                y0, x0 = int(bl.y), int(bl.x)
                vis_h = [m for m in agent.get_visible_monsters()
                         if not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
                near4 = [m for m in vis_h if max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 4]
                near3 = [m for m in near4 if max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 3]
                adj = [m for m in near3 if utils.adjacent((int(m[1]), int(m[2])), (y0, x0))]
                stalker_adj = any(getattr(m[3], 'mflags2', 0) & M2_STALK for m in adj)
                fast_adj = any(getattr(m[3], 'mmove', 12) > 12 for m in adj)
                post_hp_pray = (agent.last_prayer_turn is not None
                                and 0 <= int(bl.time) - int(agent.last_prayer_turn) <= 30
                                and bl.hitpoints * 10 < bl.max_hitpoints * 6)
                elb_futile = (any(self.dive._ignores_elbereth(m[3]) for m in near3)
                              or agent.character.prop.blind
                              or not agent.can_engrave()
                              or agent.elbereth_blocked())
                losing_futile = (agent.losing_fight() and elb_futile
                                 and bl.hitpoints * 2 < bl.max_hitpoints)
                if near4 and not stalker_adj and not fast_adj and (post_hp_pray or losing_futile):
                    dis = agent.bfs()
                    downs = [(int(y), int(x)) for y, x in zip(*utils.isin(lv0.objects, G.STAIR_DOWN).nonzero())
                             if 0 <= dis[y, x] <= 8]
                    if downs:
                        q = min(downs, key=lambda c: dis[c])
                        yield True
                        reason = 'post_pray' if post_hp_pray else 'losing_elb_futile'
                        agent.log(f'SOKO_LOWER_COMBAT stair escape on {lv0.key()} to {q} (dist={int(dis[q])}) '
                                  f'hp={bl.hitpoints}/{bl.max_hitpoints} reason={reason}')
                        try:
                            if (y0, x0) != q:
                                agent.go_to(*q)
                            if (int(agent.blstats.y), int(agent.blstats.x)) == q:
                                prev_dlev = int(lv0_key[1])
                                self._soko_stair_escape_until = int(agent.blstats.time) + 50
                                agent.move('>')
                                if prev_dlev < 4:
                                    self._soko_heal_below = agent.blstats.time
                                    self._soko_heal_below_lv = (Level.SOKOBAN, prev_dlev + 1)
                        except (AgentPanic, AssertionError):
                            agent.search()
                        return
            yield False
        if (jf_config.SOKO_TOP_STAIR_ESCAPE
                and bl.time >= getattr(self, '_soko_stair_escape_until', -1)
                and not agent.character.prop.polymorph and not agent.character.prop.blind
                and bl.carrying_capacity < 4
                and lv0.objects[bl.y, bl.x] in G.STAIR_DOWN):
            # NetHack 3.6.7 mondata.c:930-945, dog.c:590: only adjacent M2_STALK followers
            # follow across stairs. Standing on > on 4:1 while losing or crowded by a cube
            # lets the hero reset onto the solved 4:2 floor instead of stepping into a corner.
            from .glyph.monflag import M2_STALK
            y0, x0 = int(bl.y), int(bl.x)
            near2 = [m for m in agent.get_visible_monsters()
                     if max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 2
                     and not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
            adj = [m for m in near2 if utils.adjacent((int(m[1]), int(m[2])), (y0, x0))]
            stalker_adj = any(getattr(m[3], 'mflags2', 0) & M2_STALK for m in adj)
            cube_near = any(m[3].mname == 'gelatinous cube' for m in near2)
            cube_adj = any(m[3].mname == 'gelatinous cube' for m in adj)
            corner_pressure = cube_near and len(near2) >= 2 and (cube_adj or bl.hitpoints * 20 < bl.max_hitpoints * 17)
            if near2 and not stalker_adj and (agent.losing_fight() or corner_pressure):
                yield True
                self._soko_stair_escape_until = int(bl.time) + 50
                agent.log(f'SOKO_TOP_STAIR_ESCAPE descending > at {(y0, x0)} hp {bl.hitpoints}/{bl.max_hitpoints} '
                          f'near2={[m[3].mname for m in near2]}')
                try:
                    agent.move('>')
                    self._soko_heal_below = agent.blstats.time
                except (AgentPanic, AssertionError):
                    agent.search()
                return
        if (jf_config.SOKO_41_COMBAT_FIX_V1
                and bl.time >= getattr(self, '_soko_stair_escape_until', -1)
                and not agent.character.prop.polymorph and not agent.character.prop.blind
                and bl.carrying_capacity < 4
                and (not agent.is_safe_to_pray(500)
                     or (jf_config.SOKO_41_SAFE_RETREAT_V1 and agent.losing_fight()
                         and bl.hitpoints * 20 < bl.max_hitpoints * 11))
                and (not jf_config.SOKO_H2H_BUGFIX_V1 or bl.hitpoints * 20 < bl.max_hitpoints * 17)
                and (agent.losing_fight() or bl.hitpoints * 20 < bl.max_hitpoints * 9)):
            from .glyph.monflag import M2_STALK
            y0, x0 = int(bl.y), int(bl.x)
            vis_h = [m for m in agent.get_visible_monsters()
                     if not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
            adj = [m for m in vis_h if utils.adjacent((int(m[1]), int(m[2])), (y0, x0))]
            stalker_adj = any(getattr(m[3], 'mflags2', 0) & M2_STALK for m in adj)
            fast_adj = any(getattr(m[3], 'mmove', 12) > 12 for m in adj)
            fast_near = (
                jf_config.SOKO_H2H_BUGFIX_V1
                and any(getattr(m[3], 'mmove', 12) > 12
                        and max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 4 for m in vis_h)
            )
            if vis_h and not stalker_adj and not fast_adj:
                dis = agent.bfs()
                max_d = 1 if fast_near else 12
                downs = [(int(y), int(x)) for y, x in zip(*utils.isin(lv0.objects, G.STAIR_DOWN).nonzero())
                         if 0 <= dis[y, x] <= max_d]
                if downs:
                    q = min(downs, key=lambda c: dis[c])
                    yield True
                    agent.log(f'SOKO_41_COMBAT stair escape to {q} (dist={int(dis[q])}) '
                              f'hp={bl.hitpoints}/{bl.max_hitpoints} no_pray=True')
                    try:
                        if (y0, x0) != q:
                            agent.go_to(*q)
                        if (int(agent.blstats.y), int(agent.blstats.x)) == q:
                            self._soko_stair_escape_until = int(agent.blstats.time) + 50
                            agent.move('>')
                            self._soko_heal_below = agent.blstats.time
                    except (AgentPanic, AssertionError):
                        agent.search()
                    return
        if not jf_config.SOKO_TOP_RETREAT:
            yield False
        no_pray = agent.last_prayer_turn is not None and bl.time - agent.last_prayer_turn < 1000
        if lv0.key() == (Level.SOKOBAN, 1) and \
                (bl.hitpoints < 0.4 * bl.max_hitpoints or (no_pray and bl.hitpoints < 0.55 * bl.max_hitpoints)):
            dis = agent.bfs()
            downs = [(int(y), int(x)) for y, x in zip(*utils.isin(lv0.objects, G.STAIR_DOWN).nonzero())
                     if 0 <= dis[y, x] <= 25]
            if downs:
                yield True
                q = min(downs, key=lambda c: dis[c])
                if getattr(self, '_top_retreat_logged', None) != bl.time // 100:
                    self._top_retreat_logged = bl.time // 100
                    agent.log(f'SOKO_TOP_RETREAT hp {bl.hitpoints}/{bl.max_hitpoints} (prayer used: {no_pray}): '
                              f'down to the solved level to heal')
                try:
                    if (bl.y, bl.x) != q:
                        agent.go_to(*q)
                    if (agent.blstats.y, agent.blstats.x) == q:
                        agent.move('>')
                        self._soko_heal_below = agent.blstats.time
                except (AgentPanic, AssertionError):
                    agent.search()
                return
        yield False

    @utils.debug_log('solving sokoban')
    @Strategy.wrap
    def solve_sokoban_strategy(self):
        # TODO: refactor
        agent = self.agent
        from .soko_earth_preparation import pending_here
        if pending_here(agent):
            yield True
            self._soko_earth_work()
            return
        if jf_config.SOKO_41_HOLE_RESCUE_V1 and getattr(self, '_soko_hole_rescue', None) is not None:
            if self._soko_41_hole_rescue_should_act():
                yield True
                self._soko_41_hole_rescue_step()
                return
            if (jf_config.P30_TE2_ZOO_SEARCH_V1 or jf_config.P32_SOKO_ZERO_CHURN_FIXES_V1
                    or jf_config.P35_WAVE_A_V1 or jf_config.SOKO_EARTH_RESCUE_FIX_V1):
                # Never fall through into _soko_drop() while an active hole-rescue job is yielding to combat/eating!
                yield False
                return
        if jf_config.SOKO_CROSS_FLOOR_AMMO_V1 and getattr(self, '_soko_xfloor_ammo', None) is not None:
            if self._soko_xfloor_ammo_should_act():
                yield True
                self._soko_xfloor_ammo_step()
                return
        bl = agent.blstats
        rest_unsafe = (
            jf_config.SOKO_SAFETY_AND_WAND_BOUNCE_V1
            and (self.dive.shot_recently() or self.dive.pyrolisk_gaze_exposed())
        )
        if (jf_config.P30_TE2_ZOO_SEARCH_V1 or jf_config.P32_SOKO_ZERO_CHURN_FIXES_V1) and agent.current_level().key() == (Level.SOKOBAN, 1):
            # Track exact tile where HP dropped so stepping behind an L-corner out of pyrolisk LOS
            # allows SOKO_TOP_REST to heal safely instead of walking back into pyrolisk gaze (975410343).
            cur_hp_r = int(bl.hitpoints)
            cur_pos_r = (int(bl.y), int(bl.x))
            prev_hp_r = getattr(self, '_soko_prev_hp_r', cur_hp_r)
            if cur_hp_r < prev_hp_r:
                self._soko_last_hurt_pos = cur_pos_r
                self._soko_last_hurt_t = int(bl.time)
            self._soko_prev_hp_r = cur_hp_r
            if (rest_unsafe
                    and not self.dive.pyrolisk_gaze_exposed()
                    and not any(
                        not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]
                        for m in agent.get_visible_monsters()
                    )
                    and getattr(self, '_soko_last_hurt_pos', None) != cur_pos_r):
                rest_unsafe = False
        top_quiet = not rest_unsafe and not any(
            max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 6 and
            not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]
            for m in agent.get_visible_monsters()
        )
        if jf_config.SOKO_TOP_REST and agent.current_level().key() == (Level.SOKOBAN, 1) and \
                bl.hitpoints < jf_config.SOKO_TOP_REST * bl.max_hitpoints and bl.hunger_state < Hunger.HUNGRY and \
                top_quiet:
            # (2026-09-30) the top level's treasure zoo wakes as we walk in: dev80 s10290 entered it at 38/86 HP, was
            # engulfed by an ochre jelly and died (prayer used 446 turns before). Heal first while it is quiet.
            if getattr(self, '_top_rest_logged', None) != bl.time // 200:
                self._top_rest_logged = bl.time // 200
                agent.log(f'SOKO top level: resting to {int(jf_config.SOKO_TOP_REST_UNTIL * 100)}% HP before going on '
                          f'({bl.hitpoints}/{bl.max_hitpoints})')
            self._top_resting = True
        if getattr(self, '_top_resting', False):
            if bl.hitpoints >= jf_config.SOKO_TOP_REST_UNTIL * bl.max_hitpoints or bl.hunger_state >= Hunger.HUNGRY or \
                    agent.current_level().key() != (Level.SOKOBAN, 1) or rest_unsafe:
                self._top_resting = False
            else:
                yield True
                if jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_SOKO_SEARCH1_V1 or jf_config.COMBAT_SURVIVAL_V1:
                    fk_seen = getattr(self.dive, '_fast_killer_seen', None) or getattr(self.dive, '_fast_hostile_seen', None)
                    fk_recent = fk_seen is not None and (int(bl.time) - int(fk_seen[0])) <= (15 if jf_config.COMBAT_SURVIVAL_V1 else 10)
                    unseen_recent = bool(
                        jf_config.COMBAT_SURVIVAL_V1
                        and (int(bl.time) - int(getattr(getattr(agent, 'monster_tracker', None), '_unseen_attack_turn', -10 ** 6))) <= 40
                    )
                    engr_now = (getattr(getattr(agent, 'inventory', None), 'engraving_below_me', '') or '').lower()
                    smudged = engr_now not in ('', 'elbereth')
                    if (fk_recent or unseen_recent) and smudged and agent.can_engrave() \
                            and not agent.elbereth_blocked() and not agent.character.prop.blind \
                            and not agent.character.prop.hallu:
                        who_s = fk_seen[1] if fk_recent else 'unseen_attacker'
                        agent.log(f'P35_SOKO_SEARCH1 re-engraving smudged Elbereth before rest (fk={who_s}, engr={engr_now!r})')
                        agent.engrave('Elbereth')
                    elif (fk_recent or unseen_recent) and smudged:
                        agent.search(1)
                    else:
                        agent.search(5)
                else:
                    agent.search(5)
                return
        cur_key = agent.current_level().key()
        if jf_config.SOKO_LOWER_COMBAT_V1 and cur_key[0] == Level.SOKOBAN and cur_key[1] in (2, 3, 4):
            quiet6 = not rest_unsafe and not any(max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 6 and
                             not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]
                             for m in agent.get_visible_monsters())
            rest_frac = 0.70 if not agent.is_safe_to_pray(500) else 0.55
            if (bl.hitpoints < rest_frac * bl.max_hitpoints
                    and bl.hunger_state < Hunger.HUNGRY and quiet6):
                if getattr(self, '_lower_rest_logged', None) != (agent.current_level().key(), bl.time // 200):
                    self._lower_rest_logged = (agent.current_level().key(), bl.time // 200)
                    agent.log(f'SOKO_LOWER_COMBAT quiet rest on {agent.current_level().key()} '
                              f'({bl.hitpoints}/{bl.max_hitpoints}, rest_frac={rest_frac:.2f})')
                self._lower_resting = agent.current_level().key()
            if getattr(self, '_lower_resting', None) == agent.current_level().key():
                if (bl.hitpoints >= 0.85 * bl.max_hitpoints or bl.hunger_state >= Hunger.HUNGRY
                        or not quiet6):
                    self._lower_resting = None
                else:
                    yield True
                    if jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_SOKO_SEARCH1_V1 or jf_config.COMBAT_SURVIVAL_V1:
                        fk_seen = getattr(self.dive, '_fast_killer_seen', None) or getattr(self.dive, '_fast_hostile_seen', None)
                        fk_recent = fk_seen is not None and (int(bl.time) - int(fk_seen[0])) <= (15 if jf_config.COMBAT_SURVIVAL_V1 else 10)
                        unseen_recent = bool(
                            jf_config.COMBAT_SURVIVAL_V1
                            and (int(bl.time) - int(getattr(getattr(agent, 'monster_tracker', None), '_unseen_attack_turn', -10 ** 6))) <= 40
                        )
                        engr_now = (getattr(getattr(agent, 'inventory', None), 'engraving_below_me', '') or '').lower()
                        smudged = engr_now not in ('', 'elbereth')
                        if (fk_recent or unseen_recent) and smudged and jf_config.COMBAT_SURVIVAL_V1 \
                                and agent.can_engrave() and not agent.elbereth_blocked() \
                                and not agent.character.prop.blind and not agent.character.prop.hallu:
                            agent.engrave('Elbereth')
                        elif (fk_recent or unseen_recent) and smudged:
                            agent.search(1)
                        else:
                            agent.search(5)
                    else:
                        agent.search(5)
                    return
        elif getattr(self, '_lower_resting', None) is not None:
            self._lower_resting = None
        # (2026-09-30) SOKO_TOP_RETREAT: the top level's zoo kills at low HP (dev135 fresh seeds: 4 of 6 top-level games
        # died there -- tiger, centaur, pit viper, black pudding -- three with the prayer already used). The level below
        # is solved and quiet: go back down, heal to 90% there (on Elbereth), then come back up
        lv0 = agent.current_level()
        if jf_config.SOKO_TOP_RETREAT or jf_config.SOKO_TOP_STAIR_ESCAPE or jf_config.SOKO_LOWER_COMBAT_V1:
            heal = getattr(self, '_soko_heal_below', None)
            heal_lv = getattr(self, '_soko_heal_below_lv', None) or (Level.SOKOBAN, 2)
            if heal is not None and lv0.key() == heal_lv:
                carried_food = ([i for i in agent.edible_carried_food()
                                 if not agent.inventory.tin_eating_blocked(i)]
                                if jf_config.SOKO_TOP_STAIR_ESCAPE and bl.hunger_state >= Hunger.HUNGRY else [])
                if carried_food:
                    yield True
                    agent.log(f'SOKO_TOP_STAIR_ESCAPE eating {carried_food[0].text!r} safely on {lv0.key()} before healing')
                    try:
                        agent.inventory.eat(carried_food[0])
                    except (AgentPanic, AssertionError):
                        agent.search()
                    return
                heal_target = 0.85 if heal_lv != (Level.SOKOBAN, 2) else 0.9
                if bl.hitpoints >= heal_target * bl.max_hitpoints or bl.time - heal > 1500 or bl.hunger_state >= Hunger.HUNGRY:
                    agent.log(f'SOKO_TOP_RETREAT healed to {bl.hitpoints}/{bl.max_hitpoints}: back up')
                    self._soko_heal_below = None
                    self._soko_heal_below_lv = None
                else:
                    yield True
                    try:
                        if (agent.inventory.engraving_below_me or '').lower() != 'elbereth' and agent.can_engrave():
                            agent.engrave('Elbereth')
                        else:
                            agent.search(5)
                    except (AgentPanic, AssertionError):
                        agent.search()
                    return
            elif heal is not None and lv0.dungeon_number != Level.SOKOBAN:
                self._soko_heal_below = None
                self._soko_heal_below_lv = None
        self._soko_learn_scare(self.agent.current_level())
        prize = self._soko_prize_below(self.agent.current_level())
        if prize:
            # (2026-09-30) on a prize closet square with a bag / amulet underfoot: take it (dev34/35 s?: stood on the
            # prize square at T20516, the pile also holds the cursed scare monster, and the prize stayed on the floor)
            yield True
            self.agent.log(f'SOKO picking up the prize: {[i.text for i in prize]}')
            try:
                self.agent.inventory.pickup(prize)
            except (AgentPanic, AssertionError) as e:
                self.agent.log(f'SOKO prize pickup failed: {e}')
                self._prize_pick_failed = self.agent.blstats.time
            return
        if not self._soko_puzzle_open(self.agent.current_level()):   # official holes only (_soko_clear_phantoms)
            door = self._soko_door_to_stairs(self.agent.current_level())
            if door is not None:
                # (2026-09-30) solved, but the up stairs are behind a closed/locked door we never opened (dev35 s10285:
                # soko2's stair room, 2400 turns of wandering, the tour gave up, sealed in until it starved). Kick it.
                yield True
                (dy, dx), stand = door
                agent = self.agent
                try:
                    if (agent.blstats.y, agent.blstats.x) != stand:
                        agent.go_to(*stand)
                    # walk and kick in one go: between separate calls something walked us off the square after every
                    # kick (replay of s10294: one 'WHAMMM!!!', then 1800 turns of stepping east and west)
                    for _ in range(6):
                        if (agent.blstats.y, agent.blstats.x) != stand or \
                                agent.current_level().objects[dy, dx] not in G.DOOR_CLOSED:
                            break
                        agent.kick(dy, dx)
                except (AgentPanic, AssertionError) as e:
                    # (2026-09-30) say why (dev122 s10307: 1800 turns, never at the door, nothing logged)
                    n = self.__dict__.setdefault('_door_fail', {})
                    n[door] = n.get(door, 0) + 1
                    if n[door] in (1, 5, 20, 100):
                        agent.log(f'SOKO door kick at {(dy, dx)} from {stand} failed x{n[door]}: {str(e)[:120]}')
                    agent.search()
                return
            # (bug fix 2026-09-30) SOKO_GO_UP: solved and the up stairs in reach -- take them here instead of leaving it to
            # the tour's stair exploration (dev118/122 s10307: soko2 solved at T16894, 1800 turns wandering and fighting
            # a leprechaun beside a reachable '<', the tour stalled, the prize lost)
            lv = self.agent.current_level()
            if jf_config.SOKO_CLEAR_SLEEPERS and lv.key() == (Level.SOKOBAN, 1):
                # (2026-09-30) SOKO_CLEAR_SLEEPERS: the top level is solved, but monsters that never move (the zoo's
                # sleepers, a line of killer bees in the 1-wide corridor) block the way to the prize. fight2 let them go
                # as 'unreached' and the bot paced N/S for 2500 turns (dev143 s10347, probe: all asleep). Walk up to
                # the nearest one and attack it -- in a corridor only one can reach us at a time
                agent = self.agent
                bl = agent.blstats
                still = self.__dict__.setdefault('_soko_still', {})
                mons = [m for m in agent.get_visible_monsters()
                        if not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]] and
                        m[3].mname not in agent._FIGHT_PASSIVE and
                        m[3].mname not in ('black pudding', 'brown pudding', 'cockatrice', 'chickatrice',
                                           'green slime', 'gelatinous cube')]
                now = {}
                for m in mons:
                    k = (m[3].mname, int(m[1]), int(m[2]))
                    now[k] = still.get(k, bl.time)
                self._soko_still = now
                sleepers = [(k, t0) for k, t0 in now.items() if bl.time - t0 >= 50]
                if sleepers and bl.hitpoints >= 0.7 * bl.max_hitpoints:
                    dis = agent.bfs()
                    H, W = dis.shape
                    best = None
                    for (name, my, mx), _ in sleepers:
                        for qy in (my - 1, my, my + 1):
                            for qx in (mx - 1, mx, mx + 1):
                                if (qy, qx) != (my, mx) and 0 <= qy < H and 0 <= qx < W and dis[qy, qx] >= 0 and \
                                        (best is None or dis[qy, qx] < best[0]):
                                    best = (int(dis[qy, qx]), (qy, qx), (my, mx), name)
                    if best is not None:
                        yield True
                        _, stand, (my, mx), name = best
                        if getattr(self, '_sleeper_logged', None) != (my, mx):
                            self._sleeper_logged = (my, mx)
                            agent.log(f'SOKO_CLEAR_SLEEPERS solved top level: attacking the still {name} at {(my, mx)} '
                                      f'from {stand}')
                        try:
                            if (bl.y, bl.x) != stand:
                                agent.go_to(*stand)
                            else:
                                with agent.atom_operation():
                                    agent.step(A.Command.FIGHT)
                                    agent.direction(agent.calc_direction(bl.y, bl.x, my, mx))
                        except (AgentPanic, AssertionError):
                            agent.search()
                        return
            if (jf_config.SOKO_GO_UP and lv.key() != (Level.SOKOBAN, 1)
                    and not (jf_config.SOKO_STEP_BUDGET_AND_STALL_V1
                             and getattr(self, '_soko_xfloor_ammo', None) is not None)
                    and not ((jf_config.P35_WAVE_A_V1 or jf_config.SOKO_EARTH_RESCUE_FIX_V1)
                             and getattr(self, '_soko_hole_rescue', None) is not None)):
                agent = self.agent
                ups = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP).nonzero())]
                dis = agent.bfs()
                reach = [q for q in ups if dis[q] >= 0]
                if reach:
                    yield True
                    q = min(reach, key=lambda c: dis[c])
                    if getattr(self, '_go_up_logged', None) != lv.key():
                        self._go_up_logged = lv.key()
                        agent.log(f'SOKO_GO_UP level solved: walking to the up stairs at {q}')
                    try:
                        if (agent.blstats.y, agent.blstats.x) != q:
                            agent.go_to(*q)
                        if (agent.blstats.y, agent.blstats.x) == q:
                            agent.move('<')
                    except (AgentPanic, AssertionError) as e:
                        n = self.__dict__.setdefault('_go_up_fail', {})
                        n[lv.key()] = n.get(lv.key(), 0) + 1
                        if n[lv.key()] in (1, 10, 100):
                            agent.log(f'SOKO_GO_UP to {q} failed x{n[lv.key()]}: {str(e)[:120]}')
                        if jf_config.SOKO_DROP_ELIM_V8 and n[lv.key()] >= 4:
                            # Unstick narrow-corridor monster blocker on a solved Sokoban floor
                            vis = [m for m in agent.get_visible_monsters()
                                   if not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
                            if vis:
                                m_near = min(vis, key=lambda m: max(abs(int(m[1]) - int(q[0])), abs(int(m[2]) - int(q[1]))))
                                my, mx = int(m_near[1]), int(m_near[2])
                                if max(abs(my - int(agent.blstats.y)), abs(mx - int(agent.blstats.x))) <= 1:
                                    try:
                                        agent.melee_attack(my, mx)
                                        return
                                    except (AgentPanic, AssertionError):
                                        pass
                        agent.search()
                    return
                elif ups and getattr(self, '_go_up_unreach', None) != (lv.key(), agent.blstats.time // 500):
                    self._go_up_unreach = (lv.key(), agent.blstats.time // 500)
                    agent.log(f'SOKO_GO_UP up stairs {ups} unreachable by BFS from {(agent.blstats.y, agent.blstats.x)}')
            if (jf_config.SOKO_PRIZE_HANDOFF and lv.key() == (Level.SOKOBAN, 1)
                    and os.environ.get('JF_SOKO_BOTHACK') == '1'
                    and self.__dict__.get('_bh_tags', {}).get(lv.key()) in ('soko-4a', 'soko-4b')):
                # The solved-puzzle admission used to return False here, making
                # the existing BotHack prize walk below unreachable. Keep door,
                # sleeper, underfoot pickup and outer survival/combat precedence.
                # Acquisition, not filling holes, sets the goal: invent.c:853-856.
                yield True
                if (jf_config.SOKO_DROP_ELIM_V8 and jf_config.SOKO_41_HOLE_RESCUE_V1
                        and getattr(self, '_zoo_cut_handoff_logged', None) is not None
                        and self._zoo_cut_handoff_logged[0] == lv.key()
                        and getattr(self, '_soko_hole_rescue', None) is None
                        and not getattr(self, '_soko_hole_rescue_failed', False)):
                    _cut_info = self._soko_41_cut_hole_info(lv)
                    if _cut_info is not None and _cut_info['hole'][1] in (49, 50):
                        self._soko_hole_rescue = _cut_info
                        self.agent.log(
                            f'SOKO_DROP_ELIM_V8 launching SOKO_41_HOLE_RESCUE_V1 on solved 4:1 cut hole: '
                            f'hole={_cut_info["hole"]} stance={_cut_info["stance"]} '
                            f'exit_mode={_cut_info["exit_mode"]} phase={_cut_info["phase"]}'
                        )
                        self._soko_41_hole_rescue_step()
                        return
                if (jf_config.SOKO_41_COMBAT_SURVIVAL_V1
                        and (jf_config.SOKO_BREAKTHROUGH or jf_config.SOKO_TOP_RESCUE_V1)
                        and getattr(self, '_soko_breakthrough', None) == lv.key()):
                    r_bt = self._soko_breakthrough_step()
                    if r_bt is None:
                        self._soko_breakthrough = None
                        self.__dict__.setdefault('_bt_failed', set()).add(lv.key())
                        self._soko_drop('breakthrough failed')
                    return
                if jf_config.SOKO_PRIZE_OWNER and not getattr(self, '_soko_prize_owner_bypass', False):
                    self._soko_prize_owner_step()
                else:
                    self._soko_bothack_step(allow_prize_owner=not getattr(self, '_soko_prize_owner_bypass', False))
                return
            yield False
        yield True

        def push_bolder(ty, tx, dy, dx):
            tries = self.__dict__.setdefault('_soko_push_tries', {})
            pkey = (self.agent.current_level().key(), ty, tx, dy, dx)
            while 1:
                if os.environ.get("JF_SOKO_WAIT") == "1":
                    # (ours) whatever the game answers: at most 20 attempts at one push (35,515 'E' in 500 turns seen)
                    tries[pkey] = tries.get(pkey, 0) + 1
                    if tries[pkey] > 20:
                        return False
                if self.agent.bfs()[ty, tx] == -1:
                    return False
                self.agent.go_to(ty, tx, debug_tiles_args=dict(color=(255, 255, 255), is_path=True))
                with self.agent.atom_operation():
                    direction = self.agent.calc_direction(ty, tx, ty + dy, tx + dx)
                    self.agent.direction(direction)
                    message = self.agent.message

                if (self.agent.blstats.y, self.agent.blstats.x) == (ty, tx):
                    assert 'You hear a monster behind the boulder.' in message or \
                           'You try to move the boulder, but in vain.' in message, message
                    waits = self.__dict__.setdefault('_soko_waits', {})
                    key = (self.agent.current_level().key(), ty, tx, dy, dx)
                    if os.environ.get("JF_SOKO_WAIT") == "1" and 'monster behind the boulder' in message and \
                            waits.get(key, 0) < 15:
                        # (ours) a monster we can't see stands behind it (hack.c moverock: 'You hear a monster behind
                        # the boulder. Perhaps that's why you cannot move it.'). Pushing again, or breaking the boulder
                        # (Sokoban luck penalty), looped ~2000 turns in one game: wait for it to move instead
                        waits[key] = waits.get(key, 0) + 1
                        if os.environ.get("JF_SOKO_MB") == "1":
                            self._soko_monster_behind(ty, tx, dy, dx, waits[key])
                        else:
                            self.agent.search(3)
                        continue
                    if os.environ.get("JF_SOKO_WAIT") == "1" and 'in vain' in message:
                        waits[('vain',) + key] = waits.get(('vain',) + key, 0) + 1
                        if waits[('vain',) + key] > 5:
                            return False    # (ours) blocked behind: 12,000 'in vain' pushes seen on the top level
                    if self.agent.bfs()[ty + dy, tx + dx] != -1:
                        self.agent.go_to(ty + dy, tx + dx, debug_tiles_args=dict(color=(255, 255, 255), is_path=True))
                        continue
                    else:
                        pickaxe = None
                        for item in flatten_items(self.agent.inventory.items):
                            if item.is_unambiguous() and \
                                    item.object in [O.from_name('pick-axe'), O.from_name('dwarvish mattock')]:
                                pickaxe = item
                                break
                        if pickaxe is not None and os.environ.get("JF_SOKO_WAIT") == "1":
                            # (ours) never break a Sokoban boulder: dig.c -> fracture_rock -> sokoban_guilt() is -1 Luck,
                            # and Luck < 0 makes every prayer fail (pray.c: p_type = 1) until it recovers (+1 per 600
                            # turns, timeout.c). Give up this push instead; the tour's stall rule moves on.
                            return False
                        if pickaxe is not None:
                            with self.agent.atom_operation():
                                pickaxe = self.agent.inventory.move_to_inventory(pickaxe)
                                self.agent.step(A.Command.APPLY)
                                self.agent.type_text(self.agent.inventory.items.get_letter(pickaxe))
                                self.agent.direction(direction)
                            return True
                else:
                    return True

                # TODO: not sure what to do
                self.agent.exploration.explore1(None).run()

        while 1:
            if getattr(self, '_soko_pit_walk', None) is not None:
                if self._soko_pit_walk != self.agent.current_level().key():
                    self._soko_pit_walk = None      # up (or back down): the normal tour takes over
                else:
                    r = self._soko_pit_walk_step()
                    if r is True:
                        return
                    if r is False:
                        continue
                    self._soko_pit_walk = None
                    self._soko_drop('pit walk failed')
            if (jf_config.SOKO_BREAKTHROUGH or jf_config.SOKO_TOP_RESCUE_V1) and getattr(self, '_soko_breakthrough', None) == self.agent.current_level().key():
                r = self._soko_breakthrough_step()
                if r is True:
                    return
                if r is False:
                    continue
                lv_key = self._soko_breakthrough
                self._soko_breakthrough = None
                self.__dict__.setdefault('_bt_failed', set()).add(lv_key)
                self._soko_drop('breakthrough failed')
            if os.environ.get("JF_SOKO_BOTHACK") == "1":
                r = self._soko_bothack_step()
                if r is True:
                    return
                if r is False:
                    continue
                # None: level not recognised -> the old solver below
            if os.environ.get("JF_SOKO_STRICT") == "1":
                if self._soko_strict_step(push_bolder):
                    return
                continue
            wall_map = utils.isin(self.agent.current_level().objects, G.WALL)
            for smap, answer in soko_solver.maps.items():
                sokomap = soko_solver.convert_map(smap)
                offset = np.array(min(zip(*wall_map.nonzero()))) - \
                         np.array(min(zip(*(sokomap.sokomap == soko_solver.WALL).nonzero())))
                mask = wall_map[offset[0] : offset[0] + sokomap.sokomap.shape[0],
                                offset[1] : offset[1] + sokomap.sokomap.shape[1]]
                if (mask & (sokomap.sokomap == soko_solver.WALL) == mask).all():
                    break
            else:
                assert 0, 'sokomap not found'

            possible_mimics = set()
            last_resort_move = None
            for (y, x), (dy, dx) in answer:
                boulder_map = utils.isin(self.agent.glyphs, G.BOULDER)
                mask = boulder_map[offset[0] : offset[0] + sokomap.sokomap.shape[0],
                                   offset[1] : offset[1] + sokomap.sokomap.shape[1]]
                ty, tx = offset[0] + y - dy, offset[1] + x - dx,
                soko_boulder_mask = sokomap.sokomap == soko_solver.BOULDER
                if self.agent.bfs()[ty, tx] != -1 and \
                        ((soko_boulder_mask | mask) == soko_boulder_mask).all() and \
                        self.agent.glyphs[ty + dy, tx + dx] in G.BOULDER:

                    soko_dis1 = sokomap.bfs()
                    sokomap.move(y, x, dy, dx)
                    soko_dis2 = sokomap.bfs()

                    # see points that will no longer be accessible
                    with self.agent.env.debug_log('checking for monsters'):
                        to_visit_mask = self.agent.bfs() != -1
                        to_visit_mask[offset[0] : offset[0] + sokomap.sokomap.shape[0],
                                      offset[1] : offset[1] + sokomap.sokomap.shape[1]] &= \
                                              (soko_dis1 != -1) & (soko_dis2 == -1)

                        with self.agent.env.debug_tiles(to_visit_mask, color=(255, 0, 0, 128)):
                            while to_visit_mask.any():
                                vy, vx = list(zip(*to_visit_mask.nonzero()))[0]
                                to_visit_mask[vy, vx] = 0

                                def clear_neighbors():
                                    to_visit_mask[self.agent.blstats.y, self.agent.blstats.x] = 0
                                    to_visit_mask[utils.isin(self.agent.glyphs, G.VISIBLE_FLOOR)] = 0
                                    return not to_visit_mask[vy, vx]

                                self.agent.go_to(vy, vx, callback=clear_neighbors)

                    if not push_bolder(ty, tx, dy, dx):
                        continue

                    possible_mimics = set()
                    last_resort_move = None

                    if not self._soko_puzzle_open(self.agent.current_level()):
                        return

                else:
                    sokomap.move(y, x, dy, dx)

                if (~soko_boulder_mask | mask).all():
                    if self.agent.bfs()[ty, tx] != -1 and \
                            self.agent.glyphs[ty + dy, tx + dx] in G.BOULDER and \
                            last_resort_move is None:
                        last_resort_move = (ty, tx, dy, dx)

                    if not possible_mimics:
                        for mim_y, mim_x in zip(*(~soko_boulder_mask & mask).nonzero()):
                            possible_mimics.add((mim_y + offset[0], mim_x + offset[1]))


            # sokoban configuration is not in the list. Check for mimics
            with self.agent.env.debug_log('mimics'):
                with self.agent.env.debug_tiles(possible_mimics, color=(255, 0, 0, 128)):
                    for mim_y, mim_x in sorted(possible_mimics):
                        if (self.agent.bfs()[max(0, mim_y - 1) : mim_y + 2, max(0, mim_x - 1) : mim_x + 2] != -1).any():
                            self.agent.go_to(mim_y, mim_x, stop_one_before=True,
                                             debug_tiles_args=dict(color=(255, 0, 0), is_path=True))
                            for _ in range(3):
                                self.agent.search()

            # last resort move (sometimes we can see a mimic diagonally but cannot reach it)
            with self.agent.env.debug_log('last_resort'):
                if last_resort_move is not None:
                    ty, tx, dy, dx = last_resort_move
                    if not push_bolder(ty, tx, dy, dx) and os.environ.get("JF_SOKO_WAIT") == "1":
                        # (ours) a failed push takes no game time ('You hear a monster behind the boulder'), so
                        # retrying it here looped at one turn until the hang guard (soko22/23 s10023, T22839: a
                        # monster wedged between two boulders). Wait, retry fresh; after 10 rounds drop the level
                        fails = self.__dict__.setdefault('_soko_lr_fails', {})
                        fkey = (self.agent.current_level().key(), ty, tx, dy, dx)
                        fails[fkey] = fails.get(fkey, 0) + 1
                        self.__dict__.setdefault('_soko_push_tries', {}).pop(fkey, None)
                        self.__dict__.setdefault('_soko_waits', {}).pop(fkey, None)
                        if fails[fkey] > 10:
                            self.agent.log(f'SOKO push {fkey[1:]} blocked 10 rounds: dropping this level')
                            self._soko_drop(f'push {fkey[1:]} blocked 10 rounds', ty + dy)
                        self.agent.log(f'SOKO last-resort push {fkey[1:]} failed (round {fails[fkey]}): waiting')
                        self.agent.search(5)
                    continue

            if os.environ.get("JF_SOKO_WAIT") == "1":
                self._soko_drop('sokomap unsolvable')
            self.agent.stats_logger.log_event('sokoban_dropped')
            self.milestone = Milestone(int(self.milestone) + 1)
            self._stop_after_soko()
            raise AgentPanic('sokomap unsolvable')

    @Strategy.wrap
    def wait_out_unexpected_state_strategy(self):
        yielded = False
        # CASTLE_POLY: on the castle a polymorph is the way over the moat (castle_power): keep acting in the form
        castle_poly = lambda: jf_config.CASTLE_POLY and self.dive.castle.active()
        while (
                self.agent.character.prop.blind or
                self.agent.character.prop.confusion or
                self.agent.character.prop.stun or
                self.agent.character.prop.hallu or
                (self.agent.character.prop.polymorph and not castle_poly())):
            if not yielded:
                yield True
                yielded = True

            self.agent.direction('.')

        if not yielded:
            yield False

    @utils.debug_log('identify_items_on_altar')
    @Strategy.wrap
    def identify_items_on_altar(self):
        mask = utils.isin(self.agent.current_level().objects, G.ALTAR)
        if not mask.any():
            yield False

        dis = self.agent.bfs()
        mask &= dis != -1
        if not mask.any():
            yield False

        # (2026-10-09) item_manager turns every unknown BUC into UNCURSED ('FIXME: it gives a better score'), so
        # 'status == UNKNOWN' was never true and this never ran (0 ALTAR lines in 132 games). item.buc_seen is the truth.
        # options implicit_uncursed: an altar-tested uncursed food ration still reads 'a food ration' (xa8 re-tested it
        # every visit) -- remember what was tested (by its text without count/BUC words)
        tested = self.__dict__.setdefault('_altar_tested', set())
        key = lambda item: item.glyphs[0] if item.glyphs else item.text   # 'a food ration' / '2 food rations': same type
        def unknown(item):
            if not jf_config.ALTAR_BUC_SEEN:
                return item.status == Item.UNKNOWN
            if jf_config.ITEM_ID_NATIVE_INVENTORY and getattr(self.agent.env, 'native_interface_enabled', False):
                # do.c:271-295 learns BUC per object, not per appearance.
                # Current public inventory categories also retain implicit
                # uncursed knowledge that doname can omit from the text.
                from .item.consultation import public_buc
                ref = next((self.agent.inventory.items.get_letter(i)
                            for i in self.agent.inventory.items if i is item), None)
                return public_buc(self.agent, ref, item) is None
            # Preserve the legacy text-only configuration's no-repeat guard.
            # Its appearance-wide suppression is not public BUC evidence and
            # must never override the current direct-inventory observation.
            return not getattr(item, 'buc_seen', True) and key(item) not in tested
        econ_altar = None
        if jf_config.ITEM_ECONOMY_MODE:
            from .item_economy import altar_buc_enabled, get_controller as _get_econ_ctrl
            if altar_buc_enabled(self.agent):
                econ_altar = _get_econ_ctrl(self.agent)
        if econ_altar is not None:
            econ_pairs = econ_altar.altar_untested_items()
            min_dist = int(dis[mask].min())
            yield econ_altar.should_altar_trip(min_dist, econ_pairs)
            (ty, tx), *_ = zip(*(mask & (dis == min_dist)).nonzero())
            if min_dist > 0:
                econ_altar.record_altar_trip()
            self.agent.go_to(ty, tx)
            econ_pairs = econ_altar.altar_untested_items()
            if not econ_pairs:
                return
            free_s = max(1, self.agent.inventory.items.free_slots())
            econ_pairs = econ_pairs[:free_s]
            items_to_drop = [p[0] for p in econ_pairs]
            sigs = [p[1] for p in econ_pairs]
            with self.agent.inventory_transaction():
                from .item.consultation import inventory_snapshot, record_bot_receipt
                before_public = inventory_snapshot(self.agent)
                self.agent.log(f'ALTAR BUC-testing {len(items_to_drop)} items: {[i.text for i in items_to_drop][:6]}')
                econ_altar.mark_altar_tested(sigs)
                tested.update(key(i) for i in items_to_drop)
                self.agent.inventory.drop(items_to_drop, recovery_kind='altar' if jf_config.ALTAR_PICKUP_BACK else None)
                if jf_config.ALTAR_PICKUP_BACK:
                    job = self.agent.inventory.last_drop_recovery
                    if job is not None and self.agent.inventory.floor_recovery.pending(job):
                        self.agent.inventory.floor_recovery.recover_here(job)
                self.agent.inventory.items.update(force=True)
                record_bot_receipt(self.agent, 'altar BUC testing', before_public, self.agent.message or '')
            return

        yield any((unknown(item) for item in flatten_items(self.agent.inventory.items)
                   if item.can_be_dropped_from_inventory() and item.category != nh.COIN_CLASS))

        (ty, tx), *_ = zip(*(mask & (dis == dis[mask].min())).nonzero())
        self.agent.go_to(ty, tx)
        items_to_drop = [item for item in flatten_items(self.agent.inventory.items)
                         if item.can_be_dropped_from_inventory() and unknown(item) and item.category != nh.COIN_CLASS]
        if not items_to_drop:
            raise AgentPanic('items to drop on altar vanished')

        # TODO: move chunking to inventory.drop
        items_to_drop = items_to_drop[:self.agent.inventory.items.free_slots()]

        with self.agent.inventory_transaction():
            from .item.consultation import inventory_snapshot, record_bot_receipt
            before_public = inventory_snapshot(self.agent)
            self.agent.log(f'ALTAR BUC-testing {len(items_to_drop)} items: {[i.text for i in items_to_drop][:6]}')
            tested.update(key(i) for i in items_to_drop)
            self.agent.inventory.drop(items_to_drop, recovery_kind='altar' if jf_config.ALTAR_PICKUP_BACK else None)
            if jf_config.ALTAR_PICKUP_BACK:
                job = self.agent.inventory.last_drop_recovery
                if job is not None and self.agent.inventory.floor_recovery.pending(job):
                    self.agent.inventory.floor_recovery.recover_here(job)

            self.agent.inventory.items.update(force=True)
            record_bot_receipt(self.agent, 'altar BUC testing', before_public, self.agent.message or '')

    def _test_on_elbereth(self, what):
        """(2026-10-09, early_deaths.md B') TEST_ON_ELBERETH: use-tests that can leave us helpless (paralysis / sleeping
        potion, restful sleep / strangulation amulet, a sleep ring) only on a fresh Elbereth: 3 early deaths came from a
        bat or kitten arriving while the bot lay paralysed or asleep after a test. Returns False when it couldn't."""
        agent = self.agent
        if not jf_config.TEST_ON_ELBERETH:
            return True
        if (agent.inventory.engraving_below_me or '').lower() == 'elbereth':
            return True
        try:
            agent.engrave('Elbereth')
            agent.inventory.get_items_below_me()
        except (AgentChangeStrategy, AgentFinished):
            raise
        except AgentPanic:
            return False
        ok = (agent.inventory.engraving_below_me or '').lower() == 'elbereth'
        if not ok:
            self._elb_test_fail_until = int(agent.blstats.time) + 200   # don't re-engrave every call
        agent.log(f'TEST on Elbereth for {what}: {"ok" if ok else "engraving failed, skipped"}')
        return ok

    def _elb_test_cooldown(self):
        return jf_config.TEST_ON_ELBERETH and self.agent.blstats.time < getattr(self, '_elb_test_fail_until', -1)

    # ---- (2026-10-09, David: 'we have identified lots more items and now just need to actually use them ... as a way
    # to actively manage hp'; 'what about ring strategy? scroll of enchant armor and weapon?') ITEM_USE ------------------
    # disc111 game memory: known to the bot and unused at death (396 games): wand of striking 101, magic missile 70,
    # enchant weapon 62, speed monster 44, remove curse 38, healing potions 53, fire/cold 43, magic mapping 22.

    def _known(self, cls, names, *, wand=False, top=False):
        # top: only the main pack -- in a fight there's no turn to spare taking a wand out of a bag (iusm1: zap
        # asserted on a wand inside the bag)
        out = []
        for i in (list(self.agent.inventory.items) if top else flatten_items(self.agent.inventory.items)):
            if i.category == cls and i.is_unambiguous() and i.object.name in names and \
                    'cursed' not in (i.text or '').replace('uncursed', ''):
                if wand and (self.agent.inventory.is_known_empty(i) or i.comment == 'EMPT'):
                    continue
                out.append(i)
        return out

    def _soko_probe_boulder(self, key, target, stance):
        """Count a mimic probe only after native attack input advances time.

        uhitm.c:150-185 reveals a contacted mimic. A failed walk is not contact
        evidence and must not promote a suspect to a real puzzle boulder.
        """
        agent = self.agent
        mx, my = target  # BotHack uses x and one-based tty row.
        sy, sx = stance
        try:
            if (agent.blstats.y, agent.blstats.x) != (sy, sx):
                agent.go_to(sy, sx)
            if (agent.blstats.y, agent.blstats.x) != (sy, sx):
                return False
            before = agent.blstats.time
            with agent.atom_operation():
                agent.step(A.Command.FIGHT)
                agent.direction(agent.calc_direction(sy, sx, my - 1, mx))
            if agent.blstats.time > before:
                hits = self.__dict__.setdefault('_bh_mimic_hits', {}).setdefault(key, {})
                hits[target] = hits.get(target, 0) + 1
                agent.log(f'SOKO MIMIC probe completed {target}: native turn advanced, count={hits[target]}')
                return True
        except (AgentPanic, AssertionError):
            agent.search()
        return False

    def _soko_back_out_squeeze(self, stance, boulder):
        """A native squeeze enters an occupied boulder tile; it is not a push.

        hack.c:366-375 permits this with a light pack and charges Sokoban guilt.
        Return to the prior stance so the boulder is displayed again and the
        ordinary blocked-push logic can run instead of losing it under '@'.
        """
        agent = self.agent
        if (agent.blstats.y, agent.blstats.x) != boulder or \
                'squeeze yourself into a small opening' not in (agent.message or ''):
            return False
        agent.direction(agent.calc_direction(*boulder, *stance))
        if (agent.blstats.y, agent.blstats.x) != stance or agent.glyphs[boulder] not in G.BOULDER:
            raise AgentPanic('Sokoban squeeze rollback not publicly verified')
        agent.log(f'SOKO squeeze rollback verified: boulder {boulder} remains; stance {stance}')
        return True

    def _soko_pinned_ray(self):
        # zap.c:3656-3661: sleep has zero damage; monmove.c:404-408:
        # a sleeping blocker does not move away. It is not clearance ammunition.
        ray_names = (('sleep', 'death', 'magic missile', 'cold', 'fire', 'lightning')
                     if jf_config.SOKO_RESCUE_AND_COMBAT_V3
                     else ('sleep', 'magic missile', 'cold', 'fire', 'lightning'))
        rays = self._known(nh.WAND_CLASS, ray_names, wand=True, top=True)
        if any(i.object.name == 'sleep' for i in rays):
            mark = (self.agent.current_level().key(), self.agent.blstats.time // 500)
            if self.__dict__.get('_pinned_sleep_skip_mark') != mark:
                self._pinned_sleep_skip_mark = mark
                self.agent.log('SOKO clearance: skipped non-damaging sleep wand for pinned blocker')
        return next((i for i in rays if i.object.name != 'sleep'), None)

    def _ray_safe(self, dy, dx):
        """A ray (magic missile, fire, cold, lightning, sleep) travels rn1(7,7) squares and bounces off walls (zap.c
        buzz): only zap when the first wall along the line is >= 7 squares away, so the bounce can't come back."""
        lvl = self.agent.current_level()
        y, x = self.agent.blstats.y, self.agent.blstats.x
        for k in range(1, 8):
            yy, xx = y + dy * k, x + dx * k
            if not (0 <= yy < lvl.walkable.shape[0] and 0 <= xx < lvl.walkable.shape[1]) or not lvl.walkable[yy, xx]:
                return False
        return True

    @utils.debug_log('conflict_ring_off')
    @Strategy.wrap
    def conflict_ring_off(self):
        """(2026-10-10) a pet attacking us right after a trial ring went on: ring of conflict (it turns pets on you).
        disc137 s33630, XL 1: put on 'a black onyx ring' (trial), the kitten bit it from 18 HP to death while it searched.
        Mark it conflict and take it off at once (wear_good_rings never runs with a monster in view)."""
        agent = self.agent
        if jf_config.EARLY_MECH_FIXES_V1:
            lv = agent.current_level()
            by, bx = int(agent.blstats.y), int(agent.blstats.x)
            _prop_cr = getattr(getattr(agent, 'character', None), 'prop', None)
            # Remove identified non-cursed ring of levitation on safe solid floor in early branches
            # (fixes s979000004 200k-step infinite STAIRS '>' loop while floating above down stairs).
            if (not getattr(_prop_cr, 'polymorph', False)
                    and getattr(lv, 'dungeon_number', None) in (Level.DUNGEONS_OF_DOOM, Level.SOKOBAN, Level.GNOMISH_MINES)
                    and int(getattr(agent.blstats, 'depth', 0)) <= 15):
                _objs_lv = getattr(lv, 'objects', None)
                _safe_land = (
                    _objs_lv is not None
                    and 0 <= by < _objs_lv.shape[0] and 0 <= bx < _objs_lv.shape[1]
                    and int(_objs_lv[by, bx]) in (G.FLOOR | G.STAIR_UP | G.STAIR_DOWN | G.DOORS | G.ALTAR | G.FOUNTAIN)
                )
                if _safe_land:
                    lev_ring = next((
                        i for i in agent.inventory.items
                        if i.category == nh.RING_CLASS and i.equipped and i.status != Item.CURSED
                        and (
                            (callable(getattr(i, 'is_unambiguous', None)) and i.is_unambiguous()
                             and getattr(getattr(i, 'object', None), 'name', '') == 'levitation')
                            or 'ring of levitation' in (getattr(i, 'text', '') or '').lower()
                        )
                        and not self._ring_access_blocked(i)
                    ), None)
                    if lev_ring is not None:
                        yield True
                        removed = self._remove_ring(lev_ring, 'EARLY_MECH levitation ring off on safe floor')
                        if removed:
                            if getattr(lev_ring, 'glyphs', None):
                                self._ring_rejected.add(lev_ring.glyphs[0])
                                if getattr(self, '_ring_trial', None) == lev_ring.glyphs[0]:
                                    self._ring_trial = None
                        else:
                            self._record_ring_access_failure(lev_ring, agent.message or '')
                        return
            # Remove ANY worn non-cursed unidentified ring that could be Conflict before
            # entering a shop/real temple (seen priest) or approaching peaceful NPCs
            # (fixes s979000536 wearing trial Conflict for 1865t & s975200212 at D:9 temple,
            # with ZERO churn on empty non-temple altars!).
            pm_cr = agent.monster_tracker.peaceful_monster_mask
            priest_lvls = self.__dict__.setdefault('_priest_levels', {})
            _not_hallu = not getattr(_prop_cr, 'hallu', False)
            # Note: agent.get_visible_monsters() returns [] when only peacefuls are visible;
            # scan peaceful_monster_mask directly to see peaceful priests/shopkeepers/watch/Oracle!
            peaceful_npcs = []
            if _not_hallu and pm_cr is not None and pm_cr.any():
                for my, mx in zip(*pm_cr.nonzero()):
                    g_id = int(agent.glyphs[my, mx])
                    if not MON.is_monster(g_id):
                        continue
                    mname = (MON.permonst(g_id).mname or '').lower()
                    if 'priest' in mname:
                        priest_lvls[lv.key()] = (int(my), int(mx))
                    if (g_id in G.SHOPKEEPER or 'shopkeeper' in mname or 'priest' in mname
                            or 'watchman' in mname or 'watch captain' in mname or 'oracle' in mname):
                        peaceful_npcs.append((int(my), int(mx)))
            cand_ring = next((
                i for i in agent.inventory.items
                if i.category == nh.RING_CLASS and i.equipped and i.status != Item.CURSED
                and (
                    (not (callable(getattr(i, 'is_unambiguous', None)) and i.is_unambiguous()))
                    or (self._mines_prog_active()
                        and getattr(lv, 'dungeon_number', None) == Level.GNOMISH_MINES
                        and getattr(lv, 'level_number', None) in (3, 4))
                )
                and any(getattr(o, 'name', '') == 'conflict' for o in (getattr(i, 'objs', None) or ()))
            ), None)
            if cand_ring is not None:
                near_peaceful_zone = bool(
                    self._mines_prog_active()
                    and getattr(lv, 'dungeon_number', None) == Level.GNOMISH_MINES
                    and getattr(lv, 'level_number', None) in (3, 4)
                )
                shop_mask = getattr(lv, 'shop', None)
                if shop_mask is not None and shop_mask.any():
                    y0, y1 = max(0, by - 2), min(shop_mask.shape[0], by + 3)
                    x0, x1 = max(0, bx - 2), min(shop_mask.shape[1], bx + 3)
                    if shop_mask[y0:y1, x0:x1].any():
                        near_peaceful_zone = True
                if not near_peaceful_zone and lv.key() in priest_lvls:
                    py_p, px_p = priest_lvls[lv.key()]
                    if max(abs(py_p - by), abs(px_p - bx)) <= 6 or any(
                        max(abs(int(ay) - by), abs(int(ax) - bx)) <= 5 for ay, ax in (getattr(lv, 'altars', None) or ())
                    ):
                        near_peaceful_zone = True
                if not near_peaceful_zone:
                    for my, mx in peaceful_npcs:
                        if max(abs(my - by), abs(mx - bx)) <= 5:
                            near_peaceful_zone = True
                            break
                if near_peaceful_zone:
                    yield True
                    self._remove_ring(cand_ring, 'EARLY_MECH shop/temple guard: removing unidentified potential-conflict ring')
                    if getattr(self, '_ring_trial', None) == cand_ring.glyphs[0]:
                        self._ring_trial = None
                    return
        trial = getattr(self, '_ring_trial', None)
        if trial is None or agent.blstats.time - getattr(self, '_ring_trial_t', -999) > 300:
            yield False
        ring = next((i for i in agent.inventory.items if i.category == nh.RING_CLASS and i.equipped and
                     i.glyphs[0] == trial), None)
        if ring is None:
            yield False
        if (jf_config.P30_SHOP_RING_AND_DEPTH17_V1 or jf_config.TRACK_A_SAFETY_V1) and ring.status != Item.CURSED:
            lv = agent.current_level()
            by, bx = int(agent.blstats.y), int(agent.blstats.x)
            near_shop = False
            shop_mask = getattr(lv, 'shop', None)
            if shop_mask is not None and shop_mask.any():
                y0, y1 = max(0, by - 2), min(shop_mask.shape[0], by + 3)
                x0, x1 = max(0, bx - 2), min(shop_mask.shape[1], bx + 3)
                if shop_mask[y0:y1, x0:x1].any():
                    near_shop = True
            if not near_shop:
                for _, my, mx, mon, _ in agent.get_visible_monsters():
                    if max(abs(int(my) - by), abs(int(mx) - bx)) <= 4:
                        g_id = int(agent.glyphs[my, mx])
                        mname = (getattr(mon, 'mname', '') or '').lower()
                        if (g_id in G.SHOPKEEPER or 'shopkeeper' in mname or 'priest' in mname
                                or 'watchman' in mname or 'watch captain' in mname):
                            if agent.monster_tracker.peaceful_monster_mask[my, mx]:
                                near_shop = True
                                break
            if near_shop:
                yield True
                self._remove_ring(ring, 'P30 shop/peaceful-NPC guard: removing unidentified trial ring')
                self._ring_trial = None
                return
        m = agent.message or ''
        pets = {MON.permonst(agent.glyphs[y, x]).mname for y, x in zip(*utils.isin(agent.glyphs, G.PETS).nonzero())
                if utils.adjacent((y, x), (agent.blstats.y, agent.blstats.x))}
        if not pets or not any(re.search(rf'The {re.escape(p)} (bites|hits|kicks|claws|scratches|butts)!', m) for p in pets):
            yield False
        yield True
        from . import item_id
        item_id.learn_names(agent, ring, ('conflict',), 'our pet attacked us right after we put it on')
        self._remove_ring(ring, 'pet attacked us: ring of conflict')
        self._ring_rejected.add(trial)
        self._ring_trial = None

    @utils.debug_log('combat_items')
    @Strategy.wrap
    def combat_items(self):
        """ITEM_USE in a fight: healing potions to keep HP up (not just at death's door) and attack wands at the most
        dangerous adjacent monster once the fight turns (fight_outlook losing or HP < 60% against a real threat)."""
        agent = self.agent
        bl = agent.blstats
        if not jf_config.ITEM_USE or agent.character.prop.polymorph or bl.time == getattr(self, '_iu_turn', -1):
            yield False
        adj = [m for m in agent.get_visible_monsters() if utils.adjacent((m[1], m[2]), (bl.y, bl.x)) and
               not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
        if not adj:
            if (jf_config.SOKO_CORRIDOR_WAND_V1
                    and agent.current_level().dungeon_number == Level.SOKOBAN
                    and not agent.character.prop.blind and not agent.character.prop.hallu):
                vis = agent.get_visible_monsters()
                pm = agent.monster_tracker.peaceful_monster_mask
                lvl = agent.current_level()
                y0, x0 = int(bl.y), int(bl.x)
                on_elb = (agent.inventory.engraving_below_me or '').lower() == 'elbereth'
                _HIGH_THREATS = frozenset({
                    'leocrotta', 'yeti', 'mountain centaur', 'forest centaur', 'plains centaur',
                    'water elemental', 'fire elemental', 'air elemental', 'earth elemental',
                    'soldier ant', 'fire ant', 'lieutenant', 'captain', 'sergeant',
                    'Green-elf', 'Grey-elf', 'Elf-lord', 'Elvenking', 'barrow wight',
                    'giant mummy', 'troll', 'rock troll', 'ice troll', 'mumak',
                    'winter wolf', 'owlbear', 'invisible stalker', 'ogre lord', 'ogre king',
                })
                # Find aligned high-threat hostiles at Chebyshev distance 2..5 with clear line of fire
                aligned = []
                for m in vis:
                    my, mx = int(m[1]), int(m[2])
                    if pm[my, mx]:
                        continue
                    dy, dx = my - y0, mx - x0
                    dist = max(abs(dy), abs(dx))
                    if not (2 <= dist <= 5):
                        continue
                    if not (dy == 0 or dx == 0 or abs(dy) == abs(dx)):
                        continue
                    mname = getattr(m[3], 'mname', '')
                    mlev = int(getattr(m[3], 'mlevel', 0))
                    if mlev < int(bl.experience_level) and mname not in _HIGH_THREATS:
                        continue
                    if on_elb and not self.dive._melee_ignores_elbereth(m[3]):
                        continue
                    sy = 0 if dy == 0 else (1 if dy > 0 else -1)
                    sx = 0 if dx == 0 else (1 if dx > 0 else -1)
                    clear = True
                    for k in range(1, dist):
                        cy, cx = y0 + sy * k, x0 + sx * k
                        if not lvl.walkable[cy, cx] or lvl.objects[cy, cx] in G.BOULDER or pm[cy, cx]:
                            clear = False
                            break
                    if clear:
                        aligned.append((dist, -mlev, sy, sx, m))
                if aligned:
                    aligned.sort()
                    _, _, sy, sx, target_m = aligned[0]
                    from .combat.wand_safety import safe_striking_path, wand_affects_species
                    pref = ('death', 'cold', 'fire', 'lightning', 'magic missile', 'sleep', 'striking')
                    safe_str = safe_striking_path(agent, sy, sx)
                    cands = []
                    for w in agent.inventory.items:
                        if (w.category != nh.WAND_CLASS or not w.is_unambiguous()
                                or agent.inventory.is_known_empty(w) or w.comment == 'EMPT'
                                or (callable(getattr(w, 'has_known_empty_charges', None)) and w.has_known_empty_charges())):
                            continue
                        wn = w.object.name
                        if wn not in pref or not wand_affects_species(wn, target_m[3]):
                            continue
                        if wn == 'striking' and not safe_str:
                            continue
                        if not agent.wand_ray_self_safe(w, wn, sy, sx, vis):
                            continue
                        cands.append((pref.index(wn), w))
                    if cands:
                        cands.sort(key=lambda pair: pair[0])
                        w_use = cands[0][1]
                        yield True
                        self._iu_turn = bl.time
                        agent.log(f'SOKO_CORRIDOR_WAND zapping {w_use.text!r} at {target_m[3].mname} dir={(sy, sx)}')
                        agent.zap(w_use, agent.calc_direction(y0, x0, y0 + sy, x0 + sx))
                        return
            yield False
        frac = bl.hitpoints / max(1, bl.max_hitpoints)
        try:
            losing = agent.losing_fight()
        except Exception:  # noqa: BLE001
            losing = False
        # (2026-10-10, David: 'fix all that unused item stuff') ITEM_USE_V3: the predicted end-HP fraction decides how
        # hard to spend items -- disc122 deaths still held known digging wands (79 games), striking (88), teleport
        # scrolls (45), healing potions (49): the 'lost fight' trigger came too late in burst deaths
        outlook = None
        if jf_config.ITEM_USE_V3:
            try:
                outlook = agent.fight_outlook()
            except Exception:  # noqa: BLE001
                outlook = None
            if outlook is not None and outlook < 0.25:
                losing = True
        # 0) (2026-10-10, David: 'are you using items intelligently?') ESCAPE FIRST in a lost fight: disc122 deaths still
        # held a known wand of digging in 79 games and a teleport scroll in 45, while a 6d4 healing potion barely dented a
        # leocrotta's damage. Lost fight -> dig down / teleport if this level allows it, before potions or wands.
        if (jf_config.ITEM_USE_ESCAPE or jf_config.ITEM_USE_V3) and losing and agent._instant_escape_ok():
            lvl_ = agent.current_level()
            if not (lvl_.shop[bl.y, bl.x] or lvl_.shop_interior[bl.y, bl.x]):
                dig = next((w for w in self._known(nh.WAND_CLASS, ('digging',), wand=True, top=True)), None) \
                    if agent._dig_down_possible() else None
                tele_ok = agent._teleport_possible()
                tscroll = next(iter(self._known(nh.SCROLL_CLASS, ('teleportation',), top=True)), None) if tele_ok else None
                twand = next(iter(self._known(nh.WAND_CLASS, ('teleportation',), wand=True, top=True)), None) \
                    if tele_ok else None
                if jf_config.FIND_SOKO_DIG_GUARD_V1 and dig is not None:
                    if self.milestone == Milestone.FIND_SOKOBAN and lvl_.dungeon_number == Level.DUNGEONS_OF_DOOM:
                        dt_dig = int(bl.time) - int(getattr(agent, '_last_dig_down_escape_t', -99))
                        if (dt_dig <= 10 or int(bl.depth) >= 12) and (tscroll is not None or twand is not None):
                            dig = None
                        elif dt_dig <= 3 and int(bl.depth) >= 11:
                            dig = None
                esc = dig or tscroll or twand
                if esc is not None:
                    yield True
                    self._iu_turn = bl.time
                    agent.log(f'ITEMUSE escape: {esc.text!r} at hp {bl.hitpoints}/{bl.max_hitpoints} '
                              f'adj={[m[3].mname for m in adj]}')
                    if esc is dig:
                        agent._last_dig_down_escape_t = int(bl.time)
                        agent.zap(dig, '>')
                    elif esc is tscroll:
                        with agent.atom_operation():
                            agent.step(A.Command.READ)
                            agent.type_text(agent.inventory.items.get_letter(tscroll))
                    else:
                        agent.zap(twand, '.')
                    agent.log(f'ITEMUSE escape result: {(agent.message or "")[:80]!r} now d{agent.blstats.depth}')
                    return
        # 1) healing potion
        pots = sorted(self._known(nh.POTION_CLASS, ('full healing', 'extra healing', 'healing'), top=True),
                      key=lambda i: ('full healing', 'extra healing', 'healing').index(i.object.name))
        if not pots and jf_config.SOKO_RESCUE_AND_COMBAT_V3 and frac >= 0.20:
            pots = sorted(self._known(nh.POTION_CLASS, ('full healing', 'extra healing', 'healing'), top=False),
                          key=lambda i: ('full healing', 'extra healing', 'healing').index(i.object.name))
        heal_amt = {'full healing': 400, 'extra healing': 26, 'healing': 15}
        if (jf_config.ITEM_USE_ESCAPE or jf_config.ITEM_USE_V3) and pots:
            # a plain healing potion (~15 HP) is worth a turn only when it changes the outcome
            pots = [p for p in pots if frac < 0.25 or heal_amt[p.object.name] >= 0.3 * bl.max_hitpoints] or \
                ([pots[0]] if frac < 0.15 else [])
        heal_frac_thr = 0.42 if jf_config.SOKO_RESCUE_AND_COMBAT_V3 else 0.33
        if pots and (frac < heal_frac_thr or (frac < 0.5 and losing)):
            yield True
            self._iu_turn = bl.time
            pot = agent.inventory.move_to_inventory(pots[0])
            agent.log(f'ITEMUSE heal: quaffing {pot.text!r} at hp {bl.hitpoints}/{bl.max_hitpoints} losing={losing}')
            agent.inventory.quaff(pot)
            return
        # 2) attack wand at the most dangerous adjacent monster
        on_elb = (agent.inventory.engraving_below_me or '').lower() == 'elbereth'
        try:
            import escalation
            if jf_config.SOKO_COMBAT_WAND_V1 and on_elb:
                threat = max(adj, key=lambda m: (
                    bool(self.dive._melee_ignores_elbereth(m[3])),
                    escalation.their_dpt(m[3].mname, bl.armor_class),
                ))
            else:
                threat = max(adj, key=lambda m: escalation.their_dpt(m[3].mname, bl.armor_class))
            tdpt = escalation.their_dpt(threat[3].mname, bl.armor_class)
        except Exception:  # noqa: BLE001
            threat, tdpt = adj[0], 0
        # v2 (disc117: 367 of 477 zaps were striking in fights the sword was winning -- turns -1113 +- 538): wands only
        # when the fight is predicted lost (or the alternative V1 rule with ITEM_USE_WAND_V1)
        dangerous = jf_config.ITEM_USE_V3 and ((outlook is not None and outlook < 0.5) or
                                               getattr(threat[3], 'mlevel', 0) >= bl.experience_level)
        if (jf_config.SOKO_41_WAND_UNLEASH_V1
                and agent.current_level().key() == (Level.SOKOBAN, 1)
                and not on_elb
                and (getattr(threat[3], 'mlevel', 0) >= 5
                     or tdpt >= 8
                     or (outlook is not None and outlook < 0.72)
                     or getattr(threat[3], 'mname', '') in (
                         'pyrolisk', 'troll', 'rock troll', 'ice troll', 'leocrotta', 'mumak',
                         'soldier ant', 'fire ant', 'cockatrice', 'chickatrice',
                         'fire elemental', 'air elemental', 'water elemental', 'earth elemental',
                         'winged gargoyle', 'warhorse', 'black unicorn', 'panther',
                         'carnivorous ape', 'elf-lord', 'Elvenking',
                     ))):
            dangerous = True
        # (2026-10-10) WAND_HP_TRIGGER: also below half HP when the threat could kill us within ~3 turns -- disc137: 106
        # non-faint deaths held 53 known wands of striking, 33 magic missile, 14 fire, 10 sleep (the 'losing' outlook
        # comes too late in burst deaths)
        hp_trigger = jf_config.WAND_HP_TRIGGER and frac < 0.5 and 3 * tdpt >= bl.hitpoints
        if not (losing or dangerous or hp_trigger or (jf_config.ITEM_USE_WAND_V1 and frac < 0.6 and
                                                      getattr(threat[3], 'mlevel', 0) >= bl.experience_level - 2)):
            yield False
        # speed potion in a dangerous fight (not already fast)
        if jf_config.ITEM_USE_V3 and not getattr(agent, '_fast_intrinsic', False):
            sp = self._known(nh.POTION_CLASS, ('speed',), top=True)
            if sp:
                yield True
                self._iu_turn = bl.time
                agent.log(f'ITEMUSE speed potion in a fight vs {threat[3].mname}')
                agent.inventory.quaff(agent.inventory.move_to_inventory(sp[0]))
                return
        dy, dx = threat[1] - bl.y, threat[2] - bl.x
        if jf_config.SOKO_COMBAT_WAND_V1:
            from .combat.wand_safety import safe_striking_path, wand_affects_species
            in_soko = agent.current_level().dungeon_number == Level.SOKOBAN
            safe_str = (not in_soko) or safe_striking_path(agent, dy, dx)
            pref = ('death', 'cold', 'fire', 'lightning', 'magic missile', 'sleep', 'striking')
            vis = agent.get_visible_monsters()
            cands = []
            for w in agent.inventory.items:
                if (w.category != nh.WAND_CLASS or agent.inventory.is_known_empty(w)
                        or w.comment == 'EMPT'
                        or (callable(getattr(w, 'has_known_empty_charges', None)) and w.has_known_empty_charges())):
                    continue
                if w.is_unambiguous():
                    wn = w.object.name
                    if wn not in pref:
                        continue
                    if not wand_affects_species(wn, threat[3]):
                        continue
                    if wn == 'striking' and not safe_str:
                        continue
                    if jf_config.SOKO_H2H_BUGFIX_V1 and wn in ('death', 'sleep'):
                        if not agent.wand_ray_self_safe(w, wn, dy, dx, vis):
                            continue
                    elif not (self._ray_safe(dy, dx) or agent.wand_ray_self_safe(w, wn, dy, dx, vis)):
                        continue
                    cands.append((pref.index(wn), w))
                elif w.objs and {o.name for o in w.objs} <= {'death', 'sleep'}:
                    if not (wand_affects_species('death', threat[3]) or wand_affects_species('sleep', threat[3])):
                        continue
                    if jf_config.SOKO_H2H_BUGFIX_V1:
                        if not agent.wand_ray_self_safe(w, 'death', dy, dx, vis):
                            continue
                    elif not (self._ray_safe(dy, dx) or agent.wand_ray_self_safe(w, 'death', dy, dx, vis)):
                        continue
                    cands.append((pref.index('sleep'), w))
            cands.sort(key=lambda pair: pair[0])
            wands = [w for _, w in cands]
        else:
            wands = self._known(nh.WAND_CLASS, ('sleep', 'striking', 'cold', 'fire', 'lightning', 'magic missile'), wand=True,
                                top=True)
            pref = ('sleep', 'striking', 'cold', 'fire', 'lightning', 'magic missile') if not jf_config.ITEM_USE_WAND_V1 else \
                ('striking', 'sleep', 'cold', 'fire', 'lightning', 'magic missile')
            # a Valkyrie is cold resistant: a bouncing cold ray can't hurt her (role.c: Valkyries start with cold res)
            cold_ok = jf_config.WAND_HP_TRIGGER and agent.character.role == agent.character.VALKYRIE
            wands = [w for w in sorted(wands, key=lambda w: pref.index(w.object.name))
                     if w.object.name == 'striking' or (w.object.name == 'cold' and cold_ok) or self._ray_safe(dy, dx)]
            if jf_config.L1_COMBAT_WAND_FIX_V1 and wands:
                from .combat.wand_safety import safe_striking_path, wand_affects_species
                in_soko = agent.current_level().dungeon_number == Level.SOKOBAN
                safe_str = (not in_soko) or safe_striking_path(agent, dy, dx)
                wands = [w for w in wands
                         if wand_affects_species(w.object.name, threat[3])
                         and (w.object.name != 'striking' or safe_str)]
        if jf_config.TRACK_A_SAFETY_V1 and wands:
            from .combat.wand_safety import wand_ray_endangers_shop
            _vis_ci = agent.get_visible_monsters()
            wands = [
                w for w in wands
                if not wand_ray_endangers_shop(
                    agent,
                    w.object.name if w.is_unambiguous() else 'sleep',
                    dy, dx, item=w, monsters=_vis_ci,
                )
            ]
        if not wands or agent.current_level().shop[bl.y, bl.x]:
            yield False
        # Healing/escape/speed above retain priority. Only defer an offensive
        # zap that would invalidate the already working emergency hold.
        from .combat.fight_heur import preserve_critical_elbereth
        high_dpt_risk = (
            jf_config.SOKO_FEYE_RANGED_AND_ITEMUSE_V1
            and tdpt > 0
            and (
                (bl.hitpoints < 0.55 * bl.max_hitpoints and bl.hitpoints / tdpt < 3.0)
                or (jf_config.ITEMUSE_DEFER_FAST_KILLER_V1
                    and bl.hitpoints < 0.75 * bl.max_hitpoints
                    and bl.hitpoints / tdpt < 2.6)
            )
        )
        if preserve_critical_elbereth(agent, losing=losing or high_dpt_risk):
            if getattr(self, '_iu_elbereth_notice', None)!=bl.time:
                self._iu_elbereth_notice=bl.time
                agent.log('ITEMUSE deferred offensive wand: intact Elbereth during critical or losing fight')
            yield False
            return
        if jf_config.ITEMUSE_ELBERETH_DEFER_AND_TIN_FIX_V1 and (
                losing or high_dpt_risk or bl.hitpoints < 0.40 * bl.max_hitpoints):
            from .combat.fight_heur import in_gehennom
            w0 = wands[0]
            w0_is_death = w0.is_unambiguous() and w0.object.name == 'death'
            dive = self.dive
            adj_mons = [
                m for m in agent.get_visible_monsters()
                if max(abs(int(m[1]) - int(bl.y)), abs(int(m[2]) - int(bl.x))) <= 1
                and not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]
            ]
            if (not w0_is_death
                    and (agent.inventory.engraving_below_me or '').lower() != 'elbereth'
                    and not in_gehennom(agent)
                    and not agent.character.prop.blind and not agent.character.prop.hallu
                    and agent.can_engrave() and not agent.elbereth_blocked()
                    and not dive.shot_recently() and not dive.pyrolisk_gaze_exposed()
                    and adj_mons
                    and not any(dive._melee_ignores_elbereth(m[3]) for m in adj_mons)
                    and (
                        agent._elbereth_wand() is not None
                        or bl.hitpoints < 0.40 * bl.max_hitpoints
                        or (high_dpt_risk and (
                            agent.current_level().dungeon_number == Level.SOKOBAN
                            or any(getattr(m[3], 'mmove', 0) > 12 for m in adj_mons)
                        ))
                    )):
                if getattr(self, '_iu_engrave_defer_t', None) != bl.time:
                    self._iu_engrave_defer_t = bl.time
                    agent.log(
                        f'ITEMUSE deferred {w0.text!r} so elbereth_rest can engrave vs '
                        f'{[m[3].mname for m in adj_mons]} (hp {bl.hitpoints}/{bl.max_hitpoints})'
                    )
                yield False
                return
        yield True
        self._iu_turn = bl.time
        w = wands[0]
        agent.log(f'ITEMUSE wand: zapping {w.text!r} at {threat[3].mname} (hp {bl.hitpoints}/{bl.max_hitpoints}, '
                  f'losing={losing}, their dpt {tdpt:.1f})')
        agent.zap(w, agent.calc_direction(bl.y, bl.x, threat[1], threat[2]))

    @utils.debug_log('local_boundary')
    @Strategy.wrap
    def local_boundary_step(self):
        from .local_boundary_policy import LocalBoundaryPolicy
        policy=getattr(self,'_local_boundary_policy',None)
        if policy is None:
            policy=self._local_boundary_policy=LocalBoundaryPolicy(self.agent,jf_config.LOCAL_BOUNDARY_MODEL)
        proposal=policy.proposal()
        if jf_config.LOCAL_BOUNDARY_QUERY_ONLY:
            if proposal is not None and not getattr(self,'_boundary_query_match_logged',False):
                self._boundary_query_match_logged=True
                self.agent.log('LOCAL boundary query-only supported choice; no execution')
            yield False
            return
        yield proposal is not None
        policy.execute(proposal)

    @utils.debug_log('local_items')
    @Strategy.wrap
    def local_items_step(self):
        """Explicit trained local artifact, same native item guards, zero consults."""
        if not jf_config.LOCAL_ITEM_MODEL:
            yield False
        from .local_item_policy import load_local_item_policy
        policy = getattr(self, '_local_item_policy', None)
        if policy is None:
            policy = self._local_item_policy = load_local_item_policy(self.agent, jf_config.LOCAL_ITEM_MODEL)
            self.agent.log('LOCAL item model loaded sha256=' + policy.sha256)
        proposal = policy.propose()
        selected = proposal.get('selected') if proposal else None
        action = proposal['packet']['legal_actions'].get(selected) if proposal else None
        if not action or action.get('action') != 'item':
            yield False
        snapshot = proposal['packet']['snapshot_id']
        if getattr(self, '_local_item_last_snapshot', None) == snapshot:
            yield False
        yield True
        self._local_item_last_snapshot = snapshot
        policy.execute(proposal)

    def inventory_followup_pending(self):
        advisor=self.__dict__.get('_item_id_advisor')
        if advisor is None:
            return False
        if advisor.handoff.pending_decision:
            return True
        # A current-square acquisition can disappear on the very next move.
        # Bypass only the outer polling timer, never prepare()'s own safety,
        # turn-gap, backoff, seen-signature or exact execution bindings.
        if jf_config.ITEM_ID_LOCAL_ACQUISITION_HANDOFF is True:
            from .item_id_armor_acquire import candidates
            plans = [plan for plan in candidates(self.agent, advisor.executor)
                     if advisor._method_key(plan) not in advisor.attempted_methods]
            if plans:
                import json
                key = json.dumps(plans, sort_keys=True)
                if key != getattr(self, '_local_acquisition_poll_key', None):
                    self._local_acquisition_poll_key = key
                    self.agent.log('ITEM_ID local_acquisition_poll ' + json.dumps(
                        dict(actions=plans, reason='local capability bypasses outer timer only'), sort_keys=True))
                return True
        return False

    @utils.debug_log('item_id_advisor')
    @Strategy.wrap
    def item_id_advisor_step(self, _owned_soko=False):
        from .soko_inventory import active
        if (active(self.agent) and not _owned_soko) or (_owned_soko and not active(self.agent)):
            yield False
            return  # The inventory-only interruption owns this consultation.
        from .item_id_advisor import ItemIDAdvisor
        advisor = self.__dict__.get('_item_id_advisor')
        if advisor is None:
            advisor = self._item_id_advisor = ItemIDAdvisor(self.agent)
        proposal = advisor.prepare(shadow=True)
        if proposal is None and not advisor.observation_needed():
            yield False
            return
        yield True
        # Public inventory observations belong to Python, not a paid BUC plan.
        advisor.observe()
        proposal = advisor.prepare(shadow=True)
        if proposal is None:
            return
        if not jf_config.GEMINI_ITEM_ID:
            advisor.shadow_continue(proposal)
            return
        result = advisor.consult(proposal)
        if result is not None:
            # Continue may adopt/clear a persistent objective. execute still
            # rechecks its fresh public snapshot and issues no command.
            advisor.execute(result)
        # A verified identify read, food quote or retained-plan step can enable
        # a next bounded decision. Food quotes do not change inventory, but
        # ordinary movement can lose their adjacent sale/purchase opportunity. Finish the handoff before ordinary skills take over;
        # the outer ten-turn strategy timer must not suppress the fresh event.
        while advisor.handoff.pending_decision:
            proposal = advisor.prepare(shadow=True)
            if proposal is None:
                if advisor.followup_must_wait():
                    self.agent.log('ITEM_ID followup_deferred unsafe_or_unavailable_boundary')
                    break
                advisor.handoff.consume_decision()
                advisor.read_replan = False
                advisor.trade_replan = False
                advisor.plan_replan = False
                break
            if not jf_config.GEMINI_ITEM_ID:
                advisor.shadow_continue(proposal)
                break
            result = advisor.consult(proposal)
            if result is None:
                break
            if result is not None:
                advisor.execute(result)

    @utils.debug_log('haiku_items')
    @Strategy.wrap
    def haiku_items_step(self):
        """HAIKU_ITEMS: ask Haiku 5.5 for item actions in a calm moment and run the safe ones (autoascend/haiku_items.py)"""
        from .haiku_items import HaikuItems
        hi = self.__dict__.get('_haiku')
        if hi is None:
            hi = self._haiku = HaikuItems(self.agent)
        if not jf_config.HAIKU_DRY and hi.amulet_recovery_ready():
            yield True
            previous = getattr(self.agent, '_haiku_item_transaction', False)
            self.agent._haiku_item_transaction = True
            try:
                hi.recover_amulet()
            finally:
                self.agent._haiku_item_transaction = previous
            return
        if not hi.due():
            yield False
            return
        plan = hi.ask()
        plan = hi.executable(plan) if plan else []
        if not plan or jf_config.HAIKU_DRY:
            yield False
            return
        self.agent.log('HAIKU handoff eligible')
        yield True
        self.agent.log('HAIKU handoff executing')
        previous = getattr(self.agent, '_haiku_item_transaction', False)
        self.agent._haiku_item_transaction = True
        try:
            did = hi.execute_consultation(plan)
            self.agent.log(f'HAIKU handoff completed: {did} actions')
        except Exception as error:
            hi.record_interruption(error)
            self.agent.log(f'HAIKU handoff interrupted: {type(error).__name__}; stage={getattr(hi, "_execution_stage", "unknown")}')
            raise
        finally:
            self.agent._haiku_item_transaction = previous

    @utils.debug_log('calm_items')
    @Strategy.wrap
    def calm_items(self):
        """ITEM_USE between fights: enchant the wielded weapon (read.c: safe while spe <= 5), remove curse on cursed
        worn gear, zap speed monster at ourselves once (zap.c: intrinsic Fast), magic mapping on a deep level whose
        down stairs we haven't found after 300 turns, quaff gain level / gain ability."""
        agent = self.agent
        bl = agent.blstats
        in_soko = agent.current_level().dungeon_number == Level.SOKOBAN
        _econ_ctrl = None
        _econ_soko_calm = False
        if jf_config.ITEM_ECONOMY_MODE:
            from .item_economy import get_controller as _get_econ_ctrl, pack_deploy_enabled as _econ_pack_deploy
            _econ_ctrl = _get_econ_ctrl(agent)
            if _econ_ctrl is not None:
                _econ_ctrl.flush_deferred_beliefs()
            _econ_soko_calm = _econ_pack_deploy(agent)
        if not jf_config.ITEM_USE or agent.character.prop.polymorph or agent.character.prop.blind or \
                agent.get_visible_monsters() or bl.hitpoints < 0.5 * bl.max_hitpoints or \
                (in_soko and not jf_config.SOKO_CALM_ITEMS_V1 and not _econ_soko_calm):
            yield False
        cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION]) if agent.last_observation is not None else 0
        if cond & (nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU):
            yield False
        act = None
        wep = agent.inventory.items.main_hand
        ew = self._known(nh.SCROLL_CLASS, ('enchant weapon',))
        # unknown enchantment counts as safe: mkobj.c weapons are +0 most of the time (itemmistakes: 16 games carried EW)
        if ew and wep is not None and wep.is_weapon() and (wep.modifier is None or wep.modifier <= 5):
            act = ('read', ew[0], f'enchant weapon on {wep.text!r}')
        rc = self._known(nh.SCROLL_CLASS, ('remove curse',))
        if act is None and rc and (getattr(agent, '_punished', False) or any(
                i.equipped and 'cursed' in (i.text or '').replace('uncursed', '') for i in agent.inventory.items)):
            act = ('read', rc[0], 'remove curse (cursed gear)')
        sm = self._known(nh.WAND_CLASS, ('speed monster',), wand=True)
        if act is None and sm and not getattr(agent, '_fast_intrinsic', False):
            act = ('zapself', sm[0], 'speed monster at self')
        lvl = agent.current_level()
        mm = self._known(nh.SCROLL_CLASS, ('magic mapping',))
        if act is None and mm and not in_soko and bl.depth >= 5 and not utils.isin(lvl.objects, G.STAIR_DOWN).any() and \
                bl.time - getattr(self, '_iu_level_since', {}).setdefault(lvl.key(), bl.time) > 300:
            act = ('read', mm[0], 'magic mapping (no down stairs found)')
        if act is None and jf_config.ITEM_USE:
            idn = self._known(nh.SCROLL_CLASS, ('identify',))
            _id_cats = (nh.RING_CLASS, nh.WAND_CLASS, nh.AMULET_CLASS, nh.POTION_CLASS, nh.SCROLL_CLASS)
            _use_econ_id_filter = False
            if jf_config.ITEM_ECONOMY_MODE and _econ_ctrl is not None:
                from .item_economy import idmenu_voi_enabled as _econ_voi_c
                if _econ_voi_c(agent):
                    _use_econ_id_filter = True
            if _use_econ_id_filter:
                unknown_good = [i for i in agent.inventory.items if _econ_ctrl.is_high_voi_id_candidate(i)]
            else:
                unknown_good = [i for i in agent.inventory.items if not i.is_unambiguous() and i.category in _id_cats]
            if idn and unknown_good:
                act = ('read', idn[0], 'identify (unknown items carried)')
        yielded_early = False
        if act is None and jf_config.ITEM_USE:
            ea = self._known(nh.SCROLL_CLASS, ('enchant armor',))
            worn = armor_enchantment_targets(agent.inventory.items)
            lim = lambda i: 5 if 'elven' in (i.text or '') else 3
            over = [i for i in worn if i.modifier is not None and i.modifier > lim(i)]
            # (2026-10-10) doctrine: take the over-limit piece off, read, wear it again (wear_best_stuff/REWEAR puts it
            # back) -- itsm1 s96260 carried a known enchant armor 500+ turns because its small shield was +4.
            # Not under a cloak (a suit needs the cloak off first) and not cursed (it can't come off)
            if ea and over and len(over) < len(worn) and \
                    all(i.status != Item.CURSED and not (i is agent.inventory.items.suit and
                                                         agent.inventory.items.cloak is not None) for i in over):
                yielded_early = True
                yield True
                for i in over:
                    agent.log(f'ITEMUSE enchant armor: taking off {i.text!r} first (over the safe limit)')
                    try:
                        agent.inventory.takeoff(i)
                    except (AgentPanic, AssertionError) as e:
                        agent.log(f'ITEMUSE enchant armor: takeoff failed: {e}')
                    agent.inventory.items.update(force=True)
                # read now, in the same action (REWEAR would put the piece back before the next calm_items call)
                worn = armor_enchantment_targets(agent.inventory.items)
                over = [i for i in worn if i.modifier is not None and i.modifier > lim(i)]
                ea = self._known(nh.SCROLL_CLASS, ('enchant armor',))
                if over or not worn or not ea:
                    return
            if ea and worn and not over:
                act = ('read', ea[0], 'enchant armor')
        gp = self._known(nh.POTION_CLASS, ('gain level', 'gain ability'))
        if act is None and gp:
            act = ('quaff', gp[0], gp[0].object.name)
        if act is None and _econ_ctrl is not None:
            _econ_am = _econ_ctrl.select_known_amulet_to_wear()
            if _econ_am is not None:
                act = ('puton_amulet', _econ_am, f'equip known {_econ_am.object.name}')
            else:
                _econ_rg = _econ_ctrl.select_known_ring_to_wear(self)
                if _econ_rg is not None:
                    act = ('puton_ring', _econ_rg, f'equip known ring {_econ_rg.object.name}')
                else:
                    _worn_ea = armor_enchantment_targets(agent.inventory.items)
                    _lim_ea = lambda i: 5 if 'elven' in (i.text or '') else 3
                    _over_ea = any(i.modifier is not None and i.modifier > _lim_ea(i) for i in _worn_ea)
                    _soko_scr = _econ_ctrl.select_soko_safe_scroll(worn_over_limit=_over_ea)
                    if _soko_scr is not None:
                        act = ('read_soko_safe', _soko_scr, f'soko safe scroll {_soko_scr[0].text!r}')
        if act is None and _econ_soko_calm and agent.inventory.items.free_slots() >= 2:
            # Unpack known emergency heals / speed / scare monster / charged attack wands from bags so combat_items & TE2 see them!
            # Guard Sokoban weight budget (<=550 aum) so unpacking never triggers >600 diagonal squeeze failure!
            top_ids = {id(i) for i in agent.inventory.items}
            cur_wt = int(agent.inventory.items.total_weight)
            bagged_combat = [
                i for i in flatten_items(agent.inventory.items)
                if id(i) not in top_ids and i.is_unambiguous() and i.shop_status == Item.NOT_SHOP
                and (not in_soko or cur_wt + i.unit_weight(with_content=False) <= 550)
                and i.status != Item.CURSED and (
                    (i.category == nh.POTION_CLASS and i.object.name in ('full healing', 'extra healing', 'healing', 'speed'))
                    or (i.category == nh.SCROLL_CLASS and i.object.name in ('scare monster', 'teleportation', 'remove curse'))
                    or (i.category == nh.WAND_CLASS and not agent.inventory.is_known_empty(i)
                        and i.comment != 'EMPT' and not i.has_known_empty_charges()
                        and i.object.name in ('death', 'fire', 'cold', 'lightning', 'sleep', 'magic missile', 'striking', 'digging', 'teleportation'))
                )
            ]
            if bagged_combat:
                act = ('unpack', bagged_combat[0], f'unpack combat {bagged_combat[0].object.name}')
        if act is None and _econ_ctrl is not None and in_soko:
            _soko_wand = _econ_ctrl.select_soko_engrave_wand()
            if _soko_wand is not None:
                act = ('engrave_wand', _soko_wand, f'soko engrave-ID {_soko_wand.text!r}')
        # (bundle 6, borrow audit: BotHack mainbot.clj:1931-1937) MAXHP_QUAFF: at full HP a healing potion raises max HP
        # for good (potion.c healup: uncursed healing +1, extra +2, full +4; blessed more). Keep the 2 best for
        # emergencies (full healing first), drink the rest one per calm moment
        if act is None and jf_config.MAXHP_QUAFF and bl.hitpoints >= bl.max_hitpoints:
            rank = {'full healing': 0, 'extra healing': 1, 'healing': 2}
            heals = sorted(self._known(nh.POTION_CLASS, tuple(rank)), key=lambda i: rank[i.object.name])
            units = [i for i in heals for _ in range(max(1, i.count))]
            if len(units) > 2:
                act = ('quaff', units[-1], f'{units[-1].object.name} at full HP (max HP {bl.max_hitpoints})')
        if act is None:
            yield False
        if not yielded_early:
            yield True
        kind, item, why = act
        _soko_scroll_look = None
        if kind == 'read_soko_safe':
            item, _soko_scroll_look = item
            if _econ_ctrl is not None:
                _econ_ctrl.mark_soko_scroll_read(_soko_scroll_look)
        item = agent.inventory.move_to_inventory(item)
        letter = agent.inventory.items.get_letter(item)
        from .item.consultation import inventory_snapshot, record_bot_receipt
        before_public = inventory_snapshot(agent)
        agent.log(f'ITEMUSE {why}: {item.text!r}')
        if kind == 'unpack':
            pass  # move_to_inventory() above already unpacked it into main inventory
        elif kind == 'engrave_wand':
            im = agent.inventory.item_manager
            try:
                with agent.atom_operation():
                    wand_types = agent.inventory._engrave_single_wand(item)
                    if wand_types is None:
                        if _econ_ctrl is not None:
                            _econ_ctrl.mark_soko_engrave_tile_blocked()
                    else:
                        im._glyph_to_possible_wand_types[item.glyphs[0]] = wand_types
                        im._already_engraved_glyphs.add(item.glyphs[0])
                        im.possible_objects_from_glyph(item.glyphs[0])
                        agent.log(f'ITEMUSE soko engrave-ID {item.text!r}: {[o.name for o in wand_types]}')
            except (AgentPanic, AssertionError) as e:
                agent.log(f'ITEMUSE soko engrave-ID failed: {e}')
                if _econ_ctrl is not None:
                    _econ_ctrl.mark_soko_engrave_tile_blocked()
        elif kind == 'puton_amulet':
            def _gen_am():
                if 'What do you want to put on?' in agent.single_message:
                    yield letter
            with agent.atom_operation():
                agent.step(A.Command.PUTON, _gen_am())
            agent.inventory.items.update(force=True)
            if _econ_ctrl is not None and not any(
                i.category == nh.AMULET_CLASS and i.equipped for i in agent.inventory.items
            ):
                _econ_ctrl.mark_amulet_rejected(item)
        elif kind == 'puton_ring':
            def _gen_rg():
                if 'What do you want to put on?' in agent.single_message:
                    yield letter
                if 'Which ring-finger' in agent.single_message:
                    main = agent.inventory.items.main_hand
                    yield 'l' if main is not None and main.status == Item.CURSED else 'r'
            with agent.atom_operation():
                agent.step(A.Command.PUTON, _gen_rg())
            put_msg = agent.message or ''
            agent.inventory.items.update(force=True)
            if not any(i.category == nh.RING_CLASS and i.equipped and i.glyphs and item.glyphs
                       and i.glyphs[0] == item.glyphs[0] for i in agent.inventory.items):
                self._record_ring_access_failure(item, put_msg)
                if item.glyphs:
                    self._ring_rejected.add(item.glyphs[0])
        elif kind in ('read', 'read_soko_safe'):
            with agent.atom_operation():
                agent.step(A.Command.READ)
                if 'What do you want to read?' in (agent.single_message or agent.message):
                    agent.type_text(letter)
                else:
                    agent.step(A.Command.ESC)
            if kind == 'read_soko_safe' and jf_config.ITEM_ID_MSGS:
                from . import item_id
                item_id.learn(agent, item, agent.message or '')
        elif kind == 'quaff':
            agent.inventory.quaff(item)
        else:
            agent.zap(item, '.')
            if 'faster' in (agent.message or '') or 'Your legs' in (agent.message or ''):
                agent._fast_intrinsic = True
            agent._fast_intrinsic = True     # once either way: a second zap only wastes charges
        message = agent.message or ''
        agent.log(f'ITEMUSE result: {message[:90]!r}')
        agent.inventory.items.update(force=True)
        record_bot_receipt(agent, why, before_public, message)

    @utils.debug_log('regen_ring_manage')
    @Strategy.wrap
    @migrated('regen_ring_manage')
    def regen_ring_manage(self):
        """(2026-10-09, David: 'a whole separate strategy for regeneration ... taking it off and putting it on before
        battles') REGEN_RING: a known ring of regeneration heals 1 HP every turn (allmain.c) but costs 1 nutrition every
        other turn (eat.c gethungry) -- wear it only while it pays: on when HP < 60% or a fight is going badly / hostiles
        are close with HP < 85%; off again at full HP with nothing hostile in view. Never touched while cursed/stuck."""
        agent = self.agent
        bl = agent.blstats
        if agent.character.prop.polymorph:
            yield False
        regen = [i for i in agent.inventory.items if i.category == nh.RING_CLASS and i.is_unambiguous() and
                 i.object.name == 'regeneration' and 'cursed' not in i.text.replace('uncursed', '')]
        if not regen:
            yield False
        worn = next((i for i in regen if i.equipped), None)
        rings_worn = [i for i in agent.inventory.items if i.category == nh.RING_CLASS and i.equipped]
        hostile = agent.get_visible_monsters()
        frac = bl.hitpoints / max(1, bl.max_hitpoints)
        hungry = bl.hunger_state >= Hunger.HUNGRY
        if worn is None:
            losing = False
            try:
                losing = bool(hostile) and agent.losing_fight()
            except Exception:  # noqa: BLE001
                pass
            want = not hungry and len(rings_worn) < 2 and \
                (frac < 0.6 or losing or (hostile and frac < 0.85))
            if not want or agent.hands_welded():
                yield False
            yield True
            ring = regen[0]
            letter = agent.inventory.items.get_letter(ring)

            def gen():
                if 'What do you want to put on?' not in agent.single_message:
                    return
                yield letter
                if 'Which ring-finger' in agent.single_message:
                    yield 'l' if any('right' in (i.text or '') for i in rings_worn) else 'r'

            with agent.atom_operation():
                agent.step(A.Command.PUTON, gen())
            agent.log(f'REGEN on at hp {bl.hitpoints}/{bl.max_hitpoints} (hostiles {len(hostile)}): '
                      f'{(agent.message or "")[-60:]!r}')
            agent.inventory.items.update(force=True)
            return
        # worn: take it off when it no longer pays
        if not (bl.hitpoints >= bl.max_hitpoints and not hostile) and not (hungry and frac >= 0.6 and not hostile):
            yield False
        yield True
        self._remove_ring(worn, f'regeneration not needed (hp {bl.hitpoints}/{bl.max_hitpoints}, hunger {bl.hunger_state})')

    @utils.debug_log('pet_buc_test')
    @Strategy.wrap
    def pet_buc_test(self):
        """(2026-10-09) PET_BUC_TEST (docs/id_techniques.md 1b, dogmove.c:1075-1099/1207-1217): a tame pet won't step on
        a square holding a cursed object unless it has no other choice, and when it does the game prints 'The <pet>
        steps reluctantly over <obj>.' Drop one unknown-BUC ring/amulet on our square, step orthogonally aside (udist 1:
        the pet rarely picks things up next to us, dog_invent), wait up to 15 turns: 'reluctantly' -> cursed, the pet
        standing on it silently -> not cursed. Unlocks the ring/amulet wear-tests, which need 'not cursed'."""
        agent = self.agent
        bl = agent.blstats
        level = agent.current_level()
        if agent.character.prop.hallu or agent.character.prop.blind or agent.character.prop.polymorph or \
                agent.get_visible_monsters() or bl.hitpoints < 0.8 * bl.max_hitpoints or \
                bl.hunger_state >= Hunger.WEAK or level.dungeon_number == Level.SOKOBAN or \
                level.shop[bl.y, bl.x] or level.shop_interior[bl.y, bl.x]:
            yield False
        pets = list(zip(*utils.isin(agent.glyphs, G.PETS).nonzero()))
        if len(pets) != 1:
            yield False
        py, px = pets[0]
        if max(abs(py - bl.y), abs(px - bl.x)) > 4:
            yield False
        ok, bad = agent.__dict__.setdefault('_pet_ok', set()), agent.__dict__.setdefault('_pet_cursed', set())
        tried = self.__dict__.setdefault('_pet_tried', {})

        def key(i):
            return (i.glyphs[0] if i.glyphs else None, agent.inventory.items.get_letter(i))

        cand = next((i for i in agent.inventory.items if (i.category in (nh.RING_CLASS, nh.AMULET_CLASS) or
                                                          (jf_config.ARMOR_WEAR_ID and i.category == nh.ARMOR_CLASS and
                                                           not i.is_unambiguous())) and
                     not i.equipped and not getattr(i, 'buc_seen', True) and key(i) not in ok and
                     key(i) not in bad and tried.get(key(i), 0) < 2), None)
        if cand is None:
            yield False
        # our square: plain floor, nothing on it (food there silences the message); an orthogonal free neighbour
        if level.objects[bl.y, bl.x] not in G.FLOOR or (agent.inventory.items_below_me or []):   # cached: no steps before yield
            yield False
        y0, x0 = int(bl.y), int(bl.x)
        side = [(y0 + dy, x0 + dx) for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0))
                if 0 <= y0 + dy < level.walkable.shape[0] and 0 <= x0 + dx < level.walkable.shape[1] and
                level.walkable[y0 + dy, x0 + dx] and level.objects[y0 + dy, x0 + dx] in G.FLOOR and
                (y0 + dy, x0 + dx) != (py, px)]
        if not side:
            yield False
        yield True
        k = key(cand)
        tried[k] = tried.get(k, 0) + 1
        letter = k[1]

        def gen():
            if 'What do you want to drop?' in (agent.single_message or agent.message or ''):
                yield letter

        with agent.atom_operation():
            agent.step(A.Command.DROP, gen())
        agent.inventory.items.update(force=True)
        # step aside on the side away from the pet
        sy, sx = max(side, key=lambda p: abs(p[0] - py) + abs(p[1] - px))
        verdict = None
        try:
            agent.move(sy, sx)
            # (2026-10-10) the pet may step onto the item during our own step aside: that message counts too (hunt8: the
            # 'reluctantly' came with the move, the next turn saw the pet on the square -> 'not cursed'; it was a cursed
            # ring of hunger, put on and stuck)
            first_msg = agent.message or ''
            pet_was_elsewhere = agent.glyphs[y0, x0] not in G.PETS and 'swap places' not in first_msg
            for _ in range(15):
                if first_msg is not None and 'reluctantly over' in first_msg:
                    verdict = 'cursed'
                    break
                first_msg = None
                agent.search()
                m = agent.message or ''
                if os.environ.get('JF_PETBUC_TRACE') == '1':
                    pp = [(int(a), int(b)) for a, b in zip(*utils.isin(agent.glyphs, G.PETS).nonzero())]
                    agent.log(f'PETBUC trace t{agent.blstats.time} pets={pp} drop={(y0, x0)} msg={m[:90]!r}')
                if 'reluctantly over' in m:
                    verdict = 'cursed'
                    break
                if 'picks up' in m and cand.text.split(' (')[0].split(' ', 1)[-1] in m:
                    verdict = 'not cursed (pet took it)'
                    # dog_invent: the pet drops what it carries near us soon after ('<pet> drops <obj>.'); wait for it
                    # and fetch it from the pet's square (idsm9: 2 of 3 tests ended with the ring in the pet's mouth)
                    for _ in range(40):
                        agent.search()
                        m2 = agent.message or ''
                        if ' drops ' in m2 and 'ring' in m2 or ' drops ' in m2 and 'amulet' in m2:
                            pp = list(zip(*utils.isin(agent.glyphs, G.PETS).nonzero()))
                            if pp:
                                fy, fx = pp[0]
                                agent.go_to(fy, fx)
                                got = [i for i in agent.inventory.get_items_below_me() if i.category == cand.category]
                                if got:
                                    agent.inventory.pickup(got[:1])
                            break
                        if agent.get_visible_monsters():
                            break
                    break
                # only a pet that walked onto it by itself counts: stepping aside into the pet's square swaps us, which
                # puts the pet on the item without dogmove's cursed check (petbuc1 trace: s10949's cursed ring of hunger
                # read 'not cursed', pet on the square at the first look, no message)
                if agent.glyphs[y0, x0] in G.PETS and pet_was_elsewhere:
                    verdict = 'not cursed'
                    break
                pet_was_elsewhere = agent.glyphs[y0, x0] not in G.PETS
                if agent.get_visible_monsters():
                    break
        finally:
            # go back for it either way
            if (agent.blstats.y, agent.blstats.x) != (y0, x0):
                try:
                    agent.go_to(y0, x0)
                except (AgentChangeStrategy, AgentFinished):
                    raise
                except AgentPanic:
                    pass
            below = [i for i in agent.inventory.get_items_below_me() if i.category == cand.category] \
                if (agent.blstats.y, agent.blstats.x) == (y0, x0) else []
            if below:
                agent.inventory.pickup(below[:1])
        agent.inventory.items.update(force=True)
        back = next((i for i in agent.inventory.items if i.category == cand.category and i.glyphs and
                     i.glyphs[0] == k[0] and not i.equipped), None)
        if verdict is not None and back is not None:
            (bad if verdict == 'cursed' else ok).add(key(back))
        agent.log(f'PETBUC {cand.text!r}: {verdict} (back={back.text if back else None!r})')

    @utils.debug_log('sink_ring_test')
    @Strategy.wrap
    def sink_ring_test(self):
        """(2026-10-09, David: 'wouldn't it be great to find a ring of slow digestion? identifying rings using sinks')
        SINK_RING_ID: drop each unidentified, unworn ring down a sink on this level (do.c dosinkring). Every message
        names the ring type (item_id.SINK_MSGS); slow digestion and searching always come back, others 1/20. An unknown
        ring is worth ~nothing to the bot (it only wears known good rings), the ID covers every later ring of that look."""
        agent = self.agent
        if agent.character.prop.hallu or agent.character.prop.blind or agent.character.prop.polymorph or \
                agent.get_visible_monsters():
            yield False
        cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION]) if agent.last_observation is not None else 0
        if cond & (nh.BL_MASK_LEV | nh.BL_MASK_HALLU | nh.BL_MASK_BLIND | nh.BL_MASK_CONF | nh.BL_MASK_STUN):
            yield False
        tested = self.__dict__.setdefault('_sink_tested', set())

        def _sinkable(i):
            # (2026-10-09, docs/item_goals.md #3) the sink destroyed 12 levitation / 8 poison res / 5 free action rings
            # in disc102/103. Sink only what's cheap to lose: a duplicate look, a ring a trial wear left silent (slow
            # digestion and searching come back anyway), a known-cursed one (no trial), or the 100 zm group
            if not jf_config.SINK_SELECTIVE:
                return True
            dup = sum(1 for j in agent.inventory.items if j.category == nh.RING_CLASS and j.glyphs and
                      j.glyphs[0] == i.glyphs[0]) >= 2
            silent = i.glyphs[0] in self._ring_rejected
            cursed = 'cursed' in (i.text or '').replace('uncursed', '')
            cheap = bool(i.objs) and all(getattr(o, 'cost', 999) <= 100 for o in i.objs)
            return dup or silent or cursed or cheap
        ring = next((i for i in agent.inventory.items if i.category == nh.RING_CLASS and not i.equipped and
                     not i.is_unambiguous() and i.glyphs and i.glyphs[0] not in tested and _sinkable(i)), None)
        if ring is None:
            yield False
        level = agent.current_level()
        mask = utils.isin(level.objects, G.SINK)
        if not mask.any():
            yield False
        dis = agent.bfs()
        mask &= dis != -1
        if not mask.any() or dis[mask].min() > 60:
            yield False
        yield True
        (ty, tx), *_ = zip(*(mask & (dis == dis[mask].min())).nonzero())
        agent.go_to(ty, tx)
        ring = next((i for i in agent.inventory.items if i.category == nh.RING_CLASS and not i.equipped and
                     not i.is_unambiguous() and i.glyphs and i.glyphs[0] not in tested and _sinkable(i)), None)
        if ring is None:
            return
        tested.add(ring.glyphs[0])
        text = ring.text
        letter = agent.inventory.items.get_letter(ring)

        def gen():
            if 'What do you want to drop?' in (agent.single_message or agent.message or ''):
                yield letter

        # a plain 'd' (inventory.drop re-looks at the floor afterwards and the drain message was lost: idsm6)
        with agent.atom_operation():
            agent.step(A.Command.DROP, gen())
        msg = agent.message or ''
        agent.inventory.items.update(force=True)
        from . import item_id
        left = item_id.learn(agent, ring, msg)
        agent.log(f'SINK ring {text!r} -> {left} ({msg[:120]!r})')
        if 'regurgitated' in msg or 'there it is' in msg or 'sink backs up' in msg:
            try:
                agent.inventory.items.update(force=True)
                below = [i for i in agent.inventory.get_items_below_me() if i.category == nh.RING_CLASS]
                if below:
                    agent.inventory.pickup(below)
                    agent.log(f'SINK ring back: {(agent.message or "")[:80]!r}')
            except (AgentPanic, AgentChangeStrategy, AgentFinished):
                raise
            except Exception as e:  # noqa: BLE001
                agent.log(f'SINK pickup failed: {type(e).__name__}: {str(e)[:80]}')

    @utils.debug_log('unpunish')
    @Strategy.wrap
    def unpunish(self):
        """Punished (a read-tested scroll of punishment): read.c SCR_REMOVE_CURSE ends it for any BUC unless confused.
        Prayer doesn't help -- off an altar at Luck 0 pleased() fixes only major troubles and punishment is minor."""
        agent = self.agent
        cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION]) if agent.last_observation is not None else 0
        if not getattr(agent, '_punished', False) or cond & (nh.BL_MASK_CONF | nh.BL_MASK_BLIND) or \
                agent.get_visible_monsters():
            yield False
        scroll = next((i for i in flatten_items(agent.inventory.items) if i.category == nh.SCROLL_CLASS and
                       i.is_unambiguous() and i.object.name == 'remove curse'), None)
        if scroll is None:
            yield False
        yield True
        scroll = agent.inventory.move_to_inventory(scroll)
        letter = agent.inventory.items.get_letter(scroll)

        def gen():
            if 'What do you want to read?' in (agent.single_message or agent.message):
                yield letter

        with agent.atom_operation():
            agent.step(A.Command.READ, gen())
        agent.log(f'PUNISHED: read remove curse -> {(agent.message or "")[:80]!r}')
        if 'chain disappears' in (agent.message or '') or 'feel like someone is helping' in (agent.message or '') or \
                'feel like you need some help' not in (agent.message or ''):
            agent._punished = False
        agent.inventory.items.update(force=True)

    @Strategy.wrap
    def recover_amulet_trial(self):
        agent = self.agent
        if not recovery_ready(agent):
            yield False
        if agent.character.prop.polymorph:
            yield False
        items = list(agent.inventory.items)
        tested = self.__dict__.setdefault('_amulet_bad', set())
        # (2026-10-09, doctrine audit gap 9) an unknown amulet worn when 'You fall asleep' comes out of nowhere is restful
        # sleep (timeout.c: falls asleep every 1-100 turns for up to 20) -- take it off (only possible if not cursed)
        worn_am = next((i for i in items if i.category == nh.AMULET_CLASS and i.equipped and not i.is_unambiguous()), None)
        if jf_config.SLEEPY_AMULET and worn_am is not None and worn_am.status != Item.CURSED and \
                getattr(agent, '_fell_asleep_t', -1) > getattr(self, '_amulet_on_t', 10 ** 9) and \
                not agent.get_visible_monsters() and not self._ring_access_blocked(worn_am):
            yield True
            tested.add(worn_am.glyphs[0])
            removed = self._remove_ring(worn_am, 'sleep observed during unknown amulet trial')
            if removed:
                self._amulet_on_t = 10 ** 9
            else:
                self._record_ring_access_failure(worn_am, agent.message or '')
            agent.log('AMULET trial recovery '+json.dumps(dict(observed_removed=bool(removed),pending=not removed)))
            return
        yield False

    @utils.debug_log('wear_unknown_amulet')
    @Strategy.wrap
    def wear_unknown_amulet(self, *, _trial_ref=None):
        """Try an unidentified amulet only after public noncurse evidence.
        mkobj.c:970-975 heavily curses sleep/strangulation; do_wear.c:774-788
        starts six-turn strangulation or recurring sleep. Prayer eligibility is
        an estimate, not curse safety (seeds34020/34074 died after failed prayer).
        """
        agent = self.agent
        recovery = self.recover_amulet_trial()
        if recovery.check_condition():
            yield True
            recovery.run()
            return
        if _trial_ref is None and not legacy_allowed(agent, 'wear_unknown_amulet'):
            yield False
        bl = agent.blstats
        tested = self.__dict__.setdefault('_amulet_bad', set())
        items = list(agent.inventory.items)
        if agent.character.prop.polymorph or any(i.category == nh.AMULET_CLASS and i.equipped for i in items) or \
                agent.get_visible_monsters() or bl.hitpoints < 0.8 * bl.max_hitpoints:
            yield False
        candidates = [i for i in items if i.category == nh.AMULET_CLASS and not i.is_unambiguous() and
                      i.status != Item.CURSED and i.glyphs[0] not in tested]
        cand = next((i for i in candidates if self._amulet_trial_safe(i) and
                     (_trial_ref is None or agent.inventory.items.get_letter(i)==_trial_ref)), None)
        if cand is None and candidates:
            deferred = self.__dict__.setdefault('_amulet_unsafe_logged', set())
            for item in candidates:
                key = (item.glyphs[0], agent.inventory.items.get_letter(item))
                if key not in deferred:
                    agent.log(f'AMULET deferred unknown BUC: {item.text!r}; identify or prove noncursed first')
                    deferred.add(key)
        # (2026-10-09) buc_seen: item_manager rewrites unknown BUC to UNCURSED, so every unknown amulet passed the
        # 'uncursed' test -- disc94 s10449 put one on 76 turns after a prayer: cursed strangulation, dead at Dlvl 3
        if cand is None or self._elb_test_cooldown():
            yield False
        yield True
        if not self._test_on_elbereth('amulet'):
            return
        letter = agent.inventory.items.get_letter(cand)

        def gen():
            if 'What do you want to put on?' in agent.single_message:
                yield letter

        with agent.atom_operation():
            agent.step(A.Command.PUTON, gen())
        msg = agent.message or ''
        self._amulet_on_t = int(agent.blstats.time) + 1
        agent.log(f'AMULET test {cand.text!r}: {msg[:90]!r}')
        if 'constricts your throat' in msg:
            tested.add(cand.glyphs[0])

            def gen2():
                if 'What do you want to remove?' in agent.single_message:
                    yield letter

            with agent.atom_operation():
                agent.step(A.Command.REMOVE, gen2())
            agent.log(f'AMULET strangulation: removing -> {(agent.message or "")[:80]!r}')
        agent.inventory.items.update(force=True)

    def _amulet_trial_safe(self, item):
        """Unknown parser defaults must never count as an observed noncurse."""
        if item.status == Item.CURSED:
            return False
        public_noncurse = item.status in (Item.UNCURSED, Item.BLESSED) and getattr(item, 'buc_seen', False)
        pet_tested = (item.glyphs[0], self.agent.inventory.items.get_letter(item)) in getattr(self.agent, '_pet_ok', ())
        return public_noncurse or pet_tested

    def _amulet_prayer_gap_ok(self):
        """(2026-10-09) disc35 s10360 put on an unknown amulet 345 turns after a prayer: cursed strangulation, the
        emergency prayer 'Tyr is displeased', strangled. A cursed one needs a working prayer (pray.c TROUBLE_STRANGLED),
        so demand the full gap (rnz(350) timeout: 1000+ turns is ~95% safe) on top of is_safe_to_pray."""
        lpt = self.agent.last_prayer_turn
        return lpt is None or self.agent.blstats.time - lpt >= 1000

    _ring_rejected = set()   # B17: ring glyphs not to trial again (class-level default, copied on first add)
    _ring_trial = None
    # (2026-10-09, David: 'what about ring strategy?') ITEM_USE widens the list (two ring fingers, best first; each ring
    # costs 1 nutrition per 20 turns, eat.c): stat/damage/accuracy rings only with a known plus (checked below)
    _GOOD_RINGS = ('slow digestion', 'free action', 'poison resistance', 'protection', 'increase damage') + \
        (('increase accuracy', 'gain strength', 'gain constitution', 'warning', 'see invisible', 'fire resistance',
          'shock resistance', 'searching') if jf_config.ITEM_USE else ())   # searching: ~half our turns are search

    def _ring_access_state(self):
        # Public worn equipment only. Learn from the failed command, and permit
        # another attempt after gloves, weapon or ring occupancy changes.
        return tuple(sorted((i.category, i.text or '', i.status)
                            for i in self.agent.inventory.items if i.equipped))

    def _ring_access_blocked(self, ring):
        failures = self.__dict__.get('_ring_access_failures', {})
        return bool(ring.glyphs and ring.glyphs[0] in failures and
                    failures[ring.glyphs[0]][0] == self._ring_access_state() and
                    self.agent.blstats.time < failures[ring.glyphs[0]][1])

    def _record_ring_access_failure(self, ring, message):
        # do_wear.c:1934-1959: curse/welding persists with this equipment;
        # other failures may be transient, so retry after a bounded cooldown.
        persistent = bool(re.search(r'cannot (?:remove your .* to put on the ring|free your weapon)', message))
        until = float('inf') if persistent else self.agent.blstats.time + 300
        self.__dict__.setdefault('_ring_access_failures', {})[ring.glyphs[0]] = (self._ring_access_state(), until)
        self.agent.log('RING access failure remembered; retry after equipment change' if persistent else
                       'RING access failure remembered; retry after equipment change or 300 turns')

    def _known_ring_candidates(self, rings, worn_names):
        agent = self.agent
        # Share the advisor executor's public passive-source check; ordinary
        # re-equipping must not undo verified lower-upkeep preparation.
        # Construction is local only; this predicate never calls a model.
        from .haiku_items import HaikuItems
        passive_gate = HaikuItems(agent)
        cands = []
        for i in rings:
            if i.equipped or not i.is_unambiguous() or i.object.name not in self._GOOD_RINGS or \
                    i.object.name in worn_names or i.status == Item.CURSED or self._ring_access_blocked(i):
                continue
            if passive_gate._accessory_redundancy_refusal(i) is not None:
                continue
            if i.object.name in ('protection', 'increase damage', 'increase accuracy', 'gain strength',
                                 'gain constitution') and not (i.modifier is not None and i.modifier > 0):
                continue
            cands.append((self._GOOD_RINGS.index(i.object.name), i))
        return cands

    def known_ring_proposal(self):
        """Existing known-ring ranking without trials, commands or new policy."""
        agent = self.agent
        if not legacy_allowed(agent, 'wear_good_rings'):
            return None
        if not agent.inventory.items._inventory_valid or agent.character.prop.polymorph or agent.get_visible_monsters():
            return None
        rings = [i for i in agent.inventory.items if i.category == nh.RING_CLASS]
        if jf_config.ITEM_ID_PERSISTENT_PLANS:
            from .item_id_equipment_intent import defer_auto_ring
            rings = [i for i in rings if not defer_auto_ring(agent, i)]
        worn = [i for i in rings if i.equipped]
        if len(worn) >= 2:
            return None
        cands = self._known_ring_candidates(rings, {i.object.name for i in worn if i.is_unambiguous()})
        return min(cands, key=lambda c: c[0])[1] if cands else None

    @Strategy.wrap
    def recover_ring_trial(self):
        """Finish a prior trial independently of optional ring selection."""
        agent = self.agent
        if not recovery_ready(agent):
            yield False
        trial = getattr(self, '_ring_trial', None)
        if not jf_config.UNKNOWN_RING_WEAR or trial is None or agent.character.prop.polymorph or agent.get_visible_monsters():
            yield False
        tr = next((i for i in agent.inventory.items if i.category == nh.RING_CLASS and i.equipped and
                   i.glyphs and i.glyphs[0] == trial), None)
        if tr is None:
            self._ring_trial = None
            yield False
        bad = tr.is_unambiguous() and tr.object.name not in self._GOOD_RINGS
        expired = (not tr.is_unambiguous() and jf_config.TRIAL_RING_TIMEOUT and
                   agent.blstats.time-getattr(self, '_ring_trial_t',agent.blstats.time)>jf_config.TRIAL_RING_TIMEOUT)
        if not (bad or expired) or tr.status == Item.CURSED or self._ring_access_blocked(tr):
            yield False
        yield True
        # _remove_ring rebinds the exact public item and verifies unequipped.
        removed = self._remove_ring(tr, 'trial identified harmful/unwanted' if bad else 'trial timeout; identity still unknown')
        if removed:
            self._ring_rejected.add(trial)
            self._ring_trial = None
        else:
            self._record_ring_access_failure(tr, agent.message or '')
        agent.log('RING trial recovery '+json.dumps(dict(observed_removed=bool(removed),pending=self._ring_trial is not None)))

    @utils.debug_log('wear_good_rings')
    @Strategy.wrap
    def wear_good_rings(self, *, _trial_ref=None):
        """(ours) JF_RINGS: put on identified good rings, best first, at most two. Each ring costs hunger (eat.c
        gethungry: +1 per 20 turns), and food is what this bot runs out of, so the list is short: slow digestion
        (cancels it), free action, poison resistance; protection / increase damage only with a known plus."""
        recovery = self.recover_ring_trial()
        if recovery.check_condition():
            yield True
            recovery.run()
            return
        if _trial_ref is None and not legacy_allowed(self.agent, 'wear_good_rings'):
            yield False
        agent = self.agent
        if agent.character.prop.polymorph or agent.get_visible_monsters():
            yield False
        rings = [i for i in agent.inventory.items if i.category == nh.RING_CLASS]
        if jf_config.ITEM_ID_PERSISTENT_PLANS:
            from .item_id_equipment_intent import defer_auto_ring
            rings = [i for i in rings if not defer_auto_ring(agent, i)]
        worn = [i for i in rings if i.equipped]
        if len(worn) >= 2:
            yield False
        worn_names = {i.object.name for i in worn if i.is_unambiguous()}
        cands = self._known_ring_candidates(rings, worn_names) if _trial_ref is None else []
        # (2026-10-10) no trial with the pet within 7: a trial ring of conflict (4.5% of unknown rings) turns it on us --
        # three disc137 deaths (XL 1 kitten at T177 and T1177, XL 5 housecat), all within a few turns of the put-on
        pet_near = jf_config.TRIAL_RING_NO_PET and any(
            max(abs(int(y) - agent.blstats.y), abs(int(x) - agent.blstats.x)) <= 7
            for y, x in zip(*utils.isin(agent.glyphs, G.PETS).nonzero()))
        # ... and not below 31 HP: a ring of polymorph's system shock is rnd(30) (polyself.c)
        low_hp = jf_config.QUAFF_MIN_HP and agent.blstats.hitpoints <= jf_config.QUAFF_MIN_HP
        _near_shop_temple = bool(
            jf_config.MINETOWN_EARLY_PROG_V1
            and agent.current_level().dungeon_number == Level.GNOMISH_MINES
            and agent.current_level().level_number in (3, 4)
        )
        if jf_config.EARLY_MECH_FIXES_V1:
            _lv_r = agent.current_level()
            _ry, _rx = int(agent.blstats.y), int(agent.blstats.x)
            _sm_r = getattr(_lv_r, 'shop', None)
            if _sm_r is not None and _sm_r.any():
                _near_shop_temple = bool(_sm_r[max(0, _ry - 3):min(_sm_r.shape[0], _ry + 4),
                                               max(0, _rx - 3):min(_sm_r.shape[1], _rx + 4)].any())
            if not _near_shop_temple and _lv_r.key() in getattr(self, '_priest_levels', {}):
                _py_r, _px_r = self._priest_levels[_lv_r.key()]
                _near_shop_temple = (
                    max(abs(_py_r - _ry), abs(_px_r - _rx)) <= 6
                    or any(max(abs(int(ay) - _ry), abs(int(ax) - _rx)) <= 5 for ay, ax in (getattr(_lv_r, 'altars', None) or ()))
                )
        if not cands and jf_config.UNKNOWN_RING_WEAR and self._ring_trial is None and len(worn) < 2 and not pet_near and \
                not low_hp and not _near_shop_temple and \
                (not jf_config.TRIAL_RING_TIMEOUT or agent.blstats.hunger_state <= Hunger.NOT_HUNGRY) and \
                agent.current_level().dungeon_number != Level.SOKOBAN:
            # objects.c price 200: free action, levitation, regeneration, searching, slow digestion, teleportation -- no
            # silent harm (hunger / aggravate monster are 100 / 150). mkobj.c curses the bad rings 90% of the time, so
            # only a ring the game shows as uncursed/blessed (altar), narrowed to that group by the sell price test
            for i in rings:
                t = i.text
                if (_trial_ref is not None and agent.inventory.items.get_letter(i)!=_trial_ref) or \
                        i.equipped or i.is_unambiguous() or i.glyphs[0] in self._ring_rejected or \
                        not (' uncursed ' in f' {t} ' or ' blessed ' in f' {t} ' or
                             (i.glyphs[0], agent.inventory.items.get_letter(i)) in getattr(agent, '_pet_ok', ())) or \
                        not ({o.name for o in i.objs} <= self._TRIAL_RINGS or self._trial_by_odds(i)):
                    continue
                cands.append((99, i))
                break
        if not cands or (self._elb_test_cooldown() and not min(cands, key=lambda c: c[0])[1].is_unambiguous()):
            yield False
        yield True
        ring = min(cands, key=lambda c: c[0])[1]
        trial_ring = not ring.is_unambiguous()
        if trial_ring and not self._test_on_elbereth('ring'):
            return
        letter = agent.inventory.items.get_letter(ring)

        def gen():
            if 'What do you want to put on?' not in agent.single_message:
                return
            yield letter
            if 'Which ring-finger' in agent.single_message:
                main = agent.inventory.items.main_hand
                yield 'l' if main is not None and main.status == Item.CURSED else 'r'

        with agent.atom_operation():
            agent.step(A.Command.PUTON, gen())
        agent.log(f'RING put on {ring.text!r}{" (trial)" if trial_ring else ""}: {(agent.message or "")[:80]!r}')
        put_on_message = agent.message or ''
        agent.inventory.items.update(force=True)
        # A failed known ring needs the same rejection memory as a trial ring.
        # disc188 seed34025 retried 37332 times despite logging "giving up".
        if not any(i.category == nh.RING_CLASS and i.equipped and i.glyphs and i.glyphs[0] == ring.glyphs[0]
                   for i in agent.inventory.items):
            self._record_ring_access_failure(ring, put_on_message)
            self._ring_rejected.add(ring.glyphs[0])
            agent.log(f'RING put-on failed, giving up on {ring.text!r}: {(agent.message or "")[-80:]!r}')
            return
        if trial_ring:
            self._ring_trial = ring.glyphs[0]
            self._ring_trial_t = agent.blstats.time
            if 'float' in (agent.message or ''):     # 'You start to float in the air!' (levitation, now identified)
                worn_now = next((i for i in agent.inventory.items if i.category == nh.RING_CLASS and i.equipped and
                                 i.glyphs[0] == ring.glyphs[0]), None)
                if worn_now is not None:
                    self._remove_ring(worn_now, 'levitation')
                self._ring_rejected.add(ring.glyphs[0])
                self._ring_trial = None

    def _trial_by_odds(self, ring):
        """(2026-10-09, David: guess an item from its BUC by likelihood) BUC_ODDS: mkobj.c curses hunger / aggravate /
        polymorph / teleportation rings 91% of the time vs ~10% for the rest, so a ring known NOT cursed is one of the
        silent-harm rings (conflict, polymorph, hunger, aggravate) only ~6% of the time over all 28 types -- worth a
        trial even without a price narrowing. Logged with the posterior."""
        if not jf_config.BUC_ODDS:
            return False
        from . import item_id
        names = [o.name for o in ring.objs]
        r = item_id.risk(nh.RING_CLASS, names, False, item_id.RISKY_TRIAL_RINGS)
        lvl = self.agent.current_level()
        shk_here = utils.isin(self.agent.glyphs, G.SHOPKEEPER).any()
        ok = r <= 0.065 and not shk_here and lvl.dungeon_number != Level.SOKOBAN
        k = (ring.glyphs[0], 'odds')
        logged = self.__dict__.setdefault('_odds_logged', set())
        if k not in logged:
            logged.add(k)
            post = item_id.posterior(nh.RING_CLASS, names, False)
            top = sorted(post.items(), key=lambda kv: -kv[1])[:4]
            self.agent.log(f'ODDS ring {ring.text!r} not cursed: risky {r:.3f} -> {"trial" if ok else "no trial"}; '
                           f'top {[(n, round(p, 3)) for n, p in top]}')
        return ok

    _TRIAL_RINGS = frozenset(('free action', 'levitation', 'regeneration', 'searching', 'slow digestion', 'teleportation'))

    def _remove_ring(self, ring, why):
        from .item.references import ItemReference
        agent = self.agent
        letter = agent.inventory.items.get_letter(ring)
        bound = ItemReference.capture(letter, ring)
        with agent.atom_operation():
            agent.step(A.Command.REMOVE)
            if 'What do you want to remove?' in agent.message:
                agent.type_text(letter)
        message = agent.message or ''
        agent.inventory.items.update(force=True)
        current = bound.resolve(lambda ref: next((i for i in agent.inventory.items if agent.inventory.items.get_letter(i)==ref),None))
        removed = current is not None and not current.equipped
        agent.log(f'RING remove receipt {ring.text!r} ({why}): observed_removed={removed} {message[:80]!r}')
        return removed

    @utils.debug_log('wear_soko_prize')
    @Strategy.wrap
    def wear_soko_prize(self):
        """(ours) The Sokoban prize is an amulet of reflection or a bag of holding (soko1-1/soko1-2), so an amulet
        verified by a reward-square pickup receipt is reflection: teach the item manager (like power.learn_wished) and put it
        on -- reflection stops the rays, breath and Medusa's gaze that kill this bot."""
        agent = self.agent
        level = agent.current_level()
        im = agent.inventory.item_manager
        refl = O.from_name('amulet of reflection')
        worn = any(i.category == nh.AMULET_CLASS and i.equipped for i in agent.inventory.items)
        evidence = getattr(agent, '_soko_prize_evidence', None)
        if evidence and evidence['kind'] == 'amulet of reflection':
            gl = evidence['glyph']
            if gl not in im.glyph_to_object and refl not in im.object_to_glyph:
                im.glyph_to_object[gl] = refl
                im.object_to_glyph[refl] = gl
                agent.inventory.items._previous_inv_strs = None
                agent.log(f'SOKO prize amulet (glyph {gl}) learned as reflection from pickup receipt')
        elif evidence and evidence['kind'] == 'bag of holding' and jf_config.BAG_OF_HOLDING:
            item = next((i for i in agent.inventory.items if evidence['glyph'] in i.glyphs), None)
            if item is not None:
                agent._learn_prize_bag(item.text)
        prize = refl in im.object_to_glyph and next(
            (i for i in agent.inventory.items if i.category == nh.AMULET_CLASS and i.glyphs[0] == im.object_to_glyph[refl]
             and not i.equipped), None)
        if not prize or worn or agent.character.prop.polymorph:
            yield False
        yield True
        letter = agent.inventory.items.get_letter(prize)

        def gen():
            if 'What do you want to put on?' in agent.single_message:
                yield letter

        agent.step(A.Command.PUTON, gen())
        agent.log(f'SOKO wearing the prize amulet: {(agent.message or "")[:80]!r}')
        agent.inventory.items.update(force=True)

    def _soko_over_budget(self):
        """(ours) JF_SOKO_WAIT: the Sokoban time budget, checked where the solver starts (a global preempt that the
        tour's own milestone check never sees: one game sat 17,500 turns on the top level)."""
        if os.environ.get("JF_SOKO_WAIT") != "1":
            return False
        since = self._milestone_since.setdefault(Milestone.SOLVE_SOKOBAN, self.agent.blstats.time)
        if not self._soko_budget_expired(since):
            return False
        self.agent.log(f'SOKO budget spent ({self.agent.blstats.time - since} turns): on to Mines\' End')
        self.milestone = Milestone.FIND_MINES_END
        self._stop_after_soko()
        return True

    def _soko_route_xp_blocked(self):
        """Existing native route eligibility; no extra BFS, commands or gate changes."""
        agent = self.agent
        _plan = self._get_presoko_plan() if jf_config.PRESOKO_PLAN_MODE else None
        if ((jf_config.PRE_SOKO_UNBLOCK_V1 or jf_config.PRAYER_FAIL_UNBLOCK_V1 or jf_config.GRIND_STAGNANT_ALL_XL_V1)
                and (getattr(agent, 'prayer_failed', False) or getattr(self.dive, '_grind_exited', False))) or (
                (jf_config.PF_RESCUE_AND_TAINT_SHIELD_V1 or jf_config.PF_PURE_RESCUE_V1) and getattr(agent, 'prayer_failed', False)) or (
                jf_config.P35_WAVE_A_V1 and jf_config.PRE_SOKO_RESCUE_V2 and getattr(self.dive, '_grind_exited', False)) or (
                getattr(jf_config, 'P33_NHSIM_GRIND_READY_V1', False) and getattr(self.dive, '_nhsim_grind_ready', False)) or (
                jf_config.PRESOKO_MACRO_RL_V1 and getattr(getattr(agent, '_presoko_rl_ctrl', None), 'soko_advance_latched', False)) or (
                _plan is not None and _plan.has_exited_grind()) or (
                self._mines_prog_active()):
            return False
        level = agent.current_level()
        overshot = os.environ.get("JF_SOKO_OVERSHOOT") == "1" and \
            level.dungeon_number == Level.DUNGEONS_OF_DOOM and (
                (self.oracle_level is not None and level.level_number > self.oracle_level[1] + 1)
                or (jf_config.SOKO_NAV_UNKNOWN_OVERSHOT and level.level_number > 10))
        _xl7_ok = bool(
            jf_config.P30_GRIND_XL7_EXIT_V1
            or (_plan is not None and _plan.allows_xl7_exit())
        )
        _min_xl_soko = min(int(os.environ.get("JF_SOKO_MIN_XL", 0)), 7) if _xl7_ok else int(os.environ.get("JF_SOKO_MIN_XL", 0))
        return (agent.blstats.experience_level < _min_xl_soko
                and level.dungeon_number != Level.GNOMISH_MINES and not overshot)

    def _shared_search_budget_owned(self):
        from .calm_milestones import seeking
        return jf_config.DECISION1_SOKO_BUDGET_ADMISSION and seeking(self)

    @staticmethod
    def _soko_search_budget_cap():
        return int(os.environ.get("JF_SOKO_SEARCH_TURNS", 6000)) if os.environ.get("JF_SOKO_FIND") == "1" else 0

    def _shared_search_budget_expired(self):
        """Read-only route admission; clock creation belongs to selected execution."""
        if not self._shared_search_budget_owned() or not getattr(self, '_shared_soko_budget_started', False):
            return False
        since = self._milestone_since.get(Milestone.FIND_SOKOBAN)
        cap = self._soko_search_budget_cap()
        return bool(since is not None and cap and self.agent.blstats.time - since > cap)

    def _soko_search_budget_start(self):
        if self._shared_search_budget_owned():
            if not getattr(self, '_shared_soko_budget_started', False) and self._soko_route_xp_blocked():
                self._milestone_since.pop(Milestone.FIND_SOKOBAN, None)
                if not getattr(self, '_shared_soko_budget_wait_logged', False):
                    self.agent.log('CALM_MILESTONE search_budget waiting_for_existing_route_xp_gate')
                    self._shared_soko_budget_wait_logged = True
                return None
            if not getattr(self, '_shared_soko_budget_started', False):
                self.agent.log('CALM_MILESTONE search_budget started_at_existing_route_xp_gate')
            self._shared_soko_budget_started = True
        return self._milestone_since.setdefault(Milestone.FIND_SOKOBAN, self.agent.blstats.time)

    @utils.debug_log('go_to_sokoban')
    @Strategy.wrap
    def go_to_sokoban(self):
        """(ours) JF_SOKO_NAV: a direct route to Sokoban for the FIND_SOKOBAN milestone, replacing the tour's level
        search. dungeon.def: 'CHAINBRANCH "Sokoban" "oracle" + (1, 0) up' -- the entrance is a second up staircase
        on the level right below the Oracle (entrance Dlvl 6-10).
          1. In the Mines: take the known up stairs, level by level, back to the main dungeon.
          2. Main dungeon above the entrance level: take the nearest known down stairs (no exhaustive exploration).
          3. On the entrance level: take an up staircase that does not lead back to the Oracle's level; while only
             the ordinary one is known, let exploration find the second one.
          4. Below it (overshot): go back up.
        Anything unknown (no stairs seen yet, Oracle not identified past Dlvl 10) falls back to normal exploration."""
        agent = self.agent
        level = agent.current_level()
        if self.milestone != Milestone.FIND_SOKOBAN or level.dungeon_number == Level.SOKOBAN or \
                agent.character.prop.polymorph:
            yield False
        if self._shared_search_budget_expired():
            yield False  # Defer to the existing tour cap/goal handoff, not another direct route.
        bl_ = agent.blstats
        if jf_config.SOKO_NAV_RECOVER and (bl_.hitpoints < 0.6 * bl_.max_hitpoints or
                                           bl_.time - getattr(agent, '_last_retreat_t', -999) < 100):
            # (2026-09-30) Luna autopsy q18esc s10302: retreat up at 19/79 HP, then this route took '>' straight back
            # down into the same monster -- 4 times, dead at 7 HP. Hurt or just retreated: no stairs, recover first
            yield False
        if self._soko_route_xp_blocked():
            yield False   # Existing XP gate, including Mines/overshoot exceptions.
        if (jf_config.EXCAL_GUARANTEED_V3 and self.oracle_level is not None
                and level.key() in (self.oracle_level, (Level.DUNGEONS_OF_DOOM, self.oracle_level[1] + 1))
                and self._needs_oracle_excalibur()):
            yield False   # Pause Sokoban rush until Oracle 4-fountain Excalibur dipping completes.
        if jf_config.SOKO_DOORSTEP_EXCAL_V1 and self._doorstep_excal_active_now():
            yield False   # Pause Sokoban entry while bounded doorstep Excalibur detour is active.
        dis = agent.bfs()
        def reachable(glyphs):
            return [p for p in zip(*utils.isin(level.objects, glyphs).nonzero()) if dis[p] != -1]
        target, direction = None, None
        entry = (Level.DUNGEONS_OF_DOOM, self.oracle_level[1] + 1) if self.oracle_level is not None else None
        if level.dungeon_number == Level.GNOMISH_MINES:
            ups = reachable(G.STAIR_UP)
            target, direction, why = (ups, '<', 'leaving the Mines') if ups else (None, None, '')
        elif level.dungeon_number == Level.DUNGEONS_OF_DOOM:
            depth = level.level_number
            above = (Level.DUNGEONS_OF_DOOM, depth - 1)
            dest = lambda p: (level.stair_destination.get(p) or (None,))[0]
            all_ups = reachable(G.STAIR_UP)
            # an up staircase that does not lead to the level above is Sokoban's (the entrance level has two)
            soko_ups = [p for p in all_ups if dest(p) != above and (dest(p) is None or dest(p)[0] == Level.SOKOBAN)]
            since = self.__dict__.setdefault('_soko_lvl_since', {}).setdefault(level.key(), agent.blstats.time)
            if jf_config.FIND_SOKO_NO_PINGPONG_V1:
                if entry is not None:
                    self._soko_d10_no_oracle = False
                elif depth >= 10:
                    self._soko_d10_no_oracle = True
            if (entry is not None and level.key() == entry) or (len(all_ups) >= 2 and soko_ups):
                target, direction, why = (soko_ups, '<', 'taking the Sokoban stairs') if soko_ups else (None, None, '')
            elif (entry is not None and depth > entry[1]) or (entry is None and depth > 10):
                target, direction, why = (all_ups, '<', 'overshot, going back up') if all_ups else (None, None, '')
            elif (jf_config.FIND_SOKO_NO_PINGPONG_V1 and entry is None
                  and getattr(self, '_soko_d10_no_oracle', False) and depth >= 5):
                # Reached Dlvl 10 without finding the Oracle (e.g. skipped 0:5-0:7 via trap door
                # or digging escape): never push '>' back down into a 0:9<->0:10 ping-pong loop.
                # Climb up if any shallower candidate level 0:5..0:(depth-1) was skipped; else let
                # normal exploration search the least-explored candidate level.
                lvl_since = self.__dict__.get('_soko_lvl_since', {})
                skipped_above = any((Level.DUNGEONS_OF_DOOM, d) not in lvl_since for d in range(5, depth))
                if skipped_above and all_ups:
                    target, direction, why = (all_ups, '<', 'returning up for skipped Oracle candidate')
                else:
                    yield False
            elif depth < (entry[1] if entry is not None else 10):
                # never the Mines branch staircase (the Dlvl 2-4 branch level has two '>': ping-pong seen)
                downs = [p for p in reachable(G.STAIR_DOWN) if (dest(p) or (None,))[0] != Level.GNOMISH_MINES]
                elapsed = agent.blstats.time - since
                if jf_config.FAST_SOKO_ORACLE_SEARCH_V1 and entry is None and 5 <= depth and downs:
                    fast_done = self.__dict__.setdefault('_soko_fast_done', set())
                    if level.key() not in fast_done and elapsed < 650:
                        if jf_config.SOKO_EXPLORE_HERE:
                            yield True
                            before_s = agent.step_count
                            did = agent.exploration.explore1(0).run()
                            if not did:
                                if agent.blstats.time - since < 450:
                                    did = agent.exploration.explore1(-15).run()
                                if not did or agent.blstats.time - since >= 450:
                                    fast_done.add(level.key())
                                    agent.log(
                                        f'SOKO fast candidate advance on {level.key()}: '
                                        f'elapsed={agent.blstats.time - since}; rooms/doors explored, descending'
                                    )
                                    if agent.step_count == before_s:
                                        p = min(downs, key=lambda q: dis[q])
                                        try:
                                            if (agent.blstats.y, agent.blstats.x) != p:
                                                agent.go_to(*p)
                                            else:
                                                agent.move('>')
                                        except (AgentPanic, AssertionError):
                                            agent.search()
                            return
                        yield False
                elif entry is None and 5 <= depth and elapsed < int(jf_config.SOKO_ORACLE_EXPLORE_TURNS):
                    # Oracle not identified yet: explore THIS candidate level a while (her room, fountains). (bug fix
                    # 2026-09-29) yielding False handed control to go_to_least_explored_level, which climbed back to the
                    # level above, where this strategy sent us down again: sok3 s10012 ping-ponged Dlvl 7<->8 ~835 times
                    if jf_config.SOKO_EXPLORE_HERE:
                        yield True
                        agent.exploration.explore1(None).run()
                        return
                    yield False
                elif (jf_config.FIND_SOKO_ORACLE_FIX_V1 and jf_config.SOKO_EXPLORE_HERE
                      and 5 <= depth < 10 and not downs
                      and self.__dict__.get('_soko_oracle_bounces_v2', {}).get((Level.DUNGEONS_OF_DOOM, depth - 1), (0, -999))[0] >= 3
                      and agent.blstats.time - self.__dict__.get('_soko_oracle_bounces_v2', {}).get((Level.DUNGEONS_OF_DOOM, depth - 1), (0, -999))[1] <= 50):
                    # Confirmed stair ping-pong (>=3 recent '>' descents from floor above with no '>' here,
                    # regardless of elapsed or whether Oracle is known yet): explore THIS floor (fixes s012).
                    yield True
                    before_s = agent.step_count
                    did = agent.exploration.explore1(None).run()
                    if not did and agent.step_count == before_s:
                        agent.search()
                    return
                elif (jf_config.PRE_SOKO_STALL_AND_LYCAN_V1 and jf_config.SOKO_EXPLORE_HERE
                      and entry is None and 5 <= depth < 10 and not downs
                      and (Level.DUNGEONS_OF_DOOM, depth - 1) in self.__dict__.get('_soko_fast_done', ())
                      and self.__dict__.get('_soko_oracle_bounces', {}).get((Level.DUNGEONS_OF_DOOM, depth - 1), (0, -999))[0] >= 3
                      and agent.blstats.time - self.__dict__.get('_soko_oracle_bounces', {}).get((Level.DUNGEONS_OF_DOOM, depth - 1), (0, -999))[1] <= 50
                      and elapsed < 2500):
                    # Confirmed Oracle stair ping-pong (>=3 recent '>' descents from fast_done floor above):
                    # explore THIS floor instead of yielding False back to go_to_least_explored_level (s975200078: 399x).
                    yield True
                    before_s = agent.step_count
                    did = agent.exploration.explore1(None).run()
                    if not did and agent.step_count == before_s:
                        agent.search()
                    return
                if (jf_config.FIND_SOKO_ORACLE_FIX_V1 and downs and 4 <= depth < 10):
                    bmap2 = self.__dict__.setdefault('_soko_oracle_bounces_v2', {})
                    cnt2, last_t2 = bmap2.get(level.key(), (0, -999))
                    if agent.blstats.time - last_t2 > 50:
                        cnt2 = 0
                    bmap2[level.key()] = (cnt2 + 1, int(agent.blstats.time))
                if (jf_config.PRE_SOKO_STALL_AND_LYCAN_V1 and downs and entry is None and 5 <= depth < 10
                        and level.key() in self.__dict__.get('_soko_fast_done', ())):
                    bmap = self.__dict__.setdefault('_soko_oracle_bounces', {})
                    cnt_, last_t_ = bmap.get(level.key(), (0, -999))
                    if agent.blstats.time - last_t_ > 50:
                        cnt_ = 0
                    bmap[level.key()] = (cnt_ + 1, int(agent.blstats.time))
                target, direction, why = (downs, '>', 'heading down to the Oracle') if downs else (None, None, '')
                if downs and entry is None and depth >= 5:
                    logged = self.__dict__.setdefault('_soko_candidate_budget_logged', set())
                    if level.key() not in logged:
                        logged.add(level.key())
                        lim = 650 if jf_config.FAST_SOKO_ORACLE_SEARCH_V1 else jf_config.SOKO_ORACLE_EXPLORE_TURNS
                        agent.log(f'SOKO candidate budget: limit={lim} '
                                  f'elapsed={agent.blstats.time - since}; known down stairs, Oracle unknown')
        if not target and (jf_config.SOKO_NAV_TRAPS or jf_config.SOKO_NAV_TRAPS_V2) and level.dungeon_number in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES) \
                and utils.isin(level.objects, G.STAIR_UP | G.STAIR_DOWN).any() and \
                agent._last_turn - agent._allow_walking_through_traps_turn > 50:
            # (bug fix 2026-09-29) stairs known but cut off by known traps: the dive walks through them, the Sokoban route
            # didn't and explored instead (b22_1 s56668: ~10000 turns on Dlvl 4 until the search budget ran out)
            tries = self.__dict__.setdefault('_soko_trap_try', {})
            retry_gap = 60 if jf_config.SOKO_NAV_TRAPS_V2 else 300
            if agent.blstats.time - tries.get(level.key(), -10 ** 9) > retry_gap:
                tries[level.key()] = agent.blstats.time
                saved = agent._allow_walking_through_traps_turn
                agent._allow_walking_through_traps_turn = agent._last_turn
                agent.last_bfs_step = -1
                dis2 = agent.bfs()
                opened = [p for p in zip(*utils.isin(level.objects, G.STAIR_UP | G.STAIR_DOWN).nonzero())
                          if dis2[p] != -1 and dis[p] == -1]
                if opened:
                    agent.log(f'SOKO nav: stairs {opened[:2]} cut off by known traps: walking through them')
                    if jf_config.SOKO_NAV_TRAPS_V2:
                        dis = dis2
                        if level.dungeon_number == Level.GNOMISH_MINES:
                            ups2 = [p for p in zip(*utils.isin(level.objects, G.STAIR_UP).nonzero()) if dis[p] != -1]
                            if ups2:
                                target, direction, why = ups2, '<', 'leaving the Mines (via traps)'
                        elif level.dungeon_number == Level.DUNGEONS_OF_DOOM:
                            depth2 = level.level_number
                            above2 = (Level.DUNGEONS_OF_DOOM, depth2 - 1)
                            dest2 = lambda p: (level.stair_destination.get(p) or (None,))[0]
                            ups2 = [p for p in zip(*utils.isin(level.objects, G.STAIR_UP).nonzero()) if dis[p] != -1]
                            soko_ups2 = [p for p in ups2 if dest2(p) != above2 and (dest2(p) is None or dest2(p)[0] == Level.SOKOBAN)]
                            downs2 = [p for p in zip(*utils.isin(level.objects, G.STAIR_DOWN).nonzero())
                                      if dis[p] != -1 and (dest2(p) or (None,))[0] != Level.GNOMISH_MINES]
                            if (entry is not None and level.key() == entry) or (len(ups2) >= 2 and soko_ups2):
                                if soko_ups2:
                                    target, direction, why = soko_ups2, '<', 'taking the Sokoban stairs (via traps)'
                            elif (entry is not None and depth2 > entry[1]) or (entry is None and depth2 > 10):
                                if ups2:
                                    target, direction, why = ups2, '<', 'overshot, going back up (via traps)'
                            elif downs2 and depth2 < (entry[1] if entry is not None else 10):
                                target, direction, why = downs2, '>', 'heading down to the Oracle (via traps)'
                else:
                    agent._allow_walking_through_traps_turn = saved   # traps aren't what hides the stairs
                agent.last_bfs_step = -1
        if not target:
            yield False           # nothing known to walk to: normal exploration finds it
        if (jf_config.SOKO_DOORSTEP_EXCAL_V1
                and why.startswith('taking the Sokoban stairs')
                and not self.__dict__.get('_doorstep_excal_done', False)
                and self._try_start_doorstep_excal(level)):
            yield False           # Detour for Excalibur before climbing into 4:4 (0% churn on Has-Excal games)
        if self._mines_prog_active() and why.startswith('taking the Sokoban stairs'):
            mp = self._get_mines_prog()
            mp.note_soko_doorstep()
            if mp.needs_presoko_xl_prep():
                yield False       # Gain safe XL on D5-D8 before entering Sokoban 4:4
        if (self._mines_prog_active() and direction == '>'
                and level.dungeon_number == Level.DUNGEONS_OF_DOOM and level.level_number in (4, 5)):
            mp = self._get_mines_prog()
            mp.note_d5_hold()
            if mp.needs_d5_xl_prep():
                yield False       # Gain XL 6 on D4-D5 before plunging into D6-D9 hazards
        yield True
        y, x = min(target, key=lambda p: dis[p])
        if (agent.blstats.y, agent.blstats.x) != (y, x):
            agent.go_to(y, x)
            return
        if ((jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 or jf_config.SOKO_CURSE_UNLOCK_SAFE_V2)
                and why.startswith('taking the Sokoban stairs')
                and not self.__dict__.get('_doorstep_curse_unlock_done', False)):
            if int(agent.blstats.armor_class) <= 1:
                self._doorstep_curse_unlock_done = True
            else:
                from .curse_unlock import find_cursed_armor_blocker, try_unlock_cursed_armor
                found_blk = find_cursed_armor_blocker(agent, min_ac_gain=3)
                if found_blk is None:
                    self._doorstep_curse_unlock_done = True
                elif not agent.hostile_near(3):
                    self._doorstep_curse_unlock_done = True
                    try_unlock_cursed_armor(agent, at_solved_41=False, min_ac_gain=3)
                    return
        if os.environ.get("JF_SOKO_NOPET") == "1" and why == 'taking the Sokoban stairs':
            # (ours) no pet in Sokoban: dog.c keepdogs() takes along a pet adjacent when we change levels; in the
            # Sokoban corridors it stood behind the boulders we pushed ('You hear a monster behind the boulder', 9
            # of 11 soko29 level drops). Climb only when it is not next to us (after 60 turns: anyway)
            pets = [(int(py), int(px)) for py, px in zip(*utils.isin(agent.glyphs, G.PETS).nonzero())]
            near = [q for q in pets if max(abs(q[0] - agent.blstats.y), abs(q[1] - agent.blstats.x)) <= 1]
            waited = self.__dict__.setdefault('_soko_pet_wait', 0)
            if near and waited < 60:
                self._soko_pet_wait = waited + 1
                if waited == 0:
                    agent.log(f'SOKO no pet: waiting for the pet at {near[0]} to move off before climbing')
                agent.search()
                return
            if waited:
                agent.log(f'SOKO no pet: climbing after {waited} turns ({"pet adjacent" if near else "pet not adjacent"})')
            self._soko_pet_wait = 0
        agent.log(f'SOKO nav: {why} from {level.key()}')
        agent.move(direction)

    @Strategy.wrap
    def finish_sokoban_overshot_stair(self):
        """Finish the selected upward correction before distant combat reroutes it.

        do.c:1095-1137 requires actual upstairs. No safe destination, monster
        exclusion on the next floor, or escape is assumed.
        Outer emergency/healing layers still preempt this one native command.
        """
        from .calm_milestones import seeking, pending_inventory
        a = self.agent
        level = a.current_level()
        if (not jf_config.SOKO_NAV_UNKNOWN_OVERSHOT or not seeking(self)
                or self.oracle_level is not None
                or level.dungeon_number != Level.DUNGEONS_OF_DOOM or level.level_number <= 10
                or a.character.prop.blind or a.character.prop.hallu
                or level.objects[a.blstats.y, a.blstats.x] not in G.STAIR_UP
                or a._mobile_hostile_adjacent(radius=2) or pending_inventory(self)
                or not self.go_to_sokoban().check_condition()):
            yield False
        yield True
        self.go_to_sokoban().run()

    @utils.debug_log('climb_out_of_mines')
    @Strategy.wrap
    def climb_out_of_mines(self):
        """(ours) JF_SOKO_FIND: looking for Sokoban while still in the Gnomish Mines, take the known up staircase level
        by level back to the main dungeon (the tour's level search bounced between Mines 1-3 for thousands of turns)."""
        agent = self.agent
        level = agent.current_level()
        if self.milestone != Milestone.FIND_SOKOBAN or level.dungeon_number != Level.GNOMISH_MINES:
            yield False
        ups = list(zip(*utils.isin(level.objects, G.STAIR_UP).nonzero()))
        dis = agent.bfs()
        reach = [p for p in ups if dis[p] != -1]
        if getattr(self, '_climb_dbg', -1) != agent.blstats.time // 200:
            self._climb_dbg = agent.blstats.time // 200
            agent.log(f'SOKO climb check on {level.key()}: up stairs known {len(ups)}, reachable {len(reach)}')
        ups = reach
        if not ups:
            yield False           # not seen yet: normal exploration finds it
        yield True
        y, x = min(ups, key=lambda p: dis[p])
        if (agent.blstats.y, agent.blstats.x) != (y, x):
            agent.go_to(y, x)
            return
        agent.log(f'SOKO leaving the Mines by the up stairs on {level.key()}')
        agent.move('<')

    @utils.debug_log('peaceful_mines_fast_nav')
    @Strategy.wrap
    def peaceful_mines_fast_nav(self):
        """Fast navigation for peaceful Mines 1-2 gear-up (PreSokoMacroPlan / PRESOKO_MACRO_RL_V1):
        - On Dlvl 1-4: find the Mines branch '>' via bounded explore1(0) without wasting turns wall-searching.
        - Inside Mines: descend known '>' toward target floor; once finished/aborted, climb '<' back out."""
        _plan = self._get_presoko_plan() if jf_config.PRESOKO_PLAN_MODE else None
        if not (jf_config.PRESOKO_MACRO_RL_V1 or (_plan is not None and _plan.uses_peaceful_mines())):
            yield False
        agent = self.agent
        if self.milestone != Milestone.BE_ON_FIRST_LEVEL or agent.character.prop.polymorph:
            yield False
        bl = agent.blstats
        if (bl.hitpoints < 0.6 * bl.max_hitpoints
                or bl.time - getattr(agent, '_last_retreat_t', -999) < 80
                or agent.hostile_near(3)):
            yield False

        level = agent.current_level()
        dis = agent.bfs()

        def reachable(glyphs):
            return [p for p in zip(*utils.isin(level.objects, glyphs).nonzero()) if dis[p] != -1]

        if jf_config.PRESOKO_MACRO_RL_V1:
            from .presoko_rl.controller import get_presoko_rl_controller
            _rlc = get_presoko_rl_controller(agent)
            mines_tgt = _rlc.active_mines_target(self) if _rlc is not None else None
            _mines_climb_out = bool(_rlc is not None and mines_tgt is None and level.dungeon_number == Level.GNOMISH_MINES)
        elif _plan is not None and _plan.uses_peaceful_mines():
            mines_tgt = _plan.active_mines_target()
            _mines_climb_out = _plan.should_climb_out_of_mines()
        else:
            yield False
        if mines_tgt is None:
            if _mines_climb_out:
                ups = reachable(G.STAIR_UP)
                if ups:
                    yield True
                    y, x = min(ups, key=lambda p: dis[p])
                    if (bl.y, bl.x) != (y, x):
                        agent.go_to(y, x)
                    else:
                        agent.log(f'PEACEFUL_MINES fast-nav climbing out of {level.key()}')
                        agent.move('<')
                    return
            yield False

        if level.dungeon_number == Level.DUNGEONS_OF_DOOM:
            depth = level.level_number
            # Check all visited Dlvl 2-4 for a known or candidate Mines branch '>'
            branch_hit = None
            for d in (2, 3, 4):
                k = (Level.DUNGEONS_OF_DOOM, d)
                lv = agent.levels.get(k)
                if lv is None:
                    continue
                all_d = list(zip(*utils.isin(lv.objects, G.STAIR_DOWN).nonzero()))
                for p in all_d:
                    dest = (lv.stair_destination.get(p) or (None,))[0]
                    if dest is not None and dest[0] == Level.GNOMISH_MINES:
                        branch_hit = (k, p)
                        break
                if branch_hit is not None:
                    break
                if len(all_d) >= 2:
                    cands = [p for p in all_d if (lv.stair_destination.get(p) or (None,))[0] != (Level.DUNGEONS_OF_DOOM, d + 1)]
                    if cands:
                        branch_hit = (k, cands[0])
                        break

            if branch_hit is not None:
                bkey, bp = branch_hit
                if level.key() == bkey:
                    if dis[bp] != -1:
                        yield True
                        if (bl.y, bl.x) != bp:
                            agent.go_to(*bp)
                        else:
                            agent.log(f'PEACEFUL_MINES fast-nav entering Mines branch at {bp} on {bkey}')
                            agent.move('>')
                        return
                    yield False
                elif depth > bkey[1]:
                    ups = reachable(G.STAIR_UP)
                    if ups:
                        yield True
                        y, x = min(ups, key=lambda p: dis[p])
                        if (bl.y, bl.x) != (y, x):
                            agent.go_to(y, x)
                        else:
                            agent.move('<')
                        return
                    yield False
                else:
                    dest_fn = lambda p: (level.stair_destination.get(p) or (None,))[0]
                    downs = [p for p in reachable(G.STAIR_DOWN) if (dest_fn(p) or (None,))[0] != Level.GNOMISH_MINES]
                    if downs:
                        yield True
                        y, x = min(downs, key=lambda p: dis[p])
                        if (bl.y, bl.x) != (y, x):
                            agent.go_to(y, x)
                        else:
                            agent.move('>')
                        return
                    yield False

            if depth > 4:
                ups = reachable(G.STAIR_UP)
                if ups:
                    yield True
                    y, x = min(ups, key=lambda p: dis[p])
                    if (bl.y, bl.x) != (y, x):
                        agent.go_to(y, x)
                    else:
                        agent.move('<')
                    return
                yield False

            if depth == 1:
                downs = reachable(G.STAIR_DOWN)
                if downs:
                    yield True
                    y, x = min(downs, key=lambda p: dis[p])
                    if (bl.y, bl.x) != (y, x):
                        agent.go_to(y, x)
                    else:
                        agent.move('>')
                    return
                yield False

            # Dlvl 2-4, no Mines branch seen yet: fast explore reachable rooms (no exhaustive wall search)
            d_since = self.__dict__.setdefault('_pmines_d_since', {}).setdefault(level.key(), int(bl.time))
            d_done = self.__dict__.setdefault('_pmines_d_done', set())
            if level.key() not in d_done and int(bl.time) - d_since < 250:
                yield True
                before = agent.step_count
                did = agent.exploration.explore1(0).run()
                if not did:
                    d_done.add(level.key())
                    if agent.step_count == before:
                        downs = reachable(G.STAIR_DOWN)
                        if depth < 4 and downs:
                            y, x = min(downs, key=lambda p: dis[p])
                            try:
                                if (bl.y, bl.x) != (y, x):
                                    agent.go_to(y, x)
                                else:
                                    agent.move('>')
                            except (AgentPanic, AssertionError):
                                agent.search()
                        else:
                            agent.search()
                return
            d_done.add(level.key())
            if depth < 4:
                downs = reachable(G.STAIR_DOWN)
                if downs:
                    yield True
                    y, x = min(downs, key=lambda p: dis[p])
                    if (bl.y, bl.x) != (y, x):
                        agent.go_to(y, x)
                    else:
                        agent.move('>')
                    return
            elif all((Level.DUNGEONS_OF_DOOM, dd) in d_done for dd in (2, 3, 4)):
                agent.log(f'PEACEFUL_MINES fast-nav: D2-D4 fast-explored with no branch found; aborting cleanly')
                self._peaceful_mines_done = True
                if _plan is not None:
                    _plan.mark_mines_done()
            yield False

        if level.dungeon_number == Level.GNOMISH_MINES:
            cur_d = level.level_number
            tgt_d = mines_tgt[1]
            if cur_d == tgt_d:
                yield False  # On target Mines / Minetown level: let normal tour exploration + shopping run
            if cur_d > tgt_d:
                ups = reachable(G.STAIR_UP)
                if ups:
                    yield True
                    y, x = min(ups, key=lambda p: dis[p])
                    if (bl.y, bl.x) != (y, x):
                        agent.go_to(y, x)
                    else:
                        agent.move('<')
                    return
                yield False
            downs = reachable(G.STAIR_DOWN)
            if downs:
                yield True
                y, x = min(downs, key=lambda p: dis[p])
                if (bl.y, bl.x) != (y, x):
                    agent.go_to(y, x)
                else:
                    agent.log(f'PEACEFUL_MINES fast-nav descending from {level.key()} toward {mines_tgt}')
                    agent.move('>')
                return
            yield True
            before = agent.step_count
            did = agent.exploration.explore1(0, kick_doors=False).run()
            if not did and agent.step_count == before:
                did = agent.exploration.explore1(None, kick_doors=False).run()
                if not did and agent.step_count == before:
                    agent.search()
            return
        yield False

    @utils.debug_log('quaff_unknown_potions')
    @Strategy.wrap
    def quaff_unknown_potions(self, *, _trial_ref=None):
        """(2026-09-29, David: identify the pile) QUAFF_TEST: drink-test one potion of each unknown appearance when safe
        (HP >= 90%, nothing hostile in view, not Weak, open room square, not Sokoban/shop). potion.c odds: most unknown
        potions are harmless or good (healing 5.7%, extra healing 4.7%, restore/gain ability, speed, see invisible, water);
        the bad ones pass (sleeping, blindness, hallucination, confusion, levitation) or hurt a little (sickness, acid).
        Knowing healing potions matters: the emergency code quaffs only identified ones."""
        if _trial_ref is None and not legacy_allowed(self.agent, 'quaff_unknown_potions'):
            yield False
        agent = self.agent
        bl = agent.blstats
        cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION]) if agent.last_observation is not None else 0
        level = agent.current_level()
        if agent.character.prop.polymorph or agent.character.prop.blind or \
                cond & (nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU | nh.BL_MASK_BLIND | nh.BL_MASK_LEV) or \
                bl.hitpoints < 0.9 * bl.max_hitpoints or bl.hunger_state >= Hunger.WEAK or agent.get_visible_monsters() or \
                (jf_config.QUAFF_MIN_HP and bl.hitpoints <= jf_config.QUAFF_MIN_HP) or \
                level.dungeon_number == Level.SOKOBAN or level.shop[bl.y, bl.x] or level.shop_interior[bl.y, bl.x]:
            yield False
        y0, x0 = bl.y, bl.x
        open_nb = sum(1 for yy, xx in agent.neighbors(y0, x0, shuffle=False) if level.walkable[yy, xx])
        if open_nb < 6 or level.objects[y0, x0] not in (SS.S_room, SS.S_darkroom):
            yield False
        done = self.__dict__.setdefault('_quaffed_looks', set())
        _econ_quaff = None
        if jf_config.ITEM_ECONOMY_MODE:
            from .item_economy import get_controller as _get_econ_ctrl, pack_deploy_enabled as _econ_pd
            if _econ_pd(agent):
                _econ_quaff = _get_econ_ctrl(agent)
        pot = next((i for i in agent.inventory.items
                    if i.category == nh.POTION_CLASS and not i.is_unambiguous() and i.status != Item.CURSED and
                    (_trial_ref is None or agent.inventory.items.get_letter(i)==_trial_ref) and
                    (_econ_quaff is None or _econ_quaff.allow_blind_quaff_test(i)) and
                    (i.text or '').split(' (')[0].split(' ', 1)[-1] not in done), None)
        if pot is None or self._elb_test_cooldown():
            yield False
        if jf_config.P33_NHSIM_MACRO_SUPERVISOR_V1:
            from .combat.nhsim.macro_supervisor import nhsim_safe_blind_trial
            if not nhsim_safe_blind_trial(agent, 'quaff', pot):
                yield False
        yield True
        if not self._test_on_elbereth('quaff'):
            return
        look = (pot.text or '').split(' (')[0].split(' ', 1)[-1]
        done.add(look)
        from .item.consultation import inventory_snapshot, record_bot_receipt
        before_public = inventory_snapshot(agent)
        agent.log(f'QUAFF testing {pot.text!r}')
        quaff_returned = False
        quaff_message = None
        learn_attempted = False
        quaff_before_bound = False
        quaff_ref = agent.inventory.items.get_letter(pot)
        try:
            if jf_config.ITEM_ID_MSGS:
                from . import item_id
                quaff_before_bound = item_id.single_potion_public_binding(agent, pot, quaff_ref)
            agent.inventory.quaff(pot)
            quaff_returned = True
            # Keep the actual effect before learning/refresh can replace it
            # with an unrelated bag-inspection message.
            quaff_message = agent.message or ''
            agent.log(f'QUAFF result: {(agent.message or "")[:100]!r}')
            if jf_config.ITEM_ID_MSGS:
                from . import item_id
                learn_attempted = True
                item_id.learn(agent, pot, quaff_message)
            agent.inventory.items.update(force=True)
        except Exception as e:
            if jf_config.ITEM_ID_MSGS and not learn_attempted:
                from . import item_id
                item_id.learn_interrupted_single_consumption(
                    agent, pot, quaff_ref, before_public, agent.message or '',
                    before_bound=quaff_before_bound)
            from .item.consultation import record_bot_interruption
            record_bot_interruption(agent, 'potion use-identification',
                                    before_public, quaff_message if quaff_returned else agent.message or '', e)
            if not quaff_returned and isinstance(e, (AgentPanic, AssertionError)):
                agent.log(f'QUAFF failed: {e}')
                return
            raise
        record_bot_receipt(agent, 'potion use-identification', before_public, quaff_message)

    def _blind_read_armor_risk(self, scroll):
        # read.c:1157-1183, do_wear.c:2701-2756: an unknown destroy-armor
        # scroll can destroy worn equipment even when blessed. Stacks/late-game
        # status do not remove this risk. Safe price/type narrowing still works.
        if jf_config.ITEM_ECONOMY_MODE:
            from .item_economy import get_controller as _get_econ_ctrl, price_id_enabled as _econ_pid
            if _econ_pid(self.agent):
                _ec = _get_econ_ctrl(self.agent)
                if _ec is not None and _ec.scroll_safe_from_destroy_armor(
                    scroll, stack_copies=_ec.scroll_stack_copies(scroll)
                ):
                    return False
        return (any(o.name == 'destroy armor' for o in scroll.objs)
                and any(i.is_armor() and i.equipped for i in self.agent.inventory.items))

    @utils.debug_log('read_unknown_scrolls')
    @Strategy.wrap
    def read_unknown_scrolls(self, *, _trial_ref=None):
        """(ours) JF_READ_SCROLLS: read-test an unidentified scroll when it is safe. objects.c odds: identify 18%,
        enchant weapon 8%, enchant armor 7% (AC), remove curse 6.5%, teleport 5.5%, mapping 4.5% vs destroy armor
        3.2%, amnesia 3.5%, fire 3%, create monster 4.5%, punishment 1.5%. Genocide asks for a species: ravens
        (Medusa-3's flock, the top pre-Castle killer); other menus/prompts get ESC."""
        if _trial_ref is None and not legacy_allowed(self.agent, 'read_unknown_scrolls'):
            yield False
        agent = self.agent
        bl = agent.blstats
        cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION]) if agent.last_observation is not None else 0
        level = agent.current_level()
        if agent.character.prop.polymorph or agent.character.prop.blind or \
                cond & (nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU | nh.BL_MASK_BLIND) or \
                bl.hitpoints < 0.9 * bl.max_hitpoints or agent.get_visible_monsters() or \
                level.dungeon_number == Level.SOKOBAN or level.shop[bl.y, bl.x] or level.shop_interior[bl.y, bl.x]:
            yield False
        # (2026-10-10) no peaceful in range either (get_visible_monsters leaves them out): hunt12 s10974 read an unknown
        # scroll of fire in a temple, the flames hit the priest of Loki, who killed it. Nor on an altar square.
        mons = utils.isin(agent.glyphs, G.MONS) & ~utils.isin(agent.glyphs, G.PETS)
        mons[bl.y, bl.x] = False
        ys, xs = mons.nonzero()
        if any(max(abs(int(y) - bl.y), abs(int(x) - bl.x)) <= 8 for y, x in zip(ys, xs)) or \
                level.objects[bl.y, bl.x] in G.ALTAR:
            yield False
        # (2026-09-29) only in an open room square: a scroll of earth drops boulders on the 8 neighbours (read.c
        # drop_boulder_on_player/..., round 4 froze two games boxed in a corridor); in a room one can be pushed away
        y0, x0 = bl.y, bl.x
        open_nb = sum(1 for yy, xx in agent.neighbors(y0, x0, shuffle=False) if level.walkable[yy, xx] and
                      level.objects[yy, xx] not in G.DOORS)
        if open_nb < 6 or level.objects[y0, x0] in G.DOORS or level.objects[y0, x0] not in (SS.S_room, SS.S_darkroom):
            yield False
        done = self.__dict__.setdefault('_read_labels', set())
        # (ours) armor strategy: a known enchant armor goes on whenever no worn piece is past the safe limit
        # (read.c: a piece above +3, or +5 for elven armor, can evaporate); the scroll picks a random worn piece
        worn = [i for i in agent.inventory.items if i.is_armor() and i.equipped]
        def _limit(i):
            return 5 if 'elven' in (i.text or '') else 3
        safe_to_enchant = worn and all(i.modifier is None or i.modifier <= _limit(i) for i in worn)
        known_ea = next((i for i in flatten_items(agent.inventory.items)
                         if i.category == nh.SCROLL_CLASS and i.is_unambiguous() and
                         i.object.name == 'enchant armor' and i.status != Item.CURSED), None) if safe_to_enchant and _trial_ref is None else None
        if known_ea is not None:
            yield True
            known_ea = agent.inventory.move_to_inventory(known_ea)
            agent.log(f'ARMOR enchanting with {known_ea.text!r}; worn: {[i.text for i in worn]}')
            with agent.atom_operation():
                agent.step(A.Command.READ)
                if 'What do you want to read?' in (agent.single_message or agent.message):
                    agent.type_text(agent.inventory.items.get_letter(known_ea))
                else:
                    agent.step(A.Command.ESC)
            agent.log(f'ARMOR result: {(agent.message or "")[:100]!r}')
            agent.inventory.items.update(force=True)
            return
        # (2026-09-30, David) before Sokoban is done, never a scroll that may be punishment or amnesia: dev48 s? read
        # one before Sokoban, dragged a ball and chain there, and travel/pushes couldn't reach the plan's squares
        # (amnesia would wipe the level maps). Price ID narrowing i.objs lets the safe ones through.
        pre_soko = jf_config.READ_SAFE_BEFORE_SOKO and self.milestone <= Milestone.SOLVE_SOKOBAN and \
            not getattr(agent, '_soko_prize_logged', False) and \
            not (jf_config.READ_IN_GRIND and self.milestone == Milestone.BE_ON_FIRST_LEVEL and
                 level.dungeon_number == Level.DUNGEONS_OF_DOOM)
        # (2026-10-09) READ_IN_GRIND: disc80 (no gate) read 2.5x more, enchant armor 9 -> 15, but Sokoban prizes 23 -> 18;
        # the grind on Dlvl 1-3 is far from Sokoban -- read there, keep the gate from the grind's end to the prize
        risky = ('punishment', 'amnesia')
        def _ok_by_price(i):
            # (2026-10-09) READ_BY_PRICE, the wiki's scroll doctrine (nethackwiki Scroll / Price identification): price
            # groups 20-80 (identify, light, enchant weapon, blank, enchant armor, remove curse) are safe to read; the 100
            # group (fire, destroy armor, teleport...) only after Sokoban; never one that may be in the 200/300 groups
            # (amnesia, create monster, earth, taming, punishment, genocide, charging, stinking cloud).
            names = {o.name for o in (i.objs or ())}
            # disc90: forbidding unpriced scrolls after Sokoban cut reads 311 -> 37 and the identified share; keep the old
            # post-Sokoban behaviour and only ADD price-safe reads before Sokoban
            if not pre_soko:
                return True
            if bool(names) and names <= item_id.SCROLL_SAFE:
                return True
            # (2026-10-09) READ_STACKS: a stack of 2+ of one label is most likely identify (objects.c 18%, P ~ p^2:
            # identify ~45% of pairs, light ~11%; punishment+amnesia ~2%) -- read it before Sokoban unless its price says it's risky
            # count every copy of the label: copies of different BUC don't merge (disc97 s10462: 3 single GARVEN DEH
            # = identify, never read)
            same = sum(getattr(j, 'count', 1) for j in flatten_items(agent.inventory.items)
                       if j.category == nh.SCROLL_CLASS and j.glyphs and i.glyphs and j.glyphs[0] == i.glyphs[0])
            return jf_config.READ_STACKS and same >= 2 and \
                not (names and names <= (item_id.SCROLL_MEDIUM | item_id.SCROLL_DANGER))
        from . import item_id
        from .known_item_actions import references
        public_refs = references(agent) if _trial_ref is not None else {}
        eligible = [i for i in flatten_items(agent.inventory.items)
                    if i.category == nh.SCROLL_CLASS and not i.is_unambiguous() and 'labeled' in (i.text or '')
                    and (_trial_ref is None or public_refs.get(_trial_ref) is i)
                    and 'unlabeled' not in (i.text or '') and i.status != Item.CURSED and
                    i.text.split(' labeled ')[-1].split(' (')[0] not in done and
                    (_ok_by_price(i) if jf_config.READ_BY_PRICE else
                     not (pre_soko and any(o.name in risky for o in (i.objs or ()))))]
        for candidate in eligible:
            if self._blind_read_armor_risk(candidate):
                signature = (candidate.text, tuple(i.text for i in worn))
                seen = self.__dict__.setdefault('_blind_read_armor_logged', set())
                if signature not in seen:
                    seen.add(signature)
                    agent.log(f'READ deferred armor risk: {candidate.text!r}; destroy armor remains possible; preserve worn equipment')
        scroll = next((i for i in eligible if not self._blind_read_armor_risk(i)), None)
        if scroll is not None and jf_config.P33_NHSIM_MACRO_SUPERVISOR_V1:
            from .combat.nhsim.macro_supervisor import nhsim_safe_blind_trial
            if not nhsim_safe_blind_trial(agent, 'read', scroll):
                scroll = None
        # (2026-10-09) READ_KNOWN_IDENTIFY: a known scroll of identify is read whenever something worth identifying is
        # carried (xt5 ground truth: 9/16 games ended with identify scrolls unread -- once the label was known, nothing
        # ever read the rest). Rings/wands/amulets first; the menu handler below picks the target.
        known_id = None
        if jf_config.READ_KNOWN_IDENTIFY and _trial_ref is None:
            _worth_cats = (nh.RING_CLASS, nh.WAND_CLASS, nh.AMULET_CLASS, nh.POTION_CLASS, nh.SCROLL_CLASS)
            _econ_id_ctrl = None
            if jf_config.ITEM_ECONOMY_MODE:
                from .item_economy import get_controller as _get_econ_ctrl_w, idmenu_voi_enabled as _econ_voi_w
                if _econ_voi_w(agent):
                    _econ_id_ctrl = _get_econ_ctrl_w(agent)
            worth = [i for i in agent.inventory.items if
                     (_econ_id_ctrl.is_high_voi_id_candidate(i) if _econ_id_ctrl is not None
                      else (i.category in _worth_cats and not i.is_unambiguous())) or
                     (i.is_unambiguous() and (i.category == nh.WAND_CLASS or
                       (i.category == nh.TOOL_CLASS and i.object.name == 'magic marker'))
                      and Item.parse_charge_counts(i.uses) is None)]
            if worth:
                known_id = next((i for i in flatten_items(agent.inventory.items)
                                 if i.category == nh.SCROLL_CLASS and i.is_unambiguous() and
                                 i.object.name == 'identify'), None)
        if known_id is not None:
            scroll = known_id
        if scroll is None:
            yield False
        yield True
        if known_id is None:
            label = scroll.text.split(' labeled ')[-1].split(' (')[0]
            done.add(label)
        scroll = agent.inventory.move_to_inventory(scroll)
        letter = agent.inventory.items.get_letter(scroll)
        from .item.consultation import inventory_snapshot, record_bot_receipt
        before_public = inventory_snapshot(agent)
        agent.log(f'READ testing {scroll.text!r}')
        agent._unbox_now = False

        def screen():
            obs = agent.last_observation
            return '\n'.join(bytes(r).decode('latin-1') for r in obs['tty_chars']) if obs is not None else ''

        with agent.atom_operation():
            agent.step(A.Command.READ)
            if 'What do you want to read?' not in (agent.single_message or agent.message):
                agent.step(A.Command.ESC)
                return
            agent.type_text(letter)
            for _ in range(4):
                msg = agent.message or ''
                scr = screen()
                if 'center the cloud' in msg:
                    agent.answer_cloud_prompt()
                    break
                if 'genocide' in msg and ('What monster' in msg or 'What class' in msg):
                    # (2026-10-09, doctrine audit S1) the top killers, not ravens: blessed (class) -> 'c' (cockatrice,
                    # chickatrice, pyrolisk: 31 of 396 deaths); uncursed (one species) -> soldier ant, minotaur when deep
                    if jf_config.GENOCIDE_TARGETS:
                        tgt = 'c' if 'What class' in msg else \
                            ('soldier ant' if agent.blstats.depth <= 12 else 'minotaur')
                    else:
                        tgt = 'raven' if 'What monster' in msg else 'B'
                    agent.type_text(tgt)
                    agent.step(A.MiscAction.MORE)
                    agent.log(f'READ genocide: {tgt}')
                    continue
                if 'identify' in msg and 'Choose an item' in msg or 'What would you like to identify' in scr:
                    econ_pick_let = None
                    if jf_config.ITEM_ECONOMY_MODE:
                        from .item_economy import get_controller as _get_econ_ctrl, idmenu_voi_enabled as _econ_voi_m
                        if _econ_voi_m(agent):
                            _ec_m = _get_econ_ctrl(agent)
                            if _ec_m is not None:
                                _all_lets = {agent.inventory.items.get_letter(i) for i in agent.inventory.items}
                                econ_pick_let = _ec_m.identify_menu_choice(_all_lets)
                    if econ_pick_let is not None:
                        agent.type_text(econ_pick_let)
                        agent.step(A.MiscAction.MORE)
                        agent.log(f'READ identify: Bayesian VoI picked {econ_pick_let!r}')
                        continue
                    # pick the most valuable unknown: ring > wand > amulet > potion > scroll
                    rank = {nh.RING_CLASS: 0, nh.WAND_CLASS: 1, nh.AMULET_CLASS: 2, nh.POTION_CLASS: 3,
                            nh.SCROLL_CLASS: 4}
                    cands = sorted((i for i in agent.inventory.items if i.category in rank and not i.is_unambiguous()),
                                   key=lambda i: rank[i.category])
                    if cands:
                        pick = cands[0]
                        agent.log(f'IDSCR before: msg={msg[:80]!r} scr={[l.rstrip() for l in scr.splitlines()[:6] if l.strip()]!r}')
                        agent.type_text(agent.inventory.items.get_letter(pick))
                        agent.log(f'IDSCR after letter: msg={(agent.message or "")[:80]!r} scr={[l.rstrip() for l in screen().splitlines()[:6] if l.strip()]!r}')
                        agent.step(A.MiscAction.MORE)
                        agent.log(f'READ identify: picked {pick.text!r}')
                    else:
                        agent.step(A.Command.ESC)
                    continue
                if 'What do you want to charge' in msg:
                    # (2026-09-29) charge the most useful wand instead of wasting the scroll: wishing > digging (our escape)
                    # > teleportation > striking > any known wand
                    order = ['wishing', 'digging', 'teleportation', 'striking', 'sleep', 'cold', 'fire', 'lightning']
                    wands = [i for i in agent.inventory.items if i.category == nh.WAND_CLASS]
                    known = [i for i in wands if i.is_unambiguous()]
                    known.sort(key=lambda i: order.index(i.object.name) if i.object.name in order else len(order))
                    pick = (known or wands or [None])[0]
                    if pick is not None:
                        agent.type_text(agent.inventory.items.get_letter(pick))
                        agent.log(f'READ charging: picked {pick.text!r}')
                    else:
                        agent.step(A.Command.ESC)
                    continue
                if 'Where do you want to center' in msg or 'Pick an object' in msg:
                    agent.step(A.Command.ESC)
                    continue
                break
        agent.log(f'READ result: {(agent.message or "")[:100]!r}')
        if jf_config.ITEM_ID_MSGS:
            from . import item_id
            item_id.learn(agent, scroll, agent.message or '')
        if 'ceiling rumbles' in (agent.message or ''):
            agent._unbox_now = True     # scroll of earth: boulders all around -- push one out right away
        agent.inventory.items.update(force=True)
        record_bot_receipt(agent, 'scroll read test', before_public, agent.message or '')

    def _excalibur_swords(self):
        candidates = []
        for item in flatten_items(self.agent.inventory.items):
            if item.is_unambiguous() and item.object == O.from_name('long sword'):
                if item.dmg_bonus is not None:
                    return []  # Preserve existing public artifact exclusion.
                candidates.append(item)
        return candidates

    @utils.debug_log('dip_for_excalibur')
    @Strategy.wrap
    def dip_for_excalibur(self, _shared=False, _target_item=None, _fountain=None):
        from .calm_fountain import owns
        if owns(self) and not _shared:
            yield False
        if _shared and (not owns(self) or not self._safe_to_dip()
                        or _target_item is None or _fountain !=
                        (int(self.agent.blstats.y), int(self.agent.blstats.x))):
            yield False
        if self.agent.character.alignment != Character.LAWFUL or self.agent.blstats.experience_level < 5:
            yield False
        if self.agent.current_level().dungeon_number == Level.GNOMISH_MINES and \
                (self.minetown_level is None or self.agent.current_level().key() == self.minetown_level):
            yield False

        dis = self.agent.bfs()
        mask = utils.isin(self.agent.current_level().objects, G.FOUNTAIN) & (dis != -1)
        if not mask.any():
            yield False

        def excalibur_candidate():
            candidates = self._excalibur_swords()
            if _shared:
                from .known_item_actions import references
                item = references(self.agent).get(_target_item.address)
                return item if (_target_item.matches(item) and item.count == 1
                                and any(item is c for c in candidates)) else None
            return candidates[-1] if candidates else None

        if excalibur_candidate() is None:
            yield False
        yield True

        target = _fountain if _shared else list(zip(*mask.nonzero()))[0]
        if _shared and not mask[target]:
            return
        self.agent.go_to(*target)

        # fountain.c:167-215/368-407 can remove the feature after a dip.
        # Hero/object glyphs may leave cached terrain unchanged. Re-read public
        # terrain after task activation/travel before opening a fresh DIP menu.
        if not self.agent.check_terrain(force=True):
            self.agent.log('EXCAL fountain terrain refresh unavailable; replan')
            return
        if self.agent.current_level().objects[self.agent.blstats.y, self.agent.blstats.x] not in G.FOUNTAIN:
            self.agent.log('EXCAL fountain absent after public terrain refresh; replan')
            return

        candidate = excalibur_candidate()
        if candidate is None:
            return
        unwielded_for_dip = False
        _plan_excal = self._get_presoko_plan().allows_unwielded_excal() if jf_config.PRESOKO_PLAN_MODE else False
        excal_v23 = bool(
            jf_config.EXCAL_GUARANTEED_V2
            or jf_config.EXCAL_GUARANTEED_V3
            or jf_config.EARLY_EXCAL_PICK_SAFE_V1
            or self._mines_prog_active()
            or _plan_excal
        )
        doorstep_v2 = bool(jf_config.SOKO_DOORSTEP_EXCAL_V2 and self.__dict__.get('_doorstep_excal_active', False))
        # NetHack 3.6.7 fountain.c:dipfountain(): dipping a wielded cursed long sword is legal and
        # Lady of the Lake bless(obj) turns it into blessed rustproof Excalibur (unwelding it!).
        welded_cursed_ls = bool(
            jf_config.EXCAL_DOORSTEP_FIX_V1
            and candidate.equipped
            and candidate.status == Item.CURSED
            and self.agent.hands_welded()
        )
        rl_pick_unwield = False
        if (not welded_cursed_ls) and jf_config.PRESOKO_MACRO_RL_V1 and candidate.equipped:
            dt_rl = self.dive.digging_tool()
            if (dt_rl is not None and getattr(dt_rl.object, 'name', '') == 'pick-axe'
                    and dt_rl.status in (Item.UNCURSED, Item.BLESSED)):
                if bool(self.agent.inventory.wield(dt_rl)):
                    candidate = excalibur_candidate()
                    if candidate is None or candidate.equipped:
                        return
                    unwielded_for_dip = True
                    rl_pick_unwield = True
        if (not welded_cursed_ls) and (not rl_pick_unwield) and (os.environ.get("JF_DIP_UNWIELDED") == "1" or jf_config.EXCAL_XL5_V1 or jf_config.EXCAL_REWIELD_V1 or excal_v23 or doorstep_v2) and candidate.equipped and \
                (self.dive.digging_tool() is not None or jf_config.EXCAL_XL5_V1 or jf_config.EXCAL_REWIELD_V1 or jf_config.EXCAL_GUARANTEED_V3 or self._mines_prog_active() or doorstep_v2):
            # (ours) fountain.c dipfountain needs no wielded sword; a silent curse (case 16) on an unwielded sword
            # welds nothing, so the pick-axe stays usable: hold the pick (or spare 1H weapon / bare hands) while dipping
            dt = self.dive.digging_tool()
            wielded_alt = False
            if dt is not None and getattr(dt.object, 'name', '') == 'pick-axe' and (not (doorstep_v2 or excal_v23) or dt.status in (Item.UNCURSED, Item.BLESSED)):
                wielded_alt = bool(self.agent.inventory.wield(dt))
            elif dt is not None and not (excal_v23 or doorstep_v2):
                wielded_alt = bool(self.agent.inventory.wield(dt))
            if not wielded_alt and (excal_v23 or doorstep_v2):
                spare = next((
                    i for i in self.agent.inventory.items
                    if i is not candidate and i.is_weapon() and i.status != Item.CURSED
                    and not getattr(i.objs[0], 'bi', False)
                    and i.shop_status != Item.UNPAID
                ), None)
                if spare is not None:
                    wielded_alt = bool(self.agent.inventory.wield(spare))
            if not wielded_alt and (jf_config.EXCAL_XL5_V1 or jf_config.EXCAL_REWIELD_V1 or excal_v23 or doorstep_v2):
                self.agent.inventory.wield(None)
            candidate = excalibur_candidate()
            if candidate is None or candidate.equipped:
                return
            unwielded_for_dip = True
            if doorstep_v2:
                self._doorstep_excal_unwielded = True

        # TODO: refactor
        try:
            with self.agent.atom_operation():
                candidate = self.agent.inventory.move_to_inventory(candidate)
                self.agent.step(A.Command.DIP)
                self.agent.type_text(self.agent.inventory.items.get_letter(candidate))
                if ('What do you want to dip ' in self.agent.message and 'into?' in self.agent.message) or \
                        "You don't have anything to dip " in self.agent.message:
                    raise AgentPanic('no fountain here')
        finally:
            if unwielded_for_dip and (jf_config.EXCAL_REWIELD_V1 or excal_v23 or rl_pick_unwield or doorstep_v2):
                try:
                    self.agent.inventory.items.update(force=True)
                    best_wep = self.agent.inventory.get_best_melee_weapon()
                    if best_wep is not None and not best_wep.equipped and best_wep.status != Item.CURSED:
                        self.agent.inventory.wield(best_wep)
                except (AgentPanic, AssertionError):
                    pass
        return True  # One native DIP issued, not proof of Excalibur or benefit.

    def _needs_oracle_excalibur(self):
        if not jf_config.EXCAL_GUARANTEED_V3 or self.oracle_level is None:
            return False
        agent = self.agent
        bl = agent.blstats
        if (agent.character.alignment != Character.LAWFUL
                or bl.experience_level < 7
                or agent.character.prop.polymorph
                or getattr(agent, 'prayer_failed', False)
                or bl.hitpoints < 0.8 * bl.max_hitpoints
                or bl.hunger_state >= Hunger.HUNGRY
                or agent.hostile_near(6)
                or not self._safe_to_dip()):
            return False
        tries = self.__dict__.get('_excal_seek_tries', {})
        departs = self.__dict__.get('_excal_seek_departs', {})
        if (tries.get(self.oracle_level, 0) >= 2
                or departs.get(self.oracle_level, 0) >= jf_config.EXCAL_SEEK_MAX_TRIPS):
            return False
        swords = [i for i in flatten_items(agent.inventory.items)
                  if i.is_unambiguous() and i.object == O.from_name('long sword')]
        return bool(swords) and not any(i.dmg_bonus is not None for i in swords)

    @utils.debug_log('excal_seek')
    @Strategy.wrap
    def excal_seek(self, _shared=False, _approach_only=False, _target_level=None):
        """(2026-10-09, David: 'no meaningful awareness of item strategy') EXCAL_SEEK: dip_for_excalibur only uses a
        fountain on the current level. disc45: of 32 games alive past T15000 without Excalibur, 6 had seen a fountain
        and never dipped. Lawful, XL 5+, a plain long sword, no fountain here: travel to the nearest visited main-dungeon
        level with a known fountain; dip_for_excalibur fires on arrival. Two tries per target level."""
        agent = self.agent
        from .calm_fountain import owns
        if (owns(self) and not _shared) or (_shared and (not owns(self) or not _approach_only)):
            yield False
        if not jf_config.EXCAL_SEEK or agent.character.alignment != Character.LAWFUL or \
                agent.blstats.experience_level < 5 or agent.character.prop.polymorph or not self._safe_to_dip() or \
                agent.hostile_near(6):
            yield False
        cur = agent.current_level()
        if cur.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES):
            yield False
        if jf_config.PRESOKO_MACRO_RL_V1 and cur.dungeon_number == Level.GNOMISH_MINES:
            from .presoko_rl.controller import get_presoko_rl_controller
            _rlc = get_presoko_rl_controller(agent)
            if _rlc is not None and _rlc.active_mines_target(self) is not None:
                yield False
        if jf_config.PRESOKO_PLAN_MODE and cur.dungeon_number == Level.GNOMISH_MINES:
            if self._get_presoko_plan().active_mines_target() is not None:
                yield False
        if jf_config.MINETOWN_EARLY_PROG_V1 and cur.dungeon_number == Level.GNOMISH_MINES and self.milestone == Milestone.FIND_MINETOWN:
            yield False
        swords = [i for i in flatten_items(agent.inventory.items)
                  if i.is_unambiguous() and i.object == O.from_name('long sword')]
        if not swords or any(i.dmg_bonus is not None for i in swords):
            yield False
        if (utils.isin(cur.objects, G.FOUNTAIN) & (agent.bfs() != -1)).any():
            yield False
        tries = self.__dict__.setdefault('_excal_seek_tries', {})
        departs = self.__dict__.setdefault('_excal_seek_departs', {})
        # (2026-10-09) also cap departures: disc71 had 2145 'going' for 83 arrivals -- interrupted trips didn't count
        from .calm_fountain import continuing_seek
        targets = [k for k, lv in agent.levels.items() if k[0] == Level.DUNGEONS_OF_DOOM and k != cur.key() and
                   tries.get(k, 0) < 2 and (departs.get(k, 0) < jf_config.EXCAL_SEEK_MAX_TRIPS
                                          or (_shared and continuing_seek(self, k))) and
                   utils.isin(lv.objects, G.FOUNTAIN).any()]
        oracle_trip = False
        _plan_excal_s = self._get_presoko_plan().allows_unwielded_excal() if jf_config.PRESOKO_PLAN_MODE else False
        excal_v23 = bool(
            jf_config.EXCAL_GUARANTEED_V2
            or jf_config.EXCAL_GUARANTEED_V3
            or jf_config.PRESOKO_MACRO_RL_V1
            or _plan_excal_s
        )
        if not targets and (jf_config.EXCAL_ORACLE or jf_config.LYCAN_AND_ORACLE_V1 or excal_v23) and self.oracle_level is not None and \
                (self.oracle_level != cur.key() or jf_config.LYCAN_AND_ORACLE_V1 or excal_v23) and tries.get(self.oracle_level, 0) < 2:
            # (2026-10-09) disc45: 25/32 long Excalibur-less games never saw a fountain; oracle.des puts four next to
            # the Oracle at the map centre
            targets, oracle_trip = [self.oracle_level], True
        if not targets:
            yield False
        if _target_level is not None and _target_level not in targets:
            yield False
        target = (_target_level if _target_level is not None else
                  min(targets, key=lambda k: abs(k[1] - agent.blstats.depth)))
        path = [] if target == cur.key() else agent.exploration.get_path_to_level(*target)
        if path is None:
            yield False
        yield True
        if not (_shared and continuing_seek(self, target)):
            departs[target] = departs.get(target, 0) + 1
            if _shared:
                self._shared_fountain_trip['departed'] = True
        agent.log(f'EXCAL_SEEK going to the fountain level {target} (trip {departs[target]}, arrivals {tries.get(target, 0)})')
        try:
            if path:
                agent.exploration.follow_level_path_strategy(path, agent.exploration.go_to_strategy).run()
        finally:
            # a trip cut short by a fight doesn't count (xs10354: two interrupted trips used up both tries)
            if agent.current_level().key() == target:
                tries[target] = tries.get(target, 0) + 1
        # xt10354: arrived on Dlvl 1 and the grind (XL 7 -> Dlvl 2) walked straight back down before dip_for_excalibur
        # got its turn -- dip now
        if agent.current_level().key() == target and \
                not (utils.isin(agent.current_level().objects, G.FOUNTAIN) & (agent.bfs() != -1)).any():
            # the Oracle's centre not seen yet (xo10422: identified by sound only): explore until a fountain is reachable
            t0 = agent.blstats.time
            agent.log(f'EXCAL_SEEK oracle trip={oracle_trip}: no fountain in view, exploring (<= 400 turns)')
            have = lambda: (utils.isin(agent.current_level().objects, G.FOUNTAIN) & (agent.bfs() != -1)).any()
            if jf_config.LYCAN_AND_ORACLE_V1 or jf_config.EXCAL_GUARANTEED_V2 or jf_config.EXCAL_GUARANTEED_V3 or excal_v23:
                agent.exploration.explore1(0).repeat().until(
                    agent, lambda: have() or agent.blstats.time - t0 > 350 or agent.hostile_near(4) or
                    agent.current_level().key() != target).run()
            else:
                agent.exploration.explore1(None).until(
                    agent, lambda: have() or agent.blstats.time - t0 > 400 or agent.hostile_near(4) or
                    agent.current_level().key() != target).run()
        if _approach_only:
            return  # Shared travel/investigation never authorizes a dip.
        # fountain.c dipfountain: Excalibur 1 time in 6 per dip at XL 5+, so keep dipping (up to 8) while it is safe
        for n in range(8):
            if agent.current_level().key() != target or agent.hostile_near(6) or (
                    jf_config.EARLY_WATER_DEMON_FIX_V1 and not self._safe_to_dip()):
                break
            r = self.dip_for_excalibur().condition(self._safe_to_dip).run(return_condition=True)
            agent.log(f'EXCAL_SEEK at {target}: dip {n + 1} {"tried" if r else "not possible"} -> '
                      f'{(agent.message or "")[:80]!r}')
            if not r or 'Excalibur' in (agent.message or '') or \
                    any(i.dmg_bonus is not None for i in flatten_items(agent.inventory.items)
                        if i.is_unambiguous() and i.object == O.from_name('long sword')):
                break

    def _doorstep_excal_next_target(self, require_path=True):
        """Return (level_key, is_oracle_explore) for SOKO_DOORSTEP_EXCAL_V1, or None if exhausted."""
        agent = self.agent
        cur = agent.current_level()
        entry_key = self.__dict__.get('_doorstep_excal_entry_key', cur.key())
        entry_d = int(entry_key[1]) if entry_key[0] == Level.DUNGEONS_OF_DOOM else int(agent.blstats.depth)
        exhausted = self.__dict__.setdefault('_doorstep_excal_exhausted', set())
        explore_t = self.__dict__.setdefault('_doorstep_excal_explore_t', {})
        dips_on = self.__dict__.setdefault('_doorstep_excal_dips', {})
        max_dist = int(jf_config.SOKO_DOORSTEP_EXCAL_MAX_DIST)

        def path_ok(k):
            return (not require_path) or k == cur.key() or agent.exploration.get_path_to_level(*k) is not None

        # 1. Reachable fountain right on the current main-dungeon level
        if (cur.dungeon_number == Level.DUNGEONS_OF_DOOM
                and cur.key() not in exhausted
                and dips_on.get(cur.key(), 0) < 18
                and (utils.isin(cur.objects, G.FOUNTAIN) & (agent.bfs() != -1)).any()):
            return cur.key(), False

        # 2. Nearest visited main-dungeon level within max_dist floors with a known fountain
        known = []
        for k, lv in agent.levels.items():
            if (k[0] == Level.DUNGEONS_OF_DOOM
                    and k not in exhausted
                    and dips_on.get(k, 0) < 18
                    and abs(int(k[1]) - entry_d) <= max_dist
                    and utils.isin(lv.objects, G.FOUNTAIN).any()
                    and path_ok(k)):
                known.append(k)
        if known:
            best_k = min(known, key=lambda k: (abs(int(k[1]) - int(agent.blstats.depth)), abs(int(k[1]) - entry_d)))
            return best_k, False

        # 3. Oracle level 4-fountain fallback (Sokoban entry is always Oracle + 1 in NetHack 3.6.7)
        if jf_config.SOKO_DOORSTEP_EXCAL_ORACLE:
            orc = self.oracle_level
            if orc is None and entry_d >= 6:
                cand_orc = (Level.DUNGEONS_OF_DOOM, entry_d - 1)
                if cand_orc in agent.levels:
                    orc = cand_orc
            _orc_cap = 600 if jf_config.EXCAL_DOORSTEP_FIX_V1 else 350
            if (orc is not None and orc in agent.levels
                    and orc not in exhausted
                    and dips_on.get(orc, 0) < 18
                    and explore_t.get(orc, 0) < _orc_cap
                    and path_ok(orc)):
                return orc, True
        return None

    def _try_start_doorstep_excal(self, level):
        agent = self.agent
        bl = agent.blstats
        min_xl = self._get_mines_prog().doorstep_min_xl() if self._mines_prog_active() else 7
        if (agent.character.alignment != Character.LAWFUL
                or bl.experience_level < min_xl
                or agent.character.prop.polymorph
                or getattr(agent, 'prayer_failed', False)
                or bl.hunger_state >= Hunger.WEAK
                or not self._excalibur_swords()):
            return False
        if jf_config.P35_WAVE_A_V1 and not self._safe_to_dip():
            if jf_config.NO_DIP_WITH_TOOL and self.dive.digging_tool() is not None and not jf_config.SOKO_DOORSTEP_EXCAL_V2 and not jf_config.EARLY_EXCAL_PICK_SAFE_V1 and not self._mines_prog_active():
                self._doorstep_excal_done = True
            return False
        self._doorstep_excal_entry_key = level.key()
        if self._doorstep_excal_next_target(require_path=True) is None:
            if self._doorstep_excal_next_target(require_path=False) is None:
                self._doorstep_excal_done = True
                return False
            if not (jf_config.SOKO_DOORSTEP_EXCAL_V3
                    and bl.hitpoints >= 0.7 * bl.max_hitpoints
                    and not agent.hostile_near(4)):
                return False
        self._doorstep_excal_active = True
        self._doorstep_excal_start_t = int(bl.time)
        self._doorstep_excal_unsafe_since = None
        self._doorstep_excal_nopath_since = None
        agent.log(f'EXCAL_DOORSTEP start on {level.key()} T={bl.time} XL={bl.experience_level}')
        return True

    def _doorstep_excal_active_now(self):
        if not self.__dict__.get('_doorstep_excal_active', False):
            return False
        agent = self.agent
        bl = agent.blstats
        now_t = int(bl.time)
        start_t = int(self.__dict__.get('_doorstep_excal_start_t', now_t))
        done_reason = None
        if not self._excalibur_swords():
            done_reason = 'got_or_no_sword'
        elif (agent.character.alignment != Character.LAWFUL
              or bl.experience_level < (self._get_mines_prog().doorstep_min_xl() if self._mines_prog_active() else 7)
              or getattr(agent, 'prayer_failed', False)
              or bl.hunger_state >= Hunger.WEAK):
            done_reason = 'status_abort'
        elif now_t - start_t >= int(jf_config.SOKO_DOORSTEP_EXCAL_BUDGET):
            done_reason = 'budget_expired'
        elif self._doorstep_excal_next_target(require_path=False) is None:
            done_reason = 'targets_exhausted'
        else:
            if self._doorstep_excal_next_target(require_path=True) is None:
                if self.__dict__.get('_doorstep_excal_nopath_since') is None:
                    self._doorstep_excal_nopath_since = now_t
                elif now_t - int(self._doorstep_excal_nopath_since) >= (140 if jf_config.SOKO_DOORSTEP_EXCAL_V3 else 80):
                    done_reason = 'nopath_cap'
            else:
                self._doorstep_excal_nopath_since = None
            if done_reason is None:
                if not self._safe_to_dip():
                    if self.__dict__.get('_doorstep_excal_unsafe_since') is None:
                        self._doorstep_excal_unsafe_since = now_t
                    elif now_t - int(self._doorstep_excal_unsafe_since) >= 240:
                        done_reason = 'unsafe_wait_cap'
                else:
                    self._doorstep_excal_unsafe_since = None
        if done_reason is not None:
            self._doorstep_excal_active = False
            self._doorstep_excal_done = True
            agent.log(f'EXCAL_DOORSTEP finish ({done_reason}) at T={now_t} plain_ls={bool(self._excalibur_swords())}')
            return False
        return True

    @utils.debug_log('doorstep_excal_seek')
    @Strategy.wrap
    def doorstep_excal_seek(self):
        """E3: Bounded Excalibur dip detour triggered ONLY at the Sokoban '<' doorstep."""
        agent = self.agent
        if (not jf_config.SOKO_DOORSTEP_EXCAL_V1
                or not self._doorstep_excal_active_now()
                or agent.character.prop.polymorph
                or agent.hostile_near(6)
                or not self._safe_to_dip()):
            yield False
        nxt = self._doorstep_excal_next_target(require_path=True)
        if nxt is None:
            if jf_config.SOKO_DOORSTEP_EXCAL_V3:
                nxt_nr = self._doorstep_excal_next_target(require_path=False)
                if nxt_nr is not None:
                    tgt_nr, _ = nxt_nr
                    yield True
                    saved_tr = agent._allow_walking_through_traps_turn
                    agent._allow_walking_through_traps_turn = agent._last_turn
                    agent.last_bfs_step = -1
                    p_tr = agent.exploration.get_path_to_level(*tgt_nr)
                    if p_tr:
                        agent.log(f'EXCAL_DOORSTEP taking trap-gated stair path to {tgt_nr}')
                        agent.exploration.follow_level_path_strategy(p_tr, agent.exploration.go_to_strategy).run()
                        return
                    agent._allow_walking_through_traps_turn = saved_tr
                    agent.last_bfs_step = -1
                    cur_nr = agent.current_level()
                    t0_nr = int(agent.blstats.time)
                    agent.log(f'EXCAL_DOORSTEP exploring {cur_nr.key()} to reach stairs to {tgt_nr} (<=50t)')
                    agent.exploration.explore1(None, trap_search_offset=1, kick_doors=True).repeat().until(
                        agent,
                        lambda: agent.current_level().key() != cur_nr.key()
                        or int(agent.blstats.time) - t0_nr >= 50
                        or agent.hostile_near(4)
                        or agent.blstats.hunger_state >= Hunger.WEAK
                        or agent.exploration.get_path_to_level(*tgt_nr) is not None,
                    ).run()
                    return
            yield False
        target, is_oracle = nxt
        cur = agent.current_level()
        path = [] if target == cur.key() else agent.exploration.get_path_to_level(*target)
        if path is None:
            yield False
        yield True
        exhausted = self.__dict__.setdefault('_doorstep_excal_exhausted', set())
        explore_t = self.__dict__.setdefault('_doorstep_excal_explore_t', {})
        dips_on = self.__dict__.setdefault('_doorstep_excal_dips', {})
        agent.log(f'EXCAL_DOORSTEP going to {target} (oracle={is_oracle}, exp_t={explore_t.get(target, 0)}, dips={dips_on.get(target, 0)})')
        if path:
            agent.exploration.follow_level_path_strategy(path, agent.exploration.go_to_strategy).run()
        if agent.current_level().key() != target:
            return
        have_fountain = lambda: (utils.isin(agent.current_level().objects, G.FOUNTAIN) & (agent.bfs() != -1)).any()
        if not have_fountain():
            t0 = int(agent.blstats.time)
            step_lim = (300 if jf_config.EXCAL_DOORSTEP_FIX_V1 else 200) if is_oracle else 100
            agent.log(f'EXCAL_DOORSTEP exploring {target} (oracle={is_oracle}) for reachable fountain (<={step_lim}t)')
            did = agent.exploration.explore1(None, trap_search_offset=1, kick_doors=True).repeat().until(
                agent,
                lambda: have_fountain()
                or int(agent.blstats.time) - t0 > step_lim
                or agent.hostile_near(4)
                or agent.current_level().key() != target
                or agent.blstats.hunger_state >= Hunger.WEAK,
            ).run()
            dt = max(1, int(agent.blstats.time) - t0)
            if jf_config.EXCAL_DOORSTEP_FIX_V1 and is_oracle and agent.hostile_near(4):
                dt = min(dt, 40)
            explore_t[target] = explore_t.get(target, 0) + dt
            _orc_exh = 600 if jf_config.EXCAL_DOORSTEP_FIX_V1 else 350
            if (not have_fountain()
                    and agent.current_level().key() == target
                    and not agent.hostile_near(4)
                    and (not did or explore_t[target] >= (_orc_exh if is_oracle else 120))):
                exhausted.add(target)
                agent.log(f'EXCAL_DOORSTEP exhausted {target} (no reachable fountain after {explore_t[target]}t, did={did})')
                return
        if not have_fountain():
            return
        try:
            for n in range(16):
                if (agent.current_level().key() != target
                        or agent.hostile_near(6)
                        or not self._excalibur_swords()
                        or not self._safe_to_dip()
                        or not have_fountain()):
                    break
                r = self.dip_for_excalibur().condition(self._safe_to_dip).run(return_condition=True)
                dips_on[target] = dips_on.get(target, 0) + (1 if r else 0)
                agent.log(f'EXCAL_DOORSTEP dip {n + 1} at {target}: {"ok" if r else "no"} -> {(agent.message or "")[:80]!r}')
                if not r or 'Excalibur' in (agent.message or '') or not self._excalibur_swords():
                    break
        finally:
            if (jf_config.SOKO_DOORSTEP_EXCAL_V2 or jf_config.EXCAL_DOORSTEP_FIX_V1) and self.__dict__.pop('_doorstep_excal_unwielded', False):
                try:
                    agent.inventory.items.update(force=True)
                    best_wep = agent.inventory.get_best_melee_weapon()
                    # Always re-wield Excalibur (blessed by Lady of the Lake) or non-cursed combat weapon at session end
                    if best_wep is not None and not best_wep.equipped and best_wep.status != Item.CURSED:
                        if ('Excalibur' in (best_wep.text or '')
                                or getattr(best_wep, 'dmg_bonus', None) is not None
                                or self.dive.digging_tool() is None
                                or getattr(best_wep, 'buc_seen', False)):
                            agent.inventory.wield(best_wep)
                except (AgentPanic, AssertionError):
                    pass
        if not self._excalibur_swords():
            self._doorstep_excal_active = False
            self._doorstep_excal_done = True
            agent.log(f'EXCAL_DOORSTEP acquired Excalibur at T={agent.blstats.time}!')
        else:
            _entry_k_ex = self.__dict__.get('_doorstep_excal_entry_key', agent.current_level().key())
            _entry_d_ex = int(_entry_k_ex[1]) if _entry_k_ex[0] == Level.DUNGEONS_OF_DOOM else int(agent.blstats.depth)
            _orc_k_ex = self.oracle_level or ((Level.DUNGEONS_OF_DOOM, _entry_d_ex - 1) if _entry_d_ex >= 6 else None)
            _orc_exh_lim = 600 if jf_config.EXCAL_DOORSTEP_FIX_V1 else 350
            _keep_orc_open = bool(
                jf_config.SOKO_DOORSTEP_EXCAL_V3
                and jf_config.SOKO_DOORSTEP_EXCAL_ORACLE
                and target == _orc_k_ex
                and explore_t.get(target, 0) < _orc_exh_lim
            )
            if (dips_on.get(target, 0) >= 18
                    or (agent.current_level().key() == target
                        and not utils.isin(agent.current_level().objects, G.FOUNTAIN).any()
                        and not is_oracle
                        and not _keep_orc_open)):
                exhausted.add(target)

    def can_sacrify(self, item):
        if not item.is_corpse() or item.comment == 'old':
            return False
        # picking up a cockatrice-family corpse bare-handed is instant stoning: two unseen-seed games died
        # taking their thrown daggers back from a chickatrice's pile ('Touching a chickatrice corpse is a
        # fatal mistake.'), the corpse selected to carry to an altar
        if self.agent.inventory.items.gloves is None and \
                item.monster_id + nh.GLYPH_MON_OFF in self.agent._petrifying_bodies_mons:
            return False

        mname = MON.permonst(item.monster_id + nh.GLYPH_MON_OFF).mname
        # sacrificing a former pet: "So this is how you repay loyalty?", the god gets angry (an unseen
        # Valkyrie offered her kitten, then again: an Angel of Tyr killed her at T2197). The old check here
        # compared role == [list] (never true) and missed the Valkyrie's kitten; any grown-up pet species
        # may be ours, so none of them is offered
        if mname in ('kitten', 'housecat', 'large cat', 'little dog', 'dog', 'large dog', 'pony', 'horse',
                     'warhorse'):
            return False

        if self.agent.character.alignment != Character.CHAOTIC:
            mapping = {
                Character.HUMAN: MON.M2_HUMAN | MON.M2_WERE,
                Character.DWARF: MON.M2_DWARF,
                Character.ELF: MON.M2_ELF,
                Character.GNOME: MON.M2_GNOME,
                Character.ORC: MON.M2_ORC,
            }
            f2 = MON.permonst(item.monster_id + nh.GLYPH_MON_OFF).mflags2
            if (f2 & mapping[self.agent.character.race]) > 0:
                return False

        return True

    @utils.debug_log('offer_corpses')
    @Strategy.wrap
    def offer_corpses(self):
        self.item_priority._take_sacrificial_corpses = False

        # (2026-10-10) RECOVER_SACRIFICE: after a failed prayer the god stays angry (pray.c gods_upset) and every later
        # prayer fails -- 27% of games had one, those games ran 9k turns shorter and held every starvation. A sacrifice
        # lowers u.ugangr ('seems mollified' at 0), so keep offering after the gift while the god is angry
        proactive_reset = False
        if jf_config.D13_PROACTIVE_ALTAR_RESET_V1:
            lpt = getattr(self.agent, 'last_prayer_turn', None)
            zt = getattr(self.agent, '_prayer_timeout_zero_turn', None)
            needs_timeout_reset = (lpt is not None and (zt is None or zt < lpt))
            if self.agent.prayer_failed or (
                self.milestone == Milestone.BE_ON_FIRST_LEVEL
                and (needs_timeout_reset or getattr(self.dive, '_dwarves_killed', 0) > 0)
            ):
                proactive_reset = True
        if self._got_artifact and not proactive_reset and not (
                (jf_config.RECOVER_SACRIFICE or jf_config.NO_RESCUE_DIVE_SOKO_V1 or jf_config.PF_RESCUE_AND_TAINT_SHIELD_V1 or jf_config.PF_PURE_RESCUE_V1)
                and self.agent.prayer_failed):
            yield False

        altars = [p for p, alignment in self.agent.current_level().altars.items()
                  if alignment == self.agent.character.alignment]

        if not altars:
            yield False

        dis = self.agent.bfs()
        altars = [(y, x) for y, x in altars if dis[y, x] != -1]

        if not altars:
            yield False

        self.item_priority._take_sacrificial_corpses = True

        if not any((self.can_sacrify(item) for item in flatten_items(self.agent.inventory.items))):
            yield False

        yield True

        y, x = min(altars, key=lambda p: dis[p])
        self.agent.go_to(y, x)
        with self.agent.panic_if_position_changes():
            while 1:
                for item in flatten_items(self.agent.inventory.items):
                    if self.can_sacrify(item):
                        with self.agent.atom_operation():
                            item = self.agent.inventory.move_to_inventory(item)
                            assert self.can_sacrify(item)
                            self.agent.step(A.Command.OFFER)
                            while ('There is ' in self.agent.message or 'There are ' in self.agent.message) and \
                                    ('sacrifice it?' in self.agent.message or 'sacrifice one?' in self.agent.message):
                                self.agent.type_text('n')
                            assert 'What do you want to sacrifice?' in self.agent.message, self.agent.message
                            self.agent.type_text(self.agent.inventory.items.get_letter(item))
                            if 'Nothing happens.' in self.agent.message:
                                self.agent.inventory.call_item(item, 'old')
                                return
                            if 'Use my gift wisely' in self.agent.message:
                                self._got_artifact = True
                                self.agent.inventory.get_items_below_me()
                                return
                            if 'So this is how you repay loyalty?' in self.agent.message:
                                raise AgentPanic('pet sacrified')
                            assert 'Your sacrifice is consumed in a flash of light' in self.agent.message or \
                                'Your sacrifice is consumed in a burst of flame' in self.agent.message or \
                                ('The blood covers the altar!' in self.agent.message and \
                                 'You have summoned ' in self.agent.message), \
                                self.agent.message
                            break
                else:
                    break

    @utils.debug_log('follow_guard')
    @Strategy.wrap
    def follow_guard(self):
        if not utils.isin(self.agent.glyphs, G.GUARD).any():
            yield False

        if any(item.category == nh.COIN_CLASS for item in flatten_items(self.agent.inventory.items)):
            yield True
            # if 'Please drop that gold and follow me.' in self.message:
            self.agent.stats_logger.log_event('drop_gold')
            self.item_priority._drop_gold_till_turn = self.agent.blstats.time + 100
            self.agent.inventory.arrange_items().run()
            return

        ys, xs = utils.isin(self.agent.glyphs, G.GUARD).nonzero()
        y, x = ys[0], xs[0]

        if utils.adjacent((y, x), (self.agent.blstats.y, self.agent.blstats.x)):
            yield False

        yield True

        self.agent.go_to(y, x, stop_one_before=True)

    def _safe_to_dip(self):
        # SAFE_DIPS (full HP + prayer ready, astra) changes the tour; off until tested on its own
        if jf_config.PRESOKO_MACRO_RL_V1 and self.agent.current_level().dungeon_number != Level.SOKOBAN:
            from .presoko_rl.controller import get_presoko_rl_controller
            ctrl = get_presoko_rl_controller(self.agent)
            if ctrl is not None:
                return ctrl.allow_excal_dip(self)
        bl = self.agent.blstats
        # NO_DIP_WITH_TOOL: a fountain dip curses the sword 1 time in 30, silently (fountain.c case 16), and a
        # welded weapon can't be swapped for the pick-axe: eg-glh-public seed 6 carried its pick from T6556, dipped
        # 8 times at XL 7, and dove at XL 8 with 'a cursed thoroughly rusty +1 long sword (weapon in hand)' --
        # digging_tool() None, a tool-less dive (0.206; base 0.466). A digger doesn't need Excalibur.
        if jf_config.NO_DIP_WITH_TOOL and self.dive.digging_tool() is not None and \
                os.environ.get("JF_DIP_UNWIELDED") != "1" and not jf_config.EXCAL_XL5_V1 and not jf_config.EXCAL_REWIELD_V1:
            _welded_ls_ok = (
                jf_config.EXCAL_DOORSTEP_FIX_V1
                and self.__dict__.get('_doorstep_excal_active', False)
                and self.agent.hands_welded()
                and self.agent.inventory.items.main_hand is not None
                and any(self.agent.inventory.items.main_hand is c for c in self._excalibur_swords())
                and bl.experience_level >= 7 and bl.hitpoints >= 0.75 * bl.max_hitpoints
                and bl.hunger_state < Hunger.WEAK
            )
            if _welded_ls_ok:
                pass
            elif jf_config.SOKO_DOORSTEP_EXCAL_V2 and self.__dict__.get('_doorstep_excal_active', False):
                if (bl.experience_level < 7 or bl.hitpoints < 0.75 * bl.max_hitpoints
                        or bl.hunger_state >= Hunger.WEAK or self.agent.hands_welded()):
                    return False
            elif jf_config.EXCAL_GUARANTEED_V2 or jf_config.EXCAL_GUARANTEED_V3 or jf_config.EARLY_EXCAL_PICK_SAFE_V1:
                _hn = getattr(self.agent, 'hostile_near', None)
                if (bl.experience_level < 7 or bl.hitpoints < 0.80 * bl.max_hitpoints
                        or bl.hunger_state >= Hunger.HUNGRY
                        or (callable(_hn) and _hn(6))
                        or self.agent.hands_welded()):
                    return False
            elif self._mines_prog_active():
                if not self._get_mines_prog().allow_excal_dip_with_tool():
                    return False
            else:
                return False
        # DEMON_NO_REDIP: not while a released water demon is about -- when it fled out of the vigil's reach the
        # bot walked back to the fountain and dipped twice more next to it, then fought it (DEMON_FIX replay of
        # jf16 s8: killed by the demon 480 turns after the release)
        if jf_config.EARLY_WATER_DEMON_FIX_V1 and callable(getattr(self.agent, 'current_level', None)):
            if self.agent.current_level().key() in getattr(self.dive, '_water_demon_levels', ()):
                return False
        if (jf_config.DEMON_NO_REDIP or jf_config.EARLY_MECH_FIXES_V1) and bl.time <= self.dive._demon_vigil_until:
            return False
        if jf_config.EARLY_MECH_FIXES_V1:
            prop_d = getattr(getattr(self.agent, 'character', None), 'prop', None)
            if not (prop_d is not None and getattr(prop_d, 'hallu', False)):
                mt_d = getattr(self.agent, 'monster_tracker', None)
                pm_d = getattr(mt_d, 'peaceful_monster_mask', None)
                get_vm = getattr(self.agent, 'get_visible_monsters', None)
                if callable(get_vm) and any(
                    getattr(m, 'mname', '') == 'water demon' and (pm_d is None or not pm_d[my, mx])
                    for _, my, mx, m, _ in get_vm()
                ):
                    return False
        if jf_config.EXCAL_XL5_V1 and not jf_config.SAFE_DIPS:
            if bl.experience_level >= 7:
                ok_dip = bl.hunger_state < Hunger.WEAK and bl.hitpoints >= 0.7 * bl.max_hitpoints
            else:
                ok_dip = (bl.experience_level >= 5 and bl.hunger_state < Hunger.HUNGRY and
                          bl.hitpoints >= 0.85 * bl.max_hitpoints and not self.agent.hostile_near(4))
        elif not jf_config.SAFE_DIPS:
            # a released water demon (1 dip in ~40) is deadlier to a starving or hurt character; dipping
            # can wait for a healthy moment (SAFE_DIPS' prayer-ready rule halved the Excaliburs)
            ok_dip = (bl.experience_level >= 7 and bl.hunger_state < Hunger.WEAK and
                      bl.hitpoints >= 0.7 * bl.max_hitpoints)
        else:
            ok_dip = (bl.experience_level >= 7 and bl.hitpoints >= 0.9 * bl.max_hitpoints and
                      self.agent.is_safe_to_pray(800))
        if ok_dip and jf_config.P33_NHSIM_SUPERVISOR_V1:
            from .combat.nhsim.supervisor import nhsim_safe_fountain_dip
            return nhsim_safe_fountain_dip(self.agent)
        if ok_dip and jf_config.P33_NHSIM_MACRO_SUPERVISOR_V1:
            from .combat.nhsim.macro_supervisor import nhsim_safe_fountain_dip_macro
            return nhsim_safe_fountain_dip_macro(self.agent)
        return ok_dip

    def exploration_strategy(self, search_prio_limit):
        """The tour's exploration (used by the dive phase too)."""
        return (
            Strategy(lambda: self.agent.exploration.explore1(
                search_prio_limit, trap_search_offset=1,
                kick_doors=self.agent.current_level().dungeon_number != Level.GNOMISH_MINES).strategy())
            .preempt(self.agent, [
                self.identify_items_on_altar().every(100),
                self.identify_items_on_altar().condition(
                    lambda: self.agent.current_level().objects[self.agent.blstats.y,
                                                               self.agent.blstats.x] in G.ALTAR),
                # hypothesis: fountain dips summon water demons (killed an XL9 elite game); dip only
                # at (near) full HP with a prayer in hand, as astra did (full HP, retreat ready)
                self.dip_for_excalibur().condition(self._safe_to_dip).every(10),
                self.read_unknown_scrolls().condition(lambda: jf_config.READ_SCROLLS or os.environ.get("JF_READ_SCROLLS") == "1").every(50),
                self.quaff_unknown_potions().condition(lambda: jf_config.QUAFF_TEST).every(50),
                self.wear_good_rings().condition(lambda: jf_config.WEAR_GOOD_RINGS or os.environ.get("JF_RINGS") == "1").every(100),
                self.wear_unknown_amulet().condition(lambda: jf_config.WEAR_UNKNOWN_AMULETS).every(50),
                self.unpunish().every(20),
                self.climb_out_of_mines().condition(lambda: os.environ.get("JF_SOKO_FIND") == "1"
                                                  and not self._strategic_progression_owns()),
                self.wear_soko_prize().condition(lambda: os.environ.get("JF_SOKO_ROUTE") == "1").every(10),
                self.dive.wand_danger().condition(lambda: os.environ.get("JF_WAND_DANGER") == "1"),
            ])
        )

    def _grind_level(self):
        """jf_config.GRIND_LEVELS {min XL: Dlvl}: the grind's main-dungeon level at this XL (None: the flag is off).

        Random monsters are capped at difficulty (depth + XL) / 2 (makemon.c). On Dlvl 1 that cap is 3 at XL 5-6,
        so XL 5 -> 7 takes ~9,000 turns there (base: ~3,500 + ~5,500) at ~12 hunger prayers per grind, and the
        prayers' rnz(350) failures end 13 of 45 gc-lf1 games in a rescue. Keeping the cap at 4 instead (Dlvl 3 at
        XL 5-6, Dlvl 2 at XL 7) doubles XP per spawn at XL 5-6 (monst.c model: 3.8-4.9 -> 8.3-10.8), so fewer
        turns and prayers, while killer bees, soldier ants and Uruk-hai (difficulty 5-6) stay out: the old
        Dlvl-3 grind at XL 7 (cap 5) lost 4.9-7.8% of games per 1000 turns. Dwarves (difficulty 4) spawn from
        XL 5 there, and the pet kills them for their pick-axes as it does on Dlvl 1 from XL 7."""
        table = jf_config.GRIND_LEVELS
        if not table:
            return None
        table = {int(k): int(v) for k, v in table.items()}
        xl = self.agent.blstats.experience_level
        keys = [k for k in table if k <= xl]
        lv = table[max(keys)] if keys else 1
        # (2026-10-10) GRIND_STAGNANT: no XL gain for that many turns -> one level deeper (at most Dlvl 3). hunt3 s1091x
        # sat at XL 4 on Dlvl 1 for 14,000 turns (13,440 of them searching), praying every ~909 turns while Fainting,
        # until a prayer failed
        if jf_config.GRIND_STAGNANT and (xl < 5 or (jf_config.GRIND_STAGNANT_ALL_XL_V1 and xl < 8)):
            t = self.agent.blstats.time
            last = self.__dict__.get('_grind_xl')
            if last is None or last[0] != xl:
                self._grind_xl = (xl, t)
            elif t - last[1] >= jf_config.GRIND_STAGNANT:
                max_stag_d = 4 if (jf_config.GRIND_STAGNANT_ALL_XL_V1 and xl >= 7) else 3
                lv = min(max_stag_d, lv + 1 + (t - last[1] - jf_config.GRIND_STAGNANT) // jf_config.GRIND_STAGNANT)
                lv = max(lv, table[max(keys)] if keys else 1)
                old_floor = getattr(self, '_grind_floor', 1)
                self._grind_floor = max(old_floor, lv)
                if self._grind_floor > old_floor:
                    self.agent.log(f'GRIND escalation: xl={xl} gap={t - last[1]} '
                                   f'limit={jf_config.GRIND_STAGNANT} floor={self._grind_floor}')
            # sticky: an XL gain doesn't send the grind back up to the slow level (hunt4: back to Dlvl 1 at XL 4)
            if xl < 5:   # from XL 5 the table's levels apply (Dlvl 3 at XL 7 tested worse)
                lv = max(lv, getattr(self, '_grind_floor', 1))
        if jf_config.EARLY_WATER_DEMON_FIX_V1:
            wd_lvls = getattr(self.dive, '_water_demon_levels', ())
            if wd_lvls and (Level.DUNGEONS_OF_DOOM, lv) in wd_lvls:
                prefs = (2, 1, 3) if xl >= 5 else (1, 2, 3)
                for cand_d in prefs:
                    if (Level.DUNGEONS_OF_DOOM, cand_d) not in wd_lvls:
                        lv = cand_d
                        break
        return lv

    _MB_TOOLS = ('blindfold', 'towel')

    def soko_boulders(self):
        """(ours) JF_SOKO_GUARD: boulder squares on this Sokoban level, remembered under monsters (a monster drawn
        on a boulder's square hides it: fight2 killed a sewer rat standing there, stepped in and pushed the
        boulder into a hole, s10013). A square showing a monster or 'I' keeps what we knew; else what we see."""
        agent = self.agent
        key = agent.current_level().key()
        b = utils.isin(agent.glyphs, G.BOULDER)
        hidden = agent.monster_tracker.monster_mask | utils.isin(agent.glyphs, G.INVISIBLE_MON)
        hidden[agent.blstats.y, agent.blstats.x] = True
        memo = self.__dict__.setdefault('_soko_known_b', {})
        known = memo.get(key)
        known = b.copy() if known is None else np.where(hidden, known, b)
        known[agent.blstats.y, agent.blstats.x] = False   # we stand here, so no boulder
        memo[key] = known
        return known

    # ---- BotHack's Sokoban solver (krajj7/BotHack src/bothack/sokoban.clj soko-move, GPL-2), ported ----
    _BH_PLUG = re.compile(r'The boulder triggers and plugs|You no longer feel the boulder|The boulder fills a pit|'
                          r'The boulder falls into and plugs a hole|You hear the boulder fall')

    def _bh_tag(self):
        lv = self.agent.current_level()
        tags = self.__dict__.setdefault('_bh_tags', {})
        if tags.get(lv.key()) is not None:
            return tags[lv.key()]
        from .bothack_soko_data import DATA
        lines = [bytes(r).decode(errors='replace').replace('\0', ' ').replace('`', '8')
                 for r in self.agent.last_observation['tty_chars']]
        tag = next((t for y, line, t in DATA['recog'] if lines[y].startswith(line)), None)
        if tag is None and lv.key()[0] == Level.SOKOBAN:
            # Resumed games have no original recognition cache and may already
            # have moved the boulders used by BotHack's initial-screen pattern.
            from .soko_maps import exact_wall_layout, BOTHACK_LAYOUT_TAGS
            name = exact_wall_layout(utils.isin(lv.objects, G.WALL), int(lv.key()[1]))
            if name is not None:
                tag = BOTHACK_LAYOUT_TAGS[name]
        if tag is not None:
            tags[lv.key()] = tag
        reports = self.__dict__.setdefault('_bh_recognition_reported', {})
        if lv.key() not in reports or reports[lv.key()] != tag:
            reports[lv.key()] = tag
            self.agent.log(f'SOKO BOTHACK level {lv.key()} recognised as {tag}')
        return tag

    def _soko_official_match(self, lv):
        """(ours) SOKO_OFFICIAL_FLOOR: the official map placed on this level, cached: (name, floor mask or None, score,
        official hole squares (y, x) or None). A failed match is retried every 50 turns (little seen yet)."""
        cache = self.__dict__.setdefault('_soko_official', {})
        hit = cache.get(lv.key())
        t = self.agent.blstats.time
        if hit is None or (hit[1] is None and t - hit[4] >= 50):
            from .soko_maps import official_floor
            name, off, score = official_floor(lv.walkable, utils.isin(lv.objects, G.WALL))
            hit = cache[lv.key()] = (name, off, score, official_floor.holes if off is not None else None, t,
                                     official_floor.places if off is not None else frozenset(),
                                     official_floor.region if off is not None else None)
        return hit[:4]

    def _soko_prize_below(self, lv):
        """Bags / amulets on the top level's prize closet square we stand on (sokoban.des $place[0])."""
        if lv.key() != (Level.SOKOBAN, 1) or self.agent.blstats.time - getattr(self, '_prize_pick_failed', -999) < 50:
            return []
        hit = self.__dict__.get('_soko_official', {}).get(lv.key())
        if not hit or (self.agent.blstats.y, self.agent.blstats.x) not in hit[5]:
            return []
        return [i for i in (self.agent.inventory.items_below_me or []) if i.text and
                (' bag' in i.text or 'amulet' in i.text) and i.shop_status != Item.UNPAID]

    def _soko_prize_floor_sweep(self, lv):
        """After all 3 prize closets were walked without a verified prize receipt, sweep
        visible reachable 4:1 floor amulets/bags (a zoo monster can loot and drop the prize
        outside the closet, e.g. 973294215, 973292707). Bounded and public-observation only."""
        agent = self.agent
        bl = agent.blstats
        if (lv.key() != (Level.SOKOBAN, 1)
                or self._soko_over_budget()
                or bl.hitpoints * 10 < bl.max_hitpoints * 6
                or bl.hunger_state >= Hunger.WEAK):
            return False
        start = self.__dict__.setdefault('_soko_sweep_start', int(bl.time))
        done = self.__dict__.setdefault('_soko_sweep_done', set())
        prize_done = self.__dict__.setdefault('_soko_sweep_prize_done', set())
        tries = self.__dict__.setdefault('_soko_sweep_tries', {})
        cd_map = self.__dict__.setdefault('_soko_sweep_cd', {})
        _ps_v9 = bool(jf_config.SOKO_PRIZE_SWEEP_V9 or jf_config.SOKO_DROP_ELIM_V9)
        _pa_v1 = bool(jf_config.SOKO_41_PRIZE_ACCESS_V1)
        sweep_tcap = 2400 if _ps_v9 else (600 if jf_config.SOKO_41_PRIZE_AND_RESCUE_V1 else 400)
        sweep_dcap = 32 if _ps_v9 else (16 if jf_config.SOKO_41_PRIZE_AND_RESCUE_V1 else 8)
        pile_cap_hit = (int(bl.time) - start > sweep_tcap or len(done) >= sweep_dcap)
        if not _pa_v1 and pile_cap_hit:
            return False
        if _pa_v1 and len(prize_done) >= 16:
            return False

        def _is_prize_glyph(g):
            g = int(g)
            if not nh.glyph_is_object(g):
                return False
            try:
                ps = O.possibilities_from_glyph(g)
            except Exception:
                return False
            return bool(ps) and any(isinstance(o, O.Amulet) or o.name == 'bag of holding' for o in ps)

        def _has_remembered_prize_item(yy, xx):
            if not jf_config.SOKO_41_PRIZE_AND_RESCUE_V1:
                return False
            try:
                cell = lv.items[yy, xx]
            except Exception:
                return False
            if not cell:
                return False
            for it in cell:
                if it.shop_status == Item.UNPAID or not it.text:
                    continue
                if it.is_unambiguous() and it.object.name not in ('bag of holding', 'amulet of reflection'):
                    continue
                if (' bag' in it.text or 'amulet' in it.text
                        or (it.objs and any(isinstance(o, O.Amulet) or o.name == 'bag of holding' for o in it.objs))):
                    return True
            return False

        bfs = agent.bfs()
        H, W = bfs.shape
        cands = []
        blocked_cands = []
        for y in range(H):
            for x in range(W):
                g_live = int(agent.glyphs[y, x])
                live_prize = _is_prize_glyph(g_live)
                rem_prize = _has_remembered_prize_item(y, x)
                if _pa_v1:
                    if live_prize or rem_prize:
                        if (y, x, g_live) in prize_done:
                            continue
                    else:
                        if pile_cap_hit or (y, x) in done:
                            continue
                else:
                    if (y, x) in done:
                        continue
                if (live_prize
                        or _is_prize_glyph(lv.objects[y, x])
                        or rem_prize):
                    if bfs[y, x] >= 0:
                        cands.append((int(bfs[y, x]), y, x))
                    elif lv.walkable[y, x]:
                        blocked_cands.append((y, x))
        is_pile_sweep = False
        if not cands and _ps_v9 and not blocked_cands and (not _pa_v1 or not pile_cap_hit):
            # A zoo monster that looted the prize and died on a pile can bury the amulet/bag under
            # another item glyph; inspect any reachable unvisited object pile on 4:1.
            pile_done = self.__dict__.setdefault('_soko_sweep_pile_done', set())
            lv_items = getattr(lv, 'items', None)
            for y in range(H):
                for x in range(W):
                    if (y, x) in done or (y, x) in pile_done or bfs[y, x] < 0:
                        continue
                    g_here = int(agent.glyphs[y, x])
                    has_cell_items = False
                    if lv_items is not None:
                        try:
                            has_cell_items = bool(lv_items[y, x])
                        except Exception:
                            has_cell_items = False
                    if ((nh.glyph_is_object(g_here) and g_here not in G.BOULDER)
                            or has_cell_items):
                        cands.append((int(bfs[y, x]) + 50, y, x))
            if cands:
                is_pile_sweep = True
        if not cands:
            if blocked_cands:
                bwait = self.__dict__.setdefault('_soko_sweep_bwait', 0)
                if bwait < (120 if _ps_v9 else 60):
                    self._soko_sweep_bwait = bwait + 1
                    if bwait == 0:
                        agent.log(f'SOKO_PRIZE_SWEEP corridor temporarily blocked for {blocked_cands[:3]}: waiting')
                    agent.search()
                    return True
            return False
        self._soko_sweep_bwait = 0
        if _ps_v9:
            now_t = int(bl.time)
            ready = [c for c in cands if cd_map.get((c[1], c[2]), -1) <= now_t]
            if ready:
                cands = sorted(ready)
            else:
                cands.sort(key=lambda c: (cd_map.get((c[1], c[2]), 0), c[0]))
        else:
            cands.sort()
        here = (int(bl.y), int(bl.x))
        for dist, ty, tx in cands:
            if (ty, tx) == here:
                g_before = int(agent.glyphs[here])
                pickup_failed = False
                try:
                    agent.inventory.get_items_below_me()
                    pitems = [i for i in (agent.inventory.items_below_me or []) if i.text and
                              (' bag' in i.text or 'amulet' in i.text) and i.shop_status != Item.UNPAID]
                    if pitems:
                        _inv_its_p = getattr(agent.inventory, 'items', None)
                        if jf_config.SOKO_DROP_ELIM_V11 and _inv_its_p is not None and (
                                (callable(getattr(_inv_its_p, 'free_slots', None)) and _inv_its_p.free_slots() < 1)
                                or int(getattr(agent.blstats, 'carrying_capacity', 0)) >= 2):
                            # Make room for the Sokoban prize (drop 1 non-essential item if full/strained)
                            drop_cand = next((
                                it for it in _inv_its_p
                                if not it.equipped and it.shop_status != Item.UNPAID
                                and it.can_be_dropped_from_inventory()
                                and not (it.is_unambiguous() and it.object.name in (
                                    'Excalibur', 'bag of holding', 'amulet of reflection', 'pick-axe', 'dwarvish mattock', 'earth'))
                                and it.category in (nh.WEAPON_CLASS, nh.ARMOR_CLASS, nh.FOOD_CLASS, nh.GEM_CLASS, nh.ROCK_CLASS)
                            ), None)
                            if drop_cand is not None:
                                agent.log(f'SOKO_PRIZE_SWEEP dropping {drop_cand.text!r} to make room for prize at {here}')
                                try:
                                    agent.inventory.drop(drop_cand)
                                    agent.inventory.items.update(force=True)
                                except (AgentPanic, AssertionError):
                                    pass
                        agent.log(f'SOKO_PRIZE_SWEEP picking up {[i.text for i in pitems]} at {here}')
                        agent.inventory.pickup(pitems)
                except (AgentPanic, AssertionError) as e:
                    pickup_failed = True
                    agent.log(f'SOKO_PRIZE_SWEEP pickup failed at {here}: {e}')
                still_prize = _is_prize_glyph(int(agent.glyphs[here]))
                if not (jf_config.SOKO_DROP_ELIM_V11 and pickup_failed and still_prize and tries.get(here, 0) < 3):
                    done.add(here)
                    if _pa_v1 and not is_pile_sweep:
                        prize_done.add((here[0], here[1], g_before))
                        if still_prize:
                            prize_done.add((here[0], here[1], int(agent.glyphs[here])))
                    if _ps_v9:
                        self.__dict__.setdefault('_soko_sweep_pile_done', set()).add(here)
                else:
                    tries[here] = tries.get(here, 0) + 1
                return True
        dist, ty, tx = cands[0]
        tries[(ty, tx)] = tries.get((ty, tx), 0) + 1
        if jf_config.SOKO_DROP_ELIM_V11 and not is_pile_sweep and tries[(ty, tx)] in (15, 40, 80) and getattr(agent, 'character', None) is not None:
            if self._soko_clear_path_blocker((ty, tx)):
                return True
        if _ps_v9:
            if tries[(ty, tx)] >= 125:
                if not (jf_config.SOKO_DROP_ELIM_V11 and not is_pile_sweep and _is_prize_glyph(int(agent.glyphs[ty, tx]))):
                    done.add((ty, tx))
                    if _pa_v1 and not is_pile_sweep:
                        prize_done.add((ty, tx, int(agent.glyphs[ty, tx])))
                    self.__dict__.setdefault('_soko_sweep_pile_done', set()).add((ty, tx))
                else:
                    cd_map[(ty, tx)] = int(bl.time) + 40
                    tries[(ty, tx)] = 0
                return True
            if tries[(ty, tx)] % 25 == 0:
                cd_map[(ty, tx)] = int(bl.time) + 30
                agent.log(f'SOKO_PRIZE_SWEEP deferring temporarily blocked {(ty, tx)} (tries={tries[(ty, tx)]})')
                agent.search()
                return True
        elif tries[(ty, tx)] > 25:
            done.add((ty, tx))
            if _pa_v1 and not is_pile_sweep:
                prize_done.add((ty, tx, int(agent.glyphs[ty, tx])))
            return True
        if tries[(ty, tx)] == 1:
            agent.log(f'SOKO_PRIZE_SWEEP walking to {(ty, tx)} (dist={dist})')
        try:
            agent.go_to(ty, tx)
        except (AgentPanic, AssertionError):
            agent.search()
        return True

    def _soko_door_to_stairs(self, lv):
        """A solved Sokoban level whose up stairs we can't reach: ((door y, x), stand square) of a closed door we can
        stand orthogonally next to, nearest first; None otherwise (top level: no up stairs)."""
        agent = self.agent
        if lv.key() == (Level.SOKOBAN, 1):
            return None
        ups = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP).nonzero())]
        dis = agent.bfs()
        if not ups or any(dis[q] != -1 for q in ups):
            return None
        H, W = dis.shape
        best = None
        for dy, dx in zip(*utils.isin(lv.objects, G.DOOR_CLOSED).nonzero()):
            for sy, sx in ((dy - 1, dx), (dy + 1, dx), (dy, dx - 1), (dy, dx + 1)):
                if 0 <= sy < H and 0 <= sx < W and dis[sy, sx] >= 0 and (best is None or dis[sy, sx] < best[0]):
                    best = (int(dis[sy, sx]), ((int(dy), int(dx)), (int(sy), int(sx))))
        if best is not None and getattr(self, '_door_logged', None) != (lv.key(), best[1][0]):
            self._door_logged = (lv.key(), best[1][0])
            agent.log(f'SOKO solved, up stairs {ups} cut off: kicking the door at {best[1][0]}')
        return best[1] if best else None

    def _soko_learn_scare(self, lv):
        """SOKO_SCARE: standing on a top-level prize closet square, a scroll there is the des file's cursed scare
        monster -- remember its label (power.is_known_scare reads inventory.scare_labels)."""
        if lv.key() != (Level.SOKOBAN, 1) or not jf_config.SOKO_OFFICIAL_FLOOR:
            return
        hit = self.__dict__.get('_soko_official', {}).get(lv.key())
        agent = self.agent
        if not hit or (agent.blstats.y, agent.blstats.x) not in hit[5]:
            return
        texts = [agent.message or ''] + [i.text for i in (agent.inventory.items_below_me or [])]
        for m in re.finditer(r'scrolls? labeled ([A-Z0-9 ]+?)(?:[.,]|$| \(| named| called)', ' | '.join(texts)):
            label = m.group(1).strip()
            if label and label not in agent.inventory.scare_labels:
                agent.inventory.scare_labels.add(label)
                agent.log(f'SOKO scare monster is labeled {label!r} (the scroll on the prize square, sokoban.des)')

    _SOKO_FILLABLE = frozenset({SS.S_hole, SS.S_pit, SS.S_spiked_pit, SS.S_trap_door})

    def _soko_clear_phantoms(self, lv):
        """(bug fix 2026-09-29) The puzzle's holes are the official ones (sokoban.des; no random traps in Sokoban): a
        remembered trap anywhere else is not a hole to fill. dev27rec s19126: a 'trap door' the fall memory wrote on
        the square BEFORE a fall made a finished soko3-1 look one hole short (dropped). But such a trap can be real
        (probe of seed 10313: a HOLE at soko3-1's door square, under a corpse; the bot fell through it twice), so the
        map is left alone -- walking keeps avoiding it -- and only the puzzle logic ignores it. Returns the official
        hole squares (None when the map isn't placed)."""
        oholes = self._soko_official_match(lv)[3]
        if oholes is None:
            return None
        traps = set((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.TRAPS).nonzero()))
        extra = (traps | set(getattr(lv, 'soko_holes', ()))) - oholes
        if len(extra) > 2:
            # more than a stray trap or two: rather a misplaced official map -- trust what we saw
            if getattr(self, '_phantom_refused', None) != (lv.key(), len(extra)):
                self._phantom_refused = (lv.key(), len(extra))
                self.agent.log(f'SOKO {len(extra)} traps off the official holes: map placement distrusted')
            return None
        # (2026-09-30) an extra REAL hole/pit is a hole to fill too: s10313's hole on soko3-1's door square is the only
        # way to the up stairs (dev35: solved level, 7666 turns stuck). The fall memory no longer invents traps in
        # Sokoban, so a hole/pit glyph off the official list is real; other trap kinds stay ignored.
        # only in the puzzle area or on its rim (the door-square hole): a hole inside the stair room can't take a boulder
        # and is walked around (dev37 s? (26,8) of soko3-1 made the board 'deadlocked' and it was dropped)
        region = self.__dict__.get('_soko_official', {}).get(lv.key(), (None,) * 7)[6]
        near_region = lambda q: region is not None and region[max(0, q[0] - 1):q[0] + 2, max(0, q[1] - 1):q[1] + 2].any()
        fillable = {q for q in extra if lv.objects[q] in self._SOKO_FILLABLE and near_region(q)}
        if (jf_config.SOKO_ZOO_HOLE_AND_LEO_V1 and jf_config.SOKO_41_HOLE_RESCUE_V1
                and lv.key() == (Level.SOKOBAN, 1) and fillable):
            official_open = any(lv.objects[q] in G.TRAPS for q in oholes) or bool(set(getattr(lv, 'soko_holes', ())) & oholes)
            if not official_open:
                cut_holes = {q for q in fillable if q[1] in (49, 50) and 4 <= q[0] <= 19}
                if cut_holes:
                    fillable -= cut_holes
                    if getattr(self, '_zoo_cut_handoff_logged', None) != (lv.key(), frozenset(cut_holes)):
                        self._zoo_cut_handoff_logged = (lv.key(), frozenset(cut_holes))
                        self.agent.log(f'SOKO_ZOO_HOLE_AND_LEO handing solved 4:1 unofficial cut hole(s) '
                                       f'{sorted(cut_holes)} to SOKO_41_HOLE_RESCUE_V1')
                if (jf_config.SOKO_STEP_BUDGET_AND_STALL_V1 and fillable
                        and lv.key() == self.agent.current_level().key()
                        and self._soko_bt_min_boulders() == 0):
                    ignored = sorted(fillable)
                    fillable = set()
                    if getattr(self, '_soko41_nonblock_holes_logged', None) != tuple(ignored):
                        self._soko41_nonblock_holes_logged = tuple(ignored)
                        self.agent.log(f'SOKO solved 4:1: ignoring non-blocking unofficial hole(s) {ignored} '
                                       f'(prize closet reachable with 0 boulders)')
        logged = self.__dict__.setdefault('_extra_traps_logged', {})
        if extra and logged.get(lv.key()) != extra:
            logged[lv.key()] = frozenset(extra)
            self.agent.log(f'SOKO traps off the official holes: {sorted(extra)}, to fill: {sorted(fillable)}')
        return frozenset(oholes | fillable)

    def _soko_puzzle_open(self, lv):
        """True while a puzzle hole is still open: a trap glyph or a remembered hole on an official hole square (any
        trap at all when the official map isn't placed)."""
        agent = self.agent
        if jf_config.SOKO_TERRAIN_HOLES and lv.key() == agent.current_level().key() and \
                agent.blstats.time - getattr(lv, '_terrain_holes_t', -999) >= 50:
            # (2026-09-30, David: tie the bot to what the UI shows) NetHack's own trap memory (#terrain, no game time)
            # decides which holes are open. The endgame solver refreshed it, but outside it a filled hole stayed 'open'
            # (vision audit a59: (4,48) on the top level, 2400-3300 turns in 3 games -- the prize never walked to)
            agent._soko_terrain_refresh(lv)
        oholes = self._soko_clear_phantoms(lv) if jf_config.SOKO_OFFICIAL_FLOOR else None
        traps = utils.isin(lv.objects, G.TRAPS)
        if oholes is None:
            return bool(traps.any())
        is_open = any(traps[q] for q in oholes) or bool(set(getattr(lv, 'soko_holes', ())) & oholes)
        if is_open and jf_config.SOKO_HOLE_CHECK:
            # (2026-09-30) the boulder invariant says no hole can be left (every filled hole took a boulder): the rest of
            # the memory is stale -- the level is solved. A mimic counted as a boulder only raises the estimate.
            bmap = self.soko_boulders() if os.environ.get("JF_SOKO_GUARD") == "1" else \
                utils.isin(self.agent.glyphs, G.BOULDER)
            left = {q for q in oholes if traps[q]} | (set(getattr(lv, 'soko_holes', ())) & oholes)
            only_official = left <= self._soko_official_match(lv)[3]   # an extra (dug) hole took no boulder
            live_or_fresh = False
            if jf_config.SOKO_STALL_FEYE_FIX_V1:
                live_trap = any(int(agent.glyphs[q]) in G.TRAPS for q in oholes)
                same_turn_terrain = (
                    jf_config.SOKO_TERRAIN_HOLES
                    and lv.key() == agent.current_level().key()
                    and getattr(lv, '_terrain_holes_t', -999) == agent.blstats.time
                    and bool(set(getattr(lv, 'soko_holes', ())) & oholes)
                )
                live_or_fresh = live_trap or same_turn_terrain
            if only_official and not live_or_fresh and self._soko_expected_holes(lv, int(bmap.sum())) == 0:
                if getattr(self, '_zero_holes_logged', None) != lv.key():
                    self._zero_holes_logged = lv.key()
                    self.agent.log(f'SOKO boulder count says 0 holes left: remembered holes are stale, level solved')
                return False
        return is_open

    # (2026-09-30) slow monsters safe to melee for a Sokoban plan (passive acid/stun/fire; the Valkyrie resists cold):
    # never a floating eye or gelatinous cube (paralysis), a gas spore (explodes), an ochre jelly (engulfs), the Oracle
    _SOKO_MELEE_OK = frozenset({'acid blob', 'yellow mold', 'green mold', 'red mold', 'brown mold', 'blue jelly',
                                'spotted jelly', 'lichen'})
    _SOKO_RANGED_BLOCKERS = frozenset({'floating eye', 'gas spore', 'brown pudding', 'black pudding',
                                       'ochre jelly', 'gelatinous cube'})

    def _soko_clear_path_blocker(self, target):
        """Ranged-only clearance of a non-melee sessile/slow corridor blocker (floating eye, gas spore,
        pudding, ochre jelly, gelatinous cube) while `target` is unreachable. Never melees."""
        if not jf_config.SOKO_STALL_FEYE_FIX_V1:
            return False
        agent = self.agent
        bl = agent.blstats
        if agent.character.prop.blind or agent.character.prop.hallu or agent.character.prop.polymorph:
            return False
        lv = agent.current_level()
        H, W = agent.glyphs.shape
        y0, x0 = int(bl.y), int(bl.x)
        cands = [
            (max(abs(y - target[0]), abs(x - target[1])), max(abs(y - y0), abs(x - x0)), int(y), int(x), m.mname)
            for (_, y, x, m, _) in agent.get_visible_monsters()
            if m.mname in self._SOKO_RANGED_BLOCKERS
            and not agent.monster_tracker.peaceful_monster_mask[y, x]
        ]
        if not cands:
            return False
        cands.sort()
        ammo = agent.inventory.get_best_ranged_set()[1] or agent._feye_junk()
        ray = self._soko_pinned_ray()
        if ammo is None and ray is None:
            return False
        mt = agent.monster_tracker
        pets = utils.isin(agent.glyphs, G.PETS)

        def line_clear(sy0, sx0, ty, tx, max_steps=None):
            dy, dx = ty - sy0, tx - sx0
            dist = max(abs(dy), abs(dx))
            if dist == 0 or not (dy == 0 or dx == 0 or abs(dy) == abs(dx)):
                return False, 0, 0
            uy, ux = (1 if dy > 0 else -1 if dy < 0 else 0), (1 if dx > 0 else -1 if dx < 0 else 0)
            limit = dist if max_steps is None else max(dist, max_steps)
            for k in range(1, limit):
                yy, xx = sy0 + uy * k, sx0 + ux * k
                if not (0 <= yy < H and 0 <= xx < W):
                    return False, uy, ux
                if k < dist:
                    if not (lv.walkable[yy, xx] or int(agent.glyphs[yy, xx]) in G.BOULDER
                            or int(lv.objects[yy, xx]) in G.TRAPS):
                        return False, uy, ux
                if mt.peaceful_monster_mask[yy, xx] or pets[yy, xx]:
                    return False, uy, ux
            return True, uy, ux

        dis = None
        from .combat import fight_heur
        for _, dist, my, mx, name in cands:
            if name == 'gas spore' and fight_heur.spore_blast_hits_friend(agent, my, mx):
                continue
            min_dist = 2 if name == 'gas spore' else 1
            ray_ok = (ray is not None
                      and not (ray.object.name == 'cold' and name == 'gelatinous cube')
                      and not (ray.object.name == 'lightning' and name == 'black pudding'))
            if min_dist <= dist <= 7:
                ok, uy, ux = line_clear(y0, x0, my, mx)
                if ok and ammo is not None and dist <= 6:
                    agent.log(f'SOKO_STALL_FEYE firing {ammo.text!r} at path blocker {name} {(my, mx)} '
                              f'to reach {target}')
                    agent.fire(ammo, agent.calc_direction(y0, x0, y0 + uy, x0 + ux))
                    return True
                if ok and ray_ok and self._ray_safe(uy, ux):
                    ok_ray, _, _ = line_clear(y0, x0, my, mx, max_steps=8)
                    if ok_ray:
                        agent.log(f'SOKO_STALL_FEYE zapping {ray.text!r} at path blocker {name} {(my, mx)} '
                                  f'to reach {target}')
                        try:
                            agent.zap(ray, agent.calc_direction(y0, x0, y0 + uy, x0 + ux))
                        except (AgentPanic, AssertionError) as e:
                            agent.log(f'SOKO_STALL_FEYE zap failed: {e}')
                            agent.search()
                        return True
            if dis is None:
                dis = agent.bfs()
            spots = []
            for qy in range(max(0, my - 6), min(H, my + 7)):
                for qx in range(max(0, mx - 6), min(W, mx + 7)):
                    dstep = int(dis[qy, qx])
                    if dstep <= 0 or dstep > 8:
                        continue
                    qdist = max(abs(my - qy), abs(mx - qx))
                    if not (min_dist <= qdist <= 6):
                        continue
                    if not (my == qy or mx == qx or abs(my - qy) == abs(mx - qx)):
                        continue
                    ok_q, _, _ = line_clear(qy, qx, my, mx)
                    if ok_q:
                        spots.append((dstep, qdist, qy, qx))
            if spots:
                spots.sort()
                _, _, qy, qx = spots[0]
                try:
                    agent.go_to(qy, qx)
                except (AgentPanic, AssertionError):
                    agent.search()
                return True
        return False

    def _soko_clear_blocker(self, target, known=None, allow_pudding=False):
        """A melee-safe slow monster keeps us from the plan's next square `target`: walk next to it and force-fight it
        (at >= 60% HP; else wait a turn). `known`: its name from the sessile memory when it sits out of sight (behind a
        boulder: dev36 s? green mold, the glyph there wasn't a monster). True: acted."""
        agent = self.agent
        bl = agent.blstats
        if known is not None:
            my, mx, name = target[0], target[1], known
        else:
            ok_names = self._SOKO_MELEE_OK
            if (allow_pudding and jf_config.SOKO_STEP_BUDGET_AND_STALL_V1
                    and not agent.character.prop.polymorph
                    and bl.hitpoints >= max(50, int(0.65 * bl.max_hitpoints))):
                adj_hostiles = sum(
                    1 for (_, yy, xx, _, _) in agent.get_visible_monsters()
                    if max(abs(int(yy) - int(bl.y)), abs(int(xx) - int(bl.x))) <= 1
                    and not agent.monster_tracker.peaceful_monster_mask[yy, xx]
                )
                if adj_hostiles <= 2:
                    ok_names = ok_names | {'brown pudding'}
            mons = [(max(abs(y - target[0]), abs(x - target[1])), y, x, m.mname)
                    for (_, y, x, m, _) in agent.get_visible_monsters() if m.mname in ok_names]
            if not mons:
                return False
            _, my, mx, name = min(mons)
        if bl.hitpoints < 0.6 * bl.max_hitpoints or \
                (name in ('brown mold', 'blue jelly') and agent.character.role != Character.VALKYRIE):
            agent.search()   # heal first (brown mold / blue jelly: cold, safe only for the cold-resistant Valkyrie)
            return True
        if max(abs(my - bl.y), abs(mx - bl.x)) == 1:
            if getattr(self, '_blocker_logged', None) != (my, mx):
                self._blocker_logged = (my, mx)
                agent.log(f'SOKO plan blocked by a {name} at {(my, mx)}: fighting it')
            with agent.atom_operation():
                agent.step(A.Command.FIGHT)
                agent.direction(agent.calc_direction(bl.y, bl.x, my, mx))
            return True
        dis = agent.bfs()
        near = sorted((int(dis[qy, qx]), qy, qx) for qy in (my - 1, my, my + 1) for qx in (mx - 1, mx, mx + 1)
                      if (qy, qx) != (my, mx) and 0 <= qy < dis.shape[0] and 0 <= qx < dis.shape[1] and dis[qy, qx] >= 0)
        ddy, ddx = int(my) - int(bl.y), int(mx) - int(bl.x)
        if jf_config.SOKO_THROW_BLOCKER and (not near or near[0][0] > 8) and (ddy == 0 or ddx == 0 or
                                                                             abs(ddy) == abs(ddx)) and \
                max(abs(ddy), abs(ddx)) <= 6 and not agent.character.prop.polymorph:
            # (2026-09-30) SOKO_THROW_BLOCKER: the blocker sits behind a boulder with no square next to it reachable
            # (dbg107 s10324: a mimic on soko1, 1500 turns of refused pushes, level dropped). zap.c bhit(): only a heavy
            # iron ball stops at a boulder -- a thrown dagger/dart/rock flies over it
            ammo = agent.inventory.get_best_ranged_set()[1] or agent._feye_junk()
            if ammo is not None:
                sy, sx = int(np.sign(int(ddy))), int(np.sign(int(ddx)))
                agent.log(f'SOKO throwing {ammo.text!r} over the boulder at the {name} on {(my, mx)}')
                agent.fire(ammo, agent.calc_direction(bl.y, bl.x, bl.y + sy, bl.x + sx))
                return True
        if not near:
            return False
        try:
            agent.go_to(near[0][1], near[0][2])
        except (AgentPanic, AssertionError):
            agent.search()
        return True

    def _soko_expected_holes(self, lv, n_boulders):
        """Sokoban invariant (David): every filled hole consumes exactly one boulder, so holes left = official holes -
        official boulders + boulders now + boulders destroyed. None when the official map isn't placed or the counts
        don't fit (a scroll of earth, boulders not all seen yet)."""
        from .soko_maps import BOULDERS, HOLES
        hit = self._soko_official_match(lv)
        if hit[1] is None or hit[0] not in BOULDERS or getattr(lv, 'soko_earth', False):
            return None
        region = self.__dict__.get('_soko_official', {}).get(lv.key(), (None,) * 7)[6]
        if region is None:
            region = hit[1]
        if not ((lv.objects != -1) | ~region).all():
            return None     # puzzle area not all seen yet: boulders may be uncounted (would fake 'solved' at arrival)
        exp = len(HOLES[hit[0]]) - BOULDERS[hit[0]] + n_boulders + getattr(lv, 'soko_broken', 0)
        return exp if 0 <= exp <= len(HOLES[hit[0]]) else None

    def _soko_check_stale_holes(self, lv, holes0):
        """(2026-09-30) SOKO_HOLE_CHECK: more remembered holes than the boulder count allows means some are stale (dev33
        s10308: soko4-2 had 2 boulders left = 0 holes, the memory still held (7,33); the plan pushed a boulder over the
        filled hole into the dead-end column under '<' and sealed the stairs). Walk next to each hole not seen from
        close by in the last 300 turns -- the view refreshes it (SOKO_HOLE_MEMORY forgets filled ones). False: walking;
        None: nothing to check (or all checked: trust the memory)."""
        agent = self.agent
        bmap = self.soko_boulders() if os.environ.get("JF_SOKO_GUARD") == "1" else utils.isin(agent.glyphs, G.BOULDER)
        exp = self._soko_expected_holes(lv, int(bmap.sum()))
        ohs = self._soko_official_match(lv)[3] or frozenset()
        holes0 = frozenset(holes0) & ohs          # an extra (dug) hole took no boulder: official ones only
        if exp is None or len(holes0) <= exp:
            return None
        t = agent.blstats.time
        y0, x0 = agent.blstats.y, agent.blstats.x
        # looked at once per board state (boulder and hole counts): being next to a hole BEFORE it was filled says
        # nothing (the replay of s10308 had stood by (7,33) while filling the column)
        state = (int(bmap.sum()), len(holes0))
        seen = lv.__dict__.setdefault('soko_hole_seen', set())
        for h in holes0:
            if max(abs(h[0] - y0), abs(h[1] - x0)) <= 1:
                seen.add((h, state))
        todo = [h for h in holes0 if (h, state) not in seen]
        if not todo:
            return None
        dis = agent.bfs()
        H, W = dis.shape
        near = sorted((int(dis[q]), q, h) for h in todo for q in
                      ((h[0] + a, h[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)
                      if 0 <= q[0] < H and 0 <= q[1] < W and dis[q] >= 0)
        if not near:
            seen.update((h, state) for h in todo)   # none reachable: trust the memory for this state
            return None
        _, q, h = near[0]
        if getattr(self, '_stale_logged', None) != (lv.key(), h):
            self._stale_logged = (lv.key(), h)
            agent.log(f'SOKO {len(holes0)} holes remembered but the boulders allow {exp}: going to look at {h}')
        try:
            agent.go_to(*q)
        except (AgentPanic, AssertionError):
            seen.add((h, state))      # can't get there: don't insist
        return False

    def _soko_earth_work(self, allow_start=False):
        """Return to arbitration while an earth obligation owns this solver.

        Admission only follows existing search failure. A fixed all-BUC proof,
        known owned scroll and unchanged public safety gates remain mandatory.
        """
        from .soko_earth_preparation import (EarthRepair, pending_here,
            observe_public_board, certify_geometry, board_digest)
        owner=getattr(self,'_earth_repair',None)
        if pending_here(self.agent):
            try:result=owner.advance()
            except (ValueError,AgentPanic,AssertionError) as error:
                result=dict(status='needs_reconciliation',reason=str(error),phase=owner.job['phase'] if owner.job else None)
            self.agent.log('SOKO EARTH service '+json.dumps(result,sort_keys=True))
            return True
        if not allow_start or not jf_config.SOKO_EARTH_REPAIR:return False
        agent=self.agent
        if not any(i.category==nh.SCROLL_CLASS and i.is_unambiguous() and i.object.name=='earth'
                   and i.shop_status==Item.NOT_SHOP and i.count>0 for i in agent.inventory.items):return False
        try:
            lv=agent.current_level();agent._soko_terrain_refresh(lv,push_boundary=True)
            observed,offset=observe_public_board(agent)
        except (ValueError,AgentPanic,AssertionError):return False
        key=(lv.key(),board_digest(observed))
        proofs=self.__dict__.setdefault('_earth_proofs',{})
        if key not in proofs:proofs[key]=certify_geometry(observed)
        cert=proofs[key]
        if cert['status']!='certified_hypothetical_repair':return False
        if owner is None:owner=self._earth_repair=EarthRepair(agent)
        result=owner.prepare(observed,offset,cert)
        if result['status']!='prepared':
            agent.log('SOKO EARTH admission '+json.dumps(result,sort_keys=True))
            return False
        try:result=owner.advance()
        except (ValueError,AgentPanic,AssertionError) as error:
            result=dict(status='needs_reconciliation',reason=str(error),phase=owner.job['phase'] if owner.job else None)
        agent.log('SOKO EARTH service '+json.dumps(result,sort_keys=True))
        return True

    def _soko_resource_owner(self):
        preparation = getattr(self, '_resource_preparation', None)
        if preparation is None and (jf_config.SOKO_CORNER_AMMO or jf_config.SOKO_OBSERVED_AMMO or jf_config.SOKO_AMMO_HOARD_V2):
            if jf_config.SOKO_OBSERVED_AMMO or jf_config.SOKO_AMMO_HOARD_V2:
                from .soko_observed_ammo import ObservedAmmoPreparation
                preparation = ObservedAmmoPreparation(self)
            else:
                from .soko_resource_preparation import ResourcePreparation
                preparation = ResourcePreparation(self)
            self._resource_preparation = preparation
        return preparation

    def _soko_prepare_recovery_ammo(self, stance, front, waited):
        if not (jf_config.SOKO_OBSERVED_AMMO or jf_config.SOKO_AMMO_HOARD_V2):
            return False
        preparation = self._soko_resource_owner()
        # Recovery has no aggregate throw cap. Twelve is this existing counted
        # pickup batch size, not a new per-game/solver ammunition limit.
        proposal = preparation.propose(stance, front, waited, 12)
        if proposal is None:
            return False
        if not preparation.start(proposal):
            return False
        preparation.job['throw_budget_scope'] = 'one recovery supply batch; no aggregate recovery throw cap'
        preparation.advance()
        return True

    def _soko_endgame_push(self, exit_to=None):
        """(ours) JF_SOKO_ENDGAME: the boulder count fell off BotHack's table (one below its last entry in all 14
        prayP1/C2 drops: a monster's wand of digging destroyed one, or the remembered boulder map dropped a phantom)
        while holes remain. Exact search instead of a drop: BFS over orthogonal pushes (never walking onto an open
        hole or pit, never pushing onto stairs), goal = one hole filled. Executes the first push of the shortest
        sequence. False: acted; True: preparation suspended, return to arbitration; None: no sequence within the limits (the caller drops the level)."""
        from collections import deque
        agent = self.agent
        lv = agent.current_level()
        H, W = lv.walkable.shape
        if self._soko_earth_work():
            return True
        if jf_config.SOKO_CROSS_FLOOR_AMMO_V1 and getattr(self, '_soko_xfloor_ammo', None) is not None:
            return True
        preparation = self._soko_resource_owner()
        if exit_to is None and preparation is not None and preparation.advance():
            # Propagate suspension through the BotHack caller to arbitration.
            return bool(preparation.job and preparation.job.get('suspended_reason'))
        if jf_config.SOKO_NETHACK_MEMORY:
            # Refresh before consuming a cached plan, also on exit routes. The
            # next solver entry reconciles a previous push without overwriting
            # its native receipt before squeeze/fill bookkeeping consumes it.
            agent._soko_terrain_refresh(lv, push_boundary=True)
        holes0 = frozenset((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.TRAPS).nonzero()))
        holes0 = holes0 | frozenset(getattr(lv, 'soko_holes', ()))   # SOKO_HOLE_MEMORY: holes hidden under items
        if jf_config.SOKO_OFFICIAL_FLOOR:
            oholes = self._soko_clear_phantoms(lv)
            if oholes is not None:
                holes0 = holes0 & oholes
        if exit_to is None and jf_config.SOKO_HOLE_CHECK:
            r = self._soko_check_stale_holes(lv, holes0)
            if r is not None:
                return r
        # (ours) JF_SOKO_EXIT: exit_to = the down stairs -- the goal becomes 'a walk to them opens up' (w4s: 38/216
        # games stuck > 2000 turns in 'return to main dungeon' on a Sokoban level, sealed in by their own boulders)
        if not holes0 and exit_to is None:
            return None
        bmap = self.soko_boulders() if os.environ.get("JF_SOKO_GUARD") == "1" else utils.isin(agent.glyphs, G.BOULDER)
        B0 = frozenset((int(y), int(x)) for y, x in zip(*bmap.nonzero()))
        # Use the same board key as soko_recover.solve/observation. A remembered
        # hole under a boulder is stale (hack.c:235-239 removes both on filling).
        # Otherwise a successful plan never matches the executor's cache lookup,
        # and the strategy can re-solve forever without issuing a game action.
        overlap = holes0 & B0
        if overlap:
            holes0 -= B0
            if getattr(self, '_recover_overlap_logged', None) != (lv.key(), overlap):
                self._recover_overlap_logged = (lv.key(), overlap)
                agent.log(f'SOKO RECOVER canonical board: ignoring covered hole memory {sorted(overlap)}')
        if not holes0 and exit_to is None:
            return None
        stairs = set((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP | G.STAIR_DOWN).nonzero()))
        fail_key = (lv.key(), B0, holes0, (int(agent.blstats.y), int(agent.blstats.x)))
        # (bug fix 2026-09-29) follow a found plan push by push instead of re-searching before every push (a 25-push plan
        # re-ran a multi-second search 25 times: the disc8 game crawled for minutes of wall clock per few turns)
        plan = self.__dict__.setdefault('_endgame_plan', {}).get((lv.key(), exit_to is not None))
        cached = plan.get((B0, holes0)) if plan else None
        if cached is not None:
            (py, px), (dy, dx) = cached
            try:
                if (agent.blstats.y, agent.blstats.x) != (py, px):
                    if jf_config.SOKO_NETHACK_MEMORY:
                        # NetHack's own pathing ('_' travel: findtravelpath/test_move -- never through a Sokoban
                        # boulder, round known traps): it decides what is reachable, not our BFS
                        try:
                            if agent.soko_travel(py, px):
                                self.__dict__.get('_endgame_unreach', {}).pop((lv.key(), (py, px), B0, holes0), None)
                                return False
                        except (AgentPanic, AssertionError):
                            pass
                    unreachable = (agent.blstats.y, agent.blstats.x) != (py, px) if jf_config.SOKO_NETHACK_MEMORY \
                        else agent.bfs()[py, px] == -1
                    if unreachable and jf_config.SOKO_NETHACK_MEMORY and jf_config.SOKO_TRAVEL_WALK and \
                            agent.bfs()[py, px] != -1:
                        # (2026-09-30) '_' travel stops as soon as a hostile comes into view (hack.c lookaround), so
                        # next to the zoo it rarely arrives -- not 'unreachable': walk our own path instead (probe of
                        # dev56 s10314: plain floor with a floor path, written off after 300 turns, level dropped)
                        try:
                            agent.go_to(py, px)
                        except (AgentPanic, AssertionError):
                            pass
                        if (agent.blstats.y, agent.blstats.x) == (py, px):
                            self.__dict__.get('_endgame_unreach', {}).pop((lv.key(), (py, px), B0, holes0), None)
                            return False
                        unreachable = True
                    if unreachable:
                        if os.environ.get('JF_SOKO_STANCE_DEBUG') == '1':
                            # Read-only public evidence; never call BFS/far-look
                            # speculatively while recording a failed route.
                            y0, y1 = max(0, py - 1), min(H, py + 2)
                            x0, x1 = max(0, px - 1), min(W, px + 2)
                            evidence = dict(level=tuple(map(int, lv.key())),
                                            target=(int(py), int(px)),
                                            player=(int(agent.blstats.y), int(agent.blstats.x)),
                                            origin=(y0, x0),
                                            glyphs=agent.glyphs[y0:y1, x0:x1].tolist(),
                                            objects=lv.objects[y0:y1, x0:x1].tolist(),
                                            walkable=lv.walkable[y0:y1, x0:x1].tolist(),
                                            blocked=sorted(tuple(map(int, q)) for q in getattr(lv, 'soko_blocks', ())),
                                            message=agent.message)
                            stamp = json.dumps(evidence, sort_keys=True)
                            if getattr(self, '_stance_debug_last', None) != stamp:
                                self._stance_debug_last = stamp
                                agent.log('SOKO STANCE public ' + stamp)
                        if self._soko_clear_blocker((py, px)):
                            return False
                        u = self.__dict__.setdefault('_endgame_unreach', {})
                        first = u.setdefault((lv.key(), (py, px), B0, holes0), agent.blstats.time)
                        if jf_config.SOKO_STALL_FEYE_FIX_V1 and agent.blstats.time - first >= 80:
                            if self._soko_clear_path_blocker((py, px)):
                                return False
                        if jf_config.SOKO_STEP_BUDGET_AND_STALL_V1 and agent.blstats.time - first >= 40:
                            if self._soko_clear_blocker((py, px), allow_pudding=True):
                                return False
                        if (MON.is_monster(agent.glyphs[py, px]) or (py, px) in getattr(lv, 'sessile', {})) and (
                                not jf_config.SOKO_STEP_BUDGET_AND_STALL_V1 or agent.blstats.time - first < 300):
                            # (2026-09-30) a monster stands ON the stand square (replay of s10284: an eye/blob drifted
                            # onto (14,34); 50 'unreachable' turns later the square was blocked and the level dropped):
                            # wait for it to move -- not a reason to re-plan (bounded at 300t under stall fix)
                            agent.search()
                            return False
                        # (2026-09-30) the plan's stand square is unreachable for us (the solver thought otherwise):
                        # dev37 s10295 tried to walk to (13,29) for 7000 turns. After 50 turns re-plan with it blocked.
                        if agent.blstats.time - first >= 300:
                            # (2026-09-30) usually a monster in the way: wait 300 turns, then plan afresh; block the
                            # square only when a fresh plan runs into it again (dev40-42: blocked after 50 turns, the
                            # board went 'dead' and soko levels were dropped)
                            plan.pop((B0, holes0), None)
                            del u[(lv.key(), (py, px), B0, holes0)]
                            again = self.__dict__.setdefault('_endgame_unreach_again', set())
                            if (lv.key(), (py, px), B0, holes0) in again:
                                lv.__dict__.setdefault('soko_blocks', set()).add((py, px))
                                if jf_config.SOKO_STALL_FEYE_FIX_V1:
                                    lv.__dict__.setdefault('soko_unreach_blocks', set()).add((py, px))
                                agent.log(f'SOKO plan square {(py, px)} unreachable again: re-planning without it')
                            else:
                                again.add((lv.key(), (py, px), B0, holes0))
                                self.__dict__.get('_recover_fail', set()).clear()
                                agent.log(f'SOKO plan square {(py, px)} unreachable for 300 turns: planning afresh')
                            return False
                        agent.search()
                        return False
                    agent.go_to(py, px)
                    return False
                t0 = agent.blstats.time
                had_boulder = (0 <= py + dy < H and 0 <= px + dx < W
                               and bool(utils.isin(agent.glyphs[py + dy:py + dy + 1, px + dx:px + dx + 1], G.BOULDER).any()))
                shared_push = None
                if jf_config.SOKO_SHARED_PUSH_MEMORY:
                    from .soko_push_memory import capture
                    shared_push = capture(agent, (py, px), (dy, dx))
                try:
                    with agent.atom_operation():
                        agent.direction(agent.calc_direction(py, px, py + dy, px + dx))
                finally:
                    squeezed = self._soko_back_out_squeeze((py, px), (py + dy, px + dx))
                    if shared_push is not None and not squeezed:
                        from .soko_push_memory import confirm
                        confirm(self, shared_push)
                self._soko_last_push_t = agent.blstats.time
                boulder_stayed = (had_boulder and 0 <= py + dy < H and 0 <= px + dx < W
                                  and bool(utils.isin(agent.glyphs[py + dy:py + dy + 1, px + dx:px + dx + 1], G.BOULDER).any()))
                stayed_cnt = self.__dict__.setdefault('_endgame_stayed_cnt', {})
                if (jf_config.SOKO_STEP_BUDGET_AND_STALL_V1 and boulder_stayed
                        and (agent.blstats.y, agent.blstats.x) == (py, px)
                        and not agent.in_pit() and not agent.in_web()):
                    stayed_cnt[fail_key] = stayed_cnt.get(fail_key, 0) + 1
                else:
                    stayed_cnt.pop(fail_key, None)
                # (bug fix 2026-09-29) a refused push ('You try to move the boulder, but in vain.') takes no turn: the
                # cached plan replayed it ~90k times (dev5/dev1/boh2 seed games at 18 steps per turn). Also handle
                # persistent 1-turn monster-blocked pushes (>=5x on same push) where time advances by 1 but the boulder
                # does not move (s975200174: 2,460 turns pushing into pinned 'I').
                if (squeezed or agent.blstats.time == t0 or stayed_cnt.get(fail_key, 0) >= 5) and (agent.blstats.y, agent.blstats.x) == (py, px):
                    beyond = (py + 2 * dy, px + 2 * dx)
                    gb = agent.glyphs[beyond] if 0 <= beyond[0] < H and 0 <= beyond[1] < W else None
                    ses = getattr(lv, 'sessile', {}).get(beyond)
                    known = ses[2] if ses and len(ses) > 2 and ses[2] in self._SOKO_MELEE_OK else None
                    if (gb is not None and MON.is_monster(gb) and MON.permonst(gb).mname in self._SOKO_MELEE_OK) or known:
                        # (2026-09-30) a mold / blob beyond the boulder (dev35/36: a green mold, 30 refusals, soko3-2
                        # dropped): go next to it and fight it -- molds never move. Out of sight behind the boulder, the
                        # sessile memory names it.
                        if self._soko_clear_blocker(beyond, known=known):
                            return False
                        # can't stand next to it: throw over the boulder (zap.c bhit: thrown objects pass boulders;
                        # a mold has a few HP) -- dev37 s? green mold at soko3-2's (10,34), refused 30x, level dropped
                        agent.inventory.items.update(force=True)
                        ammo = agent.inventory.get_best_ranged_set()[1] or agent._feye_junk()
                        if ammo is not None and not agent.character.prop.polymorph:
                            if getattr(self, '_blocker_throw_logged', None) != beyond:
                                self._blocker_throw_logged = beyond
                                agent.log(f'SOKO throwing {ammo.text!r} over the boulder at the {known or "monster"} '
                                          f'at {beyond}')
                            try:
                                agent.fire(ammo, agent.calc_direction(py, px, py + dy, px + dx))
                            except (AgentPanic, AssertionError):
                                agent.inventory.items.update(force=True)
                            return False
                    # (2026-09-30) SOKO_THROW_BLOCKER, any monster: it stayed behind the boulder 100+ turns and 10+
                    # refusals (it isn't moving off) -- throw over the boulder at it (dbg107 s10315: unseen, 1500 turns
                    # of refusals on soko4, top level dropped; s10324 a mimic). Peacefuls are rare in Sokoban.
                    n_ref = self.__dict__.get('_endgame_refused', {}).get(fail_key, 0)
                    t_ref = self.__dict__.get('_endgame_refused_t', {}).get(fail_key, agent.blstats.time)
                    # (any refused push that lasts: a hidden mimic gives no 'monster behind' message -- dev118 s10324)
                    if jf_config.SOKO_THROW_BLOCKER and n_ref >= 10 and agent.blstats.time - t_ref >= 100 and \
                            not agent.character.prop.polymorph and not agent.hostile_near(1):
                        # a pick-axe / wand of striking breaks the boulder (dig-break, Luck -1) -- the solver path never
                        # tried it (dbg116 s10281: a mimic behind the top level's boulder, a pick carried, level dropped)
                        if os.environ.get("JF_SOKO_DIGBREAK") == "1":
                            r = self._soko_dig_break(px, py + 1, px + dx, py + dy + 1, 'endgame')
                            if r is not None:
                                plan.pop((B0, holes0), None)
                                return False
                        agent.inventory.items.update(force=True)
                        # an attack ray passes over the boulder (zap.c buzz) -- cold first (a Valkyrie resists its bounce),
                        # fire/lightning only with HP for a bounce (dbg123 s10287: a tengu behind it, a wand of fire unused)
                        prefs = ['cold', 'magic missile'] + \
                            (['fire', 'lightning'] if agent.blstats.hitpoints >= 60 else [])
                        wands = [i for i in agent.inventory.items if i.is_wand() and i.is_unambiguous() and
                                 i.object.name in prefs and not agent.inventory.is_known_empty(i)]
                        zc = self.__dict__.setdefault('_soko_blocker_zaps', {})
                        if wands and zc.get(fail_key, 0) < 6:
                            w = min(wands, key=lambda i: prefs.index(i.object.name))
                            zc[fail_key] = zc.get(fail_key, 0) + 1
                            agent.log(f'SOKO_THROW_BLOCKER zapping {w.text!r} over the boulder at the monster at {beyond} '
                                      f'({zc[fail_key]})')
                            try:
                                agent.zap(w, agent.calc_direction(py, px, py + dy, px + dx))
                            except (AgentPanic, AssertionError):
                                agent.inventory.items.update(force=True)
                            if 'Nothing happens' in (agent.message or '') or 'You wrest' in (agent.message or ''):
                                agent.inventory.mark_empty(w)
                            return False
                        ammo = agent.inventory.get_best_ranged_set()[1] or agent._feye_junk()
                        if ammo is None and jf_config.SOKO_DROP_CLEANUP_V1:
                            ammo = next((i for i in agent.inventory.items if not i.equipped and i.objs and
                                         i.shop_status != Item.UNPAID and i.category == nh.GEM_CLASS and
                                         not any(o.name in ('luckstone', 'loadstone', 'touchstone') for o in i.objs) and
                                         i.unit_weight(with_content=False) <= 15), None)
                            if ammo is None and agent.blstats.time - t_ref >= 250:
                                ammo = next((i for i in agent.inventory.items if not i.equipped and i.objs and
                                             i.shop_status != Item.UNPAID and i.category == nh.FOOD_CLASS and
                                             i.is_unambiguous() and i.object.name == 'egg'), None)
                        if ammo is None and jf_config.SOKO_SOLVE_RECOVERY_V2 and os.environ.get("JF_SOKO_JUNK") == "1":
                            # Parity with _soko_bothack_step (dothrow.c): throw spare candles, extra unicorn horn,
                            # light unenchanted armor, or mundane tools over the boulder before dropping endgame.
                            ammo = self._soko_junk_throw_item()
                        if ammo is not None:
                            agent.log(f'SOKO_THROW_BLOCKER throwing {ammo.text!r} over the boulder at the monster at '
                                      f'{beyond} ({n_ref} refusals)')
                            try:
                                agent.fire(ammo, agent.calc_direction(py, px, py + dy, px + dx))
                            except (AgentPanic, AssertionError):
                                agent.inventory.items.update(force=True)
                            n = self.__dict__.setdefault('_endgame_refused', {})
                            n[fail_key] = n_ref + 1
                            return False
                        if jf_config.SOKO_SOLVE_RECOVERY_V2 and os.environ.get("JF_SOKO_KILL2") == "1" and \
                                agent.can_engrave() and not agent.character.prop.blind:
                            from .castle_power import _untested_wands
                            tested = self.__dict__.setdefault('_bh_etested', set())
                            cand = [w for w in _untested_wands(agent) if w.glyphs[0] not in tested]
                            if cand:
                                w = cand[0]
                                tested.add(w.glyphs[0])
                                im = agent.inventory.item_manager
                                try:
                                    with agent.atom_operation():
                                        types = agent.inventory._engrave_single_wand(w)
                                    if types is not None:
                                        im._glyph_to_possible_wand_types[w.glyphs[0]] = types
                                        im._already_engraved_glyphs.add(w.glyphs[0])
                                        im.possible_objects_from_glyph(w.glyphs[0])
                                    agent.inventory.items.update(force=True)
                                    agent.log(f'SOKO_THROW_BLOCKER engrave-tested {w.text!r}: '
                                              f'{None if types is None else [o.name for o in types]}')
                                except (AgentPanic, AssertionError) as e:
                                    agent.log(f'SOKO_THROW_BLOCKER engrave test of {w.text!r} failed: {e}')
                                return False
                        if exit_to is None and self._soko_prepare_recovery_ammo(
                                (py, px), (py + dy, px + dx), agent.blstats.time - t_ref):
                            # Keep the board-bound cached plan. The same owner
                            # returns here before any new solver stage executes.
                            return False
                    # (bug fix 2026-09-29) search on EVERY refusal: it takes a turn, so a monster behind the boulder can
                    # move off (dev26rec s10xxx: a gnome behind the push, 5 instant refusals, soko1-2 dropped with 4
                    # holes left). After 30, plan again with that square blocked (2026-09-30), not give the level up.
                    by2, bx2 = beyond
                    if jf_config.SOKO_MIMIC_FIGHT and 0 <= by2 < agent.glyphs.shape[0] and 0 <= bx2 < agent.glyphs.shape[1] and \
                            ((nh.glyph_is_object(int(agent.glyphs[by2, bx2])) and agent.glyphs[by2, bx2] not in G.BOULDER) or
                             agent.glyphs[by2, bx2] in G.INVISIBLE_MON):
                        # ('I' too: after the first blow the mimic's square shows NetHack's remembered-unseen marker)
                        # (2026-09-30) a boulder is always pushed onto items (hack.c moverock), so a refused push onto an
                        # 'item' is a mimic posing as one (probe of dev66 s10308: small mimic ap_type=object on the
                        # square; blocked 30x, re-planned in a loop, soko3-2 dropped -- solvable in 107 pushes)
                        mt = self.__dict__.setdefault('_mimic_fight', {})
                        t0 = mt.setdefault((lv.key(), beyond), agent.blstats.time)
                        if agent.blstats.time - t0 < 60:
                            if agent.blstats.time == t0:
                                agent.log(f'SOKO push onto the item/I at {beyond} refused: a mimic or hidden monster -- fighting it')
                            if self._soko_clear_blocker(beyond, known='mimic'):
                                return False
                    n = self.__dict__.setdefault('_endgame_refused', {})
                    n[fail_key] = n.get(fail_key, 0) + 1
                    first = self.__dict__.setdefault('_endgame_refused_t', {}).setdefault(fail_key, agent.blstats.time)
                    agent.search()
                    # (2026-09-30) patience in game turns, as BotHack's step (300): dev35 s? counted 30 refusals in 15
                    # turns while an ogre king fought us from behind the boulder, and the level was dropped
                    if n[fail_key] >= 30 and agent.blstats.time - first >= 300:
                        blocks = lv.__dict__.setdefault('soko_blocks', set())
                        if ((beyond in blocks or jf_config.SOKO_RESCUE_AND_COMBAT_V3) and exit_to is None
                                and jf_config.SOKO_DROP_CLEANUP_V1 and jf_config.SOKO_PINNED_RESCUE_V3):
                            eg_thrown = self.__dict__.setdefault('_eg_thrown', {})
                            eg_tk = (lv.key(), (px + dx, py + dy + 1))
                            rescued = self._soko_pinned_rescue_v3(
                                eg_tk, px, py + 1, px + dx, py + dy + 1, 'endgame',
                                agent.blstats.time, first, 40, eg_thrown, preparation,
                            )
                            if rescued is not None:
                                if jf_config.SOKO_DROP_KILLER_V4:
                                    n[fail_key] = 30
                                    self.__dict__.setdefault('_endgame_refused_t', {})[fail_key] = agent.blstats.time - 300
                                elif jf_config.SOKO_CROSS_FLOOR_AMMO_V1:
                                    n[fail_key] = 24
                                    self.__dict__.setdefault('_endgame_refused_t', {})[fail_key] = agent.blstats.time - 290
                                else:
                                    n[fail_key] = 10
                                    if jf_config.SOKO_ZOO_HOLE_AND_LEO_V1:
                                        self.__dict__.setdefault('_endgame_refused_t', {})[fail_key] = agent.blstats.time - 150
                                return rescued
                        plan.pop((B0, holes0), None)
                        if beyond in blocks:
                            self.__dict__.setdefault('_endgame_giveup', set()).add(fail_key)
                        blocks.add(beyond)
                        # (2026-09-30) start the count afresh: kept, a re-plan through the same push was refused at once
                        # and blocked again -- 80 s of solver search per game turn (dev58a: a 20->60 s search loop)
                        n.pop(fail_key, None)
                        self._endgame_refused_t.pop(fail_key, None)
                        agent.log(f'SOKO endgame push {(py, px)}+{(dy, dx)} refused 30x: plan dropped, {beyond} blocked')
            except (AgentPanic, AssertionError):
                agent.search()
            return False
        if exit_to is not None and fail_key in self.__dict__.setdefault('_exit_fail', set()):
            return None     # searched this exact position already: nothing opens (don't re-run a 30k-state BFS)
        if fail_key in self.__dict__.setdefault('_endgame_giveup', set()):
            return None     # a push here was refused 30 times (a pinned monster): leave it to the level logic
        floor = lv.walkable.copy()
        if jf_config.SOKO_BFS_FLOOR:
            # (2026-09-30) the floor go_to actually walks: the BFS mask (forbidden / trap / refused squares out), plus
            # squares only a monster occupies (it moves; the blockers below keep the never-melee ones as walls)
            agent.bfs()
            bw = getattr(agent, '_bfs_walkable', None)
            if bw is not None and bw.shape == floor.shape:
                floor = (bw | (lv.walkable & utils.isin(agent.glyphs, G.MONS))).copy()
        for (y, x) in B0 | holes0:
            floor[y, x] = True          # boulder squares and holes are floor under them
        excl_sq = []
        if jf_config.SOKO_OFFICIAL_FLOOR:
            # SOKO_OFFICIAL_FLOOR: our walkable map misses floor we haven't been near (dev23opus: Opus found soko4-1's
            # (1,6) drawn as a wall, and the search called such boards unsolvable). Sokoban walls can't change (no
            # digging), so the official map's floor, placed where it matches what we've seen, is exact.
            name, off, score, _ = self._soko_official_match(lv)
            if getattr(self, '_official_logged', None) != lv.key():
                self._official_logged = lv.key()
                agent.log(f'SOKO official map {name} (score {score}): '
                          f'{"+" + str(int((off & ~floor).sum())) + " floor squares" if off is not None else "no match"}')
            if off is not None:
                # (2026-09-30) only floor we haven't seen: a SEEN official square our map calls unwalkable stays so --
                # the solver planned stand squares go_to could never reach (dev39: 'plan square unreachable' x6)
                unseen = off & (lv.objects == -1)
                excl_m = off & ~unseen & ~floor
                excl = int(excl_m.sum())
                excl_sq = [(int(y), int(x)) for y, x in zip(*excl_m.nonzero())]
                if excl and getattr(self, '_off_excl_logged', None) != (lv.key(), excl):
                    self._off_excl_logged = (lv.key(), excl)
                    agent.log(f'SOKO official floor: {excl} seen squares we can\'t walk stay walls for the plan')
                floor |= unseen
                # squares never seen at all (objects == -1) become walkable for go_to too; a seen glyph overrides it
                lv.walkable[unseen] = True
        D = ((-1, 0), (1, 0), (0, -1), (0, 1))

        # (2026-09-29, David) we walk 8-way in Sokoban too; only pushes are orthogonal. hack.c test_move: no diagonal
        # squeeze between two bad_rock squares (wall/rock, or a boulder in Sokoban) and no diagonal step into or out
        # of an intact doorway
        doors = utils.isin(lv.objects, G.DOORS) | lv.intact_doors
        D8 = D + ((-1, -1), (-1, 1), (1, -1), (1, 1))

        def solid(c, B):
            return not (0 <= c[0] < H and 0 <= c[1] < W) or not floor[c] or c in B

        def reach(p, B, Hs):
            seen, todo = {p}, [p]
            while todo:
                y, x = todo.pop()
                for dy, dx in D8:
                    q = (y + dy, x + dx)
                    if not (0 <= q[0] < H and 0 <= q[1] < W) or not floor[q] or q in B or q in Hs or q in seen:
                        continue
                    if dy and dx and (doors[y, x] or doors[q] or (solid((y + dy, x), B) and solid((y, x + dx), B))):
                        continue
                    seen.add(q)
                    todo.append(q)
            return seen

        # (2026-09-29) stationary monsters (a floating eye parked in soko-2b's gap: disc8 s10104) are walls for the plan
        # -- (bug fix 2026-09-29) only while one shows there now: a remembered square (the mold died, the blob or spore
        # drifted off) walled off official floor and 5 dev28map boards were called dead
        mons_now = utils.isin(agent.glyphs, G.MONS)
        # (2026-09-30) squares blocked by 'unreachable'/'refused'/'pinned' last only for the board state they were found in:
        # kept for good they piled up and made soko3-1 'deadlocked' (dev39: 5 official squares walled, level dropped)
        bk = (len(B0), len(holes0))
        if getattr(lv, 'soko_blocks_key', None) != bk:
            if getattr(lv, 'soko_blocks', None):
                agent.log(f'SOKO board changed: forgetting blocked squares {sorted(lv.soko_blocks)}')
            lv.soko_blocks = set()
            lv.soko_unreach_blocks = set()
            lv.soko_blocks_key = bk
        if jf_config.SOKO_BLOCK_CLEAR and getattr(lv, 'soko_blocks', None):
            # (2026-09-30) a blocked square that the screen shows as lit, empty floor right now (in view, no monster, no
            # 'I') is free again -- vision audit a59: a pinned monster's square stayed blocked 920 turns after it left
            unreach_keep = getattr(lv, 'soko_unreach_blocks', set()) if jf_config.SOKO_STALL_FEYE_FIX_V1 else ()
            seen_free = {q for q in lv.soko_blocks if q not in unreach_keep and 0 <= q[0] < H and 0 <= q[1] < W and
                         int(agent.glyphs[q]) == SS.S_room and q not in B0}
            if seen_free:
                agent.log(f'SOKO blocked squares {sorted(seen_free)} are empty floor in view: unblocked')
                lv.soko_blocks -= seen_free
        # (2026-09-30) a sessile we can melee (molds, blobs, most jellies) is floor for the plan -- the executor kills
        # it when it's in the way (_soko_clear_blocker); only the never-melee ones stay walls. dev33: an acid blob and
        # a green mold on key squares made soko3-2 'deadlocked' and the level was dropped
        blockers = frozenset((sy, sx) for (sy, sx) in getattr(lv, 'sessile', {})
                             if 0 <= sy < H and 0 <= sx < W and mons_now[sy, sx] and
                             MON.permonst(agent.glyphs[sy, sx]).mname not in self._SOKO_MELEE_OK) | \
            frozenset(getattr(lv, 'soko_blocks', ()))   # squares of pinned monsters (BotHack 'blocked 300 turns')
        static_recovery_floor = floor.copy()
        for (sy, sx) in blockers:
            if (sy, sx) not in B0 and (sy, sx) not in holes0:
                floor[sy, sx] = False
        if jf_config.SOKO_STALL_FEYE_FIX_V1:
            for (sy, sx) in getattr(lv, 'soko_unreach_blocks', ()):
                if (sy, sx) not in B0 and (sy, sx) not in holes0:
                    static_recovery_floor[sy, sx] = False
        if jf_config.SOKO_AVOID_PINNED_V1:
            for (sy, sx) in getattr(lv, 'soko_blocks', ()):
                if (sy, sx) not in B0 and (sy, sx) not in holes0:
                    static_recovery_floor[sy, sx] = False
        P0 = (int(agent.blstats.y), int(agent.blstats.x))
        recover_tried = False
        if exit_to is None and jf_config.SOKO_RECOVER:
            # SOKO_RECOVER: whole-board solve by the vendored sokorecover package (soko_recover.py); its plan becomes
            # the cached plan map above. A board it can't solve is not retried (the greedy fill-one search below still is).
            rkey = (lv.key(), B0, holes0, blockers)    # a blocker gone = a new board
            tried = self.__dict__.setdefault('_recover_fail', set())
            if rkey not in tried:
                recover_tried = True
                from . import soko_recover
                cells = lambda gl: set((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, gl).nonzero()))
                plan = soko_recover.solve(floor, lv.objects, doors, utils.isin(lv.objects, G.DOOR_CLOSED), B0, holes0,
                                          P0, cells(G.STAIR_UP), cells(G.STAIR_DOWN), lv.key(),
                                          jf_config.SOKO_RECOVER_SECONDS, agent.log, allow_retry=True,
                                          static_floor=static_recovery_floor, temporary_obstructions=blockers)
                if plan is None and jf_config.SOKO_FULL_BOARD_SOLVER_V1:
                    plan = soko_recover.solve(floor, lv.objects, doors, utils.isin(lv.objects, G.DOOR_CLOSED), B0, holes0,
                                              P0, cells(G.STAIR_UP), cells(G.STAIR_DOWN), lv.key(),
                                              min(5.0, float(jf_config.SOKO_RECOVER_SECONDS)), agent.log,
                                              allow_retry=False, static_floor=static_recovery_floor,
                                              temporary_obstructions=blockers, max_expansions_override=15_000,
                                              max_missing=3)
                if plan == 'RETRY':
                    agent.search()      # one game turn: the watchdog restarts, the long search runs next step
                    return False
                if plan:
                    if (B0, holes0) not in plan:
                        tried.add(rkey)
                        agent.log('SOKO RECOVER rejected: plan has no first push for the current board')
                        return None
                    self.__dict__.setdefault('_endgame_plan', {})[(lv.key(), False)] = plan
                    self._last_soko_recover_solved_t = int(agent.blstats.time)
                    return False
                if getattr(lv, 'soko_blocks', None):
                    # the temporary blocks may be what makes it unsolvable: drop them and try again next turn (3x per state)
                    rt = self.__dict__.setdefault('_blocks_retry', {})
                    rk = (lv.key(), B0, holes0)
                    rt[rk] = rt.get(rk, 0) + 1
                    if rt[rk] <= 3:
                        agent.log(f'SOKO no plan with blocked squares {sorted(lv.soko_blocks)}: retrying without them')
                        lv.soko_blocks = set()
                        lv.soko_unreach_blocks = set()
                        agent.search()
                        return False
                wait_blk = [q for q in blockers if q not in getattr(lv, 'soko_blocks', ())]
                if wait_blk:
                    # (2026-09-30) no plan with a floating eye / cube / spore on a key square (dev37 s? (23,10) of
                    # soko3-1: 'deadlocked', dropped at once). If the board works without it, wait for it to move
                    # (up to 300 turns; FEYE_BLOCKER deals with an eye that won't)
                    wk = (lv.key(), B0, holes0)
                    w0 = self.__dict__.setdefault('_blocker_wait', {}).setdefault(wk, agent.blstats.time)
                    if agent.blstats.time - w0 < 300:
                        free = floor.copy()
                        for q in wait_blk:
                            free[q] = True
                        # (2026-09-30) the verdict is cached per board: dev103 s21145 re-solved it (10 s) every turn
                        ok = self.__dict__.setdefault('_blocker_wait_ok', {})
                        if wk not in ok:
                            ok[wk] = bool(soko_recover.solve(
                                free, lv.objects, doors, utils.isin(lv.objects, G.DOOR_CLOSED), B0, holes0, P0,
                                cells(G.STAIR_UP), cells(G.STAIR_DOWN), lv.key(), jf_config.SOKO_RECOVER_SECONDS,
                                agent.log))
                        # SOKO_EYE_KILL: a floating eye (speed 1) won't move off the square in 300 turns (s21145 waited
                        # there with full HP): go next to it and try a ranged attack; melee is forbidden
                        eyes = [q for q in wait_blk if agent._is_floating_eye_at(*q)]
                        if ok[wk] and eyes and jf_config.SOKO_EYE_KILL and not agent._mobile_hostile_adjacent():   # (the eye itself is "near")
                            ey, ex = eyes[0]
                            if utils.adjacent((agent.blstats.y, agent.blstats.x), (ey, ex)):
                                agent.log(f'SOKO_EYE_KILL attacking the floating eye on {(ey, ex)}')
                                if not agent._feye_safe_attack(ey, ex):
                                    agent.log('FLOATING_EYE melee veto: Sokoban blocker has no ranged attack')
                                    agent.search()
                                return False
                            dis = agent.bfs()
                            adj = [(ey + dy, ex + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
                            adj = [q for q in adj if 0 <= q[0] < dis.shape[0] and 0 <= q[1] < dis.shape[1] and
                                   dis[q] >= 0 and q not in holes0]
                            if adj:
                                agent.go_to(*min(adj, key=lambda q: dis[q]))
                                return False
                        if ok[wk]:
                            if getattr(self, '_blocker_wait_logged', None) != wk:
                                self._blocker_wait_logged = wk
                                agent.log(f'SOKO waiting for the monster(s) at {wait_blk} to move (board solvable without)')
                            agent.search()
                            return False
                excl_sq = [q for q in excl_sq if q not in blockers and q not in B0 and q not in holes0]
                if excl_sq and jf_config.SOKO_EXCL_FALLBACK:
                    # (2026-09-30) dev49: 5 of 7 'no solution' drops had seen official floor our walk mask excludes
                    # (walls for the plan since dev39). Before dropping the level, solve with it as floor -- the '_'
                    # travel executor lets NetHack decide whether those squares are reachable
                    free = floor.copy()
                    for q in excl_sq:
                        free[q] = True
                    plan = soko_recover.solve(free, lv.objects, doors, utils.isin(lv.objects, G.DOOR_CLOSED), B0, holes0,
                                              P0, cells(G.STAIR_UP), cells(G.STAIR_DOWN), lv.key(),
                                              jf_config.SOKO_RECOVER_SECONDS, agent.log)
                    what = [(q, int(agent.glyphs[q]), int(lv.objects[q])) for q in excl_sq]
                    agent.log(f'SOKO EXCL_FALLBACK {"solved" if plan else "still no plan"} with the excluded official '
                              f'floor as floor: (square, glyph, object) {what}')
                    if plan:
                        tried.add(rkey)
                        if (B0, holes0) not in plan:
                            agent.log('SOKO RECOVER rejected: fallback plan has no first push for the current board')
                            return None
                        self.__dict__.setdefault('_endgame_plan', {})[(lv.key(), False)] = plan
                        return False
                if jf_config.SOKO_DROP_CLEANUP_V1 and wait_blk and excl_sq and jf_config.SOKO_EXCL_FALLBACK:
                    wk = (lv.key(), B0, holes0)
                    w0 = self.__dict__.setdefault('_blocker_wait', {}).setdefault(wk, agent.blstats.time)
                    if agent.blstats.time - w0 < 300:
                        uok = self.__dict__.setdefault('_blocker_union_ok', {})
                        if wk not in uok:
                            free = floor.copy()
                            for q in wait_blk:
                                free[q] = True
                            for q in excl_sq:
                                free[q] = True
                            uok[wk] = bool(soko_recover.solve(
                                free, lv.objects, doors, utils.isin(lv.objects, G.DOOR_CLOSED), B0, holes0, P0,
                                cells(G.STAIR_UP), cells(G.STAIR_DOWN), lv.key(), jf_config.SOKO_RECOVER_SECONDS,
                                agent.log))
                            agent.log(f'SOKO_DROP_CLEANUP wait_blk+excl_sq union {"solvable" if uok[wk] else "unsolvable"} '
                                      f'(wait={wait_blk}, excl={len(excl_sq)})')
                        if uok[wk]:
                            eyes = [q for q in wait_blk if agent._is_floating_eye_at(*q)]
                            if eyes and jf_config.SOKO_EYE_KILL and not agent._mobile_hostile_adjacent():
                                ey, ex = eyes[0]
                                if utils.adjacent((agent.blstats.y, agent.blstats.x), (ey, ex)):
                                    if not agent._feye_safe_attack(ey, ex):
                                        agent.search()
                                    return False
                                dis = agent.bfs()
                                adj = [(ey + dy, ex + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
                                adj = [q for q in adj if 0 <= q[0] < dis.shape[0] and 0 <= q[1] < dis.shape[1] and
                                       dis[q] >= 0 and q not in holes0]
                                if adj:
                                    agent.go_to(*min(adj, key=lambda q: dis[q]))
                                    return False
                            agent.search()
                            return False
                tried.add(rkey)
        R0 = reach(P0, B0, holes0)
        import heapq, time as _time

        # (2026-09-29) SOKO_FULL_SOLVE: plan for ALL holes (not a greedy 'fill one', which could leave the rest unsolvable),
        # A* weighted toward the holes, with dead squares (no path to any hole, found by pulling boulders back from the
        # holes) and 2x2 freeze deadlocks pruned -- a boulder may only die while enough others remain for the holes
        live = set(holes0)
        todo = list(holes0)
        while todo:
            by, bx = todo.pop()
            for dy, dx in D:
                pb, pl = (by - dy, bx - dx), (by - 2 * dy, bx - 2 * dx)   # boulder came from pb, pushed from pl
                if pb in live or not all(0 <= c[0] < H and 0 <= c[1] < W and floor[c] for c in (pb, pl)):
                    continue
                live.add(pb)
                todo.append(pb)
        wallish = lambda c, B: not (0 <= c[0] < H and 0 <= c[1] < W) or not floor[c] or c in B

        def frozen(t, B):
            y, x = t
            for oy in (-1, 0):
                for ox in (-1, 0):
                    blk = [(y + oy, x + ox), (y + oy + 1, x + ox), (y + oy, x + ox + 1), (y + oy + 1, x + ox + 1)]
                    if all(wallish(c, B) for c in blk):
                        return True
            return False

        def deadcount(B):
            return sum(1 for b in B if b not in live)

        def h(B, Hs):
            if not Hs:
                return 0
            return sum(min(abs(by - hy) + abs(bx - hx) for (by, bx) in B) for (hy, hx) in Hs) if B else 999

        def search(full, cap, seconds):
            prev = {(B0, holes0, min(R0)): None}
            t_end = _time.time() + (max(seconds, 60) if jf_config.DET_SOKO else seconds)   # DET_SOKO: the state cap binds
            ctr = 0
            q = [(h(B0, holes0), ctr, B0, holes0, P0, 0)]
            while q and len(prev) < cap and _time.time() < t_end:
                _, _, B, Hs, P, depth = heapq.heappop(q)
                if exit_to is not None:
                    Rg = reach(P, B, Hs)
                    if Rg & exit_to:
                        return (B, Hs, min(Rg)), prev
                elif (not Hs) if full else (len(Hs) < len(holes0)):
                    return (B, Hs, min(reach(P, B, Hs))), prev
                if depth >= (200 if full else 25):
                    continue
                R = reach(P, B, Hs)
                for (by, bx) in B:
                    for dy, dx in D:
                        pp, t = (by - dy, bx - dx), (by + dy, bx + dx)
                        if pp not in R or not (0 <= t[0] < H and 0 <= t[1] < W) or not floor[t] or t in B or t in stairs:
                            continue
                        B2 = B - {(by, bx)}
                        H2 = Hs
                        if t in Hs:
                            H2 = Hs - {t}      # the boulder plugs the hole and is gone
                        else:
                            B2 = B2 | {t}
                            if exit_to is None and (t not in live or frozen(t, B2)):
                                # a boulder that can never reach a hole again: only while others remain for the holes
                                if len(B2) - deadcount(B2) - (1 if t in live else 0) < len(H2):
                                    continue
                        key = (B2, H2, min(reach((by, bx), B2, H2)))
                        if key not in prev:
                            prev[key] = ((B, Hs, min(R)), (pp, (dy, dx)))
                            ctr += 1
                            heapq.heappush(q, (depth + 1 + 2 * h(B2, H2), ctr, B2, H2, (by, bx), depth + 1))
            return None, prev

        def ask_opus():
            # SOKO_OPUS: the script and the exact search are both out of ideas -- ask Claude Opus (opus_soko.py). While
            # its answer is pending we spend a turn searching; a validated plan becomes the cached plan map above.
            from .opus_soko import OpusSoko
            opus = self.__dict__.get('_opus_soko')
            if opus is None:
                opus = self._opus_soko = OpusSoko(agent.log)
            r = opus.step((lv.key(), B0, holes0), floor, B0, holes0, P0, stairs, reach)
            if r == 'wait':
                _time.sleep(1.5)
                agent.search()
                return False
            if r is not None:
                self.__dict__.setdefault('_endgame_plan', {})[(lv.key(), False)] = r
                return False
            return None

        if exit_to is None and jf_config.SOKO_OPUS and \
                (lv.key(), B0, holes0) in self.__dict__.get('_endgame_nosol', ()):
            # this exact board already beat the search: don't re-run a 25 s search every waiting turn
            r = ask_opus()
            if r is not None:
                return r
            agent.log(f'SOKO ENDGAME no push sequence fills a hole ({len(B0)} boulders, {len(holes0)} holes; Opus gave up)')
            return None
        goal, prev = None, {}
        if exit_to is None and jf_config.SOKO_FULL_SOLVE and not recover_tried and len(B0) - deadcount(B0) >= len(holes0):
            goal, prev = search(True, jf_config.SOKO_SEARCH_STATES, jf_config.SOKO_SEARCH_SECONDS)
            if goal is not None and getattr(self, '_full_plan_logged', None) != (lv.key(), len(B0)):
                self._full_plan_logged = (lv.key(), len(B0))
                agent.log(f'SOKO SOLVER full plan found: {len(B0)} boulders, {len(holes0)} holes, {len(prev)} states')
        if goal is None:
            goal, prev = search(False, jf_config.SOKO_SEARCH_STATES // 3, jf_config.SOKO_SEARCH_SECONDS / 3)
        if goal is None and exit_to is not None:
            if jf_config.SOKO_41_HOLE_RESCUE_V1 and lv.key() == (Level.SOKOBAN, 1) and \
                    getattr(lv, '_soko_41_earth_exit_mode', None):
                r_exit = self._soko_41_exit_after_earth(exit_to)
                if r_exit is not None:
                    return r_exit
            self._exit_fail.add(fail_key)
            if getattr(self, '_exit_logged', None) != (lv.key(), len(B0)):
                self._exit_logged = (lv.key(), len(B0))
                agent.log(f'SOKO EXIT no push sequence reaches the stairs {sorted(exit_to)} ({len(B0)} boulders, '
                          f'{len(prev)} states)')
            return None
        if goal is None and exit_to is None and jf_config.SOKO_OPUS:
            self.__dict__.setdefault('_endgame_nosol', set()).add((lv.key(), B0, holes0))
            r = ask_opus()
            if r is not None:
                return r
        if goal is None:
            if exit_to is None and self._soko_earth_work(allow_start=True):
                return True
            agent.log(f'SOKO ENDGAME no push sequence fills a hole ({len(B0)} boulders, {len(holes0)} holes, {len(prev)} states)')
            return None
        seq = []
        k = goal
        push_states = []
        while prev.get(k) is not None:
            pk, push = prev[k]
            push_states.append(((pk[0], pk[1]), push))
            k = pk
            seq.append(push)
        seq.reverse()
        push_states.reverse()
        from .soko_recover import PushSequence
        self.__dict__.setdefault('_endgame_plan', {})[(lv.key(), exit_to is not None)] = PushSequence(push_states)
        if not seq:
            return None
        (py, px), (dy, dx) = seq[0]
        if exit_to is not None:
            if getattr(self, '_exit_logged', None) != (lv.key(), len(B0), 'go'):
                self._exit_logged = (lv.key(), len(B0), 'go')
                agent.log(f'SOKO EXIT sealed in: {len(seq)} pushes open the way to the stairs')
        elif getattr(self, '_endgame_logged', None) != (lv.key(), len(holes0), len(B0)):
            self._endgame_logged = (lv.key(), len(holes0), len(B0))
            agent.log(f'SOKO ENDGAME off BotHack\'s table: {len(B0)} boulders, {len(holes0)} holes -> {len(seq)} pushes to fill one')
        try:
            if (agent.blstats.y, agent.blstats.x) != (py, px):
                agent.go_to(py, px)
                return False
            with agent.atom_operation():
                agent.direction(agent.calc_direction(py, px, py + dy, px + dx))
            msg = agent.message or ''
            if 'monster behind the boulder' in msg or 'but in vain' in msg:
                # (bug fix 2026-09-29) a refused push takes no game time: b22_0 s47356 pushed N ~90000 times per 500
                # turns. Search (a turn: the monster may move off), and after 30 refusals give this position up
                # (it counts as searched, so the next call returns None and the level logic moves on).
                k = (lv.key(), py, px, dy, dx, len(B0))
                n = self.__dict__.setdefault('_endgame_refused', {}).get(k, 0) + 1
                self._endgame_refused[k] = n
                if n >= 30:
                    self.__dict__.setdefault('_endgame_giveup', set()).add(fail_key)
                    agent.log(f'SOKO ENDGAME push {(py, px)}+{(dy, dx)} refused {n} times: giving up this position')
                agent.search()
                return False
            self._soko_last_push_t = agent.blstats.time
        except (AgentPanic, AssertionError):
            agent.search()
        return False

    def _soko_prize_owner_step(self):
        """Shared solved-top entry; never keep the inner push loop running."""
        from .prize_approach import PrizeApproach
        owner = self.__dict__.get('_prize_approach_owner')
        if owner is None:
            owner = self._prize_approach_owner = PrizeApproach(self)
        status = owner.advance()
        self.agent.log(f'SOKO PRIZE owner {status} target={owner.target}')
        return status

    def _soko_bothack_step(self, *, allow_prize_owner=True):
        """(ours) JF_SOKO_BOTHACK: one action of BotHack's Sokoban solver. Its solutions are keyed by the number of
        boulders left: a list of straight player walks (src -> dest) that each push one boulder ahead. A walk is
        done when a boulder stands just past its dest, or when both its ends were pushed through, in order, after
        the last hole was plugged. A monster ('I' or seen) just past the boulder: search. True: solved; False:
        acted; True also returns control when preparation is suspended; None: level not recognised."""
        if jf_config.DECISION1_SOKO_INVENTORY:
            from .soko_inventory import strategy as inventory_strategy
            # Synchronous checkpoint: Agent.preempt unwinds/restarts callers.
            origin = (self.agent.current_level().key(), self.agent.blstats.y, self.agent.blstats.x)
            if inventory_strategy(self).run(return_condition=True):
                # Actual displacement invalidates the old stance; hand back
                # rather than continuing a push from a fabricated position.
                return origin != (self.agent.current_level().key(), self.agent.blstats.y, self.agent.blstats.x)
        from .bothack_soko_data import DATA
        agent = self.agent
        lv = agent.current_level()
        if self._soko_earth_work():
            return True
        if jf_config.SOKO_CROSS_FLOOR_AMMO_V1 and getattr(self, '_soko_xfloor_ammo', None) is not None:
            return True
        preparation = self._soko_resource_owner()
        if preparation is not None and preparation.advance():
            # False keeps solve_sokoban_strategy's inner loop running. A
            # suspended owner issued no input: return to outer arbitration
            # rather than consuming its entire tick budget in one world turn.
            return bool(preparation.job and preparation.job.get('suspended_reason'))
        # Keep the preceding native push receipt before a zero-turn UI view
        # replaces agent.message. Later push execution uses its own new receipt.
        prior_push_message = agent.message or ''
        if jf_config.SOKO_NETHACK_MEMORY:
            agent._soko_terrain_refresh(lv, push_boundary=True)
        if not self._soko_puzzle_open(lv):
            if (allow_prize_owner and jf_config.SOKO_PRIZE_OWNER and jf_config.SOKO_PRIZE_HANDOFF
                    and lv.key() == (Level.SOKOBAN, 1)
                    and self.__dict__.get('_bh_tags', {}).get(lv.key()) in ('soko-4a', 'soko-4b')):
                self._soko_prize_owner_step()
                # True exits solve_sokoban_strategy's inner loop. It is a
                # handback, not an assertion of prize acquisition.
                return True
            # BotHack do-soko: on the top level walk onto each of the prize squares (the item is on one of them)
            prize = {'soko-4a': [(42, 15), (42, 17), (42, 19)], 'soko-4b': [(42, 14), (42, 16), (42, 18)]}.get(
                self.__dict__.get('_bh_tags', {}).get(lv.key()))
            if lv.key() == (Level.SOKOBAN, 1) and not prize:
                self._soko_bh_done = True
            if prize:
                walked = self.__dict__.setdefault('_bh_prize_walked', set())
                here = (agent.blstats.x, agent.blstats.y + 1)
                if here in prize:
                    if jf_config.SOKO_41_PRIZE_AND_RESCUE_V1:
                        try:
                            agent.inventory.get_items_below_me()
                        except (AgentPanic, AssertionError):
                            pass
                    if jf_config.SOKO_PRIZE_SWEEP_V1 and self._soko_prize_below(lv):
                        return False
                    walked.add(here)
                left = [q for q in prize if q not in walked]
                if left:
                    tries = self.__dict__.setdefault('_bh_prize_tries', {})
                    if jf_config.SOKO_ZOO_STALL_HANDOFF:
                        # NetHack 3.6.7 dat/sokoban.des:524-536 places the reward on one of the
                        # three closet squares. Never mark an unvisited square as walked after 400
                        # blocked tries; prefer any currently reachable unvisited closet first.
                        bfs = agent.bfs()
                        reachable = [q for q in left if bfs[q[1] - 1, q[0]] != -1]
                        target = min(reachable, key=lambda q: int(bfs[q[1] - 1, q[0]])) if reachable else left[0]
                        tries[target] = tries.get(target, 0) + 1
                    else:
                        target = left[0]
                        tries[target] = tries.get(target, 0) + 1
                        if tries[target] > 400:
                            walked.add(target)   # give up on that square
                            return False
                        bfs = agent.bfs()
                    px, py = target
                    if bfs[py - 1, px] != -1:
                        agent.log(f'SOKO BOTHACK prize square {target}') if tries[target] == 1 else None
                        try:
                            agent.go_to(py - 1, px)
                        except (AgentPanic, AssertionError):
                            agent.search()
                    else:
                        # (2026-10-10, docs/soko_zoo.md #2) SOKO_ZOO_READY: open the zoo only rested (>= 95% HP) and with
                        # the HP prayer available -- 9 of 11 zoo deaths had only prayer left and died ~30 turns later
                        bl_ = agent.blstats
                        if jf_config.SOKO_ZOO_READY and not agent.get_visible_monsters() and \
                                (bl_.hitpoints < 0.95 * bl_.max_hitpoints or not agent.is_safe_to_pray(1000)) and \
                                bl_.hunger_state < Hunger.WEAK and \
                                self.__dict__.setdefault('_zoo_wait', 0) < 1500:
                            self._zoo_wait += 20
                            if self._zoo_wait == 20:
                                agent.log(f'SOKO ZOO waiting to open: hp {bl_.hitpoints}/{bl_.max_hitpoints}, '
                                          f'prayer safe {agent.is_safe_to_pray(1000)}')
                            agent.search(20)
                        else:
                            if (jf_config.SOKO_41_PRIZE_AND_RESCUE_V1
                                    and lv.key() == (Level.SOKOBAN, 1)
                                    and tries[target] >= 80
                                    and bl_.hitpoints >= max(40, int(0.6 * bl_.max_hitpoints))):
                                # A passive sessile jelly/mold/pudding on the 1-wide east corridor (x=50)
                                # seals off all prize closets while SESSILE_MEMORY hides it from BFS forever
                                # (975200126: spotted jelly). Walk adjacent and arm PASSIVE_BLOCKER (never floating eye/gas spore).
                                safe_passives = frozenset((
                                    'spotted jelly', 'ochre jelly', 'blue jelly', 'brown pudding',
                                    'acid blob', 'yellow mold', 'green mold', 'red mold',
                                    'brown mold', 'lichen', 'shrieker',
                                ))
                                def _in_41_prize_zone(ry_, rx_):
                                    if jf_config.SOKO_41_PRIZE_ACCESS_V1:
                                        return 42 <= rx_ <= 50 and 4 <= ry_ <= 19
                                    return (rx_ == 50 and 4 <= ry_ <= 19) or (ry_, rx_) in ((15, 49), (16, 49))
                                corr_blk = None
                                for m_ in agent.get_visible_monsters():
                                    my_, mx_ = int(m_[1]), int(m_[2])
                                    if _in_41_prize_zone(my_, mx_) \
                                            and getattr(m_[3], 'mname', '') in safe_passives:
                                        corr_blk = (my_, mx_, m_[3].mname)
                                        break
                                if corr_blk is None and getattr(lv, 'sessile', None):
                                    for (sy_, sx_) in list(lv.sessile.keys()):
                                        if _in_41_prize_zone(sy_, sx_):
                                            g_ = int(agent.glyphs[sy_, sx_])
                                            if MON.is_monster(g_) and MON.permonst(g_).mname not in safe_passives:
                                                continue
                                            # Only clear remembered sessile if adjacent tile is reachable so we can inspect/engage
                                            adj_r = [(int(bfs[ay_, ax_]), ay_, ax_)
                                                     for ay_, ax_ in ((sy_ - 1, sx_), (sy_ + 1, sx_), (sy_, sx_ - 1), (sy_, sx_ + 1))
                                                     if 0 <= ay_ < bfs.shape[0] and 0 <= ax_ < bfs.shape[1] and bfs[ay_, ax_] >= 0]
                                            if adj_r:
                                                corr_blk = (int(sy_), int(sx_), 'remembered sessile')
                                                break
                                if corr_blk is not None:
                                    by_, bx_, bname_ = corr_blk
                                    here_yx = (int(bl_.y), int(bl_.x))
                                    if utils.adjacent(here_yx, (by_, bx_)):
                                        g_ = int(agent.glyphs[by_, bx_])
                                        if MON.is_monster(g_) and MON.permonst(g_).mname in safe_passives:
                                            lv.sessile.pop((by_, bx_), None)
                                            lv.forbidden_until[by_, bx_] = 0
                                            agent._attack_blocker = (*lv.key(), by_, bx_, bl_.time)
                                            agent.log(f'SOKO_41_PRIZE_AND_RESCUE_V1 arming PASSIVE_BLOCKER on {MON.permonst(g_).mname} at {(by_, bx_)}')
                                            return False
                                        elif not MON.is_monster(g_):
                                            lv.sessile.pop((by_, bx_), None)
                                            lv.forbidden_until[by_, bx_] = 0
                                            agent.search()
                                            return False
                                    else:
                                        adj_r = sorted((int(bfs[ay_, ax_]), ay_, ax_)
                                                       for ay_, ax_ in ((by_ - 1, bx_), (by_ + 1, bx_), (by_, bx_ - 1), (by_, bx_ + 1))
                                                       if 0 <= ay_ < bfs.shape[0] and 0 <= ax_ < bfs.shape[1] and bfs[ay_, ax_] >= 0)
                                        if adj_r:
                                            _, ay_, ax_ = adj_r[0]
                                            agent.log(f'SOKO_41_PRIZE_AND_RESCUE_V1 approaching corridor {bname_} at {(by_, bx_)} via {(ay_, ax_)}')
                                            try:
                                                agent.go_to(ay_, ax_)
                                            except (AgentPanic, AssertionError):
                                                agent.search()
                                            return False
                            if (jf_config.SOKO_H2H_BUGFIX_V1 and lv.key() == (Level.SOKOBAN, 1)
                                    and tries[target] >= 80):
                                min_b = self._soko_bt_min_boulders()
                                if min_b is not None and min_b >= 1:
                                    h_, w_ = bfs.shape
                                    unreachable_door_adj = set()
                                    frontier_door_reachable = False
                                    for dy_, dx_ in zip(*utils.isin(lv.objects, G.DOOR_CLOSED).nonzero()):
                                        neighs = [(int(sy_), int(sx_))
                                                  for sy_, sx_ in ((dy_ - 1, dx_), (dy_ + 1, dx_), (dy_, dx_ - 1), (dy_, dx_ + 1))
                                                  if 0 <= sy_ < h_ and 0 <= sx_ < w_
                                                  and lv.objects[sy_, sx_] not in G.WALL
                                                  and lv.objects[sy_, sx_] not in G.BARS]
                                        has_reach = any(bfs[q] >= 0 for q in neighs)
                                        has_unreach = any(bfs[q] == -1 for q in neighs)
                                        if has_reach and has_unreach:
                                            frontier_door_reachable = True
                                        elif not has_reach:
                                            unreachable_door_adj.update(neighs)
                                    if not frontier_door_reachable:
                                        exit_targets = {(int(r) - 1, int(c)) for (c, r) in left} | unreachable_door_adj
                                        r_ex = self._soko_endgame_push(exit_to=exit_targets)
                                        if r_ex is not None:
                                            return r_ex
                                        if ((jf_config.SOKO_BREAKTHROUGH or jf_config.SOKO_TOP_RESCUE_V1)
                                                and lv.key() not in self.__dict__.get('_bt_failed', set())
                                                and self.__dict__.get('_bh_tags', {}).get(lv.key()) in self._BT_PRIZE
                                                and self._bt_pick() is not None):
                                            self._soko_breakthrough = lv.key()
                                            self._bt_start = agent.blstats.time
                                            self._bt_breaks = 0
                                            agent.log('SOKO_H2H_BUGFIX_V1 launching breakthrough on boulder-blocked solved 4:1')
                                            return False
                            agent.exploration.explore1(None).run()   # the zoo's doors: exploring opens them
                    return False
                if (jf_config.SOKO_PRIZE_SWEEP_V1
                        and not getattr(agent, '_soko_prize_logged', False)
                        and self._soko_prize_floor_sweep(lv)):
                    return False
                if (jf_config.FIND_SOKO_NO_QUIT_V1
                        and lv.key() == (Level.SOKOBAN, 1)
                        and not getattr(agent, '_soko_prize_logged', False)):
                    sw = int(self.__dict__.get('_soko_41_missing_prize_steps', 0))
                    _ps_v9_e = bool(jf_config.SOKO_PRIZE_SWEEP_V9 or jf_config.SOKO_DROP_ELIM_V9)
                    sw_cap = 500 if _ps_v9_e else 150
                    if sw < sw_cap and not self._soko_over_budget():
                        self.__dict__['_soko_41_missing_prize_steps'] = sw + 1
                        if (_ps_v9_e
                                and agent.blstats.hitpoints * 2 >= agent.blstats.max_hitpoints
                                and agent.blstats.hunger_state < Hunger.WEAK):
                            # A zoo monster may have picked up the Sokoban prize (invent.c:854-857):
                            # hunt visible reachable hostiles on 4:1 before giving up.
                            bfs_m = agent.bfs()
                            hmons = []
                            for m_ in agent.get_visible_monsters():
                                my_, mx_ = int(m_[1]), int(m_[2])
                                if agent.monster_tracker.peaceful_monster_mask[my_, mx_]:
                                    continue
                                if getattr(m_[3], 'mname', '') in ('floating eye', 'gas spore', 'acid blob'):
                                    continue
                                for dy_, dx_ in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                    ay_, ax_ = my_ + dy_, mx_ + dx_
                                    if (0 <= ay_ < bfs_m.shape[0] and 0 <= ax_ < bfs_m.shape[1]
                                            and int(bfs_m[ay_, ax_]) >= 0):
                                        hmons.append((int(bfs_m[ay_, ax_]), ay_, ax_))
                                        break
                            if hmons:
                                hmons.sort()
                                try:
                                    agent.go_to(hmons[0][1], hmons[0][2])
                                except (AgentPanic, AssertionError):
                                    agent.search()
                                return False
                        agent.exploration.explore1(None).run()
                        return False
                self._soko_bh_done = True
                agent.log('SOKO BOTHACK top level solved and prize squares walked')
            return True
        tag = self._bh_tag()
        if tag is None:
            return None
        if lv.key() in self.__dict__.get('_soko_recover_mode', ()):
            # solver mode (a pinned monster made the table's push impossible): the whole-board plan only
            r = self._soko_endgame_push()
            if r is not None:
                return r
            self._soko_recover_mode.discard(lv.key())
            agent.log('SOKO solver mode: no plan any more, back to the table')
        key = lv.key()
        t = agent.blstats.time
        if self._BH_PLUG.search(prior_push_message):
            self.__dict__.setdefault('_bh_last_fill', {})[key] = t + 0.5   # BotHack: (inc turn*), after the plugging push
        lf = self.__dict__.setdefault('_bh_last_fill', {}).get(key, 0)
        pushed = self.__dict__.setdefault('_bh_pushed', {}).setdefault(key, {})
        # confirm last call's push from where we stand now (right after the move the observation can still be
        # mid-message; unrecorded pushes left walks looking undone once their boulder moved on: s10013 soko-2b)
        pend = self.__dict__.pop('_bh_pending', None)
        bmap = self.soko_boulders() if os.environ.get("JF_SOKO_GUARD") == "1" else utils.isin(agent.glyphs, G.BOULDER)
        raw = lambda x, y: 0 <= y - 1 < bmap.shape[0] and 0 <= x < bmap.shape[1] and bool(bmap[y - 1, x])
        holes_now = int(bmap.sum())   # glyph boulder count (the name is historical): drops when a hole is plugged
        landed = self.__dict__.setdefault('_bh_landed', {}).setdefault(key, set())
        moved = self.__dict__.setdefault('_bh_moved', {}).setdefault(key, set())
        # confirm last call's push from the boulders (the move can raise after the game already pushed -- 'items
        # below me changed' -- and other strategies may have moved us since): B is empty now and a boulder stands
        # past it, or a hole was just plugged
        if pend is not None and pend[0] == key:
            (pax, pay), (pbx, pby), pt, ph = pend[1], pend[2], pend[3], pend[4]
            ddx, ddy = pbx - pax, pby - pay
            if not raw(pbx, pby) and (raw(pbx + ddx, pby + ddy) or holes_now < ph):
                pushed[(pax, pay)] = pt
                pushed[(pbx, pby)] = pt
                moved.add((pbx, pby))
                landed.discard((pbx, pby))
                if raw(pbx + ddx, pby + ddy):
                    landed.add((pbx + ddx, pby + ddy))
        # a hole was plugged when the hole count drops (monotonic; the plug message is often shown during another
        # action and missed, and the boulder count also drops when a mimic posing as one is killed)
        # BotHack soko-mimic?: on the two top levels a boulder glyph that is neither a starting boulder (not pushed
        # away) nor one we landed is a mimic -- not counted, and killed first
        glyph_b = {(int(x), int(y) + 1) for y, x in zip(*bmap.nonzero())}
        init = DATA.get('initial_boulders', {}).get(tag)
        from .soko_push_memory import real_boulders
        real_b = real_boulders(glyph_b, init, moved, landed)
        suspects = glyph_b - real_b
        hits = self.__dict__.setdefault('_bh_mimic_hits', {}).setdefault(key, {})
        for q in [q for q in suspects if hits.get(q, 0) >= 3]:
            landed.add(q)          # attacked 3 times and still a boulder: it is one (a push we did not track)
            real_b.add(q)
            suspects.discard(q)
        boulder = lambda x, y: (x, y) in real_b
        # A certified immovable spare can supply ammunition. Its removal must
        # not advance BotHack's scripted stage; it is absent from real_b and
        # every physical/recovery board, only retained in the table index.
        retired_offset = (preparation.stage_count_offset(key, {(y - 1, x) for x, y in real_b})
                          if preparation is not None else 0)
        n = len(real_b) + retired_offset
        cur_b = frozenset(real_b)
        prev_b = self.__dict__.setdefault('_bh_prev_b', {}).get(key)
        if os.environ.get("JF_BH_DEBUG") == "1" and prev_b is not None and cur_b != prev_b and \
                not getattr(self, '_bh_just_pushed', False):
            agent.log(f'BHOFFPLAN boulders changed outside the solver: gone {sorted(prev_b - cur_b)} '
                      f'new {sorted(cur_b - prev_b)} me=(y{agent.blstats.y},x{agent.blstats.x}) '
                      f'msg={(agent.message or "")[:60]!r}')
        self._bh_prev_b[key] = cur_b
        self._bh_just_pushed = False
        # ... and when the count of real boulders drops (mimics are not counted, so killing one changes nothing)
        prev_n = self.__dict__.setdefault('_bh_prev_n', {}).get(key)
        if prev_n is not None and n < prev_n:
            self._bh_last_fill[key] = t + 0.5
            lf = t + 0.5
        self._bh_prev_n[key] = n
        if suspects:
            dis = agent.bfs()
            for mx, my in sorted(suspects):
                spots = [(ny, nx) for ny, nx in agent.neighbors(my - 1, mx, shuffle=False) if dis[ny, nx] != -1]
                if not spots:
                    continue
                sy, sx = min(spots, key=lambda q: dis[q])
                agent.log(f'SOKO BOTHACK {tag}: probing suspected mimic boulder at {(mx, my)}')
                self._soko_probe_boulder(key, (mx, my), (sy, sx))
                return False
        if tag == 'soko-4a' and boulder(30, 15):
            n += 100   # BotHack: the one layout whose paths cross
        sol = DATA['solutions'][tag].get(str(n), DATA['solutions'][tag].get(n))
        if sol is None and suspects:
            # the count fell out of BotHack's table: a 'mimic' is really a boulder whose push we did not track
            # (soko32: 'soko-4b: no solution for 2 boulders' x3) -- count the suspects as boulders
            for q in list(suspects):
                landed.add(q)
                real_b.add(q)
            suspects = set()
            n = len(real_b) + retired_offset + (100 if tag == 'soko-4a' and boulder(30, 15) else 0)
            sol = DATA['solutions'][tag].get(str(n), DATA['solutions'][tag].get(n))
            agent.log(f'SOKO BOTHACK {tag}: count off the table, suspects taken as boulders -> n={n}')
        if sol is not None and os.environ.get("JF_SOKO_REP_ESCAPE") == "1" and \
                self.__dict__.get('_bh_offtable', {}).get(key) == n:
            sol = None       # this table entry looped (see below): search instead
        if sol is None and os.environ.get("JF_SOKO_ENDGAME") == "1":
            r = self._soko_endgame_push()
            if r is not None:
                return r
        if sol is None:
            self._soko_drop(f'BotHack {tag}: no solution for {n} boulders')

        def in_order(a, b):   # (fnil <= 0 -1 -2) last-fill a.pushed b.pushed
            return lf <= pushed.get(a, -1) <= pushed.get(b, -2)

        sgn = lambda v: (v > 0) - (v < 0)
        for (sx, sy), (dx_, dy_) in zip(sol[0::2], sol[1::2]):
            ux, uy = sgn(dx_ - sx), sgn(dy_ - sy)
            if boulder(dx_ + ux, dy_ + uy) or in_order((sx, sy), (dx_, dy_)):
                continue   # this walk is done
            walk = [(sx + ux * k, sy + uy * k) for k in range(max(abs(dx_ - sx), abs(dy_ - sy)) + 1)]
            pair = next(((a, b) for a, b in zip(walk, walk[1:]) if boulder(*b) or not in_order(a, b)), None)
            if pair is None:
                continue
            (ax, ay), (bx, by) = pair
            if jf_config.SOKO_TABLE_RESYNC and not any(boulder(*w) for w in walk[1:]):
                # (2026-09-30, David: 'force a refresh of the bot's understanding of the map') the table's next walk has
                # no boulder anywhere on it in what we see: the table is out of sync with the board. Go to the exact
                # search on the current board now, not after 40 walks back and forth (dbg134 s10287: 76 of them)
                self.__dict__.setdefault('_bh_offtable', {})[key] = n
                agent.log(f'SOKO BOTHACK {tag}: no boulder on the walk {(sx, sy)}->{(dx_, dy_)} at n={n}: table out '
                          f'of sync with the board, searching')
                rows = [bytes(r).decode(errors='replace').replace('\0', ' ') for r in agent.last_observation['tty_chars']]
                agent.log('RESYNC board\n' + '\n'.join(f'{y:2d} {rows[y][20:60]}' for y in range(2, 22)))
                return False
            me = (agent.blstats.x, agent.blstats.y + 1)
            rep = self.__dict__.setdefault('_bh_rep', {})
            rep[(key, n, pair)] = rep.get((key, n, pair), 0) + 1
            back = self.__dict__.setdefault('_bh_back', {})
            if me != (ax, ay):
                back[(key, n, pair)] = back.get((key, n, pair), 0) + 1
            # (2026-09-30) not on a board too big for the exact search (dev160: 5 top levels with 13-21 boulders went
            # off the table here, the 55 s search timed out and the level was dropped) -- stay on the table and let its
            # wait / throw / dig handling deal with the blocker
            big = n > jf_config.SOKO_OFFTABLE_MAX_BOULDERS
            if big and back.get((key, n, pair), 0) == 41:
                agent.log(f'SOKO BOTHACK {tag}: walked back 41x at n={n}: staying on the table (board too big to search)')
            if os.environ.get("JF_SOKO_REP_ESCAPE") == "1" and back.get((key, n, pair), 0) > 40 and not big:
                # (ours) dgb: 9/216 games walked one pair back and forth 300+ times per 500 turns (a boulder the
                # table expects is gone -- dug by a dwarf, or never tracked): the table can't be finished from
                # here, so the exact search (JF_SOKO_ENDGAME) takes over at this boulder count
                self.__dict__.setdefault('_bh_offtable', {})[key] = n
                agent.log(f'SOKO BOTHACK {tag}: walked back to {(ax, ay)} for the push to {(bx, by)} '
                          f'{back[(key, n, pair)]}x at n={n}: off the table, searching')
                back[(key, n, pair)] = 0
                return False
            if os.environ.get("JF_BH_DEBUG") == "1" and rep[(key, n, pair)] == 6:
                rows = [bytes(r).decode(errors='replace').replace('\0', ' ') for r in agent.last_observation['tty_chars']]
                agent.log('BHDUMP\n' + '\n'.join(f'{y:2d} {rows[y][24:56]}' for y in range(3, 21)))
            if os.environ.get("JF_BH_DEBUG") == "1":
                agent.log(f'BHDBG n={n} walk {(sx, sy)}->{(dx_, dy_)} pair {(ax, ay)}->{(bx, by)} me={me} '
                          f'reach={agent.bfs()[ay - 1, ax] != -1} boulder_b={boulder(bx, by)} lf={lf} '
                          f'pa={pushed.get((ax, ay))} pb={pushed.get((bx, by))} ps={pushed.get((sx, sy))} '
                          f'pd={pushed.get((dx_, dy_))} past={boulder(dx_ + ux, dy_ + uy)}')
            sf = getattr(self, '_bh_side_fight', None)
            if jf_config.SOKO_SIDE_HOLD and sf is not None and sf[0] == key:
                # (2026-09-30) B20: a side fight in progress owns the position until the pinned monster is gone --
                # the walk back to the push square below undid every approach (dev66-68 s10308: ~650 steps between
                # (11,32) and (12,33), not one blow, solvable soko3-2 dropped)
                _, (qy, qx), (my, mx), t0 = sf
                if jf_config.FEYE_VETO_FIX_V1 and agent._is_floating_eye_at(my, mx):
                    agent.log(f'SOKO BOTHACK {tag}: aborting melee side fight on floating eye at {(my, mx)}')
                    self._bh_side_fight = None
                    sf = None
                if sf is not None:
                    tg = agent.glyphs[my, mx]
                    seen_mon = MON.is_monster(tg)
                    if seen_mon:
                        self._bh_side_revealed = sf
                    present = seen_mon
                    killed = getattr(agent, '_last_kill_t', -10 ** 9) >= t0 or getattr(self, '_bh_side_killed', None) == sf
                    if killed:
                        self._bh_side_killed = sf
                    if not seen_mon and not killed and nh.glyph_is_object(int(tg)) and tg not in G.BOULDER and \
                            getattr(self, '_bh_side_revealed', None) != sf:
                        present = True
                    elif not seen_mon and (tg in G.INVISIBLE_MON or nh.glyph_is_object(int(tg))):
                        lk = getattr(self, '_bh_side_look', (None, -99, ''))
                        if lk[0] != sf or agent.blstats.time - lk[1] >= 5:
                            txt = agent.farlook(my, mx)
                            lk = (sf, agent.blstats.time, txt)
                            self._bh_side_look = lk
                        txt = lk[2].lower()
                        present = ('mimic' in txt and 'corpse' not in txt or
                                   ('remembered' in txt and agent.blstats.time - t0 < 10)) and not killed
                    if present and agent.blstats.time - t0 < 80:
                        try:
                            if (agent.blstats.y, agent.blstats.x) != (qy, qx):
                                agent.go_to(qy, qx)
                            else:
                                with agent.atom_operation():
                                    agent.step(A.Command.FIGHT)
                                    agent.direction(agent.calc_direction(qy, qx, my, mx))
                        except (AgentPanic, AssertionError):
                            agent.search()
                        return False
                    agent.log(f'SOKO BOTHACK {tag}: side fight at {(my, mx)} over '
                              f'({"gone" if not present else "80 turns"})')
                    self._bh_side_fight = None
            if me != (ax, ay):
                if jf_config.SOKO_STALL_FEYE_FIX_V1:
                    uk = (key, n, (ax, ay), (bx, by))
                    bh_un = self.__dict__.setdefault('_bh_unreach', {})
                    if agent.bfs()[ay - 1, ax] == -1:
                        u0 = bh_un.setdefault(uk, t)
                        if self._soko_clear_blocker((ay - 1, ax)):
                            return False
                        if t - u0 >= 80 and self._soko_clear_path_blocker((ay - 1, ax)):
                            return False
                        if jf_config.SOKO_STEP_BUDGET_AND_STALL_V1 and t - u0 >= 40:
                            if self._soko_clear_blocker((ay - 1, ax), allow_pudding=True):
                                return False
                        unreach_lim = 450 if big else 300
                        if t - u0 >= unreach_lim:
                            bh_un.pop(uk, None)
                            self.__dict__.setdefault('_bh_offtable', {})[key] = n
                            agent.log(f'SOKO BOTHACK {tag}: stance {(ay - 1, ax)} unreachable for '
                                      f'{t - u0}t (big={big}, n={n}): off the table, searching')
                            return False
                        agent.search()
                        return False
                    bh_un.pop(uk, None)
                try:
                    agent.go_to(ay - 1, ax)
                except (AgentPanic, AssertionError):
                    agent.search()
                self._bh_fail = 0
                return False
            gy, gx = by + uy - 1, bx + ux   # just past the boulder
            g = agent.glyphs[gy, gx] if 0 <= gy < agent.glyphs.shape[0] and 0 <= gx < agent.glyphs.shape[1] else None
            if g is not None and (g in G.INVISIBLE_MON or MON.is_monster(g)) and getattr(self, '_bh_last_move', False):
                self._bh_last_move = False
                agent.search()   # BotHack: 'soko blocked by monster'
                return False
            had = boulder(bx, by)
            self._bh_last_move = True
            self._bh_just_pushed = True
            if had:
                self._bh_pending = (key, (ax, ay), (bx, by), t, holes_now)   # before the move: it may raise
            t_push = agent.blstats.time
            try:
                with agent.atom_operation():
                    agent.direction(agent.calc_direction(ay - 1, ax, by - 1, bx))
            finally:
                if had and self._soko_back_out_squeeze((ay - 1, ax), (by - 1, bx)):
                    self.__dict__.pop('_bh_pending', None)
                    self._bh_just_pushed = False
                    self._bh_last_move = False
            if (agent.blstats.x, agent.blstats.y + 1) != (bx, by) and agent.blstats.time == t_push:
                # (bug fix 2026-09-30) a refused push takes no game time; retried every step it tripped the turn-inactivity
                # guard (dev131 s10281: 'You try to move the boulder, but in vain.' 11k steps in 50 turns, panic walks)
                agent.search()
            if (agent.blstats.x, agent.blstats.y + 1) == (bx, by):
                if self._BH_PLUG.search(agent.message or ''):
                    self._bh_last_fill[key] = agent.blstats.time + 0.5
                self._bh_fail = 0
            else:
                # blocked (usually 'You hear a monster behind the boulder'): BotHack just waits for it to move;
                # 40 tries (~20 turns) dropped 9 levels in soko29 -- wait up to 300 turns on the same push
                blk = self.__dict__.setdefault('_bh_block', {})
                since = blk.setdefault((key, n, (ax, ay), (bx, by)), t)
                # (2026-10-10) SOKO_RAY_PAST: an unseen monster ('I') stuck just past the boulder held three disc133
                # levels for 300 turns each (trace s10383: the 'I' moved ahead of the boulder push by push, then stuck).
                # Rays pass over boulders (zap.c buzz): zap a known attack ray down the line.
                gy_, gx_ = by + uy - 1, bx + ux
                if jf_config.SOKO_RAY_PAST and t - since > 50 and 0 <= gy_ < agent.glyphs.shape[0] and \
                        0 <= gx_ < agent.glyphs.shape[1] and agent.glyphs[gy_, gx_] in G.INVISIBLE_MON and \
                        t - getattr(self, '_ray_past_t', -99) > 10:
                    ray = self._soko_pinned_ray()
                    if ray is not None:
                        self._ray_past_t = t
                        agent.log(f'SOKO ray past the boulder at {(by - 1, bx)}: zapping {ray.text!r} at the unseen monster')
                        try:
                            agent.zap(ray, agent.calc_direction(ay - 1, ax, by - 1, bx))
                        except (AgentPanic, AssertionError) as e:
                            agent.log(f'SOKO ray past failed: {e}')
                        return False
                thrown = self.__dict__.setdefault('_bh_thrown', {})
                tk = (key, (bx, by))
                if jf_config.SOKO_SIDE_FIGHT and t - since > 3:
                    # (2026-09-29) the pinned monster just past the boulder can often be reached from the side: stand
                    # on a floor square next to it and force-fight ('F' + direction). hack.c domove(): the attack comes
                    # before the Sokoban diagonal-squeeze test, so a diagonal blow is fine. dev30: 4 of 5 blocked drops
                    # had 1-3 junk items to throw and nothing else.
                    my, mx = int(gy), int(gx)
                    sides = self.__dict__.setdefault('_bh_side', {})
                    if jf_config.FEYE_VETO_FIX_V1 and agent._is_floating_eye_at(my, mx):
                        # Never force-fight ('F') a floating eye: try ranged if adjacent, else fall through to throw/ray.
                        if (utils.adjacent((agent.blstats.y, agent.blstats.x), (my, mx))
                                and not agent._mobile_hostile_adjacent()
                                and agent._feye_safe_attack(my, mx)):
                            return False
                    elif sides.get(tk, 0) < 60:
                        dis = agent.bfs()
                        Hh, Ww = dis.shape
                        traps = utils.isin(lv.objects, G.TRAPS)
                        cands = sorted((int(dis[qy, qx]), qy, qx) for qy in (my - 1, my, my + 1) for qx in (mx - 1, mx, mx + 1)
                                       if (qy, qx) != (my, mx) and 0 <= qy < Hh and 0 <= qx < Ww and dis[qy, qx] >= 0 and
                                       not traps[qy, qx] and agent.glyphs[qy, qx] not in G.BOULDER)
                        if cands:
                            sides[tk] = sides.get(tk, 0) + 1
                            _, qy, qx = cands[0]
                            if sides[tk] == 1:
                                agent.log(f'SOKO BOTHACK {tag}: monster pinned at {(my, mx)}: attacking it from {(qy, qx)}')
                            if jf_config.SOKO_SIDE_HOLD and getattr(self, '_bh_side_fight', None) is None:
                                self._bh_side_fight = (key, (qy, qx), (my, mx), agent.blstats.time)
                            try:
                                if (agent.blstats.y, agent.blstats.x) != (qy, qx):
                                    agent.go_to(qy, qx)
                                else:
                                    with agent.atom_operation():
                                        agent.step(A.Command.FIGHT)
                                        agent.direction(agent.calc_direction(qy, qx, my, mx))
                            except (AgentPanic, AssertionError):
                                agent.search()
                            return False
                tcap = 40 if os.environ.get("JF_SOKO_KILL2") == "1" else 15
                if os.environ.get("JF_SOKO_THROW") == "1" and t - since > 20 and thrown.get(tk, 0) < tcap:
                    # a monster trapped between the boulder and the holes never leaves (soko30: 300-turn waits did
                    # not help). zap.c bhit(): a thrown object is stopped only by terrain and closed doors, so it
                    # flies over the boulder into the monster -- never striking/force bolt (breaks the boulder)
                    # (bug fix 2026-09-29) fresh inventory first: a stale 'tin opener' (thrown already) crashed the
                    # throw twice and the loop fell through to 266 turns of waiting (probe replay of seed 10286)
                    agent.inventory.items.update(force=True)
                    ammo = agent.inventory.get_best_ranged_set()[1] if not agent.character.prop.polymorph else None
                    if ammo is None:
                        ammo = agent._feye_junk()   # spare weapons, rocks
                    if ammo is None and jf_config.SOKO_PINNED_RESCUE_V3:
                        # dothrow.c:1641-1796: GEM_CLASS (1d3 dmg) and EGG (1d3 dmg) actually hit and deal
                        # damage, whereas armor & mundane tools ALWAYS miss (tmiss(), 0 dmg).
                        ammo = next((i for i in agent.inventory.items if not i.equipped and i.objs and
                                     i.shop_status != Item.UNPAID and i.category == nh.GEM_CLASS and
                                     not any(o.name in ('luckstone', 'loadstone', 'touchstone') for o in i.objs) and
                                     i.unit_weight(with_content=False) <= 15), None)
                        if ammo is None and t - since > 250:
                            ammo = next((i for i in agent.inventory.items if not i.equipped and i.objs and
                                         i.shop_status != Item.UNPAID and i.category == nh.FOOD_CLASS and
                                         i.is_unambiguous() and i.object.name == 'egg'), None)
                    if ammo is None and os.environ.get("JF_SOKO_JUNK") == "1":
                        # (ours) JF_SOKO_JUNK (pf 216: 47 of 98 Sokoban games lost a level to a monster pinned behind
                        # a boulder -- makemon.c: made in Sokoban, it knows the holes and never leaves; most had
                        # nothing left to throw): dothrow.c -- any object can be thrown, a non-weapon hits for
                        # rnd(2). Spare armour and mundane tools only; never food, wands, scrolls, potions, rings,
                        # amulets, containers, unknown or magic tools.
                        junk_tools = ('skeleton key', 'lock pick', 'credit card', 'tin opener', 'leash', 'wax candle',
                                      'tallow candle', 'expensive camera', 'tinning kit', 'can of grease')
                        # (2026-09-29) unidentified candles are junk either way (wax or tallow), and a second unicorn
                        # horn is a d12 missile (objects.c: weight 20) -- seed 10286 carried 7 candles and 2 horns
                        # and waited 266 turns behind a cave spider hidden under a mimic corpse
                        horns = [i for i in agent.inventory.items if i.objs and i.is_unambiguous() and
                                 i.object.name == 'unicorn horn' and i.status != Item.CURSED]
                        ammo = next((i for i in agent.inventory.items if not i.equipped and i.objs and
                                     i.shop_status != Item.UNPAID and i.category == nh.TOOL_CLASS and
                                     all(o.name in ('wax candle', 'tallow candle') for o in i.objs)), None)
                        if ammo is None and len(horns) > 1:
                            ammo = next((i for i in horns if not i.equipped), None)
                        ammo = ammo or next((i for i in agent.inventory.items if not i.equipped and i.objs and
                                     i.shop_status != Item.UNPAID and i.is_unambiguous() and
                                     ((i.category == nh.ARMOR_CLASS and i.status != Item.CURSED and
                                       # (2026-09-30) never our own good gear: dev131 s10295 threw its +3 small shield
                                       'shield' not in i.text and not re.search(r'\+[1-9]', i.text)) or
                                      (i.category == nh.TOOL_CLASS and i.object.name in junk_tools)) and
                                     # dothrow.c: range = Str/2 - weight/40 (min 1): heavy armour lands on the
                                     # boulder's square, so only what flies 3+ squares
                                     i.unit_weight() <= 120), None)
                    peaceful = self._soko_peek(by - 1 + uy, bx + ux) if thrown.get(tk, 0) == 0 else None
                    if peaceful == 'white unicorn':
                        thrown[tk] = 99   # NetHack wiki: killing a coaligned unicorn is a big Luck penalty
                    if peaceful not in (None, 'nothing'):
                        try:
                            pm = MON.permonst(MON.from_name(peaceful))
                            gy2, gx2 = by - 1 + uy, bx + ux
                            if agent.monster_tracker.peaceful_monster_mask[gy2, gx2]:
                                thrown[tk] = 99   # peaceful: never throw at it
                        except Exception:
                            pass
                    # (ours) or a ray wand: zap.c dobuzz() is stopped only by terrain, so a ray passes the boulder
                    # and leaves it alone. Rays bounce back down the corridor: cold is safe for a Valkyrie (born
                    # cold resistant); fire/lightning/magic missile only at 60%+ HP; never death or sleep, and
                    # never striking/polymorph/teleportation/make invisible (they break/change/move the boulder)
                    zapped = self.__dict__.setdefault('_bh_zapped', {})
                    bl = agent.blstats
                    ok_names = ['cold'] + (['fire', 'lightning', 'magic missile']
                                           if bl.hitpoints >= 0.6 * bl.max_hitpoints else [])
                    kill2 = os.environ.get("JF_SOKO_KILL2") == "1"
                    if kill2:
                        # (ours) JF_SOKO_KILL2 (trace1: every zap said 'Nothing happens' -- empty wands were
                        # re-zapped): skip wands known empty, and accept an engrave-tested wand whose remaining
                        # possibilities are all safe rays
                        def _ok_wand(i):
                            if not i.is_wand() or not i.objs or agent.inventory.is_known_empty(i) or \
                                    i.comment == 'EMPT' or not all(o.name in ok_names for o in i.objs):
                                return False
                            return i.is_offensive_usable_wand() if len(i.objs) == 1 else \
                                not (i.uses and ':' in i.uses and i.uses.split(':')[1].isdigit() and
                                     int(i.uses.split(':')[1]) <= 0)
                        wand = next((i for i in agent.inventory.items if _ok_wand(i)), None)
                    else:
                        # (bug fix 2026-09-29) never an empty wand: 'Nothing happens' x4 on seed 10286 (probe replay)
                        wand = next((i for i in agent.inventory.items if i.is_wand() and len(i.objs) == 1 and
                                     i.objs[0].name in ok_names and i.is_offensive_usable_wand() and
                                     not agent.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
                    if kill2 and wand is None and ammo is None and thrown.get(tk, 0) < 99 and \
                            agent.can_engrave() and not agent.character.prop.blind:
                        # (ours) JF_SOKO_KILL2 (trace2: the no-ammo games carried 1-5 unidentified wands): engrave-
                        # test one here -- engrave.c identifies fire/lightning/digging and narrows cold ('ice
                        # cubes'), magic missile ('bullet holes'), sleep/death, striking. Never zapped blind.
                        from .castle_power import _untested_wands
                        tested = self.__dict__.setdefault('_bh_etested', set())
                        cand = [w for w in _untested_wands(agent) if w.glyphs[0] not in tested]
                        if cand:
                            w = cand[0]
                            tested.add(w.glyphs[0])
                            im = agent.inventory.item_manager
                            try:
                                with agent.atom_operation():
                                    types = agent.inventory._engrave_single_wand(w)
                                if types is not None:
                                    im._glyph_to_possible_wand_types[w.glyphs[0]] = types
                                    im._already_engraved_glyphs.add(w.glyphs[0])
                                    im.possible_objects_from_glyph(w.glyphs[0])
                                agent.inventory.items.update(force=True)
                                agent.log(f'SOKO BOTHACK {tag}: monster behind the boulder: engrave-tested '
                                          f'{w.text!r}: {None if types is None else [o.name for o in types]}')
                            except (AgentPanic, AssertionError) as e:
                                agent.log(f'SOKO BOTHACK {tag}: engrave test of {w.text!r} failed: {e}')
                            return False
                    zcap = 12 if kill2 else 4
                    if wand is None and (tk, 'wlog') not in zapped:
                        zapped[(tk, 'wlog')] = 1
                        agent.log(f'SOKO BOTHACK {tag}: no wand to zap over the boulder: ' + '; '.join(
                            f'{i.text} objs={[o.name for o in i.objs][:3]} ray={i.is_offensive_usable_wand()} '
                            f'empty={agent.inventory.is_known_empty(i)} c={i.comment!r}'
                            for i in agent.inventory.items if i.is_wand()) + f' ok={ok_names} thrown={thrown.get(tk, 0)}')
                    if wand is not None and zapped.get(tk, 0) < zcap and thrown.get(tk, 0) < 99:
                        zapped[tk] = zapped.get(tk, 0) + 1
                        agent.log(f'SOKO BOTHACK {tag}: monster behind the boulder at {(bx + ux, by + uy)}: zapping '
                                  f'{wand.text!r} over it ({zapped[tk]})')
                        try:
                            agent.zap(wand, agent.calc_direction(ay - 1, ax, by - 1, bx))
                        except AgentPanic:
                            pass
                        self._bh_trace('zap', ax, ay, bx, by, ux, uy)
                        return False
                    if ammo is not None and thrown.get(tk, 0) < tcap:
                        thrown[tk] = thrown.get(tk, 0) + 1
                        agent.log(f'SOKO BOTHACK {tag}: monster behind the boulder at {(bx + ux, by + uy)}: throwing '
                                  f'{ammo.text!r} over it ({thrown[tk]})')
                        try:
                            agent.fire(ammo, agent.calc_direction(ay - 1, ax, by - 1, bx))
                        except AgentPanic:
                            pass
                        except AssertionError:
                            # a stale inventory entry after the previous throw (trace1 s10010)
                            if not kill2:
                                raise
                            agent.inventory.items.update(force=True)
                        self._bh_trace('throw', ax, ay, bx, by, ux, uy)
                        return False
                if os.environ.get("JF_GEMINI_STUCK") == "1" and t - since > 40:
                    r = self._gemini_pinned(tag, tk, ax, ay, bx, by, ux, uy, t, since)
                    if r is not None:
                        return r
                self._bh_trace('wait', ax, ay, bx, by, ux, uy)
                if preparation is not None and thrown.get(tk, 0) < 99:
                    proposal = preparation.propose((ay - 1, ax), (by - 1, bx),
                                                   t - since, tcap - thrown.get(tk, 0))
                    if proposal is not None:
                        preparation.start(proposal)
                        preparation.advance()
                        return False
                if os.environ.get("JF_SOKO_DIGBREAK") == "1" and t - since > 60 and \
                        (thrown.get(tk, 0) >= tcap or not (agent.inventory.get_best_ranged_set()[1] or
                                                            agent._feye_junk())):
                    r = self._soko_dig_break(ax, ay, bx, by, tag)
                    if r is not None:
                        return r
                if t - since > 300 and not (getattr(self, '_dig_waiting', False) and t - since < 1000) and \
                        t >= getattr(self, '_gem_wait_until', -1):
                    if jf_config.SOKO_RECOVER:
                        # (2026-09-29) a monster pinned past the boulder never leaves (makemon.c: it knows the holes):
                        # plan the whole board around its square before dropping the level (spare boulders, another
                        # order); the level stays in solver mode (the table would retry this very push)
                        blk = (int(by + uy - 1), int(bx + ux))
                        lv.__dict__.setdefault('soko_blocks', set()).add(blk)
                        self.__dict__.setdefault('_soko_recover_mode', set()).add(lv.key())
                        agent.log(f'SOKO pinned monster at {blk} for {t - since} turns: whole-board plan around it')
                        r = self._soko_endgame_push()
                        if r is not None:
                            return r
                        self._soko_recover_mode.discard(lv.key())
                    if jf_config.SOKO_PINNED_RESCUE_V3 and thrown.get(tk, 0) < 99:
                        rescued = self._soko_pinned_rescue_v3(
                            tk, ax, ay, bx, by, tag, t, since, tcap, thrown, preparation
                        )
                        if rescued is not None:
                            return rescued
                    if (jf_config.SOKO_PINNED_SCAVENGE_V2 and preparation is not None
                            and thrown.get(tk, 0) < tcap):
                        lr_trips = self.__dict__.setdefault('_soko_lr_scavenge_trips', {})
                        if lr_trips.get(tk, 0) < 6:
                            proposal = preparation.propose(
                                (ay - 1, ax), (by - 1, bx),
                                t - since, tcap - thrown.get(tk, 0),
                                last_resort=True,
                            )
                            if proposal is not None:
                                lr_trips[tk] = lr_trips.get(tk, 0) + 1
                                agent.log(
                                    f'SOKO_PINNED_SCAVENGE_V2 rescuing drop ({lr_trips[tk]}/6): '
                                    f'fetching {proposal["supply_name"]} at {proposal["corner"]}'
                                )
                                preparation.start(proposal)
                                preparation.advance()
                                return False
                    self._last_soko_blocked_push = (lv.key(), ax, ay, bx, by, tag)
                    self._soko_drop(f'BotHack {tag} n={n}: move {(ax, ay)}->{(bx, by)} blocked for 300 turns')
            self._soko_last_push_t = agent.blstats.time
            return False
        agent.log(f'SOKO BOTHACK {tag}: no more moves for {n} boulders')
        if ((jf_config.SOKO_TABLE_EXHAUST_RECOVER or jf_config.SOKO_EXHAUST_ZAPPER_AND_ELB3_V1)
                and os.environ.get('JF_SOKO_ENDGAME') == '1'
                and ((len(real_b) <= 22) if (jf_config.SOKO_FULL_BOARD_SOLVER_V1 and jf_config.DET_SOKO) else (n <= jf_config.SOKO_OFFTABLE_MAX_BOULDERS))):
            # BotHack sokoban.clj:335 only logs table exhaustion; our drop is
            # not proof that the board is dead. NetHack3.6.7 hack.c:225-243
            # removes a hole and boulder only on an actual filling push.
            # Recorded042 exhausted this table two native pushes from filling
            # its last hole. Reuse bounded recovery and its refusal caches;
            # retain ownership so a changed table count cannot steal its plan.
            recovered = self._soko_endgame_push()
            if recovered is not None:
                self.__dict__.setdefault('_soko_recover_mode', set()).add(key)
                agent.log(f'SOKO table exhausted: native recovery owns {key}')
                return recovered
        self._soko_drop(f'BotHack {tag}: no more moves for {n} boulders')

    def _try_soko_early_monster_bypass(self, lv, beyond_sq, since_dt):
        """Bounded 25k-expansion probe to bypass a monster-blocked push using spare boulders/alternate order."""
        agent = self.agent
        H, W = lv.walkable.shape
        if not (0 <= beyond_sq[0] < H and 0 <= beyond_sq[1] < W):
            return None
        if jf_config.SOKO_NETHACK_MEMORY:
            agent._soko_terrain_refresh(lv, push_boundary=True)
        holes0 = frozenset((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.TRAPS).nonzero()))
        holes0 = holes0 | frozenset(getattr(lv, 'soko_holes', ()))
        if jf_config.SOKO_OFFICIAL_FLOOR:
            oholes = self._soko_clear_phantoms(lv)
            if oholes is not None:
                holes0 = holes0 & oholes
        bmap = self.soko_boulders() if os.environ.get("JF_SOKO_GUARD") == "1" else utils.isin(agent.glyphs, G.BOULDER)
        B0 = frozenset((int(y), int(x)) for y, x in zip(*bmap.nonzero()))
        holes0 = holes0 - B0
        if not holes0 or beyond_sq in B0 or beyond_sq in holes0:
            return None
        floor = lv.walkable.copy()
        if jf_config.SOKO_BFS_FLOOR:
            agent.bfs()
            bw = getattr(agent, '_bfs_walkable', None)
            if bw is not None and bw.shape == floor.shape:
                floor = (bw | (lv.walkable & utils.isin(agent.glyphs, G.MONS))).copy()
        for (y, x) in B0 | holes0:
            floor[y, x] = True
        if jf_config.SOKO_OFFICIAL_FLOOR:
            _, off, _, _ = self._soko_official_match(lv)
            if off is not None:
                unseen = off & (lv.objects == -1)
                floor |= unseen
        mons_now = utils.isin(agent.glyphs, G.MONS)
        blockers = (
            frozenset((sy, sx) for (sy, sx) in getattr(lv, 'sessile', {})
                      if 0 <= sy < H and 0 <= sx < W and mons_now[sy, sx]
                      and MON.permonst(agent.glyphs[sy, sx]).mname not in self._SOKO_MELEE_OK)
            | frozenset(getattr(lv, 'soko_blocks', ()))
            | {beyond_sq}
        )
        static_recovery_floor = floor.copy()
        for (sy, sx) in blockers:
            if (sy, sx) not in B0 and (sy, sx) not in holes0:
                floor[sy, sx] = False
        for (sy, sx) in (set(getattr(lv, 'soko_unreach_blocks', ())) | set(getattr(lv, 'soko_blocks', ())) | {beyond_sq}):
            if (sy, sx) not in B0 and (sy, sx) not in holes0:
                static_recovery_floor[sy, sx] = False
        doors = utils.isin(lv.objects, G.DOORS) | lv.intact_doors
        P0 = (int(agent.blstats.y), int(agent.blstats.x))
        cells = lambda gl: set((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, gl).nonzero()))
        from . import soko_recover
        plan = soko_recover.solve(
            floor, lv.objects, doors, utils.isin(lv.objects, G.DOOR_CLOSED), B0, holes0,
            P0, cells(G.STAIR_UP), cells(G.STAIR_DOWN), lv.key(),
            min(5.0, float(jf_config.SOKO_RECOVER_SECONDS)), agent.log,
            allow_retry=False, static_floor=static_recovery_floor,
            temporary_obstructions=blockers, max_expansions_override=25_000,
        )
        if not plan or plan == 'RETRY' or (B0, holes0) not in plan:
            return None
        lv.soko_blocks_key = (len(B0), len(holes0))
        lv.__dict__.setdefault('soko_blocks', set()).add(beyond_sq)
        self.__dict__.setdefault('_soko_recover_mode', set()).add(lv.key())
        self.__dict__.setdefault('_endgame_plan', {})[(lv.key(), False)] = plan
        agent.log(f'SOKO_FULL_BOARD early bypass around monster at {beyond_sq} after {since_dt}t')
        return self._soko_endgame_push()

    def _soko_41_earth_scroll(self):
        agent = self.agent
        bag_earth = (
            jf_config.SOKO_DROP_KILLER_V4 or jf_config.SOKO_DROP_ONLY_RESCUE_V5
            or jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1
        )
        src = flatten_items(agent.inventory.items) if bag_earth else agent.inventory.items
        return next((i for i in src
                     if i.category == nh.SCROLL_CLASS and i.is_unambiguous()
                     and i.object.name == 'earth' and i.shop_status == Item.NOT_SHOP
                     and i.count > 0), None)

    def _soko_41_earth_scroll_count(self):
        agent = self.agent
        bag_earth = (
            jf_config.SOKO_DROP_KILLER_V4 or jf_config.SOKO_DROP_ONLY_RESCUE_V5
            or jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1
        )
        src = flatten_items(agent.inventory.items) if bag_earth else agent.inventory.items
        return sum(int(i.count) for i in src
                   if i.category == nh.SCROLL_CLASS and i.is_unambiguous()
                   and i.object.name == 'earth' and i.shop_status == Item.NOT_SHOP
                   and i.count > 0)

    def _soko_41_cut_hole_info(self, lv):
        """SOKO_41_HOLE_RESCUE_V1: admit rescue ONLY on a solved 4:1 board where a single
        monster-dug S_hole on the 1-wide east corridor (x=50) or zoo doorway (x=49) cuts off
        all unwalked prize closets, AND an exit-safe post-prize return method exists."""
        agent = self.agent
        bl = agent.blstats
        if lv.key() != (Level.SOKOBAN, 1):
            return None
        if (bl.hunger_state >= Hunger.WEAK
                or agent.character.prop.blind or agent.character.prop.hallu
                or agent.character.prop.polymorph
                or (not jf_config.SOKO_EARTH_RESCUE_FIX_V1 and bl.time < getattr(agent, '_luck_penalty_until', -1))):
            return None
        # Never incur -1 Luck while carrying an unidentified gray stone (potential luckstone),
        # unless already rescuing a 4:1 drop (matching SOKO_DROP_RESCUE_V3 dk4_is_top).
        if not jf_config.SOKO_EARTH_RESCUE_FIX_V1 and any(
                i.objs and i.category == nh.GEM_CLASS
                and any(o.name in ('luckstone', 'loadstone', 'touchstone', 'flint') for o in i.objs)
                and not (i.is_unambiguous() and i.object.name in ('touchstone', 'flint'))
                for i in agent.inventory.items):
            return None
        try:
            agent._soko_terrain_refresh(lv, push_boundary=True)
        except (AgentPanic, AssertionError):
            pass
        oholes = self._soko_official_match(lv)[3]
        if oholes is None:
            return None
        traps = utils.isin(lv.objects, G.TRAPS)
        soko_holes = set(getattr(lv, 'soko_holes', ()))
        traps_set = {(int(y), int(x)) for y, x in zip(*traps.nonzero())}
        all_fillable = {q for q in (traps_set | soko_holes)
                        if lv.objects[q] in self._SOKO_FILLABLE or q in soko_holes}
        extra = all_fillable - oholes
        # All official puzzle holes must already be filled for legacy east/doorway rescue,
        # OR under SOKO_NORTH_HOLE_AND_PRAY_ELB_V1 a single remaining deadlocked hole on 4:1
        # (including a sergeant-dug or 1-left hole on the 1-wide north corridor) may be rescued.
        oholes_open = any(traps[q] for q in oholes) or bool(soko_holes & oholes)
        cut_holes = [] if oholes_open else sorted(q for q in extra if q[1] in (49, 50) and 4 <= q[0] <= 19)
        north_mode = False
        need_scrolls = 1
        if len(cut_holes) == 1:
            hole = cut_holes[0]
        elif jf_config.SOKO_NORTH_HOLE_AND_PRAY_ELB_V1 and len(all_fillable) == 1:
            h0 = next(iter(all_fillable))
            hy0, hx0 = h0
            hh, ww = lv.objects.shape
            is_north_corr = (
                1 <= hy0 <= 5 and 2 <= hx0 < ww
                and lv.objects[hy0 - 1, hx0] in G.WALL
                and lv.objects[hy0 + 1, hx0] in G.WALL
                and lv.objects[hy0, hx0 - 1] not in G.WALL
                and not traps[hy0, hx0 - 1]
            )
            if jf_config.SOKO_EARTH_RESCUE_FIX_V1 and is_north_corr:
                # Check north corridor FIRST so soko-4a's final official hole at (4, 49)
                # stands at reachable (4, 48) instead of unreachable (4, 50) past the hole!
                hole = h0
                north_mode = True
            elif hx0 in (49, 50) and 4 <= hy0 <= 19:
                hole = h0
            elif (1 <= hy0 <= 6 and 2 <= hx0 < ww
                  and lv.objects[hy0 - 1, hx0] in G.WALL
                  and lv.objects[hy0 + 1, hx0] in G.WALL
                  and lv.objects[hy0, hx0 - 1] not in G.WALL
                  and not traps[hy0, hx0 - 1]):
                hole = h0
                north_mode = True
            else:
                return None
        elif (jf_config.SOKO_COMBAT_AND_RESCUE_V2 and jf_config.SOKO_NORTH_HOLE_AND_PRAY_ELB_V1
              and len(all_fillable) == 2):
            h0, h1 = sorted(all_fillable)
            hy0, hx0 = h0
            hy1, hx1 = h1
            hh, ww = lv.objects.shape
            if (hy0 == hy1 and hx1 == hx0 + 1 and 1 <= hy0 <= 6 and 2 <= hx0 < ww - 1
                    and lv.objects[hy0 - 1, hx0] in G.WALL and lv.objects[hy0 + 1, hx0] in G.WALL
                    and lv.objects[hy1 - 1, hx1] in G.WALL and lv.objects[hy1 + 1, hx1] in G.WALL
                    and lv.objects[hy0, hx0 - 1] not in G.WALL and not traps[hy0, hx0 - 1]):
                hole = h0
                north_mode = True
                need_scrolls = 2
            else:
                return None
        else:
            if jf_config.SOKO_DROP_ELIM_V12_CLEAN and (self._bt_pick() is not None or self._bt_strike() is not None):
                # General 0-1 BFS over fillable holes to find 1-2 corridor cut-holes separating
                # hero from any unwalked 4:1 prize closet, ignoring irrelevant puzzle-room holes.
                tag_v12 = self.__dict__.get('_bh_tags', {}).get(lv.key())
                prize_v12 = self._BT_PRIZE.get(tag_v12, [])
                walked_v12 = self.__dict__.get('_bh_prize_walked', set())
                left_v12 = {(row - 1, x) for (x, row) in prize_v12 if (x, row) not in walked_v12}
                if left_v12:
                    from collections import deque
                    walls_v12 = (utils.isin(lv.objects, G.WALL | G.BARS | G.DOOR_CLOSED)
                                 | utils.isin(agent.glyphs, G.WALL | G.BARS))
                    hh_v, ww_v = walls_v12.shape
                    start_v = (int(bl.y), int(bl.x))
                    dist_v = {start_v: 0}
                    prev_v = {start_v: None}
                    q_v = deque([start_v])
                    goal_v = None
                    while q_v:
                        cv = q_v.popleft()
                        if cv in left_v12:
                            goal_v = cv
                            break
                        d0v = dist_v[cv]
                        for dyv, dxv in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nyv, nxv = cv[0] + dyv, cv[1] + dxv
                            if not (0 <= nyv < hh_v and 0 <= nxv < ww_v) or walls_v12[nyv, nxv]:
                                continue
                            wv = 1 if (nyv, nxv) in all_fillable else 0
                            ndv = d0v + wv
                            if ndv > 2:
                                continue
                            nv = (nyv, nxv)
                            if ndv < dist_v.get(nv, 10**9):
                                dist_v[nv] = ndv
                                prev_v[nv] = cv
                                if wv == 0:
                                    q_v.appendleft(nv)
                                else:
                                    q_v.append(nv)
                    if goal_v is not None and dist_v[goal_v] in (1, 2):
                        # Reconstruct path start -> goal and pick the FIRST fillable hole on it.
                        path_v = []
                        cv = goal_v
                        while cv is not None:
                            path_v.append(cv)
                            cv = prev_v[cv]
                        path_v.reverse()
                        path_holes = [p for p in path_v if p in all_fillable]
                        if path_holes:
                            h0 = path_holes[0]
                            hy0, hx0 = h0
                            is_nc = (
                                1 <= hy0 <= 6 and 2 <= hx0 < ww_v
                                and lv.objects[hy0 - 1, hx0] in G.WALL
                                and lv.objects[hy0 + 1, hx0] in G.WALL
                                and lv.objects[hy0, hx0 - 1] not in G.WALL
                                and not traps[hy0, hx0 - 1]
                            )
                            if is_nc:
                                hole = h0
                                north_mode = True
                                need_scrolls = len(path_holes)
                            elif hx0 in (49, 50) and 4 <= hy0 <= 19:
                                hole = h0
                                north_mode = False
                                need_scrolls = len(path_holes)
                            else:
                                return None
                        else:
                            return None
                    else:
                        return None
                else:
                    return None
            else:
                return None
        if self._soko_bt_min_boulders() is not None:
            return None
        hy, hx = hole
        if north_mode:
            stance = (hy, hx - 1)
            step_dir = (0, 1)
        elif hx == 50:
            stance = (hy - 1, 50)
            step_dir = (1, 0)
        else:
            stance = (hy, 50)
            step_dir = (0, -1)
        if not (0 <= stance[0] < lv.objects.shape[0] and 0 <= stance[1] < lv.objects.shape[1]):
            return None
        if lv.objects[stance] in G.WALL or traps[stance]:
            return None
        if north_mode and int(agent.bfs()[stance]) < 0:
            return None
        # Mandatory exit-safety precondition so full games never softlock in the zoo.
        scroll = self._soko_41_earth_scroll()
        _inv_cut = flatten_items(agent.inventory.items) if jf_config.SOKO_DROP_ELIM_V8 else agent.inventory.items
        exit_mode = None
        if self._bt_pick() is not None:
            exit_mode = 'pick'
        elif any(i.is_wand() and i.is_unambiguous() and i.object.name == 'striking'
                 and i.status != Item.CURSED and not agent.inventory.is_known_empty(i)
                 and i.comment != 'EMPT' for i in _inv_cut):
            exit_mode = 'striking'
        elif (not jf_config.SOKO_EARTH_RESCUE_FIX_V1
              and any(i.is_wand() and i.is_unambiguous() and i.object.name == 'digging'
                      and i.status != Item.CURSED and not agent.inventory.is_known_empty(i)
                      and i.comment != 'EMPT' for i in _inv_cut)):
            exit_mode = 'dig_wand'
        elif any(q != hole and q[1] <= 48 for q in extra):
            exit_mode = 'zoo_hole'
        elif scroll is not None and scroll.status == Item.CURSED:
            exit_mode = 'cursed_earth'
        elif (jf_config.SOKO_DROP_ELIM_V8 and not north_mode
              and hx == 49 and stance == (hy, 50)
              and hy >= 2 and lv.objects[hy - 1, 50] not in G.WALL):
            exit_mode = 'corridor_plug'
        elif (jf_config.SOKO_EARTH_RESCUE_FIX_V1 and north_mode and need_scrolls == 1
              and hx >= 4
              and lv.objects[hy, hx - 2] not in G.WALL
              and lv.objects[hy, hx - 3] not in G.WALL
              and not self.soko_boulders()[hy, hx - 3]):
            # After reading scroll of earth at (hy, hx-1), the boulder on (hy, hx) plugs the hole
            # and the boulder on (hy, hx-2) can be pushed back west from (hy, hx-1) to exit!
            exit_mode = 'north_push_back'
        if exit_mode is None:
            return None
        if need_scrolls > 1 and exit_mode not in ('pick', 'striking', 'dig_wand'):
            return None
        have_scrolls = self._soko_41_earth_scroll_count()
        phase = 'plug' if have_scrolls >= need_scrolls else 'fetch_44'
        return dict(
            hole=hole, stance=stance, step_dir=step_dir, exit_mode=exit_mode,
            phase=phase, started=int(bl.time), tries=0, checked_cells=[],
            need_scrolls=need_scrolls,
        )

    def _soko_41_hole_rescue_should_act(self):
        job = getattr(self, '_soko_hole_rescue', None)
        if job is None:
            return False
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        max_dt_hr = 3500 if jf_config.SOKO_DROP_ELIM_V11 else 2000
        max_tries_hr = 1200 if jf_config.SOKO_DROP_ELIM_V11 else 600
        if (lv.dungeon_number != Level.SOKOBAN
                or bl.time - job['started'] > max_dt_hr
                or job['tries'] > max_tries_hr):
            agent.log(f'SOKO_41_HOLE_RESCUE_V1 aborted (lv={lv.key()}, dt={bl.time - job["started"]}, tries={job["tries"]})')
            _ab_phase = job.get('phase')
            self._soko_hole_rescue = None
            _hr_aborts = int(getattr(self, '_soko_hole_rescue_aborts', 0)) + 1
            self._soko_hole_rescue_aborts = _hr_aborts
            if (not (jf_config.SOKO_DROP_ELIM_V11 and self._soko_41_earth_scroll_count() >= 1)
                    or (jf_config.SOKO_DROP_ELIM_V12_CLEAN and (_ab_phase == 'plug' or _hr_aborts >= 2))):
                self._soko_hole_rescue_failed = True
            return False
        if bl.hunger_state >= Hunger.WEAK:
            return False
        # Let combat clear nearby monsters before reading earth on the target level.
        tgt_lv = tuple(job.get('target_lv', (Level.SOKOBAN, 1)))
        if job['phase'] == 'plug' and lv.key() == tgt_lv:
            if agent.hostile_near(3):
                return False
            sy, sx = job['stance']
            if (int(bl.y), int(bl.x)) == (sy, sx):
                h, w = agent.glyphs.shape
                for yy in range(max(0, sy - 3), min(h, sy + 4)):
                    for xx in range(max(0, sx - 3), min(w, sx + 4)):
                        if (yy, xx) == (sy, sx):
                            continue
                        g = int(agent.glyphs[yy, xx])
                        if nh.glyph_is_monster(g) or g in G.INVISIBLE_MON:
                            return False
        return True

    def _soko_41_hole_rescue_step(self):
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        job = self._soko_hole_rescue
        job['tries'] += 1

        def _abort(why):
            agent.log(f'SOKO_41_HOLE_RESCUE_V1 failed: {why}')
            self._soko_hole_rescue = None
            self._soko_hole_rescue_failed = True

        if job['phase'] == 'fetch_44':
            need_s = job.get('need_scrolls', 1)
            if self._soko_41_earth_scroll_count() >= need_s:
                job['phase'] = 'return_41'
                if jf_config.SOKO_DROP_ELIM_V11:
                    job['tries'] = 0
                return
            if lv.key() != (Level.SOKOBAN, 4):
                downs = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_DOWN).nonzero())]
                if not downs:
                    _abort(f'no down stairs on {lv.key()}')
                    return
                dis = agent.bfs()
                reach = [q for q in downs if dis[q] >= 0]
                if not reach:
                    job['unreach'] = job.get('unreach', 0) + 1
                    if (jf_config.SOKO_DROP_ELIM_V8 or jf_config.SOKO_DROP_ELIM_V11) and job['unreach'] >= 3:
                        if (agent._soko_break_boulder_toward_stairs(lv, downs)
                                or agent._soko_clear_monster_toward_stairs(lv, downs)
                                or (jf_config.SOKO_DROP_ELIM_V11 and self._soko_clear_path_blocker(downs[0]))):
                            job['unreach'] = 0
                            return
                    if (jf_config.SOKO_EARTH_RESCUE_FIX_V1
                            and lv.key() in (
                                ((Level.SOKOBAN, 1), (Level.SOKOBAN, 2), (Level.SOKOBAN, 3))
                                if jf_config.SOKO_DROP_ELIM_V12_CLEAN
                                else ((Level.SOKOBAN, 2), (Level.SOKOBAN, 3))
                            )
                            and job['unreach'] >= 4):
                        # NetHack 3.6.7 trap.c:458-489: a Sokoban hole on 4:2/4:3 drops directly
                        # to the next floor down toward 4:4 (fixes 975200018, 975200121).
                        holes_d = (
                            {(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.TRAPS).nonzero())}
                            | set(getattr(lv, 'soko_holes', ()))
                        )
                        best_h = None
                        hh_, ww_ = dis.shape
                        for hy_, hx_ in sorted(holes_d):
                            for ddy_, ddx_ in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                sy_, sx_ = hy_ + ddy_, hx_ + ddx_
                                if 0 <= sy_ < hh_ and 0 <= sx_ < ww_ and int(dis[sy_, sx_]) >= 0:
                                    cand_h = (int(dis[sy_, sx_]), sy_, sx_, hy_, hx_)
                                    if best_h is None or cand_h < best_h:
                                        best_h = cand_h
                        if best_h is not None:
                            _, sy_, sx_, hy_, hx_ = best_h
                            try:
                                if (int(bl.y), int(bl.x)) != (sy_, sx_):
                                    agent.go_to(sy_, sx_)
                                if (int(bl.y), int(bl.x)) == (sy_, sx_):
                                    agent.log(f'SOKO_41_HOLE_RESCUE_V1 fetch_44 dropping via Sokoban hole {(hy_, hx_)} on {lv.key()}')
                                    agent.direction(agent.calc_direction(sy_, sx_, hy_, hx_))
                                    job['unreach'] = 0
                            except (AgentPanic, AssertionError):
                                agent.search()
                            return
                    if job['unreach'] > 25:
                        _abort(f'down stairs unreachable on {lv.key()}')
                        return
                    agent.search()
                    return
                job['unreach'] = 0
                target = min(reach, key=lambda q: int(dis[q]))
                try:
                    if (int(bl.y), int(bl.x)) != target:
                        agent.go_to(*target)
                    if (int(bl.y), int(bl.x)) == target:
                        agent.move('>')
                except (AgentPanic, AssertionError):
                    agent.search()
                return
            # On 4:4: walk to untouched soko_fixed_items.EARTH_CELLS and validate via certificate().
            from .soko_fixed_items import EARTH_CELLS, certificate
            from .soko_maps import exact_wall_layout
            from .item_id import learn_names
            walls = utils.isin(lv.objects, G.WALL)
            layout = exact_wall_layout(walls, 4)
            if layout not in EARTH_CELLS:
                _abort(f'unrecognized 4:4 layout {layout!r}')
                return
            ys, xs = walls.nonzero()
            offset = (int(ys.min()), int(xs.min()))
            cells = [(offset[0] + cy, offset[1] + cx) for cy, cx in EARTH_CELLS[layout]]
            todo = [c for c in cells if list(c) not in job['checked_cells']]
            if not todo:
                if jf_config.SOKO_DROP_ELIM_V11:
                    # Fallback: check remembered floor scroll of earth anywhere reachable on 4:4 (e.g. previously picked up & dropped)
                    dis_e = agent.bfs()
                    floor_e = None
                    H_e, W_e = dis_e.shape
                    for ey_ in range(H_e):
                        for ex_ in range(W_e):
                            if dis_e[ey_, ex_] < 0 or [ey_, ex_] in job['checked_cells']:
                                continue
                            cell_its = lv.items[ey_, ex_]
                            if cell_its and any(
                                it.category == nh.SCROLL_CLASS and it.is_unambiguous()
                                and it.object.name == 'earth' and it.shop_status == Item.NOT_SHOP
                                for it in cell_its
                            ):
                                cand_e = (int(dis_e[ey_, ex_]), ey_, ex_)
                                if floor_e is None or cand_e < floor_e:
                                    floor_e = cand_e
                    if floor_e is not None:
                        _, ey_, ex_ = floor_e
                        if (int(bl.y), int(bl.x)) != (ey_, ex_):
                            try:
                                agent.go_to(ey_, ex_)
                            except (AgentPanic, AssertionError):
                                agent.search()
                            return
                        try:
                            agent.inventory.get_items_below_me()
                            e_it = next((
                                it for it in (agent.inventory.items_below_me or [])
                                if it.category == nh.SCROLL_CLASS and it.is_unambiguous()
                                and it.object.name == 'earth' and it.shop_status == Item.NOT_SHOP
                            ), None)
                            if e_it is not None and agent.inventory.items.free_slots() >= 1:
                                with agent.inventory_transaction():
                                    agent.inventory.pickup(e_it, 1)
                                agent.inventory.items.update(force=True)
                                if self._soko_41_earth_scroll_count() >= job.get('need_scrolls', 1):
                                    job['phase'] = 'return_41'
                                    job['tries'] = 0
                                    agent.log(f'SOKO_41_HOLE_RESCUE_V1 recovered floor scroll of earth at {(ey_, ex_)} on 4:4')
                                    return
                        except (AgentPanic, AssertionError):
                            pass
                        job['checked_cells'].append([ey_, ex_])
                        return
                _abort('no valid scroll of earth found on 4:4 EARTH_CELLS')
                return
            dis = agent.bfs()
            reach = [c for c in todo if dis[c] >= 0]
            if not reach:
                job['unreach'] = job.get('unreach', 0) + 1
                if job['unreach'] > 25:
                    _abort(f'4:4 EARTH_CELLS unreachable: {todo}')
                    return
                agent.search()
                return
            job['unreach'] = 0
            cell = min(reach, key=lambda c: int(dis[c]))
            if (int(bl.y), int(bl.x)) != cell:
                try:
                    agent.go_to(*cell)
                except (AgentPanic, AssertionError):
                    agent.search()
                return
            try:
                agent.inventory.get_items_below_me()
            except (AgentPanic, AssertionError):
                agent.search()
                return
            items = agent.inventory.items_below_me or []
            rows = [dict(category=i.category, glyphs=i.glyphs,
                         names=[o.name for o in i.objs]) for i in items]
            ev = certificate(layout, offset, cell, rows)
            if ev is None:
                job['checked_cells'].append(list(cell))
                agent.log(f'SOKO_41_HOLE_RESCUE_V1 4:4 {cell} did not certify as earth scroll')
                return
            scroll_item = next((i for i in items if i.category == nh.SCROLL_CLASS), None)
            if scroll_item is None:
                job['checked_cells'].append(list(cell))
                return
            if not (scroll_item.is_unambiguous() and scroll_item.object.name == 'earth'):
                learn_names(agent, scroll_item, ['earth'], 'source-bound 4:4 earth scroll for 4:1 cut-hole rescue')
            if agent.inventory.items.free_slots() < 1:
                _abort('no free inventory slot for scroll of earth')
                return
            try:
                with agent.inventory_transaction():
                    agent.inventory.pickup(scroll_item, 1)
                agent.inventory.items.update(force=True)
            except (AgentPanic, AssertionError) as e:
                _abort(f'pickup of 4:4 earth scroll failed: {e}')
                return
            job['checked_cells'].append(list(cell))
            need_s = job.get('need_scrolls', 1)
            have_s = self._soko_41_earth_scroll_count()
            if have_s >= need_s:
                tgt_lv = tuple(job.get('target_lv', (Level.SOKOBAN, 1)))
                agent.log(f'SOKO_41_HOLE_RESCUE_V1 acquired scroll of earth ({have_s}/{need_s}) at {cell} on 4:4; returning to {tgt_lv}')
                job['phase'] = 'return_41'
                if jf_config.SOKO_DROP_ELIM_V11:
                    job['tries'] = 0
            elif have_s > 0:
                agent.log(f'SOKO_41_HOLE_RESCUE_V1 acquired scroll of earth ({have_s}/{need_s}) at {cell} on 4:4; checking next cell')
            return

        tgt_lv = tuple(job.get('target_lv', (Level.SOKOBAN, 1)))
        if job['phase'] == 'return_41':
            if lv.key() == tgt_lv:
                job['phase'] = 'plug'
                if jf_config.SOKO_DROP_ELIM_V11:
                    job['tries'] = 0
                return
            ups = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP).nonzero())]
            if not ups:
                _abort(f'no up stairs on {lv.key()}')
                return
            dis = agent.bfs()
            reach = [q for q in ups if dis[q] >= 0]
            if not reach:
                job['unreach'] = job.get('unreach', 0) + 1
                if jf_config.SOKO_DROP_ELIM_V8 and job['unreach'] >= 3:
                    if agent._soko_break_boulder_toward_stairs(lv, ups) or agent._soko_clear_monster_toward_stairs(lv, ups):
                        job['unreach'] = 0
                        return
                max_unreach = 80 if (
                    jf_config.SOKO_DROP_KILLER_V4 or jf_config.SOKO_DROP_ONLY_RESCUE_V5 or jf_config.SOKO_DROP_ELIM_V7
                ) else 25
                if job['unreach'] > max_unreach:
                    if jf_config.SOKO_DROP_ELIM_V11 and self._soko_41_earth_scroll_count() >= 1:
                        # Still holding scroll of earth: yield cleanly without blacklisting so
                        # normal solve_sokoban_strategy climbs < back to tgt_lv and resumes plug!
                        agent.log(f'SOKO_41_HOLE_RESCUE_V1 yielding on temporarily unreachable up stairs on {lv.key()} (still holding earth scroll)')
                        self._soko_hole_rescue = None
                        self.__dict__.get('_soko_earth_deadlock_used', set()).discard(tgt_lv)
                        return
                    _abort(f'up stairs unreachable on {lv.key()}')
                    return
                agent.search()
                return
            job['unreach'] = 0
            target = min(reach, key=lambda q: int(dis[q]))
            try:
                if (int(bl.y), int(bl.x)) != target:
                    agent.go_to(*target)
                if (int(bl.y), int(bl.x)) == target:
                    agent.move('<')
            except (AgentPanic, AssertionError):
                agent.search()
            return

        # phase == 'plug' on tgt_lv
        if lv.key() != tgt_lv:
            job['phase'] = 'return_41'
            return
        if job.get('mode') == 'open_room':
            stance = tuple(job['stance'])
            exit_dir = tuple(job['exit_dir'])
            scroll = self._soko_41_earth_scroll()
            if scroll is None:
                _abort('scroll of earth missing before open_room read')
                return
            if (jf_config.SOKO_DROP_KILLER_V4 or jf_config.SOKO_DROP_ONLY_RESCUE_V5
                    or jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1) and not any(x is scroll for x in agent.inventory.items):
                try:
                    scroll = agent.inventory.move_to_inventory(scroll)
                except (AgentPanic, AssertionError):
                    _abort('could not take scroll of earth out of bag')
                    return
            if bl.hitpoints < max(60, int(0.75 * bl.max_hitpoints)) and bl.hunger_state < Hunger.HUNGRY:
                agent.search(5)
                return
            if (int(bl.y), int(bl.x)) != stance:
                if jf_config.SOKO_DROP_ELIM_V10 and int(agent.bfs()[stance]) < 0:
                    # Stance from before fetch_44 is now on the unreachable side of the level;
                    # dynamically recompute a reachable open-room stance on tgt_lv instead of dropping!
                    dis_r = agent.bfs()
                    H_r, W_r = lv.walkable.shape
                    bmap_r = self.soko_boulders() if os.environ.get("JF_SOKO_GUARD") == "1" else utils.isin(agent.glyphs, G.BOULDER)
                    blocked_r = (utils.isin(lv.objects, G.WALL | G.BARS | G.DOOR_CLOSED | G.STAIR_UP | G.STAIR_DOWN | G.TRAPS)
                                 | bmap_r)
                    best_o, best_rel = None, None
                    for cy_r in range(2, H_r - 2):
                        for cx_r in range(2, W_r - 2):
                            if dis_r[cy_r, cx_r] < 0 or blocked_r[cy_r, cx_r]:
                                continue
                            ed_r = None
                            for ddy_r, ddx_r in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                ny_r, nx_r = cy_r + ddy_r, cx_r + ddx_r
                                ey_r, ex_r = cy_r + 2 * ddy_r, cx_r + 2 * ddx_r
                                if (0 <= ey_r < H_r and 0 <= ex_r < W_r
                                        and lv.walkable[ny_r, nx_r] and not blocked_r[ny_r, nx_r]
                                        and lv.walkable[ey_r, ex_r] and not blocked_r[ey_r, ex_r]):
                                    ed_r = (ddy_r, ddx_r)
                                    break
                            if ed_r is None:
                                continue
                            if lv.walkable[cy_r - 1:cy_r + 2, cx_r - 1:cx_r + 2].all() and not blocked_r[cy_r - 1:cy_r + 2, cx_r - 1:cx_r + 2].any():
                                cand_o = (int(dis_r[cy_r, cx_r]), cy_r, cx_r, ed_r)
                                if best_o is None or cand_o < best_o:
                                    best_o = cand_o
                            else:
                                fnb_r = int((lv.walkable[cy_r - 1:cy_r + 2, cx_r - 1:cx_r + 2] & ~blocked_r[cy_r - 1:cy_r + 2, cx_r - 1:cx_r + 2]).sum()) - 1
                                if fnb_r >= 4:
                                    cand_rr = (-fnb_r, int(dis_r[cy_r, cx_r]), cy_r, cx_r, ed_r)
                                    if best_rel is None or cand_rr < best_rel:
                                        best_rel = cand_rr
                    if best_o is None and best_rel is not None:
                        best_o = (best_rel[1], best_rel[2], best_rel[3], best_rel[4])
                    if best_o is not None:
                        _, cy_r, cx_r, ed_r = best_o
                        stance = (cy_r, cx_r)
                        exit_dir = ed_r
                        job['stance'] = stance
                        job['exit_dir'] = exit_dir
                        job['unreach'] = 0
                        agent.log(f'SOKO_DROP_ELIM_V10 recomputed reachable open_room stance={stance} exit_dir={exit_dir} on {tgt_lv}')
                try:
                    agent.go_to(*stance)
                except (AgentPanic, AssertionError):
                    job['unreach'] = job.get('unreach', 0) + 1
                    if job['unreach'] > 25:
                        _abort(f'open_room stance {stance} unreachable')
                        return
                    agent.search()
                return
            letter = agent.inventory.items.get_letter(scroll)
            agent.log(f'SOKO_DROP_RESCUE_V3 reading {scroll.text!r} at open-room {stance} on {tgt_lv} (exit_dir={exit_dir})')
            lv.soko_earth = True
            agent.add_bad_luck(1, 'open-room earth deadlock rescue')
            agent._luck_penalty_until = max(
                getattr(agent, '_luck_penalty_until', -1),
                (int(bl.time) // 600 + 1) * 600 + 2,
            )
            try:
                with agent.atom_operation():
                    agent.step(A.Command.READ)
                    agent.type_text(letter)
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO_DROP_RESCUE_V3 read interrupted: {e}')
            agent.inventory.items.update(force=True)
            # Push 1 cardinal boulder outward along exit_dir so we step free of the 3x3 ring.
            dy, dx = exit_dir
            try:
                agent.direction(agent.calc_direction(stance[0], stance[1], stance[0] + dy, stance[1] + dx))
            except (AgentPanic, AssertionError):
                pass
            try:
                agent._soko_terrain_refresh(lv, push_boundary=True)
            except (AgentPanic, AssertionError):
                pass
            for attr in ('_recover_fail', '_endgame_giveup', '_bh_offtable'):
                self.__dict__.get(attr, set()).clear()
            self.__dict__.get('_endgame_plan', {}).clear()
            self.__dict__.setdefault('_soko_recover_mode', set()).add(tgt_lv)
            self._soko_hole_rescue = None
            return
        hole = tuple(job['hole'])
        stance = tuple(job['stance'])
        try:
            agent._soko_terrain_refresh(lv, push_boundary=True)
        except (AgentPanic, AssertionError):
            pass
        if lv.objects[hole] not in self._SOKO_FILLABLE and hole not in getattr(lv, 'soko_holes', ()):
            agent.log(f'SOKO_41_HOLE_RESCUE_V1 cut hole {hole} already gone; resuming 4:1')
            self._soko_hole_rescue = None
            return
        scroll = self._soko_41_earth_scroll()
        if scroll is None:
            _abort('scroll of earth missing before plug')
            return
        if (jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 or jf_config.SOKO_DROP_ELIM_V10) and not any(x is scroll for x in agent.inventory.items):
            try:
                scroll = agent.inventory.move_to_inventory(scroll)
            except (AgentPanic, AssertionError):
                _abort('could not take scroll of earth out of bag before plug')
                return
        if bl.hitpoints < max(60, int(0.75 * bl.max_hitpoints)) and bl.hunger_state < Hunger.HUNGRY:
            agent.search(5)
            return
        if (int(bl.y), int(bl.x)) != stance:
            try:
                agent.go_to(*stance)
            except (AgentPanic, AssertionError):
                job['unreach'] = job.get('unreach', 0) + 1
                if jf_config.SOKO_DROP_ELIM_V11 and job['unreach'] % 5 == 1:
                    if self._soko_clear_path_blocker(stance):
                        return
                agent.search()
            return
        letter = agent.inventory.items.get_letter(scroll)
        agent.log(f'SOKO_41_HOLE_RESCUE_V1 reading {scroll.text!r} at {stance} to plug {hole} '
                  f'(exit_mode={job["exit_mode"]})')
        lv.soko_earth = True
        agent.add_bad_luck(1, '4:1 cut-hole earth rescue')
        agent._luck_penalty_until = max(
            getattr(agent, '_luck_penalty_until', -1),
            (int(bl.time) // 600 + 1) * 600 + 2,
        )
        try:
            with agent.atom_operation():
                agent.step(A.Command.READ)
                agent.type_text(letter)
        except (AgentPanic, AssertionError) as e:
            agent.log(f'SOKO_41_HOLE_RESCUE_V1 read interrupted: {e}')
        agent.inventory.items.update(force=True)
        try:
            agent._soko_terrain_refresh(lv, push_boundary=True)
        except (AgentPanic, AssertionError):
            pass
        plugged = lv.objects[hole] not in self._SOKO_FILLABLE and hole not in getattr(lv, 'soko_holes', ())
        if plugged:
            dy, dx = job['step_dir']
            try:
                agent.direction(agent.calc_direction(stance[0], stance[1], stance[0] + dy, stance[1] + dx))
            except (AgentPanic, AssertionError):
                pass
            lv._soko_41_earth_exit_mode = job['exit_mode']
            agent.log(f'SOKO_41_HOLE_RESCUE_V1 plugged cut hole {hole}; stepping into zoo side')
            self._soko_hole_rescue = None
        else:
            # Cursed scroll dropped 1 boulder underfoot at stance; step opposite step_dir so solver can push it in.
            try:
                dy, dx = job['step_dir']
                by, bx = (stance[0] - dy, stance[1] - dx) if jf_config.SOKO_NORTH_HOLE_AND_PRAY_ELB_V1 else (stance[0] - 1, stance[1])
                if 1 <= by < lv.objects.shape[0] and 1 <= bx < lv.objects.shape[1] and lv.objects[by, bx] not in G.WALL:
                    agent.direction(agent.calc_direction(stance[0], stance[1], by, bx))
            except (AgentPanic, AssertionError):
                pass
            agent.log(f'SOKO_41_HOLE_RESCUE_V1 hole {hole} still open after read (cursed earth); handing to solver')
            self._soko_hole_rescue = None
            self._soko_hole_rescue_failed = True

    def _soko_41_exit_after_earth(self, exit_to):
        """Post-prize exit safety on 4:1 after SOKO_41_HOLE_RESCUE_V1 plugged a cut-vertex hole."""
        from collections import deque
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        here = (int(bl.y), int(bl.x))
        # 1) Prefer breaking <=2 corridor boulders with pick-axe/mattock (same pattern as _soko_pit_walk_break_step).
        pick = self._bt_pick()
        breaks_done = getattr(lv, '_soko_41_exit_breaks', 0)
        if pick is not None and breaks_done < 2 and bl.hunger_state < Hunger.WEAK:
            walls = utils.isin(lv.objects, G.WALL) | utils.isin(agent.glyphs, G.WALL) | \
                utils.isin(lv.objects, G.BARS) | utils.isin(agent.glyphs, G.BARS)
            boulders = utils.isin(agent.glyphs, G.BOULDER)
            holes = utils.isin(lv.objects, G.TRAPS)
            passable = ~walls & ~holes
            hh, ww = passable.shape
            dist = {here: 0}
            prev = {here: None}
            q = deque([here])
            goal = None
            while q:
                c = q.popleft()
                if c in exit_to:
                    goal = c
                    break
                d0 = dist[c]
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = c[0] + dy, c[1] + dx
                    if not (0 <= ny < hh and 0 <= nx < ww) or not passable[ny, nx]:
                        continue
                    w = 1 if boulders[ny, nx] else 0
                    nd = d0 + w
                    if nd > 2 - breaks_done:
                        continue
                    n = (ny, nx)
                    if nd < dist.get(n, 10**9):
                        dist[n] = nd
                        prev[n] = c
                        (q.appendleft if w == 0 else q.append)(n)
            if goal is not None and dist[goal] >= 1:
                c = goal
                while prev[c] != here:
                    c = prev[c]
                ny, nx = c
                if not boulders[ny, nx]:
                    agent.direction(agent.calc_direction(here[0], here[1], ny, nx))
                    return False
                if (jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1) and not any(x is pick for x in agent.inventory.items):
                    try:
                        pick = agent.inventory.move_to_inventory(pick)
                        agent.inventory.items.update(force=True)
                    except (AgentPanic, AssertionError):
                        return None
                shield = agent.inventory.items.off_hand
                if pick.object.name == 'dwarvish mattock' and shield is not None and shield.is_armor() and shield.equipped:
                    agent.inventory.takeoff(shield)
                    agent.inventory.items.update(force=True)
                    pick = self._bt_pick()
                    if pick is None:
                        return None
                d = agent.calc_direction(here[0], here[1], ny, nx)
                agent.log(f'SOKO_41_HOLE_RESCUE_V1 exit breaking boulder at {(ny, nx)} with {pick.object.name}')
                try:
                    with agent.atom_operation():
                        agent.step(A.Command.APPLY)
                        agent.type_text(agent.inventory.items.get_letter(pick))
                        for _ in range(4):
                            m = agent.single_message or ''
                            if 'In what direction do you want to dig' in m:
                                agent.direction(d)
                                break
                            if 'You are now wielding' in m or '--More--' in m or agent._observation['misc'][2]:
                                agent.type_text(' ')
                            else:
                                break
                except (AgentPanic, AssertionError):
                    pass
                if agent.glyphs[ny, nx] not in G.BOULDER:
                    lv._soko_41_exit_breaks = breaks_done + 1
                    agent.add_bad_luck(1, '4:1 earth exit boulder break')
                agent.inventory.items.update(force=True)
                try:
                    agent.wield_best_melee_weapon()
                except (AgentPanic, AssertionError):
                    pass
                return False
        # 2) Wand of digging downward to drop safely to 4:2.
        dig_w = next((i for i in agent.inventory.items if i.is_wand() and i.is_unambiguous()
                      and i.object.name == 'digging' and i.status != Item.CURSED
                      and not agent.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
        if dig_w is not None:
            agent.log('SOKO_41_HOLE_RESCUE_V1 exit zapping wand of digging downward to 4:2')
            try:
                agent.zap(dig_w, '>')
            except (AgentPanic, AssertionError):
                pass
            return False
        # 3) Existing zoo-side S_hole to drop safely to 4:2.
        traps = utils.isin(lv.objects, G.TRAPS)
        zoo_holes = [(int(y), int(x)) for y, x in zip(*traps.nonzero())
                     if x <= 48 and lv.objects[y, x] in self._SOKO_FILLABLE]
        if zoo_holes:
            dis = agent.bfs()
            for hy, hx in zoo_holes:
                for ny, nx in ((hy - 1, hx), (hy + 1, hx), (hy, hx - 1), (hy, hx + 1)):
                    if 0 <= ny < dis.shape[0] and 0 <= nx < dis.shape[1] and dis[ny, nx] >= 0:
                        if here != (ny, nx):
                            agent.go_to(ny, nx)
                        else:
                            agent.log(f'SOKO_41_HOLE_RESCUE_V1 exit stepping onto zoo hole {(hy, hx)} to 4:2')
                            agent.direction(agent.calc_direction(here[0], here[1], hy, hx))
                        return False
        return None

    def _soko_pinned_rescue_v3(self, tk, ax, ay, bx, by, tag, t, since, tcap, thrown, preparation):
        """SOKO_PINNED_RESCUE_V3: tiered last-resort rescue immediately before SOKO DROP on a
        300-turn pinned blocker. Zero change to non-drop games (only invoked at t - since > 300).

        Rung 0: Extend bounded throw budget if pack still holds real ammo/gem.
        Rung 1: Zero-walk, zero-Luck underfoot pickup of return-fire weapons/gems/ray-wands.
        Rung 2: Expanded floor scavenge (covered lv.items piles, gems, floor wands) via
                ObservedAmmoPreparation(last_resort=True), zero Luck cost.
        Rung 3: Fracture an immutable wall-corner spare boulder (1 Luck, pick/mattock/striking)
                to harvest rocks when 0 floor ammo/wands remain.
        """
        from .soko_resource_preparation import _maps, corner_candidates, headroom
        agent = self.agent
        lv = agent.current_level()
        key = lv.key()
        zapped = self.__dict__.setdefault('_bh_zapped', {})
        zcap = 12 if os.environ.get("JF_SOKO_KILL2") == "1" else 4

        # Rung 0: If throw cap (tcap) was reached while pack still holds real ammo/gem,
        # grant up to 2 bounded +12 throw extensions before scavenging or breaking boulders.
        ext = self.__dict__.setdefault('_soko_v3_ext', {})
        if thrown.get(tk, 0) >= tcap and ext.get(tk, 0) < 2:
            agent.inventory.items.update(force=True)
            has_real = (
                (not agent.character.prop.polymorph and agent.inventory.get_best_ranged_set()[1] is not None)
                or agent._feye_junk() is not None
                or any(
                    not i.equipped and i.objs and i.shop_status != Item.UNPAID
                    and i.category == nh.GEM_CLASS
                    and not any(o.name in ('luckstone', 'loadstone', 'touchstone') for o in i.objs)
                    and i.unit_weight(with_content=False) <= 15
                    for i in agent.inventory.items
                )
            )
            if has_real:
                ext[tk] = ext.get(tk, 0) + 1
                thrown[tk] = max(0, tcap - 12)
                agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): extending throw budget ({ext[tk]}/2) for remaining real ammo')
                return False

        # Rung 1: Zero-walk underfoot return-fire / wand / gem pickup (0 Luck).
        uf_tries = self.__dict__.setdefault('_soko_v3_underfoot', {})
        burden = int(agent.blstats.carrying_capacity)
        if (not agent.character.prop.blind and burden in (0, 1)
                and agent.inventory.items.free_slots() >= 1
                and headroom(agent, burden) >= 1
                and uf_tries.get(tk, 0) < 4):
            try:
                agent.inventory.get_items_below_me()
            except (AgentPanic, AssertionError):
                pass
            ok_rays = ('cold', 'fire', 'lightning', 'magic missile')
            best_uf = None
            for it in (agent.inventory.items_below_me or ()):
                if it.shop_status != Item.NOT_SHOP or not it.objs:
                    continue
                wt = max(1, int(it.unit_weight(with_content=False)))
                if headroom(agent, burden) < wt:
                    continue
                prio = None
                if (it.category == nh.WAND_CLASS
                        and not agent.inventory.is_known_empty(it)
                        and it.comment != 'EMPT'
                        and not (callable(getattr(it, 'has_known_empty_charges', None))
                                 and it.has_known_empty_charges())
                        and any(o.name in ok_rays for o in it.objs)):
                    prio = 0
                elif (it.category == nh.WEAPON_CLASS
                        and all(o.name not in ('pick-axe', 'dwarvish mattock') for o in it.objs)
                        and 'Mjollnir' not in (it.text or '')
                        and wt <= 60):
                    prio = 1
                elif (it.category == nh.GEM_CLASS
                        and not any(o.name in ('luckstone', 'loadstone', 'touchstone') for o in it.objs)
                        and wt <= 15):
                    prio = 2
                if prio is not None and (best_uf is None or prio < best_uf[0]):
                    best_uf = (prio, it, wt)
            if best_uf is not None:
                prio, it, wt = best_uf
                req = min(12, int(it.count), headroom(agent, burden) // wt)
                if req >= 1:
                    uf_tries[tk] = uf_tries.get(tk, 0) + 1
                    try:
                        with agent.inventory_transaction():
                            agent.inventory.pickup(it, req)
                        agent.inventory.items.update(force=True)
                    except (AgentPanic, AssertionError) as e:
                        agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): underfoot pickup failed: {e}')
                        return False
                    thrown[tk] = min(thrown.get(tk, 0), max(0, tcap - 12))
                    if prio == 0:
                        zapped[tk] = min(zapped.get(tk, 0), max(0, zcap - 4))
                    agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): underfoot pickup {req}x {it.text!r} ({uf_tries[tk]}/4)')
                    return False

        # Rung 2: Expanded floor scavenge (covered lv.items piles, gems, floor wands), 0 Luck.
        lr_trips = self.__dict__.setdefault('_soko_lr_scavenge_trips', {})
        lr_cap = 16 if jf_config.SOKO_DROP_CLEANUP_V1 else 8
        if preparation is not None and lr_trips.get(tk, 0) < lr_cap:
            lr_burst = 24 if (jf_config.SOKO_41_PRIZE_AND_RESCUE_V1 and key == (Level.SOKOBAN, 1)) else 12
            rem_budget = max(lr_burst, tcap - thrown.get(tk, 0))
            proposal = preparation.propose(
                (ay - 1, ax), (by - 1, bx),
                t - since, rem_budget,
                last_resort=True,
            )
            if proposal is not None:
                lr_trips[tk] = lr_trips.get(tk, 0) + 1
                thrown[tk] = min(thrown.get(tk, 0), max(0, tcap - lr_burst))
                if proposal.get('supply_name') == '__wand__':
                    zapped[tk] = min(zapped.get(tk, 0), max(0, zcap - 4))
                # Do not let intentional rescue walks trip BotHack's walked-back-40x off-table fallback.
                bh_back = self.__dict__.get('_bh_back')
                if bh_back:
                    for bk in [k for k in bh_back if k[0] == key]:
                        bh_back[bk] = 0
                agent.log(
                    f'SOKO_PINNED_RESCUE_V3 ({tag}): floor scavenge ({lr_trips[tk]}/{lr_cap}): '
                    f'fetching {proposal["supply_name"]} at {proposal["corner"]}'
                )
                if preparation.start(proposal):
                    preparation.advance()
                    return False

        # Rung 2.5 (SOKO_CROSS_FLOOR_AMMO_V1): When same-floor ammo is exhausted on 4:1-4:3,
        # descend '>' to already-visited lower Sokoban floors (4:2-4:4) for a burst of floor
        # weapons/projectiles/rocks/gems/ray-wands (0 Luck cost) before boulder-break or SOKO DROP.
        if jf_config.SOKO_CROSS_FLOOR_AMMO_V1:
            xf = self._soko_xfloor_ammo_start(tk, ax, ay, bx, by, tag, t, tcap, thrown)
            if xf is not None:
                return xf

        # Rung 3: Fracture an immutable wall-corner spare boulder for ~30 rocks (1 Luck).
        cf_tries = self.__dict__.setdefault('_soko_v3_corner_breaks', {})
        def _rung4_last_resort_junk():
            if not jf_config.SOKO_COMBAT_AND_RESCUE_V2 or agent.character.prop.polymorph:
                return None
            if jf_config.SOKO_DROP_KILLER_V4 and os.environ.get("JF_SOKO_DIGBREAK") == "1":
                r_db = self._soko_dig_break(ax, ay, bx, by, tag, last_resort=True)
                if r_db is not None:
                    return r_db
            lr_j = self.__dict__.setdefault('_soko_v3_lr_junk', {})
            lr_max = 48 if jf_config.SOKO_DROP_KILLER_V4 else 24
            if lr_j.get(tk, 0) >= lr_max or agent.hostile_near(1):
                return None
            agent.inventory.items.update(force=True)
            if jf_config.SOKO_DROP_KILLER_V4 and agent.can_engrave() and not agent.character.prop.blind:
                from .castle_power import _untested_wands
                tested_r4 = self.__dict__.setdefault('_bh_etested', set())
                cand_r4 = [w for w in _untested_wands(agent) if w.glyphs[0] not in tested_r4]
                if cand_r4:
                    w = cand_r4[0]
                    tested_r4.add(w.glyphs[0])
                    im = agent.inventory.item_manager
                    try:
                        with agent.atom_operation():
                            types = agent.inventory._engrave_single_wand(w)
                        if types is not None:
                            im._glyph_to_possible_wand_types[w.glyphs[0]] = types
                            im._already_engraved_glyphs.add(w.glyphs[0])
                            im.possible_objects_from_glyph(w.glyphs[0])
                        agent.inventory.items.update(force=True)
                        agent.log(f'SOKO_DROP_KILLER_V4 engrave-tested {w.text!r}: '
                                  f'{None if types is None else [o.name for o in types]}')
                    except (AgentPanic, AssertionError) as e:
                        agent.log(f'SOKO_DROP_KILLER_V4 engrave test failed: {e}')
                    return False
                # Zap any non-empty wand still possibly offensive/striking over the boulder before throwing junk
                ok_atk = {'cold', 'fire', 'lightning', 'magic missile', 'death', 'striking'}
                w_zapped = self.__dict__.setdefault('_soko_r4_wand_zaps', {})
                if w_zapped.get(tk, 0) < 8:
                    atk_w = next((
                        i for i in agent.inventory.items
                        if i.is_wand() and i.objs and i.shop_status != Item.UNPAID
                        and not agent.inventory.is_known_empty(i) and i.comment != 'EMPT'
                        and not (callable(getattr(i, 'has_known_empty_charges', None)) and i.has_known_empty_charges())
                        and any(o.name in ok_atk for o in i.objs)
                        and not any(o.name in ('digging', 'teleportation', 'polymorph', 'wishing') for o in i.objs)
                    ), None)
                    if atk_w is not None:
                        stance_w = (int(ay - 1), int(ax))
                        if (int(agent.blstats.y), int(agent.blstats.x)) != stance_w:
                            if int(agent.bfs()[stance_w]) >= 0:
                                try:
                                    agent.go_to(*stance_w)
                                except (AgentPanic, AssertionError):
                                    agent.search()
                                return False
                        else:
                            w_zapped[tk] = w_zapped.get(tk, 0) + 1
                            d_w = agent.calc_direction(ay - 1, ax, by - 1, bx)
                            agent.log(f'SOKO_DROP_KILLER_V4 zapping {atk_w.text!r} over boulder ({w_zapped[tk]}/8)')
                            try:
                                agent.zap(atk_w, d_w)
                            except (AgentPanic, AssertionError):
                                agent.inventory.items.update(force=True)
                            if 'Nothing happens' in (agent.message or '') or 'You wrest' in (agent.message or ''):
                                agent.inventory.mark_empty(atk_w)
                            return False
            junk = self._soko_junk_throw_item(last_resort=True)
            if junk is None and jf_config.SOKO_DROP_KILLER_V4 and key == (Level.SOKOBAN, 1):
                # Final 4:1 rapid-fire barrage: throw single gold coins (1d2 dmg/turn, zero regen gap) before dropping 4:1
                junk = next((i for i in agent.inventory.items if i.category == nh.COIN_CLASS and i.count > 0), None)
            if junk is None:
                if jf_config.SOKO_DROP_RESCUE_V3 and os.environ.get("JF_SOKO_DIGBREAK") == "1":
                    r_db = self._soko_dig_break(ax, ay, bx, by, tag, last_resort=True)
                    if r_db is not None:
                        return r_db
                return None
            stance_j = (int(ay - 1), int(ax))
            here_j = (int(agent.blstats.y), int(agent.blstats.x))
            if here_j != stance_j:
                if int(agent.bfs()[stance_j]) < 0:
                    return None
                try:
                    agent.go_to(*stance_j)
                except (AgentPanic, AssertionError):
                    agent.search()
                return False
            lr_j[tk] = lr_j.get(tk, 0) + 1
            d_j = agent.calc_direction(ay - 1, ax, by - 1, bx)
            agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): Rung 4 last-resort junk throw {junk.text!r} ({lr_j[tk]}/24)')
            try:
                agent.fire(junk, d_j)
            except (AgentPanic, AssertionError):
                agent.inventory.items.update(force=True)
            return False

        if cf_tries.get(tk, 0) >= 2:
            return _rung4_last_resort_junk()
        if jf_config.SOKO_DROP_CLEANUP_V1:
            pinned_sq = (int(2 * by - ay - 1), int(2 * bx - ax))
            y0_, x0_ = int(agent.blstats.y), int(agent.blstats.x)
            hp_ok75 = agent.blstats.hitpoints * 4 >= agent.blstats.max_hitpoints * 3
            r3_hostile = any(
                max(abs(int(m[1]) - y0_), abs(int(m[2]) - x0_)) <= 3
                and (int(m[1]), int(m[2])) != pinned_sq
                and not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]
                and (
                    getattr(m[3], 'mmove', 12) > 3
                    or (
                        max(abs(int(m[1]) - y0_), abs(int(m[2]) - x0_)) <= 1
                        and not (hp_ok75 and (m[3].mname in self._SOKO_MELEE_OK or m[3].mname == 'brown pudding'))
                    )
                )
                for m in agent.get_visible_monsters()
            )
        else:
            r3_hostile = agent.hostile_near(3)
        if (agent.blstats.hunger_state >= Hunger.WEAK
                or agent.blstats.hitpoints * 2 < agent.blstats.max_hitpoints
                or agent.hands_welded()
                or agent.character.prop.polymorph
                or agent.character.prop.blind
                or r3_hostile
                or burden not in (0, 1)
                or agent.inventory.items.free_slots() < 1
                or headroom(agent, burden) < 10
                or t < getattr(agent, '_luck_penalty_until', -1)):
            return _rung4_last_resort_junk()
        # Never incur Sokoban Luck penalty while carrying an unidentified gray stone (luckstone).
        if any(i.objs and any(o.name in ('luckstone', 'loadstone', 'touchstone', 'flint') for o in i.objs)
               and i.category == nh.GEM_CLASS
               and not (i.is_unambiguous() and i.object.name in ('touchstone', 'flint'))
               for i in agent.inventory.items):
            return _rung4_last_resort_junk()
        pick = None
        if not getattr(agent, '_pick_unusable', False):
            pick = next((i for i in agent.inventory.items if i.is_unambiguous()
                         and i.object.name == 'pick-axe' and i.status != Item.CURSED), None)
            if pick is None:
                cand_m = next((i for i in agent.inventory.items if i.is_unambiguous()
                               and i.object.name == 'dwarvish mattock' and i.status != Item.CURSED), None)
                shield = agent.inventory.items.off_hand
                if cand_m is not None and not (shield is not None and shield.is_armor() and shield.status == Item.CURSED):
                    pick = cand_m
        strike = None
        if pick is None:
            strike = next((i for i in agent.inventory.items if i.is_wand() and i.is_unambiguous()
                           and i.object.name == 'striking' and i.status != Item.CURSED
                           and not agent.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
        if pick is None and strike is None:
            return _rung4_last_resort_junk()
        holes_n = int(utils.isin(lv.objects, G.TRAPS).sum())
        boulders_n = int(self.soko_boulders().sum()) if os.environ.get("JF_SOKO_GUARD") == "1" else \
            int(utils.isin(agent.glyphs, G.BOULDER).sum())
        if boulders_n - 1 < holes_n:
            return _rung4_last_resort_junk() if jf_config.SOKO_DROP_RESCUE_V3 else None
        if jf_config.SOKO_HOLE_CHECK:
            from .soko_maps import BOULDERS, HOLES
            hit = self._soko_official_match(lv)
            if hit[1] is not None and hit[0] in BOULDERS and not getattr(lv, 'soko_earth', False):
                real = BOULDERS[hit[0]] - (len(HOLES[hit[0]]) - holes_n) - getattr(lv, 'soko_broken', 0)
                if real - 1 < holes_n or (real - 1 == holes_n and boulders_n > real):
                    return _rung4_last_resort_junk() if jf_config.SOKO_DROP_RESCUE_V3 else None
        walls, walk, boxes, holes = _maps(agent)
        here = (int(agent.blstats.y), int(agent.blstats.x))
        cands = corner_candidates(walls, walk, boxes, holes, here, (by - 1, bx), max_route=45)
        confirmed = self.__dict__.get('_bh_prev_b', {}).get(key)
        if confirmed is not None:
            cands = [row for row in cands if (row['corner'][1], row['corner'][0] + 1) in confirmed]
        direct_break = False
        if cands:
            chosen = cands[0]
            corner = tuple(chosen['corner'])
            stance = tuple(chosen['stance'])
        elif jf_config.SOKO_ZAPPER_AND_PINNED_V4 and cf_tries.get(tk, 0) == 0:
            b_sq = (int(by - 1), int(bx))
            stance_b = (int(ay - 1), int(ax))
            hh_, ww_ = agent.glyphs.shape
            if (0 <= b_sq[0] < hh_ and 0 <= b_sq[1] < ww_
                    and 0 <= stance_b[0] < hh_ and 0 <= stance_b[1] < ww_
                    and utils.isin(agent.glyphs[b_sq[0]:b_sq[0] + 1, b_sq[1]:b_sq[1] + 1], G.BOULDER).any()
                    and (here == stance_b or int(agent.bfs()[stance_b]) >= 0)
                    and (not jf_config.SOKO_DROP_ELIM_V12_CLEAN or self._soko_solvable_without(b_sq, max_sec=1.5))):
                corner = b_sq
                stance = stance_b
                direct_break = True
                chosen = {'path': []}
            else:
                return None
        else:
            return None
        if here != stance:
            bh_back = self.__dict__.get('_bh_back')
            if bh_back:
                for bk in [k for k in bh_back if k[0] == key]:
                    bh_back[bk] = 0
            agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): walking to corner spare {corner} stance {stance} (len={len(chosen["path"])})')
            try:
                agent.go_to(*stance)
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): walk to corner stance interrupted: {e}')
                return False
            if (int(agent.blstats.y), int(agent.blstats.x)) != stance:
                return False
        cf_tries[tk] = cf_tries.get(tk, 0) + 1
        d = agent.calc_direction(stance[0], stance[1], corner[0], corner[1])
        t0 = agent.blstats.time
        fractured = False
        if pick is None:
            agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): zapping {strike.text!r} at corner spare {corner} for rocks')
            agent._luck_penalty_until = (t0 // 600 + 1) * 600 + 2
            try:
                agent.zap(strike, d)
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): corner strike failed: {e}')
            finally:
                m = agent.message or ''
                fractured = ('falls apart' in m or 'crumbling sound' in m
                             or not utils.isin(agent.glyphs[corner[0]:corner[0] + 1, corner[1]:corner[1] + 1], G.BOULDER).any())
                if fractured and getattr(agent, '_boulder_msg_t', None) != agent.blstats.time:
                    agent._boulder_msg_t = agent.blstats.time
                    lv.soko_broken = getattr(lv, 'soko_broken', 0) + 1
            if 'Nothing happens' in m or 'You wrest' in m:
                agent.inventory.mark_empty(strike)
        else:
            shield = agent.inventory.items.off_hand
            if pick.object.name == 'dwarvish mattock' and shield is not None and shield.is_armor() and shield.equipped:
                try:
                    agent.inventory.takeoff(shield)
                    agent.inventory.items.update(force=True)
                except (AgentPanic, AssertionError) as e:
                    agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): shield takeoff failed: {e}')
                    return False
            pname = pick.object.name
            pick = next((i for i in agent.inventory.items if i.is_unambiguous() and i.object.name == pname), None)
            if pick is None:
                return False
            letter = agent.inventory.items.get_letter(pick)
            agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): breaking corner spare {corner} with {pname} for rocks')
            agent._luck_penalty_until = (t0 // 600 + 1) * 600 + 2
            try:
                with agent.atom_operation():
                    agent.step(A.Command.APPLY)
                    agent.type_text(letter)
                    for _ in range(4):
                        m = agent.single_message or ''
                        if 'In what direction do you want to dig' in m:
                            agent.direction(d)
                            break
                        if 'You are now wielding' in m or '--More--' in m or agent._observation['misc'][2]:
                            agent.type_text(' ')
                        else:
                            break
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): corner dig failed: {e}')
            finally:
                m = agent.message or ''
                fractured = ('falls apart' in m or 'crumbling sound' in m
                             or not utils.isin(agent.glyphs[corner[0]:corner[0] + 1, corner[1]:corner[1] + 1], G.BOULDER).any())
                if fractured and getattr(agent, '_boulder_msg_t', None) != agent.blstats.time:
                    agent._boulder_msg_t = agent.blstats.time
                    lv.soko_broken = getattr(lv, 'soko_broken', 0) + 1
                if 'welded to your hand' in m:
                    agent._pick_unusable = True
            agent.inventory.items.update(force=True)
            try:
                agent.wield_best_melee_weapon()
            except (AgentPanic, AssertionError):
                pass
        if not fractured:
            return False
        if direct_break:
            ep = self.__dict__.get('_endgame_plan')
            if ep:
                for ek in [k for k in ep if k[0] == key]:
                    ep.pop(ek, None)
            agent.log(f'SOKO_ZAPPER_AND_PINNED_V4 ({tag}): broke blocking boulder {corner} directly to expose pinned monster')
            return False
        if preparation is not None:
            preparation.retired.setdefault(key, set()).add(corner)
        try:
            agent.move(*corner)
            if (int(agent.blstats.y), int(agent.blstats.x)) == corner:
                agent.inventory.get_items_below_me()
                rock = next((i for i in (agent.inventory.items_below_me or ())
                             if i.is_unambiguous() and i.object.name == 'rock' and i.shop_status == Item.NOT_SHOP), None)
                if rock is not None:
                    b_now = int(agent.blstats.carrying_capacity)
                    req = min(12, int(rock.count), headroom(agent, b_now) // max(1, int(rock.unit_weight(with_content=False))))
                    if req >= 1:
                        with agent.inventory_transaction():
                            agent.inventory.pickup(rock, req)
                        agent.inventory.items.update(force=True)
                        agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): harvested {req} rocks from corner spare {corner}')
                        if (jf_config.SOKO_CROSS_FLOOR_AMMO_V1 and preparation is not None
                                and int(rock.count) > int(req)):
                            preparation.supplies[(key, corner)] = dict(
                                level=list(key), position=list(corner),
                                count=int(rock.count) - int(req),
                                observed_step=int(agent.step_count),
                                own_luck_lock=getattr(agent, '_luck_penalty_until', None),
                            )
        except (AgentPanic, AssertionError) as e:
            agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): rock harvest interrupted: {e}')
        thrown[tk] = min(thrown.get(tk, 0), max(0, tcap - 12))
        return False

    def _soko_xfloor_item_match(self, item, max_wt):
        agent = self.agent
        if item.shop_status != Item.NOT_SHOP or not item.objs or item.equipped:
            return False
        wt = max(1, int(item.unit_weight(with_content=False)))
        if wt > max_wt:
            return False
        if item.category == nh.WAND_CLASS:
            if agent.inventory.is_known_empty(item) or item.comment == 'EMPT':
                return False
            if callable(getattr(item, 'has_known_empty_charges', None)) and item.has_known_empty_charges():
                return False
            return any(o.name in ('cold', 'fire', 'lightning', 'magic missile') for o in item.objs)
        if item.category == nh.WEAPON_CLASS:
            return (all(o.name not in ('pick-axe', 'dwarvish mattock') for o in item.objs)
                    and 'Mjollnir' not in (item.text or '') and wt <= 60)
        if item.category == nh.GEM_CLASS:
            if item.is_unambiguous() and item.object.name == 'rock':
                return True
            if any(o.name in ('luckstone', 'loadstone', 'touchstone') for o in item.objs):
                return False
            return wt <= 15
        return False

    def _soko_xfloor_glyph_match(self, g, max_wt):
        from . import objects as O
        if not nh.glyph_is_object(g):
            return False
        try:
            poss = O.possibilities_from_glyph(g)
        except AssertionError:
            return False
        if not poss:
            return False
        if len(poss) == 1 and poss[0].name == 'rock':
            return int(poss[0].wt) <= max_wt
        if all(isinstance(o, O.Weapon) and o.name not in ('pick-axe', 'dwarvish mattock')
               and int(o.wt) <= min(60, max_wt) for o in poss):
            return True
        if all(isinstance(o, O.Gem) and o.name not in ('luckstone', 'loadstone', 'touchstone')
               and int(o.wt) <= min(15, max_wt) for o in poss):
            return True
        if all(isinstance(o, O.Wand) for o in poss) and 7 <= max_wt:
            im = getattr(self.agent.inventory, 'item_manager', None)
            wand_types_map = getattr(im, '_glyph_to_possible_wand_types', {}) if im is not None else {}
            narrowed = wand_types_map.get(g, poss)
            if any(o.name in ('cold', 'fire', 'lightning', 'magic missile') for o in narrowed):
                return True
        return False

    def _soko_xfloor_ammo_start(self, tk, ax, ay, bx, by, tag, t, tcap, thrown):
        """Start a bounded cross-floor Sokoban ammo harvest trip to lower solved Sokoban floors."""
        from .soko_resource_preparation import headroom
        agent = self.agent
        lv = agent.current_level()
        key = lv.key()
        if key[0] != Level.SOKOBAN or key[1] not in (1, 2, 3):
            return None
        if getattr(self, '_soko_xfloor_ammo', None) is not None:
            return True
        trips = self.__dict__.setdefault('_soko_xfloor_trips', {})
        if trips.get(tk, 0) >= 3:
            return None
        bl = agent.blstats
        burden = int(bl.carrying_capacity)
        target_burden = burden
        if (jf_config.SOKO_SAFETY_AND_WAND_BOUNCE_V1 and burden == 0
                and headroom(agent, 0) < 10 and headroom(agent, 1) >= 20):
            target_burden = 1
        if (bl.hunger_state >= Hunger.WEAK
                or bl.hitpoints * 2 < bl.max_hitpoints
                or agent.character.prop.blind
                or agent.character.prop.polymorph
                or burden not in (0, 1)
                or agent.inventory.items.free_slots() < 1
                or headroom(agent, target_burden) < 10):
            return None
        pinned_sq = (int(2 * by - ay - 1), int(2 * bx - ax))
        y0_, x0_ = int(bl.y), int(bl.x)
        hp_ok75 = bl.hitpoints * 4 >= bl.max_hitpoints * 3
        if any(
            max(abs(int(m[1]) - y0_), abs(int(m[2]) - x0_)) <= 3
            and (int(m[1]), int(m[2])) != pinned_sq
            and not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]
            and (getattr(m[3], 'mmove', 12) > 3 or (
                max(abs(int(m[1]) - y0_), abs(int(m[2]) - x0_)) <= 1
                and not (hp_ok75 and (m[3].mname in self._SOKO_MELEE_OK or m[3].mname == 'brown pudding'))
            ))
            for m in agent.get_visible_monsters()
        ):
            return None
        downs = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_DOWN).nonzero())]
        if not downs:
            return None
        dis = agent.bfs()
        if not any(dis[q] >= 0 for q in downs):
            return None
        exhausted = self.__dict__.setdefault('_soko_xfloor_exhausted', {}).setdefault(tk, set())
        target_d = None
        for dl in range(int(key[1]) + 1, 5):
            if dl not in exhausted and (Level.SOKOBAN, dl) in agent.levels:
                target_d = dl
                break
        if target_d is None:
            return None
        trips[tk] = trips.get(tk, 0) + 1
        self._soko_xfloor_ammo = dict(
            origin_d=int(key[1]), target_d=target_d, tk=tk, tcap=int(tcap),
            phase='descend', started=int(bl.time), tries=0, baseline_burden=target_burden,
            collected=0, piles_done=0, visited=[], unreach=0, trip_no=trips[tk],
        )
        agent.log(
            f'SOKO_CROSS_FLOOR_AMMO_V1 ({tag}): starting harvest trip {trips[tk]}/3 '
            f'from 4:{key[1]} -> 4:{target_d} (headroom={headroom(agent, target_burden)})'
        )
        return True

    def _soko_xfloor_ammo_should_act(self):
        job = getattr(self, '_soko_xfloor_ammo', None)
        if job is None:
            return False
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        if lv.dungeon_number != Level.SOKOBAN:
            agent.log(f'SOKO_CROSS_FLOOR_AMMO_V1 aborted outside Sokoban (lv={lv.key()})')
            self._soko_xfloor_ammo = None
            return False
        if agent.hostile_near(2):
            return False
        dt = int(bl.time) - job['started']
        if dt > 650 or job['tries'] > 550:
            if jf_config.SOKO_ZAPPER_AND_PINNED_V4:
                self.__dict__.setdefault('_soko_xfloor_exhausted', {}).setdefault(job['tk'], set()).add(job['target_d'])
            agent.log(f'SOKO_CROSS_FLOOR_AMMO_V1 hard-aborted (lv={lv.key()}, dt={dt}, tries={job["tries"]})')
            self._soko_xfloor_ammo = None
            return False
        if (dt > 450 or job['tries'] > 400
                or bl.hunger_state >= Hunger.WEAK
                or bl.hitpoints * 2 < bl.max_hitpoints):
            if jf_config.SOKO_ZAPPER_AND_PINNED_V4 and (dt > 450 or job['tries'] > 400):
                self.__dict__.setdefault('_soko_xfloor_exhausted', {}).setdefault(job['tk'], set()).add(job['target_d'])
            if int(lv.key()[1]) <= job['origin_d']:
                self._soko_xfloor_ammo = None
                return False
            job['phase'] = 'return'
        return True

    def _soko_xfloor_ammo_step(self):
        from .soko_resource_preparation import headroom
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        job = self._soko_xfloor_ammo
        if job is None:
            return
        job['tries'] += 1
        cur_d = int(lv.key()[1])

        def _finish(why):
            tk = job['tk']
            if jf_config.SOKO_ZAPPER_AND_PINNED_V4 and job['collected'] < 4:
                self.__dict__.setdefault('_soko_xfloor_exhausted', {}).setdefault(tk, set()).add(job['target_d'])
            if job['collected'] > 0:
                tcap = job['tcap']
                th_bh = self.__dict__.setdefault('_bh_thrown', {})
                th_eg = self.__dict__.setdefault('_eg_thrown', {})
                th_bh[tk] = min(th_bh.get(tk, 0), max(0, tcap - 12))
                th_eg[tk] = min(th_eg.get(tk, 0), max(0, tcap - 12))
                self.__dict__.setdefault('_bh_zapped', {})[tk] = 0
                if jf_config.SOKO_ZAPPER_AND_PINNED_V4:
                    okey = (Level.SOKOBAN, job['origin_d'])
                    zc = self.__dict__.get('_soko_blocker_zaps')
                    if zc:
                        for zk in [k for k in zc if k[0] == okey]:
                            zc[zk] = 0
                bh_back = self.__dict__.get('_bh_back')
                if bh_back:
                    okey = (Level.SOKOBAN, job['origin_d'])
                    for bk in [k for k in bh_back if k[0] == okey]:
                        bh_back[bk] = 0
            agent.log(
                f'SOKO_CROSS_FLOOR_AMMO_V1 finished ({why}): lv=4:{cur_d} '
                f'collected={job["collected"]} piles={job["piles_done"]} trip={job["trip_no"]}/3'
            )
            self._soko_xfloor_ammo = None

        if job['phase'] == 'descend':
            if cur_d == job['target_d']:
                job['phase'] = 'harvest'
                job['unreach'] = 0
                return
            if cur_d > job['target_d']:
                job['phase'] = 'return'
                job['unreach'] = 0
                return
            downs = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_DOWN).nonzero())]
            dis = agent.bfs()
            reach = [q for q in downs if dis[q] >= 0]
            if not reach:
                job['unreach'] += 1
                if job['unreach'] > 25:
                    job['phase'] = 'return'
                    return
                agent.search()
                return
            job['unreach'] = 0
            target = min(reach, key=lambda q: int(dis[q]))
            descended = False
            try:
                if (int(bl.y), int(bl.x)) != target:
                    agent.go_to(*target)
                if (int(bl.y), int(bl.x)) == target:
                    if jf_config.SOKO_STEP_BUDGET_AND_STALL_V1:
                        job['descends'] = job.get('descends', 0) + 1
                        if job['descends'] > 12:
                            job['phase'] = 'return'
                            return
                    agent.move('>')
                    descended = (int(agent.current_level().key()[1]) > cur_d)
            except (AgentPanic, AssertionError):
                agent.search()
            if descended and jf_config.SOKO_STEP_BUDGET_AND_STALL_V1:
                # Break out of any preempted go_to_level_strategy(4:1) so it cannot immediately climb '<'
                # back up from 4:3 -> 4:2 before our next _soko_xfloor_ammo_step runs (974000227).
                raise AgentPanic('xfloor_ammo descended')
            return

        if job['phase'] == 'harvest':
            if cur_d != job['target_d']:
                job['phase'] = 'descend' if (cur_d < job['target_d'] and job['collected'] == 0) else 'return'
                return
            max_wt = headroom(agent, job['baseline_burden'])
            if (job['collected'] >= 12 or job['piles_done'] >= 6
                    or agent.inventory.items.free_slots() < 1
                    or max_wt < 10
                    or int(bl.carrying_capacity) > job['baseline_burden']):
                job['phase'] = 'return'
                return
            dis = agent.bfs()
            visited = {(d, y, x) for d, y, x in job['visited']}
            cands = []
            for y, x in zip(*(dis >= 0).nonzero()):
                y, x = int(y), int(x)
                if (cur_d, y, x) in visited:
                    continue
                ok = self._soko_xfloor_glyph_match(int(agent.glyphs[y, x]), max_wt)
                if not ok:
                    try:
                        pile = lv.items[y, x]
                    except Exception:  # noqa: BLE001
                        pile = ()
                    for it in (pile or ()):
                        for g in (it.display_glyphs() if callable(getattr(it, 'display_glyphs', None)) else ()):
                            if self._soko_xfloor_glyph_match(int(g), max_wt):
                                ok = True
                                break
                        if ok:
                            break
                if ok:
                    cands.append((int(dis[y, x]), y, x))
            if not cands:
                exhausted = self.__dict__.setdefault('_soko_xfloor_exhausted', {}).setdefault(job['tk'], set())
                exhausted.add(cur_d)
                if job['collected'] == 0 and cur_d < 4:
                    for dl in range(cur_d + 1, 5):
                        if dl not in exhausted and (Level.SOKOBAN, dl) in agent.levels:
                            job['target_d'] = dl
                            job['phase'] = 'descend'
                            return
                job['phase'] = 'return'
                return
            _, cy, cx = min(cands)
            if (int(bl.y), int(bl.x)) != (cy, cx):
                try:
                    agent.go_to(cy, cx)
                except (AgentPanic, AssertionError):
                    job['visited'].append([cur_d, cy, cx])
                    agent.search()
                return
            job['visited'].append([cur_d, cy, cx])
            job['piles_done'] += 1
            for _ in range(6):
                if (job['collected'] >= 16 or agent.inventory.items.free_slots() < 1
                        or int(bl.carrying_capacity) > job['baseline_burden']):
                    break
                cur_wt = headroom(agent, job['baseline_burden'])
                if cur_wt < 1:
                    break
                try:
                    agent.inventory.get_items_below_me()
                except (AgentPanic, AssertionError):
                    break
                pick_it = next(
                    (it for it in (agent.inventory.items_below_me or ())
                     if self._soko_xfloor_item_match(it, cur_wt)),
                    None,
                )
                if pick_it is None:
                    break
                wt = max(1, int(pick_it.unit_weight(with_content=False)))
                req = min(12, 16 - job['collected'], int(pick_it.count), cur_wt // wt)
                if req < 1:
                    break
                try:
                    with agent.inventory_transaction():
                        agent.inventory.pickup(pick_it, req)
                    agent.inventory.items.update(force=True)
                    job['collected'] += int(req)
                except (AgentPanic, AssertionError):
                    break
            if job['collected'] >= 12:
                job['phase'] = 'return'
            return

        # phase == 'return'
        if cur_d <= job['origin_d']:
            _finish('returned_to_origin')
            return
        ups = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP).nonzero())]
        dis = agent.bfs()
        reach = [q for q in ups if dis[q] >= 0]
        if not reach:
            job['unreach'] += 1
            if job['unreach'] > 25:
                _finish('up_stairs_unreachable')
                return
            agent.search()
            return
        job['unreach'] = 0
        target = min(reach, key=lambda q: int(dis[q]))
        try:
            if (int(bl.y), int(bl.x)) != target:
                agent.go_to(*target)
            if (int(bl.y), int(bl.x)) == target:
                agent.move('<')
        except (AgentPanic, AssertionError):
            agent.search()

    def _soko_junk_throw_item(self, last_resort=False):
        """Return a safe non-weapon throwable item for clearing a pinned Sokoban blocker (dothrow.c)."""
        agent = self.agent
        junk_tools = ('skeleton key', 'lock pick', 'credit card', 'tin opener', 'leash', 'wax candle',
                      'tallow candle', 'expensive camera', 'tinning kit', 'can of grease')
        horns = [i for i in agent.inventory.items if i.objs and i.is_unambiguous() and
                 i.object.name == 'unicorn horn' and i.status != Item.CURSED]
        ammo = next((i for i in agent.inventory.items if not i.equipped and i.objs and
                     i.shop_status != Item.UNPAID and i.category == nh.TOOL_CLASS and
                     all(o.name in ('wax candle', 'tallow candle') for o in i.objs)), None)
        if ammo is None and len(horns) > 1:
            ammo = next((i for i in horns if not i.equipped), None)
        res = ammo or next((i for i in agent.inventory.items if not i.equipped and i.objs and
                            i.shop_status != Item.UNPAID and i.is_unambiguous() and
                            ((i.category == nh.ARMOR_CLASS and i.status != Item.CURSED and
                              'shield' not in i.text and not re.search(r'\+[1-9]', i.text)) or
                             (i.category == nh.TOOL_CLASS and i.object.name in junk_tools)) and
                            i.unit_weight() <= 120), None)
        if res is not None or not (last_resort and jf_config.SOKO_COMBAT_AND_RESCUE_V2):
            return res
        # Safe non-glass last-resort throwables over Sokoban boulders (dothrow.c; never mirrors/glass):
        # 1) Known-empty wands (wt 7, 1d2 damage)
        res = next((i for i in agent.inventory.items if not i.equipped and i.objs
                    and i.shop_status != Item.UNPAID and i.is_wand()
                    and (agent.inventory.is_known_empty(i) or i.comment == 'EMPT')), None)
        if res is not None:
            return res
        # 2) Non-magic mundane non-glass tools (tin whistle, wooden flute, leather drum, bugle, tooled horn)
        #    and spare towels (keep at least 1 blindfold/towel if blind or sole eye cover).
        extra_tools = ('tin whistle', 'wooden flute', 'leather drum', 'bugle', 'tooled horn')
        res = next((i for i in agent.inventory.items if not i.equipped and i.objs
                    and i.shop_status != Item.UNPAID and i.is_unambiguous()
                    and i.category == nh.TOOL_CLASS and i.object.name in extra_tools
                    and i.unit_weight(with_content=False) <= 60), None)
        if res is not None:
            return res
        if not agent.character.prop.blind:
            eye_covers = [i for i in agent.inventory.items if i.objs and i.is_unambiguous()
                          and i.category == nh.TOOL_CLASS and i.object.name in ('towel', 'blindfold')]
            if len(eye_covers) > 1:
                res = next((i for i in eye_covers if not i.equipped and i.shop_status != Item.UNPAID
                            and i.object.name == 'towel'), None)
                if res is not None:
                    return res
        # 3) Unopened tins (wt 10, 1d2 damage)
        res = next((i for i in agent.inventory.items if not i.equipped and i.objs
                    and i.shop_status != Item.UNPAID and i.is_unambiguous()
                    and i.category == nh.FOOD_CLASS and i.object.name == 'tin'), None)
        if res is not None:
            return res
        # 4) Excess cheap fruit when well-fed with >=2 solid rations remaining
        est = agent.nutrition() if hasattr(agent, 'nutrition') else 0
        if agent.blstats.hunger_state <= Hunger.NOT_HUNGRY and (est or 0) >= 700:
            rations = sum(int(i.count) for i in agent.inventory.items if i.objs and i.is_unambiguous()
                          and i.category == nh.FOOD_CLASS
                          and i.object.name in ('food ration', 'cram ration', 'K-ration', 'C-ration', 'lembas wafer'))
            if rations >= 2:
                cheap_fruit = ('clove of garlic', 'pear', 'apple', 'banana', 'orange', 'melon', 'slime mold')
                res = next((i for i in agent.inventory.items if not i.equipped and i.objs
                            and i.shop_status != Item.UNPAID and i.is_unambiguous()
                            and i.category == nh.FOOD_CLASS and i.object.name in cheap_fruit), None)
        if res is not None or not jf_config.SOKO_DROP_RESCUE_V3:
            return res
        # 5) Known non-offensive utility wands (never glass/mirrors; wt 7, 1d2 damage)
        util_wands = ('light', 'enlightenment', 'nothing', 'secret door detection',
                      'locking', 'opening', 'speed monster')
        res = next((i for i in agent.inventory.items if not i.equipped and i.objs
                    and i.shop_status != Item.UNPAID and i.is_wand() and i.is_unambiguous()
                    and i.object.name in util_wands), None)
        if res is not None:
            return res
        # 6) Excess non-essential snacks, fruits & surplus rations when not weak (keep >=2 solid rations)
        if agent.blstats.hunger_state < Hunger.WEAK:
            rations = sum(int(i.count) for i in agent.inventory.items if i.objs and i.is_unambiguous()
                          and i.category == nh.FOOD_CLASS
                          and i.object.name in ('food ration', 'cram ration', 'K-ration', 'C-ration', 'lembas wafer'))
            if rations >= 2:
                extra_snacks = ('clove of garlic', 'pear', 'apple', 'banana', 'orange', 'melon', 'slime mold',
                                'fortune cookie', 'pancake', 'candy bar', 'cream pie',
                                'carrot', 'tripe ration', 'kelp frond', 'sprig of wolfsbane')
                res = next((i for i in agent.inventory.items if not i.equipped and i.objs
                            and i.shop_status != Item.UNPAID and i.is_unambiguous()
                            and i.category == nh.FOOD_CLASS and i.object.name in extra_snacks), None)
                if res is None and rations >= 4:
                    res = next((i for i in agent.inventory.items if not i.equipped and i.objs
                                and i.shop_status != Item.UNPAID and i.is_unambiguous()
                                and i.category == nh.FOOD_CLASS and i.object.name in ('food ration', 'lembas wafer')), None)
        return res

    def _soko_clearable_eye_after_break(self, gone):
        """Melee-based clearance is forbidden, so it cannot justify a break."""
        return None

    def _soko_solvable_without(self, gone, clear_eye=None, max_sec=None):
        """(2026-09-30) Is this Sokoban board still solvable with the boulder at `gone` (y, x) destroyed? The whole-
        board solver on our model (official floor + holes, visible blockers, doors, stairs). dev33 s10315: dig-break
        smashed 2 boulders on the top level by a boulder count alone and left 1 boulder for 2 holes (probe: the real
        level held exactly 1 boulder) -- never break one unless the solver still finds a plan without it."""
        from . import soko_recover
        agent = self.agent
        lv = agent.current_level()
        # A conditional proof is admitted only for the exact eye which becomes
        # adjacent after walking onto the removed front boulder's square.
        if clear_eye is not None and clear_eye != self._soko_clearable_eye_after_break(gone):
            return False
        bmap = self.soko_boulders() if os.environ.get("JF_SOKO_GUARD") == "1" else utils.isin(agent.glyphs, G.BOULDER)
        B0 = frozenset((int(y), int(x)) for y, x in zip(*bmap.nonzero())) - {gone}
        holes0 = frozenset((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.TRAPS).nonzero())) | \
            frozenset(getattr(lv, 'soko_holes', ()))
        oholes = self._soko_clear_phantoms(lv) if jf_config.SOKO_OFFICIAL_FLOOR else None
        if oholes is not None:
            holes0 = holes0 & oholes
        if not holes0:
            return True
        floor = lv.walkable.copy()
        for q in B0 | holes0 | {gone}:
            floor[q] = True
        off = self._soko_official_match(lv)[1] if jf_config.SOKO_OFFICIAL_FLOOR else None
        if off is not None:
            floor |= off & (lv.objects == -1)    # unseen official floor only (as in _soko_endgame_push)
        mons_now = utils.isin(agent.glyphs, G.MONS)
        for q in getattr(lv, 'sessile', {}):
            if mons_now[q] and q not in B0 and q not in holes0 and \
                    MON.permonst(agent.glyphs[q]).mname not in self._SOKO_MELEE_OK and q != clear_eye:
                floor[q] = False
        if clear_eye is not None:
            floor[clear_eye] = True
        cells = lambda gl: set((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, gl).nonzero()))
        doors = utils.isin(lv.objects, G.DOORS) | lv.intact_doors
        plan = soko_recover.solve(floor, lv.objects, doors, utils.isin(lv.objects, G.DOOR_CLOSED), B0, holes0,
                                  (int(agent.blstats.y), int(agent.blstats.x)), cells(G.STAIR_UP), cells(G.STAIR_DOWN),
                                  lv.key(), jf_config.SOKO_RECOVER_SECONDS if max_sec is None else max_sec, agent.log)
        return plan is not None

    def _gemini_pinned(self, tag, tk, ax, ay, bx, by, ux, uy, t, since):
        """JF_GEMINI_STUCK (2026-09-30, David): a monster pinned behind the boulder and the code has nothing left to try
        -> Gemini picks from what we carry (playbooks items.md + sokoban.md). None: nothing done (the code waits/drops)."""
        from . import gemini_consult
        agent = self.agent
        memo = self.__dict__.setdefault('_gem_pinned', {})
        last, n = memo.get(tk, (-999, 0))
        if t - last < 100 or n >= 4 or t < getattr(self, '_gem_wait_until', -1):
            return None
        memo[tk] = (t, n + 1)
        d = agent.calc_direction(ay - 1, ax, by - 1, bx)
        opts = {}
        items = list(agent.inventory.items)
        for i in items:
            try:
                letter = agent.inventory.items.get_letter(i)
            except Exception:  # noqa: BLE001
                continue
            if i.category == nh.WAND_CLASS and not agent.inventory.is_known_empty(i):
                opts[f'zap {letter} ({i.text}) toward the boulder'] = ('zap', i)
                if not i.is_unambiguous() and i.glyphs[0] not in self.__dict__.setdefault('_gem_etested', set()) and \
                        i.glyphs[0] not in agent.inventory.item_manager._already_engraved_glyphs:
                    opts[f'engrave-test {letter} ({i.text})'] = ('etest', i)
        for i in items:
            if len(opts) >= 24:
                break
            try:
                letter = agent.inventory.items.get_letter(i)
            except Exception:  # noqa: BLE001
                continue
            if not i.equipped and i.category not in (nh.WAND_CLASS, nh.COIN_CLASS, nh.AMULET_CLASS) and \
                    i.shop_status != Item.UNPAID and i.unit_weight() <= 120:
                opts[f'throw {letter} ({i.text}) over the boulder'] = ('throw', i)
        opts['wait 100 more turns for the monster to move'] = ('wait', None)
        opts['give up this Sokoban level'] = ('drop', None)
        mon = self._soko_peek(by - 1 + uy, bx + ux) if n == 0 else None
        situation = (f"Sokoban level {agent.current_level().key()[1]} ({'top level, the prize level' if agent.current_level().key()[1] == 1 else 'not the top'}). "
                     f"The bot must push a boulder {d} but the game says a monster is behind it (on the square "
                     f"beyond the boulder{', farlook there: ' + repr(mon) if mon else ''}). It has waited {t - since} "
                     f"turns. Thrown so far at it: {self.__dict__.get('_bh_thrown', {}).get(tk, 0)} objects; zapped "
                     f"{self.__dict__.get('_bh_zapped', {}).get(tk, 0)} wands. The code's own options are used up; "
                     f"at 300 turns it gives the level up.")
        try:
            oname = self._soko_official_match(agent.current_level())[0]
        except Exception:  # noqa: BLE001
            oname = None
        extra = (f'Official definition of this level ({oname}, sokoban.des; the map as generated, before any push):\n'
                 + gemini_consult.des_level(oname)) if oname else ''
        choice, _ = gemini_consult.consult(agent, situation, ['items', 'sokoban'], list(opts), tag='pinned',
                                           refs=['Sokoban.txt', 'Identification.txt', 'Prayer.txt'], extra=extra)
        if choice is None:
            return None
        verb, item = opts[choice]
        try:
            if verb == 'zap':
                agent.zap(item, d)
                m = agent.message or ''
                if 'Nothing happens' in m or 'You wrest' in m:
                    agent.inventory.mark_empty(item)
                agent.log(f'GEMINI pinned result: {m[:100]!r}')
            elif verb == 'etest':
                im = agent.inventory.item_manager
                self._gem_etested.add(item.glyphs[0])
                with agent.atom_operation():
                    types = agent.inventory._engrave_single_wand(item)
                if types is not None:
                    im._glyph_to_possible_wand_types[item.glyphs[0]] = types
                    im._already_engraved_glyphs.add(item.glyphs[0])
                    im.possible_objects_from_glyph(item.glyphs[0])
                agent.log(f'GEMINI pinned engrave-test: {None if types is None else [o.name for o in types]}')
                memo[tk] = (t - 100, n + 1)    # ask again right away with the new knowledge
            elif verb == 'throw':
                agent.fire(item, d)
                agent.log(f'GEMINI pinned result: {(agent.message or "")[:100]!r}')
                memo[tk] = (t - 100, n + 1) if n < 3 else memo[tk]
            elif verb == 'wait':
                self._gem_wait_until = t + 100
                agent.search()
            elif verb == 'drop':
                self._soko_drop(f'BotHack {tag}: Gemini gave the pinned level up')
        except AgentPanic:
            raise
        except AssertionError as e:
            agent.log(f'GEMINI pinned action failed: {e}'[:200])
        agent.inventory.items.update(force=True)
        return False

    def _soko_dig_break(self, ax, ay, bx, by, tag, last_resort=False, drop_rescue=False):
        """(ours) JF_SOKO_DIGBREAK: a monster pinned behind the boulder (pf+junk 432: 24 of 52 top-level prize losses;
        72 of 91 blocked games carried a pick): dig.c -- a pick applied at a boulder fractures it ('The boulder
        falls apart', rocks left behind; floors and boulders are diggable in Sokoban, only walls aren't); then the
        monster is in reach. Costs Luck -1 (zap.c fracture_rock -> sokoban_guilt), so: only a one-handed pick-axe
        (a mattock is two-handed and we wear a shield), only well fed (no prayer may come until Luck times out at the
        next moves % 600 == 0), and only with a spare boulder left (boulders - 1 >= holes). False: acted."""
        agent = self.agent
        lv = agent.current_level()
        if getattr(self, '_digbreak_called', None) != lv.key():
            self._digbreak_called = lv.key()
            agent.log(f'SOKO dig-break considered (luck until {getattr(agent, "_luck_penalty_until", -1)}, '
                      f'pick unusable {getattr(agent, "_pick_unusable", False)})')
        dk4_lr = bool(
            (last_resort and jf_config.SOKO_DROP_KILLER_V4)
            or (drop_rescue and (jf_config.SOKO_DROP_ONLY_RESCUE_V5 or jf_config.SOKO_DROP_RESCUE_V6 or jf_config.SOKO_DROP_ELIM_V7))
        ) and bool(
            lv.key() in ((Level.SOKOBAN, 1), (Level.SOKOBAN, 2), (Level.SOKOBAN, 3), (Level.SOKOBAN, 4))
            and lv.key() not in self.__dict__.get('_soko_earth_deadlock_used', set())
        )
        if not dk4_lr and agent.blstats.time < getattr(agent, '_luck_penalty_until', -1) and \
                (os.environ.get("JF_SOKO_DIGBREAK_RETRY") != "1" or getattr(self, '_dig_fractured', True)):
            return None      # one penalty at a time (RETRY: unless the last dig never broke anything)
        pick = next((i for i in agent.inventory.items if i.is_unambiguous() and i.object.name == 'pick-axe' and
                     i.status != Item.CURSED), None)
        if pick is None:
            # a dwarvish mattock digs too, but it is two-handed (wield.c: can't wield it over a shield): take an
            # uncursed shield off first; wear_best_stuff puts it back once Excalibur is re-wielded
            shield = agent.inventory.items.off_hand
            shield_worn = shield is not None and shield.is_armor() and shield.equipped
            allow_unid_mattock = bool((last_resort and jf_config.SOKO_DROP_RESCUE_V3) or (drop_rescue and jf_config.SOKO_DROP_RESCUE_V6))
            pick = next((i for i in agent.inventory.items if i.is_unambiguous() and
                         i.object.name == 'dwarvish mattock' and i.status != Item.CURSED and
                         (allow_unid_mattock or not (jf_config.SOKO_LOWER_COMBAT_V1 and shield_worn) or getattr(i, 'buc_seen', False))), None)
            if pick is not None and shield is not None and shield.is_armor() and shield.status == Item.CURSED:
                pick = None
        strike = None
        if pick is None and jf_config.SOKO_STRIKE_BREAK:
            # (2026-09-30) or a wand of striking: zap.c bhito WAN_STRIKING -> 'The boulder falls apart' (fracture_rock,
            # same Luck -1), and the bolt goes on into the pinned monster. dev55 s10314: top level dropped with an
            # identified wand of striking in the pack (pinned monster, no ammo left)
            strike = next((i for i in agent.inventory.items if i.is_wand() and i.is_unambiguous() and
                           (i.object.name == 'striking' or (drop_rescue and (jf_config.SOKO_DROP_RESCUE_V6 or jf_config.SOKO_DROP_ELIM_V7) and i.object.name == 'digging'))
                           and not agent.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
        est = agent.nutrition() if hasattr(agent, 'nutrition') else None
        holes = int(utils.isin(lv.objects, G.TRAPS).sum())
        boulders = int(self.soko_boulders().sum()) if os.environ.get("JF_SOKO_GUARD") == "1" else \
            int(utils.isin(agent.glyphs, G.BOULDER).sum())
        min_est = int(os.environ.get("JF_SOKO_DIGBREAK_NUT", 800))
        timed = os.environ.get("JF_SOKO_DIGBREAK_TIMED") == "1"
        if timed:
            # (ours) JF_SOKO_DIGBREAK_TIMED: Luck times out toward 0 at every moves % 600 == 0 (allmain.c), so a break
            # at t % 600 >= 565 costs a prayer-free window of < 40 turns -- any fed state that isn't Weak will do
            min_est = 60
        if getattr(agent, '_pick_unusable', False) and pick is not None:
            return None
        if not dk4_lr and any(i.objs and any(o.name in ('luckstone', 'loadstone', 'touchstone', 'flint') for o in i.objs) and
               i.category == nh.GEM_CLASS and not (i.is_unambiguous() and i.object.name in ('touchstone', 'flint'))
               for i in agent.inventory.items):
            return None      # timeout.c: a carried luckstone stops bad Luck from timing out -- never with a gray stone
        why = ('no pick/striking' if pick is None and strike is None else
               f'nutrition est {est} < {min_est}' if (not dk4_lr and not (drop_rescue and jf_config.SOKO_DROP_ELIM_V10) and (est is None or est < min_est)) else
               f'hunger {agent.blstats.hunger_state}' if agent.blstats.hunger_state >= (Hunger.FAINTING if (drop_rescue and jf_config.SOKO_DROP_RESCUE_V6) else (Hunger.WEAK if (timed or dk4_lr) else Hunger.HUNGRY))
               else 'hands welded' if (agent.hands_welded() and pick is not None) else
               f'{boulders} boulders for {holes} holes' if (not dk4_lr and boulders - 1 < holes) else
               'polymorphed' if agent.character.prop.polymorph else
               'not at the push square' if (agent.blstats.x, agent.blstats.y + 1) != (ax, ay) else None)
        if why is not None:
            # (2026-09-30) say why once per reason: dbg111 s10315 carried a pick-axe and never broke the boulder
            if getattr(self, '_digbreak_why', None) != (lv.key(), why.split(' ')[0]):
                self._digbreak_why = (lv.key(), why.split(' ')[0])
                agent.log(f'SOKO dig-break not now: {why}')
            return None
        if jf_config.SOKO_HOLE_CHECK and not dk4_lr:
            # (2026-09-30) the boulders that really exist: official boulders - holes filled - boulders destroyed (every
            # filled hole took one). The model can count a giant mimic as a boulder (soko1-2 has two, sokoban.des): dev34
            # s10315 broke 'the spare' of 3 model boulders, one was a mimic -> 1 boulder for 2 holes. Keep one real spare.
            from .soko_maps import BOULDERS, HOLES
            hit = self._soko_official_match(lv)
            if hit[1] is not None and hit[0] in BOULDERS and not getattr(lv, 'soko_earth', False):
                real = BOULDERS[hit[0]] - (len(HOLES[hit[0]]) - holes) - getattr(lv, 'soko_broken', 0)
                # a break must leave a boulder per hole; exactly one per hole only when the model holds no phantom
                # (model > real = a mimic counted), since the solver check below plans on the model
                if real - 1 < holes or (real - 1 == holes and boulders > real):
                    if getattr(self, '_digbreak_spare_logged', None) != (lv.key(), real, holes):
                        self._digbreak_spare_logged = (lv.key(), real, holes)
                        agent.log(f'SOKO dig-break refused: {real} real boulders (model {boulders}) for {holes} holes -- '
                                  f'no spare after a break')
                    return None
        if jf_config.SOKO_RECOVER and not dk4_lr:
            gone = (int(by - 1), int(bx))
            clear_eye = self._soko_clearable_eye_after_break(gone)
            memo = self.__dict__.setdefault('_digbreak_ok', {})
            mk = (lv.key(), gone, boulders, holes, clear_eye)
            if mk not in memo:
                memo[mk] = self._soko_solvable_without(gone, clear_eye=clear_eye)
                agent.log(f'SOKO dig-break check: board {"still solvable" if memo[mk] else "UNSOLVABLE"} without the '
                          f'boulder at {gone} ({boulders} boulders, {holes} holes)')
                if memo[mk] and clear_eye is not None:
                    agent.log(f'SOKO dig-break conditional eye clearance: {clear_eye}; requires safe blind combat after break')
            if not memo[mk]:
                return None
        if timed and agent.blstats.time % 600 < 565:
            self._dig_waiting = True
            agent.search()
            return False     # wait for the window's end (the caller keeps the level while we wait)
        if (jf_config.SOKO_LOWER_COMBAT_V1 and not timed
                and 500 <= agent.blstats.time % 600 < 565
                and not agent.hostile_near(3)
                and agent.blstats.hunger_state < Hunger.HUNGRY):
            self._dig_waiting = True
            agent.search()
            return False
        self._dig_waiting = False
        d = agent.calc_direction(ay - 1, ax, by - 1, bx)
        if pick is None:
            agent.log(f'SOKO BOTHACK {tag}: monster pinned behind the boulder at {(bx, by)}: zapping {strike.text!r} '
                      f'to break it ({boulders} boulders, {holes} holes); Luck -1, no prayer until the next turn % 600')
            t0 = agent.blstats.time
            if t0 >= getattr(agent, '_luck_penalty_until', -1):
                agent._luck_penalty_until = (t0 // 600 + 1) * 600 + 2
            try:
                agent.zap(strike, d)
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO strike-break failed: {e}')
            finally:
                # (bug fix 2026-09-30) count the break even when the zap is cut short by another exception (dev122
                # s10287: neither 'result' nor 'failed' logged, the break went uncounted, a 2nd break passed the
                # real-boulder check and left 2 boulders for 3 holes). Once per turn: agent.update's message hook
                # counts 'falls apart' too (_boulder_msg_t)
                m = agent.message or ''
                self._dig_fractured = 'falls apart' in m or 'crumbling sound' in m or \
                    not utils.isin(agent.glyphs[by - 1:by, bx:bx + 1], G.BOULDER).any()
                if self._dig_fractured and getattr(agent, '_boulder_msg_t', None) != agent.blstats.time:
                    agent._boulder_msg_t = agent.blstats.time
                    lv.soko_broken = getattr(lv, 'soko_broken', 0) + 1
            if 'Nothing happens' in m or 'You wrest' in m:
                agent.inventory.mark_empty(strike)
            agent.log(f'SOKO strike-break result: {m[:100]!r}')
            agent.inventory.items.update(force=True)
            return False
        shield = agent.inventory.items.off_hand
        if (jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1) and not any(x is pick for x in agent.inventory.items):
            try:
                pick = agent.inventory.move_to_inventory(pick)
                agent.inventory.items.update(force=True)
            except (AgentPanic, AssertionError):
                return None
        if pick.object.name == 'dwarvish mattock' and shield is not None and shield.is_armor() and shield.equipped:
            try:
                agent.inventory.takeoff(shield)
                agent.inventory.items.update(force=True)
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO dig-break: shield would not come off: {e}')
                return None
            agent.log('SOKO dig-break: took the shield off for the mattock')
        # inventory updates (shield takeoff, earlier steps) rebuild the Item objects: re-fetch the digger by name
        # before get_letter (disc122: 818 AssertionErrors on a stale mattock)
        name = pick.object.name
        pick = next((i for i in agent.inventory.items if i.is_unambiguous() and i.object.name == name), None)
        if pick is None:
            agent.log(f'SOKO dig-break: {name} no longer in inventory')
            return None
        letter = agent.inventory.items.get_letter(pick)
        agent.log(f'SOKO BOTHACK {tag}: monster pinned behind the boulder at {(bx, by)}: breaking it with the '
                  f'{pick.object.name} ({boulders} boulders, {holes} holes, nutrition ~{est:.0f}); Luck -1, no prayer until the '
                  f'next turn % 600')
        t0 = agent.blstats.time
        retry = t0 < getattr(agent, '_luck_penalty_until', -1)
        if not retry:
            agent._luck_penalty_until = (t0 // 600 + 1) * 600 + 2
        try:
            with agent.atom_operation():
                agent.step(A.Command.APPLY)
                agent.type_text(letter)
                for _ in range(4):
                    m = agent.single_message or ''
                    if 'In what direction do you want to dig' in m:
                        agent.direction(d)
                        break
                    if 'You are now wielding' in m or '--More--' in m or agent._observation['misc'][2]:
                        agent.type_text(' ')
                    else:
                        break
        except (AgentPanic, AssertionError) as e:
            agent.log(f'SOKO dig-break failed: {e}')
        except Exception as e:  # noqa: BLE001 -- a preempting strategy mid-dig (dgb: 15 of 30 left no result)
            if os.environ.get("JF_SOKO_DIGBREAK_RETRY") != "1":
                raise
            agent.log(f'SOKO dig-break interrupted: {type(e).__name__}')
            # broken or not? the boulder square tells (a fracture we missed must not allow a second one)
            self._dig_fractured = not utils.isin(agent.glyphs[by - 1:by, bx:bx + 1], G.BOULDER).any()
            raise
        gone = not utils.isin(agent.glyphs[by - 1:by, bx:bx + 1], G.BOULDER).any()
        self._dig_fractured = 'falls apart' in (agent.message or '') or gone
        if 'welded to your hand' in (agent.message or ''):
            agent._pick_unusable = True     # a cursed weapon stays welded: never again this game (dgr: 302 retries)
        # (a retry only follows a dig that broke nothing, so this is the window's first fracture either way)
        agent.log(f'SOKO dig-break result: {(agent.message or "")[:100]!r}')
        agent.inventory.items.update(force=True)
        try:
            if agent.wield_best_melee_weapon():      # back to Excalibur: the pick is now in hand
                agent.log('SOKO dig-break: re-wielded the best melee weapon')
        except (AgentPanic, AssertionError):
            pass
        return False

    def _bh_trace(self, what, ax, ay, bx, by, ux, uy):
        """(ours) JF_SOKO_BLOCK_TRACE: what the game says while a push is blocked (deduplicated)."""
        if os.environ.get("JF_SOKO_BLOCK_TRACE") != "1":
            return
        agent = self.agent
        my, mx = by - 1 + uy, bx + ux
        g = agent.glyphs[my, mx]
        seen = MON.permonst(g).mname if MON.is_monster(g) else int(g)
        key = (what, agent.message, seen, (agent.blstats.x, agent.blstats.y))
        done = self.__dict__.setdefault('_bh_trace_seen', set())
        if key in done:
            return
        done.add(key)
        row = self._soko_screen_row(my)
        agent.log(f'SOKO TRACE {what}: at={(agent.blstats.x, agent.blstats.y)} push={(ax, ay)}->{(bx, by)} '
                  f'behind={(mx, my)}:{seen} msg={(agent.message or "")[:120]!r} row={row!r}')

    def _soko_identify(self):
        """(ours) JF_SOKO_STRICT: which stored map this level is, anchored on its down staircase (every map's '>'
        is where we arrive). The old match aligned on the top-left-most wall seen so far, which shifts while part
        of the level is unseen. Accept only a single map that contradicts no seen wall/floor. None: look more."""
        lv = self.agent.current_level()
        cache = self.__dict__.setdefault('_soko_ident', {})
        if lv.key() in cache:
            return cache[lv.key()]
        downs = list(zip(*utils.isin(lv.objects, G.STAIR_DOWN).nonzero()))
        if len(downs) != 1:
            # we arrive standing on the '>' (so it is not on our map yet): anchor on our square before any step --
            # exploring first took bots past boulders they could not get back past. The wall check rejects a
            # wrong anchor (Sokoban is premapped)
            downs = [(self.agent.blstats.y, self.agent.blstats.x)]
        sy, sx = int(downs[0][0]), int(downs[0][1])
        walls = utils.isin(lv.objects, G.WALL)
        floor = utils.isin(lv.objects, G.FLOOR) | utils.isin(lv.objects, G.DOORS) | utils.isin(lv.objects, G.TRAPS)
        H, W = walls.shape
        ok = []
        for i, (smap, answer) in enumerate(soko_solver.maps.items()):
            sm = soko_solver.convert_map(smap)
            oy, ox = sy - sm.pos[0], sx - sm.pos[1]
            h, w = sm.sokomap.shape
            if oy < 0 or ox < 0 or oy + h > H or ox + w > W:
                continue
            mw = np.zeros_like(walls)
            mw[oy:oy + h, ox:ox + w] = sm.sokomap == soko_solver.WALL
            bad = int((walls & ~mw).sum() + (floor & mw).sum())
            if bad == 0:
                ok.append((int((walls & mw).sum()), i, smap, answer, (oy, ox)))
        if len(ok) != 1:
            if getattr(self, '_soko_ident_logged', None) != (lv.key(), len(ok)):
                self._soko_ident_logged = (lv.key(), len(ok))
                self.agent.log(f'SOKO STRICT map not identified yet on {lv.key()}: {len(ok)} candidates')
            return None
        _, i, smap, answer, off = ok[0]
        sm = soko_solver.convert_map(smap)
        h, w = sm.sokomap.shape
        oy, ox = off
        # (ours) the stored plans push every boulder to one TARGET square past the holes; in the game a boulder
        # drops into the first open hole, and with more boulders than holes the spare one blocks the corridor to
        # the '<' (s10013 map #1). Validate/repair the plan against the real holes (Sokoban is premapped)
        holes = [(int(y) - oy, int(x) - ox) for y, x in zip(*utils.isin(lv.objects, G.TRAPS).nonzero())
                 if oy <= y < oy + h and ox <= x < ox + w]
        ups = [(int(y) - oy, int(x) - ox) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP).nonzero())
               if oy <= y < oy + h and ox <= x < ox + w]
        plan, info = soko_solver.real_plan(smap, answer, holes, ups[0] if ups else None)
        self.agent.log(f'SOKO STRICT plan check on {lv.key()}: {info}')
        if plan is None:
            cache[lv.key()] = None
            self._soko_drop(f'no valid plan ({info})')
        B = set((int(a), int(b)) for a, b in zip(*(sm.sokomap == soko_solver.BOULDER).nonzero()))
        H = set(holes)
        states = []
        for (y, x), (dy, dx) in plan:
            states.append(frozenset(B))
            B.remove((y, x))
            t = (y + dy, x + dx)
            if t in H:
                H.discard(t)
            else:
                B.add(t)
        states.append(frozenset(B))
        real_push = [True] * len(plan)
        answer = plan
        cache[lv.key()] = (i, answer, off, states, (h, w), real_push)
        self.agent.log(f'SOKO STRICT {lv.key()} = stored map #{i} at offset {off} ({len(plan)} pushes, '
                       f'{len(holes)} holes)')
        self._soko_dump(off, (h, w), 'at identification')
        return cache[lv.key()]

    def _soko_clear_upstairs(self, ident, push_bolder):
        """(ours) JF_SOKO_STRICT: all holes filled, but a leftover boulder (the maps have more boulders than holes)
        can still cut us off from the '<' -- the stored plans push every boulder to one TARGET square next to it.
        Exact search: BFS over pushes (orthogonal walking, never onto the '<'), shortest sequence that opens a path
        to the '<'; execute its first push. True if it pushed."""
        agent = self.agent
        i, answer, (oy, ox), states, (h, w), real_push = ident
        ups = list(zip(*utils.isin(agent.current_level().objects, G.STAIR_UP).nonzero()))
        if not ups:
            return False
        uy, ux = int(ups[0][0]) - oy, int(ups[0][1]) - ox
        if agent.bfs()[uy + oy, ux + ox] != -1:
            return False
        sm = soko_solver.convert_map(list(soko_solver.maps)[i]).sokomap
        floor = np.isin(sm, [soko_solver.EMPTY, soko_solver.BOULDER, soko_solver.TARGET])
        B0 = frozenset((int(y), int(x)) for y, x in zip(*utils.isin(agent.glyphs, G.BOULDER)[oy:oy + h, ox:ox + w].nonzero()))
        P0 = (agent.blstats.y - oy, agent.blstats.x - ox)
        D = ((-1, 0), (1, 0), (0, -1), (0, 1))

        def reach(p, B):
            seen, todo = {p}, [p]
            while todo:
                y, x = todo.pop()
                for dy, dx in D:
                    n = (y + dy, x + dx)
                    if 0 <= n[0] < h and 0 <= n[1] < w and floor[n] and n not in B and n not in seen:
                        seen.add(n)
                        todo.append(n)
            return seen

        from collections import deque
        start = (B0, min(reach(P0, B0)))
        prev = {start: None}
        q = deque([(B0, P0, 0)])
        goal = None
        while q and len(prev) < 20000:
            B, P, depth = q.popleft()
            R = reach(P, B)
            if (uy, ux) in R:
                goal = (B, min(R))
                break
            if depth >= 15:
                continue
            for (by, bx) in B:
                for dy, dx in D:
                    pp, t = (by - dy, bx - dx), (by + dy, bx + dx)
                    if pp in R and 0 <= t[0] < h and 0 <= t[1] < w and floor[t] and t not in B and t != (uy, ux):
                        B2 = (B - {(by, bx)}) | {t}
                        key = (B2, min(reach((by, bx), B2)))
                        if key not in prev:
                            prev[key] = ((B, min(R)), (pp, (dy, dx)))
                            q.append((B2, (by, bx), depth + 1))
        if goal is None:
            self._soko_drop('leftover boulder blocks the up stairs (no push sequence found)')
        seq = []
        k = goal
        while prev[k] is not None:
            k, push = prev[k]
            seq.append(push)
        seq.reverse()
        if not seq:
            return False
        (py, px), (dy, dx) = seq[0]
        agent.log(f'SOKO STRICT up stairs cut off by a leftover boulder: {len(seq)} pushes, next from {(py, px)} '
                  f'dir {(dy, dx)}')
        if not push_bolder(py + oy, px + ox, dy, dx):
            agent.search(3)
        return True

    def _soko_strict_step(self, push_bolder):
        """(ours) JF_SOKO_STRICT: one step of the stored solution, never a guess (David: 'Sokoban puzzles are
        deterministic, there's never any reason for a bad move'). The step is the one whose boulder set equals the
        board exactly; extra boulders are mimics (searched out); anything else is logged and the level dropped.
        True when solved."""
        agent = self.agent
        lv = agent.current_level()
        if not self._soko_puzzle_open(lv):
            ident = self.__dict__.get('_soko_ident', {}).get(lv.key())
            if ident and self._soko_clear_upstairs(ident, push_bolder):
                return False   # pushed a leftover boulder out of the way; look again
            if ident and not self.__dict__.setdefault('_soko_solved_logged', set()) >= {lv.key()}:
                self._soko_solved_logged.add(lv.key())
                agent.log(f'SOKO STRICT {lv.key()} solved (no holes left) after step '
                          f'{self.__dict__.get("_soko_done_k", {}).get(lv.key())}')
                self._soko_dump(ident[2], ident[4], 'when solved')
            return True
        ident = self._soko_identify()
        if ident is None:
            agent.exploration.explore1(None).run()
            n = self.__dict__.setdefault('_soko_ident_tries', {})
            n[lv.key()] = n.get(lv.key(), 0) + 1
            if n[lv.key()] > 20:
                self._soko_drop('map not identified')
            return False
        i, answer, (oy, ox), states, (h, w), real_push = ident
        bmap = utils.isin(agent.glyphs, G.BOULDER)
        real = frozenset((int(y), int(x)) for y, x in zip(*bmap[oy:oy + h, ox:ox + w].nonzero()))
        # the stored plans revisit boards (s10013 map #1: push a boulder east, walk round, push it back west), so
        # the board alone is ambiguous: take the first exact match at or after the step we last pushed
        done = self.__dict__.setdefault('_soko_done_k', {}).get(lv.key(), -1)
        diffs = [(len(real ^ st), k) for k, st in enumerate(states)]
        later = [(dd, k) for dd, k in diffs if k > done]
        best, k = min(later) if later else min(diffs)
        while k < len(answer) and not real_push[k]:
            k += 1   # phantom steps (a boulder already in its hole) change nothing
        tries = self.__dict__.setdefault('_soko_strict_tries', {})
        if best:
            extra = sorted(real - states[k])
            missing = sorted(states[k] - real)
            key = (lv.key(), k, tuple(extra), tuple(missing))
            tries[key] = tries.get(key, 0) + 1
            if tries[key] == 1:
                agent.log(f'SOKO STRICT board != stored step {k}: extra {extra} missing {missing}')
            if extra and not missing and tries[key] <= 3:
                # an extra 'boulder' is a mimic (Sokoban mimics pose as boulders): touch it
                dis = agent.bfs()
                for ey, ex in extra:
                    y, x = ey + oy, ex + ox
                    if (dis[max(0, y - 1):y + 2, max(0, x - 1):x + 2] != -1).any():
                        agent.go_to(y, x, stop_one_before=True)
                        agent.search(3)
                return False
            if tries[key] <= 3:
                agent.search(3)   # a monster over a square, a view not refreshed: look again
                return False
            self._soko_drop(f'board off the stored solution at step {k}: extra {extra} missing {missing}')
        if k >= len(answer):
            return True
        (y, x), (dy, dx) = answer[k]
        ty, tx = oy + y - dy, ox + x - dx
        key = (lv.key(), k, 'push')
        if agent.bfs()[ty, tx] == -1:
            tries[key] = tries.get(key, 0) + 1
            if tries[key] > 20:
                self._soko_drop(f'push position {(ty, tx)} of step {k} unreachable')
            agent.search(3)
            return False
        if push_bolder(ty, tx, dy, dx):
            self._soko_done_k[lv.key()] = k
            self._soko_last_push_t = agent.blstats.time
            n_done = sum(real_push[:k + 1])
            if n_done % 20 == 0 or k == len(answer) - 1:
                agent.log(f'SOKO STRICT {lv.key()} progress: step {k + 1}/{len(answer)} ({n_done}/{sum(real_push)} pushes)')
        else:
            tries[key] = tries.get(key, 0) + 1
            if tries[key] > 10:
                self._soko_drop(f'push of step {k} at {(ty, tx)} dir {(dy, dx)} failed 10 times', ty + dy)
            agent.search(3)
        return False

    def _soko_screen_row(self, y):
        try:
            row = bytes(self.agent.last_observation['tty_chars'][y + 1]).decode(errors='replace')
            return row.replace('\0', ' ').strip()
        except Exception:
            return '?'

    def _soko_dump(self, off, shape, when):
        """(ours) diagnostic: the Sokoban map window as the game shows it, and our square in map coordinates."""
        (oy, ox), (h, w) = off, shape
        bl = self.agent.blstats
        rows = [self._soko_screen_row_raw(y)[ox:ox + w] for y in range(oy, oy + h)]
        self.agent.log(f'SOKO MAP {when}: us at map {(bl.y - oy, bl.x - ox)}\n' + '\n'.join(rows))

    def _soko_screen_row_raw(self, y):
        try:
            return bytes(self.agent.last_observation['tty_chars'][y + 1]).decode(errors='replace').replace('\0', ' ')
        except Exception:
            return '?' * 80

    def _soko_drop(self, reason, y=None):
        self._last_soko_drop_reason = str(reason)[:160]
        ident = self.__dict__.get('_soko_ident', {}).get(self.agent.current_level().key())
        if ident:
            self._soko_dump(ident[2], ident[4], f'at drop ({reason})')
        elif os.environ.get("JF_SOKO_DUMP") == "1":
            rows = [bytes(r).decode(errors='replace').replace('\0', ' ') for r in self.agent.last_observation['tty_chars']]
            traps = [(int(a) + 1, int(b)) for a, b in zip(*utils.isin(self.agent.current_level().objects, G.TRAPS).nonzero())]
            self.agent.log(f'SOKO DUMP at drop ({reason}); remembered traps (tty row, col): {traps}\n' +
                           '\n'.join(f'{yy:2d} {rows[yy][20:62]}' for yy in range(1, 22)))
        """(ours) drop the current Sokoban level: log why (JF_SOKO_MB drop diagnosis), remember it for the return
        trip (JF_SOKO_RETURN), move the tour on."""
        lv = self.agent.current_level().key()
        # (2026-09-30) JF_LUNA_STUCK: before giving the level up, Luna looks at the whole situation and acts (luna_stuck.py)
        if os.environ.get('JF_LUNA_STUCK') == '1':
            hold = self.__dict__.setdefault('_luna_hold', {})
            if self.agent.blstats.time < hold.get(lv, -1):
                self.agent.search()
                raise AgentPanic('luna hold')
            from . import luna_stuck
            if luna_stuck.consult(self.agent, reason):
                hold[lv] = self.agent.blstats.time + int(os.environ.get('JF_LUNA_HOLD', 20))
                for d in ('_bh_block', '_endgame_refused', '_endgame_refused_t', '_bh_back', '_bh_offtable'):
                    self.__dict__.pop(d, None)     # try the blocked push afresh after its action
                raise AgentPanic('luna acted')
        # (bug fix 2026-09-29) SOKO_BREAKTHROUGH: on the top level, one or two boulders from the prize, don't walk away --
        # b22_0: 11 games reached it, 2 got the prize; 8 dropped it (4 pinned monsters incl. a stationary giant mimic,
        # 4 'no solution' positions). dig.c: a pick fractures a Sokoban boulder (Luck -1 each, trap.c sokoban_guilt).
        if (jf_config.SOKO_BREAKTHROUGH or jf_config.SOKO_TOP_RESCUE_V1) and lv == (Level.SOKOBAN, 1) and \
                lv not in self.__dict__.get('_bt_failed', set()) and \
                self.__dict__.get('_bh_tags', {}).get(lv) in self._BT_PRIZE:
            can_bt = self._bt_pick() is not None or self._bt_strike() is not None
            if not can_bt and jf_config.SOKO_TOP_RESCUE_V1:
                # Even without a pick-axe, rescue if any prize closet is already reachable with 0 boulder breaks!
                can_bt = self._soko_bt_min_boulders() == 0
            if can_bt and (jf_config.SOKO_BREAKTHROUGH or self._soko_bt_min_boulders() is not None):
                self._soko_breakthrough = lv
                self._bt_start = self.agent.blstats.time
                self._bt_breaks = 0
                self.agent.log(f'SOKO BREAKTHROUGH instead of dropping the top level ({reason})')
                raise AgentPanic('sokoban breakthrough')
        if (jf_config.SOKO_41_HOLE_RESCUE_V1 and lv == (Level.SOKOBAN, 1)
                and not getattr(self, '_soko_hole_rescue_failed', False)
                and self.__dict__.get('_bh_tags', {}).get(lv) in self._BT_PRIZE):
            info = self._soko_41_cut_hole_info(self.agent.current_level())
            if info is not None:
                self._soko_hole_rescue = info
                self.agent.log(
                    f'SOKO_41_HOLE_RESCUE_V1 instead of dropping 4:1 ({reason}): '
                    f'hole={info["hole"]} stance={info["stance"]} exit_mode={info["exit_mode"]} '
                    f'phase={info["phase"]}'
                )
                raise AgentPanic('sokoban 4:1 cut-hole rescue')
        # SOKO_DROP_ONLY_RESCUE_V5: Strictly inside _soko_drop() ONLY (0% pre-drop divergence).
        # Before giving up on a pinned-monster drop on 4:1-4:3, try (1) bag-aware dig-break / striking
        # with 4:4 earth-scroll backup, then (2) bounded offensive-wand / gold-coin barrage at the pinned square.
        if (jf_config.SOKO_DROP_ONLY_RESCUE_V5
                and lv in ((Level.SOKOBAN, 1), (Level.SOKOBAN, 2), (Level.SOKOBAN, 3))
                and ('blocked for 300 turns' in reason or 'monster behind boulder' in reason)):
            last_bp = getattr(self, '_last_soko_blocked_push', None)
            if last_bp is not None and last_bp[0] == lv:
                _, bp_ax, bp_ay, bp_bx, bp_by, bp_tag = last_bp
                bp_key = (lv, int(bp_bx), int(bp_by))
                ag_ = self.agent
                bl_ = ag_.blstats
                stance_bp = (int(bp_ay - 1), int(bp_ax))
                # Step 1: Bag-aware last-resort boulder break (pick-axe / mattock / wand of striking)
                tried_brk = self.__dict__.setdefault('_soko_drop_break_tried', set())
                if (bp_key not in tried_brk
                        and os.environ.get("JF_SOKO_DIGBREAK") == "1"
                        and bl_.hunger_state < Hunger.FAINTING
                        and not ag_.character.prop.polymorph
                        and not ag_.hands_welded()):
                    ag_.inventory.items.update(force=True)
                    shield_bp = ag_.inventory.items.off_hand
                    shield_cursed_bp = bool(shield_bp is not None and shield_bp.is_armor() and shield_bp.status == Item.CURSED)
                    all_inv_bp = list(flatten_items(ag_.inventory.items))
                    tool_bp = next((i for i in all_inv_bp if i.is_unambiguous() and i.object.name == 'pick-axe' and i.status != Item.CURSED), None)
                    if tool_bp is None and not shield_cursed_bp:
                        tool_bp = next((i for i in all_inv_bp if i.is_unambiguous() and i.object.name == 'dwarvish mattock' and i.status != Item.CURSED), None)
                    if tool_bp is None and jf_config.SOKO_STRIKE_BREAK:
                        tool_bp = next((i for i in all_inv_bp if i.is_wand() and i.is_unambiguous() and i.object.name == 'striking'
                                        and not ag_.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
                    if tool_bp is not None:
                        tried_brk.add(bp_key)
                        _bp_bag = (not any(x is tool_bp for x in ag_.inventory.items)) if (
                            jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 or jf_config.SOKO_DROP_ELIM_V10
                        ) else (getattr(tool_bp, 'container', None) is not None)
                        if _bp_bag:
                            try:
                                ag_.inventory.move_to_inventory(tool_bp)
                                ag_.inventory.items.update(force=True)
                            except (AgentPanic, AssertionError) as e:
                                ag_.log(f'SOKO_DROP_ONLY_RESCUE_V5 extract tool failed: {e}')
                        if (int(ag_.blstats.y), int(ag_.blstats.x)) != stance_bp:
                            try:
                                if int(ag_.bfs()[stance_bp]) >= 0:
                                    ag_.go_to(*stance_bp)
                            except (AgentPanic, AssertionError):
                                pass
                        r_brk = self._soko_dig_break(bp_ax, bp_ay, bp_bx, bp_by, bp_tag, last_resort=True, drop_rescue=True)
                        if r_brk is not None:
                            for d_ in ('_bh_block', '_endgame_refused', '_endgame_refused_t', '_bh_back', '_bh_offtable'):
                                self.__dict__.pop(d_, None)
                            self.__dict__.get('_soko_recover_mode', set()).discard(lv)
                            ag_.log(f'SOKO_DROP_ONLY_RESCUE_V5 dig-break rescued {lv} ({reason})')
                            raise AgentPanic('soko drop dig-break')
                # Step 2: Bounded wand / gold-coin barrage strictly inside _soko_drop()
                tried_bar = self.__dict__.setdefault('_soko_drop_barrage_tried', set())
                if (bp_key not in tried_bar
                        and bl_.hunger_state < Hunger.FAINTING
                        and not ag_.character.prop.polymorph
                        and not ag_.character.prop.blind
                        and not ag_.hostile_near(1)):
                    tried_bar.add(bp_key)
                    if (int(ag_.blstats.y), int(ag_.blstats.x)) != stance_bp:
                        try:
                            if int(ag_.bfs()[stance_bp]) >= 0:
                                ag_.go_to(*stance_bp)
                        except (AgentPanic, AssertionError):
                            pass
                    if (int(ag_.blstats.y), int(ag_.blstats.x)) == stance_bp:
                        d_bp = ag_.calc_direction(bp_ay - 1, bp_ax, bp_by - 1, bp_bx)
                        pin_y, pin_x = int(2 * bp_by - bp_ay - 1), int(2 * bp_bx - bp_ax)
                        acted_bar = False
                        ok_atk = {'cold', 'fire', 'lightning', 'magic missile', 'death', 'striking'}
                        had_mon = bool(0 <= pin_y < ag_.glyphs.shape[0] and 0 <= pin_x < ag_.glyphs.shape[1]
                                       and ag_.monster_tracker.monster_mask[pin_y, pin_x])
                        had_invis = bool((jf_config.SOKO_DROP_ELIM_V8 or jf_config.SOKO_DROP_ELIM_V10)
                                         and 0 <= pin_y < ag_.glyphs.shape[0] and 0 <= pin_x < ag_.glyphs.shape[1]
                                         and ag_.glyphs[pin_y, pin_x] in G.INVISIBLE_MON)
                        quiet_throws = 0
                        _bar_steps = 100 if (jf_config.SOKO_DROP_ELIM_V8 or jf_config.SOKO_DROP_ELIM_V10) else 30
                        for _step in range(_bar_steps):
                            if ag_.hostile_near(1) or ag_.blstats.hitpoints * 2 < ag_.blstats.max_hitpoints or ag_.character.prop.blind:
                                break
                            if (int(ag_.blstats.y), int(ag_.blstats.x)) != stance_bp:
                                break
                            ag_.inventory.items.update(force=True)
                            # Try safe offensive wand over boulder first
                            vis_bp = ag_.get_visible_monsters()
                            dy_bp, dx_bp = int(bp_by - bp_ay), int(bp_bx - bp_ax)
                            _wand_pool = list(flatten_items(ag_.inventory.items)) if jf_config.SOKO_DROP_ELIM_V8 else ag_.inventory.items
                            atk_w = next((
                                i for i in _wand_pool
                                if i.is_wand() and i.objs and i.shop_status != Item.UNPAID
                                and not ag_.inventory.is_known_empty(i) and i.comment != 'EMPT'
                                and not (callable(getattr(i, 'has_known_empty_charges', None)) and i.has_known_empty_charges())
                                and any(o.name in ok_atk for o in i.objs)
                                and not any(o.name in ('digging', 'teleportation', 'polymorph', 'wishing') for o in i.objs)
                                and ag_.wand_ray_self_safe(i, i.object.name if i.is_unambiguous() else 'cold', dy_bp, dx_bp, vis_bp)
                            ), None)
                            if atk_w is not None:
                                if jf_config.SOKO_DROP_ELIM_V8 and not any(x is atk_w for x in ag_.inventory.items):
                                    try:
                                        atk_w = ag_.inventory.move_to_inventory(atk_w)
                                        ag_.inventory.items.update(force=True)
                                    except (AgentPanic, AssertionError):
                                        atk_w = None
                            if atk_w is not None:
                                acted_bar = True
                                ag_.log(f'SOKO_DROP_ONLY_RESCUE_V5 zapping {atk_w.text!r} over boulder ({_step + 1}/{_bar_steps})')
                                try:
                                    ag_.zap(atk_w, d_bp)
                                except (AgentPanic, AssertionError):
                                    break
                                if 'Nothing happens' in (ag_.message or '') or 'You wrest' in (ag_.message or ''):
                                    ag_.inventory.mark_empty(atk_w)
                            else:
                                coin = next((i for i in ag_.inventory.items if i.category == nh.COIN_CLASS and i.count > 0), None)
                                if coin is None:
                                    break
                                acted_bar = True
                                try:
                                    ag_.fire(coin, d_bp)
                                except (AgentPanic, AssertionError):
                                    break
                            m_bar = ag_.message or ''
                            if 'You kill' in m_bar or 'is killed' in m_bar:
                                ag_.log(f'SOKO_DROP_ONLY_RESCUE_V5 killed pinned blocker on {lv}!')
                                break
                            if any(w in m_bar for w in ('hit', 'miss', 'hurt', 'burn', 'freez', 'shock', 'strike', 'zap', 'thud')):
                                quiet_throws = 0
                            else:
                                quiet_throws += 1
                                if quiet_throws >= (25 if had_invis else 6):
                                    break
                            if had_invis and (_step + 1) % 15 == 0:
                                # Probe whether the invisible monster behind the boulder is dead/gone
                                try:
                                    ag_.direction(d_bp)
                                    if (int(ag_.blstats.y), int(ag_.blstats.x)) != stance_bp:
                                        ag_.log(f'SOKO_DROP_ELIM_V8 cleared invisible blocker on {lv} after {_step + 1} shots!')
                                        break
                                except (AgentPanic, AssertionError):
                                    break
                            if had_mon and 0 <= pin_y < ag_.glyphs.shape[0] and 0 <= pin_x < ag_.glyphs.shape[1]:
                                if not ag_.monster_tracker.monster_mask[pin_y, pin_x]:
                                    break
                        if acted_bar:
                            for d_ in ('_bh_block', '_endgame_refused', '_endgame_refused_t', '_bh_back', '_bh_offtable'):
                                self.__dict__.pop(d_, None)
                            raise AgentPanic('soko drop barrage')
        if jf_config.SOKO_DROP_RESCUE_V6:
            self._soko_drop_rescue_v6(reason)
        if (jf_config.SOKO_DROP_ELIM_V8
                and lv in (
                    ((Level.SOKOBAN, 1), (Level.SOKOBAN, 2), (Level.SOKOBAN, 3), (Level.SOKOBAN, 4))
                    if jf_config.SOKO_DROP_ELIM_V9
                    else ((Level.SOKOBAN, 1), (Level.SOKOBAN, 2), (Level.SOKOBAN, 3))
                )
                and (
                    'blocked for 300 turns' in reason
                    or 'monster behind boulder' in reason
                    or (jf_config.SOKO_DROP_ELIM_V9 and 'pit walk failed' in reason)
                )):
            last_bp = getattr(self, '_last_soko_blocked_push', None)
            if last_bp is not None and last_bp[0] == lv:
                _, bp_ax, bp_ay, bp_bx, bp_by, _ = last_bp
                bp_key = (lv, int(bp_bx), int(bp_by))
                tried_v8 = self.__dict__.setdefault('_soko_drop_v8_barrage_tried', set())
                ag_ = self.agent
                bl_ = ag_.blstats
                stance_bp = (int(bp_ay - 1), int(bp_ax))
                _v9_passive = frozenset({
                    'floating eye', 'brown pudding', 'black pudding',
                    'blue jelly', 'spotted jelly', 'ochre jelly',
                    'acid blob', 'gelatinous cube', 'gas spore', 'shrieker',
                    'violet fungus', 'yellow mold', 'brown mold', 'green mold', 'red mold',
                })
                def _v9_active_adj(ag_c):
                    if not jf_config.SOKO_DROP_ELIM_V9:
                        return ag_c.hostile_near(1)
                    bl_c = ag_c.blstats
                    return any(
                        max(abs(int(m[1]) - int(bl_c.y)), abs(int(m[2]) - int(bl_c.x))) <= 1
                        and not ag_c.monster_tracker.peaceful_monster_mask[m[1], m[2]]
                        and (m[3] is None or (getattr(m[3], 'mmove', 12) > 0 and getattr(m[3], 'mname', '') not in _v9_passive))
                        for m in ag_c.get_visible_monsters()
                    )
                if (bp_key not in tried_v8
                        and bl_.hunger_state < Hunger.FAINTING
                        and not ag_.character.prop.polymorph
                        and not ag_.character.prop.blind
                        and not _v9_active_adj(ag_)):
                    tried_v8.add(bp_key)
                    if jf_config.SOKO_DROP_ELIM_V9:
                        # Unpack coins or thrown projectiles from bags if none in main pack
                        if not any((i.category == nh.COIN_CLASS or i.is_thrown_projectile()) and i.count > 0 and not i.equipped
                                   for i in ag_.inventory.items):
                            for cand_v9 in list(flatten_items(ag_.inventory.items)):
                                if any(x is cand_v9 for x in ag_.inventory.items) or cand_v9.shop_status == Item.UNPAID:
                                    continue
                                if (cand_v9.category == nh.COIN_CLASS or cand_v9.is_thrown_projectile()) and cand_v9.count > 0:
                                    try:
                                        ag_.inventory.move_to_inventory(cand_v9)
                                        ag_.inventory.items.update(force=True)
                                    except (AgentPanic, AssertionError):
                                        pass
                                    break
                    if (int(ag_.blstats.y), int(ag_.blstats.x)) != stance_bp:
                        try:
                            if int(ag_.bfs()[stance_bp]) >= 0:
                                ag_.go_to(*stance_bp)
                        except (AgentPanic, AssertionError):
                            pass
                    if (int(ag_.blstats.y), int(ag_.blstats.x)) == stance_bp:
                        d_bp = ag_.calc_direction(bp_ay - 1, bp_ax, bp_by - 1, bp_bx)
                        pin_y, pin_x = int(2 * bp_by - bp_ay - 1), int(2 * bp_bx - bp_ax)
                        acted_bar = False
                        had_mon = bool(0 <= pin_y < ag_.glyphs.shape[0] and 0 <= pin_x < ag_.glyphs.shape[1]
                                       and ag_.monster_tracker.monster_mask[pin_y, pin_x])
                        had_invis = bool(0 <= pin_y < ag_.glyphs.shape[0] and 0 <= pin_x < ag_.glyphs.shape[1]
                                         and ag_.glyphs[pin_y, pin_x] in G.INVISIBLE_MON)
                        quiet_throws = 0
                        for _step in range(100):
                            if _v9_active_adj(ag_) or ag_.blstats.hitpoints * 2 < ag_.blstats.max_hitpoints or ag_.character.prop.blind:
                                break
                            if (int(ag_.blstats.y), int(ag_.blstats.x)) != stance_bp:
                                break
                            ag_.inventory.items.update(force=True)
                            coin = next((i for i in ag_.inventory.items if i.category == nh.COIN_CLASS and i.count > 0), None)
                            if coin is None and jf_config.SOKO_DROP_ELIM_V9:
                                coin = next((i for i in ag_.inventory.items if i.is_thrown_projectile() and i.count > 0 and not i.equipped), None)
                            if coin is None:
                                break
                            acted_bar = True
                            try:
                                ag_.fire(coin, d_bp)
                            except (AgentPanic, AssertionError):
                                break
                            m_bar = ag_.message or ''
                            if 'You kill' in m_bar or 'is killed' in m_bar:
                                ag_.log(f'SOKO_DROP_ELIM_V8 killed pinned blocker on {lv} after {_step + 1} coins!')
                                break
                            if any(w in m_bar for w in ('hit', 'miss', 'hurt', 'thud', 'something')):
                                quiet_throws = 0
                            else:
                                quiet_throws += 1
                                if quiet_throws >= (25 if had_invis else 6):
                                    break
                            if had_invis and (_step + 1) % 15 == 0:
                                try:
                                    ag_.direction(d_bp)
                                    if (int(ag_.blstats.y), int(ag_.blstats.x)) != stance_bp:
                                        ag_.log(f'SOKO_DROP_ELIM_V8 cleared invisible blocker on {lv} after {_step + 1} coins!')
                                        break
                                except (AgentPanic, AssertionError):
                                    break
                            if had_mon and 0 <= pin_y < ag_.glyphs.shape[0] and 0 <= pin_x < ag_.glyphs.shape[1]:
                                if not ag_.monster_tracker.monster_mask[pin_y, pin_x]:
                                    break
                        if acted_bar:
                            for d_ in ('_bh_block', '_endgame_refused', '_endgame_refused_t', '_bh_back', '_bh_offtable'):
                                self.__dict__.pop(d_, None)
                            raise AgentPanic('soko drop v8 barrage')
        dk_earth = bool(jf_config.SOKO_DROP_KILLER_V4 or jf_config.SOKO_DROP_ONLY_RESCUE_V5 or jf_config.SOKO_DROP_RESCUE_V6 or jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_DROP_ELIM_V10)
        have_e_pre = self._soko_41_earth_scroll_count() if dk_earth else 0
        _earth_dl_cnt = self.__dict__.get('_soko_earth_deadlock_count', {})
        _earth_dl_ok = (
            (_earth_dl_cnt.get(lv, 0) < (2 if lv == (Level.SOKOBAN, 1) else 1))
            if jf_config.SOKO_DROP_ELIM_V11
            else (lv not in self.__dict__.get('_soko_earth_deadlock_used', set()))
        )
        if (jf_config.SOKO_DROP_RESCUE_V3
                and lv in ((Level.SOKOBAN, 1), (Level.SOKOBAN, 2), (Level.SOKOBAN, 3))
                and _earth_dl_ok
                and (not getattr(self, '_soko_hole_rescue_failed', False) or (dk_earth and have_e_pre >= 1))):
            lv_obj = self.agent.current_level()
            bl_ = self.agent.blstats
            bmap_ = self.soko_boulders() if os.environ.get("JF_SOKO_GUARD") == "1" else utils.isin(self.agent.glyphs, G.BOULDER)
            n_b_ = int(bmap_.sum())
            holes_s_ = set((int(yy), int(xx)) for yy, xx in zip(*utils.isin(lv_obj.objects, G.TRAPS).nonzero())) | set(getattr(lv_obj, 'soko_holes', ()))
            n_h_ = len(holes_s_)
            has_gray_stone = any(
                i.objs and i.category == nh.GEM_CLASS
                and any(o.name in ('luckstone', 'loadstone', 'touchstone', 'flint') for o in i.objs)
                and not (i.is_unambiguous() and i.object.name in ('touchstone', 'flint'))
                for i in self.agent.inventory.items
            )
            _max_nh_earth = 16 if ((jf_config.SOKO_DROP_ELIM_V8 or jf_config.SOKO_DROP_ELIM_V10) and lv == (Level.SOKOBAN, 1)) else 8
            dk4_deadlock = bool(
                dk_earth
                and 1 <= n_h_ <= _max_nh_earth
                and (n_b_ < n_h_ if (jf_config.SOKO_DROP_RESCUE_V6 and not jf_config.SOKO_DROP_ELIM_V7 and not jf_config.SOKO_DROP_ELIM_V10)
                     else (n_b_ < n_h_ or 'no solution' in reason or 'no more moves' in reason))
            )
            dk4_is_top = bool(dk_earth and lv == (Level.SOKOBAN, 1))
            _earth_h_lim = Hunger.FAINTING if ((jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_DROP_ELIM_V10) and dk4_is_top) else Hunger.WEAK
            if (((n_b_ < n_h_ and 1 <= n_h_ - n_b_ <= 6) or dk4_deadlock)
                    and bl_.hunger_state < _earth_h_lim
                    and not self.agent.character.prop.blind
                    and not self.agent.character.prop.hallu
                    and not self.agent.character.prop.polymorph
                    and (dk4_is_top or not has_gray_stone)
                    and (dk4_is_top or bl_.time >= getattr(self.agent, '_luck_penalty_until', -1))):
                # Find a reachable open 3x3 room center with a 2-step cardinal push exit
                dis_ = self.agent.bfs()
                H_, W_ = lv_obj.walkable.shape
                blocked_t = (utils.isin(lv_obj.objects, G.WALL | G.BARS | G.DOOR_CLOSED | G.STAIR_UP | G.STAIR_DOWN | G.TRAPS)
                             | bmap_)
                best_open = None
                best_relaxed = None
                for cy in range(2, H_ - 2):
                    for cx in range(2, W_ - 2):
                        if dis_[cy, cx] < 0 or blocked_t[cy, cx]:
                            continue
                        # Need at least one cardinal 2-step exit so we can push out of the boulder ring
                        edir = None
                        for ddy, ddx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            ny, nx = cy + ddy, cx + ddx
                            ey, ex = cy + 2 * ddy, cx + 2 * ddx
                            if (0 <= ey < H_ and 0 <= ex < W_
                                    and lv_obj.walkable[ny, nx] and not blocked_t[ny, nx]
                                    and lv_obj.walkable[ey, ex] and not blocked_t[ey, ex]):
                                edir = (ddy, ddx)
                                break
                        if edir is None:
                            continue
                        if lv_obj.walkable[cy - 1:cy + 2, cx - 1:cx + 2].all() and not blocked_t[cy - 1:cy + 2, cx - 1:cx + 2].any():
                            cand = (int(dis_[cy, cx]), cy, cx, edir)
                            if best_open is None or cand[0] < best_open[0]:
                                best_open = cand
                        elif dk_earth:
                            free_nb = int((lv_obj.walkable[cy - 1:cy + 2, cx - 1:cx + 2] & ~blocked_t[cy - 1:cy + 2, cx - 1:cx + 2]).sum()) - 1
                            _min_free_nb = 2 if (jf_config.SOKO_DROP_ELIM_V11 and dk4_is_top) else 4
                            if free_nb >= _min_free_nb:
                                cand_r = (-free_nb, int(dis_[cy, cx]), cy, cx, edir)
                                if best_relaxed is None or cand_r < best_relaxed:
                                    best_relaxed = cand_r
                if best_open is None and best_relaxed is not None:
                    best_open = (best_relaxed[1], best_relaxed[2], best_relaxed[3], best_relaxed[4])
                if best_open is not None:
                    _, cy, cx, edir = best_open
                    self.__dict__.setdefault('_soko_earth_deadlock_used', set()).add(lv)
                    _ec = self.__dict__.setdefault('_soko_earth_deadlock_count', {})
                    _ec[lv] = _ec.get(lv, 0) + 1
                    have_e = self._soko_41_earth_scroll_count() >= 1
                    self._soko_hole_rescue = {
                        'mode': 'open_room',
                        'target_lv': lv,
                        'stance': (cy, cx),
                        'exit_dir': edir,
                        'phase': 'plug' if have_e else 'fetch_44',
                        'need_scrolls': 1,
                        'checked_cells': [],
                        'started': int(bl_.time),
                        'tries': 0,
                        'unreach': 0,
                    }
                    self.agent.log(
                        f'SOKO_DROP_RESCUE_V3 open-room earth rescue instead of dropping {lv} ({reason}): '
                        f'boulders={n_b_} holes={n_h_} stance={(cy, cx)} exit_dir={edir} phase={self._soko_hole_rescue["phase"]}'
                    )
                    raise AgentPanic('sokoban open-room earth rescue')
        # (2026-09-30) SOKO_PIT_WALK: the entry level's traps are pits, not holes (sokoban.des soko4-*), and a Sokoban pit
        # is crawled out of like any other (trap.c climb_pit; no sokoban_guilt): a dead entry board still leads up. dev50:
        # 3 of 8 'no solution' drops were entry levels (s20802: an ogre lord's scroll of earth walled the pits off)
        if jf_config.SOKO_PIT_WALK and lv == (Level.SOKOBAN, 4) and \
                self.__dict__.setdefault('_pit_walk_tries', {}).get(lv, 0) < 2:
            self._pit_walk_tries[lv] = self._pit_walk_tries.get(lv, 0) + 1
            self._soko_pit_walk = lv
            self._pw_start = self.agent.blstats.time
            self._pw_stuck = 0
            self._pw_breaks = 0
            self._pw_dig_tries = 0
            self._pw_pea_wait = 0
            self._pw_pea_retreats = 0
            self._pw_retreat_until = -1
            self._pw_push_tries = 0
            self._pw_sq_tries = 0
            self.agent.log(f'SOKO PIT_WALK instead of dropping the entry level ({reason}): walking through the pits to <')
            raise AgentPanic('sokoban pit walk')
        if jf_config.NEON_FALLBACK_MONITOR_V1 and self._neon_monitor().consult_soko_drop(reason):
            for d in ('_bh_block', '_endgame_refused', '_endgame_refused_t', '_endgame_giveup', '_bh_back', '_bh_offtable'):
                self.__dict__.pop(d, None)
            raise AgentPanic('neon soko drop rescue')
        row = self._soko_screen_row(y if y is not None else self.agent.blstats.y)
        self.agent.log(f'SOKO DROP {lv} reason={reason} msg={(self.agent.message or "")[:90]!r} row={row!r}')
        if os.environ.get("JF_SOKO_BLOCK_TRACE") == "1":
            self.agent.log('SOKO TRACE inventory at drop: ' + '; '.join(
                f'{i.text}{" [equipped]" if i.equipped else ""}' for i in self.agent.inventory.items))
        self.__dict__.setdefault('_soko_dropped', set()).add(lv)
        self.agent.stats_logger.log_event('sokoban_dropped')
        self.milestone = Milestone(int(self.milestone) + 1)
        self._stop_after_soko()
        raise AgentPanic(f'sokoban level dropped: {reason}')

    _BT_PRIZE = {'soko-4a': [(42, 15), (42, 17), (42, 19)], 'soko-4b': [(42, 14), (42, 16), (42, 18)]}  # (x, tty row)

    def _soko_drop_rescue_v6(self, reason):
        """SOKO_DROP_RESCUE_V6: strictly inside _soko_drop() (0% pre-drop divergence).
        Recovers blocked-monster drops across 4:1-4:4 via:
          (1) Zero-Luck gold-coin barrage ('t $ <dir>') + offensive wands with periodic push-probes
          (2) Unconditional pick-axe/mattock/striking break on the blocking boulder if spare boulder exists
        """
        import re
        import time
        ag = self.agent
        lv_obj = ag.current_level()
        lv = lv_obj.key()
        if lv[0] != Level.SOKOBAN:
            return
        bl = ag.blstats
        if jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_DROP_ELIM_V10:
            _PASSIVE_SESSILE = frozenset({
                'floating eye', 'brown pudding', 'black pudding',
                'blue jelly', 'spotted jelly', 'ochre jelly',
                'acid blob', 'gelatinous cube', 'gas spore', 'shrieker',
                'violet fungus', 'yellow mold', 'brown mold', 'green mold', 'red mold',
            })
            _active_adj = any(
                max(abs(int(m[1]) - int(bl.y)), abs(int(m[2]) - int(bl.x))) <= 1
                and not ag.monster_tracker.peaceful_monster_mask[m[1], m[2]]
                and (m[3] is None or (getattr(m[3], 'mmove', 12) > 0 and getattr(m[3], 'mname', '') not in _PASSIVE_SESSILE))
                for m in ag.get_visible_monsters()
            )
        else:
            _active_adj = ag.hostile_near(1)
        if bl.hunger_state >= Hunger.FAINTING or ag.character.prop.polymorph or ag.character.prop.blind or _active_adj:
            return
        bmap = self.soko_boulders() if os.environ.get("JF_SOKO_GUARD") == "1" else utils.isin(ag.glyphs, G.BOULDER)
        H, W = bmap.shape
        holes_s = set((int(yy), int(xx)) for yy, xx in zip(*utils.isin(lv_obj.objects, G.TRAPS).nonzero())) | set(getattr(lv_obj, 'soko_holes', ()))
        boulders_s = set((int(yy), int(xx)) for yy, xx in zip(*bmap.nonzero()))
        holes_s -= boulders_s

        # 1) Identify target push (stance_y, stance_x) -> boulder (b_y, b_x)
        target = None
        m = re.search(r'move \((\d+),\s*(\d+)\)->\((\d+),\s*(\d+)\)', str(reason))
        if m is not None:
            x1, y1, x2, y2 = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            # BotHack emits boulder_from -> boulder_to: (x1, y1) is the boulder and (x2, y2) is its destination.
            if 0 <= y1 - 1 < H and 0 <= x1 < W and bmap[y1 - 1, x1]:
                bby, bbx = y1 - 1, x1
                dy_, dx_ = (y2 - 1) - bby, x2 - bbx
                sy, sx = bby - dy_, bbx - dx_
                if 0 <= sy < H and 0 <= sx < W:
                    target = (sy, sx, bby, bbx)
            elif 0 <= y2 - 1 < H and 0 <= x2 < W and bmap[y2 - 1, x2]:
                target = (y1 - 1, x1, y2 - 1, x2)
        if target is None:
            last_bp = getattr(self, '_last_soko_blocked_push', None)
            if last_bp is not None and last_bp[0] == lv:
                _, ax, ay, bx, by, _ = last_bp
                if 0 <= by - 1 < H and 0 <= bx < W and bmap[by - 1, bx]:
                    target = (int(ay - 1), int(ax), int(by - 1), int(bx))
                elif 0 <= ay - 1 < H and 0 <= ax < W and bmap[ay - 1, ax]:
                    bby, bbx = int(ay - 1), int(ax)
                    dy_, dx_ = int(by - 1) - bby, int(bx) - bbx
                    if 0 <= bby - dy_ < H and 0 <= bbx - dx_ < W:
                        target = (bby - dy_, bbx - dx_, bby, bbx)
        if target is None and getattr(lv_obj, 'soko_blocks', None):
            dis = ag.bfs()
            for (py, px) in sorted(lv_obj.soko_blocks):
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    bby, bbx = int(py) - dy, int(px) - dx
                    sy, sx = bby - dy, bbx - dx
                    if (0 <= bby < H and 0 <= bbx < W and bmap[bby, bbx]
                            and 0 <= sy < H and 0 <= sx < W and int(dis[sy, sx]) >= 0):
                        target = (sy, sx, bby, bbx)
                        break
                if target is not None:
                    break
        def _clear_and_resume(why_tag, bpos):
            if getattr(lv_obj, 'soko_blocks', None):
                lv_obj.soko_blocks = set()
                lv_obj.soko_unreach_blocks = set()
            for d_ in ('_bh_block', '_endgame_refused', '_endgame_refused_t', '_bh_back', '_bh_offtable', '_endgame_plan'):
                self.__dict__.pop(d_, None)
            self.__dict__.get('_soko_recover_mode', set()).discard(lv)
            self.__dict__.get('_recover_fail', set()).clear()
            ag.log(f'SOKO_DROP_RESCUE_V6 {why_tag} rescued {lv} at boulder {bpos}')
            raise AgentPanic(f'soko drop v6 {why_tag}')

        def _find_break_tool():
            ag.inventory.items.update(force=True)
            can_dig_hand = not ag.hands_welded() and not getattr(ag, '_pick_unusable', False)
            shield_bp = ag.inventory.items.off_hand
            shield_cursed = bool(shield_bp is not None and shield_bp.is_armor() and shield_bp.status == Item.CURSED)
            all_inv = list(flatten_items(ag.inventory.items))
            t_ = None
            if can_dig_hand:
                t_ = next((i for i in all_inv if i.is_unambiguous() and i.object.name == 'pick-axe' and i.status != Item.CURSED), None)
                if t_ is None and not shield_cursed:
                    t_ = next((i for i in all_inv if i.is_unambiguous() and i.object.name == 'dwarvish mattock' and i.status != Item.CURSED), None)
            if t_ is None:
                _ok_brk_wands = ('striking', 'digging') if jf_config.SOKO_DROP_ELIM_V9 else ('striking',)
                t_ = next((i for i in all_inv if i.is_wand() and i.is_unambiguous() and i.object.name in _ok_brk_wands
                           and not ag.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
            return t_

        have_earth = self._soko_41_earth_scroll_count()
        _v7_earth_avail = bool(
            jf_config.SOKO_DROP_ELIM_V7
            and lv == (Level.SOKOBAN, 1)
            and lv not in self.__dict__.get('_soko_earth_deadlock_used', set())
            and not getattr(self, '_soko_hole_rescue_failed', False)
        )
        can_spare = (len(boulders_s) - 1 >= len(holes_s)) or (have_earth >= 1) or (_v7_earth_avail and len(boulders_s) >= len(holes_s))

        if target is not None:
            sy, sx, bby, bbx = target
            bp_key = (lv, bby, bbx)
            d_bp = ag.calc_direction(sy, sx, bby, bbx)
            dy_bp, dx_bp = bby - sy, bbx - sx

            def _walk_to_stance():
                if (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx):
                    return True
                try:
                    if int(ag.bfs()[sy, sx]) >= 0:
                        ag.go_to(sy, sx)
                except (AgentPanic, AssertionError):
                    pass
                return (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx)

            def _probe_push():
                if not _walk_to_stance():
                    return False
                try:
                    ag.move(d_bp)
                except (AgentPanic, AssertionError):
                    pass
                bmap_now = self.soko_boulders() if os.environ.get("JF_SOKO_GUARD") == "1" else utils.isin(ag.glyphs, G.BOULDER)
                return (int(ag.blstats.y), int(ag.blstats.x)) != (sy, sx) or not bool(bmap_now[bby, bbx])

            # Phase 1: Safe known offensive wand + bag-aware ammo/coin/junk barrage with push-probes
            tried_wand = self.__dict__.setdefault('_soko_v6_wand_tried', set())
            if bp_key not in tried_wand:
                tried_wand.add(bp_key)
                ok_atk = {'cold', 'fire', 'lightning', 'magic missile', 'death'}
                def _v6_junk_item():
                    best_m = None
                    try:
                        best_m = ag.inventory.get_best_melee_weapon()
                    except Exception:  # noqa: BLE001
                        best_m = None
                    for i in ag.inventory.items:
                        if i.equipped or i.shop_status == Item.UNPAID or i == best_m:
                            continue
                        if i.category in (nh.COIN_CLASS, nh.FOOD_CLASS, nh.POTION_CLASS):
                            continue
                        txt_ = i.text or ''
                        if ('Excalibur' in txt_ or 'Stormbringer' in txt_ or 'Mjollnir' in txt_
                                or getattr(i, 'dmg_bonus', None) is not None):
                            continue
                        _v6_ban = (
                            'pick-axe', 'dwarvish mattock', 'unicorn horn', 'earth',
                            'scare monster', 'bag of holding', 'sack', 'oilskin sack',
                            'luckstone', 'loadstone', 'touchstone',
                            # NetHack 3.6.7 dothrow.c:1974-1976: breaking a thrown mirror costs -2 Luck
                            # (blocking prayer for 1,200 turns!); also protect fragile/valuable tools & amulets.
                            'mirror', 'crystal ball', 'expensive camera', 'magic lamp',
                            'magic marker', 'egg', 'amulet of reflection', 'amulet of life saving',
                        )
                        if i.objs and any(o.name in _v6_ban for o in i.objs):
                            continue
                        if 'looking glass' in txt_.lower() or 'mirror' in txt_.lower():
                            continue
                        if i.category == nh.TOOL_CLASS and i.is_container():
                            continue
                        if i.category == nh.WAND_CLASS and i.is_unambiguous() and not ag.inventory.is_known_empty(i):
                            continue
                        return i
                    return None
                all_p1 = list(flatten_items(ag.inventory.items))
                # Unpack 1 attack wand, thrown projectile stack, or gold coins from bags if none in main pack
                _bag_fix_v6 = bool(jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 or jf_config.SOKO_DROP_ELIM_V9 or jf_config.SOKO_DROP_ELIM_V10)
                for cand_b in all_p1:
                    _in_main = any(x is cand_b for x in ag.inventory.items) if _bag_fix_v6 else (getattr(cand_b, 'container', None) is None)
                    if _in_main or cand_b.shop_status == Item.UNPAID:
                        continue
                    is_aw = (cand_b.is_wand() and cand_b.is_unambiguous() and cand_b.object.name in ok_atk
                             and not ag.inventory.is_known_empty(cand_b) and cand_b.comment != 'EMPT')
                    is_pr = cand_b.is_thrown_projectile() and cand_b.count > 0
                    is_coin = bool(jf_config.SOKO_DROP_ELIM_V9 and cand_b.category == nh.COIN_CLASS and cand_b.count > 0)
                    if is_aw or is_pr or is_coin:
                        try:
                            ag.inventory.move_to_inventory(cand_b)
                            ag.inventory.items.update(force=True)
                        except (AgentPanic, AssertionError):
                            pass
                        break
                has_w = any(
                    i.is_wand() and i.is_unambiguous() and i.object.name in ok_atk
                    and i.shop_status != Item.UNPAID
                    and not ag.inventory.is_known_empty(i) and i.comment != 'EMPT'
                    and not (callable(getattr(i, 'has_known_empty_charges', None)) and i.has_known_empty_charges())
                    for i in ag.inventory.items
                )
                has_ammo = any(
                    (i.is_thrown_projectile() or i.category == nh.COIN_CLASS) and i.count > 0 and not i.equipped
                    for i in ag.inventory.items
                )
                if jf_config.SOKO_DROP_ELIM_V9 and not has_w and not has_ammo:
                    # Scan current Sokoban level within BFS <= 20 for reachable floor gold ($) or projectiles
                    # (e.g. 975200164 stood 1 tile away from '$' with 0 gold in pack!).
                    _proj_n = frozenset((
                        'dagger', 'elven dagger', 'orcish dagger', 'silver dagger',
                        'dart', 'shuriken', 'rock', 'arrow', 'elven arrow', 'orcish arrow',
                        'silver arrow', 'ya', 'crossbow bolt', 'spear', 'elven spear',
                        'orcish spear', 'dwarvish spear', 'silver spear', 'javelin', 'knife',
                    ))
                    dis_a = ag.bfs()
                    best_f = None
                    now_a = int(ag.blstats.time)
                    for fy in range(H):
                        for fx in range(W):
                            d_f = int(dis_a[fy, fx])
                            if d_f < 0 or d_f > 20 or (fy, fx) in holes_s or (fy, fx) in boulders_s:
                                continue
                            if lv_obj.petrify_until[fy, fx] > now_a or lv_obj.forbidden[fy, fx]:
                                continue
                            gf = int(ag.glyphs[fy, fx])
                            if not nh.glyph_is_object(gf):
                                continue
                            try:
                                ps_f = O.possibilities_from_glyph(gf)
                            except Exception:
                                continue
                            if ps_f and any(isinstance(o, O.Coin) or o.name in _proj_n for o in ps_f):
                                if best_f is None or d_f < best_f[0]:
                                    best_f = (d_f, fy, fx)
                    if best_f is not None:
                        _, fy, fx = best_f
                        try:
                            if (int(ag.blstats.y), int(ag.blstats.x)) != (fy, fx):
                                ag.go_to(fy, fx)
                            if (int(ag.blstats.y), int(ag.blstats.x)) == (fy, fx):
                                ag.inventory.get_items_below_me()
                                pick_a = [
                                    i for i in (ag.inventory.items_below_me or [])
                                    if i.shop_status != Item.UNPAID
                                    and (i.category == nh.COIN_CLASS or i.is_thrown_projectile())
                                ]
                                if pick_a:
                                    ag.log(f'SOKO_DROP_ELIM_V9 picking up floor barrage ammo {[i.text for i in pick_a[:2]]} at {(fy, fx)}')
                                    ag.inventory.pickup(pick_a[:1])
                                    ag.inventory.items.update(force=True)
                        except (AgentPanic, AssertionError):
                            pass
                        has_ammo = any(
                            (i.is_thrown_projectile() or i.category == nh.COIN_CLASS) and i.count > 0 and not i.equipped
                            for i in ag.inventory.items
                        )
                has_junk = _v6_junk_item() is not None
                if (has_w or has_ammo or has_junk) and _walk_to_stance():
                    threw = 0
                    quiet_bar = 0
                    pin_y, pin_x = bby + dy_bp, bbx + dx_bp
                    had_invis = bool(
                        jf_config.SOKO_DROP_ELIM_V9
                        and 0 <= pin_y < H and 0 <= pin_x < W
                        and ag.glyphs[pin_y, pin_x] in G.INVISIBLE_MON
                    )
                    _v6_max_shots = 100 if jf_config.SOKO_DROP_ELIM_V9 else 25
                    _v6_quiet_lim = (25 if had_invis else 8) if jf_config.SOKO_DROP_ELIM_V9 else 6
                    for _ in range(_v6_max_shots):
                        bl_i = ag.blstats
                        _adj_stop = (
                            any(
                                max(abs(int(m[1]) - int(bl_i.y)), abs(int(m[2]) - int(bl_i.x))) <= 1
                                and not ag.monster_tracker.peaceful_monster_mask[m[1], m[2]]
                                and (m[3] is None or (getattr(m[3], 'mmove', 12) > 0 and getattr(m[3], 'mname', '') not in _PASSIVE_SESSILE))
                                for m in ag.get_visible_monsters()
                            )
                            if (jf_config.SOKO_DROP_ELIM_V9 and jf_config.SOKO_DROP_ELIM_V7)
                            else ag.hostile_near(1)
                        )
                        if (_adj_stop or bl_i.hitpoints * 5 < bl_i.max_hitpoints * 3
                                or ag.character.prop.blind or bl_i.hunger_state >= Hunger.WEAK
                                or (int(bl_i.y), int(bl_i.x)) != (sy, sx)):
                            break
                        vis_i = ag.get_visible_monsters()
                        atk_w = next((
                            i for i in ag.inventory.items
                            if i.is_wand() and i.is_unambiguous() and i.object.name in ok_atk
                            and i.shop_status != Item.UNPAID
                            and not ag.inventory.is_known_empty(i) and i.comment != 'EMPT'
                            and not (callable(getattr(i, 'has_known_empty_charges', None)) and i.has_known_empty_charges())
                            and ag.wand_ray_self_safe(i, i.object.name, dy_bp, dx_bp, vis_i)
                        ), None)
                        if atk_w is not None:
                            threw += 1
                            try:
                                ag.zap(atk_w, d_bp)
                            except (AgentPanic, AssertionError):
                                break
                            if 'Nothing happens' in (ag.message or '') or 'You wrest' in (ag.message or ''):
                                ag.inventory.mark_empty(atk_w)
                        else:
                            proj_i = next((i for i in ag.inventory.items if i.is_thrown_projectile() and i.count > 0 and not i.equipped), None)
                            if proj_i is None:
                                proj_i = next((i for i in ag.inventory.items if i.category == nh.COIN_CLASS and i.count > 0), None)
                            if proj_i is None:
                                proj_i = _v6_junk_item()
                            if proj_i is None:
                                break
                            threw += 1
                            try:
                                ag.fire(proj_i, d_bp)
                            except (AgentPanic, AssertionError):
                                break
                        m_bar = ag.message or ''
                        if 'You kill' in m_bar or 'is killed' in m_bar or 'You destroy' in m_bar:
                            ag.log(f'SOKO_DROP_RESCUE_V6 barrage killed blocker on {lv} after {threw} shots!')
                            _clear_and_resume('wand_kill', (bby, bbx))
                        if any(w in m_bar for w in ('hit', 'miss', 'hurt', 'burn', 'freez', 'shock', 'strike', 'zap', 'thud', 'something')):
                            quiet_bar = 0
                        else:
                            quiet_bar += 1
                            if quiet_bar >= _v6_quiet_lim:
                                break
                        if (jf_config.SOKO_DROP_ELIM_V9 or jf_config.SOKO_DROP_ELIM_V10) and threw % (15 if had_invis else 20) == 0:
                            if _probe_push():
                                _clear_and_resume('wand_push', (bby, bbx))
                    if threw > 0 and _probe_push():
                        _clear_and_resume('wand_push', (bby, bbx))

            # Phase 1b (SOKO_TELEPORT_WAND_RESCUE_V1): NetHack 3.6.7 zap.c:295-300,1995-1998,
            # teleport.c:1228-1582, dat/sokoban.des:12 — wand of teleportation works in Sokoban with
            # 0 Luck penalty and 0% MR, relocating both the blocking boulder (rloco) and the pinned
            # monster behind it (u_teleport_mon) without losing a boulder!
            if jf_config.SOKO_TELEPORT_WAND_RESCUE_V1:
                tried_tp = self.__dict__.setdefault('_soko_v6_tp_tried', set())
                if bp_key not in tried_tp:
                    ag.inventory.items.update(force=True)
                    tp_w = next((
                        i for i in flatten_items(ag.inventory.items)
                        if i.is_wand() and i.is_unambiguous() and i.object.name == 'teleportation'
                        and i.shop_status != Item.UNPAID
                        and not ag.inventory.is_known_empty(i) and i.comment != 'EMPT'
                        and not (callable(getattr(i, 'has_known_empty_charges', None)) and i.has_known_empty_charges())
                    ), None)
                    if tp_w is not None:
                        tried_tp.add(bp_key)
                        if not any(x is tp_w for x in ag.inventory.items):
                            try:
                                tp_w = ag.inventory.move_to_inventory(tp_w)
                                ag.inventory.items.update(force=True)
                            except (AgentPanic, AssertionError):
                                tp_w = None
                        if tp_w is not None and _walk_to_stance():
                            ag.log(f'SOKO_TELEPORT_WAND_RESCUE_V1 zapping {tp_w.text!r} at pinned boulder {(bby, bbx)} dir={d_bp}')
                            try:
                                ag.zap(tp_w, d_bp)
                            except (AgentPanic, AssertionError):
                                pass
                            m_tp = ag.message or ''
                            if 'Nothing happens' in m_tp or 'You wrest' in m_tp:
                                ag.inventory.mark_empty(tp_w)
                            if ag.glyphs[bby, bbx] not in G.BOULDER:
                                if lv_obj.objects[bby, bbx] in G.BOULDER:
                                    lv_obj.objects[bby, bbx] = SS.S_room
                                _clear_and_resume('tp_wand', (bby, bbx))

            # Phase 2: Unconditional pick-axe / dwarvish mattock / wand of striking / digging boulder break when spare boulder exists
            tried_brk = self.__dict__.setdefault('_soko_v6_break_tried', set())
            if bp_key not in tried_brk and can_spare:
                tool = _find_break_tool()
                if tool is not None:
                    tried_brk.add(bp_key)
                    if (not any(x is tool for x in ag.inventory.items)) if (jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 or jf_config.SOKO_DROP_ELIM_V10) else (getattr(tool, 'container', None) is not None):
                        try:
                            ag.inventory.move_to_inventory(tool)
                            ag.inventory.items.update(force=True)
                        except (AgentPanic, AssertionError):
                            pass
                    if _walk_to_stance():
                        tag_v6 = self.__dict__.get('_bh_tags', {}).get(lv, 'v6')
                        r_brk = self._soko_dig_break(sx, sy + 1, bbx, bby + 1, tag_v6, last_resort=True, drop_rescue=True)
                        if r_brk is not None:
                            _clear_and_resume('pick_break', (bby, bbx))

            # Phase 2b (SOKO_SQUEEZE_PINNED_V1): NetHack 3.6.7 hack.c:367-375, 1647-1710, 3023-3096,
            # dat/sokoban.des:21 — drop excess weight <= carrying_capacity - 850 (or empty), squeeze
            # orthogonally onto the blocking boulder (-1 Luck), melee-clear the pinned monster behind
            # it, step back to stance, recover all dropped gear, and resume solving!
            if jf_config.SOKO_SQUEEZE_PINNED_V1:
                tried_sq = self.__dict__.setdefault('_soko_v6_squeeze_tried', set())
                if bp_key not in tried_sq and (sy, sx) not in holes_s:
                    pin_y, pin_x = bby + dy_bp, bbx + dx_bp
                    if (0 <= pin_y < H and 0 <= pin_x < W
                            and lv_obj.objects[pin_y, pin_x] not in (G.WALL | G.BARS | G.DOOR_CLOSED)
                            and _walk_to_stance()):
                        tried_sq.add(bp_key)
                        sq_ok = self._soko_squeeze_pinned_clear(sy, sx, bby, bbx, pin_y, pin_x, d_bp)
                        if sq_ok or _probe_push():
                            _clear_and_resume('squeeze_kill', (bby, bbx))

        # Phase 3: Deadlock boulder-break (no solution / no more moves) when spare boulder exists & removal makes board solvable
        tried_dl = self.__dict__.setdefault('_soko_v6_dl_tried', set())
        dl_key = (lv, frozenset(boulders_s))
        if dl_key not in tried_dl and can_spare and len(boulders_s) > len(holes_s):
            if jf_config.SOKO_DROP_ELIM_V13 and getattr(lv_obj, 'soko_blocks', None):
                # Prune stale/reachable soko_blocks before testing deadlock solvability
                _dis_dl0 = ag.bfs()
                _mons_dl0 = ag.monster_tracker.monster_mask
                for _sb in list(lv_obj.soko_blocks):
                    _sby, _sbx = _sb
                    if (not (0 <= _sby < H and 0 <= _sbx < W)
                            or not _mons_dl0[_sb]
                            or int(_dis_dl0[_sb]) >= 0
                            or any(0 <= _sby + ddy < H and 0 <= _sbx + ddx < W and int(_dis_dl0[_sby + ddy, _sbx + ddx]) >= 0
                                   for ddy in (-1, 0, 1) for ddx in (-1, 0, 1) if (ddy or ddx))):
                        lv_obj.soko_blocks.discard(_sb)
            tool = _find_break_tool()
            tp_dl_wand = None
            if tool is None and jf_config.SOKO_DROP_ELIM_V13 and jf_config.SOKO_TELEPORT_WAND_RESCUE_V1:
                ag.inventory.items.update(force=True)
                tp_dl_wand = next((
                    i for i in flatten_items(ag.inventory.items)
                    if i.is_wand() and i.is_unambiguous() and i.object.name == 'teleportation'
                    and i.status != Item.CURSED and not ag.inventory.is_known_empty(i) and i.comment != 'EMPT'
                ), None)
            if tool is not None or tp_dl_wand is not None:
                tried_dl.add(dl_key)
                dis = ag.bfs()
                cands_dl = []
                for (bby, bbx) in sorted(boulders_s):
                    best_st = None
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        sy, sx = bby + dy, bbx + dx
                        if (0 <= sy < H and 0 <= sx < W and int(dis[sy, sx]) >= 0
                                and (sy, sx) not in boulders_s and (sy, sx) not in holes_s):
                            st = (int(dis[sy, sx]), sy, sx)
                            if best_st is None or st < best_st:
                                best_st = st
                    if best_st is not None:
                        cands_dl.append((best_st[0], best_st[1], best_st[2], bby, bbx))
                cands_dl.sort()
                t_dl = time.monotonic()
                for _, sy, sx, bby, bbx in cands_dl[:6]:
                    if time.monotonic() - t_dl > 8.0:
                        break
                    if self._soko_solvable_without((bby, bbx), max_sec=2.0):
                        use_item = tool if tool is not None else tp_dl_wand
                        if (not any(x is use_item for x in ag.inventory.items)) if (jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 or jf_config.SOKO_DROP_ELIM_V10) else (getattr(use_item, 'container', None) is not None):
                            try:
                                ag.inventory.move_to_inventory(use_item)
                                ag.inventory.items.update(force=True)
                            except (AgentPanic, AssertionError):
                                pass
                        try:
                            if (int(ag.blstats.y), int(ag.blstats.x)) != (sy, sx) and int(ag.bfs()[sy, sx]) >= 0:
                                ag.go_to(sy, sx)
                        except (AgentPanic, AssertionError):
                            pass
                        if (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx):
                            if tool is not None:
                                tag_v6 = self.__dict__.get('_bh_tags', {}).get(lv, 'v6')
                                r_brk = self._soko_dig_break(sx, sy + 1, bbx, bby + 1, tag_v6, last_resort=True, drop_rescue=True)
                                if r_brk is not None:
                                    _clear_and_resume('deadlock_pick_break', (bby, bbx))
                            elif tp_dl_wand is not None:
                                d_tp = ag.calc_direction(sy, sx, bby, bbx)
                                ag.log(f'SOKO_DROP_ELIM_V13 zapping {tp_dl_wand.text!r} at deadlocked boulder {(bby, bbx)} (0 Luck)')
                                try:
                                    ag.zap(tp_dl_wand, d_tp)
                                    ag.update_state(allow_update=True, allow_callbacks=False)
                                except (AgentPanic, AssertionError):
                                    pass
                                if 'Nothing happens' in (ag.message or '') or 'You wrest' in (ag.message or ''):
                                    ag.inventory.mark_empty(tp_dl_wand)
                                if ag.glyphs[bby, bbx] not in G.BOULDER:
                                    if lv_obj.objects[bby, bbx] in G.BOULDER:
                                        lv_obj.objects[bby, bbx] = SS.S_room
                                    _clear_and_resume('deadlock_tp_wand', (bby, bbx))
                        break

    def _soko_squeeze_pinned_clear(self, sy, sx, bby, bbx, pin_y, pin_x, d_bp):
        """SOKO_SQUEEZE_PINNED_V1 (NetHack 3.6.7 hack.c:367-375, 1647-1710, 3023-3096, dat/sokoban.des:21):
        Drop excess weight <= carrying_capacity - 850 (or empty inventory), squeeze orthogonally
        onto blocking boulder (bby, bbx), melee-clear the pinned monster at (pin_y, pin_x),
        step back to (sy, sx), and recover all dropped gear in a guaranteed finally block."""
        from collections import Counter
        ag = self.agent
        bl = ag.blstats
        if (bl.hitpoints < max(35, int(bl.max_hitpoints * 0.55))
                or bl.hunger_state >= Hunger.WEAK
                or ag.character.prop.blind
                or ag.character.prop.hallu
                or ag.character.prop.polymorph
                or (int(getattr(bl, 'prop_mask', 0)) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN))):
            return False
        if (int(bl.y), int(bl.x)) != (sy, sx):
            return False
        ag.inventory.items.update(force=True)
        cap = int(ag.character.carrying_capacity)
        # hack.c:368: (!invent || inv_weight() <= -850) where inv_weight() = wt - weight_cap()
        budget = cap - (855 if jf_config.SOKO_DROP_ELIM_V10 else 870)  # safety margin below cap - 850

        # Pre-check mandatory non-droppable weight (cursed worn armor/accessories/welded weapon/loadstone)
        inv_list = list(ag.inventory.items)
        fixed_items = []
        for it in inv_list:
            if it.equipped and it.status == Item.CURSED:
                fixed_items.append(it)
            elif it.equipped and it.category in (nh.RING_CLASS, nh.AMULET_CLASS):
                fixed_items.append(it)
            elif not it.equipped and not it.can_be_dropped_from_inventory():
                fixed_items.append(it)
        # If budget < 0 (cap <= 870), only !invent can squeeze; abort if anything cannot be dropped
        if budget < 0 and (fixed_items or ag.hands_welded()):
            return False
        fixed_wt = sum(int(i.weight()) for i in fixed_items)
        if budget >= 0 and fixed_wt > budget:
            return False

        # Choose items to KEEP by slot/text (inventory.items.update(force=True) refreshes Item objects)
        keep_slots = set()
        keep_texts = set()
        kept_wt = fixed_wt
        for it in fixed_items:
            keep_texts.add(it.text)
        main_w = ag.inventory.items.main_hand
        if main_w is not None and budget >= 0:
            mw_wt = int(main_w.weight())
            if main_w in fixed_items or kept_wt + mw_wt <= budget:
                keep_slots.add('main_hand')
                if main_w not in fixed_items:
                    kept_wt += mw_wt
        bf_tool = next(
            (i for i in inv_list if i not in fixed_items and i.objs and i.objs[0].name in self._MB_TOOLS
             and not i.equipped and i.status != Item.CURSED and not getattr(ag, '_feye_blindfold_stuck', False)),
            None,
        )
        keep_bf_text = None
        if bf_tool is not None and budget >= 0 and kept_wt + int(bf_tool.weight()) <= budget:
            keep_bf_text = bf_tool.text
            kept_wt += int(bf_tool.weight())

        # Keep light equipped armor that fits in remaining budget (respecting cloak -> suit -> shirt layering)
        for sl_name in ('suit', 'shirt', 'off_hand', 'helm', 'gloves', 'boots', 'cloak'):
            arm = getattr(ag.inventory.items, sl_name, None)
            if arm is None or budget < 0:
                continue
            if arm in fixed_items:
                keep_slots.add(sl_name)
                continue
            aw = int(arm.weight())
            if kept_wt + aw <= budget:
                keep_slots.add(sl_name)
                kept_wt += aw
        # If suit or shirt must come off, cloak must also come off first (NetHack do_wear.c layering)
        if ag.inventory.items.suit is not None and 'suit' not in keep_slots:
            keep_slots.discard('cloak')
        if ag.inventory.items.shirt is not None and 'shirt' not in keep_slots:
            keep_slots.discard('cloak')
            keep_slots.discard('suit')

        # Snapshot floor items at (sy, sx) before dropping so recovery picks up exactly what we dropped
        try:
            ag.inventory.get_items_below_me()
        except (AgentPanic, AssertionError):
            return False
        pre_below = Counter(i.text for i in (ag.inventory.items_below_me or ()))
        had_excal_pre = any('Excalibur' in (i.text or '') for i in flatten_items(ag.inventory.items))
        dropped_texts = set()
        did_drop = False
        put_on_bf = False
        cleared = False

        def _sync_state():
            ag.update_state(allow_update=True, allow_callbacks=False)
            ag.inventory.items.update(force=True)

        def _drop_unequipped(allow_bf=True):
            nonlocal did_drop
            _sync_state()
            kept_bf_once = False
            to_d = []
            for i in ag.inventory.items:
                if i.equipped or not i.can_be_dropped_from_inventory():
                    continue
                if allow_bf and keep_bf_text is not None and not kept_bf_once and i.text == keep_bf_text:
                    kept_bf_once = True
                    continue
                if budget >= 0 and i.category == nh.COIN_CLASS and int(i.weight()) == 0:
                    continue
                to_d.append(i)
            if to_d:
                for it_d in to_d:
                    dropped_texts.add(it_d.text)
                ag.inventory.drop(to_d, smart=False)
                did_drop = True
                _sync_state()

        def _takeoff_for_squeeze(slots_to_keep):
            # Respect NetHack do_wear.c outer->inner order: cloak before suit/shirt, suit before shirt
            _sync_state()
            need_suit = (ag.inventory.items.suit is not None and 'suit' not in slots_to_keep)
            need_shirt = (ag.inventory.items.shirt is not None and 'shirt' not in slots_to_keep)
            slot_order = []
            if need_suit or need_shirt:
                slot_order.append('cloak')
            if need_shirt:
                slot_order.append('suit')
            for sl_n in ('suit', 'shirt', 'off_hand', 'boots', 'helm', 'gloves', 'cloak'):
                if sl_n not in slots_to_keep and sl_n not in slot_order:
                    slot_order.append(sl_n)
            for sl_n in slot_order:
                _sync_state()
                a_it = getattr(ag.inventory.items, sl_n, None)
                if a_it is None or not a_it.equipped or a_it.status == Item.CURSED:
                    continue
                if sl_n == 'gloves' and ag.hands_welded():
                    continue
                try:
                    ok_to = ag.inventory.takeoff(a_it)
                    _sync_state()
                    # Inventory.takeoff() returns None on success and False ONLY when cursed!
                    if (ok_to is False) if jf_config.SOKO_DROP_ELIM_V13 else (not ok_to):
                        break
                except (AgentPanic, AssertionError):
                    break

        def _drop_all_possible():
            nonlocal did_drop
            _takeoff_for_squeeze(set())
            _sync_state()
            mw = ag.inventory.items.main_hand
            if mw is not None and mw.status != Item.CURSED and not ag.hands_welded():
                try:
                    with ag.atom_operation():
                        ag.step(A.Command.WIELD)
                        if 'What do you want to wield?' in (ag.single_message or ''):
                            ag.type_text('-')
                except (AgentPanic, AssertionError):
                    pass
                _sync_state()
            _drop_unequipped(allow_bf=False)

        try:
            with ag.atom_operation(allow_update=True):
                ag.log(
                    f'SOKO_SQUEEZE_PINNED_V1 attempting boulder squeeze at {(bby, bbx)} '
                    f'from {(sy, sx)} (cap={cap}, budget={budget}, keep_slots={sorted(keep_slots)})'
                )
                _drop_unequipped(allow_bf=True)
                _takeoff_for_squeeze(keep_slots)
                _drop_unequipped(allow_bf=True)
                # If budget < 0 (!invent squeeze), also unwield and drop main_hand
                if budget < 0:
                    _drop_all_possible()

                if (int(ag.blstats.y), int(ag.blstats.x)) != (sy, sx):
                    return False

                # Step 1: Orthogonal squeeze onto boulder (bby, bbx)
                ag.direction(d_bp)
                _sync_state()
                if (int(ag.blstats.y), int(ag.blstats.x)) != (bby, bbx) and (jf_config.SOKO_DROP_ELIM_V10 or 'in vain' in (ag.message or '')):
                    # Fallback 1: drop down to weapon-only (handles slight weight underestimation)
                    if budget >= 40 and ag.inventory.items.main_hand is not None:
                        _takeoff_for_squeeze({'main_hand'})
                        _drop_unequipped(allow_bf=False)
                        if (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx):
                            ag.direction(d_bp)
                            _sync_state()
                    # Fallback 2: drop entire inventory (!invent in hack.c:368 works even with wounded legs)
                    if (int(ag.blstats.y), int(ag.blstats.x)) != (bby, bbx) and (jf_config.SOKO_DROP_ELIM_V10 or 'in vain' in (ag.message or '')):
                        _drop_all_possible()
                        if (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx):
                            ag.direction(d_bp)
                            _sync_state()

                if (int(ag.blstats.y), int(ag.blstats.x)) == (bby, bbx):
                    m_sq = (ag.message or '').lower()
                    if 'squeeze' in m_sq:
                        ag._luck_penalty_until = max(
                            getattr(ag, '_luck_penalty_until', -1),
                            (int(ag.blstats.time) // 600 + 1) * 600 + 2,
                        )
                    elif 'move the boulder' in m_sq or 'falls into' in m_sq or 'plug' in m_sq:
                        cleared = True

                    # Step 2: Melee-clear the pinned monster at (pin_y, pin_x) from on top of the boulder
                    pea_waits = 0
                    for step_i in range(25):
                        if cleared or (int(ag.blstats.y), int(ag.blstats.x)) != (bby, bbx):
                            break
                        bl_f = ag.blstats
                        if (bl_f.hitpoints < max(30, int(bl_f.max_hitpoints * 0.45))
                                or bl_f.hunger_state >= Hunger.WEAK
                                or (int(getattr(bl_f, 'prop_mask', 0)) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN))):
                            break
                        g_pin = int(ag.glyphs[pin_y, pin_x])
                        if nh.glyph_is_monster(g_pin):
                            pm = MON.permonst(g_pin)
                            mname = getattr(pm, 'mname', '')
                            if ag.monster_tracker.peaceful_monster_mask[pin_y, pin_x]:
                                pea_waits += 1
                                if pea_waits > 4:
                                    break
                                ag.search()
                                continue
                            if mname == 'floating eye':
                                if not ag.character.prop.blind:
                                    bf_cur = next(
                                        (i for i in ag.inventory.items if i.objs and i.objs[0].name in self._MB_TOOLS
                                         and not i.equipped and i.status != Item.CURSED),
                                        None,
                                    )
                                    if bf_cur is None or getattr(ag, '_feye_blindfold_stuck', False):
                                        break
                                    b_let = ag.inventory.items.get_letter(bf_cur)
                                    with ag.atom_operation():
                                        def _put_bf():
                                            if 'What do you want to put on?' in (ag.single_message or ''):
                                                yield b_let
                                        ag.step(A.Command.PUTON, _put_bf())
                                    _sync_state()
                                    if not ag.character.prop.blind:
                                        break
                                    put_on_bf = True
                            elif mname == 'gas spore' and bl_f.hitpoints <= 32:
                                break
                            elif ag.inventory.items.main_hand is None and getattr(pm, 'mlevel', 0) >= 5:
                                break
                            pea_stop = False
                            with ag.atom_operation():
                                ag.step(A.Command.FIGHT)
                                ag.direction(d_bp)
                                if 'Really attack' in (ag.single_message or ''):
                                    ag.type_text('n')
                                    pea_stop = True
                            _sync_state()
                            if pea_stop:
                                break
                            m_f = ag.message or ''
                            if 'You kill' in m_f or 'is killed' in m_f or 'You destroy' in m_f or 'thin air' in m_f:
                                cleared = True
                                break
                        elif g_pin in G.INVISIBLE_MON or step_i == 0 or (jf_config.SOKO_DROP_ELIM_V10 and step_i < 4):
                            pea_stop = False
                            with ag.atom_operation():
                                ag.step(A.Command.FIGHT)
                                ag.direction(d_bp)
                                if 'Really attack' in (ag.single_message or ''):
                                    ag.type_text('n')
                                    pea_stop = True
                            _sync_state()
                            if pea_stop:
                                break
                            m_f = ag.message or ''
                            if 'You kill' in m_f or 'is killed' in m_f or 'You destroy' in m_f or 'thin air' in m_f:
                                cleared = True
                                break
                            if jf_config.SOKO_DROP_ELIM_V10 and 'strike at thin air' in m_f:
                                cleared = True
                                break
                        else:
                            cleared = True
                            break
        except (AgentPanic, AssertionError) as exc:
            ag.log(f'SOKO_SQUEEZE_PINNED_V1 interrupted: {exc}')
        finally:
            # Guaranteed recovery (inside atom_operation so preempts cannot interrupt gear restoration!)
            try:
                with ag.atom_operation(allow_update=True):
                    if put_on_bf and ag.character.prop.blind:
                        try:
                            ag.inventory.items.update(force=True)
                            worn_bf = next(
                                (i for i in ag.inventory.items if i.objs and i.objs[0].name in self._MB_TOOLS and i.equipped),
                                None,
                            )
                            if worn_bf is not None:
                                w_let = ag.inventory.items.get_letter(worn_bf)
                                with ag.atom_operation():
                                    def _rem_bf():
                                        if 'What do you want to remove?' in (ag.single_message or ''):
                                            yield w_let
                                    ag.step(A.Command.REMOVE, _rem_bf())
                                _sync_state()
                        except (AgentPanic, AssertionError):
                            pass
                    if (int(ag.blstats.y), int(ag.blstats.x)) == (bby, bbx):
                        d_back = ag.calc_direction(bby, bbx, sy, sx)
                        for _ in range(8):
                            if (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx):
                                break
                            try:
                                if ag.monster_tracker.monster_mask[sy, sx]:
                                    with ag.atom_operation():
                                        ag.step(A.Command.FIGHT)
                                        ag.direction(d_back)
                                        if 'Really attack' in (ag.single_message or ''):
                                            ag.type_text('n')
                                            break
                                    _sync_state()
                                else:
                                    ag.direction(d_back)
                                    _sync_state()
                            except (AgentPanic, AssertionError):
                                break
                    if did_drop and (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx):
                        for _ in range(6):
                            try:
                                ag.inventory.get_items_below_me()
                                below = list(ag.inventory.items_below_me or ())
                                if not below:
                                    break
                                rem_pre = Counter(pre_below)
                                to_pick = []
                                for it in below:
                                    if rem_pre.get(it.text, 0) > 0:
                                        rem_pre[it.text] -= 1
                                        continue
                                    if it.category == nh.FOOD_CLASS and 'corpse' in (it.text or '') and it.text not in dropped_texts:
                                        continue
                                    to_pick.append(it)
                                if not to_pick:
                                    break
                                ag.inventory.pickup(to_pick)
                                _sync_state()
                            except (AgentPanic, AssertionError):
                                break
            except (AgentPanic, AssertionError):
                pass
            if did_drop and (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx):
                try:
                    ag.inventory.items.update(force=True)
                    if ag.inventory.items.main_hand is None:
                        ag.wield_best_melee_weapon()
                    ag.inventory.wear_best_stuff().run()
                except (AgentPanic, AssertionError):
                    pass
            if jf_config.SOKO_GEAR_AND_COCKATRICE_V1 and did_drop:
                try:
                    ag.inventory.items.update(force=True)
                    has_excal_now = any('Excalibur' in (i.text or '') for i in flatten_items(ag.inventory.items))
                    left_on_floor = (
                        (int(ag.blstats.y), int(ag.blstats.x)) != (sy, sx)
                        or (had_excal_pre and not has_excal_now)
                    )
                    if left_on_floor and ag.glyphs[sy, sx] not in G.BOULDER:
                        pile_sq = (*ag.current_level().key(), sy, sx, int(ag.blstats.time))
                        piles_sq = ag.__dict__.setdefault('_were_piles', [])
                        if not any(p[:4] == pile_sq[:4] for p in piles_sq):
                            piles_sq.append(pile_sq)
                            ag.log(f'SOKO_SQUEEZE_PINNED_V1 queued gear recovery pile at {(sy, sx)}')
                except (AgentPanic, AssertionError):
                    pass
        ag.log(f'SOKO_SQUEEZE_PINNED_V1 finished at {(bby, bbx)}: cleared={cleared}')
        return cleared

    @utils.debug_log('soko_zoo_lcorner')
    @Strategy.wrap
    def soko_zoo_lcorner(self):
        """SOKO_ZOO_LCORNER_V1: After opening the solved 4:1 zoo gate, step 1 tile north into the
        blind L-corner (gate_y - 1, 50) in the 1-wide east corridor so zero zoo monsters have
        horizontal ray LOS and every mobile zoo monster enters 1-v-1 melee range one at a time.
        """
        agent = self.agent
        lv = agent.current_level()
        if (lv.key() != (Level.SOKOBAN, 1)
                or getattr(self, '_zoo_lcorner_done', False)
                or utils.any_in(lv.objects, G.TRAPS)):
            yield False
        tag = self.__dict__.get('_bh_tags', {}).get((Level.SOKOBAN, 1))
        gate = {'soko-4a': (16, 49), 'soko-4b': (15, 49)}.get(tag)
        if gate is None:
            yield False
        # Only activate once the zoo gate door has actually been seen AND is opened or broken
        gate_obj = int(lv.objects[gate])
        if gate_obj < 0 or gate_obj in G.DOOR_CLOSED or gate_obj in G.WALL:
            yield False
        if not getattr(agent, '_soko_top_solved', lambda: False)():
            yield False
        bl = agent.blstats
        if bl.hunger_state >= Hunger.WEAK or agent.character.prop.blind or agent.character.prop.polymorph:
            self._zoo_lcorner_done = True
            yield False
        gy, gx = gate
        hy, hx = int(bl.y), int(bl.x)
        lcorner = (gy - 1, 50)
        # Only hold L-corner while still in the east corridor right by the zoo gate
        if hx != 50 or not (gy - 2 <= hy <= gy + 1):
            if hx <= 48:
                self._zoo_lcorner_done = True
            yield False
        # If any hostile is already adjacent, yield False so fight2/item_use/elbereth destroys it 1-v-1
        if agent.hostile_near(1):
            self._zoo_lcorner_quiet = 0
            # Even better: if we're standing right at (gy, 50) with a monster in the doorway (gy, 49),
            # step 1 tile north to (gy - 1, 50) if unobstructed so we break ray LOS and pull it around the corner!
            if (hy, hx) == (gy, 50) and not agent.monster_tracker.monster_mask[lcorner] and lv.walkable[lcorner]:
                yield True
                self._zoo_lcorner_turns = getattr(self, '_zoo_lcorner_turns', 0) + 1
                agent.log(f'SOKO_ZOO_LCORNER_V1 pulling around blind L-corner {lcorner}')
                try:
                    agent.move(agent.calc_direction(hy, hx, lcorner[0], lcorner[1]))
                except (AgentPanic, AssertionError):
                    agent.search()
                return
            yield False
        turns = getattr(self, '_zoo_lcorner_turns', 0)
        quiet = getattr(self, '_zoo_lcorner_quiet', 0)
        if turns >= 200 or quiet >= 14:
            self._zoo_lcorner_done = True
            agent.log(f'SOKO_ZOO_LCORNER_V1 done (turns={turns}, quiet={quiet}) -> entering zoo')
            yield False
        if (hy, hx) != lcorner:
            if not agent.monster_tracker.monster_mask[lcorner] and lv.walkable[lcorner]:
                yield True
                self._zoo_lcorner_turns = turns + 1
                agent.log(f'SOKO_ZOO_LCORNER_V1 stepping to blind L-corner {lcorner}')
                try:
                    agent.go_to(*lcorner)
                except (AgentPanic, AssertionError):
                    agent.search()
                return
            yield False
        # Standing safely at blind L-corner (gy - 1, 50), no adjacent hostile yet: wait 1 turn for next zoo monster
        yield True
        self._zoo_lcorner_turns = turns + 1
        self._zoo_lcorner_quiet = quiet + 1
        agent.search()

    def _bt_pick(self):
        agent = self.agent
        if getattr(agent, '_pick_unusable', False):
            return None
        if agent.hands_welded():
            if jf_config.SOKO_DROP_ELIM_V11:
                mh = agent.inventory.items.main_hand
                if mh is not None and mh.is_unambiguous() and mh.object.name in ('pick-axe', 'dwarvish mattock'):
                    if mh.object.name == 'dwarvish mattock':
                        sh = agent.inventory.items.off_hand
                        if sh is not None and sh.is_armor() and sh.status == Item.CURSED:
                            return None
                    return mh
            return None
        src = flatten_items(agent.inventory.items) if (jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 or jf_config.SOKO_DROP_ELIM_V10) else agent.inventory.items
        for i in src:
            if i.is_unambiguous() and i.status != Item.CURSED and i.object.name in ('pick-axe', 'dwarvish mattock'):
                if i.object.name == 'dwarvish mattock':
                    sh = agent.inventory.items.off_hand
                    if sh is not None and sh.is_armor() and sh.status == Item.CURSED:
                        continue
                return i
        return None

    def _bt_strike(self):
        if not (jf_config.SOKO_41_PRIZE_AND_RESCUE_V1 or jf_config.SOKO_DROP_RESCUE_V6 or jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_DROP_ELIM_V10):
            return None
        agent = self.agent
        if agent.hands_welded() and not (jf_config.SOKO_DROP_RESCUE_V6 or jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_DROP_ELIM_V10):
            return None
        names = ('striking', 'teleportation') if jf_config.SOKO_TELEPORT_WAND_RESCUE_V1 else ('striking',)
        src = flatten_items(agent.inventory.items) if (jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 or jf_config.SOKO_DROP_ELIM_V10) else agent.inventory.items
        for i in src:
            if (i.is_wand() and i.is_unambiguous() and i.object.name in names
                    and i.status != Item.CURSED and not agent.inventory.is_known_empty(i)
                    and i.comment != 'EMPT'):
                return i
        return None

    def _soko_pit_walk_step(self):
        """SOKO_PIT_WALK: 4-way walk to the entry level's up stairs, through unfilled pits (crawling out takes a few
        turns) and around boulders. True: went up; False: acted; None: give up (then the level is dropped)."""
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        here = (int(bl.y), int(bl.x))
        ups = set((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP).nonzero()))
        if not ups:
            agent.log('SOKO PIT_WALK no up stairs known')
            return None
        if here in ups:
            agent.log(f'SOKO PIT_WALK at the up stairs after {bl.time - self._pw_start} turns: going up')
            agent.direction('<')
            return True
        _pw_max_t = 2000 if jf_config.SOKO_DROP_ELIM_V13 else 800
        if bl.time - self._pw_start > _pw_max_t or self._pw_stuck > 40:
            agent.log(f'SOKO PIT_WALK gives up ({bl.time - self._pw_start} turns, stuck {self._pw_stuck})')
            return None
        walls = utils.isin(lv.objects, G.WALL) | utils.isin(agent.glyphs, G.WALL) | \
            utils.isin(lv.objects, G.BARS) | utils.isin(agent.glyphs, G.BARS)
        if not jf_config.SOKO_DROP_ELIM_V13:
            walls = walls | utils.isin(lv.objects, G.DOOR_CLOSED)
        boulders = utils.isin(agent.glyphs, G.BOULDER) | utils.isin(lv.objects, G.BOULDER)
        passable = ~walls & ~boulders & (lv.walkable | utils.isin(lv.objects, G.TRAPS) |
                                          utils.isin(lv.objects, G.STAIR_UP) | (lv.objects == -1) |
                                          (utils.isin(lv.objects, G.DOOR_CLOSED) if jf_config.SOKO_DROP_ELIM_V13 else False))
        from collections import deque
        prev = {here: None}
        q = deque([here])
        goal = None
        doors = utils.isin(lv.objects, G.DOORS) | getattr(lv, 'intact_doors', np.zeros_like(passable))
        HH, WW = passable.shape
        blocked = lambda c: not (0 <= c[0] < HH and 0 <= c[1] < WW) or not passable[c]
        while q:
            c = q.popleft()
            if c in ups:
                goal = c
                break
            # (2026-09-30) 8-way like hack.c test_move: a diagonal step never squeezes between two blocked orthogonal
            # squares (walls/boulders; Sokoban forbids it) and never enters or leaves a doorway (dev64 s10321: '4-way
            # path' found none, the entry level and with it Sokoban were dropped)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                n = (c[0] + dy, c[1] + dx)
                if n in prev or blocked(n):
                    continue
                if dy and dx and (doors[c] or doors[n] or (blocked((c[0] + dy, c[1])) and blocked((c[0], c[1] + dx)))):
                    continue
                prev[n] = c
                q.append(n)
        if goal is None:
            if jf_config.SOKO_PIT_WALK_BREAK_V1 or jf_config.SOKO_DROP_RESCUE_V6:
                res = self._soko_pit_walk_break_step(ups, walls, here)
                if res is not None:
                    return res
            if jf_config.SOKO_DROP_ELIM_V13:
                res_p = self._soko_pit_walk_push_step(ups, walls, boulders, here, prev)
                if res_p is not None:
                    return res_p
                res_sq = self._soko_pit_walk_squeeze_unblock(ups, walls, boulders, here, prev)
                if res_sq is not None:
                    return res_sq
            agent.log(f'SOKO PIT_WALK no path to {sorted(ups)}')
            return None
        c = goal
        while prev[c] != here:
            c = prev[c]
        if jf_config.SOKO_DROP_ELIM_V13 and (lv.objects[c] in G.DOOR_CLOSED or agent.glyphs[c] in G.DOOR_CLOSED):
            d_cd = agent.calc_direction(here[0], here[1], c[0], c[1])
            try:
                agent.open_door(d_cd)
            except (AgentPanic, AssertionError):
                pass
            if lv.objects[c] in G.DOOR_CLOSED or agent.glyphs[c] in G.DOOR_CLOSED:
                try:
                    with agent.atom_operation():
                        agent.step(A.Command.KICK)
                        agent.direction(d_cd)
                except (AgentPanic, AssertionError):
                    pass
            self._pw_stuck = 0 if (lv.objects[c] not in G.DOOR_CLOSED and agent.glyphs[c] not in G.DOOR_CLOSED) else self._pw_stuck + 1
            return False
        if jf_config.SOKO_FEYE_RANGED_AND_ITEMUSE_V1:
            peaceful = getattr(agent.monster_tracker, 'peaceful_monster_mask', None)
            if jf_config.SOKO_STEP_BUDGET_AND_STALL_V1 and int(bl.time) < getattr(self, '_pw_retreat_until', -1):
                pea_pos = getattr(self, '_pw_pea_pos', None)
                if pea_pos is not None:
                    d_now = abs(here[0] - pea_pos[0]) + abs(here[1] - pea_pos[1])
                    if d_now < 4:
                        best_step = None
                        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nb = (here[0] + dy, here[1] + dx)
                            if blocked(nb) or (peaceful is not None and peaceful[nb]):
                                continue
                            if agent.monster_tracker.monster_mask[nb]:
                                continue
                            d_nb = abs(nb[0] - pea_pos[0]) + abs(nb[1] - pea_pos[1])
                            deg = sum(1 for ay_, ax_ in ((-1, 0), (1, 0), (0, -1), (0, 1))
                                      if not blocked((nb[0] + ay_, nb[1] + ax_)))
                            score = (d_nb, deg)
                            if best_step is None or score > best_step[0]:
                                best_step = (score, nb)
                        if best_step is not None and best_step[0][0] > d_now:
                            agent.direction(agent.calc_direction(here[0], here[1], best_step[1][0], best_step[1][1]))
                            self._pw_stuck = 0
                            return False
                agent.search()
                return False
            if peaceful is not None and peaceful[c]:
                # Try routing around the peaceful monster before waiting 1 turn for it to move.
                prev2 = {here: None}
                q2 = deque([here])
                goal2 = None
                while q2:
                    u = q2.popleft()
                    if u in ups:
                        goal2 = u
                        break
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                        n = (u[0] + dy, u[1] + dx)
                        if n in prev2 or blocked(n) or peaceful[n]:
                            continue
                        if dy and dx and (doors[u] or doors[n] or (blocked((u[0] + dy, u[1])) and blocked((u[0], u[1] + dx)))):
                            continue
                        prev2[n] = u
                        q2.append(n)
                if goal2 is not None:
                    c2 = goal2
                    while prev2[c2] != here:
                        c2 = prev2[c2]
                    c = c2
                else:
                    if jf_config.SOKO_STEP_BUDGET_AND_STALL_V1:
                        pw_w = getattr(self, '_pw_pea_wait', 0) + 1
                        self._pw_pea_wait = pw_w
                        pw_r = getattr(self, '_pw_pea_retreats', 0)
                        if pw_w >= 6 and pw_r < 5:
                            self._pw_pea_retreats = pw_r + 1
                            self._pw_pea_wait = 0
                            self._pw_pea_pos = c
                            self._pw_retreat_until = int(bl.time) + 12
                            self._pw_stuck = 0
                            agent.log(f'SOKO PIT_WALK retreating from peaceful blocker at {c} '
                                      f'({self._pw_pea_retreats}/5)')
                            return False
                        agent.search()
                        if pw_r >= 5:
                            self._pw_stuck += 1
                        return False
                    agent.search()
                    self._pw_stuck += 1
                    return False
            else:
                self._pw_pea_wait = 0
            t0 = int(agent.blstats.time)
            agent.direction(agent.calc_direction(here[0], here[1], c[0], c[1]))
            moved = (int(agent.blstats.y), int(agent.blstats.x)) != here
            if not moved and int(agent.blstats.time) == t0:
                # 0-turn bump (e.g. declined 'Really attack the peaceful monster? [yn] (n)'):
                # advance 1 turn so it can step out of the corridor instead of burning 41 stucks in 0t.
                agent.search()
            self._pw_stuck = 0 if moved else self._pw_stuck + 1
            return False
        agent.direction(agent.calc_direction(here[0], here[1], c[0], c[1]))
        self._pw_stuck = 0 if (int(agent.blstats.y), int(agent.blstats.x)) != here else self._pw_stuck + 1
        return False

    def _soko_pit_walk_can_reach_ups(self, start, ups, walls, boulders_grid):
        """4-way + legal Sokoban 8-way BFS test from `start` to any square in `ups`."""
        from collections import deque
        lv = self.agent.current_level()
        passable = (~walls & ~boulders_grid & (
            lv.walkable | utils.isin(lv.objects, G.TRAPS)
            | utils.isin(lv.objects, G.STAIR_UP) | utils.isin(lv.objects, G.DOOR_CLOSED)
            | (lv.objects == -1)
        ))
        doors = utils.isin(lv.objects, G.DOORS) | getattr(lv, 'intact_doors', np.zeros_like(passable))
        HH, WW = passable.shape
        if not (0 <= start[0] < HH and 0 <= start[1] < WW) or not passable[start]:
            return False
        seen = {start}
        q = deque([start])
        while q:
            c = q.popleft()
            if c in ups:
                return True
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                n = (c[0] + dy, c[1] + dx)
                if n in seen or not (0 <= n[0] < HH and 0 <= n[1] < WW) or not passable[n]:
                    continue
                if dy and dx:
                    c1 = (c[0] + dy, c[1])
                    c2 = (c[0], c[1] + dx)
                    b1 = not (0 <= c1[0] < HH and 0 <= c1[1] < WW) or not passable[c1]
                    b2 = not (0 <= c2[0] < HH and 0 <= c2[1] < WW) or not passable[c2]
                    if doors[c] or doors[n] or (b1 and b2):
                        continue
                seen.add(n)
                q.append(n)
        return False

    def _soko_pit_walk_push_step(self, ups, walls, boulders, here, reach_prev):
        """SOKO_DROP_ELIM_V13: 0-tool, 0-Luck 1-boulder push unblock during 4:4 PIT_WALK.
        If pushing a reachable boulder 1 tile orthogonally (including into a pit) opens a
        boulder-free path to `<`, walk to its push stance and push it."""
        agent = self.agent
        lv = agent.current_level()
        if getattr(self, '_pw_push_tries', 0) >= 6:
            return None
        HH, WW = boulders.shape
        traps = utils.isin(lv.objects, G.TRAPS)
        closed_d = utils.isin(lv.objects, G.DOOR_CLOSED) | utils.isin(agent.glyphs, G.DOOR_CLOSED)
        mons = getattr(getattr(agent, 'monster_tracker', None), 'monster_mask', None)
        if mons is None:
            mons = np.zeros_like(boulders, dtype=bool)
        cands = []
        for s_pos in reach_prev:
            sy, sx = s_pos
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                by, bx = sy + dy, sx + dx
                ny, nx = by + dy, bx + dx
                if not (0 <= by < HH and 0 <= bx < WW and boulders[by, bx]):
                    continue
                if not (0 <= ny < HH and 0 <= nx < WW):
                    continue
                if walls[ny, nx] or boulders[ny, nx] or closed_d[ny, nx] or mons[ny, nx]:
                    continue
                if not (lv.walkable[ny, nx] or traps[ny, nx]):
                    continue
                b_next = boulders.copy()
                b_next[by, bx] = False
                if not traps[ny, nx]:
                    b_next[ny, nx] = True
                opens = self._soko_pit_walk_can_reach_ups((by, bx), ups, walls, b_next)
                if not opens and not traps[ny, nx]:
                    # Also allow 2-step straight push (e.g. pushing a boulder out of a 1-wide choke into a room)
                    n2y, n2x = ny + dy, nx + dx
                    if (0 <= n2y < HH and 0 <= n2x < WW and not walls[n2y, n2x]
                            and not boulders[n2y, n2x] and not closed_d[n2y, n2x]
                            and not mons[n2y, n2x] and (lv.walkable[n2y, n2x] or traps[n2y, n2x])):
                        b_next2 = boulders.copy()
                        b_next2[by, bx] = False
                        if not traps[n2y, n2x]:
                            b_next2[n2y, n2x] = True
                        opens = self._soko_pit_walk_can_reach_ups((ny, nx), ups, walls, b_next2)
                if opens:
                    # Distance from hero to stance s_pos
                    d_steps = 0
                    cur_p = s_pos
                    while cur_p != here and reach_prev.get(cur_p) is not None:
                        cur_p = reach_prev[cur_p]
                        d_steps += 1
                    cands.append((d_steps, s_pos, (by, bx)))
        if not cands:
            return None
        cands.sort()
        _, stance, bpos = cands[0]
        if here != stance:
            c = stance
            while reach_prev[c] != here:
                c = reach_prev[c]
            if agent.monster_tracker.monster_mask[c]:
                agent.search()
                return False
            agent.direction(agent.calc_direction(here[0], here[1], c[0], c[1]))
            self._pw_stuck = 0 if (int(agent.blstats.y), int(agent.blstats.x)) != here else self._pw_stuck + 1
            return False
        self._pw_push_tries = getattr(self, '_pw_push_tries', 0) + 1
        agent.log(f'SOKO PIT_WALK 1-push unblock: pushing boulder {bpos} from {stance}')
        agent.direction(agent.calc_direction(here[0], here[1], bpos[0], bpos[1]))
        moved = (int(agent.blstats.y), int(agent.blstats.x)) != here
        self._pw_stuck = 0 if moved else self._pw_stuck + 1
        return False

    def _soko_pit_walk_squeeze_unblock(self, ups, walls, boulders, here, reach_prev):
        """SOKO_DROP_ELIM_V13 (NetHack 3.6.7 hack.c:368, 105-378): 0-tool Squeeze-Push-Unblock
        when 4:4 PIT_WALK is sealed by a boulder wall and no pick-axe/striking/1-push exists (s979000144).
        Drops excess weight at stance S, squeezes orthogonally onto neck boulder B, pushes
        perpendicular neighbor boulder(s) aside, pushes B out of the neck, steps back to S,
        and recovers 100% of dropped gear in a guaranteed finally block."""
        from collections import Counter
        ag = self.agent
        lv = ag.current_level()
        bl = ag.blstats
        if getattr(self, '_pw_sq_tries', 0) >= 3:
            return None
        if (bl.hitpoints < max(35, int(bl.max_hitpoints * 0.55))
                or bl.hunger_state >= Hunger.WEAK
                or ag.character.prop.blind
                or ag.character.prop.hallu
                or ag.character.prop.polymorph
                or (int(getattr(bl, 'prop_mask', 0)) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN))):
            return None
        HH, WW = boulders.shape
        traps = utils.isin(lv.objects, G.TRAPS)
        closed_d = utils.isin(lv.objects, G.DOOR_CLOSED) | utils.isin(ag.glyphs, G.DOOR_CLOSED)
        mons = getattr(getattr(ag, 'monster_tracker', None), 'monster_mask', None)
        if mons is None:
            mons = np.zeros_like(boulders, dtype=bool)

        def _is_floor_like(p):
            y_, x_ = p
            return (0 <= y_ < HH and 0 <= x_ < WW and not walls[y_, x_]
                    and not closed_d[y_, x_] and (lv.walkable[y_, x_] or traps[y_, x_]))

        plan = None
        for s_pos in reach_prev:
            sy, sx = s_pos
            if traps[sy, sx]:
                continue
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                B = (sy + dy, sx + dx)
                if not (0 <= B[0] < HH and 0 <= B[1] < WW and boulders[B]):
                    continue
                # Perpendicular axis for sliding B out of the choke
                pdy, pdx = (0, 1) if dy != 0 else (1, 0)
                L = (B[0] - pdy, B[1] - pdx)
                R = (B[0] + pdy, B[1] + pdx)
                L2 = (L[0] - pdy, L[1] - pdx)
                R2 = (R[0] + pdy, R[1] + pdx)
                if not (_is_floor_like(L) and _is_floor_like(R)):
                    continue
                if mons[L] or mons[R]:
                    continue
                L_has_b = bool(boulders[L])
                R_has_b = bool(boulders[R])
                L_push_ok = (not L_has_b) or (_is_floor_like(L2) and not boulders[L2] and not mons[L2])
                R_push_ok = (not R_has_b) or (_is_floor_like(R2) and not boulders[R2] and not mons[R2])
                if not (L_push_ok and R_push_ok):
                    continue
                # Try both final placements of B (into R or into L)
                for push_B_into_R in (True, False):
                    b_after = boulders.copy()
                    b_after[B] = False
                    if L_has_b and (not push_B_into_R or R_has_b or True):
                        # Only push a side boulder if needed (pushing both if both exist)
                        pass
                    # Exact step plan:
                    # - Case A: push B into R (need R empty & L empty so hero can stand on L and push B->R)
                    # - Case B: push B into L (need L empty & R empty so hero can stand on R and push B->L)
                    if push_B_into_R:
                        if R_has_b:
                            b_after[R] = False
                            if not traps[R2]:
                                b_after[R2] = True
                        if L_has_b:
                            b_after[L] = False
                            if not traps[L2]:
                                b_after[L2] = True
                        if not traps[R]:
                            b_after[R] = True
                    else:
                        if L_has_b:
                            b_after[L] = False
                            if not traps[L2]:
                                b_after[L2] = True
                        if R_has_b:
                            b_after[R] = False
                            if not traps[R2]:
                                b_after[R2] = True
                        if not traps[L]:
                            b_after[L] = True
                    if self._soko_pit_walk_can_reach_ups(s_pos, ups, walls, b_after):
                        d_steps = 0
                        cur_p = s_pos
                        while cur_p != here and reach_prev.get(cur_p) is not None:
                            cur_p = reach_prev[cur_p]
                            d_steps += 1
                        cand = (d_steps, s_pos, B, L, R, L_has_b, R_has_b, push_B_into_R)
                        if plan is None or cand[0] < plan[0]:
                            plan = cand
        if plan is None:
            return None
        _, stance, B, L, R, L_has_b, R_has_b, push_B_into_R = plan
        if here != stance:
            c = stance
            while reach_prev[c] != here:
                c = reach_prev[c]
            if ag.monster_tracker.monster_mask[c]:
                ag.search()
                return False
            ag.direction(ag.calc_direction(here[0], here[1], c[0], c[1]))
            self._pw_stuck = 0 if (int(ag.blstats.y), int(ag.blstats.x)) != here else self._pw_stuck + 1
            return False

        # Pre-check weight budget (hack.c:368: !invent || inv_weight() <= -850)
        ag.inventory.items.update(force=True)
        cap = int(ag.character.carrying_capacity)
        budget = cap - 855
        fixed_items = []
        for it in ag.inventory.items:
            if it.equipped and it.status == Item.CURSED:
                fixed_items.append(it)
            elif it.equipped and it.category in (nh.RING_CLASS, nh.AMULET_CLASS):
                fixed_items.append(it)
            elif not it.equipped and not it.can_be_dropped_from_inventory():
                fixed_items.append(it)
        if budget < 0 and (fixed_items or ag.hands_welded()):
            return None
        if budget >= 0 and sum(int(i.weight()) for i in fixed_items) > budget:
            return None

        self._pw_sq_tries = getattr(self, '_pw_sq_tries', 0) + 1
        sy, sx = stance
        by, bx = B
        try:
            ag.inventory.get_items_below_me()
        except (AgentPanic, AssertionError):
            return None
        pre_below = Counter(i.text for i in (ag.inventory.items_below_me or ()))
        dropped_texts = set()
        did_drop = False

        def _sync_pw():
            ag.update_state(allow_update=True, allow_callbacks=False)
            ag.inventory.items.update(force=True)

        def _drop_unequipped_pw():
            nonlocal did_drop
            _sync_pw()
            to_d = [
                i for i in ag.inventory.items
                if not i.equipped and i.can_be_dropped_from_inventory()
                and not (budget >= 0 and i.category == nh.COIN_CLASS and int(i.weight()) == 0)
            ]
            if to_d:
                for it_d in to_d:
                    dropped_texts.add(it_d.text)
                ag.inventory.drop(to_d, smart=False)
                did_drop = True
                _sync_pw()

        def _strip_for_squeeze_pw():
            _sync_pw()
            for sl_n in ('cloak', 'suit', 'shirt', 'off_hand', 'boots', 'helm', 'gloves'):
                _sync_pw()
                a_it = getattr(ag.inventory.items, sl_n, None)
                if a_it is None or not a_it.equipped or a_it.status == Item.CURSED:
                    continue
                if sl_n == 'gloves' and ag.hands_welded():
                    continue
                try:
                    ok_to = ag.inventory.takeoff(a_it)
                    _sync_pw()
                    if ok_to is False:
                        break
                except (AgentPanic, AssertionError):
                    break
            mw = ag.inventory.items.main_hand
            if mw is not None and mw.status != Item.CURSED and not ag.hands_welded():
                try:
                    with ag.atom_operation():
                        ag.step(A.Command.WIELD)
                        if 'What do you want to wield?' in (ag.single_message or ''):
                            ag.type_text('-')
                except (AgentPanic, AssertionError):
                    pass
                _sync_pw()
            _drop_unequipped_pw()

        def _step_to(dst):
            cur_y, cur_x = int(ag.blstats.y), int(ag.blstats.x)
            ag.direction(ag.calc_direction(cur_y, cur_x, dst[0], dst[1]))
            _sync_pw()
            return (int(ag.blstats.y), int(ag.blstats.x)) == dst

        unblocked = False
        try:
            with ag.atom_operation(allow_update=True):
                ag.log(
                    f'SOKO PIT_WALK squeeze-unblock: S={stance} B={B} L={L}({int(L_has_b)}) '
                    f'R={R}({int(R_has_b)}) into_R={int(push_B_into_R)} cap={cap}'
                )
                _strip_for_squeeze_pw()
                if (int(ag.blstats.y), int(ag.blstats.x)) != stance:
                    return False
                if not _step_to(B):
                    return False
                ag._luck_penalty_until = max(
                    getattr(ag, '_luck_penalty_until', -1),
                    (int(ag.blstats.time) // 600 + 1) * 600 + 2,
                )
                # Push target side clear first, then stand on opposite side and push B into target side
                tgt, opp, tgt_has_b, opp_has_b = (R, L, R_has_b, L_has_b) if push_B_into_R else (L, R, L_has_b, R_has_b)
                if tgt_has_b:
                    if not _step_to(tgt):
                        return False
                    # Step back onto boulder B to reach opp
                    if not _step_to(B):
                        return False
                # Move to opp (pushing opp boulder aside if present)
                if not _step_to(opp):
                    return False
                # Push B into tgt -> B becomes empty and hero lands on B!
                if _step_to(B):
                    unblocked = True
                    if lv.objects[B] in G.BOULDER:
                        lv.objects[B] = SS.S_room
                # Return to stance S to recover all dropped gear
                if (int(ag.blstats.y), int(ag.blstats.x)) != stance:
                    if abs(int(ag.blstats.y) - sy) + abs(int(ag.blstats.x) - sx) == 1:
                        _step_to(stance)
        except (AgentPanic, AssertionError) as exc:
            ag.log(f'SOKO PIT_WALK squeeze-unblock interrupted: {exc}')
        finally:
            try:
                with ag.atom_operation(allow_update=True):
                    _sync_pw()
                    # Step back to stance S if 1 or 2 orthogonal steps away
                    for _ in range(3):
                        cy_, cx_ = int(ag.blstats.y), int(ag.blstats.x)
                        if (cy_, cx_) == stance:
                            break
                        if abs(cy_ - sy) + abs(cx_ - sx) == 1:
                            _step_to(stance)
                        elif (cy_, cx_) in (L, R):
                            _step_to(B)
                        else:
                            break
                    if (int(ag.blstats.y), int(ag.blstats.x)) == stance and did_drop:
                        ag.inventory.get_items_below_me()
                        rem = Counter(pre_below)
                        pick_back = []
                        for it_b in (ag.inventory.items_below_me or ()):
                            if it_b.is_corpse():
                                continue
                            if rem.get(it_b.text, 0) > 0:
                                rem[it_b.text] -= 1
                                continue
                            pick_back.append(it_b)
                        if pick_back:
                            try:
                                ag.inventory.pickup(pick_back)
                            except (AgentPanic, AssertionError):
                                pass
                        _sync_pw()
                        try:
                            ag.wield_best_melee_weapon()
                        except (AgentPanic, AssertionError):
                            pass
                        try:
                            ag.inventory.wear_best_stuff().run()
                        except (AgentPanic, AssertionError):
                            pass
                    elif did_drop:
                        # Record pile so SOKO_GEAR_AND_COCKATRICE_V1 / were_refetch recovers it safely
                        pile_sq = (*lv.key(), sy, sx, int(ag.blstats.time))
                        piles_sq = ag.__dict__.setdefault('_were_piles', [])
                        if not any(p[:4] == pile_sq[:4] for p in piles_sq):
                            piles_sq.append(pile_sq)
            except (AgentPanic, AssertionError):
                pass
        self._pw_stuck = 0 if unblocked else self._pw_stuck + 1
        return False

    def _soko_pit_walk_break_step(self, ups, walls, here):
        """SOKO_PIT_WALK_BREAK_V1: when 4:4 PIT_WALK has no boulder-free path to < (which would
        otherwise drop all of Sokoban), run a 4-way 0-1 BFS allowing <=2 boulder breaks with an
        uncursed pick-axe/mattock (dig.c:218, sokoban_guilt() -1 Luck)."""
        from collections import deque
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        pw_breaks = getattr(self, '_pw_breaks', 0)
        pw_dig_tries = getattr(self, '_pw_dig_tries', 0)
        h_lim = Hunger.FAINTING if jf_config.SOKO_DROP_RESCUE_V6 else Hunger.WEAK
        max_pw_breaks = 5 if jf_config.SOKO_DROP_ELIM_V13 else (3 if jf_config.SOKO_DROP_ELIM_V10 else 2)
        max_pw_tries = 18 if jf_config.SOKO_DROP_ELIM_V13 else 8
        if pw_breaks >= max_pw_breaks or pw_dig_tries >= max_pw_tries or bl.hunger_state >= h_lim:
            return None
        pick = self._bt_pick()
        strike = self._bt_strike() if (pick is None and (jf_config.SOKO_STEP_BUDGET_AND_STALL_V1 or jf_config.SOKO_DROP_RESCUE_V6)) else None
        if pick is None and strike is None:
            return None
        boulders = utils.isin(agent.glyphs, G.BOULDER) | utils.isin(lv.objects, G.BOULDER)
        passable_b = ~walls & (lv.walkable | utils.isin(lv.objects, G.TRAPS) |
                               utils.isin(lv.objects, G.STAIR_UP) | boulders | (lv.objects == -1))
        hh, ww = passable_b.shape
        dist = {here: 0}
        prev = {here: None}
        q = deque([here])
        goal = None
        while q:
            c = q.popleft()
            if c in ups:
                goal = c
                break
            d0 = dist[c]
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = c[0] + dy, c[1] + dx
                if not (0 <= ny < hh and 0 <= nx < ww) or not passable_b[ny, nx]:
                    continue
                w = 1 if boulders[ny, nx] else 0
                nd = d0 + w
                if nd > max_pw_breaks - pw_breaks:
                    continue
                n = (ny, nx)
                if nd < dist.get(n, 10**9):
                    dist[n] = nd
                    prev[n] = c
                    if w == 0:
                        q.appendleft(n)
                    else:
                        q.append(n)
        if goal is None or dist[goal] < 1:
            return None
        c = goal
        while prev[c] != here:
            c = prev[c]
        ny, nx = c
        if not boulders[ny, nx]:
            if agent.monster_tracker.monster_mask[ny, nx]:
                agent.search()
                return False
            agent.direction(agent.calc_direction(here[0], here[1], ny, nx))
            self._pw_stuck = 0 if (int(agent.blstats.y), int(agent.blstats.x)) != here else self._pw_stuck + 1
            return False
        d = agent.calc_direction(here[0], here[1], ny, nx)
        if pick is None and strike is not None:
            if (jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 or jf_config.SOKO_DROP_ELIM_V10) and not any(x is strike for x in agent.inventory.items):
                try:
                    strike = agent.inventory.move_to_inventory(strike)
                    agent.inventory.items.update(force=True)
                except (AgentPanic, AssertionError) as e:
                    agent.log(f'SOKO PIT_WALK extract strike failed: {e}')
                    return None
            agent.log(f'SOKO PIT_WALK zapping {strike.text!r} at blocking boulder {(ny, nx)} '
                      f'(need {dist[goal]} break(s) to <)')
            self._pw_dig_tries = pw_dig_tries + 1
            try:
                agent.zap(strike, d)
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO PIT_WALK strike failed: {e}')
            if 'Nothing happens' in (agent.message or '') or 'You wrest' in (agent.message or ''):
                agent.inventory.mark_empty(strike)
        else:
            if (jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 or jf_config.SOKO_DROP_ELIM_V10) and not any(x is pick for x in agent.inventory.items):
                try:
                    pick = agent.inventory.move_to_inventory(pick)
                    agent.inventory.items.update(force=True)
                except (AgentPanic, AssertionError) as e:
                    agent.log(f'SOKO PIT_WALK extract pick failed: {e}')
                    return None
            shield = agent.inventory.items.off_hand
            if pick.object.name == 'dwarvish mattock' and shield is not None and shield.is_armor() and shield.equipped:
                agent.inventory.takeoff(shield)
                agent.inventory.items.update(force=True)
                if jf_config.SOKO_ZAPPER_AND_PINNED_V4:
                    pick = self._bt_pick()
                    if pick is None:
                        return None
            agent.log(f'SOKO PIT_WALK breaking blocking boulder at {(ny, nx)} with {pick.object.name} '
                      f'(need {dist[goal]} break(s) to <)')
            self._pw_dig_tries = pw_dig_tries + 1
            if jf_config.SOKO_DROP_ELIM_V11:
                # NetHack 3.6.7 dig.c:218: digging a boulder in Sokoban triggers sokoban_guilt (-1 Luck)
                # immediately even if digging is multi-turn or welds a cursed mattock -> protect against WELD_PRAY!
                agent._luck_penalty_until = max(getattr(agent, '_luck_penalty_until', -1),
                                                (int(bl.time) // 600 + 1) * 600 + 2)
            try:
                with agent.atom_operation():
                    agent.step(A.Command.APPLY)
                    agent.type_text(agent.inventory.items.get_letter(pick))
                    for _ in range(4):
                        m = agent.single_message or ''
                        if 'In what direction do you want to dig' in m:
                            agent.direction(d)
                            break
                        if 'You are now wielding' in m or '--More--' in m or agent._observation['misc'][2]:
                            agent.type_text(' ')
                        else:
                            break
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO PIT_WALK dig failed: {e}')
            if 'welded to your hand' in (agent.message or ''):
                mh_pw = agent.inventory.items.main_hand
                if not (jf_config.SOKO_DROP_ELIM_V11 and mh_pw is not None and mh_pw.is_unambiguous()
                        and mh_pw.object.name in ('pick-axe', 'dwarvish mattock')):
                    agent._pick_unusable = True
        if agent.glyphs[ny, nx] not in G.BOULDER:
            used_tp = bool(pick is None and strike is not None and strike.is_unambiguous() and strike.object.name == 'teleportation')
            self._pw_breaks = pw_breaks + 1
            if not used_tp:
                agent._luck_penalty_until = max(getattr(agent, '_luck_penalty_until', -1),
                                                (bl.time // 600 + self._pw_breaks) * 600 + 2)
            if lv.objects[ny, nx] in G.BOULDER:
                lv.objects[ny, nx] = SS.S_room
        agent.inventory.items.update(force=True)
        try:
            agent.wield_best_melee_weapon()
        except (AgentPanic, AssertionError):
            pass
        self._pw_stuck = 0
        return False

    def _soko_bt_plan_path(self):
        """0-1 BFS (hole-free, boulder-minimizing) from hero to closest unwalked 4:1 prize square.

        Returns (path_excluding_start, n_boulders) or (None, None) if unreachable without crossing holes.
        """
        from collections import deque
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        tag = self.__dict__.get('_bh_tags', {}).get(lv.key())
        walked = self.__dict__.setdefault('_bh_prize_walked', set())
        prize = self._BT_PRIZE.get(tag, [])
        left = {(row - 1, x) for (x, row) in prize if (x, row) not in walked}
        if not left:
            return [], 0
        holes = utils.isin(lv.objects, G.TRAPS)
        boulders = utils.isin(agent.glyphs, G.BOULDER)
        walls = utils.isin(lv.objects, G.WALL) | utils.isin(agent.glyphs, G.WALL) | \
            utils.isin(lv.objects, G.BARS) | utils.isin(agent.glyphs, G.BARS)
        passable = ~walls & ~holes
        start = (int(bl.y), int(bl.x))
        if start in left:
            return [], 0
        hh, ww = passable.shape
        dist = {start: 0}
        prev = {start: None}
        q = deque([start])
        goal = None
        while q:
            c = q.popleft()
            if c in left:
                goal = c
                break
            d0 = dist[c]
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = c[0] + dy, c[1] + dx
                if not (0 <= ny < hh and 0 <= nx < ww) or not passable[ny, nx]:
                    continue
                w = 1 if boulders[ny, nx] else 0
                nd = d0 + w
                n = (ny, nx)
                if nd < dist.get(n, 10**9):
                    dist[n] = nd
                    prev[n] = c
                    if w == 0:
                        q.appendleft(n)
                    else:
                        q.append(n)
        if goal is None:
            return None, None
        path = []
        c = goal
        while prev[c] is not None:
            path.append(c)
            c = prev[c]
        return path, dist[goal]

    def _soko_bt_min_boulders(self):
        path, nb = self._soko_bt_plan_path()
        bt_cap = 6 if (jf_config.SOKO_DROP_ELIM_V12_CLEAN and getattr(self.agent, 'inventory', None) is not None and self._bt_pick() is not None) else 3
        if path is None or nb > bt_cap:
            return None
        return nb

    def _soko_breakthrough_step(self):
        """SOKO_BREAKTHROUGH: walk (4-way, never onto a hole) to the prize squares, breaking the boulders in the way with a
        pick (at most 3; Luck -1 each, no prayer until it times out). True: done; False: acted; None: give up."""
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        tag = self.__dict__.get('_bh_tags', {}).get(lv.key())
        walked = self.__dict__.setdefault('_bh_prize_walked', set())
        here = (bl.x, bl.y + 1)
        prize = self._BT_PRIZE.get(tag, [])
        if here in prize:
            if jf_config.SOKO_TOP_RESCUE_V1:
                try:
                    agent.inventory.get_items_below_me()
                    pitems = self._soko_prize_below(lv)
                    if pitems:
                        agent.log(f'SOKO BREAKTHROUGH picking up prize at {here}: {[i.text for i in pitems]}')
                        agent.inventory.pickup(pitems)
                except (AgentPanic, AssertionError):
                    pass
            walked.add(here)
        left = [(row - 1, x) for (x, row) in prize if (x, row) not in walked]
        if not left:
            agent.log(f'SOKO BREAKTHROUGH done: prize squares walked ({self._bt_breaks} boulders broken)')
            self._soko_breakthrough = None
            self._soko_bh_done = True
            return True
        bt_timeout = 6000 if jf_config.SOKO_TOP_RESCUE_V1 else 600
        if bl.time - self._bt_start > bt_timeout:
            agent.log('SOKO BREAKTHROUGH out of time')
            return None
        boulders = utils.isin(agent.glyphs, G.BOULDER)
        if jf_config.SOKO_TOP_RESCUE_V1:
            path, nb = self._soko_bt_plan_path()
            if path is None or not path:
                agent.log(f'SOKO BREAKTHROUGH no path to the prize squares {left}')
                return None
            bt_cap = 6 if (jf_config.SOKO_DROP_ELIM_V12_CLEAN and getattr(self.agent, 'inventory', None) is not None and self._bt_pick() is not None) else 3
            if nb > bt_cap - self._bt_breaks:
                agent.log(f'SOKO BREAKTHROUGH needs {nb} breaks (budget left {bt_cap - self._bt_breaks})')
                return None
        else:
            holes = utils.isin(lv.objects, G.TRAPS)
            # Sokoban is walled in and premapped: anything but a wall, bars or a hole will do (the prize room behind the
            # unsolved part isn't 'walkable' yet -- its sleepers and items hide the floor; smokesk: 'no path' 4 of 4)
            walls = utils.isin(lv.objects, G.WALL) | utils.isin(agent.glyphs, G.WALL) | \
                utils.isin(lv.objects, G.BARS) | utils.isin(agent.glyphs, G.BARS)
            passable = ~walls & ~holes
            from collections import deque
            start = (bl.y, bl.x)
            prev = {start: None}
            q = deque([start])
            goal = None
            while q:
                c = q.popleft()
                if c in left:
                    goal = c
                    break
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    n = (c[0] + dy, c[1] + dx)
                    if n in prev or not (0 <= n[0] < passable.shape[0] and 0 <= n[1] < passable.shape[1]) or \
                            not passable[n]:
                        continue
                    prev[n] = c
                    q.append(n)
            if goal is None:
                agent.log(f'SOKO BREAKTHROUGH no path to the prize squares {left}')
                return None
            path = []
            c = goal
            while prev[c] is not None:
                path.append(c)
                c = prev[c]
        ny, nx = path[-1]
        if (jf_config.SOKO_41_PRIZE_AND_RESCUE_V1
                and bl.time < getattr(self, '_bt_retreat_until', -1)):
            # Walk back toward the north room (row 4) so a peaceful monster in the 1-wide
            # east corridor (x=50) can pass out instead of 1-tile tangoing forever (975200018).
            holes = utils.isin(lv.objects, G.TRAPS)
            walls = (utils.isin(lv.objects, G.WALL) | utils.isin(agent.glyphs, G.WALL)
                     | utils.isin(lv.objects, G.BARS) | utils.isin(agent.glyphs, G.BARS)
                     | utils.isin(lv.objects, G.DOOR_CLOSED))
            hh_, ww_ = lv.objects.shape
            moved_retreat = False
            for rdy, rdx in ((-1, 0), (0, -1), (0, 1)):
                ry, rx = int(bl.y) + rdy, int(bl.x) + rdx
                if (0 <= ry < hh_ and 0 <= rx < ww_
                        and not walls[ry, rx] and not holes[ry, rx] and not boulders[ry, rx]
                        and not agent.monster_tracker.monster_mask[ry, rx]):
                    if int(bl.y) > 4 or rx < int(bl.x):
                        try:
                            agent.move(ry, rx)
                            moved_retreat = True
                            break
                        except (AgentPanic, AssertionError):
                            pass
            if not moved_retreat:
                agent.search()
            return False
        if not boulders[ny, nx]:
            if jf_config.SOKO_TOP_RESCUE_V1 and agent.monster_tracker.monster_mask[ny, nx]:
                if jf_config.SOKO_41_PRIZE_AND_RESCUE_V1:
                    here_yx = (int(bl.y), int(bl.x))
                    if getattr(self, '_bt_mwait_pos', None) != (here_yx, (ny, nx)):
                        self._bt_mwait_pos = (here_yx, (ny, nx))
                        self._bt_mwait_n = 0
                    self._bt_mwait_n += 1
                    is_peaceful = bool(agent.monster_tracker.peaceful_monster_mask[ny, nx])
                    if is_peaceful and self._bt_mwait_n >= 6:
                        if int(bl.x) == 50 and int(bl.y) >= 5:
                            self._bt_retreat_until = int(bl.time) + 25
                            self._bt_mwait_n = 0
                            agent.log(f'SOKO BREAKTHROUGH peaceful corridor blocker at {(ny, nx)}: retreating north 25t')
                            return False
                        dy_b, dx_b = int(bl.y) - ny, int(bl.x) - nx
                        holes = utils.isin(lv.objects, G.TRAPS)
                        walls = (utils.isin(lv.objects, G.WALL) | utils.isin(agent.glyphs, G.WALL)
                                 | utils.isin(lv.objects, G.BARS) | utils.isin(agent.glyphs, G.BARS)
                                 | utils.isin(lv.objects, G.DOOR_CLOSED))
                        hh_, ww_ = lv.objects.shape
                        for rdy, rdx in ((dy_b, dx_b), (-1, 0), (0, -1), (0, 1), (1, 0)):
                            ry, rx = int(bl.y) + rdy, int(bl.x) + rdx
                            if (ry, rx) == (ny, nx) or not (0 <= ry < hh_ and 0 <= rx < ww_):
                                continue
                            if (not walls[ry, rx] and not holes[ry, rx] and not boulders[ry, rx]
                                    and not agent.monster_tracker.monster_mask[ry, rx]):
                                try:
                                    agent.move(ry, rx)
                                    self._bt_mwait_n = 0
                                    return False
                                except (AgentPanic, AssertionError):
                                    pass
                agent.search()
                return False
            self._bt_mwait_n = 0
            if (jf_config.SOKO_EXHAUST_ZAPPER_AND_ELB3_V1
                    and (lv.objects[ny, nx] in G.DOOR_CLOSED or agent.glyphs[ny, nx] in G.DOOR_CLOSED)):
                from .door_reach import zoo_entry_ready
                if not zoo_entry_ready(agent, (ny, nx)):
                    self._zoo_wait = getattr(self, '_zoo_wait', 0) + 1
                    agent.search()
                    return False
                try:
                    agent.open_door(ny, nx)
                except (AgentPanic, AssertionError):
                    pass
                if lv.objects[ny, nx] in G.DOOR_CLOSED or agent.glyphs[ny, nx] in G.DOOR_CLOSED:
                    d = agent.calc_direction(bl.y, bl.x, ny, nx)
                    try:
                        with agent.atom_operation():
                            agent.step(A.Command.KICK)
                            agent.direction(d)
                    except (AgentPanic, AssertionError):
                        agent.search()
                return False
            if jf_config.SOKO_TOP_RESCUE_V1 and lv.objects[ny, nx] in G.DOOR_CLOSED:
                try:
                    agent.go_to(ny, nx)
                except (AgentPanic, AssertionError):
                    agent.move(ny, nx)
            else:
                agent.move(ny, nx)
            return False
        if self._bt_breaks >= 3 or bl.hunger_state >= Hunger.WEAK:
            agent.log(f'SOKO BREAKTHROUGH stops: {self._bt_breaks} breaks, hunger {bl.hunger_state}')
            return None
        pick = self._bt_pick()
        strike = None if pick is not None else self._bt_strike()
        if pick is None and strike is None:
            return None
        if pick is None:
            if (jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1) and not any(x is strike for x in agent.inventory.items):
                try:
                    strike = agent.inventory.move_to_inventory(strike)
                    agent.inventory.items.update(force=True)
                except (AgentPanic, AssertionError):
                    return None
            d = agent.calc_direction(bl.y, bl.x, ny, nx)
            is_tp_bt = bool(strike.is_unambiguous() and strike.object.name == 'teleportation')
            agent.log(f'SOKO BREAKTHROUGH zapping {strike.text!r} at boulder {(ny, nx)} '
                      f'({len(path)} steps to the prize)')
            self._bt_breaks += 1
            if not is_tp_bt:
                agent._luck_penalty_until = max(getattr(agent, '_luck_penalty_until', -1),
                                                (bl.time // 600 + self._bt_breaks) * 600 + 2)
            try:
                agent.zap(strike, d)
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO BREAKTHROUGH strike failed: {e}')
            finally:
                m = agent.message or ''
                fractured = ('falls apart' in m or 'crumbling sound' in m
                             or agent.glyphs[ny, nx] not in G.BOULDER)
                if fractured:
                    if lv.objects[ny, nx] in G.BOULDER:
                        lv.objects[ny, nx] = SS.S_room
                    if (not is_tp_bt) and getattr(agent, '_boulder_msg_t', None) != agent.blstats.time:
                        agent._boulder_msg_t = agent.blstats.time
                        lv.soko_broken = getattr(lv, 'soko_broken', 0) + 1
                if 'Nothing happens' in m or 'You wrest' in m:
                    agent.inventory.mark_empty(strike)
            agent.inventory.items.update(force=True)
            return False
        shield = agent.inventory.items.off_hand
        if (jf_config.SOKO_DROP_ELIM_V7 or jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1) and not any(x is pick for x in agent.inventory.items):
            try:
                pick = agent.inventory.move_to_inventory(pick)
                agent.inventory.items.update(force=True)
            except (AgentPanic, AssertionError):
                return None
        if pick.object.name == 'dwarvish mattock' and shield is not None and shield.is_armor() and shield.equipped:
            agent.inventory.takeoff(shield)
            agent.inventory.items.update(force=True)
            if jf_config.SOKO_ZAPPER_AND_PINNED_V4:
                pick = self._bt_pick()
                if pick is None:
                    return None
        d = agent.calc_direction(bl.y, bl.x, ny, nx)
        agent.log(f'SOKO BREAKTHROUGH breaking the boulder at {(ny, nx)} with the {pick.object.name} '
                  f'({len(path)} steps to the prize)')
        self._bt_breaks += 1
        agent._luck_penalty_until = max(getattr(agent, '_luck_penalty_until', -1),
                                        (bl.time // 600 + self._bt_breaks) * 600 + 2)
        try:
            with agent.atom_operation():
                agent.step(A.Command.APPLY)
                agent.type_text(agent.inventory.items.get_letter(pick))
                for _ in range(4):
                    m = agent.single_message or ''
                    if 'In what direction do you want to dig' in m:
                        agent.direction(d)
                        break
                    if 'You are now wielding' in m or '--More--' in m or agent._observation['misc'][2]:
                        agent.type_text(' ')
                    else:
                        break
        except (AgentPanic, AssertionError) as e:
            agent.log(f'SOKO BREAKTHROUGH dig failed: {e}')
        if 'welded to your hand' in (agent.message or ''):
            agent._pick_unusable = True
        agent.inventory.items.update(force=True)
        try:
            agent.wield_best_melee_weapon()
        except (AgentPanic, AssertionError):
            pass
        return False

    def _soko_peek(self, my, mx):
        """(ours) JF_SOKO_MB: with telepathy, a blindfold/towel on for a moment shows what stands at (my, mx)."""
        agent = self.agent
        if not getattr(agent.character, 'telepathic', False) or agent.character.prop.blind:
            return None
        tool = next((i for i in agent.inventory.items if i.objs and i.objs[0].name in self._MB_TOOLS and
                     not i.equipped and i.status != Item.CURSED), None)
        if tool is None or getattr(agent, '_feye_blindfold_stuck', False):
            return None
        letter = agent.inventory.items.get_letter(tool)
        seen = None
        with agent.atom_operation():
            def put_on():
                if 'What do you want to put on?' in agent.single_message:
                    yield letter
            agent.step(A.Command.PUTON, put_on())
            if agent.character.prop.blind:
                g = agent.glyphs[my, mx]
                seen = MON.permonst(g).mname if MON.is_monster(g) else 'nothing'
                agent.inventory.items.update(force=True)
                worn = next((i for i in agent.inventory.items if i.objs and i.objs[0].name in self._MB_TOOLS and
                             i.equipped), None)
                wletter = agent.inventory.items.get_letter(worn) if worn is not None else letter
                def remove():
                    if 'What do you want to remove?' in agent.single_message:
                        yield wletter
                agent.step(A.Command.REMOVE, remove())
                if agent.character.prop.blind:
                    agent._feye_blindfold_stuck = True
        agent.log(f'SOKO telepathy peek behind the boulder at {(my, mx)}: {seen}')
        return seen

    def _soko_monster_behind(self, ty, tx, dy, dx, round_):
        """(ours) JF_SOKO_MB: 'You hear a monster behind the boulder' when pushing from (ty, tx) along (dy, dx).
        The monster at (ty+2dy, tx+2dx) is usually a hostile trying to reach us, so it stays pressed against the
        boulder. 1) telepathy peek (what and where); 2) reach one of its other neighbours and attack it there;
        3) else walk ~10 squares off and wait so it comes round to us (fight2 takes it), then come back."""
        agent = self.agent
        my, mx = ty + 2 * dy, tx + 2 * dx
        by, bx = ty + dy, tx + dx
        if round_ == 1:
            seen = self._soko_peek(my, mx)
            self._soko_mb_seen = seen
        seen = getattr(self, '_soko_mb_seen', None)
        # only a weak one is worth a fight: an XL 8-9 lured an ogre (killed us) and random spawns got 5 more games
        # while we waited (soko26: 6 deaths in Sokoban vs 2). Unknown or strong: drop now, come back at XL 12
        weak = False
        if seen not in (None, 'nothing'):
            try:
                weak = MON.permonst(MON.from_name(seen)).difficulty <= agent.blstats.experience_level - 3
            except Exception:
                weak = False
        if seen in (None, 'nothing'):
            # unseen (no telepathy/blindfold) or 'nothing' (mindless, or it moved): wait as before; the push's own
            # caps (15 waits, 20 tries) and the last-resort rounds drop the level if it stays
            agent.search(3)
            return
        if not weak:
            self._soko_drop(f'monster behind boulder ({seen})', my)
        dis = agent.bfs()
        spots = [(ny, nx) for ny, nx in agent.neighbors(my, mx, shuffle=False)
                 if (ny, nx) != (by, bx) and dis[ny, nx] != -1]
        if spots:
            sy, sx = min(spots, key=lambda p: dis[p])
            agent.log(f'SOKO monster behind the boulder at {(my, mx)}: going round to {(sy, sx)}')
            try:
                agent.go_to(sy, sx)
                for _ in range(6):
                    g = agent.glyphs[my, mx]
                    if not (MON.is_monster(g) or g in G.INVISIBLE_MON):
                        break
                    with agent.atom_operation():
                        agent.step(A.Command.FIGHT)
                        agent.direction(my, mx)
                        if 'Really attack' in agent.single_message:
                            agent.type_text('n')   # a peaceful: leave it
                            break
            except AgentPanic:
                pass
            return
        far = [(int(y), int(x)) for y, x in zip(*((dis >= 8) & (dis <= 14)).nonzero())]
        if far:
            fy, fx = far[agent.rng.randint(len(far))]
            agent.log(f'SOKO monster behind the boulder at {(my, mx)}: luring it, waiting at {(fy, fx)}')
            try:
                agent.go_to(fy, fx)
                agent.search(10)
            except AgentPanic:
                pass
            return
        agent.search(3)

    def _soko_stall_dig(self):
        """(ours) JF_SOKO_STALL_DIG (David's idea): a FIND_SOKOBAN stall above or on the entrance level (the
        Oracle's + 1) digs down one level -- even under JF_NO_DIG, this is strategic digging. On the entrance level
        the route then says 'overshot, going back up' and the '<' brings us back onto its '>', away from whatever
        held us (a '>' behind a secret door on Dlvl 2, a floating eye in a Dlvl 7 corridor). True if we dug through."""
        if os.environ.get("JF_SOKO_STALL_DIG") != "1":
            return False
        lv = self.agent.current_level()
        if lv.dungeon_number != Level.DUNGEONS_OF_DOOM:
            return False
        entry = self.oracle_level[1] + 1 if self.oracle_level is not None else 10
        if lv.level_number > entry:
            return False   # below the entrance: digging only takes us further away
        inv = self.agent.inventory.items
        tool = self.dive.best_digging_tool(inv)
        main = inv.main_hand
        if tool is None or (main is not None and main is not tool and main.status == Item.CURSED):
            if jf_config.FIND_SOKO_DIG_GUARD_V1 and self.agent._dig_down_possible():
                # NetHack 3.6.7 dig.c:1442: a wand of digging zapped '>' digs down 1 level
                # even when a floating eye traps us in a dead-end corridor (978800038).
                dwand = next((i for i in inv if i.category == nh.WAND_CLASS and i.is_unambiguous()
                              and i.object.name == 'digging' and not self.agent.inventory.is_known_empty(i)
                              and i.comment != 'EMPT'), None)
                if dwand is not None:
                    key = lv.key()
                    self.agent.log(f'TOUR stalled in FIND_SOKOBAN on {key} (entrance Dlvl {entry}): '
                                   f'zapping {dwand.text!r} down')
                    try:
                        self.agent.zap(dwand, '>')
                    except (AgentPanic, AssertionError):
                        pass
                    if 'too hard to dig' in (self.agent.message or ''):
                        self.dive.undiggable.add(key)
                    if self.agent.current_level().key() != key:
                        self.agent.log(f'TOUR wand-dug through to {self.agent.current_level().key()}')
                        return True
            return False
        key = lv.key()
        self.agent.log(f'TOUR stalled in FIND_SOKOBAN on {key} (entrance Dlvl {entry}): digging down '
                       f'with {tool.text!r}')
        for _ in range(15):
            try:
                self.dive.dig_with_tool(tool)
            except AgentPanic:
                pass
            if self.agent.current_level().key() != key:
                self.agent.log(f'TOUR dug through to {self.agent.current_level().key()}')
                return True
            tool = self.dive.best_digging_tool(self.agent.inventory.items)
            if tool is None:
                break
        return False

    def _tour_stalled(self):
        """The tour has kept within 8 squares of one spot on one level, same milestone, TOUR_STALL_TURNS turns."""
        bl = self.agent.blstats
        if self.milestone == Milestone.SOLVE_SOKOBAN and \
                bl.time - getattr(self, '_soko_last_push_t', -10 ** 9) < 300:
            # (ours) JF_SOKO_STRICT progress: a Sokoban level is ~13 squares wide and its solution 150-500 pushes,
            # so solving it stays within 8 squares for 1500+ turns -- the guard dropped a level being solved (s10013)
            self._stall_anchor = None
            return False
        if self.milestone == Milestone.SOLVE_SOKOBAN and self.agent.current_level().key() == (Level.SOKOBAN, 1) and \
                bl.time - getattr(self.agent, '_last_kill_t', -10 ** 9) < 200:
            # (2026-09-30) clearing the top level's zoo from its corridor is progress too: dbg162 s10369 solved the
            # puzzle, killed ~15 zoo monsters in 1500 turns at the corridor mouth, and the guard ended it -- no prize
            self._stall_anchor = None
            return False
        key = self.agent.current_level().key()
        solved_41 = (jf_config.SOKO_41_PRIZE_AND_RESCUE_V1
                     and self.milestone == Milestone.SOLVE_SOKOBAN
                     and key == (Level.SOKOBAN, 1)
                     and not self._soko_puzzle_open(self.agent.current_level()))
        if solved_41:
            lv41 = self.agent.current_level()
            walked_n = len(self.__dict__.get('_bh_prize_walked', ()))
            zoo_w = int(getattr(self, '_zoo_wait', 0))
            if (bl.time - getattr(self.agent, '_last_kill_t', -10 ** 9) < 300
                    or self._soko_prize_below(lv41)
                    or walked_n != getattr(self, '_stall_41_walked_n', 0)
                    or zoo_w != getattr(self, '_stall_41_zoo_wait', 0)):
                self._stall_41_walked_n = walked_n
                self._stall_41_zoo_wait = zoo_w
                self._stall_anchor = None
                return False
        a = self._stall_anchor
        if a is None or a[0] != key or a[3] != self.milestone or \
                max(abs(bl.y - a[1][0]), abs(bl.x - a[1][1])) > 8:
            self._stall_anchor = (key, (bl.y, bl.x), bl.time, self.milestone)
            return False
        stall_lim = 2500 if solved_41 else jf_config.TOUR_STALL_TURNS
        return bl.time - a[2] >= stall_lim

    @staticmethod
    def _stall_goal_met(goal):
        try:
            return goal()
        except Exception:
            return False

    def _strategic_progression_owns(self):
        return (jf_config.DECISION1_STRATEGIC_PROGRESSION
                and self.agent.current_level().dungeon_number != Level.SOKOBAN
                and self._calm_policy_manages())

    def _get_presoko_plan(self):
        p = getattr(self, '_presoko_plan', None)
        if p is None:
            from .presoko_plan import PreSokoMacroPlan
            p = PreSokoMacroPlan(self)
            self._presoko_plan = p
        return p

    def _get_presoko_router(self):
        return self._get_presoko_plan()

    def current_strategy(self):
        # hypothesis: AutoAscend's levelling tour keeps the character alive to XL 10-13 (the elite's
        # recipe); once it is strong, the depth-first dive with the Quest-portal sweep is worth more
        # than further levelling (Home 1 = 0.366, Dlvl 20+ = 0.38+, vs XL 12 = 0.333).
        if jf_config.PRESOKO_MACRO_RL_V1:
            dive_cond = lambda: (self.milestone > Milestone.SOLVE_SOKOBAN) and self.dive.should_dive()
            return self.tour_strategy().until(self.agent, dive_cond).before(self.dive.strategy())
        if jf_config.PRESOKO_PLAN_MODE:
            plan = self._get_presoko_plan()
            if plan.should_block_balrog_dive():
                dive_cond = lambda p=plan: (not p.should_block_balrog_dive()) and self.dive.should_dive()
                return self.tour_strategy().until(self.agent, dive_cond).before(self.dive.strategy())
        return self.tour_strategy().until(self.agent, self.dive.should_dive).before(self.dive.strategy())

    def _run_tour_cycle(self, strategy, finished):
        # A declined route followed by exhausted local work can return without
        # reaching Agent.main's recovery counters (medium seed 970610014).
        # Yield control to existing panic recovery; never relax route hazards.
        before = self.agent.step_count
        result = strategy.run()
        if self.agent.step_count == before and not finished():
            raise AgentPanic('Tour strategies made no native input progress')
        return result

    @Strategy.wrap
    def tour_strategy(self):
        yield True
        if os.environ.get("JF_NOOP") == "1" and not getattr(self, '_noop_done', False):
            # (ours) A/A' calibration arm: one extra search at the start reshuffles every later random roll, the way
            # any code change does, without changing any behaviour -- its differences from A are pure noise
            self._noop_done = True
            self.agent.search()
        while 1:
            if jf_config.DECISION1_SOKO_SEARCH_GOAL:
                from .calm_milestones import finish_changed_search
                if finish_changed_search(self):
                    return  # Return to arbitration before dispatching another native milestone.
            explore_stairs_condition = lambda: False
            rust_exit_epoch = getattr(self.agent, '_rust_exit_epoch', 0)
            restart = lambda: False   # ends the current strategy without finishing the milestone
            rl_ctrl = None
            if jf_config.PRESOKO_MACRO_RL_V1 and self.milestone == Milestone.BE_ON_FIRST_LEVEL:
                from .presoko_rl.controller import get_presoko_rl_controller
                from .presoko_rl.policy import GOAL_ADVANCE_SOKO, GOAL_MINES_GEAR
                rl_ctrl = get_presoko_rl_controller(self.agent)
            router_plan = self._get_presoko_plan().choose_decision() if (rl_ctrl is None and jf_config.PRESOKO_PLAN_MODE) else None
            if rl_ctrl is not None:
                rl_goal = rl_ctrl.choose_goal(self)
                # Keep GOAL_MINES_GEAR strictly peaceful (never set pick_trip=True, which triggers dwarf hunting!)
                self.dive.pick_trip = False
                condition = lambda c=rl_ctrl: c.choose_goal(self) == GOAL_ADVANCE_SOKO
                level = rl_ctrl.goal_to_level(rl_goal)
                restart = lambda c=rl_ctrl, g=rl_goal: c.choose_goal(self) != g
            elif router_plan is not None:
                self.dive.pick_trip = router_plan.pick_trip
                condition = router_plan.condition
                level = router_plan.level
                restart = router_plan.restart
                self.agent._presoko_last_option = router_plan.name
                self.agent._presoko_last_layer = f'router:{router_plan.name}'
            elif self.milestone == Milestone.BE_ON_FIRST_LEVEL:
                self.dive.pick_trip = False
                if jf_config.MINETOWN_EARLY_PROG_V1 and jf_config.MINES_ROUTE_MODE != 'main_plus_rescue':
                    condition, level, restart = self._get_mines_prog().first_level_plan()
                else:
                    condition = self.dive.first_level_done
                    # explore_stairs_condition = lambda: self.agent.inventory.items.total_nutrition() == 0 and \
                    #                                    self.agent.blstats.hunger_state >= Hunger.NOT_HUNGRY
                    # GRIND_DEEP_XL: from that XL the grind goes on on Dlvl GRIND_DEEP_LEVEL -- on Dlvl 1 XL 6->8 takes
                    # a median 11,500 turns (7 of the grind's ~11 hunger prayers): spawns there are too weak
                    deep = bool(jf_config.GRIND_DEEP_XL) and \
                        self.agent.blstats.experience_level >= jf_config.GRIND_DEEP_XL
                    level = (Level.DUNGEONS_OF_DOOM, jf_config.GRIND_DEEP_LEVEL if deep else 1)
                    if jf_config.GRIND_DEEP_XL and not deep:
                        restart = lambda: self.agent.blstats.experience_level >= jf_config.GRIND_DEEP_XL
                    grind_level = self._grind_level()
                    if grind_level is not None:
                        # GRIND_LEVELS: the grind's level follows XL, see _grind_level
                        level = (Level.DUNGEONS_OF_DOOM, grind_level)
                        restart = lambda lv=grind_level: self._grind_level() != lv

            elif self.milestone == Milestone.FIND_SOKOBAN:
                since_s = self._soko_search_budget_start()
                # (ours) JF_SOKO_FIND: give up after SOKO_SEARCH_TURNS (like MINES_SEARCH_TURNS) and go on to Mines' End
                cap = self._soko_search_budget_cap()
                if jf_config.FIND_SOKO_NO_QUIT_V1 and cap:
                    cap = max(cap, 30000)
                elif jf_config.SOKO_NAV_TRAPS_V2 and cap and self.oracle_level is not None:
                    cap = max(cap, 16000)
                condition = lambda: self.agent.current_level().dungeon_number == Level.SOKOBAN or \
                    (cap and since_s is not None and self.agent.blstats.time - since_s > cap)
                level = (Level.SOKOBAN, 4)
                # (ours) JF_EARN_MAX_DL: with no Dlvl 1 grind (JF_GRIND_END_XL=1, eatD: fainting deaths 10 -> 3)
                # bots explored down to Dlvl 5-12 at XL 4-8 and died there (pyrolisk, mumak, ogre, leocrotta).
                # Below JF_SOKO_MIN_XL stay on Dlvl 1..EARN_MAX_DL (explore: floor food, items, kills); the
                # Sokoban search budget starts only at that XL
                earn = int(os.environ.get("JF_EARN_MAX_DL", 0))
                min_xl = int(os.environ.get("JF_SOKO_MIN_XL", 0))
                if earn and self.agent.blstats.experience_level < min_xl:
                    level = (Level.DUNGEONS_OF_DOOM, earn)
                    if not (self._shared_search_budget_owned() and
                            getattr(self, '_shared_soko_budget_started', False)):
                        self._milestone_since.pop(self.milestone, None)
                    restart = lambda: self.agent.blstats.experience_level >= min_xl

            elif self.milestone == Milestone.FIND_GNOMISH_MINES:
                since = self._milestone_since.setdefault(self.milestone, self.agent.blstats.time)
                # the branch hides behind unexplored rock on some Dlvl 2-4s: a jf9 game stood searching at
                # one Dlvl 4 spot for 1000+ turns, hunger-praying until a prayer failed (35 of 118 games
                # that left Dlvl 1 never reached the Mines; 14 of 83 that did needed 4000+ turns)
                _ms_cap = (int(jf_config.MINES_SEARCH_TURNS_FAST) if jf_config.MINETOWN_EARLY_PROG_V1
                           else jf_config.MINES_SEARCH_TURNS)
                condition = lambda mcap=_ms_cap: self.agent.current_level().dungeon_number == Level.GNOMISH_MINES or \
                    (mcap and self.agent.blstats.time - since > mcap)
                level = (Level.GNOMISH_MINES, 1)

            # elif self.milestone == Milestone.FIND_LIGHT_GNOMISH_MINES:
            #     condition = lambda: self.agent.current_level().dungeon_number == Level.GNOMISH_MINES \
            #             and self.agent.current_level().is_light_level()
            #     level = (Level.GNOMISH_MINES, 9)

            # elif self.milestone == Milestone.FARM_LIGHT_GNOMISH_MINES:
            #     condition = lambda: self.agent.blstats.experience_level >= 11
            #     level = (Level.GNOMISH_MINES, self.agent.current_level().level_number)

            elif self.milestone == Milestone.FIND_MINETOWN:
                if jf_config.MINETOWN_EARLY_PROG_V1:
                    _mp = self._get_mines_prog()
                    condition = _mp.minetown_visit_complete
                    level = _mp.find_minetown_target_level()
                    restart = lambda lv=level, c=_mp: c.find_minetown_target_level() != lv
                else:
                    condition = lambda: self.minetown_level is not None
                    level = (Level.GNOMISH_MINES, 4)  # TODO

            elif self.milestone == Milestone.SOLVE_SOKOBAN:
                # TODO: fix the condition, monster can destroy doors
                since_v = self._milestone_since.setdefault(self.milestone, self.agent.blstats.time)
                vcap = int(os.environ.get("JF_SOKO_SOLVE_TURNS", 8000)) if os.environ.get("JF_SOKO_WAIT") == "1" else 0
                # (ours) a total Sokoban budget (one game spent 19,000 turns on level 3 without a stall-skip)
                condition = lambda: (self.agent.current_level().key() == (Level.SOKOBAN, 1) and
                                     not utils.isin(self.agent.current_level().objects, G.DOOR_CLOSED).any() and
                                     os.environ.get("JF_SOKO_BOTHACK") != "1") or \
                    getattr(self, '_soko_bh_done', False) or \
                    (getattr(self.agent, '_soko_prize_logged', False) and
                     self.agent.current_level().key() == (Level.SOKOBAN, 1) and
                     (not jf_config.SOKO_PRIZE_SWEEP_V1 or
                      not self._soko_prize_below(self.agent.current_level()))) or \
                    (vcap and self._soko_budget_expired(since_v) and self._soko_budget_out())
                # (2026-09-30) the prize in the pack ends Sokoban too: a replay of s10308 held the bag from T16470 and
                # walked the top level until the 8000-turn budget (T21760)
                # (ours) JF_SOKO_BOTHACK: 'no closed door on the top level' fired mid-solve when the zoo's
                # monsters opened the doors; done = the solver's own verdict (holes filled, prize squares walked)
                level = (Level.SOKOBAN, 1)
                if jf_config.SOKO_DROP_ELIM_V11:
                    _hr_job = getattr(self, '_soko_hole_rescue', None)
                    if _hr_job is not None and _hr_job.get('phase') == 'fetch_44':
                        level = (Level.SOKOBAN, 4)
                        restart = lambda: (getattr(self, '_soko_hole_rescue', None) or {}).get('phase') != 'fetch_44'
                    else:
                        restart = lambda: (getattr(self, '_soko_hole_rescue', None) or {}).get('phase') == 'fetch_44'

            elif self.milestone == Milestone.FIND_MINES_END:
                condition = lambda: self.agent.current_level().key() == (Level.GNOMISH_MINES, 9) or \
                    self.mines_not_found  # TODO
                level = (Level.GNOMISH_MINES, 9)  # TODO

            else:
                # TODO
                condition = lambda: False
                level = (Level.DUNGEONS_OF_DOOM, 100)

            goal = condition
            watch_stall = Milestone.BE_ON_FIRST_LEVEL < self.milestone < Milestone.GO_DOWN and \
                bool(jf_config.TOUR_STALL_TURNS)
            if watch_stall:
                condition = lambda: goal() or self._tour_stalled()

            if condition():
                # Source-owned local counterfactual boundary: continue the same
                # production search for one fresh existing budget, or preserve
                # ordinary abandonment. No callback in default play.
                extension = getattr(self.agent, '_local_soko_abandon_observer', None)
                if self.milestone == Milestone.FIND_SOKOBAN and \
                        self.agent.current_level().dungeon_number != Level.SOKOBAN and \
                        extension is not None and extension():
                    now = int(self.agent.blstats.time)
                    self._milestone_since[self.milestone] = now
                    self._stall_anchor = None
                    self.agent._local_soko_extension_receipt = {
                        'time': now, 'milestone': self.milestone.name,
                        'search_budget_restarted': True, 'stall_anchor_cleared': True}
                    continue
                _stall_lim_fs = max(6, int(os.environ.get("JF_SOKO_STALL_RETRY", 0))) if jf_config.FIND_SOKO_NO_QUIT_V1 else int(os.environ.get("JF_SOKO_STALL_RETRY", 0))
                if watch_stall and not self._stall_goal_met(goal) and self._tour_stalled() and \
                        self.milestone == Milestone.FIND_SOKOBAN and \
                        getattr(self, '_soko_stall_retries', 0) < _stall_lim_fs:
                    # (ours) JF_SOKO_STALL_RETRY: 4 of 24 soko21 games stalled 1500 turns looking for Sokoban (a
                    # floating eye in a corridor, a monster parked on the next square) and dropped Sokoban for the
                    # dive -- two of them later reached Dlvl 22-26. Walk off at random and look again first
                    self._soko_stall_retries = getattr(self, '_soko_stall_retries', 0) + 1
                    self.agent.log(f'TOUR stalled in FIND_SOKOBAN at {self._stall_anchor[:2]}: '
                                   f'random walk and retry {self._soko_stall_retries}')
                    self._stall_anchor = None
                    if self._soko_stall_dig():
                        continue
                    for _ in range(40):
                        try:
                            self.agent._random_walk()
                        except AgentPanic:
                            break
                    continue
                if watch_stall and not self._stall_goal_met(goal) and self._tour_stalled():
                    if jf_config.SOKO_DROP_ELIM_V11 and self.milestone == Milestone.SOLVE_SOKOBAN:
                        _cur_lk = self.agent.current_level().key()
                        _bl_st = self.agent.blstats
                        _soko_busy = (
                            getattr(self, '_soko_hole_rescue', None) is not None
                            or bool(self.__dict__.get('_endgame_plan', {}).get((_cur_lk, False)))
                            or int(_bl_st.time) - int(getattr(self, '_last_soko_recover_solved_t', -99999)) < 800
                            or _bl_st.hitpoints < int(0.80 * _bl_st.max_hitpoints)
                        )
                        _soko_st_ext = self.__dict__.setdefault('_soko_stall_ext', {})
                        if _soko_busy and _soko_st_ext.get(_cur_lk, 0) < 3:
                            _soko_st_ext[_cur_lk] = _soko_st_ext.get(_cur_lk, 0) + 1
                            self.agent.log(f'TOUR_STALL deferred in SOLVE_SOKOBAN on {_cur_lk} (active solve/rest, ext {_soko_st_ext[_cur_lk]}/3)')
                            self._stall_anchor = None
                            continue
                        if _soko_st_ext.get((_cur_lk, 'unstick'), 0) < 1:
                            _soko_st_ext[(_cur_lk, 'unstick')] = 1
                            self.agent.log(f'TOUR_STALL attempting Sokoban blocker clear / unstick on {_cur_lk} before abandoning')
                            self._stall_anchor = None
                            self._soko_clear_path_blocker((int(_bl_st.y), int(_bl_st.x)))
                            continue
                    # held in one spot for TOUR_STALL_TURNS (a pocket we are too heavy to squeeze out of, a
                    # passage a jelly blocks, a shop door...): the next milestone takes us somewhere else, the
                    # last one (GO_DOWN) is the dive
                    skip = Milestone.FIND_MINES_END if self.milestone in (Milestone.FIND_SOKOBAN,
                                                                           Milestone.SOLVE_SOKOBAN) \
                        else (Milestone.FIND_SOKOBAN if (jf_config.MINETOWN_EARLY_PROG_V1 and self.milestone == Milestone.FIND_GNOMISH_MINES)
                              else Milestone(int(self.milestone) + 1))
                    self._last_tour_stall_ms = f"{self.milestone.name}@{self.agent.current_level().key()}"
                    self.agent.log(f'TOUR stalled {jf_config.TOUR_STALL_TURNS} turns at {self._stall_anchor[:2]} '
                                   f'in {self.milestone.name}: on to {skip.name}')
                    if self.milestone == Milestone.FIND_GNOMISH_MINES:
                        self.mines_not_found = True
                    self.milestone = skip
                    self._stop_after_soko()
                    self._stall_anchor = None
                    continue
                if self.milestone == Milestone.FIND_SOKOBAN and \
                        self.agent.current_level().dungeon_number != Level.SOKOBAN:
                    self.agent.log('TOUR no Sokoban entrance within the search budget: on to Mines\' End')
                    self.milestone = Milestone.FIND_MINES_END
                    self._stop_after_soko()
                    continue
                if self.milestone == Milestone.FIND_GNOMISH_MINES and \
                        self.agent.current_level().dungeon_number != Level.GNOMISH_MINES:
                    self.agent.log(f'TOUR no Mines entrance after {jf_config.MINES_SEARCH_TURNS} turns: '
                                   f'skipping Minetown, on to Sokoban')
                    self.mines_not_found = True
                    self.milestone = Milestone.FIND_SOKOBAN
                    continue
                was = self.milestone
                self.milestone = Milestone(int(self.milestone) + 1)
                self._stop_after_soko()
                if ((os.environ.get("JF_SOKO_FIRST") == "1" and not jf_config.MINETOWN_EARLY_PROG_V1)
                        or (jf_config.MINETOWN_EARLY_PROG_V1 and self._get_mines_prog().should_skip_mines_entirely())) \
                        and was == Milestone.BE_ON_FIRST_LEVEL:
                    # (ours) Sokoban first: its entrance is on the way down the main dungeon; the Mines -> Minetown ->
                    # back out -> Oracle trip killed or stalled ~half the games at XL8-10. Mines' End (via Minetown)
                    # comes after Sokoban, with its loot and reflection.
                    self.milestone = Milestone.FIND_SOKOBAN
                    self.agent.log('TOUR Sokoban first')
                elif jf_config.MINETOWN_EARLY_PROG_V1 and was == Milestone.BE_ON_FIRST_LEVEL:
                    self._get_mines_prog().mines_trip_started = True
                if jf_config.SKIP_SOKOBAN and self.milestone in (Milestone.FIND_SOKOBAN, Milestone.SOLVE_SOKOBAN) \
                        and self.agent.character.race in (Character.DWARF, Character.GNOME):
                    self.milestone = Milestone.FIND_MINES_END
                    self._stop_after_soko()
                continue


            # Shared traversal retains the observed destination as its public
            # progression objective. Native local exploration remains the
            # executor; emergencies/milestone completion keep their priorities.
            shared_floor = None
            if jf_config.DECISION1_CALM_POLICY and jf_config.DECISION1_CALM_NAVIGATION:
                shared_floor = self._shared_navigation_owner().floor_target()
                if shared_floor is not None:
                    level = shared_floor
                    legacy_restart = restart
                    restart = lambda: legacy_restart() or self._shared_navigation_owner().floor_target() != shared_floor

            def exploration_strategy(level, **kwargs):
                return (
                    Strategy(lambda: self.agent.exploration.explore1(level, trap_search_offset=1,
                        kick_doors=(self.agent.current_level().dungeon_number != Level.GNOMISH_MINES
                                    or (jf_config.MINETOWN_EARLY_PROG_V1 and self._get_mines_prog().may_kick_doors_in_mines())), **kwargs).strategy())
                    .preempt(self.agent, [
                        self.identify_items_on_altar().every(100),
                        self.identify_items_on_altar().condition(
                            lambda: self.agent.current_level().objects[self.agent.blstats.y,
                                                                       self.agent.blstats.x] in G.ALTAR),
                        self.dip_for_excalibur().condition(self._safe_to_dip).every(10),
                        # (ours) the tour has its own exploration step: our hooks must be here too
                        self.climb_out_of_mines().condition(lambda: os.environ.get("JF_SOKO_FIND") == "1"
                                                  and not self._strategic_progression_owns()),
                        self.wear_soko_prize().condition(lambda: os.environ.get("JF_SOKO_ROUTE") == "1").every(10),
                        self.read_unknown_scrolls().condition(lambda: jf_config.READ_SCROLLS or os.environ.get("JF_READ_SCROLLS") == "1").every(50),
                self.quaff_unknown_potions().condition(lambda: jf_config.QUAFF_TEST).every(50),
                        self.wear_good_rings().condition(lambda: jf_config.WEAR_GOOD_RINGS or os.environ.get("JF_RINGS") == "1").every(100),
                self.wear_unknown_amulet().condition(lambda: jf_config.WEAR_UNKNOWN_AMULETS).every(50),
                self.unpunish().every(20),
                        self.dive.wand_danger().condition(lambda: os.environ.get("JF_WAND_DANGER") == "1"),
                    ])
                )

            def go_to_strategy(y, x):
                return (
                    exploration_strategy(None)
                    .preempt(self.agent, [
                        self.agent.exploration.go_to_strategy(y, x).preempt(self.agent, [
                            self.agent.inventory.gather_items(),
                            self.identify_items_on_altar(),
                            self.dip_for_excalibur().condition(self._safe_to_dip),
                        ])
                        .condition(lambda: self._got_artifact or
                                           not any([alignment == self.agent.character.alignment
                                                    for _, alignment in self.agent.current_level().altars.items()]))
                    ])
                    .until(self.agent, lambda: (self.agent.blstats.y, self.agent.blstats.x) == (y, x))
                )

            def homebound(lv=level):
                """In transit to the grind level: don't explore every level passed to exhaustion (the tour's
                first preempt). UPWARD_RETURN: on the way home from a pick trip (eg-trip5a public seed 9 ended
                its trip on Mines 1 at XL 7 and explored that level for 3,500 turns instead of climbing to
                the Dlvl 1 grind). GRIND_LEVELS: moving up to the next grind level (eg-gl-a public seed 11
                spent 4,000 turns at XL 7 on Dlvl 3 before climbing to Dlvl 2), or out of the Mines a
                random unexplored '>' took us into (seed 3 died on Mines 1)."""
                _plan_hb = self._get_presoko_plan() if jf_config.PRESOKO_PLAN_MODE else None
                if self._mines_prog_active():
                    _mp_hb = self._get_mines_prog().homebound_override(lv)
                    if _mp_hb is not None:
                        return _mp_hb
                _xl7_hb = bool(
                    jf_config.P30_GRIND_XL7_EXIT_V1
                    or (_plan_hb is not None and _plan_hb.allows_xl7_exit())
                )
                _min_xl_hb = min(int(os.environ.get("JF_SOKO_MIN_XL", 0)), 7) if _xl7_hb else int(os.environ.get("JF_SOKO_MIN_XL", 0))
                if os.environ.get("JF_SOKO_FIND") == "1" and self.milestone == Milestone.FIND_SOKOBAN and (
                        self.agent.blstats.experience_level >= _min_xl_hb
                        or self._mines_prog_active()
                        or (_plan_hb is not None and _plan_hb.has_exited_grind())
                        or ((jf_config.PF_RESCUE_AND_TAINT_SHIELD_V1 or jf_config.PF_PURE_RESCUE_V1) and getattr(self.agent, 'prayer_failed', False))
                        or (jf_config.P35_WAVE_A_V1 and jf_config.PRE_SOKO_RESCUE_V2 and getattr(self.dive, '_grind_exited', False))
                        or (getattr(jf_config, 'P33_NHSIM_GRIND_READY_V1', False) and getattr(self.dive, '_nhsim_grind_ready', False))
                        or (jf_config.PRESOKO_MACRO_RL_V1 and getattr(getattr(self.agent, '_presoko_rl_ctrl', None), 'soko_advance_latched', False))
                        or ((jf_config.PRE_SOKO_UNBLOCK_V1 or jf_config.PRAYER_FAIL_UNBLOCK_V1) and (
                            getattr(self.agent, 'prayer_failed', False)
                            or getattr(self.dive, '_grind_exited', False)))):
                    # (ours) in transit to Sokoban: don't explore every level passed to exhaustion; explore only the
                    # entrance level (the Oracle's + 1) or, while the Oracle is unknown, the Oracle's range Dlvl 5-9
                    cur = self.agent.current_level()
                    if cur.dungeon_number == Level.GNOMISH_MINES:
                        return True
                    if self.oracle_level is not None:
                        if (jf_config.EXCAL_GUARANTEED_V3 and cur.key() == self.oracle_level
                                and self._needs_oracle_excalibur()):
                            return False
                        if jf_config.SOKO_DOORSTEP_EXCAL_V1 and self._doorstep_excal_active_now():
                            return False
                        return cur.key() != (Level.DUNGEONS_OF_DOOM, self.oracle_level[1] + 1)
                    if jf_config.SOKO_DOORSTEP_EXCAL_V1 and self._doorstep_excal_active_now():
                        return False
                    return not (5 <= cur.level_number <= 10)
                if self.milestone != Milestone.BE_ON_FIRST_LEVEL or self.agent.current_level().key() == lv:
                    return False
                if jf_config.UPWARD_RETURN and self._pick_trip_done:
                    return True
                cur = self.agent.current_level()
                return bool(jf_config.GRIND_LEVELS) and lv[0] == Level.DUNGEONS_OF_DOOM and \
                    (cur.dungeon_number == Level.GNOMISH_MINES or self.agent.blstats.depth > lv[1])
            self._run_tour_cycle((
                self.agent.exploration.go_to_level_strategy(*level, go_to_strategy, exploration_strategy(None))
                .before(exploration_strategy(None))#.before(self.agent.exploration.patrol())
                .preempt(self.agent, [
                    exploration_strategy(0).condition(lambda: not homebound()),
                    exploration_strategy(None).until(
                        self.agent, lambda: self.agent.blstats.hitpoints >= 0.8 * self.agent.blstats.max_hitpoints)
                ])
                .preempt(self.agent, [
                    self.agent.exploration.explore_stairs(go_to_strategy, all=True).condition(
                        lambda: explore_stairs_condition()
                        and not (jf_config.SOKO_DOORSTEP_EXCAL_V1 and self._doorstep_excal_active_now())),
                ])
                .until(self.agent, lambda: condition() or restart() or
                       getattr(self.agent, '_rust_exit_epoch', 0) != rust_exit_epoch)
            ), finished=lambda: condition() or restart() or
                getattr(self.agent, '_rust_exit_epoch', 0) != rust_exit_epoch)

    @Strategy.wrap
    def brain_strategy(self):
        """JF_BRAIN (2026-09-30, David): Gemini plans the next segment (brain.py); this carries the plan out."""
        from . import brain
        agent = self.agent
        bl = agent.blstats
        quiet = not any(max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 3 and
                        not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]
                        for m in agent.get_visible_monsters())
        why = brain.triggers(agent) if quiet else None
        if why is not None:
            yield True
            plan = brain.think(agent, why)
            if plan:
                for a in plan['items']:
                    verb, item = plan['menu'][a]
                    try:
                        agent.inventory.items.update(force=True)
                        if item is not None:
                            # the menu's item object goes stale once the inventory is re-read: find it by its letter
                            letter = a.split(' (')[0].split()[-1]
                            item = next((i for i in agent.inventory.items
                                         if agent.inventory.items.get_letter(i) == letter), None)
                            if item is None:
                                continue
                        brain.do_item(agent, verb, item)
                    except AgentPanic:
                        raise
                    except Exception as e:  # noqa: BLE001
                        agent.log(f'BRAIN item action failed: {type(e).__name__}: {str(e)[:100]}')
            return
        plan = getattr(agent, '_brain_plan', None)
        if plan and plan['goal'] != 'continue':
            yield True
            brain.execute_goal(agent)
            return
        yield False

    def _shared_navigation_owner(self):
        from .calm_navigation import CalmNavigation
        if '_calm_navigation' not in self.__dict__:
            self._calm_navigation = CalmNavigation(self)
        return self._calm_navigation

    def _shared_item_advisor(self):
        from .item_id_advisor import ItemIDAdvisor
        if '_item_id_advisor' not in self.__dict__:
            self._item_id_advisor = ItemIDAdvisor(self.agent)
        return self._item_id_advisor

    @Strategy.wrap
    def _shared_item_action(self, proposal, choice):
        advisor = self._shared_item_advisor()
        if advisor.prepare() != proposal:
            yield False
        yield True
        advisor.execute_shared_choice(proposal, choice,
                                      shared_snapshot=self._calm_policy.active_snapshot)

    @Strategy.wrap
    def _shared_item_expert(self, proposal):
        advisor = self._shared_item_advisor()
        if advisor.prepare() != proposal:
            yield False
        yield True
        failures = advisor._followup_failures
        result = advisor.consult_shared_expert(proposal)
        if result is not None:
            advisor.execute(result)
        elif advisor._followup_failures > failures:
            self._calm_policy.failed = True
            self.agent.log('CALM_POLICY failure inventory_expert_refused_no_retry')

    @Strategy.wrap
    def restore_known_preparation_equipment(self):
        if not jf_config.DECISION1_CALM_POLICY:
            yield False
        from .known_item_actions import restore
        strategy = restore(self).repeat()
        if not strategy.check_condition():
            yield False
        yield True
        strategy.run()

    def _calm_known_candidates(self, canonical_actions=()):
        from .known_item_actions import proposals, execute
        values = []
        for index, spec in enumerate(proposals(self)):
            if spec['kind'] in ('read', 'quaff') and any(
                    p.get('action') == spec['kind'] and p.get('letter') == spec['ref']
                    for p in canonical_actions):
                continue  # The canonical broker already supplies this exact action.
            values.append(('known_item_'+str(index), json.dumps(spec, sort_keys=True), execute(self, spec)))
        return values

    def _calm_policy_candidates(self, inventory_only=False):
        from .calm_policy import CandidateSet
        from .calm_trials import candidates as trial_candidates
        from .calm_equipment import candidates as equipment_candidates
        from .calm_food import candidates as food_candidates
        from .calm_food_acquisition import candidates as acquisition_candidates
        from .calm_wands import candidates as wand_candidates
        meals = food_candidates(self)
        if inventory_only:
            # Underfoot/carried use is inventory work; remote corpse travel
            # must never move the solver's stance on behalf of a model.
            meals = [c for c in meals if (json.loads(c[1]).get('kind') != 'corpse'
                     or (json.loads(c[1]).get('y'), json.loads(c[1]).get('x')) ==
                     (self.agent.blstats.y, self.agent.blstats.x))]
        values = ([] if inventory_only else acquisition_candidates(self)) + meals + equipment_candidates(self) + trial_candidates(self) + wand_candidates(self)
        if not inventory_only:
            from .calm_fountain import candidates as fountain_candidates
            values.extend(fountain_candidates(self))
        if jf_config.DECISION1_SHARED_ARMOR_EXPERT:
            from .calm_armor_expert import candidates as armor_expert_candidates
            values.extend(armor_expert_candidates(self))
        navigation = self._shared_navigation_owner()
        if jf_config.DECISION1_STRATEGIC_PROGRESSION and not inventory_only:
            from .calm_strategic_progression import candidates as strategic_candidates
            values.extend(strategic_candidates(self))
        if jf_config.DECISION1_CALM_NAVIGATION and not inventory_only:
            values.extend(navigation.candidates())
            if (jf_config.DECISION1_LOCAL_CONTINUATION and jf_config.DECISION1_SOKO_SEARCH_GOAL
                    and not jf_config.DECISION1_STRATEGIC_PROGRESSION):
                from .calm_milestones import candidates as milestone_candidates
                values.extend(milestone_candidates(self))
        navigation_context = None if inventory_only else navigation.context()
        def candidate_set(*args, **kwargs):
            value = CandidateSet(*args, **kwargs)
            value.inventory_only = inventory_only
            if (not inventory_only and jf_config.DECISION1_CALM_NAVIGATION
                    and jf_config.DECISION1_LOCAL_CONTINUATION):
                from .calm_progression import local_exploration
                value.continue_strategy = local_exploration(self)
                from .calm_milestones import seeking
                value.searching_sokoban = seeking(self) and not jf_config.DECISION1_STRATEGIC_PROGRESSION
                value.strategic_progression = jf_config.DECISION1_STRATEGIC_PROGRESSION
            return value
        advisor = self._shared_item_advisor()
        proposal = advisor.prepare()  # Respect actual timing/seen/cap/backoff; not shadow admission.
        if proposal is None:
            values.extend(self._calm_known_candidates())
            return candidate_set(values, public_navigation=navigation_context)
        packet = proposal['packet']
        if packet.get('environment', {}).get('inventory_planning', {}).get('plan') is not None:
            return candidate_set(values, public_navigation=navigation_context)  # Owned goals stay on the expert lifecycle.
        values.extend(self._calm_known_candidates(packet['legal_actions'].values()))
        from .decision1_context.action_or_expert_v1 import build_request
        body, mapping = build_request(packet)
        for option, choice in mapping.items():
            if choice is None:
                strategy = self._shared_item_expert(proposal)
            elif packet['legal_actions'][choice]['action'] == 'continue':
                continue  # One shared continue alternative, not two competing conservation actions.
            else:
                strategy = self._shared_item_action(proposal, choice)
            values.append(('item_'+option, body['questions']['action']['criteria'][option], strategy))
        context = (body['input'][0]['text'] + '\n' + body['questions']['action']['instructions'] +
                   '\nIn the shared menu, item_ prefixes these inventory option identifiers. Only offered shared criteria can be selected.')
        return candidate_set(values, context_text=context, public_navigation=navigation_context,
                            on_continue=lambda: advisor.shadow_continue(proposal))

    def _calm_policy_manages(self):
        if jf_config.DECISION1_STRATEGIC_PROGRESSION and not all((
                jf_config.DECISION1_CALM_POLICY, jf_config.DECISION1_CALM_NAVIGATION,
                jf_config.DECISION1_LOCAL_CONTINUATION)):
            raise ValueError('Strategic progression requires calm policy, navigation and local continuation')
        if not jf_config.DECISION1_CALM_POLICY:
            return False
        owner = self.__dict__.get('_calm_policy')
        if owner is not None and owner.failed:
            return owner.boundary_ready()  # Do not transfer failed provider work back to legacy.
        if self.inventory_followup_pending():
            return False
        advisor = self.__dict__.get('_item_id_advisor')
        if advisor is not None and advisor.planning_memory.plan is not None:
            return False  # Existing multi-stage intent cannot be cleared by a calm direct choice.
        from .calm_policy import CalmPolicy
        if '_calm_policy' not in self.__dict__:
            self._calm_policy = CalmPolicy(self)
        return self._calm_policy.ready()

    def _shared_provider_failed(self):
        owner = self.__dict__.get('_calm_policy')
        return bool(jf_config.DECISION1_CALM_POLICY and owner is not None and owner.failed)

    @Strategy.wrap
    def shared_calm_policy(self):
        if self.agent.current_level().dungeon_number == Level.SOKOBAN:
            yield False
            return  # Separate resumable inventory-only interruption owns this branch.
        if not self._calm_policy_manages():
            yield False
        from .calm_policy import CalmPolicy
        owner = self.__dict__.get('_calm_policy')
        if owner is None:
            owner = self._calm_policy = CalmPolicy(self)
        navigation = self._shared_navigation_owner()
        resume = navigation.resume()
        if jf_config.DECISION1_CALM_NAVIGATION and resume.check_condition():
            yield True
            resume.run()
            return
        advisor = self._shared_item_advisor()
        if advisor.observation_needed():
            yield True
            advisor.observe()  # Public observation is Python work, not a paid model choice.
            return
        if jf_config.DECISION1_MAIN_ARMOR_CHECKPOINT:
            from .calm_armor_expert import checkpoint
            review=checkpoint(self)
            if review.check_condition():
                yield True
                review.run()
                return
        prepared = owner.prepare(self._calm_policy_candidates())
        if prepared is None:
            if jf_config.DECISION1_STRATEGIC_PROGRESSION and owner.ready():
                yield True
                raise AgentPanic('No executable strategic operation; native recovery must change public state')
            yield False
        yield True
        owner.execute(prepared, self._calm_policy_candidates)

    @Strategy.wrap
    def assessed_inventory_work(self):
        from .situation import assess_and_record
        situation = assess_and_record(self.agent, 'global_inventory_work')
        supported = ('recover_owned_floor_items', 'collect_underfoot_food',
                     'eat_carried_food', 'restore_combat_equipment', 'prepare_known_ring',
                     'resume_blocked_task_preparation', 'resume_earth_repair')
        if situation['selected_objective'] not in supported:
            yield False
        selected = (situation['selected_objective'], situation['selected_binding'])
        yield True
        situation = assess_and_record(self.agent, 'revalidate_inventory_work')
        if selected != (situation['selected_objective'], situation['selected_binding']):
            return  # Return to arbitration rather than execute a stale or different plan.
        if situation['selected_objective'] == 'recover_owned_floor_items':
            self.agent.inventory.floor_recovery.strategy(
                job_id=situation['selected_binding']['job_id']).run()
        elif situation['selected_objective'] == 'collect_underfoot_food':
            self.agent.inventory.collect_calm_underfoot_food().run()
        elif situation['selected_objective'] == 'eat_carried_food':
            self.agent.eat_from_inventory().run()
        elif situation['selected_objective'] == 'restore_combat_equipment':
            self.agent.inventory.tool_equipment.strategy().run()
        elif situation['selected_objective'] == 'prepare_known_ring':
            self.wear_good_rings().run()
        elif situation['selected_objective'] == 'resume_earth_repair':
            self._soko_earth_work()
        elif situation['selected_objective'] == 'resume_blocked_task_preparation':
            self._resource_preparation.advance()

    @Strategy.wrap
    def sustenance_sequence(self):
        from .sustenance_plan import get
        strategy = get(self.agent).strategy()
        if not strategy.check_condition():yield False
        yield True
        strategy.run()

    def _neon_monitor(self):
        monitor = getattr(self, '_neon_fallback_monitor', None)
        if monitor is None:
            from .neon_fallback_monitor import NeonFallbackMonitor
            monitor = NeonFallbackMonitor(self.agent)
            self._neon_fallback_monitor = monitor
        return monitor

    @utils.debug_log('neon_fallback_combat')
    @Strategy.wrap
    def neon_fallback_combat_step(self):
        """Trigger #2 of NEON_FALLBACK_MONITOR_V1: difficult/lethal combat fallback to Neon."""
        if not jf_config.NEON_FALLBACK_MONITOR_V1:
            yield False
        monitor = self._neon_monitor()
        hold_spec = monitor.pending_hold_spec()
        if hold_spec is not None:
            yield True
            monitor.execute_combat(hold_spec)
            return
        hit = monitor.should_consult_combat()
        if hit is None:
            yield False
        mons, reason = hit
        spec = monitor.choose_combat(mons, reason)
        if spec is None:
            yield False
        yield True
        monitor.execute_combat(spec)

    @utils.debug_log('soko_zoo_commander')
    @Strategy.wrap
    def soko_zoo_commander_step(self):
        """Bounded-menu Zoo Tactical Commander / Deterministic Zoo Planner on solved 4:1."""
        if not (jf_config.GEMINI_NEON_ZOO_COMMANDER or jf_config.SOKO_ZOO_PLANNER_V2):
            yield False
        commander = getattr(self, '_soko_zoo_commander', None)
        if commander is None:
            from .soko_zoo_commander import SokoZooCommander
            commander = SokoZooCommander(self.agent)
            self._soko_zoo_commander = commander
        hold_spec = commander.pending_hold_spec()
        if hold_spec is not None:
            yield True
            commander.execute(hold_spec)
            return
        mons = commander.should_consult()
        if not mons:
            yield False
        spec = commander.choose(mons)
        if spec is None:
            # Pure non-interference: fight_choke or transient API error yields False
            # so fight2's active generator is never preempted or reset.
            yield False
        yield True
        commander.execute(spec)

    @Strategy.wrap
    def soko_enter_fresh_zoo_gate(self):
        if not jf_config.SOKO_FRESH_ZOO_ENTRY or self.milestone != Milestone.SOLVE_SOKOBAN:
            yield False
            return
        from .door_reach import freshly_opened_zoo_gate
        gate = freshly_opened_zoo_gate(self.agent)
        if gate is None:
            yield False
            return
        yield True
        self.agent.log(f'SOKO fresh zoo gate: stepping into {gate}')
        self.agent.move(*gate)

    def _soko_prize_priority_ready(self):
        # Admission reads cached public state only; never refresh terrain from
        # a Strategy condition. The ordinary solver handles unfinished holes.
        if not (jf_config.SOKO_PRIZE_OWNER and jf_config.SOKO_PRIZE_HANDOFF
                and jf_config.SOKO_DIAGONAL_DOORS and jf_config.SOKO_ZOO_READY
                and os.environ.get('JF_SOKO_BOTHACK') == '1'
                and self.milestone == Milestone.SOLVE_SOKOBAN):
            return False
        a = self.agent
        lv = a.current_level()
        obs = a.last_observation
        return (lv.key() == (Level.SOKOBAN, 1)
                and self.__dict__.get('_bh_tags', {}).get(lv.key()) in ('soko-4a', 'soko-4b')
                and not utils.any_in(lv.objects, G.TRAPS)
                and obs is not None and not any(obs['misc'])
                and not int(obs['blstats'][nh.NLE_BL_CONDITION])
                and getattr(a.env, 'native_interface_enabled', False)
                and a.env.native_request()['kind'] == 'command'
                and not self._soko_over_budget())

    @Strategy.wrap
    def soko_prize_priority(self):
        if not self._soko_prize_priority_ready():
            yield False
            return
        yield True
        before = self.agent.step_count
        level = self.agent.current_level()
        self._soko_learn_scare(level)
        if self._soko_prize_below(level):
            # Reuse the existing bound native pickup and failure bookkeeping.
            self.solve_sokoban_strategy().run()
        else:
            status = self._soko_prize_owner_step()
            if (self.agent.step_count == before
                    and status in ('deferred_route', 'visited_all')
                    and self._soko_prize_priority_ready()):
                # Keep legacy blocker/sleeper handling when bounded navigation
                # cannot issue an operation, not ahead of a viable prize route.
                if jf_config.SOKO_ZOO_STALL_HANDOFF:
                    self._soko_prize_owner_bypass = True
                    try:
                        self.solve_sokoban_strategy().run()
                    finally:
                        self._soko_prize_owner_bypass = False
                else:
                    self.solve_sokoban_strategy().run()
        # A blocked route is a wait, not permission for a competing exploration
        # goal to undo the previous step. Higher survival/combat callbacks still
        # preempt this ordinary SEARCH. No repeated zero-input strategy spin.
        if self.agent.step_count == before and self._soko_prize_priority_ready():
            self.agent.search()

    def global_strategy(self):
        from .combat.soko_lightning_retreat import retreat_from_lightning
        from .item_economy import (
            altar_buc_enabled as _econ_altar_en,
            current_mode as _econ_cur_mode,
            global_altar_hook_enabled as _econ_global_altar_en,
            global_read_scrolls_enabled as _econ_global_read_en,
            shop_buy_enabled as _econ_buy_en,
            use_fast_cadence as _econ_fast_cadence,
        )
        _econ_fast = _econ_fast_cadence()
        _econ_has_altar_mode = _econ_global_altar_en()
        _econ_altar_every = 50 if _econ_cur_mode() == 'v2' else 20

        base = (
            self.current_strategy().repeat()
            .preempt(self.agent, [self.food_excursion.strategy().condition(lambda: not self._strategic_progression_owns())])
            .preempt(self.agent, [
                self.dive.hunt_strategy().condition(lambda: not self._strategic_progression_owns()),
                self.dive.ditch_pet_strategy().repeat().condition(lambda: not self._strategic_progression_owns()),
                self.dive.trip_branch_strategy().condition(lambda: not self._strategic_progression_owns()),
            ])
        )
        # A selected local route replaces competing exploration objectives,
        # while the survival/combat layers below still preempt it normally.
        # Default remains unchanged. See Strategy.preempt in strategy.py.
        route_observer = getattr(self.agent, '_local_route_observer', None)
        if route_observer is not None:
            base = base.preempt(self.agent, [Strategy(route_observer)])
        base = base.preempt(self.agent, [
            self.solve_sokoban_strategy()
            .condition(lambda: self.milestone == Milestone.SOLVE_SOKOBAN and
                               self.agent.current_level().dungeon_number == Level.SOKOBAN and
                               not self._soko_over_budget())
        ])
        if jf_config.SOKO_PRIZE_OWNER:
            base = base.preempt(self.agent, [self.soko_prize_priority()],
                                continue_after_preemption=False)
        strategy = (
            base
            # (2026-09-30, David: 'there's usually food in Sokoban') sokoban.des places 4 random food items (plus a ring
            # and a wand) on every level, ~16 per game; item gathering only ran inside the tour's exploration, never
            # while the solver drove, and the bot entered/left Sokoban starving past them. Gather when it is quiet.
            .preempt(self.agent, [
                self.soko_food()
                .condition(lambda: jf_config.SOKO_GATHER and
                                   self.agent.current_level().dungeon_number == Level.SOKOBAN and
                                   not self.agent.hostile_near(5))
                .every(5)
            ])
            # (ours) route hooks at the top of the chain: checked whatever the tour is doing (travel included)
            .preempt(self.agent, [self.soko_rocks().every(2)])
            .preempt(self.agent, [
                *([self.go_to_sokoban().condition(lambda: self.agent._env_soko_nav
                                                  and not self._strategic_progression_owns())] if self.agent._env_soko_nav else []),
                *([self.climb_out_of_mines().condition(lambda: self.agent._env_soko_find
                                                       and not self._strategic_progression_owns())] if self.agent._env_soko_find else []),
                *([self.peaceful_mines_fast_nav().condition(
                    lambda: (jf_config.PRESOKO_MACRO_RL_V1 or bool(jf_config.PRESOKO_PLAN_MODE))
                    and not self._strategic_progression_owns()
                )] if (jf_config.PRESOKO_MACRO_RL_V1 or bool(jf_config.PRESOKO_PLAN_MODE)) else []),
                self.wear_soko_prize().condition(lambda: os.environ.get("JF_SOKO_ROUTE") == "1").every(10),
            ])
            .preempt(self.agent, (
                [self.brain_strategy().condition(lambda: self.agent._env_brain)] if self.agent._env_brain else []
            ))
            .preempt(self.agent, [
                self.offer_corpses().preempt(self.agent, [
                    self.agent.eat_corpses_from_ground().condition(lambda: self.agent.corpse_appetite()),
                ]),
            ])
            .preempt(self.agent, [
                self.wait_out_unexpected_state_strategy(),
            ])
            .preempt(self.agent, [
                self.agent.cure_disease().every(5),
            ])
            .preempt(self.agent, [
                self.agent.eat_corpses_from_ground(only_below_me=True).condition(lambda: self.agent.corpse_appetite()),
                # CLAIM_CORPSES: a fresh kill a few steps away is ours before the pet gets it (the pet ate as many
                # jackal corpses as we did in the base grinds; 63% of its meals of our kills came 2+ turns after
                # the kill, while we walked elsewhere)
                self.agent.eat_corpses_from_ground(only_below_me=False, max_dist=jf_config.CLAIM_DIST,
                                                   max_age=jf_config.CLAIM_MAX_AGE)
                .condition(lambda: jf_config.CLAIM_CORPSES and not self.dive.diving and
                           self.agent.corpse_appetite()),
                self.agent.eat_corpses_from_ground(only_below_me=False, max_dist=8, only_ids=self.agent.power_corpse_ids)
                .condition(lambda: jf_config.POWER_CORPSES and bool(self.agent.power_corpse_ids())).every(3),
                self.agent.eat_corpses_from_ground(only_below_me=False, max_dist=1, only_ids=self.agent.zero_risk_intrinsic_corpse_ids)
                .condition(lambda: jf_config.ZERO_RISK_INTRINSICS_V1 and bool(self.agent.zero_risk_intrinsic_corpse_ids())).every(3),
                self.agent.eat_corpses_from_ground(only_below_me=not jf_config.EAT_NEARBY_CORPSES).every(5)
                .condition(lambda: self.agent.corpse_appetite()),
                # after a failed prayer corpses are the only food left: walk to the ones nearby
                self.agent.eat_corpses_from_ground(only_below_me=False).every(3)
                .condition(lambda: self.agent.prayer_failed and self.agent.blstats.hunger_state >= Hunger.HUNGRY),
                # DIVE_EAT: a hungry dive walks to fresh edible corpses close by (6 of 33 tool dives that died
                # above Dlvl 25 in base/base2 died Weak or Fainting, between hunger prayers)
                self.agent.eat_corpses_from_ground(only_below_me=False).every(3)
                .condition(lambda: jf_config.DIVE_EAT and self.dive.diving and not self.agent.prayer_failed and
                           self.agent.blstats.hunger_state >= Hunger.HUNGRY and
                           self.dive.edible_corpse_within(jf_config.DIVE_EAT_RADIUS)),
                self.shared_calm_policy(),
                self.agent.eat_staple_from_ground().condition(lambda: not self._calm_policy_manages()),
                self.agent.eat_from_inventory().condition(lambda: not self._calm_policy_manages()).every(5),
                self.sink_ring_test().condition(lambda: jf_config.SINK_RING_ID).every(25),
                self.regen_ring_manage().condition(lambda: jf_config.REGEN_RING),
                self.local_items_step().condition(lambda: bool(jf_config.LOCAL_ITEM_MODEL)).every(10),
                self.item_id_advisor_step().condition(lambda: not self._shared_provider_failed() and not self._calm_policy_manages() and (jf_config.GEMINI_ITEM_ID or jf_config.ITEM_ID_OBSERVE)).every(1 if jf_config.ITEM_ID_ASSET_IDENTIFY is True else 10,
                    unless=self.inventory_followup_pending),
                self.haiku_items_step().condition(lambda: jf_config.HAIKU_ITEMS).every(10),
                self.calm_items().condition(lambda: not jf_config.DECISION1_CALM_POLICY).every(10),
                self.pet_buc_test().condition(lambda: jf_config.PET_BUC_TEST).every(20),
                # (2026-10-09) READ_EVERYWHERE: scroll reading lived only in exploration/tour, never the dive -- disc96
                # ground truth: unread identify in 35/132 games, enchant armor 26, remove curse 26 at the end
                self.read_unknown_scrolls().condition(lambda: jf_config.READ_EVERYWHERE and jf_config.READ_SCROLLS and (
                    self.dive.diving or _econ_global_read_en(self.agent)
                )).every(25 if _econ_fast else 50),
                *([self.identify_items_on_altar().condition(
                    lambda: _econ_altar_en(self.agent) and bool(self.agent.current_level().altars) and not self.agent.hostile_near()
                ).every(_econ_altar_every)] if _econ_has_altar_mode else []),
                self._get_mines_prog().manage_lamp().condition(lambda: self._get_mines_prog().lamp_active_now()).every(3),
                self._get_mines_prog().use_magic_lamp_and_holy_water().condition(lambda: self._get_mines_prog().magic_lamp_active_now()).every(5),
                self.agent.inventory.buy_food().condition(lambda: not self._calm_policy_manages()).every(3),
                self.agent.inventory.buy_shop_gear().condition(lambda: jf_config.SHOP_GEAR_BUY_V1 or jf_config.SHOP_GEAR_BUY_V2 or self._mines_prog_active() or _econ_buy_en(self.agent)).every(3),
                # power (SELL_PRICE_ID): offer unknown potions/rings/boots to a shopkeeper for their price group
                self.agent.inventory.inspect_shop_prices().condition(lambda: jf_config.SHOP_REMOTE_PRICE_ID).every(1 if _econ_fast else 3),
                self.agent.inventory.buy_identify().condition(lambda: jf_config.SHOP_BUY_IDENTIFY).every(3),
                self.agent.inventory.sell_price_identify().every(3),
            ], continue_after_preemption=not (jf_config.DECISION1_CALM_POLICY and
                                              jf_config.DECISION1_CALM_NAVIGATION))
            .preempt(self.agent, [
                # boxed in by diagonal squeezes while carrying > 600 (jf_config.UNSQUEEZE)
                self.agent.unsqueeze(),
                self.agent.unbox_boulders(),
                self.agent.recover_rust_exit(),
                self.agent.soko_exit_break(),
                self.agent.gas_escape(),
                self.agent.unstick_blindfold(),
            ])
            .preempt(self.agent, [
                self.follow_guard(),
            ])
            .preempt(self.agent, [
                # held by a bear trap: diagonal attempts free us 5x faster (jf_config.BEARTRAP_ESCAPE)
                self.agent.escape_bear_trap(),
            ])
            .preempt(self.agent, [
                self.agent.fight2(),
            ])
            .preempt(self.agent, [self.soko_zoo_commander_step().condition(lambda: jf_config.GEMINI_NEON_ZOO_COMMANDER or jf_config.SOKO_ZOO_PLANNER_V2)] if (jf_config.GEMINI_NEON_ZOO_COMMANDER or jf_config.SOKO_ZOO_PLANNER_V2) else [])
            .preempt(self.agent, [self.neon_fallback_combat_step().condition(lambda: jf_config.NEON_FALLBACK_MONITOR_V1)] if jf_config.NEON_FALLBACK_MONITOR_V1 else [])
            .preempt(self.agent, [self.soko_enter_fresh_zoo_gate()])
            .preempt(self.agent, [self.soko_zoo_lcorner().condition(lambda: jf_config.SOKO_ZOO_LCORNER_V1)] if jf_config.SOKO_ZOO_LCORNER_V1 else [])
            .preempt(self.agent, [self.finish_sokoban_overshot_stair()])
            .preempt(self.agent, [
                # Public admission allows only passive eyes; outer emergency,
                # food, prayer and equipment recoveries retain their priorities.
                self.local_boundary_step().condition(lambda: bool(jf_config.LOCAL_BOUNDARY_MODEL)),
            ] if jf_config.LOCAL_BOUNDARY_MODEL else [])
            # (2026-09-30) hunger loop q12poison s10290: 415 turns 'fighting' floating eyes / a blue jelly / a green mold
            # that never came near while Weak -> Fainting with 3 food rations in the pack (eating ranks below the
            # fight), killed fainted. Weak or worse and nothing mobile and hostile adjacent: eat what we carry first
            .preempt(self.agent, [
                # (2026-10-09) REWEAR: armour in the pack goes back on outranking the fight while no mobile hostile is within
                # 2. disc36: 5 of 6 AC-10 deaths carried unworn armour (an incubus' 'Take off your ...' on Sokoban's top
                # level, mhitu.c mayberem); wear_best_stuff only ran inside exploration's gather_items, never in the
                # solver or a fight.
                self.agent.inventory.recover_food_shop_obligations(),
                self.recover_ring_trial(),
                self.recover_amulet_trial(),
                self.restore_known_preparation_equipment(),
                self.assessed_inventory_work(),
                self.excal_seek().every(15 if (jf_config.MINETOWN_EARLY_PROG_V1 and jf_config.MINES_ROUTE_MODE != 'main_plus_rescue') else 50),
                self.doorstep_excal_seek().every(2),
                self.excal_seek().condition(
                    lambda: jf_config.EXCAL_GUARANTEED_V3 and self.oracle_level is not None
                    and self.agent.current_level().key() in (
                        self.oracle_level, (Level.DUNGEONS_OF_DOOM, self.oracle_level[1] + 1))
                    and self._needs_oracle_excalibur()).every(3),
                self.agent.buy_protection(),
                self.agent.inventory.wear_best_stuff().condition(
                    lambda: jf_config.REWEAR and not getattr(self.agent, '_haiku_item_transaction', False) and
                    not self.agent.character.prop.polymorph and
                    not self.agent._mobile_hostile_adjacent(radius=2)).every(5),
                self.agent.inventory.wear_best_stuff().condition(
                    lambda: jf_config.SHOP_SAFE_LYCAN_V1 and jf_config.REWEAR and
                    not getattr(self.agent, '_haiku_item_transaction', False) and
                    not self.agent.character.prop.polymorph and
                    int(self.agent.blstats.armor_class) >= 8 and
                    not self.agent._mobile_hostile_adjacent(radius=1)),
                # (2026-10-09) STALL_EAT: fresh floor corpses within STALL_EAT_DIST outrank the fight too while no mobile
                # hostile is within 3. disc30: 13/44 deaths were Weak/Fainting; dev180 s10375 sat 24-81-turn fight2 stalls
                # beside an acid blob / red mold it won't touch while lichen and newt corpses rotted 1-5 squares away
                # (EV CORPSE expired ... nearby_eat_calls=0): fight2 preempts every eat_corpses_from_ground below it.
                self.agent.eat_corpses_from_ground(only_below_me=False, max_dist=jf_config.STALL_EAT_DIST)
                .condition(lambda: jf_config.STALL_EAT and self.agent.corpse_appetite() and
                           not self.agent._mobile_hostile_adjacent(radius=3)),
            ])
            # the Valley of the Dead only (GEHENNOM_DIVE): walk past the graveyards' sleeping undead
            .preempt(self.agent, [
                self.dive.valley_sneak(),
            ])
            # an Overloaded were form can neither fight nor eat: drop its load first (LYCAN_FIXES)
            .preempt(self.agent, [
                self.agent.were_unload().condition(lambda: jf_config.LYCAN_FIXES),
                self.agent.unload_to_eat(),
                self.agent.were_refetch().condition(lambda: jf_config.LYCAN_FIXES),
                # a hold that is over must not leave us standing on its Elbereth (see wipe_hold_elbereth)
                self.dive.wipe_hold_elbereth().condition(lambda: jf_config.HOLD_LOOP),
            ])
            .preempt(self.agent, [
                self.dive.faint_shelter(),
                self.dive.faint_guard().condition(lambda: jf_config.FAINT_GUARD),
            ])
            .preempt(self.agent, [
                self.dive.leave_minetown_hallucinating(),
            ])
            .preempt(self.agent, [
                self.dive.water_demon_vigil(),
            ])
            .preempt(self.agent, [
                self.dive.scout_arrival(),
            ])
            .preempt(self.agent, [
                *([self.dive.gemini_danger().condition(lambda: self.agent._env_gemini_danger)] if self.agent._env_gemini_danger else []),
                *([self.dive.tactics().condition(lambda: self.agent._env_tactics)] if self.agent._env_tactics else []),
            ])
            .preempt(self.agent, (
                [self.dive.gemini_items().condition(lambda: self.agent._env_gemini_items)] if self.agent._env_gemini_items else []
            ))
            .preempt(self.agent, [
                self.dive.wand_danger().condition(lambda: os.environ.get("JF_WAND_DANGER") == "1"),
            ])
            # a digger with room to dig finishes the hole instead of walking to a fight
            .preempt(self.agent, [
                self.dive.dig_first(),
            ])
            #Pkg33 First-Look Turn Supervisor: evaluates board before fight2/explore/bothack while letting
            # specialized escape/healing/retreat valves below outrank it cleanly.
            .preempt(self.agent, (
                [self._build_nhsim_supervisor()] if jf_config.P33_NHSIM_SUPERVISOR_V1
                else ([self._build_nhsim_lycan_cure()] if jf_config.P33_NHSIM_MACRO_SUPERVISOR_V1 else [])
            ))
            # astra's survival layer, only once diving (the tour keeps the elite's proven behaviour)
            .preempt(self.agent, [
                self.dive.soko_pre_elbereth(),
                self.dive.outlook_heal(),
                self.dive.elbereth_rest().condition(lambda: self.dive.diving or jf_config.SURVIVAL_IN_TOUR),
            ])
            .preempt(self.agent, [
                self.dive.retreat_upstairs().condition(lambda: self.dive.diving or jf_config.SURVIVAL_IN_TOUR),
                self.soko_top_retreat(),
                self.soko_blind_wait(),
                # the Valley of the Dead only (GEHENNOM_DIVE): up its '<' to heal on the castle level
                self.dive.valley_retreat(),
            ])
            # Gehennom only (GEHENNOM_DIVE): a wand of digging down away from a monster we can't outfight
            .preempt(self.agent, [
                self.dive.gehennom_escape(),
            ])
            # Gehennom only (GEHENNOM_SCARE): drop a scroll of scare monster and hold on it (dig from it / rest on
            # it) -- above the Valley retreat: no castle round trip while a scroll lasts
            .preempt(self.agent, [
                self.dive.gehennom_scare(),
            ])
            # power (CASTLE_POLY): depth 25+ on the main line, losing a fight -> a wand of polymorph at ourselves
            .preempt(self.agent, [
                castle_power.deep_poly_escape_strategy(self.dive),
            ])
            # crossing the castle moat (castle_logic.py): above the survival layer and the fight, which
            # would drag a levitating hero back to land or up the stairs
            .preempt(self.agent, [
                self.dive.castle.crossing_strategy(),
            ])
            .preempt(self.agent, [self.agent.inventory.meal_equipment.strategy().repeat()])
            .preempt(self.agent, [retreat_from_lightning(self.agent).condition(lambda: jf_config.SOKO_LIGHTNING_RETREAT or jf_config.SOKO_LIGHTNING_RETREAT_V2 or jf_config.SOKO_RAY_RETREAT_V3 or getattr(jf_config, 'PRE_SOKO_RAY_RETREAT_V1', False))])
            .preempt(self.agent, [
                self.agent.engulfed_fight(),
            ])
            .preempt(self.agent, [
                self.agent.critical_healing(),
                self.agent.blind_combat_escape(),
                self.agent.unihorn(),
                self.agent.emergency_strategy(),
                # At critical HP the existing healing/deadly-status response
                # must precede another unseen-threat engraving (seed34128).
                self.agent.unseen_threat(),
                self.sustenance_sequence().condition(lambda: jf_config.SUSTENANCE_PLAN),
                self.agent.naked_combat_recovery(),
                *self._presoko_combat_rl_strategies(),
                self.agent.fight_or_flight(),
                self.conflict_ring_off(),
                self.combat_items(),
                # (moved here 2026-09-29: in the lower list fight2 outranked it and it never ran -- disc9 s10093)
                self.agent.feye_blocker(),
            ])
        )
        if jf_config.SOKO41_RL_COMBAT_V1:
            _rl_ctrl = self._get_soko41_rl_controller()
            _rl_active = lambda c=_rl_ctrl: c.should_control(self.agent)
            strategy = (
                strategy
                .preempt(self.agent, [_rl_ctrl.strategy().repeat()])
                .preempt(self.agent, [
                    self.agent.engulfed_fight().condition(_rl_active),
                    self.agent.escape_bear_trap().condition(_rl_active),
                    self.agent.blind_combat_escape().condition(_rl_active),
                    self.agent.unihorn().condition(_rl_active),
                    self.agent.emergency_strategy().condition(_rl_active),
                    self.agent.naked_combat_recovery().condition(_rl_active),
                    self.sustenance_sequence().condition(
                        lambda: _rl_active()
                        and jf_config.SUSTENANCE_PLAN
                        and int(self.agent.blstats.hunger_state) >= Hunger.FAINTING
                    ),
                ])
            )
        # Optional local data-collector composition. Default path is unchanged;
        # callback conditions must not issue parent keys (Strategy contract).
        # A completed bounded prize operation restarts the full arbitration
        # chain rather than resuming base exploration. Agent.main expects the
        # global strategy to keep running; preserve that lifecycle explicitly.
        if jf_config.SOKO_PRIZE_OWNER or (jf_config.DECISION1_CALM_POLICY and
                                         jf_config.DECISION1_CALM_NAVIGATION):
            strategy = strategy.repeat()
        observer = getattr(self.agent, '_local_branch_observer', None)
        return strategy.preempt(self.agent, [Strategy(observer)]) if observer is not None else strategy

    def _build_nhsim_supervisor(self):
        from .combat.nhsim.supervisor import nhsim_first_look_strategy
        return nhsim_first_look_strategy(self.agent)

    def _build_nhsim_lycan_cure(self):
        from .combat.nhsim.macro_supervisor import nhsim_lycan_cure_strategy
        return nhsim_lycan_cure_strategy(self.agent)

    def _presoko_combat_rl_strategies(self):
        if not jf_config.PRESOKO_COMBAT_RL_V1:
            return []
        from .presoko_combat_rl.controller import get_presoko_combat_rl_controller
        ctrl = get_presoko_combat_rl_controller(self.agent)
        return [ctrl.strategy()] if ctrl is not None else []

    def _get_soko41_rl_controller(self):
        ctrl = getattr(self.agent, '_soko41_rl_controller', None)
        if ctrl is None:
            from .soko_rl.controller import Soko41RLController
            ctrl = Soko41RLController(self.agent)
            self.agent._soko41_rl_controller = ctrl
        return ctrl
