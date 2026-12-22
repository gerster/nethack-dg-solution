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
from . import castle_power
from .character import Character
from .dive_logic import DiveLogic
from .exceptions import AgentChangeStrategy, AgentFinished, AgentPanic
from .glyph import Hunger, G, MON, SS
from .item import Item, flatten_items
from .item.enchantment import armor_enchantment_targets
from .item.hunger import STAPLES as _HUNGER_STAPLES
from .item.item_priority_base import ItemPriorityBase
from . import item_values as _item_values
from .level import Level
from .milestone import Milestone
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
        here_shop = bool(ag.current_level().shop[bl.y, bl.x])
        sk = getattr(ch, 'skill_levels', None)
        sk_b = sk.tobytes() if hasattr(sk, 'tobytes') else (tuple(sk) if sk is not None else None)
        pet_ok = getattr(ag, '_pet_ok', None)
        buc_r = getattr(ag, '_item_buc_receipts', None)
        ep_intr = None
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
            False,
            True,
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
            if to_bag and item.is_unambiguous() and item.objs[0].name in _ready and item.category in (nh.WAND_CLASS, nh.POTION_CLASS, nh.SCROLL_CLASS):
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
        boh_on = not getattr(self.agent, '_boh_cursed', False)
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
            here_shop = self.agent.current_level().shop[self.agent.blstats.y, self.agent.blstats.x]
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
            if not allow_unknown_status and dive_ is not None and dive_.keep_digging_tool():
                tool = dive_.best_digging_tool(forced_items + items)
                if tool is not None:
                    add_item(tool)

            no_shield = dive_ is not None and dive_.mattock_digger()
            for item in self.agent.inventory.get_best_armorset(items=forced_items + items,
                                                               allow_unknown_status=allow_unknown_status):
                if item is not None and not (no_shield and getattr(item.objs[0], 'sub', None) == O.ARM_SHIELD):
                    add_item(item)

        # the dive digs down with a pick-axe: keep one (the tour drops them for lighter loot)
        dive = getattr(self.agent.global_logic, 'dive', None)
        if dive is not None and dive.keep_digging_tool():
            tool = dive.best_digging_tool(forced_items + items)
            if tool is not None:
                add_item(tool)

        # power: boots that may be levitation or water walking boots, for the Castle's moat (never worn before)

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

        if ((self.agent.global_logic._mines_prog_active())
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

        # (2026-10-09, docs/item_goals.md #1) GOAL_KEEP: goal items ahead of daggers and food -- disc102/103 lost a
        # carried unicorn horn in 37 of 72 runs, a wand of digging in 30 of 85 (no drop logged, pack full of daggers)
        keep = [(_item_values.value(i), i) for i in items]
        deferred_gear = []
        armor_seen = {i.object.name for i, n in ret_inv.items() if n and i.is_armor() and i.is_unambiguous()}
        horns_kept = sum(n for i, n in ret_inv.items() if i.is_unambiguous() and i.object.name == 'unicorn horn')
        def goal_key(t):
            v, item = t
            horn_rank = (0)
            return (-v, item.unit_weight(with_content=False), horn_rank)
        for v, item in sorted((t for t in keep if t[0] >= 6), key=goal_key):
            if item.is_corpse() and v < 8:
                continue      # corpses rot; only the lizard is kept here (lichens go with the food reserve)
            add_item(item)
            if item.is_armor() and item.is_unambiguous() and ret_inv.get(item, 0):
                armor_seen.add(item.object.name)
        thrown_left = jf_config.GOAL_DAGGER_CAP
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

        for item in sorted(filter(lambda i: i.is_food() and not i.is_corpse(), items),
                           key=lambda x: -x.nutrition_per_weight() - 1000 * (x.objs[0].name == 'sprig of wolfsbane')):
            add_item(item)

        # Lichen corpses never rot (NetHack 3.6.7 src/eat.c:52-53).
        # Use the normal food weight/slot budget, not LICHEN_RESERVE as a collection cap.
        for item in items:
            if item.is_corpse() and item.monster_id == _LICHEN_MON_ID:
                add_item(item)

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
                    if not item.is_container():  # remove condition to pick up bags
                        add_item(item, to_bag=to_bag)

        for item in sorted_by_weight:
            if item.category in _SPLIT_CATS_2 and not isinstance(item.objs[0], O.Container) and not item.is_corpse():
                if item.status == Item.UNKNOWN:
                    if item.is_unambiguous() and item.object.name == 'rock':
                        continue  # The bounded reserve below owns even unknown-BUC plain rocks.
                    to_bag = _CANCELLATION_WAND_OBJ not in item.objs and \
                             not item.is_offensive_usable_wand()
                    to_bag = to_bag and boh_ok(item)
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
        if self.agent.blstats.dungeon_number == Level.SOKOBAN and self.agent.global_logic.milestone <= Milestone.SOLVE_SOKOBAN:
            rocks = [i for i in items if i.is_unambiguous() and i.object.name == 'rock' and
                     i.shop_status == Item.NOT_SHOP]
            held = sum(n for i, n in ret_inv.items() if i.is_thrown_projectile() or
                       (i.is_unambiguous() and i.object.name == 'rock'))
            target_total = 12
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


from .sokoban import SokobanNavMixin, SokobanSolverMixin, SokobanRescueMixin


class GlobalLogic(SokobanNavMixin, SokobanSolverMixin, SokobanRescueMixin):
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
        self._ring_rejected = set()   # per game (the class-level set leaked rejections between games in a worker)

    def _get_mines_prog(self):
        ctrl = self.__dict__.get('_mines_prog_ctrl')
        if ctrl is None:
            from .mines_progression import MinesProgressionController
            ctrl = MinesProgressionController(self)
            self._mines_prog_ctrl = ctrl
        return ctrl

    def _mines_prog_active(self) -> bool:
        return bool(self._get_mines_prog().is_mines_trip_active())


    def update(self):
        self.dive.update()
        self._soko_return_check()

        if not self.agent.character.prop.hallu:
            # (ours) JF_SOKO_FIND: the Oracle's level also announces itself by sound (sounds.c dosounds, oracle
            # branch) or by its centre's fountains, long before the Oracle herself is in view
            lv = self.agent.current_level()
            if self.oracle_level is None and \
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
                else:
                    self.minetown_level = self.agent.current_level().key()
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


    @Strategy.wrap
    def wait_out_unexpected_state_strategy(self):
        yielded = False
        # CASTLE_POLY: on the castle a polymorph is the way over the moat (castle_power): keep acting in the form
        castle_poly = lambda: self.dive.castle.active()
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
            if getattr(self.agent.env, 'native_interface_enabled', False):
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
                self.agent.inventory.drop(items_to_drop, recovery_kind='altar')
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
            self.agent.inventory.drop(items_to_drop, recovery_kind='altar')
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
        return self.agent.blstats.time < getattr(self, '_elb_test_fail_until', -1)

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
        if ring.status != Item.CURSED:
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
        if agent.character.prop.polymorph or bl.time == getattr(self, '_iu_turn', -1):
            yield False
        adj = [m for m in agent.get_visible_monsters() if utils.adjacent((m[1], m[2]), (bl.y, bl.x)) and
               not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
        if not adj:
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
        try:
            outlook = agent.fight_outlook()
        except Exception:  # noqa: BLE001
            outlook = None
        if outlook is not None and outlook < 0.25:
            losing = True
        # 0) (2026-10-10, David: 'are you using items intelligently?') ESCAPE FIRST in a lost fight: disc122 deaths still
        # held a known wand of digging in 79 games and a teleport scroll in 45, while a 6d4 healing potion barely dented a
        # leocrotta's damage. Lost fight -> dig down / teleport if this level allows it, before potions or wands.
        if losing and agent._instant_escape_ok():
            lvl_ = agent.current_level()
            if not (lvl_.shop[bl.y, bl.x] or lvl_.shop_interior[bl.y, bl.x]):
                dig = next((w for w in self._known(nh.WAND_CLASS, ('digging',), wand=True, top=True)), None) \
                    if agent._dig_down_possible() else None
                tele_ok = agent._teleport_possible()
                tscroll = next(iter(self._known(nh.SCROLL_CLASS, ('teleportation',), top=True)), None) if tele_ok else None
                twand = next(iter(self._known(nh.WAND_CLASS, ('teleportation',), wand=True, top=True)), None) \
                    if tele_ok else None
                if dig is not None:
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
        if not pots and frac >= 0.20:
            pots = sorted(self._known(nh.POTION_CLASS, ('full healing', 'extra healing', 'healing'), top=False),
                          key=lambda i: ('full healing', 'extra healing', 'healing').index(i.object.name))
        heal_amt = {'full healing': 400, 'extra healing': 26, 'healing': 15}
        if pots:
            # a plain healing potion (~15 HP) is worth a turn only when it changes the outcome
            pots = [p for p in pots if frac < 0.25 or heal_amt[p.object.name] >= 0.3 * bl.max_hitpoints] or \
                ([pots[0]] if frac < 0.15 else [])
        heal_frac_thr = 0.42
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
            if on_elb:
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
        dangerous = ((outlook is not None and outlook < 0.5) or
                                               getattr(threat[3], 'mlevel', 0) >= bl.experience_level)
        # (2026-10-10) WAND_HP_TRIGGER: also below half HP when the threat could kill us within ~3 turns -- disc137: 106
        # non-faint deaths held 53 known wands of striking, 33 magic missile, 14 fire, 10 sleep (the 'losing' outlook
        # comes too late in burst deaths)
        hp_trigger = frac < 0.5 and 3 * tdpt >= bl.hitpoints
        if not ((losing or dangerous or hp_trigger)):
            yield False
        # speed potion in a dangerous fight (not already fast)
        if not getattr(agent, '_fast_intrinsic', False):
            sp = self._known(nh.POTION_CLASS, ('speed',), top=True)
            if sp:
                yield True
                self._iu_turn = bl.time
                agent.log(f'ITEMUSE speed potion in a fight vs {threat[3].mname}')
                agent.inventory.quaff(agent.inventory.move_to_inventory(sp[0]))
                return
        dy, dx = threat[1] - bl.y, threat[2] - bl.x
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
                if wn in ('death', 'sleep'):
                    if not agent.wand_ray_self_safe(w, wn, dy, dx, vis):
                        continue
                elif not (self._ray_safe(dy, dx) or agent.wand_ray_self_safe(w, wn, dy, dx, vis)):
                    continue
                cands.append((pref.index(wn), w))
            elif w.objs and {o.name for o in w.objs} <= {'death', 'sleep'}:
                if not (wand_affects_species('death', threat[3]) or wand_affects_species('sleep', threat[3])):
                    continue
                if not agent.wand_ray_self_safe(w, 'death', dy, dx, vis):
                    continue
                cands.append((pref.index('sleep'), w))
        cands.sort(key=lambda pair: pair[0])
        wands = [w for _, w in cands]
        if wands:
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
            tdpt > 0 and bl.hitpoints < 0.55 * bl.max_hitpoints and bl.hitpoints / tdpt < 3.0
        )
        if preserve_critical_elbereth(agent, losing=losing or high_dpt_risk):
            if getattr(self, '_iu_elbereth_notice', None)!=bl.time:
                self._iu_elbereth_notice=bl.time
                agent.log('ITEMUSE deferred offensive wand: intact Elbereth during critical or losing fight')
            yield False
            return
        if losing or high_dpt_risk or bl.hitpoints < 0.40 * bl.max_hitpoints:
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
        if agent.character.prop.polymorph or agent.character.prop.blind or agent.get_visible_monsters() or bl.hitpoints < 0.5 * bl.max_hitpoints or in_soko and not _econ_soko_calm:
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
        if act is None:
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
        if act is None:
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
            if kind == 'read_soko_safe':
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
                                                          (i.category == nh.ARMOR_CLASS and not i.is_unambiguous())) and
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
        if worn_am is not None and worn_am.status != Item.CURSED and getattr(agent, '_fell_asleep_t', -1) > getattr(self, '_amulet_on_t', 10 ** 9) and not agent.get_visible_monsters() and not self._ring_access_blocked(worn_am):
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
          'shock resistance', 'searching'))   # searching: ~half our turns are search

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

    def _accessory_redundancy_refusal(self, item):
        """Reject a pure passive duplicate using public, still-active sources only."""
        if not item.is_unambiguous():
            return None
        power = getattr(item.object, 'power', 0)
        # youprop.h:25-66: resistances are ORs, not additive tiers. Exclude FAST,
        # TELEPAT and PROTECTION: speed tiers, extrinsic ESP and AC can add value.
        passive = {getattr(O, name) for name in (
            'FIRE_RES', 'COLD_RES', 'SLEEP_RES', 'DISINT_RES', 'SHOCK_RES',
            'POISON_RES', 'ACID_RES', 'STONE_RES', 'ANTIMAGIC', 'REFLECTING',
            'FREE_ACTION', 'SLOW_DIGESTION', 'STEALTH', 'SEE_INVIS')}
        if power not in passive:
            return None
        intrinsic_names = {O.FIRE_RES: 'fire resistance', O.COLD_RES: 'cold resistance',
                           O.SLEEP_RES: 'sleep resistance', O.DISINT_RES: 'disintegration resistance',
                           O.SHOCK_RES: 'shock resistance', O.POISON_RES: 'poison resistance',
                           O.STEALTH: 'stealth', O.SEE_INVIS: 'see invisible'}
        character = getattr(self.agent, 'character', None)
        getter = getattr(character, 'known_passive_intrinsics', None)
        known_intr = getter() if callable(getter) else (
            {'cold resistance', 'stealth'} if getattr(character, 'role', None) == Character.VALKYRIE else set()
        )
        if intrinsic_names.get(power) in known_intr:
            return 'redundant passive property already intrinsic; accessory adds hunger'
        for other in self.agent.inventory.items:
            if other is item:
                continue
            if other.equipped and other.is_unambiguous() and getattr(other.object, 'power', 0) == power:
                return 'redundant passive property already supplied by worn equipment; accessory adds hunger'
        return None

    def _known_ring_candidates(self, rings, worn_names):
        cands = []
        for i in rings:
            if i.equipped or not i.is_unambiguous() or i.object.name not in self._GOOD_RINGS or \
                    i.object.name in worn_names or i.status == Item.CURSED or self._ring_access_blocked(i):
                continue
            if self._accessory_redundancy_refusal(i) is not None:
                continue
            if i.object.name in ('protection', 'increase damage', 'increase accuracy', 'gain strength',
                                 'gain constitution') and not (i.modifier is not None and i.modifier > 0):
                continue
            cands.append((self._GOOD_RINGS.index(i.object.name), i))
        return cands


    @Strategy.wrap
    def recover_ring_trial(self):
        """Finish a prior trial independently of optional ring selection."""
        agent = self.agent
        if not recovery_ready(agent):
            yield False
        trial = getattr(self, '_ring_trial', None)
        if trial is None or agent.character.prop.polymorph or agent.get_visible_monsters():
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
        worn = [i for i in rings if i.equipped]
        if len(worn) >= 2:
            yield False
        worn_names = {i.object.name for i in worn if i.is_unambiguous()}
        cands = self._known_ring_candidates(rings, worn_names) if _trial_ref is None else []
        # (2026-10-10) no trial with the pet within 7: a trial ring of conflict (4.5% of unknown rings) turns it on us --
        # three disc137 deaths (XL 1 kitten at T177 and T1177, XL 5 housecat), all within a few turns of the put-on
        pet_near = any(
            max(abs(int(y) - agent.blstats.y), abs(int(x) - agent.blstats.x)) <= 7
            for y, x in zip(*utils.isin(agent.glyphs, G.PETS).nonzero()))
        # ... and not below 31 HP: a ring of polymorph's system shock is rnd(30) (polyself.c)
        low_hp = jf_config.QUAFF_MIN_HP and agent.blstats.hitpoints <= jf_config.QUAFF_MIN_HP
        _near_shop_temple = bool(
            agent.current_level().dungeon_number == Level.GNOMISH_MINES and agent.current_level().level_number in (3, 4)
        )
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
        if not cands and self._ring_trial is None and len(worn) < 2 and not pet_near and not low_hp and not _near_shop_temple and (not jf_config.TRIAL_RING_TIMEOUT or agent.blstats.hunger_state <= Hunger.NOT_HUNGRY) and agent.current_level().dungeon_number != Level.SOKOBAN:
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
            from . import item_id
            quaff_before_bound = item_id.single_potion_public_binding(agent, pot, quaff_ref)
            agent.inventory.quaff(pot)
            quaff_returned = True
            # Keep the actual effect before learning/refresh can replace it
            # with an unrelated bag-inspection message.
            quaff_message = agent.message or ''
            agent.log(f'QUAFF result: {(agent.message or "")[:100]!r}')
            from . import item_id
            learn_attempted = True
            item_id.learn(agent, pot, quaff_message)
            agent.inventory.items.update(force=True)
        except Exception as e:
            if not learn_attempted:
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
        pre_soko = (self.milestone <= Milestone.SOLVE_SOKOBAN and not getattr(agent, '_soko_prize_logged', False))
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
            return same >= 2 and not (names and names <= (item_id.SCROLL_MEDIUM | item_id.SCROLL_DANGER))
        from . import item_id
        from .known_item_actions import references
        public_refs = references(agent) if _trial_ref is not None else {}
        eligible = [i for i in flatten_items(agent.inventory.items)
                    if i.category == nh.SCROLL_CLASS and not i.is_unambiguous() and 'labeled' in (i.text or '')
                    and (_trial_ref is None or public_refs.get(_trial_ref) is i)
                    and 'unlabeled' not in (i.text or '') and i.status != Item.CURSED and
                    i.text.split(' labeled ')[-1].split(' (')[0] not in done and
                    (_ok_by_price(i))]
        for candidate in eligible:
            if self._blind_read_armor_risk(candidate):
                signature = (candidate.text, tuple(i.text for i in worn))
                seen = self.__dict__.setdefault('_blind_read_armor_logged', set())
                if signature not in seen:
                    seen.add(signature)
                    agent.log(f'READ deferred armor risk: {candidate.text!r}; destroy armor remains possible; preserve worn equipment')
        scroll = next((i for i in eligible if not self._blind_read_armor_risk(i)), None)
        # (2026-10-09) READ_KNOWN_IDENTIFY: a known scroll of identify is read whenever something worth identifying is
        # carried (xt5 ground truth: 9/16 games ended with identify scrolls unread -- once the label was known, nothing
        # ever read the rest). Rings/wands/amulets first; the menu handler below picks the target.
        known_id = None
        if _trial_ref is None:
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
                    tgt = 'c' if 'What class' in msg else \
                        ('soldier ant' if agent.blstats.depth <= 12 else 'minotaur')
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
        if _shared:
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
        # NetHack 3.6.7 fountain.c:dipfountain(): dipping a wielded cursed long sword is legal and
        # Lady of the Lake bless(obj) turns it into blessed rustproof Excalibur (unwelding it!).
        welded_cursed_ls = bool(
            candidate.equipped and candidate.status == Item.CURSED and self.agent.hands_welded()
        )
        if not welded_cursed_ls and candidate.equipped and (self.dive.digging_tool() is not None or self._mines_prog_active()):
            # (ours) fountain.c dipfountain needs no wielded sword; a silent curse (case 16) on an unwielded sword
            # welds nothing, so the pick-axe stays usable: hold the pick (or spare 1H weapon / bare hands) while dipping
            dt = self.dive.digging_tool()
            wielded_alt = False
            if dt is not None and getattr(dt.object, 'name', '') == 'pick-axe' and (dt.status in (Item.UNCURSED, Item.BLESSED)):
                wielded_alt = bool(self.agent.inventory.wield(dt))
            if not wielded_alt:
                spare = next((
                    i for i in self.agent.inventory.items
                    if i is not candidate and i.is_weapon() and i.status != Item.CURSED
                    and not getattr(i.objs[0], 'bi', False)
                    and i.shop_status != Item.UNPAID
                ), None)
                if spare is not None:
                    wielded_alt = bool(self.agent.inventory.wield(spare))
            if not wielded_alt:
                self.agent.inventory.wield(None)
            candidate = excalibur_candidate()
            if candidate is None or candidate.equipped:
                return
            unwielded_for_dip = True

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
            if unwielded_for_dip:
                try:
                    self.agent.inventory.items.update(force=True)
                    best_wep = self.agent.inventory.get_best_melee_weapon()
                    if best_wep is not None and not best_wep.equipped and best_wep.status != Item.CURSED:
                        self.agent.inventory.wield(best_wep)
                except (AgentPanic, AssertionError):
                    pass
        return True  # One native DIP issued, not proof of Excalibur or benefit.


    @utils.debug_log('excal_seek')
    @Strategy.wrap
    def excal_seek(self, _shared=False, _approach_only=False, _target_level=None):
        """(2026-10-09, David: 'no meaningful awareness of item strategy') EXCAL_SEEK: dip_for_excalibur only uses a
        fountain on the current level. disc45: of 32 games alive past T15000 without Excalibur, 6 had seen a fountain
        and never dipped. Lawful, XL 5+, a plain long sword, no fountain here: travel to the nearest visited main-dungeon
        level with a known fountain; dip_for_excalibur fires on arrival. Two tries per target level."""
        agent = self.agent
        if _shared:
            yield False
        if agent.character.alignment != Character.LAWFUL or agent.blstats.experience_level < 5 or agent.character.prop.polymorph or not self._safe_to_dip() or agent.hostile_near(6):
            yield False
        cur = agent.current_level()
        if cur.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES):
            yield False
        if cur.dungeon_number == Level.GNOMISH_MINES and self.milestone == Milestone.FIND_MINETOWN:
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
        targets = [k for k, lv in agent.levels.items() if k[0] == Level.DUNGEONS_OF_DOOM and k != cur.key() and
                   tries.get(k, 0) < 2 and departs.get(k, 0) < jf_config.EXCAL_SEEK_MAX_TRIPS and
                   utils.isin(lv.objects, G.FOUNTAIN).any()]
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
            agent.log(f'EXCAL_SEEK oracle trip={False}: no fountain in view, exploring (<= 400 turns)')
            have = lambda: (utils.isin(agent.current_level().objects, G.FOUNTAIN) & (agent.bfs() != -1)).any()
            agent.exploration.explore1(None).until(
                agent, lambda: have() or agent.blstats.time - t0 > 400 or agent.hostile_near(4) or
                agent.current_level().key() != target).run()
        if _approach_only:
            return  # Shared travel/investigation never authorizes a dip.
        # fountain.c dipfountain: Excalibur 1 time in 6 per dip at XL 5+, so keep dipping (up to 8) while it is safe
        for n in range(8):
            if agent.current_level().key() != target or agent.hostile_near(6) or (
                    not self._safe_to_dip()):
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
        orc = self.oracle_level
        if orc is None and entry_d >= 6:
            cand_orc = (Level.DUNGEONS_OF_DOOM, entry_d - 1)
            if cand_orc in agent.levels:
                orc = cand_orc
        _orc_cap = 600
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
        self._doorstep_excal_entry_key = level.key()
        if self._doorstep_excal_next_target(require_path=True) is None:
            if self._doorstep_excal_next_target(require_path=False) is None:
                self._doorstep_excal_done = True
                return False
            if not ((bl.hitpoints >= 0.7 * bl.max_hitpoints and not agent.hostile_near(4))):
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
                elif now_t - int(self._doorstep_excal_nopath_since) >= (140):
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
        if (not self._doorstep_excal_active_now() or agent.character.prop.polymorph or agent.hostile_near(6) or not self._safe_to_dip()):
            yield False
        nxt = self._doorstep_excal_next_target(require_path=True)
        if nxt is None:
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
            step_lim = (300) if is_oracle else 100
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
            if is_oracle and agent.hostile_near(4):
                dt = min(dt, 40)
            explore_t[target] = explore_t.get(target, 0) + dt
            _orc_exh = 600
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
            if self.__dict__.pop('_doorstep_excal_unwielded', False):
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
            _orc_exh_lim = 600
            _keep_orc_open = bool(
                target == _orc_k_ex and explore_t.get(target, 0) < _orc_exh_lim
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
        lpt = getattr(self.agent, 'last_prayer_turn', None)
        zt = getattr(self.agent, '_prayer_timeout_zero_turn', None)
        needs_timeout_reset = (lpt is not None and (zt is None or zt < lpt))
        if self.agent.prayer_failed or (
            self.milestone == Milestone.BE_ON_FIRST_LEVEL
            and (needs_timeout_reset or getattr(self.dive, '_dwarves_killed', 0) > 0)
        ):
            proactive_reset = True
        if self._got_artifact and not proactive_reset and not (
                self.agent.prayer_failed):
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
        bl = self.agent.blstats
        # NO_DIP_WITH_TOOL: a fountain dip curses the sword 1 time in 30, silently (fountain.c case 16), and a
        # welded weapon can't be swapped for the pick-axe: eg-glh-public seed 6 carried its pick from T6556, dipped
        # 8 times at XL 7, and dove at XL 8 with 'a cursed thoroughly rusty +1 long sword (weapon in hand)' --
        # digging_tool() None, a tool-less dive (0.206; base 0.466). A digger doesn't need Excalibur.
        if (self.dive.digging_tool() is not None):
            _welded_ls_ok = (
                self.__dict__.get('_doorstep_excal_active', False) and self.agent.hands_welded() and self.agent.inventory.items.main_hand is not None and any(self.agent.inventory.items.main_hand is c for c in self._excalibur_swords()) and bl.experience_level >= 7 and bl.hitpoints >= 0.75 * bl.max_hitpoints and bl.hunger_state < Hunger.WEAK
            )
            if _welded_ls_ok:
                pass
            else:
                _hn = getattr(self.agent, 'hostile_near', None)
                if (bl.experience_level < 7 or bl.hitpoints < 0.80 * bl.max_hitpoints
                        or bl.hunger_state >= Hunger.HUNGRY
                        or (callable(_hn) and _hn(6))
                        or self.agent.hands_welded()):
                    return False
        # DEMON_NO_REDIP: not while a released water demon is about -- when it fled out of the vigil's reach the
        # bot walked back to the fountain and dipped twice more next to it, then fought it (DEMON_FIX replay of
        # jf16 s8: killed by the demon 480 turns after the release)
        if callable(getattr(self.agent, 'current_level', None)):
            if self.agent.current_level().key() in getattr(self.dive, '_water_demon_levels', ()):
                return False
        if bl.time <= self.dive._demon_vigil_until:
            return False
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
        ok_dip = (bl.experience_level >= 7 and bl.hunger_state < Hunger.WEAK and
                  bl.hitpoints >= 0.7 * bl.max_hitpoints)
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
                self.read_unknown_scrolls().every(50),
                self.quaff_unknown_potions().every(50),
                self.wear_good_rings().every(100),
                self.wear_unknown_amulet().every(50),
                self.unpunish().every(20),
                self.climb_out_of_mines(),
                self.wear_soko_prize().every(10),
                self.dive.wand_danger(),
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
        if jf_config.GRIND_STAGNANT and (xl < 5):
            t = self.agent.blstats.time
            last = self.__dict__.get('_grind_xl')
            if last is None or last[0] != xl:
                self._grind_xl = (xl, t)
            elif t - last[1] >= jf_config.GRIND_STAGNANT:
                max_stag_d = 3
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
        wd_lvls = getattr(self.dive, '_water_demon_levels', ())
        if wd_lvls and (Level.DUNGEONS_OF_DOOM, lv) in wd_lvls:
            prefs = (2, 1, 3) if xl >= 5 else (1, 2, 3)
            for cand_d in prefs:
                if (Level.DUNGEONS_OF_DOOM, cand_d) not in wd_lvls:
                    lv = cand_d
                    break
        return lv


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
        solved_41 = (self.milestone == Milestone.SOLVE_SOKOBAN and key == (Level.SOKOBAN, 1) and not self._soko_puzzle_open(self.agent.current_level()))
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


    def current_strategy(self):
        # hypothesis: AutoAscend's levelling tour keeps the character alive to XL 10-13 (the elite's
        # recipe); once it is strong, the depth-first dive with the Quest-portal sweep is worth more
        # than further levelling (Home 1 = 0.366, Dlvl 20+ = 0.38+, vs XL 12 = 0.333).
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
        while 1:
            explore_stairs_condition = lambda: False
            rust_exit_epoch = getattr(self.agent, '_rust_exit_epoch', 0)
            restart = lambda: False   # ends the current strategy without finishing the milestone
            rl_ctrl = None
            router_plan = None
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
                if jf_config.MINES_ROUTE_MODE != 'main_plus_rescue':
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
                if cap:
                    cap = max(cap, 30000)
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
                _ms_cap = (int(jf_config.MINES_SEARCH_TURNS_FAST))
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
                _mp = self._get_mines_prog()
                condition = _mp.minetown_visit_complete
                level = _mp.find_minetown_target_level()
                restart = lambda lv=level, c=_mp: c.find_minetown_target_level() != lv

            elif self.milestone == Milestone.SOLVE_SOKOBAN:
                # TODO: fix the condition, monster can destroy doors
                since_v = self._milestone_since.setdefault(self.milestone, self.agent.blstats.time)
                vcap = int(os.environ.get("JF_SOKO_SOLVE_TURNS", 8000))
                # (ours) a total Sokoban budget (one game spent 19,000 turns on level 3 without a stall-skip)
                condition = lambda: (self.agent.current_level().key() == (Level.SOKOBAN, 1) and
                                     not utils.isin(self.agent.current_level().objects, G.DOOR_CLOSED).any() and
                                     False) or \
                    getattr(self, '_soko_bh_done', False) or \
                    (getattr(self.agent, '_soko_prize_logged', False) and
                     self.agent.current_level().key() == (Level.SOKOBAN, 1) and
                     (not self._soko_prize_below(self.agent.current_level()))) or \
                    (vcap and self._soko_budget_expired(since_v) and self._soko_budget_out())
                # (2026-09-30) the prize in the pack ends Sokoban too: a replay of s10308 held the bag from T16470 and
                # walked the top level until the 8000-turn budget (T21760)
                # (ours) JF_SOKO_BOTHACK: 'no closed door on the top level' fired mid-solve when the zoo's
                # monsters opened the doors; done = the solver's own verdict (holes filled, prize squares walked)
                level = (Level.SOKOBAN, 1)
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
                _stall_lim_fs = max(6, int(os.environ.get("JF_SOKO_STALL_RETRY", 0)))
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
                    if self.milestone == Milestone.SOLVE_SOKOBAN:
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
                        else (Milestone.FIND_SOKOBAN if (self.milestone == Milestone.FIND_GNOMISH_MINES)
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
                if (self._get_mines_prog().should_skip_mines_entirely()) \
                        and was == Milestone.BE_ON_FIRST_LEVEL:
                    # (ours) Sokoban first: its entrance is on the way down the main dungeon; the Mines -> Minetown ->
                    # back out -> Oracle trip killed or stalled ~half the games at XL8-10. Mines' End (via Minetown)
                    # comes after Sokoban, with its loot and reflection.
                    self.milestone = Milestone.FIND_SOKOBAN
                    self.agent.log('TOUR Sokoban first')
                elif was == Milestone.BE_ON_FIRST_LEVEL:
                    self._get_mines_prog().mines_trip_started = True
                continue


            # Shared traversal retains the observed destination as its public
            # progression objective. Native local exploration remains the
            # executor; emergencies/milestone completion keep their priorities.
            shared_floor = None

            def exploration_strategy(level, **kwargs):
                return (
                    Strategy(lambda: self.agent.exploration.explore1(level, trap_search_offset=1,
                        kick_doors=(self.agent.current_level().dungeon_number != Level.GNOMISH_MINES
                                    or (self._get_mines_prog().may_kick_doors_in_mines())), **kwargs).strategy())
                    .preempt(self.agent, [
                        self.identify_items_on_altar().every(100),
                        self.identify_items_on_altar().condition(
                            lambda: self.agent.current_level().objects[self.agent.blstats.y,
                                                                       self.agent.blstats.x] in G.ALTAR),
                        self.dip_for_excalibur().condition(self._safe_to_dip).every(10),
                        # (ours) the tour has its own exploration step: our hooks must be here too
                        self.climb_out_of_mines(),
                        self.wear_soko_prize().every(10),
                        self.read_unknown_scrolls().every(50),
                self.quaff_unknown_potions().every(50),
                        self.wear_good_rings().every(100),
                self.wear_unknown_amulet().every(50),
                self.unpunish().every(20),
                        self.dive.wand_danger(),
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
                _plan_hb = None
                if self._mines_prog_active():
                    _mp_hb = self._get_mines_prog().homebound_override(lv)
                    if _mp_hb is not None:
                        return _mp_hb
                _xl7_hb = bool(
                    (_plan_hb is not None and _plan_hb.allows_xl7_exit())
                )
                _min_xl_hb = min(int(os.environ.get("JF_SOKO_MIN_XL", 0)), 7) if _xl7_hb else int(os.environ.get("JF_SOKO_MIN_XL", 0))
                if self.milestone == Milestone.FIND_SOKOBAN and (self.agent.blstats.experience_level >= _min_xl_hb or self._mines_prog_active() or _plan_hb is not None and _plan_hb.has_exited_grind() or getattr(self.agent, 'prayer_failed', False)):
                    # (ours) in transit to Sokoban: don't explore every level passed to exhaustion; explore only the
                    # entrance level (the Oracle's + 1) or, while the Oracle is unknown, the Oracle's range Dlvl 5-9
                    cur = self.agent.current_level()
                    if cur.dungeon_number == Level.GNOMISH_MINES:
                        return True
                    if self.oracle_level is not None:
                        if self._doorstep_excal_active_now():
                            return False
                        return cur.key() != (Level.DUNGEONS_OF_DOOM, self.oracle_level[1] + 1)
                    if self._doorstep_excal_active_now():
                        return False
                    return not (5 <= cur.level_number <= 10)
                if self.milestone != Milestone.BE_ON_FIRST_LEVEL or self.agent.current_level().key() == lv:
                    return False
                if self._pick_trip_done:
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
                        and not (self._doorstep_excal_active_now())),
                ])
                .until(self.agent, lambda: condition() or restart() or
                       getattr(self.agent, '_rust_exit_epoch', 0) != rust_exit_epoch)
            ), finished=lambda: condition() or restart() or
                getattr(self.agent, '_rust_exit_epoch', 0) != rust_exit_epoch)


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
            .preempt(self.agent, [
                self.dive.hunt_strategy(),
                self.dive.ditch_pet_strategy().repeat(),
                self.dive.trip_branch_strategy(),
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
        strategy = (
            base
            # (2026-09-30, David: 'there's usually food in Sokoban') sokoban.des places 4 random food items (plus a ring
            # and a wand) on every level, ~16 per game; item gathering only ran inside the tour's exploration, never
            # while the solver drove, and the bot entered/left Sokoban starving past them. Gather when it is quiet.
            .preempt(self.agent, [
                self.soko_food()
                .condition(lambda: self.agent.current_level().dungeon_number == Level.SOKOBAN and not self.agent.hostile_near(5))
                .every(5)
            ])
            # (ours) route hooks at the top of the chain: checked whatever the tour is doing (travel included)
            .preempt(self.agent, [self.soko_rocks().every(2)])
            .preempt(self.agent, [
                self.go_to_sokoban(),
                self.climb_out_of_mines(),
                self.wear_soko_prize().every(10),
            ])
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
                .condition(lambda: not self.dive.diving and self.agent.corpse_appetite()),
                self.agent.eat_corpses_from_ground(only_below_me=False, max_dist=8, only_ids=self.agent.power_corpse_ids)
                .condition(lambda: bool(self.agent.power_corpse_ids())).every(3),
                self.agent.eat_corpses_from_ground(only_below_me=False).every(5)
                .condition(lambda: self.agent.corpse_appetite()),
                # after a failed prayer corpses are the only food left: walk to the ones nearby
                self.agent.eat_corpses_from_ground(only_below_me=False).every(3)
                .condition(lambda: self.agent.prayer_failed and self.agent.blstats.hunger_state >= Hunger.HUNGRY),
                self.agent.eat_staple_from_ground(),
                self.agent.eat_from_inventory().every(5),
                self.sink_ring_test().every(25),
                self.regen_ring_manage(),
                self.calm_items().every(10),
                self.pet_buc_test().every(20),
                # (2026-10-09) READ_EVERYWHERE: scroll reading lived only in exploration/tour, never the dive -- disc96
                # ground truth: unread identify in 35/132 games, enchant armor 26, remove curse 26 at the end
                self.read_unknown_scrolls().condition(lambda: self.dive.diving or _econ_global_read_en(self.agent)).every(25 if _econ_fast else 50),
                *([self.identify_items_on_altar().condition(
                    lambda: _econ_altar_en(self.agent) and bool(self.agent.current_level().altars) and not self.agent.hostile_near()
                ).every(_econ_altar_every)] if _econ_has_altar_mode else []),
                self._get_mines_prog().manage_lamp().condition(lambda: self._get_mines_prog().lamp_active_now()).every(3),
                self._get_mines_prog().use_magic_lamp_and_holy_water().condition(lambda: self._get_mines_prog().magic_lamp_active_now()).every(5),
                self.agent.inventory.buy_food().every(3),
                self.agent.inventory.buy_shop_gear().condition(lambda: (self._mines_prog_active() or _econ_buy_en(self.agent))).every(3),
                # power (SELL_PRICE_ID): offer unknown potions/rings/boots to a shopkeeper for their price group
                self.agent.inventory.inspect_shop_prices().every(1 if _econ_fast else 3),
                self.agent.inventory.buy_identify().every(3),
                self.agent.inventory.sell_price_identify().every(3),
            ], continue_after_preemption=True)
            .preempt(self.agent, [
                # boxed in by diagonal squeezes while carrying > 600 (jf_config.UNSQUEEZE)
                self.agent.unsqueeze(),
                self.agent.unbox_boulders(),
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
            .preempt(self.agent, [self.soko_zoo_commander_step()])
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
                self.assessed_inventory_work(),
                self.excal_seek().every(15 if (jf_config.MINES_ROUTE_MODE != 'main_plus_rescue') else 50),
                self.doorstep_excal_seek().every(2),
                self.agent.buy_protection(),
                self.agent.inventory.wear_best_stuff().condition(
                    lambda: not getattr(self.agent, '_haiku_item_transaction', False) and not self.agent.character.prop.polymorph and not self.agent._mobile_hostile_adjacent(radius=2)).every(5),
                self.agent.inventory.wear_best_stuff().condition(
                    lambda: not getattr(self.agent, '_haiku_item_transaction', False) and not self.agent.character.prop.polymorph and int(self.agent.blstats.armor_class) >= 8 and not self.agent._mobile_hostile_adjacent(radius=1)),
            ])
            # the Valley of the Dead only (GEHENNOM_DIVE): walk past the graveyards' sleeping undead
            .preempt(self.agent, [
                self.dive.valley_sneak(),
            ])
            # an Overloaded were form can neither fight nor eat: drop its load first (LYCAN_FIXES)
            .preempt(self.agent, [
                self.agent.were_unload(),
                self.agent.unload_to_eat(),
                self.agent.were_refetch(),
                # a hold that is over must not leave us standing on its Elbereth (see wipe_hold_elbereth)
                self.dive.wipe_hold_elbereth(),
            ])
            .preempt(self.agent, [
                self.dive.faint_guard(),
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
                self.dive.wand_danger(),
            ])
            # a digger with room to dig finishes the hole instead of walking to a fight
            .preempt(self.agent, [
                self.dive.dig_first(),
            ])
            # astra's survival layer, only once diving (the tour keeps the elite's proven behaviour)
            .preempt(self.agent, [
                self.dive.soko_pre_elbereth(),
                self.dive.outlook_heal(),
                self.dive.elbereth_rest(),
            ])
            .preempt(self.agent, [
                self.dive.retreat_upstairs(),
                self.soko_top_retreat(),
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
            .preempt(self.agent, [retreat_from_lightning(self.agent).condition(lambda: (True))])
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
                self.agent.naked_combat_recovery(),
                self.conflict_ring_off(),
                self.combat_items(),
                # (moved here 2026-09-29: in the lower list fight2 outranked it and it never ran -- disc9 s10093)
                self.agent.feye_blocker(),
            ])
        )
        # Optional local data-collector composition. Default path is unchanged;
        # callback conditions must not issue parent keys (Strategy contract).
        # A completed bounded prize operation restarts the full arbitration
        # chain rather than resuming base exploration. Agent.main expects the
        # global strategy to keep running; preserve that lifecycle explicitly.
        observer = getattr(self.agent, '_local_branch_observer', None)
        return strategy.preempt(self.agent, [Strategy(observer)]) if observer is not None else strategy


