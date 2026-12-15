"""Unit tests for Strangler-Fig Target Kit & Economy Engine (`item_economy.py`)."""
from types import SimpleNamespace
import unittest

import nle.nethack as nh

from autoascend import objects as O
from autoascend.global_logic import Milestone
from autoascend.item.bayesian_id import BayesianItemTracker
from autoascend.item.item import Item
from autoascend.item_economy import (
    HeroEconomyState,
    ItemEconomyController,
    TargetKitStrategy,
    altar_buc_enabled,
    current_mode,
    farlook_sweep_enabled,
    global_altar_hook_enabled,
    global_read_scrolls_enabled,
    idmenu_voi_enabled,
    pack_deploy_enabled,
    passive_buy_quote_enabled,
    passive_farlook_enabled,
    passive_farlook_standalone,
    price_id_enabled,
    quaff_guard_enabled,
    shop_buy_enabled,
    soko_equip_enabled,
    use_fast_cadence,
)
from autoascend.level import Level


def _state(**overrides) -> HeroEconomyState:
    base = dict(
        stage='pre_soko',
        depth=5,
        xl=7,
        ac=3,
        gold=400,
        charisma=12,
        carried_nutrition=600,
        weight_used=250,
        weight_cap=650,
        free_slots=20,
        has_excalibur=False,
        has_fast=False,
        has_poison_res=False,
        has_fire_res=False,
        has_reflection=False,
        has_magic_res=False,
        has_telepathy=False,
        has_unicorn_horn=False,
        has_bag_of_holding=False,
        has_blindfold_or_towel=False,
        has_slow_digestion=False,
        has_free_action=False,
        worn_ac_by_slot={O.ARM_SUIT: -2, O.ARM_SHIELD: -1},
        worn_hard_helm=False,
        cursed_worn_slots=set(),
        cursed_weapon=False,
        cursed_accessory=False,
        has_two_handed_weapon=False,
        owned_counts={},
        unknown_pack_count=6,
    )
    base.update(overrides)
    return HeroEconomyState(**base)


def _unknown_item(obj_name: str, cls: int, *, count: int = 1, text: str = '') -> Item:
    obj = O.from_name(obj_name, cls)
    g = O.possible_glyphs_from_object(obj)[0]
    it = Item(list(O.possibilities_from_glyph(g)), [g], count=count, status=Item.UNCURSED, text=text)
    it.buc_seen = False
    return it


def _known_item(obj_name: str, cls: int, *, count: int = 1, status: int = Item.UNCURSED,
                buc_seen: bool = True, text: str = '', modifier=None) -> Item:
    obj = O.from_name(obj_name, cls)
    g = O.possible_glyphs_from_object(obj)[0]
    it = Item([obj], [g], count=count, status=status, modifier=modifier, text=text or obj_name)
    it.buc_seen = buc_seen
    return it


class TestItemEconomyModes(unittest.TestCase):
    def test_mode_predicates_and_validation(self):
        self.assertEqual(current_mode(''), '')
        self.assertEqual(current_mode('parity'), 'parity')
        self.assertFalse(price_id_enabled(mode=''))
        self.assertFalse(price_id_enabled(mode='parity'))
        self.assertFalse(shop_buy_enabled(mode='parity'))
        self.assertFalse(altar_buc_enabled(mode='parity'))
        self.assertFalse(pack_deploy_enabled(mode='parity'))

        self.assertTrue(price_id_enabled(mode='price_id'))
        self.assertFalse(shop_buy_enabled(mode='price_id'))
        self.assertTrue(price_id_enabled(mode='shop_buy'))
        self.assertTrue(shop_buy_enabled(mode='shop_buy'))
        self.assertTrue(altar_buc_enabled(mode='altar_buc'))
        self.assertFalse(price_id_enabled(mode='altar_buc'))
        self.assertTrue(pack_deploy_enabled(mode='pack_deploy'))

        for fn in (price_id_enabled, shop_buy_enabled, altar_buc_enabled, pack_deploy_enabled):
            self.assertTrue(fn(mode='full'))

        # Stage-gated 'soko_only' & 'zero_churn'
        ag_d1 = SimpleNamespace(
            global_logic=SimpleNamespace(milestone=Milestone.BE_ON_FIRST_LEVEL),
            current_level=lambda: SimpleNamespace(dungeon_number=Level.DUNGEONS_OF_DOOM),
        )
        ag_find = SimpleNamespace(
            global_logic=SimpleNamespace(milestone=Milestone.FIND_SOKOBAN),
            current_level=lambda: SimpleNamespace(dungeon_number=Level.DUNGEONS_OF_DOOM),
        )
        ag_soko = SimpleNamespace(
            global_logic=SimpleNamespace(milestone=Milestone.SOLVE_SOKOBAN),
            current_level=lambda: SimpleNamespace(dungeon_number=Level.SOKOBAN),
        )

        # soko_only: strictly 0 Pre-Soko hooks, active inside Sokoban only
        for ag in (ag_d1, ag_find):
            self.assertFalse(price_id_enabled(ag, mode='soko_only'))
            self.assertFalse(shop_buy_enabled(ag, mode='soko_only'))
            self.assertFalse(altar_buc_enabled(ag, mode='soko_only'))
            self.assertFalse(pack_deploy_enabled(ag, mode='soko_only'))
            self.assertFalse(idmenu_voi_enabled(ag, mode='soko_only'))
            self.assertFalse(soko_equip_enabled(ag, mode='soko_only'))
        self.assertTrue(pack_deploy_enabled(ag_soko, mode='soko_only'))
        self.assertTrue(idmenu_voi_enabled(ag_soko, mode='soko_only'))
        self.assertTrue(soko_equip_enabled(ag_soko, mode='soko_only'))
        self.assertFalse(use_fast_cadence(mode='soko_only'))

        # zero_churn: D1-D3 keeps only pack_deploy + passive quote recording; FIND_SOKOBAN+ unlocks all!
        self.assertTrue(passive_buy_quote_enabled(mode='zero_churn'))
        self.assertFalse(use_fast_cadence(mode='zero_churn'))
        self.assertTrue(pack_deploy_enabled(ag_d1, mode='zero_churn'))
        self.assertFalse(price_id_enabled(ag_d1, mode='zero_churn'))
        self.assertFalse(shop_buy_enabled(ag_d1, mode='zero_churn'))
        self.assertFalse(altar_buc_enabled(ag_d1, mode='zero_churn'))
        self.assertFalse(soko_equip_enabled(ag_d1, mode='zero_churn'))
        for ag in (ag_find, ag_soko):
            self.assertTrue(price_id_enabled(ag, mode='zero_churn'))
            self.assertTrue(shop_buy_enabled(ag, mode='zero_churn'))
            self.assertTrue(altar_buc_enabled(ag, mode='zero_churn'))
            self.assertTrue(pack_deploy_enabled(ag, mode='zero_churn'))
            self.assertTrue(idmenu_voi_enabled(ag, mode='zero_churn'))
            self.assertTrue(soko_equip_enabled(ag, mode='zero_churn'))

        # v2: pure-passive 0-turn D1-D3 farlook, active price-ID/shop/altar/VoI post-grind!
        self.assertTrue(passive_farlook_enabled(ag_d1, mode='v2'))
        self.assertFalse(passive_farlook_enabled(ag_find, mode='v2'))
        self.assertFalse(farlook_sweep_enabled(ag_d1, mode='v2'))
        self.assertTrue(farlook_sweep_enabled(ag_find, mode='v2'))
        self.assertFalse(shop_buy_enabled(ag_d1, mode='v2'))
        self.assertTrue(shop_buy_enabled(ag_find, mode='v2'))
        self.assertFalse(idmenu_voi_enabled(ag_d1, mode='v2'))
        self.assertTrue(idmenu_voi_enabled(ag_find, mode='v2'))
        self.assertFalse(price_id_enabled(ag_d1, mode='v2'))
        self.assertFalse(altar_buc_enabled(ag_d1, mode='v2'))
        self.assertTrue(altar_buc_enabled(ag_find, mode='v2'))
        self.assertFalse(use_fast_cadence(mode='v2'))

        # v3: zero-preemption-churn (no D1-D3 farlook phase shift, no extra global_strategy hooks!)
        self.assertFalse(passive_farlook_enabled(ag_d1, mode='v3'))
        self.assertFalse(passive_farlook_standalone(mode='v3'))
        self.assertFalse(global_read_scrolls_enabled(ag_find, mode='v3'))
        self.assertFalse(global_altar_hook_enabled(mode='v3'))
        self.assertTrue(passive_buy_quote_enabled(mode='v3'))
        self.assertTrue(pack_deploy_enabled(ag_d1, mode='v3'))
        self.assertFalse(price_id_enabled(ag_d1, mode='v3'))
        self.assertTrue(price_id_enabled(ag_find, mode='v3'))
        self.assertTrue(shop_buy_enabled(ag_find, mode='v3'))
        self.assertTrue(altar_buc_enabled(ag_find, mode='v3'))
        self.assertTrue(soko_equip_enabled(ag_find, mode='v3'))
        self.assertTrue(idmenu_voi_enabled(ag_find, mode='v3'))
        self.assertFalse(use_fast_cadence(mode='v3'))

        # v4: pure-signal mode (100% zero D1-D3 behavioral diff; drops 50/50 quaff_guard & altar_buc)
        self.assertFalse(quaff_guard_enabled(ag_d1, mode='v4'))
        self.assertFalse(quaff_guard_enabled(ag_find, mode='v4'))
        self.assertFalse(pack_deploy_enabled(ag_d1, mode='v4'))
        self.assertTrue(pack_deploy_enabled(ag_find, mode='v4'))
        self.assertTrue(pack_deploy_enabled(ag_soko, mode='v4'))
        self.assertFalse(altar_buc_enabled(ag_d1, mode='v4'))
        self.assertFalse(altar_buc_enabled(ag_find, mode='v4'))
        self.assertFalse(price_id_enabled(ag_d1, mode='v4'))
        self.assertTrue(price_id_enabled(ag_find, mode='v4'))
        self.assertTrue(passive_buy_quote_enabled(mode='v4'))
        self.assertTrue(soko_equip_enabled(ag_soko, mode='v4'))
        self.assertTrue(idmenu_voi_enabled(ag_find, mode='v4'))

        with self.assertRaises(ValueError):
            current_mode('not_a_real_mode')

    def test_zero_churn_deferred_quote_flush_and_soko_helpers(self):
        class _DummyIM:
            def __init__(self):
                self.glyph_to_object = {}
                self.object_to_glyph = {}
                self._glyph_to_allowed_names = {}

            def possible_objects_from_glyph(self, g):
                base = list(O.possibilities_from_glyph(g))
                allowed = self._glyph_to_allowed_names.get(g)
                if allowed is not None:
                    base = [o for o in base if o.name in allowed]
                    if len(base) == 1:
                        self.glyph_to_object[g] = base[0]
                        self.object_to_glyph[base[0]] = g
                return base

        im = _DummyIM()
        scr_id = _unknown_item('identify', nh.SCROLL_CLASS, text='scroll labeled HACKEM MUCHE')
        scr_id.shop_status = Item.FOR_SALE
        scr_id.price = 20

        scr_80_g = next(g for g in O.possible_glyphs_from_object(O.from_name('enchant armor', nh.SCROLL_CLASS)) if g != scr_id.glyphs[0])
        scr_80 = Item(list(O.possibilities_from_glyph(scr_80_g)), [scr_80_g], count=1, status=Item.UNCURSED, text='scroll labeled VELOX NEB')
        scr_80.objs = [O.from_name('enchant armor', nh.SCROLL_CLASS), O.from_name('remove curse', nh.SCROLL_CLASS)]

        scr_100_g = next(g for g in O.possible_glyphs_from_object(O.from_name('destroy armor', nh.SCROLL_CLASS)) if g not in (scr_id.glyphs[0], scr_80_g))
        scr_100 = Item(list(O.possibilities_from_glyph(scr_100_g)), [scr_100_g], count=1, status=Item.UNCURSED, text='scroll labeled DAIYEN FOOELS')

        am_ls = _known_item('amulet of life saving', nh.AMULET_CLASS, text='uncursed amulet of life saving')
        am_rf = _known_item('amulet of reflection', nh.AMULET_CLASS, text='uncursed amulet of reflection')
        am_cursed = _known_item('amulet of reflection', nh.AMULET_CLASS, status=Item.CURSED, text='cursed amulet of reflection')

        inv_list = [scr_80, scr_100, am_ls, am_rf]
        gl = SimpleNamespace(milestone=Milestone.BE_ON_FIRST_LEVEL)
        cur_dun = [Level.DUNGEONS_OF_DOOM]
        ag = SimpleNamespace(
            global_logic=gl,
            current_level=lambda: SimpleNamespace(dungeon_number=cur_dun[0]),
            blstats=SimpleNamespace(charisma=12, experience_level=5, hitpoints=50, max_hitpoints=50),
            character=SimpleNamespace(role=0, prop=SimpleNamespace(polymorph=False)),
            inventory=SimpleNamespace(
                item_manager=im,
                items=SimpleNamespace(
                    __iter__=lambda self=None: iter(inv_list),
                    shirt=None, suit=None, cloak=None, helm=None, main_hand=None, gloves=None,
                ),
            ),
        )
        # Allow flatten_items(ag.inventory.items) to iterate inv_list
        class _FakeInv(list):
            shirt = suit = cloak = helm = main_hand = gloves = None
        ag.inventory.items = _FakeInv(inv_list)

        ctrl = ItemEconomyController(ag, mode='zero_churn')
        # On D1 (BE_ON_FIRST_LEVEL): quote is recorded in tracker, NOT pushed to ItemManager!
        pushed = ctrl.on_buy_quote(scr_id, level_key=(0, 2), pos=(5, 5))
        self.assertFalse(pushed)
        self.assertIn(scr_id.glyphs[0], ctrl._deferred_push_glyphs)
        self.assertNotIn(scr_id.glyphs[0], im.glyph_to_object)

        # Transition to FIND_SOKOBAN -> flush pushes exact discovery to ItemManager!
        gl.milestone = Milestone.FIND_SOKOBAN
        n_pushed = ctrl.flush_deferred_beliefs()
        self.assertEqual(n_pushed, 1)
        self.assertIn(scr_id.glyphs[0], im.glyph_to_object)
        self.assertEqual(im.glyph_to_object[scr_id.glyphs[0]].name, 'identify')

        # Known amulet selection prefers reflection over life saving and skips cursed
        pick_am = ctrl.select_known_amulet_to_wear()
        self.assertIs(pick_am, am_rf)
        ag.inventory.items = _FakeInv([scr_80, scr_100, am_cursed, am_ls])
        self.assertIs(ctrl.select_known_amulet_to_wear(), am_ls)

        # Sokoban safe scroll: blocked outside Sokoban, allowed inside Sokoban for 80zm only (never 100zm!)
        self.assertIsNone(ctrl.select_soko_safe_scroll(worn_over_limit=False))
        cur_dun[0] = Level.SOKOBAN
        gl.milestone = Milestone.SOLVE_SOKOBAN
        self.assertIsNone(ctrl.select_soko_safe_scroll(worn_over_limit=True))  # enchant armor blocked when over limit!
        pick_s = ctrl.select_soko_safe_scroll(worn_over_limit=False)
        self.assertIsNotNone(pick_s)
        self.assertIs(pick_s[0], scr_80)
        ctrl.mark_soko_scroll_read(pick_s[1])
        self.assertIsNone(ctrl.select_soko_safe_scroll(worn_over_limit=False))  # never re-reads same label!


class TestTargetKitStrategy(unittest.TestCase):
    def test_tier_ordering_and_state_conditioning(self):
        s_plain = _state()
        s_excal = _state(has_excalibur=True)
        s_cursed_cloak = _state(cursed_worn_slots={O.ARM_CLOAK})
        s_reflected = _state(has_reflection=True)

        # Tier S > Tier A > Tier C
        ev_wish = TargetKitStrategy.marginal_ev(O.from_name('wishing', nh.WAND_CLASS), s_plain)
        ev_lamp = TargetKitStrategy.marginal_ev(O.from_name('magic lamp', nh.TOOL_CLASS), s_plain)
        ev_cmr = TargetKitStrategy.marginal_ev(O.from_name('cloak of magic resistance', nh.ARMOR_CLASS), s_plain)
        ev_mithril = TargetKitStrategy.marginal_ev(O.from_name('dwarvish mithril-coat', nh.ARMOR_CLASS), s_plain)
        ev_fumble = TargetKitStrategy.marginal_ev(O.from_name('fumble boots', nh.ARMOR_CLASS), s_plain)
        self.assertGreater(ev_wish, ev_lamp)
        self.assertGreater(ev_lamp, ev_cmr)
        self.assertGreater(ev_cmr, ev_mithril)
        self.assertGreater(ev_mithril, 300.0)
        self.assertLess(ev_fumble, 0.0)

        # State-conditioning: remove curse spikes when cursed cloak locks ARM_SUIT!
        rc_obj = O.from_name('remove curse', nh.SCROLL_CLASS)
        self.assertGreater(
            TargetKitStrategy.marginal_ev(rc_obj, s_cursed_cloak),
            TargetKitStrategy.marginal_ev(rc_obj, s_plain) + 150.0,
        )
        # Enchant weapon jumps once Excalibur is wielded!
        ew_obj = O.from_name('enchant weapon', nh.SCROLL_CLASS)
        self.assertGreater(
            TargetKitStrategy.marginal_ev(ew_obj, s_excal),
            TargetKitStrategy.marginal_ev(ew_obj, s_plain) + 50.0,
        )
        # Amulet of reflection drops sharply once already reflected!
        refl_obj = O.from_name('amulet of reflection', nh.AMULET_CLASS)
        self.assertGreater(
            TargetKitStrategy.marginal_ev(refl_obj, s_plain),
            TargetKitStrategy.marginal_ev(refl_obj, s_reflected) + 400.0,
        )

    def test_expected_buy_ev_for_narrowed_and_known_shop_goods(self):
        tracker = BayesianItemTracker()
        s = _state(gold=600, carried_nutrition=1200)

        # 1. Price-ID'd 20zm identify scroll -> BUY!
        scr_id = _unknown_item('identify', nh.SCROLL_CLASS)
        tracker.observe_buy_quote(scr_id.glyphs[0], 20, charisma=12)
        ev, margin, _ = TargetKitStrategy.expected_buy_ev(scr_id, 20, s, tracker)
        self.assertGreater(margin, 100.0)

        # 2. Price-ID'd 80zm scroll ({enchant armor, remove curse}) -> BUY even while ambiguous!
        all_g = O.possible_glyphs_from_object(O.from_name('enchant armor', nh.SCROLL_CLASS))
        g80 = next(g for g in all_g if g != scr_id.glyphs[0])
        scr_80 = Item(list(O.possibilities_from_glyph(g80)), [g80], status=Item.UNCURSED)
        tracker.observe_buy_quote(g80, 107, charisma=12)
        ev80, margin80, _ = TargetKitStrategy.expected_buy_ev(scr_80, 107, s, tracker)
        self.assertGreater(margin80, 40.0)

        # 3. Price-ID'd 50zm magic lamp (non-exclusive tool!) -> HUGE BUY!
        lamp = _unknown_item('magic lamp', nh.TOOL_CLASS)
        inst_l = ((0, 3), (5, 5), lamp.glyphs[0])
        tracker.observe_buy_quote(lamp.glyphs[0], 50, charisma=12, instance_key=inst_l)
        ev_l, margin_l, _ = TargetKitStrategy.expected_buy_ev(lamp, 50, s, tracker, instance_key=inst_l)
        self.assertGreater(margin_l, 700.0)

        # 4. Price-ID'd 500zm wand ({wishing, death}) -> BUY!
        wand = _unknown_item('wishing', nh.WAND_CLASS)
        tracker.observe_buy_quote(wand.glyphs[0], 500, charisma=12)
        ev_w, margin_w, _ = TargetKitStrategy.expected_buy_ev(wand, 500, s, tracker)
        self.assertGreater(margin_w, 200.0)

        # 5. Dwarvish mithril-coat at 240zm (+4 AC gain over leather!) -> BUY!
        mith = _known_item('dwarvish mithril-coat', nh.ARMOR_CLASS)
        ev_m, margin_m, _ = TargetKitStrategy.expected_buy_ev(mith, 240, s, tracker)
        self.assertGreater(margin_m, 100.0)

        # 6. Respect food gold reserve when hungry/low nutrition!
        s_poor = _state(gold=95, carried_nutrition=200)
        _, margin_poor, reason_poor = TargetKitStrategy.expected_buy_ev(mith, 240, s_poor, tracker)
        self.assertLess(margin_poor, 0.0)
        self.assertEqual(reason_poor, 'over_budget')

        # 7. Never buy hazard armor (fumble boots / dunce cap)!
        fumble = _known_item('fumble boots', nh.ARMOR_CLASS)
        _, margin_f, _ = TargetKitStrategy.expected_buy_ev(fumble, 30, s, tracker)
        self.assertLess(margin_f, 0.0)

    def test_identify_voi_ranks_high_value_targets_above_trash(self):
        tracker = BayesianItemTracker()
        s = _state()

        # 500zm wand ({wishing, death}) vs 50zm scroll (light) vs 80zm scroll stack (x3)
        w500 = _unknown_item('wishing', nh.WAND_CLASS)
        tracker.observe_buy_quote(w500.glyphs[0], 500, charisma=12)

        all_sg = O.possible_glyphs_from_object(O.from_name('enchant armor', nh.SCROLL_CLASS))
        s80 = Item(list(O.possibilities_from_glyph(all_sg[0])), [all_sg[0]], count=3)
        tracker.observe_buy_quote(all_sg[0], 107, charisma=12)

        p50 = _unknown_item('booze', nh.POTION_CLASS)
        tracker.observe_buy_quote(p50.glyphs[0], 50, charisma=12)

        voi_w500 = TargetKitStrategy.identify_voi(w500, s, tracker)
        voi_s80 = TargetKitStrategy.identify_voi(s80, s, tracker, stack_copies=3)
        voi_p50 = TargetKitStrategy.identify_voi(p50, s, tracker)

        self.assertGreater(voi_w500, voi_s80)
        self.assertGreater(voi_s80, voi_p50 * 4.0)

    def test_can_learn_from_sell_offer_skips_amulets_and_accepts_scrolls_and_bags(self):
        tracker = BayesianItemTracker()
        am = _unknown_item('amulet of reflection', nh.AMULET_CLASS)
        scr = _unknown_item('identify', nh.SCROLL_CLASS)
        bag = _unknown_item('bag of holding', nh.TOOL_CLASS)

        self.assertFalse(tracker.can_learn_from_sell_offer(am, shop_type=1))
        self.assertFalse(tracker.can_learn_from_sell_offer(am, shop_type=7))
        self.assertTrue(tracker.can_learn_from_sell_offer(scr, shop_type=1))
        self.assertTrue(tracker.can_learn_from_sell_offer(scr, shop_type=3))
        self.assertTrue(tracker.can_learn_from_sell_offer(scr, shop_type=10))
        self.assertFalse(tracker.can_learn_from_sell_offer(scr, shop_type=4))
        self.assertTrue(tracker.can_learn_from_sell_offer(bag, shop_type=1, instance_key='b1'))
        self.assertTrue(tracker.can_learn_from_sell_offer(bag, shop_type=9, instance_key='b1'))

    def test_soko_pure_and_v5_gating_and_voi_worn_armor_filter(self):
        from autoascend.character import Character
        from autoascend.global_logic import Milestone
        from autoascend.item import ItemManager
        from autoascend.item_economy import (
            ItemEconomyController,
            eager_flush_enabled,
            farlook_sweep_enabled,
            idmenu_voi_enabled,
            pack_deploy_enabled,
            passive_buy_quote_enabled,
            price_id_enabled,
            quaff_guard_enabled,
            sell_price_id_enabled,
            shop_buy_enabled,
            soko_equip_enabled,
        )
        from autoascend.level import Level

        cur_dun = [Level.DUNGEONS_OF_DOOM]
        in_shop_flag = [False]

        class _FakeLevel:
            def __init__(self):
                import numpy as np
                self.shop_interior = np.zeros((22, 80), dtype=bool)
            @property
            def dungeon_number(self):
                return cur_dun[0]
            def key(self):
                return (cur_dun[0], 3)

        lv = _FakeLevel()
        gl = SimpleNamespace(milestone=Milestone.BE_ON_FIRST_LEVEL)
        im = ItemManager(None)
        ag = SimpleNamespace(
            global_logic=gl,
            current_level=lambda: lv,
            blstats=SimpleNamespace(y=5, x=5, charisma=12, time=100, hitpoints=50, max_hitpoints=50),
            character=SimpleNamespace(role=Character.VALKYRIE, prop=SimpleNamespace(polymorph=False)),
            inventory=SimpleNamespace(item_manager=im, items=SimpleNamespace(
                shirt=None, suit=None, cloak=None, helm=None, main_hand=None,
                __iter__=lambda self: iter([]),
            )),
        )

        # soko_pure: 0% Pre-Sokoban diff; passive quotes recorded, zero eager flush, zero farlook!
        self.assertTrue(passive_buy_quote_enabled(mode='soko_pure'))
        self.assertFalse(farlook_sweep_enabled(ag, mode='soko_pure'))
        self.assertFalse(eager_flush_enabled(ag, mode='soko_pure'))
        self.assertFalse(price_id_enabled(ag, mode='soko_pure'))
        self.assertFalse(pack_deploy_enabled(ag, mode='soko_pure'))
        self.assertFalse(shop_buy_enabled(ag, mode='soko_pure'))
        gl.milestone = Milestone.FIND_SOKOBAN
        self.assertFalse(eager_flush_enabled(ag, mode='soko_pure'))
        self.assertFalse(pack_deploy_enabled(ag, mode='soko_pure'))
        cur_dun[0] = Level.SOKOBAN
        self.assertTrue(eager_flush_enabled(ag, mode='soko_pure'))
        self.assertTrue(price_id_enabled(ag, mode='soko_pure'))
        self.assertTrue(pack_deploy_enabled(ag, mode='soko_pure'))
        self.assertTrue(idmenu_voi_enabled(ag, mode='soko_pure'))
        self.assertTrue(soko_equip_enabled(ag, mode='soko_pure'))

        # v5: zero farlook, zero eager flush before Sokoban, in-shop buy on D1-D3 when inside shop
        cur_dun[0] = Level.DUNGEONS_OF_DOOM
        gl.milestone = Milestone.BE_ON_FIRST_LEVEL
        self.assertFalse(farlook_sweep_enabled(ag, mode='v5'))
        self.assertFalse(eager_flush_enabled(ag, mode='v5'))
        self.assertFalse(shop_buy_enabled(ag, mode='v5'))
        lv.shop_interior[5, 5] = True
        self.assertTrue(shop_buy_enabled(ag, mode='v5'))
        gl.milestone = Milestone.FIND_SOKOBAN
        self.assertFalse(eager_flush_enabled(ag, mode='v5'))
        self.assertTrue(price_id_enabled(ag, mode='v5'))
        self.assertFalse(quaff_guard_enabled(ag, mode='v5'))
        cur_dun[0] = Level.SOKOBAN
        self.assertTrue(eager_flush_enabled(ag, mode='v5'))

        # v5 unlocks scroll_stack >= 2 outside Sokoban before identify known, while v4/v6 require >= 3
        cur_dun[0] = Level.DUNGEONS_OF_DOOM
        scr = _unknown_item('identify', nh.SCROLL_CLASS)
        c_v4 = ItemEconomyController(ag, mode='v4')
        c_v5 = ItemEconomyController(ag, mode='v5')
        c_v6 = ItemEconomyController(ag, mode='v6')
        self.assertFalse(c_v4.scroll_safe_from_destroy_armor(scr, stack_copies=2))
        self.assertTrue(c_v4.scroll_safe_from_destroy_armor(scr, stack_copies=3))
        self.assertTrue(c_v5.scroll_safe_from_destroy_armor(scr, stack_copies=2))
        self.assertFalse(c_v6.scroll_safe_from_destroy_armor(scr, stack_copies=2))
        self.assertTrue(c_v6.scroll_safe_from_destroy_armor(scr, stack_copies=3))
        # v6 has zero D1-D3 shop_buy, zero farlook_sweep, and zero eager flush before Sokoban
        gl.milestone = Milestone.BE_ON_FIRST_LEVEL
        lv.shop_interior[5, 5] = True
        self.assertFalse(shop_buy_enabled(ag, mode='v6'))
        self.assertFalse(farlook_sweep_enabled(ag, mode='v6'))
        self.assertFalse(eager_flush_enabled(ag, mode='v6'))
        gl.milestone = Milestone.FIND_SOKOBAN
        self.assertTrue(shop_buy_enabled(ag, mode='v6'))
        self.assertFalse(eager_flush_enabled(ag, mode='v6'))
        cur_dun[0] = Level.SOKOBAN
        self.assertTrue(eager_flush_enabled(ag, mode='v6'))

        # soko_stack3: zero sell_price_id, zero shop_buy, zero farlook, scroll_stack>=3 post-grind
        cur_dun[0] = Level.DUNGEONS_OF_DOOM
        gl.milestone = Milestone.FIND_SOKOBAN
        self.assertFalse(sell_price_id_enabled(ag, mode='soko_stack3'))
        self.assertFalse(shop_buy_enabled(ag, mode='soko_stack3'))
        self.assertFalse(farlook_sweep_enabled(ag, mode='soko_stack3'))
        self.assertFalse(eager_flush_enabled(ag, mode='soko_stack3'))
        self.assertTrue(idmenu_voi_enabled(ag, mode='soko_stack3'))
        c_ss3 = ItemEconomyController(ag, mode='soko_stack3')
        self.assertFalse(c_ss3.scroll_safe_from_destroy_armor(scr, stack_copies=2))
        self.assertTrue(c_ss3.scroll_safe_from_destroy_armor(scr, stack_copies=3))
        cur_dun[0] = Level.SOKOBAN
        self.assertTrue(eager_flush_enabled(ag, mode='soko_stack3'))
        self.assertTrue(pack_deploy_enabled(ag, mode='soko_stack3'))

    def test_baseline_mode_exact_potion_safety_and_armor_filter(self):
        from autoascend.character import Character
        from autoascend.global_logic import Milestone
        from autoascend.item import ItemManager
        from autoascend.item_economy import (
            ItemEconomyController,
            altar_buc_enabled,
            eager_flush_enabled,
            farlook_sweep_enabled,
            price_id_enabled,
            quaff_guard_enabled,
            shop_buy_enabled,
            top_level_dig_check_enabled,
            walk_in_shop_sell_id_enabled,
        )
        from autoascend.level import Level

        lv = SimpleNamespace(dungeon_number=Level.DUNGEONS_OF_DOOM, key=lambda: (Level.DUNGEONS_OF_DOOM, 2))
        gl = SimpleNamespace(milestone=Milestone.BE_ON_FIRST_LEVEL)
        im = ItemManager(None)
        worn_suit = _known_item('leather armor', nh.ARMOR_CLASS)
        worn_suit.equipped = True
        p100 = _unknown_item('extra healing', nh.POTION_CLASS)
        p200 = _unknown_item('full healing', nh.POTION_CLASS)
        p250 = _unknown_item('acid', nh.POTION_CLASS)
        p50 = _unknown_item('sickness', nh.POTION_CLASS)
        # Ensure distinct glyphs for each potion tier
        all_pg = list(O.possible_glyphs_from_object(O.from_name('healing', nh.POTION_CLASS)))
        p100 = Item(list(O.possibilities_from_glyph(all_pg[0])), [all_pg[0]], count=1)
        p200 = Item(list(O.possibilities_from_glyph(all_pg[1])), [all_pg[1]], count=1)
        p250 = Item(list(O.possibilities_from_glyph(all_pg[2])), [all_pg[2]], count=1)
        p50 = Item(list(O.possibilities_from_glyph(all_pg[3])), [all_pg[3]], count=1)

        inv_list = [worn_suit, p100, p200, p250, p50]

        class _InvWrap(list):
            all_items = property(lambda self: self)

        ag = SimpleNamespace(
            global_logic=gl,
            current_level=lambda: lv,
            blstats=SimpleNamespace(y=5, x=5, charisma=12, time=100, hitpoints=50, max_hitpoints=50),
            character=SimpleNamespace(
                role=Character.VALKYRIE,
                prop=SimpleNamespace(polymorph=False, poison_resistance=False),
            ),
            inventory=SimpleNamespace(item_manager=im, items=_InvWrap(inv_list)),
        )

        # Turn-1 always-on gates for 'baseline' (zero RNG-dodging deferral!)
        self.assertTrue(price_id_enabled(ag, mode='baseline'))
        self.assertTrue(eager_flush_enabled(ag, mode='baseline'))
        self.assertTrue(farlook_sweep_enabled(ag, mode='baseline'))
        self.assertTrue(shop_buy_enabled(ag, mode='baseline'))
        self.assertTrue(altar_buc_enabled(ag, mode='baseline'))
        self.assertTrue(quaff_guard_enabled(ag, mode='baseline'))
        self.assertTrue(top_level_dig_check_enabled(mode='baseline'))
        self.assertTrue(walk_in_shop_sell_id_enabled(mode='baseline'))

        ctrl = ItemEconomyController(ag, mode='baseline')
        ctrl.tracker.observe_buy_quote(all_pg[0], 100, charisma=12)  # 100zm tier (healing/extra healing)
        ctrl.tracker.observe_buy_quote(all_pg[1], 200, charisma=12)  # 200zm tier (polymorph/full healing/speed)
        ctrl.tracker.observe_buy_quote(all_pg[2], 250, charisma=12)  # 250zm tier (acid/oil)
        ctrl.tracker.observe_buy_quote(all_pg[3], 50, charisma=12)   # 50zm tier (sickness/booze/juice/see invis)

        # Exact NetHack 3.6.7 objects.c potion safety:
        self.assertTrue(ctrl.allow_blind_quaff_test(p100))   # 100zm healing/extra healing SAFE on Elbereth!
        self.assertFalse(ctrl.allow_blind_quaff_test(p200))  # 200zm polymorph destroys armor + protects FH/speed!
        self.assertFalse(ctrl.allow_blind_quaff_test(p250))  # 250zm acid blocked!
        self.assertFalse(ctrl.allow_blind_quaff_test(p50))   # 50zm sickness blocked without poison res / uhorn!
        ag.character.prop.poison_resistance = True
        self.assertTrue(ctrl.allow_blind_quaff_test(p50))    # 50zm safe once poison resistant!

        # Mundane non-magic +0 suit (e.g. scale mail) rejected for buying; dwarvish mithril-coat accepted!
        s = _state(gold=400, ac=6, carried_nutrition=1200)
        scale = _known_item('scale mail', nh.ARMOR_CLASS)
        mith = _known_item('dwarvish mithril-coat', nh.ARMOR_CLASS)
        self.assertEqual(TargetKitStrategy.marginal_ev(scale.object, s, spe=0, for_buying=True), 0.0)
        self.assertGreater(TargetKitStrategy.marginal_ev(mith.object, s, spe=0, for_buying=True), 300.0)

        # Protected 200zm potion gets boosted VoI!
        self.assertGreater(TargetKitStrategy.identify_voi(p200, s, ctrl.tracker), 50.0)

        # Fixed identify_voi & is_high_voi_id_candidate: never waste identify on worn armor or plain tools!
        worn_boots = _unknown_item('iron shoes', nh.ARMOR_CLASS)
        worn_boots.equipped = True
        unworn_boots = _unknown_item('speed boots', nh.ARMOR_CLASS)
        unworn_boots.equipped = False
        magic_lamp = _unknown_item('magic lamp', nh.TOOL_CLASS)
        plain_towel = _known_item('towel', nh.TOOL_CLASS)
        s = _state()
        self.assertEqual(TargetKitStrategy.identify_voi(worn_boots, s, ctrl.tracker), 0.0)
        self.assertGreater(TargetKitStrategy.identify_voi(unworn_boots, s, ctrl.tracker), 0.0)
        self.assertFalse(ctrl.is_high_voi_id_candidate(worn_boots))
        self.assertTrue(ctrl.is_high_voi_id_candidate(unworn_boots))
        self.assertTrue(ctrl.is_high_voi_id_candidate(magic_lamp))
        self.assertFalse(ctrl.is_high_voi_id_candidate(plain_towel))


if __name__ == '__main__':
    unittest.main()
