"""Unit tests for exact NetHack 3.6.7 Bayesian Item-ID engine (`bayesian_id.py`)."""
import unittest

import nle.nethack as nh

from autoascend import objects as O
from autoascend.item.bayesian_id import (
    BayesianItemTracker,
    buy_quote_likelihood,
    charisma_ratio,
    estimate_armor_spe_from_buy_price,
    exact_buy_unit_price,
    exact_sell_offer,
    get_catalog,
    nh_round_ratio,
    shop_buys_object,
)
from autoascend.item.item import Item


def _first_glyph_for(obj_name: str, cls: int) -> int:
    obj = O.from_name(obj_name, cls)
    return O.possible_glyphs_from_object(obj)[0]


def _make_unknown_item(glyph: int, *, count: int = 1, status: int = Item.UNCURSED,
                       buc_seen: bool = False, text: str = '') -> Item:
    objs = list(O.possibilities_from_glyph(glyph))
    it = Item(objs, [glyph], count=count, status=status, text=text)
    it.buc_seen = buc_seen
    return it


class TestExactShkPricing(unittest.TestCase):
    def test_charisma_brackets_match_shk_c(self):
        # shk.c:2134-2145
        self.assertEqual(charisma_ratio(3), (2, 1))
        self.assertEqual(charisma_ratio(5), (2, 1))
        self.assertEqual(charisma_ratio(6), (3, 2))
        self.assertEqual(charisma_ratio(7), (3, 2))
        self.assertEqual(charisma_ratio(8), (4, 3))
        self.assertEqual(charisma_ratio(10), (4, 3))
        self.assertEqual(charisma_ratio(11), (1, 1))
        self.assertEqual(charisma_ratio(15), (1, 1))
        self.assertEqual(charisma_ratio(16), (3, 4))
        self.assertEqual(charisma_ratio(17), (3, 4))
        self.assertEqual(charisma_ratio(18), (2, 3))
        self.assertEqual(charisma_ratio(19), (1, 2))
        self.assertEqual(charisma_ratio(25), (1, 2))

    def test_buy_price_exact_identify_repricing_doc(self):
        # docs/identify_arrival_repricing.md: cha=8..10, base=20 -> 36 (sucker) vs 27 (normal)
        self.assertEqual(exact_buy_unit_price(20, 10, sucker=False), 27)
        self.assertEqual(exact_buy_unit_price(20, 10, sucker=True), 36)
        # Normal charisma 11..15: base 20 -> 20 / 27; base 60 -> 60 / 80; base 80 -> 80 / 107; base 100 -> 100 / 133
        self.assertEqual(exact_buy_unit_price(20, 12, sucker=False), 20)
        self.assertEqual(exact_buy_unit_price(20, 12, sucker=True), 27)
        self.assertEqual(exact_buy_unit_price(60, 12, sucker=False), 60)
        self.assertEqual(exact_buy_unit_price(60, 12, sucker=True), 80)
        self.assertEqual(exact_buy_unit_price(80, 12, sucker=False), 80)
        self.assertEqual(exact_buy_unit_price(80, 12, sucker=True), 107)
        self.assertEqual(exact_buy_unit_price(100, 12, sucker=False), 100)
        self.assertEqual(exact_buy_unit_price(100, 12, sucker=True), 133)

    def test_buy_price_exact_all_scroll_groups_cha_8_to_10(self):
        # Valkyrie starts with Cha ~7-10 frequently; verify exact shk.c integer rounding
        expected = {
            20: (27, 36),
            50: (67, 89),
            60: (80, 107),
            80: (107, 142),
            100: (133, 178),
            200: (267, 356),
            300: (400, 533),
        }
        for base, (norm, suck) in expected.items():
            self.assertEqual(exact_buy_unit_price(base, 9, sucker=False), norm, f'base={base} norm')
            self.assertEqual(exact_buy_unit_price(base, 9, sucker=True), suck, f'base={base} suck')

    def test_buy_price_zero_special_and_armor_enchantment(self):
        # Uncursed water & cancelled wand: base 0 -> floored to 5 before modifiers (shk.c:2074)
        self.assertEqual(exact_buy_unit_price(100, 12, zero_special=True, sucker=False), 5)
        self.assertEqual(exact_buy_unit_price(100, 12, zero_special=True, sucker=True), 7)
        self.assertEqual(exact_buy_unit_price(100, 9, zero_special=True, sucker=False), 7)
        # Dwarvish mithril-coat base=240: +2 adds +20 -> 260 at cha=12
        mithril = O.from_name('dwarvish mithril-coat', nh.ARMOR_CLASS)
        self.assertEqual(exact_buy_unit_price(mithril.cost, 12, spe=2, is_armor_or_weapon=True), 260)
        self.assertEqual(estimate_armor_spe_from_buy_price(mithril, 260, 12, is_known_type=True), 2)
        self.assertEqual(estimate_armor_spe_from_buy_price(mithril, 240, 12, is_known_type=True), 0)

    def test_sell_offer_exact_shk_c(self):
        # shk.c:set_cost() -> 1/2 vs 3/8 (stingy)
        self.assertEqual(exact_sell_offer(20, stingy=False), 10)
        self.assertEqual(exact_sell_offer(20, stingy=True), 8)
        self.assertEqual(exact_sell_offer(50, stingy=False), 25)
        self.assertEqual(exact_sell_offer(50, stingy=True), 19)
        self.assertEqual(exact_sell_offer(80, stingy=False), 40)
        self.assertEqual(exact_sell_offer(80, stingy=True), 30)
        self.assertEqual(exact_sell_offer(100, stingy=False), 50)
        self.assertEqual(exact_sell_offer(100, stingy=True), 38)
        self.assertEqual(exact_sell_offer(150, stingy=False), 75)
        self.assertEqual(exact_sell_offer(150, stingy=True), 56)
        self.assertEqual(exact_sell_offer(200, stingy=False), 100)
        self.assertEqual(exact_sell_offer(200, stingy=True), 75)
        self.assertEqual(exact_sell_offer(300, stingy=False), 150)
        self.assertEqual(exact_sell_offer(300, stingy=True), 113)
        self.assertEqual(exact_sell_offer(500, stingy=False), 250)
        self.assertEqual(exact_sell_offer(500, stingy=True), 188)
        # Sack (base=2) vs Bag of holding (base=100)
        self.assertEqual(exact_sell_offer(2, stingy=False), 1)
        self.assertEqual(exact_sell_offer(2, stingy=True), 1)
        # Oil lamp (base=10) vs Magic lamp (base=50)
        self.assertEqual(exact_sell_offer(10, stingy=False), 5)
        self.assertEqual(exact_sell_offer(10, stingy=True), 4)

    def test_catalog_matches_nle_c_tables_exactly(self):
        cat = get_catalog()
        for cls in (nh.SCROLL_CLASS, nh.POTION_CLASS, nh.RING_CLASS, nh.WAND_CLASS, nh.AMULET_CLASS, nh.ARMOR_CLASS):
            for obj in cat.all_by_class[cls]:
                idx = O.objects.index(obj)
                oc = nh.objclass(idx)
                self.assertEqual(cat.cost(obj), int(oc.oc_cost), f'cost mismatch for {obj.name}')
        # Verify exact 3.6.7 potion price groups (paralysis/gain ability/gain level = 300!)
        self.assertEqual(cat.cost(O.from_name('paralysis', nh.POTION_CLASS)), 300)
        self.assertEqual(cat.cost(O.from_name('gain level', nh.POTION_CLASS)), 300)
        self.assertEqual(cat.cost(O.from_name('gain ability', nh.POTION_CLASS)), 300)
        self.assertEqual(cat.cost(O.from_name('full healing', nh.POTION_CLASS)), 200)
        self.assertEqual(cat.cost(O.from_name('extra healing', nh.POTION_CLASS)), 100)
        self.assertEqual(cat.cost(O.from_name('healing', nh.POTION_CLASS)), 100)
        self.assertEqual(cat.cost(O.from_name('blindness', nh.POTION_CLASS)), 150)
        self.assertEqual(cat.cost(O.from_name('sickness', nh.POTION_CLASS)), 50)
        # Verify rings got uniform o_init.c prob ~35-36
        ring_probs = [cat.prior_weight(o) for o in cat.all_by_class[nh.RING_CLASS]]
        self.assertTrue(all(35.0 <= p <= 36.0 for p in ring_probs), ring_probs)

    def test_saleable_shop_rules_exact(self):
        # Rare books (10) buys scrolls; weapons outlet (5) buys armor; health food (11) buys only healing/full/juice potions
        scr_id = O.from_name('identify', nh.SCROLL_CLASS)
        self.assertTrue(shop_buys_object(1, scr_id))
        self.assertTrue(shop_buys_object(3, scr_id))
        self.assertTrue(shop_buys_object(10, scr_id))
        self.assertFalse(shop_buys_object(4, scr_id))

        pot_heal = O.from_name('healing', nh.POTION_CLASS)
        pot_fh = O.from_name('full healing', nh.POTION_CLASS)
        pot_para = O.from_name('paralysis', nh.POTION_CLASS)
        pot_booze = O.from_name('booze', nh.POTION_CLASS)
        self.assertTrue(shop_buys_object(11, pot_heal))
        self.assertTrue(shop_buys_object(11, pot_fh))
        self.assertFalse(shop_buys_object(11, pot_para))
        self.assertFalse(shop_buys_object(11, pot_booze))
        # Deli (6) buys booze/juice/water, not paralysis or healing
        self.assertTrue(shop_buys_object(6, pot_booze))
        self.assertFalse(shop_buys_object(6, pot_heal))


class TestBayesianItemTracker(unittest.TestCase):
    def test_scroll_buy_quote_uniquely_identifies_identify_and_enchant_weapon(self):
        tracker = BayesianItemTracker()
        # Any shuffled labeled scroll glyph
        g_scroll = _first_glyph_for('identify', nh.SCROLL_CLASS)
        cands = tracker.observe_buy_quote(g_scroll, 27, charisma=9)
        self.assertEqual([o.name for o in cands], ['identify'])
        self.assertIn(g_scroll, tracker.glyph_to_object)

        # Separate glyph at cha=12, quote=107 -> uniquely 80 zm group {enchant armor, remove curse}
        all_scr_glyphs = O.possible_glyphs_from_object(O.from_name('enchant armor', nh.SCROLL_CLASS))
        g2 = next(g for g in all_scr_glyphs if g != g_scroll)
        cands2 = tracker.observe_buy_quote(g2, 107, charisma=12)
        self.assertEqual({o.name for o in cands2}, {'enchant armor', 'remove curse'})
        it2 = _make_unknown_item(g2)
        post2 = tracker.posterior(it2)
        # objects.c probs: enchant armor=63, remove curse=65 -> nearly 49%/51%
        self.assertAlmostEqual(post2['enchant armor'], 63.0 / 128.0, places=3)
        self.assertAlmostEqual(post2['remove curse'], 65.0 / 128.0, places=3)
        self.assertNotIn('destroy armor', post2)

    def test_shopkeeper_stinginess_inference_disambiguates_ring_75(self):
        tracker = BayesianItemTracker()
        shop_key = (0, 3)
        g_scr = _first_glyph_for('identify', nh.SCROLL_CLASS)
        # Offer 8 for a scroll -> uniquely identify (20) with stingy=True (3/8)!
        cands = tracker.observe_sell_offer(g_scr, 8, shop_type=1, shop_key=shop_key)
        self.assertEqual([o.name for o in cands], ['identify'])
        self.assertAlmostEqual(tracker.shopkeeper_p_stingy(shop_key), 1.0, places=6)

        # Now drop an unknown ring at the SAME shopkeeper and get offer 75:
        # Since stingy=1.0 (3/8), 75 MUST be base 200 (not 150*1/2 = 75)!
        g_ring = _first_glyph_for('slow digestion', nh.RING_CLASS)
        r_cands = tracker.observe_sell_offer(g_ring, 75, shop_type=1, shop_key=shop_key)
        names = {o.name for o in r_cands}
        self.assertIn('slow digestion', names)
        self.assertIn('free action', names)
        self.assertNotIn('poison resistance', names)  # 150 zm ruled out!

    def test_health_food_store_sell_offer_identifies_healing_potion_uniquely(self):
        tracker = BayesianItemTracker()
        g_pot = _first_glyph_for('healing', nh.POTION_CLASS)
        # Health food store (11) offering 50 zm for a potion -> MUST be healing (100 zm * 1/2)!
        cands = tracker.observe_sell_offer(g_pot, 50, shop_type=11, shop_key=(0, 4))
        self.assertEqual([o.name for o in cands], ['healing'])

    def test_bijection_cascade_500zm_wands(self):
        tracker = BayesianItemTracker()
        wand_glyphs = O.possible_glyphs_from_object(O.from_name('wishing', nh.WAND_CLASS))
        g1, g2 = wand_glyphs[0], wand_glyphs[1]
        # Both quote 500 at cha=12 -> {wishing, death}
        c1 = tracker.observe_buy_quote(g1, 500, charisma=12)
        c2 = tracker.observe_buy_quote(g2, 500, charisma=12)
        self.assertEqual({o.name for o in c1}, {'wishing', 'death'})
        self.assertEqual({o.name for o in c2}, {'wishing', 'death'})
        # Engrave-ID g1 -> 'bugs stop moving' => {death, sleep}
        c1_after = tracker.observe_allowed_names(g1, ('death', 'sleep'))
        self.assertEqual([o.name for o in c1_after], ['death'])
        # Bijection propagation MUST immediately identify g2 as wishing!
        self.assertEqual(tracker.glyph_to_object.get(g2), O.from_name('wishing', nh.WAND_CLASS))

    def test_non_exclusive_bags_and_lamps_do_not_collide(self):
        tracker = BayesianItemTracker()
        g_bag = _first_glyph_for('bag of holding', nh.TOOL_CLASS)
        g_lamp = _first_glyph_for('magic lamp', nh.TOOL_CLASS)

        c_bag1 = tracker.observe_sell_offer(g_bag, 50, shop_type=1, shop_key=(0, 2), instance_key='bag1')
        c_bag2 = tracker.observe_sell_offer(g_bag, 1, shop_type=1, shop_key=(0, 2), instance_key='bag2')
        self.assertEqual({o.name for o in c_bag1}, {'bag of holding', 'oilskin sack', 'bag of tricks'})
        self.assertEqual({o.name for o in c_bag2}, {'sack'})
        self.assertNotIn(g_bag, tracker.glyph_to_object)

        c_lamp1 = tracker.observe_buy_quote(g_lamp, 50, charisma=12, instance_key='lamp1')
        c_lamp2 = tracker.observe_buy_quote(g_lamp, 10, charisma=12, instance_key='lamp2')
        self.assertEqual([o.name for o in c_lamp1], ['magic lamp'])
        self.assertEqual([o.name for o in c_lamp2], ['oil lamp'])

    def test_mkobj_buc_posteriors_for_rings_amulets_armor_and_lamps(self):
        tracker = BayesianItemTracker()
        # Blessed unknown ring -> overwhelmingly one of the 6 charged rings!
        g_ring = _first_glyph_for('protection', nh.RING_CLASS)
        it_r = _make_unknown_item(g_ring, status=Item.BLESSED, buc_seen=True, text='a blessed ruby ring')
        p_charged = tracker.prob_in(
            it_r, ('adornment', 'gain strength', 'gain constitution', 'increase accuracy', 'increase damage', 'protection')
        )
        self.assertGreater(p_charged, 0.96)

        # Uncursed unknown amulet -> strangulation/restful sleep/change strongly suppressed
        g_am = _first_glyph_for('amulet of reflection', nh.AMULET_CLASS)
        it_a = _make_unknown_item(g_am, status=Item.UNCURSED, buc_seen=True, text='an uncursed circular amulet')
        p_bad_am = tracker.prob_in(
            it_a, ('amulet of strangulation', 'amulet of restful sleep', 'amulet of change')
        )
        self.assertLess(p_bad_am, 0.07)

        # Uncursed magic boots -> fumble/levitation boots strongly suppressed (<= 5%)
        g_boot = _first_glyph_for('speed boots', nh.ARMOR_CLASS)
        it_b = _make_unknown_item(g_boot, status=Item.UNCURSED, buc_seen=True, text='an uncursed pair of hiking boots')
        p_bad_boot = tracker.prob_in(it_b, ('fumble boots', 'levitation boots'))
        self.assertLess(p_bad_boot, 0.05)

        # Blessed lamp -> 2.5x Bayes factor toward magic lamp (prob 15 vs oil 45 -> 15*0.25 vs 45*0.10 = 3.75 / 8.25 = 45.5%)
        g_lamp = _first_glyph_for('magic lamp', nh.TOOL_CLASS)
        it_l = _make_unknown_item(g_lamp, status=Item.BLESSED, buc_seen=True, text='a blessed lamp')
        post_l = tracker.posterior(it_l)
        self.assertAlmostEqual(post_l['magic lamp'], (15 * 0.25) / (15 * 0.25 + 45 * 0.10), places=3)

    def test_scroll_stack_size_posterior(self):
        tracker = BayesianItemTracker()
        g_scr = _first_glyph_for('identify', nh.SCROLL_CLASS)
        it = _make_unknown_item(g_scr, count=3)
        post1 = tracker.posterior(it, stack_copies=1)
        post3 = tracker.posterior(it, stack_copies=3)
        self.assertGreater(post3['identify'], 0.60)
        self.assertLess(post3['destroy armor'], 0.015)
        self.assertGreater(post3['identify'], post1['identify'] * 3.0)


if __name__ == '__main__':
    unittest.main()
