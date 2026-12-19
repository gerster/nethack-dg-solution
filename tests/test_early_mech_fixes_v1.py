"""Unit tests for EARLY_MECH_FIXES_V1 (7 source-verified early-level mechanical fixes)."""
import unittest
from types import SimpleNamespace

import numpy as np
import nle.nethack as nh

from autoascend import glyph as G
from autoascend import jf_config
from autoascend import objects as O
from autoascend.agent import Agent
from autoascend.combat.fight_heur import decide_what_to_pickup
from autoascend.dive_logic import DiveLogic
from autoascend.glyph import Hunger
from autoascend.global_logic import GlobalLogic
from autoascend.item.item import Item
from autoascend.level import Level


class TestEarlyMechFixesV1(unittest.TestCase):
    def test_1_bad_tin_blocks_yellow_mold_and_violet_fungi(self):
        ag = object.__new__(Agent)
        ag._observation = {'blstats': {nh.NLE_BL_CONDITION: 0}}
        ag.character = SimpleNamespace(race=2, were_family=lambda: ())  # DWARF
        self.assertTrue(ag._bad_tin('It smells like yellow molds. Eat it? [yn] (n)'))
        self.assertTrue(ag._bad_tin('It smells like violet fungi. Eat it? [yn] (n)'))
        self.assertFalse(ag._bad_tin('It smells like foxes. Eat it? [yn] (n)'))

    def test_2_no_free_hand_matches_nethack_engrave_c_freehand(self):
        # NetHack 3.6.7 engrave.c:431-435: cursed 1H + uncursed shield STILL has a free hand!
        ag = object.__new__(Agent)
        sw_1h_cursed = SimpleNamespace(status=Item.CURSED, objs=[SimpleNamespace(bi=False)])
        sw_2h_cursed = SimpleNamespace(status=Item.CURSED, objs=[SimpleNamespace(bi=True)])
        sh_uncursed = SimpleNamespace(status=Item.UNCURSED)
        sh_cursed = SimpleNamespace(status=Item.CURSED)

        ag.inventory = SimpleNamespace(items=SimpleNamespace(main_hand=sw_1h_cursed, off_hand=sh_uncursed))
        self.assertTrue(ag.hands_welded())
        self.assertFalse(ag.no_free_hand())

        ag.inventory = SimpleNamespace(items=SimpleNamespace(main_hand=sw_1h_cursed, off_hand=sh_cursed))
        self.assertTrue(ag.no_free_hand())

        ag.inventory = SimpleNamespace(items=SimpleNamespace(main_hand=sw_2h_cursed, off_hand=None))
        self.assertTrue(ag.no_free_hand())

    def test_3_pick_naked_elbereth_armor_uses_list_slots_and_prefers_shield(self):
        ag = object.__new__(Agent)
        ag.blstats = SimpleNamespace(hitpoints=12, max_hitpoints=60, armor_class=10)
        shield = SimpleNamespace(equipped=False, status=Item.UNCURSED, shop_status=Item.NOT_SHOP, text='+3 small shield')
        suit = SimpleNamespace(equipped=False, status=Item.UNCURSED, shop_status=Item.NOT_SHOP, text='+0 leather armor')
        sw = SimpleNamespace(equipped=True, status=Item.UNCURSED, objs=[SimpleNamespace(bi=False)])

        class FakeItems(list):
            main_hand = sw
            off_hand = None
            helm = None
            boots = None
            cloak = None
            gloves = None
            suit = None

        items_obj = FakeItems([sw, shield, suit])
        best = [None] * 7
        best[O.ARM_SHIELD] = shield
        best[O.ARM_SUIT] = suit
        ag.inventory = SimpleNamespace(
            items=items_obj,
            get_best_armorset=lambda _c: best,
        )
        # Adjacent mob, low HP: must pick 1-turn shield, never multi-turn suit
        self.assertIs(ag._pick_naked_elbereth_armor(adj_mob=True), shield)
        # Remove shield; low HP (<33%) + adj mob: must NOT start multi-turn suit
        best[O.ARM_SHIELD] = None
        self.assertIsNone(ag._pick_naked_elbereth_armor(adj_mob=True))
        # Safe (no adj mob): suit is allowed
        self.assertIs(ag._pick_naked_elbereth_armor(adj_mob=False), suit)

    def test_4_fainting_prayer_due_saves_unprotected_at_gap_700_without_breaking_calm_1250(self):
        ag = object.__new__(Agent)
        ag.blstats = SimpleNamespace(
            time=15260, y=14, x=58, hitpoints=50, max_hitpoints=84,
            armor_class=7, hunger_state=Hunger.FAINTING, constitution=18,
        )
        ag.last_prayer_turn = 14484  # gap = 776
        ag.prayer_failed = False
        ag._food_first = lambda: False
        ag.threat_prayer_due = lambda: False
        ag._paralysis_prayer_due = lambda: False
        ag._post_rescue_hunger_prayer_due = lambda: False
        ag._faint_prayer_gap = lambda: 1200
        ag._starvation_near = lambda: False
        ag.is_safe_to_pray = lambda limit, certain_death=False: (ag.blstats.time - ag.last_prayer_turn) >= limit
        ag.global_logic = SimpleNamespace(dive=SimpleNamespace(_ignores_elbereth=lambda _m: False))
        pm = np.zeros((21, 79), dtype=bool)
        ag.monster_tracker = SimpleNamespace(peaceful_monster_mask=pm)
        bat = SimpleNamespace(mname='bat', difficulty=2, mmove=22)
        ag.get_visible_monsters = lambda: [(1, 14, 59, bat, 0)]

        # On intact Elbereth with >=50% HP: must NOT pray early (preserves calm_1250!)
        ag.inventory = SimpleNamespace(engraving_below_me='Elbereth')
        self.assertFalse(ag.fainting_prayer_due())

        # Unprotected (no Elbereth) with adjacent bat at gap=776: MUST pray!
        ag.inventory = SimpleNamespace(engraving_below_me='')
        self.assertTrue(ag.fainting_prayer_due())

    def test_5_friday13_luck_decay_window_matches_timeout_c(self):
        # timeout.c:488-505: Friday 13th baseluck=-1; +1 Luck at t=364 decays back at t=600!
        ag = object.__new__(Agent)
        ag.blstats = SimpleNamespace(time=364)
        ag.last_prayer_turn = None
        ag.prayer_failed = False
        ag.prayer_hold_until = -1
        ag._luck_penalty_until = -1
        ag._public_divine_anger = False
        ag._friday13_unluck = True
        ag._friday13_luck_safe_until = 600
        ag._prayer_timeout_zero_turn = None
        ag.inventory = SimpleNamespace(items=[])
        ag.current_level = lambda: SimpleNamespace(dungeon_number=0)

        # t=599: still inside restored Luck window -> safe
        ag.blstats.time = 599
        self.assertTrue(ag.is_safe_to_pray(900))
        # t=600 (and t=828 as in s979000067!): Luck decayed back to -1 -> blocked!
        ag.blstats.time = 828
        self.assertFalse(ag.is_safe_to_pray(900))
        self.assertTrue(ag.is_safe_to_pray(900, certain_death=True))

    def test_6_decide_what_to_pickup_skips_unreachable_pit_tile(self):
        ag = object.__new__(Agent)
        ag.blstats = SimpleNamespace(time=16736, carrying_capacity=0, hunger_state=Hunger.NOT_HUNGRY)
        ag.inventory = SimpleNamespace(
            _here=lambda: (0, 7, 14, 22),
            unreachable_items_until={(0, 7, 14, 22): 17036},
            items_below_me=[SimpleNamespace(is_thrown_projectile=lambda: True, shop_status=Item.NOT_SHOP)],
        )
        self.assertEqual(decide_what_to_pickup(ag), [])

    def test_7_leave_minetown_hallucinating_does_not_leave_elbereth_or_ping_pong_main_dungeon(self):
        lv = SimpleNamespace(
            dungeon_number=Level.DUNGEONS_OF_DOOM,
            level_number=2,
            key=lambda: (0, 2),
            objects=np.zeros((21, 79), dtype=np.int16),
            shop=np.zeros((21, 79), dtype=bool),
            shop_interior=np.zeros((21, 79), dtype=bool),
            altars={(5, 5)},
        )
        ag = SimpleNamespace(
            current_level=lambda: lv,
            global_logic=SimpleNamespace(minetown_level=None),
            character=SimpleNamespace(prop=SimpleNamespace(hallu=True)),
            blstats=SimpleNamespace(y=10, x=10, hitpoints=50, max_hitpoints=50, time=5000),
            inventory=SimpleNamespace(engraving_below_me='Elbereth'),
        )
        dl = object.__new__(DiveLogic)
        dl.agent = ag
        # Standing on intact Elbereth outside shop on Main Dungeon -> must NOT leave Elbereth
        self.assertFalse(dl.leave_minetown_hallucinating().check_condition())
        # Already left (0, 2) during this hallucination spell -> must NOT ping-pong
        ag.inventory.engraving_below_me = ''
        dl._hallu_left_levels = {(0, 2)}
        self.assertFalse(dl.leave_minetown_hallucinating().check_condition())

    def test_8_conflict_ring_off_removes_stale_unidentified_ring_near_shop_or_temple_not_empty_altar(self):
        lv = SimpleNamespace(
            key=lambda: (0, 9),
            shop=np.zeros((21, 79), dtype=bool),
            altars={(8, 12)},
        )
        ring = SimpleNamespace(
            category=nh.RING_CLASS,
            equipped=True,
            status=Item.UNCURSED,
            is_unambiguous=lambda: False,
            objs=[SimpleNamespace(name='conflict'), SimpleNamespace(name='adornment')],
            glyphs=[1234],
            text='an uncursed agate ring (on right hand)',
        )
        import contextlib
        ag = SimpleNamespace(
            env=SimpleNamespace(debug_log=lambda *a, **kw: contextlib.nullcontext()),
            current_level=lambda: lv,
            blstats=SimpleNamespace(y=8, x=10, time=5368),
            inventory=SimpleNamespace(items=[ring]),
            get_visible_monsters=lambda: [],
            monster_tracker=SimpleNamespace(peaceful_monster_mask=np.zeros((21, 79), dtype=bool)),
            glyphs=np.zeros((21, 79), dtype=np.int16),
            message='',
        )
        gl = object.__new__(GlobalLogic)
        gl.agent = ag
        gl._ring_trial = None  # expired 1,800 turns ago (like s979000536!)
        gl._ring_trial_t = 3503
        removed = []
        gl._remove_ring = lambda r, reason: removed.append((r, reason))
        # Empty dungeon altar (no priest seen) -> MUST NOT churn ring!
        self.assertFalse(gl.conflict_ring_off().check_condition())
        # Real temple (visible peaceful priest on peaceful_monster_mask even when get_visible_monsters() == [])
        from autoascend.glyph import MON
        pm = np.zeros((21, 79), dtype=bool)
        pm[8, 12] = True
        ag.monster_tracker = SimpleNamespace(peaceful_monster_mask=pm)
        ag.glyphs[8, 12] = MON.from_name('aligned priest')
        strat = gl.conflict_ring_off()
        self.assertTrue(strat.check_condition())
        strat.run()
        self.assertEqual(len(removed), 1)
        self.assertIs(removed[0][0], ring)
        self.assertIn((0, 9), gl._priest_levels)


if __name__ == '__main__':
    unittest.main()
