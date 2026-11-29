"""Unit tests for SOKO_41_PRIZE_AND_RESCUE_V1 (0-bit leakage, pure public state)."""
import types
import unittest
from unittest import mock

import numpy as np
from nle import nethack as nh

from autoascend import jf_config
from autoascend.glyph import G, Hunger
from autoascend.global_logic import GlobalLogic, Milestone
from autoascend.item import Item
from autoascend.level import Level
from autoascend.soko_observed_ammo import ObservedAmmoPreparation


def _make_mock_item(text, obj_name=None, category=nh.AMULET_CLASS, unambiguous=True,
                    status=Item.UNCURSED, shop_status=Item.NOT_SHOP, is_wand=False,
                    objs=None):
    it = mock.MagicMock()
    it.text = text
    it.category = category
    it.status = status
    it.shop_status = shop_status
    it.comment = ''
    it.is_unambiguous.return_value = unambiguous
    it.is_wand.return_value = is_wand
    if obj_name is not None:
        obj = mock.MagicMock()
        obj.name = obj_name
        it.object = obj
        it.objs = objs if objs is not None else [obj]
    else:
        it.objs = objs or []
    return it


class TestSoko41PrizeAndRescueV1(unittest.TestCase):
    def setUp(self):
        self._orig_flag = jf_config.SOKO_41_PRIZE_AND_RESCUE_V1
        jf_config.SOKO_41_PRIZE_AND_RESCUE_V1 = True

    def tearDown(self):
        jf_config.SOKO_41_PRIZE_AND_RESCUE_V1 = self._orig_flag

    def test_tour_stalled_resets_on_solved_41_progress(self):
        gl = object.__new__(GlobalLogic)
        gl.milestone = Milestone.SOLVE_SOKOBAN
        gl._stall_anchor = ((Level.SOKOBAN, 1), (15, 44), 1000, Milestone.SOLVE_SOKOBAN)
        gl._soko_last_push_t = 0
        gl._bh_prize_walked = {(42, 14)}
        gl._zoo_wait = 0
        gl._stall_41_walked_n = 0
        gl._stall_41_zoo_wait = 0

        lv = mock.MagicMock()
        lv.key.return_value = (Level.SOKOBAN, 1)
        ag = mock.MagicMock()
        ag.blstats = types.SimpleNamespace(time=2600, y=15, x=44)
        ag._last_kill_t = 2500
        ag.current_level.return_value = lv
        gl.agent = ag
        gl._soko_puzzle_open = mock.MagicMock(return_value=False)
        gl._soko_prize_below = mock.MagicMock(return_value=[])

        # Recent kill on solved 4:1 resets stall anchor
        self.assertFalse(gl._tour_stalled())
        self.assertIsNone(gl._stall_anchor)

        # Even without recent kill, prize underfoot prevents stall
        ag._last_kill_t = 0
        gl._stall_anchor = ((Level.SOKOBAN, 1), (15, 44), 1000, Milestone.SOLVE_SOKOBAN)
        gl._soko_prize_below.return_value = [_make_mock_item('an octagonal amulet', 'amulet of reflection')]
        self.assertFalse(gl._tour_stalled())
        self.assertIsNone(gl._stall_anchor)

        # Solved 4:1 uses 2500t threshold (does not stall at 1600t)
        gl._soko_prize_below.return_value = []
        gl._stall_41_walked_n = 1
        gl._stall_anchor = ((Level.SOKOBAN, 1), (15, 44), 1000, Milestone.SOLVE_SOKOBAN)
        ag.blstats.time = 2600
        self.assertFalse(gl._tour_stalled())
        ag.blstats.time = 3500
        self.assertTrue(gl._tour_stalled())

    def test_prize_floor_sweep_scans_remembered_lv_items(self):
        gl = object.__new__(GlobalLogic)
        lv = mock.MagicMock()
        lv.key.return_value = (Level.SOKOBAN, 1)
        H, W = 21, 80
        lv.objects = np.full((H, W), 2359, dtype=np.int32)
        lv.walkable = np.ones((H, W), dtype=bool)
        lv.items = np.empty((H, W), dtype=object)
        for y in range(H):
            for x in range(W):
                lv.items[y, x] = []
        # Buried unknown amulet under a ring (glyph on board is ring/floor, not amulet!)
        buried_amulet = _make_mock_item('an octagonal amulet', unambiguous=False)
        known_non_prize = _make_mock_item('a bag of tricks', obj_name='bag of tricks',
                                          category=nh.TOOL_CLASS, unambiguous=True)
        lv.items[16, 49] = [buried_amulet]
        lv.items[14, 45] = [known_non_prize]

        ag = mock.MagicMock()
        ag.blstats = types.SimpleNamespace(time=5000, y=15, x=45, hitpoints=90, max_hitpoints=90,
                                           hunger_state=Hunger.NOT_HUNGRY)
        ag.glyphs = np.full((H, W), 2359, dtype=np.int32)
        bfs = np.full((H, W), 5, dtype=np.int32)
        bfs[15, 45] = 0
        ag.bfs.return_value = bfs
        gl.agent = ag
        gl._soko_over_budget = mock.MagicMock(return_value=False)

        self.assertTrue(gl._soko_prize_floor_sweep(lv))
        ag.go_to.assert_called_once_with(16, 49)

    def test_bt_strike_selects_uncursed_nonempty_striking_wand(self):
        gl = object.__new__(GlobalLogic)
        ag = mock.MagicMock()
        ag.hands_welded.return_value = False
        empty_w = _make_mock_item('a wand of striking', 'striking', nh.WAND_CLASS, True, is_wand=True)
        good_w = _make_mock_item('a wand of striking', 'striking', nh.WAND_CLASS, True, is_wand=True)
        ag.inventory.items = [empty_w, good_w]
        ag.inventory.is_known_empty.side_effect = lambda i: i is empty_w
        gl.agent = ag
        self.assertIs(gl._bt_strike(), good_w)

    def test_observed_ammo_burden_limit_scoped_to_41(self):
        prep = ObservedAmmoPreparation(mock.MagicMock())
        self.assertEqual(prep.burden_limit({'last_resort': True, 'level': [4, 1], 'baseline_burden': 0}), 1)
        self.assertEqual(prep.burden_limit({'last_resort': True, 'level': [4, 3], 'baseline_burden': 0}), 0)
        self.assertEqual(prep.burden_limit({'last_resort': False, 'level': [4, 1], 'baseline_burden': 0}), 0)

    def test_weight_audit_works_with_inventory_items_and_sets_cap_bound(self):
        from autoascend.agent import Agent
        from autoascend.item.inventory_items import InventoryItems
        ag = object.__new__(Agent)
        inv_items = InventoryItems(ag)
        it = mock.MagicMock()
        it.weight.return_value = 904
        it.text = 'heavy pack'
        inv_items.all_items = [it]
        inv_items.total_weight = 904
        ag.inventory = types.SimpleNamespace(items=inv_items)
        ag.character = types.SimpleNamespace(
            carrying_capacity=925,
            prop=types.SimpleNamespace(polymorph=False),
            wounded_legs=False,
        )
        ag.blstats = types.SimpleNamespace(carrying_capacity=1, time=8329)
        ag.last_observation = {'inv_letters': np.array([97, 0, 0], dtype=np.int32)}
        ag._cap_raw = 925
        ag.log = mock.MagicMock()
        ag._weight_audit()
        self.assertEqual(ag._cap_bound, (903, 8429))
        ag.log.assert_called_once()


if __name__ == '__main__':
    unittest.main()
