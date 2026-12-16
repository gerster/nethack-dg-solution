"""Unit tests for Wave 2 (SOKO_DROP_ELIM_V9) failure-path Sokoban prize & drop rescue fixes."""
import types
import unittest

import numpy as np
import nle.nethack as nh

from autoascend import jf_config
from autoascend.global_logic import GlobalLogic
from autoascend.glyph import Hunger
from autoascend.level import Level


class _FakeInv(list):
    def __init__(self, items=()):
        super().__init__(items)
        self.off_hand = None
        self.items_below_me = []

    def update(self, force=False):
        pass


class _FakeInventoryMgr:
    def __init__(self, items=(), below=()):
        self.items = _FakeInv(items)
        self.items_below_me = list(below)
        self.picked = []
        self.moved = []

    def get_items_below_me(self):
        return self.items_below_me

    def pickup(self, items):
        self.picked.append(items)

    def move_to_inventory(self, item):
        self.moved.append(item)
        self.items.append(item)
        return item

    def is_known_empty(self, item):
        return False


class _FakeLevel:
    def __init__(self, dnum=Level.SOKOBAN, dlev=1, h=21, w=79):
        self.dungeon_number = dnum
        self.level_number = dlev
        self.walkable = np.ones((h, w), dtype=bool)
        self.objects = np.full((h, w), -1, dtype=np.int16)
        self.items = np.empty((h, w), dtype=object)
        for y in range(h):
            for x in range(w):
                self.items[y, x] = []
        self.shop = np.zeros((h, w), dtype=bool)
        self.shop_interior = np.zeros((h, w), dtype=bool)
        self.forbidden = np.zeros((h, w), dtype=bool)
        self.petrify_until = np.zeros((h, w), dtype=int)
        self.intact_doors = np.zeros((h, w), dtype=bool)

    def key(self):
        return (self.dungeon_number, self.level_number)


class TestSokoDropElimV9(unittest.TestCase):
    def setUp(self):
        self._orig_v9 = jf_config.SOKO_DROP_ELIM_V9
        jf_config.SOKO_DROP_ELIM_V9 = True

    def tearDown(self):
        jf_config.SOKO_DROP_ELIM_V9 = self._orig_v9

    def test_prize_sweep_defers_blocked_target_instead_of_blacklisting_at_26(self):
        lv = _FakeLevel(Level.SOKOBAN, 1)
        am_obj = types.SimpleNamespace(name='amulet of reflection')
        am = types.SimpleNamespace(
            text='an amulet of reflection',
            shop_status=0,
            object=am_obj,
            objs=[am_obj],
            is_unambiguous=lambda: True,
        )
        lv.items[10, 50] = [am]

        bl = types.SimpleNamespace(
            y=10, x=45, time=5000, hitpoints=100, max_hitpoints=100, hunger_state=Hunger.NOT_HUNGRY
        )
        bfs_arr = np.full((21, 79), -1, dtype=int)
        bfs_arr[10, 50] = 5
        logs = []
        ag = types.SimpleNamespace(
            blstats=bl,
            glyphs=np.zeros((21, 79), dtype=np.int16),
            inventory=_FakeInventoryMgr(),
            bfs=lambda: bfs_arr,
            go_to=lambda y, x: None,
            search=lambda n=1: None,
            log=lambda m: logs.append(m),
        )
        gl = object.__new__(GlobalLogic)
        gl.agent = ag
        gl._soko_over_budget = lambda: False

        # Simulate 25 failed attempts to walk to (10, 50) (blocked by zoo monsters).
        for i in range(25):
            bl.time = 5000 + i
            self.assertTrue(gl._soko_prize_floor_sweep(lv))
        # Must NOT permanently blacklist (10, 50) in done at 25 tries!
        self.assertNotIn((10, 50), gl._soko_sweep_done)
        self.assertGreater(gl._soko_sweep_cd[(10, 50)], 5024)

        # Once cooldown passes and hero reaches (10, 50), it picks up the prize and marks done.
        bl.time = 5060
        bl.y, bl.x = 10, 50
        ag.inventory.items_below_me = [am]
        self.assertTrue(gl._soko_prize_floor_sweep(lv))
        self.assertIn((10, 50), gl._soko_sweep_done)
        self.assertEqual(len(ag.inventory.picked), 1)

    def test_prize_sweep_scans_object_pile_when_no_visible_prize_glyph(self):
        lv = _FakeLevel(Level.SOKOBAN, 1)
        dagger = types.SimpleNamespace(text='a dagger', shop_status=0, objs=[], is_unambiguous=lambda: False)
        lv.items[12, 42] = [dagger]
        bl = types.SimpleNamespace(
            y=12, x=40, time=5000, hitpoints=100, max_hitpoints=100, hunger_state=Hunger.NOT_HUNGRY
        )
        bfs_arr = np.full((21, 79), -1, dtype=int)
        bfs_arr[12, 42] = 2
        moved_to = []
        ag = types.SimpleNamespace(
            blstats=bl,
            glyphs=np.zeros((21, 79), dtype=np.int16),
            inventory=_FakeInventoryMgr(),
            bfs=lambda: bfs_arr,
            go_to=lambda y, x: moved_to.append((y, x)),
            search=lambda n=1: None,
            log=lambda m: None,
        )
        gl = object.__new__(GlobalLogic)
        gl.agent = ag
        gl._soko_over_budget = lambda: False

        self.assertTrue(gl._soko_prize_floor_sweep(lv))
        self.assertEqual(moved_to, [(12, 42)])


if __name__ == '__main__':
    unittest.main()
