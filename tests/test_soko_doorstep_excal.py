import types
import unittest
import numpy as np

from autoascend import jf_config
from autoascend.character import Character
from autoascend.glyph import G, Hunger
from autoascend.global_logic import GlobalLogic
from autoascend.item.inventory import Inventory, Item
from autoascend.level import Level


class _StubLevel:
    def __init__(self, dnum, dlev, fountains=()):
        self.dungeon_number = dnum
        self.level_number = dlev
        self.objects = np.zeros((21, 80), dtype=np.int16)
        for y, x in fountains:
            self.objects[y, x] = next(iter(G.FOUNTAIN))

    def key(self):
        return (self.dungeon_number, self.level_number)


class TestSokoDoorstepExcal(unittest.TestCase):
    def _make_gl(self, *, cur_lv, levels, has_plain_ls=True, safe=True, path_ok=True,
                 oracle_level=None, t=15000, xl=8, hunger=1, pf=False):
        gl = object.__new__(GlobalLogic)
        gl.oracle_level = oracle_level
        gl._excalibur_swords = lambda: ([object()] if has_plain_ls else [])
        gl._safe_to_dip = lambda: safe

        bl = types.SimpleNamespace(
            time=t, experience_level=xl, hunger_state=hunger, depth=cur_lv.level_number,
            hitpoints=80, max_hitpoints=80, y=5, x=5,
        )
        prop = types.SimpleNamespace(polymorph=False)
        char = types.SimpleNamespace(alignment=Character.LAWFUL, prop=prop)
        expl = types.SimpleNamespace(
            get_path_to_level=lambda dn, dl: ([('up',)] if path_ok else None),
        )
        agent = types.SimpleNamespace(
            blstats=bl, character=char, levels=levels, prayer_failed=pf,
            current_level=lambda: cur_lv,
            bfs=lambda: np.zeros((21, 80), dtype=np.int64),
            exploration=expl,
            log=lambda _m: None,
            hostile_near=lambda _r: False,
        )
        gl.agent = agent
        return gl

    def test_zero_churn_when_already_has_excalibur(self):
        lv7 = _StubLevel(Level.DUNGEONS_OF_DOOM, 7, fountains=[(5, 10)])
        lv8 = _StubLevel(Level.DUNGEONS_OF_DOOM, 8)
        gl = self._make_gl(cur_lv=lv8, levels={lv7.key(): lv7, lv8.key(): lv8}, has_plain_ls=False)
        self.assertFalse(gl._try_start_doorstep_excal(lv8))
        self.assertFalse(gl._doorstep_excal_active_now())

    def test_target_priority_current_then_known_then_oracle(self):
        lv6 = _StubLevel(Level.DUNGEONS_OF_DOOM, 6)
        lv7 = _StubLevel(Level.DUNGEONS_OF_DOOM, 7, fountains=[(5, 10)])
        lv8 = _StubLevel(Level.DUNGEONS_OF_DOOM, 8)
        gl = self._make_gl(cur_lv=lv8, levels={lv6.key(): lv6, lv7.key(): lv7, lv8.key(): lv8}, oracle_level=lv7.key())
        self.assertTrue(gl._try_start_doorstep_excal(lv8))
        self.assertEqual(gl._doorstep_excal_next_target(), (lv7.key(), False))

        # Without known fountains, falls back to Oracle (entry_d - 1)
        lv7_empty = _StubLevel(Level.DUNGEONS_OF_DOOM, 7)
        gl2 = self._make_gl(cur_lv=lv8, levels={lv7_empty.key(): lv7_empty, lv8.key(): lv8}, oracle_level=None)
        self.assertTrue(gl2._try_start_doorstep_excal(lv8))
        self.assertEqual(gl2._doorstep_excal_next_target(), (lv7_empty.key(), True))

    def test_tolerates_transient_blocked_path_and_demon_vigil(self):
        lv7 = _StubLevel(Level.DUNGEONS_OF_DOOM, 7, fountains=[(5, 10)])
        lv8 = _StubLevel(Level.DUNGEONS_OF_DOOM, 8)
        gl = self._make_gl(cur_lv=lv8, levels={lv7.key(): lv7, lv8.key(): lv8}, safe=True, path_ok=True, t=15000)
        self.assertTrue(gl._try_start_doorstep_excal(lv8))
        # Transient 1-turn blocked stairs should NOT abort
        gl.agent.exploration.get_path_to_level = lambda dn, dl: None
        gl.agent.blstats.time = 15020
        self.assertTrue(gl._doorstep_excal_active_now())
        # Sustained >140t (V3) / >80t (V1) blocked stairs DOES abort cleanly
        gl.agent.blstats.time = 15170
        self.assertFalse(gl._doorstep_excal_active_now())
        self.assertTrue(gl._doorstep_excal_done)

    def test_unsafe_wait_cap_outlasts_200t_demon_vigil(self):
        lv7 = _StubLevel(Level.DUNGEONS_OF_DOOM, 7, fountains=[(5, 10)])
        lv8 = _StubLevel(Level.DUNGEONS_OF_DOOM, 8)
        gl = self._make_gl(cur_lv=lv8, levels={lv7.key(): lv7, lv8.key(): lv8}, safe=False, path_ok=True, t=15000)
        self.assertTrue(gl._try_start_doorstep_excal(lv8))
        gl.agent.blstats.time = 15000
        self.assertTrue(gl._doorstep_excal_active_now())
        gl.agent.blstats.time = 15210
        self.assertTrue(gl._doorstep_excal_active_now())
        gl.agent.blstats.time = 15245
        self.assertFalse(gl._doorstep_excal_active_now())

    def test_spare_for_gold_never_sells_excalibur_or_mjollnir(self):
        from nle import nethack as nh
        inv = object.__new__(Inventory)
        excal = types.SimpleNamespace(
            equipped=False, shop_status=Item.NOT_SHOP, status=Item.BLESSED,
            category=nh.WEAPON_CLASS, text='the blessed rustproof +1 Excalibur',
            object=types.SimpleNamespace(name='long sword', sub=0),
            is_unambiguous=lambda: True, unit_weight=lambda: 40,
        )
        mjol = types.SimpleNamespace(
            equipped=True, shop_status=Item.NOT_SHOP, status=Item.UNCURSED,
            category=nh.WEAPON_CLASS, text='an uncursed war hammer named Mjollnir',
            object=types.SimpleNamespace(name='war hammer', sub=0),
            is_unambiguous=lambda: True, unit_weight=lambda: 50,
        )
        axe = types.SimpleNamespace(
            equipped=False, shop_status=Item.NOT_SHOP, status=Item.UNCURSED,
            category=nh.WEAPON_CLASS, text='an uncursed battle-axe',
            object=types.SimpleNamespace(name='battle-axe', sub=0),
            is_unambiguous=lambda: True, unit_weight=lambda: 120,
        )
        inv.items = [mjol, excal, axe]
        inv.get_best_melee_weapon = lambda: mjol
        old = jf_config.SOKO_DOORSTEP_EXCAL_V1
        try:
            jf_config.SOKO_DOORSTEP_EXCAL_V1 = True
            sold = inv._spare_for_gold()
            self.assertEqual([i.text for i in sold], ['an uncursed battle-axe'])
        finally:
            jf_config.SOKO_DOORSTEP_EXCAL_V1 = old


if __name__ == '__main__':
    unittest.main()
