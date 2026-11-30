"""Unit tests for Package 24 promoted 30.0% Sokoban champion stack."""
import json
import types
import unittest
from unittest import mock

import numpy as np
from nle import nethack as nh

from autoascend import adopted_defaults, jf_config
from autoascend.door_reach import enforce_zoo_entry
from autoascend.glyph import G, Hunger, SS
from autoascend.global_logic import GlobalLogic
from autoascend.item import Item
from autoascend.level import Level


class TestPkg24PromotedDefaults(unittest.TestCase):
    def test_adopted_defaults_and_jf_config_in_sync(self):
        cfg = json.loads(adopted_defaults.ADOPTED_CFG)
        self.assertEqual(adopted_defaults.ADOPTED_ENV.get('JF_SKILL_PRIO'), '1')
        self.assertEqual(adopted_defaults.ADOPTED_ENV.get('JF_SOKO_KILL2'), '1')
        self.assertEqual(adopted_defaults.ADOPTED_ENV.get('JF_FAST_TRAIN'), '1')
        self.assertEqual(adopted_defaults.ADOPTED_ENV.get('JF_ARMOR_RISK'), '1')
        expected = {
            'DIVE_FAINT_PRAYER_GAP': 900,
            'DIVE_WEAK_PRAYER_GAP': 1000,
            'TOUR_FAINT_PRAYER_GAP': 900,
            'TOUR_WEAK_PRAYER_GAP': 1000,
            'SOKO_WAND_CONSERVE_V1': False,
            'ITEM_USE_V3': True,
            'OUTLOOK_HEAL': True,
            'SOKO_PRE_ELBERETH': True,
            'SOKO_PRE_ELBERETH_TURBO_V1': True,
            'SOKO_RESCUE_AND_COMBAT_V3': True,
            'ELB_STEP_ENGRAVE': True,
            'SOKO_LIGHTNING_RETREAT': True,
            'MAIN_SCARE': True,
            'SPORE_SELF_BLAST_GUARD': True,
            'COMBAT_WAND_BOOST_V2': True,
            'SOKO_EARTH_REPAIR': True,
            'SOKO_TABLE_EXHAUST_RECOVER': True,
            'SOKO_LOCAL_ROCKS': True,
            'SOKO_OBSERVED_AMMO': True,
            'SOKO_ZOO_CHOKE_HOLD_V1': True,
            'UNIHORN_UNID_OK_V1': True,
            'SOKO_HALLU_FIX_V1': True,
            'SOKO_LIGHTNING_RETREAT_V2': True,
            'SOKO_41_SAFE_RETREAT_V1': True,
            'SOKO_DROP_RESCUE_V6': True,
            'SOKO_AVOID_PINNED_V1': True,
            'SOKO_41_NO_BUDGET_QUIT_V1': True,
            'FIND_SOKO_NO_QUIT_V1': True,
            'SOKO_ZOO_PERM_ELB_BEHIND_V1': True,
            'SOKO_ZOO_PREP_V1': True,
            'SOKO_RAY_RETREAT_V3': True,
            'SOKO_41_KILLER_WAND_V1': True,
        }
        for k, v in expected.items():
            self.assertEqual(cfg.get(k), v, f'ADOPTED_CFG mismatch for {k}')
            self.assertEqual(getattr(jf_config, k), v, f'jf_config mismatch for {k}')


class TestPkg24ZooSanctuaryAndBudget(unittest.TestCase):
    def test_perm_elb_behind_engraves_corner_not_doorway(self):
        lv = types.SimpleNamespace(
            key=lambda: (4, 1),
            objects=np.full((21, 80), SS.S_room, dtype=np.int16),
            walkable=np.ones((21, 80), dtype=bool),
        )
        wand_dig = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='an uncursed wand of digging',
            object=types.SimpleNamespace(name='digging'),
            is_wand=lambda: True, is_unambiguous=lambda: True,
            status=Item.UNCURSED, comment='', uses=None, shop_status=0,
            container=None, equipped=False,
        )
        inv_items = mock.MagicMock()
        inv_items.__iter__ = lambda self_: iter([wand_dig])
        inv_items.update = mock.MagicMock()
        inv_items.main_hand = None

        engrave_positions = []
        agent = types.SimpleNamespace(
            blstats=types.SimpleNamespace(y=16, x=50, hitpoints=100, max_hitpoints=100,
                                          hunger_state=Hunger.NOT_HUNGRY, time=5000, carrying_capacity=0),
            current_level=lambda: lv,
            global_logic=types.SimpleNamespace(_bh_tags={(4, 1): 'soko-4a'}, _zoo_wait=0),
            character=types.SimpleNamespace(prop=types.SimpleNamespace(
                blind=False, polymorph=False, hallu=False, confusion=False, stun=False)),
            monster_tracker=types.SimpleNamespace(monster_mask=np.zeros((21, 80), dtype=bool)),
            inventory=types.SimpleNamespace(
                items=inv_items,
                engraving_below_me='',
                is_known_empty=lambda _i: False,
            ),
            is_safe_to_pray=lambda _g: True,
            hands_welded=lambda: False,
            hostile_near=lambda _r=2: False,
            can_engrave=lambda: True,
            log=lambda _m: None,
            calc_direction=lambda y0, x0, y1, x1: ('n' if y1 < y0 else 's'),
        )

        def _move(d):
            if d == 'n':
                agent.blstats.y -= 1
            elif d == 's':
                agent.blstats.y += 1

        def _engrave(text):
            engrave_positions.append((agent.blstats.y, agent.blstats.x, text))
            agent.inventory.engraving_below_me = text

        agent.move = _move
        agent.engrave = _engrave

        with mock.patch.object(jf_config, 'SOKO_DIAGONAL_DOORS', True), \
             mock.patch.object(jf_config, 'SOKO_ZOO_READY', True), \
             mock.patch.object(jf_config, 'SOKO_ZOO_PREP_V1', True), \
             mock.patch.object(jf_config, 'SOKO_ZOO_PERM_ELB_BEHIND_V1', True), \
             mock.patch.object(jf_config, 'SOKO_ZOO_PERM_ELB_V1', False):
            enforce_zoo_entry(agent, (16, 49), 'open')

        self.assertEqual(engrave_positions, [(15, 50, 'Elbereth')])
        self.assertEqual(getattr(agent, '_zoo_sanctuary_pos', None), (15, 50))
        self.assertEqual((agent.blstats.y, agent.blstats.x), (16, 50))

    def test_bt_strike_excludes_wand_of_digging(self):
        gl = object.__new__(GlobalLogic)
        w_dig = types.SimpleNamespace(
            is_wand=lambda: True, is_unambiguous=lambda: True,
            object=types.SimpleNamespace(name='digging'),
            status=Item.UNCURSED, comment='',
        )
        w_str = types.SimpleNamespace(
            is_wand=lambda: True, is_unambiguous=lambda: True,
            object=types.SimpleNamespace(name='striking'),
            status=Item.UNCURSED, comment='',
        )
        gl.agent = types.SimpleNamespace(
            hands_welded=lambda: False,
            inventory=types.SimpleNamespace(items=[w_dig], is_known_empty=lambda _i: False),
        )
        self.assertIsNone(gl._bt_strike())
        gl.agent.inventory.items = [w_dig, w_str]
        self.assertIs(gl._bt_strike(), w_str)

    def test_soko_budget_no_quit_across_sokoban_floors(self):
        gl = object.__new__(GlobalLogic)
        lv = types.SimpleNamespace(dungeon_number=Level.SOKOBAN, key=lambda: (4, 2))
        gl.agent = types.SimpleNamespace(
            current_level=lambda: lv,
            blstats=types.SimpleNamespace(time=20000),
            _soko_top_solved=lambda: False,
        )
        with mock.patch.object(jf_config, 'SOKO_41_NO_BUDGET_QUIT_V1', True):
            self.assertFalse(gl._soko_budget_expired(12000))  # 8k elapsed < 30k cap
            self.assertFalse(gl._soko_budget_expired(0))      # 20k elapsed < 30k cap
            gl.agent.blstats.time = 35000
            self.assertTrue(gl._soko_budget_expired(0))       # 35k > 30k cap


if __name__ == '__main__':
    unittest.main()
