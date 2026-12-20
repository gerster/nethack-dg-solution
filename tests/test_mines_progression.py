"""Unit tests for autoascend/mines_progression.py (MINES_COMPETENCY_V1 & MINETOWN_EARLY_PROG_V1)."""
from __future__ import annotations

import contextlib
import types
import unittest
from unittest.mock import patch

import numpy as np
from nle import nethack as nh

from autoascend import jf_config
from autoascend.agent import Agent
from autoascend.character import Character
from autoascend.glyph import C, G, Hunger, MON, SS
from autoascend.item import Item
from autoascend.level import Level
from autoascend.mines_progression import (
    MinesProgressionController,
    is_item_lit,
    is_lamp_item,
    lamp_priority_key,
)


def _make_mock_gl(dnum=Level.GNOMISH_MINES, dlvl=3, turn=1000, xl=5, hp=50, hpmax=50, gold=500, tol=20):
    lv = Level(dnum, dlvl)
    lv.walkable[:] = True
    lv.seen[:] = True

    agent = types.SimpleNamespace()
    agent.agent = agent
    agent.env = types.SimpleNamespace(_noop_debug=True, debug_log=lambda *a, **k: contextlib.nullcontext())
    agent.blstats = types.SimpleNamespace(
        time=turn,
        experience_level=xl,
        armor_class=2,
        hitpoints=hp,
        max_hitpoints=hpmax,
        gold=gold,
        hunger_state=Hunger.NOT_HUNGRY,
        y=5,
        x=10,
        depth=dlvl,
        dungeon_number=dnum,
    )
    bl_arr = np.zeros(27, dtype=np.int64)
    agent.last_observation = {'blstats': bl_arr}
    agent.character = types.SimpleNamespace(
        alignment=Character.LAWFUL,
        prop=types.SimpleNamespace(hallu=False, blind=False, polymorph=False),
    )
    agent.glyphs = np.full((C.SIZE_Y, C.SIZE_X), SS.S_room, dtype=np.int16)
    agent.monster_tracker = types.SimpleNamespace(
        peaceful_monster_mask=np.zeros((C.SIZE_Y, C.SIZE_X), dtype=bool)
    )
    agent.prayer_failed = False
    agent.in_atom_operation = False
    agent.hands_welded = lambda: False
    agent.inventory = types.SimpleNamespace(
        items=[],
        _dig_stash=None,
        carried_nutrition=lambda: 900,
        buy_food=lambda: types.SimpleNamespace(check_condition=lambda: False),
        buy_shop_gear=lambda: types.SimpleNamespace(check_condition=lambda: False),
    )
    agent.current_level = lambda: lv
    agent.get_visible_monsters = lambda: []
    agent.bfs = lambda: np.zeros((C.SIZE_Y, C.SIZE_X), dtype=np.int32)
    agent.hostile_near = lambda r=4: False
    agent.is_safe_to_pray = lambda g=500: True
    agent.buy_protection = lambda: types.SimpleNamespace(check_condition=lambda: False)
    agent.logs = []
    agent.log = lambda msg: agent.logs.append(str(msg))

    from autoascend.global_logic import Milestone
    gl = types.SimpleNamespace(
        agent=agent,
        milestone=Milestone.FIND_MINETOWN,
        minetown_level=None,
        dive=types.SimpleNamespace(turns_on_level=lambda: tol),
    )
    agent.global_logic = gl
    return gl, agent, lv


def _make_item(cat, name, status=Item.UNCURSED, text=None, count=1, shop_status=Item.NOT_SHOP):
    obj = types.SimpleNamespace(name=name)
    return types.SimpleNamespace(
        category=cat,
        objs=[obj],
        object=obj,
        is_unambiguous=lambda: True,
        status=status,
        text=text or f'an uncursed {name}',
        count=count,
        shop_status=shop_status,
        can_be_dropped_from_inventory=lambda: True,
    )


class TestMinesProgression(unittest.TestCase):
    def test_minetown_and_orcish_town_detection(self):
        gl, agent, lv = _make_mock_gl(Level.GNOMISH_MINES, 3, turn=1000)
        ctrl = MinesProgressionController(gl)
        door_g = next(iter(G.DOOR_CLOSED))
        lv.objects[5, 5] = door_g
        lv.objects[5, 8] = door_g
        lv.altars[(6, 6)] = Character.UNALIGNED

        with patch.object(jf_config, 'MINETOWN_EARLY_PROG_V1', True):
            ctrl.on_step_update()
            self.assertEqual(gl.minetown_level, (Level.GNOMISH_MINES, 3))
            self.assertTrue(ctrl.is_orcish_town)
            self.assertFalse(ctrl.minetown_visit_complete())
            agent.blstats.time = 1000 + jf_config.MINES_ORCISH_TURNS + 10
            self.assertTrue(ctrl.minetown_visit_complete())
            self.assertEqual(ctrl.mines_bail_reason, 'orcish_budget')

    def test_regular_minetown_latch_and_complete(self):
        gl, agent, lv = _make_mock_gl(Level.GNOMISH_MINES, 4, turn=1200)
        ctrl = MinesProgressionController(gl)
        shk_g = next(iter(G.SHOPKEEPER))
        agent.glyphs[5, 11] = shk_g
        agent.monster_tracker.peaceful_monster_mask[5, 11] = True
        lv.altars[(6, 12)] = Character.LAWFUL

        with patch.object(jf_config, 'MINETOWN_EARLY_PROG_V1', True):
            ctrl.on_step_update()
            self.assertEqual(gl.minetown_level, (Level.GNOMISH_MINES, 4))
            self.assertFalse(ctrl.is_orcish_town)
            self.assertTrue(ctrl.saw_regular_town)
            # Even after shopkeeper walks out of LOS, saw_regular_town stays latched!
            agent.glyphs[5, 11] = SS.S_room
            agent.monster_tracker.peaceful_monster_mask[5, 11] = False
            ctrl.on_step_update()
            self.assertFalse(ctrl.is_orcish_town)
            self.assertTrue(ctrl.block_down_stairs())
            self.assertFalse(ctrl.homebound_override((Level.GNOMISH_MINES, 4)))
            agent.blstats.time = 1450
            self.assertTrue(ctrl.minetown_visit_complete())
            self.assertEqual(ctrl.mines_bail_reason, 'minetown_complete')

    def test_block_down_stairs_on_mines3_before_checked_and_always_on_mines4(self):
        gl, agent, lv = _make_mock_gl(Level.GNOMISH_MINES, 3, turn=1000)
        ctrl = MinesProgressionController(gl)
        with patch.object(jf_config, 'MINETOWN_EARLY_PROG_V1', True):
            self.assertTrue(ctrl.block_down_stairs())
            ctrl.m3_checked = True
            self.assertFalse(ctrl.block_down_stairs())
            lv.level_number = 4
            self.assertTrue(ctrl.block_down_stairs())

    def test_lamp_helpers_and_dark_check(self):
        oil = _make_item(nh.TOOL_CLASS, 'oil lamp', text='an uncursed oil lamp')
        magic = _make_item(nh.TOOL_CLASS, 'magic lamp', status=Item.BLESSED, text='a blessed magic lamp (lit)')
        self.assertTrue(is_lamp_item(oil))
        self.assertTrue(is_lamp_item(magic))
        self.assertFalse(is_item_lit(oil))
        self.assertTrue(is_item_lit(magic))
        self.assertGreater(lamp_priority_key(magic), lamp_priority_key(oil))

    def test_standalone_lamp_skips_brief_m1_stair_test_and_lights_when_staying(self):
        # On a brief (<10t) Mines 1 stair-test under standalone MINES_COMPETENCY_V1, do NOT burn turns lighting a lamp.
        gl, agent, lv = _make_mock_gl(Level.GNOMISH_MINES, 1, turn=5000, tol=2)
        agent.glyphs[:] = SS.S_darkroom
        lv.seen[:] = False
        lv.seen[5, 10] = True
        agent.inventory.items = [_make_item(nh.TOOL_CLASS, 'oil lamp', text='an uncursed oil lamp')]
        ctrl = MinesProgressionController(gl)
        with patch.object(jf_config, 'MINETOWN_EARLY_PROG_V1', False), \
                patch.object(jf_config, 'MINES_COMPETENCY_V1', True):
            self.assertFalse(ctrl.is_mines_trip_active())
            self.assertTrue(ctrl.lamp_active_now())
            self.assertFalse(ctrl.manage_lamp().check_condition())
            # Once hero actually stays in dark Mines 1 (>=10 turns), lighting DOES activate.
            gl.dive.turns_on_level = lambda: 15
            self.assertTrue(ctrl.manage_lamp().check_condition())

    def test_standalone_lamp_never_extinguishes_unlit_by_controller(self):
        gl, agent, lv = _make_mock_gl(Level.DUNGEONS_OF_DOOM, 2, turn=5000, tol=20)
        agent.inventory.items = [_make_item(nh.TOOL_CLASS, 'oil lamp', text='an uncursed oil lamp (lit)')]
        ctrl = MinesProgressionController(gl)
        with patch.object(jf_config, 'MINETOWN_EARLY_PROG_V1', False), \
                patch.object(jf_config, 'MINES_COMPETENCY_V1', True):
            # Hero lit lamp outside controller -> do NOT disturb.
            self.assertFalse(ctrl.manage_lamp().check_condition())
            # If controller lit it in Mines, extinguish back in main dungeon to save oil.
            ctrl._lit_by_mines_prog = True
            self.assertTrue(ctrl.manage_lamp().check_condition())

    def test_standalone_magic_lamp_and_holy_water_gate(self):
        gl, agent, lv = _make_mock_gl(Level.DUNGEONS_OF_DOOM, 3, turn=6000)
        lv.altars[(5, 10)] = Character.LAWFUL
        ctrl = MinesProgressionController(gl)
        with patch.object(jf_config, 'MINETOWN_EARLY_PROG_V1', False), \
                patch.object(jf_config, 'MINES_COMPETENCY_V1', True):
            # Case 1: 2 plain waters, NO magic lamp -> NEVER burn a prayer under standalone MINES_COMPETENCY_V1!
            agent.inventory.items = [_make_item(nh.POTION_CLASS, 'water', status=Item.UNCURSED, count=2)]
            self.assertFalse(ctrl.use_magic_lamp_and_holy_water().check_condition())

            # Case 2: plain water + unblessed magic lamp on co-aligned altar -> make holy water!
            agent.inventory.items = [
                _make_item(nh.POTION_CLASS, 'water', status=Item.UNCURSED, count=1),
                _make_item(nh.TOOL_CLASS, 'magic lamp', status=Item.UNCURSED, text='an uncursed magic lamp'),
            ]
            self.assertTrue(ctrl.use_magic_lamp_and_holy_water().check_condition())

            # Case 3: holy water + unblessed magic lamp (off altar) -> dip to bless!
            lv.altars.clear()
            agent.inventory.items = [
                _make_item(nh.POTION_CLASS, 'water', status=Item.BLESSED, text='a blessed potion of water'),
                _make_item(nh.TOOL_CLASS, 'magic lamp', status=Item.UNCURSED, text='an uncursed magic lamp'),
            ]
            self.assertTrue(ctrl.use_magic_lamp_and_holy_water().check_condition())

            # Case 4: blessed magic lamp -> rub for wish!
            agent.inventory.items = [
                _make_item(nh.TOOL_CLASS, 'magic lamp', status=Item.BLESSED, text='a blessed magic lamp'),
            ]
            self.assertTrue(ctrl.use_magic_lamp_and_holy_water().check_condition())

    def test_buy_protection_scans_peaceful_priest_in_quiet_temple(self):
        # Regression test: get_visible_monsters() returns [] when only peacefuls are visible,
        # so buy_protection() must scan peaceful_monster_mask directly under MINES_COMPETENCY_V1.
        gl, agent, lv = _make_mock_gl(Level.GNOMISH_MINES, 4, turn=4000, xl=5, gold=2500)
        priest_g = MON.from_name('aligned priest')
        agent.glyphs[5, 11] = priest_g
        agent.monster_tracker.peaceful_monster_mask[5, 11] = True
        agent.get_visible_monsters = lambda: []  # quiet temple: zero hostiles!
        agent.neighbors = lambda y, x, shuffle=False: [(y, x - 1)]
        agent._protection_bought = 0
        agent._protection_wait = -1

        with patch.object(jf_config, 'BUY_PROTECTION', False), \
                patch.object(jf_config, 'MINES_COMPETENCY_V1', True):
            self.assertTrue(Agent.buy_protection(agent).check_condition())

        with patch.object(jf_config, 'BUY_PROTECTION', False), \
                patch.object(jf_config, 'MINES_COMPETENCY_V1', False), \
                patch.object(jf_config, 'MINETOWN_EARLY_PROG_V1', False):
            self.assertFalse(Agent.buy_protection(agent).check_condition())

    def test_m12_disconnected_stair_bailout(self):
        gl, agent, lv = _make_mock_gl(Level.GNOMISH_MINES, 1, turn=1000)
        ctrl = MinesProgressionController(gl)
        with patch.object(jf_config, 'MINETOWN_EARLY_PROG_V1', True):
            ctrl.on_step_update()
            self.assertIsNone(ctrl.should_bail_mines())
            # Advance 460 turns on Mines 1 with 0 down stairs and 0 unseen reachable tiles -> bail!
            agent.blstats.time = 1460
            self.assertEqual(ctrl.should_bail_mines(), 'm1_no_down_stair')


if __name__ == '__main__':
    unittest.main()
