import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import nle.nethack as nh

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from autoascend import jf_config
from autoascend.combat.wand_safety import wand_ray_endangers_shop
from autoascend.dive_logic import DiveLogic
from autoascend.glyph import Hunger, SS
from autoascend.global_logic import GlobalLogic, Milestone
from autoascend.level import Level


def _make_fake_level(dnum=0, dlevel=1, shape=(21, 79)):
    lv = SimpleNamespace()
    lv.dungeon_number = dnum
    lv.level_number = dlevel
    lv.key = lambda: (dnum, dlevel)
    lv.walkable = np.zeros(shape, dtype=bool)
    lv.objects = np.full(shape, -1, dtype=np.int16)
    lv.shop = np.zeros(shape, dtype=bool)
    lv.shop_interior = np.zeros(shape, dtype=bool)
    lv.forbidden = np.zeros(shape, dtype=bool)
    lv.forbidden_until = np.zeros(shape, dtype=np.int32)
    lv.petrify_until = np.zeros(shape, dtype=np.int32)
    lv.intact_doors = np.zeros(shape, dtype=bool)
    lv.angry_shk = False
    lv.soko_blocks = set()
    lv.sessile = {}
    return lv


class TestTrackAMechanics(unittest.TestCase):
    def test_track_a_default_flags_enabled(self):
        self.assertTrue(jf_config.SOKO_DROP_ELIM_V13)
        self.assertTrue(jf_config.TRACK_A_SAFETY_V1)
        self.assertTrue(jf_config.SOKO_DOORSTEP_EXCAL_V3)
        self.assertTrue(jf_config.DWARF_GEAR_HUNT_V2)

    def test_soko_drop_elim_v13_budget_41(self):
        gl = object.__new__(GlobalLogic)
        lv41 = _make_fake_level(Level.SOKOBAN, 1)
        solved = [False]
        gl.agent = SimpleNamespace(
            blstats=SimpleNamespace(time=45000),
            current_level=lambda: lv41,
            _soko_top_solved=lambda: solved[0],
        )
        with mock.patch.object(jf_config, 'SOKO_41_NO_BUDGET_QUIT_V1', True), \
             mock.patch.object(jf_config, 'SOKO_DROP_ELIM_V13', False):
            self.assertTrue(gl._soko_budget_expired(14000))

        with mock.patch.object(jf_config, 'SOKO_41_NO_BUDGET_QUIT_V1', True), \
             mock.patch.object(jf_config, 'SOKO_DROP_ELIM_V13', True):
            self.assertFalse(gl._soko_budget_expired(14000))
            gl.agent.blstats.time = 80000
            self.assertTrue(gl._soko_budget_expired(14000))
            solved[0] = True
            self.assertFalse(gl._soko_budget_expired(14000))

    def test_soko_pit_walk_push_unblock_geometry(self):
        lv = _make_fake_level(Level.SOKOBAN, 4, shape=(10, 12))
        lv.walkable[1:9, 1:11] = True
        lv.objects[1:9, 1:11] = SS.S_room
        lv.walkable[:, 5] = False
        lv.objects[:, 5] = SS.S_vwall
        lv.walkable[4, 5] = True
        lv.objects[4, 5] = SS.S_room
        lv.objects[4, 8] = SS.S_upstair
        boulders = np.zeros((10, 12), dtype=bool)
        boulders[4, 5] = True
        walls = ~lv.walkable

        gl = object.__new__(GlobalLogic)
        dirs_called = []
        ag = SimpleNamespace(
            current_level=lambda: lv,
            glyphs=np.full((10, 12), nh.GLYPH_CMAP_OFF + SS.S_room, dtype=np.int16),
            blstats=SimpleNamespace(y=4, x=4, time=100),
            monster_tracker=SimpleNamespace(monster_mask=np.zeros((10, 12), dtype=bool)),
            calc_direction=lambda y0, x0, y1, x1: (y1 - y0, x1 - x0),
            direction=lambda d: dirs_called.append(d),
            log=lambda msg: None,
        )
        gl.agent = ag
        gl._pw_stuck = 0
        gl._pw_push_tries = 0
        res = gl._soko_pit_walk_push_step({(4, 8)}, walls, boulders, (4, 4), {(4, 4): None})
        self.assertIs(res, False)
        self.assertEqual(dirs_called, [(0, 1)])

    def test_soko_pit_walk_squeeze_unblock_exact_s144_board(self):
        rows = [
            "##############",
            "#....####...##",
            "#.0..####.0.##",
            "#.0........0##",
            "#..###>###..##",
            "##########.###",
            "#..^^^<#.000.#",
            "#..#####..00.#",
            "##.#####.....#",
            "##.#####.....#",
            "##...........#",
            "##..##########",
            "##############",
        ]
        H, W = len(rows), len(rows[0])
        lv = _make_fake_level(Level.SOKOBAN, 4, shape=(H, W))
        boulders = np.zeros((H, W), dtype=bool)
        for y, r in enumerate(rows):
            for x, ch in enumerate(r):
                if ch == '#':
                    lv.objects[y, x] = SS.S_vwall
                elif ch == '<':
                    lv.walkable[y, x] = True
                    lv.objects[y, x] = SS.S_upstair
                elif ch == '>':
                    lv.walkable[y, x] = True
                    lv.objects[y, x] = SS.S_dnstair
                elif ch == '^':
                    lv.objects[y, x] = SS.S_pit
                elif ch == '0':
                    lv.walkable[y, x] = True
                    lv.objects[y, x] = SS.S_room
                    boulders[y, x] = True
                else:
                    lv.walkable[y, x] = True
                    lv.objects[y, x] = SS.S_room
        walls = (lv.objects == SS.S_vwall)
        gl = object.__new__(GlobalLogic)
        gl.agent = SimpleNamespace(current_level=lambda: lv)
        self.assertFalse(gl._soko_pit_walk_can_reach_ups((5, 10), {(6, 6)}, walls, boulders))
        b2 = boulders.copy()
        b2[6, 11] = False; b2[6, 12] = True
        b2[6, 9] = False; b2[6, 8] = True
        b2[6, 10] = False; b2[6, 11] = True
        self.assertTrue(gl._soko_pit_walk_can_reach_ups((5, 10), {(6, 6)}, walls, b2))

    def test_wand_ray_endangers_shop(self):
        lv = _make_fake_level(Level.DUNGEONS_OF_DOOM, 3, shape=(21, 79))
        lv.walkable[5:12, 10:20] = True
        lv.objects[5:12, 10:20] = SS.S_room
        lv.shop[6:10, 14:19] = True
        lv.shop_interior[7:9, 15:18] = True
        ag = SimpleNamespace(
            current_level=lambda: lv,
            blstats=SimpleNamespace(y=7, x=12),
            monster_tracker=SimpleNamespace(peaceful_monster_mask=np.zeros((21, 79), dtype=bool)),
            get_visible_monsters=lambda: [],
        )
        self.assertTrue(wand_ray_endangers_shop(ag, 'striking', 0, 1))
        self.assertFalse(wand_ray_endangers_shop(ag, 'striking', 0, -1))
        lv.angry_shk = True
        self.assertFalse(wand_ray_endangers_shop(ag, 'striking', 0, 1))

    def test_dwarf_gear_hunt_v2_cap_ac_and_doom_only(self):
        lv_doom = _make_fake_level(Level.DUNGEONS_OF_DOOM, 3)
        lv_soko3 = _make_fake_level(Level.SOKOBAN, 3)
        ag = SimpleNamespace(
            blstats=SimpleNamespace(
                experience_level=8, hitpoints=85, max_hitpoints=90,
                hunger_state=Hunger.NOT_HUNGRY, armor_class=-3,
            ),
            prayer_failed=False,
            current_level=lambda: lv_doom,
            global_logic=SimpleNamespace(milestone=Milestone.FIND_SOKOBAN),
            hostile_near=lambda r: False,
            inventory=SimpleNamespace(items=[]),
        )
        dl = object.__new__(DiveLogic)
        dl.agent = ag
        dl.diving = False
        dl._dwarves_killed = 7

        with mock.patch.object(jf_config, 'DWARF_GEAR_HUNT_V1', True), \
             mock.patch.object(jf_config, 'DWARF_GEAR_HUNT_V2', False):
            self.assertFalse(dl._needs_dwarf_armor())

        with mock.patch.object(jf_config, 'DWARF_GEAR_HUNT_V1', True), \
             mock.patch.object(jf_config, 'DWARF_GEAR_HUNT_V2', True):
            # V2 hunts up to 8 kills and targets AC <= -5 without mithril in Dungeons of Doom
            self.assertTrue(dl._needs_dwarf_armor())
            # Never hunts inside Sokoban
            ag.current_level = lambda: lv_soko3
            self.assertFalse(dl._needs_dwarf_armor())


if __name__ == '__main__':
    unittest.main()
