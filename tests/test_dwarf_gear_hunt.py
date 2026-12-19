import types
import unittest
from unittest.mock import patch

import numpy as np

from autoascend import jf_config
from autoascend.dive_logic import DiveLogic
from autoascend.global_logic import Milestone
from autoascend.level import Level
from autoascend.glyph import Hunger, MON


def _make_stub_dive(
    *,
    xl=7,
    hp=70,
    hpmax=70,
    hunger=Hunger.NOT_HUNGRY,
    ac=2,
    prayer_failed=False,
    dnum=Level.DUNGEONS_OF_DOOM,
    milestone=Milestone.BE_ON_FIRST_LEVEL,
    hostile_near=False,
    inv_texts=(),
    dwarves_killed=1,
    align_est=40,
    has_pick=True,
    diving=False,
):
    bl = types.SimpleNamespace(
        experience_level=xl,
        hitpoints=hp,
        max_hitpoints=hpmax,
        hunger_state=hunger,
        armor_class=ac,
        time=5000,
        y=10,
        x=10,
    )
    items = [types.SimpleNamespace(text=t, items=None) for t in inv_texts]
    inv = types.SimpleNamespace(items=items)
    cur_level = types.SimpleNamespace(
        dungeon_number=dnum,
        key=lambda: (dnum, 2),
    )
    gl = types.SimpleNamespace(milestone=milestone)
    glyphs = np.zeros((21, 79), dtype=np.int16)
    mt = types.SimpleNamespace(
        peaceful_monster_mask=np.zeros((21, 79), dtype=bool),
    )
    agent = types.SimpleNamespace(
        blstats=bl,
        prayer_failed=prayer_failed,
        current_level=lambda: cur_level,
        global_logic=gl,
        hostile_near=lambda r: hostile_near,
        inventory=inv,
        glyphs=glyphs,
        monster_tracker=mt,
    )
    dv = object.__new__(DiveLogic)
    dv.agent = agent
    dv.diving = diving
    dv._dwarves_killed = dwarves_killed
    dv._align_est = align_est
    dv.carried_digging_tool = lambda: (types.SimpleNamespace(text='a pick-axe') if has_pick else None)
    return dv


class TestDwarfGearHuntV1(unittest.TestCase):
    def test_default_flag_enabled(self):
        self.assertTrue(jf_config.DWARF_GEAR_HUNT_V1)

    def test_needs_dwarf_armor_ac_and_mithril_thresholds(self):
        with patch.object(jf_config, 'DWARF_GEAR_HUNT_V1', True), \
             patch.object(jf_config, 'DWARF_GEAR_HUNT_V2', False):
            self.assertTrue(_make_stub_dive(ac=2, inv_texts=())._needs_dwarf_armor())
            self.assertTrue(_make_stub_dive(ac=-2, inv_texts=())._needs_dwarf_armor())
            self.assertFalse(_make_stub_dive(ac=-3, inv_texts=())._needs_dwarf_armor())
            self.assertTrue(_make_stub_dive(ac=0, inv_texts=('an uncursed dwarvish mithril-coat',))._needs_dwarf_armor())
            self.assertFalse(_make_stub_dive(ac=-1, inv_texts=('an uncursed dwarvish mithril-coat',))._needs_dwarf_armor())
        with patch.object(jf_config, 'DWARF_GEAR_HUNT_V1', False), \
             patch.object(jf_config, 'DWARF_GEAR_HUNT_V2', False):
            self.assertFalse(_make_stub_dive(ac=2, inv_texts=())._needs_dwarf_armor())

    def test_needs_dwarf_armor_safety_gates(self):
        with patch.object(jf_config, 'DWARF_GEAR_HUNT_V1', True), \
             patch.object(jf_config, 'DWARF_GEAR_HUNT_V2', False):
            self.assertFalse(_make_stub_dive(xl=5)._needs_dwarf_armor())
            self.assertFalse(_make_stub_dive(hp=55, hpmax=70)._needs_dwarf_armor())
            self.assertFalse(_make_stub_dive(hunger=Hunger.HUNGRY)._needs_dwarf_armor())
            self.assertFalse(_make_stub_dive(prayer_failed=True)._needs_dwarf_armor())
            self.assertFalse(_make_stub_dive(dwarves_killed=5)._needs_dwarf_armor())
            self.assertFalse(_make_stub_dive(hostile_near=True)._needs_dwarf_armor())
            self.assertFalse(_make_stub_dive(dnum=Level.GNOMISH_MINES)._needs_dwarf_armor())
            self.assertFalse(_make_stub_dive(dnum=Level.SOKOBAN)._needs_dwarf_armor())
            self.assertFalse(_make_stub_dive(milestone=Milestone.SOLVE_SOKOBAN)._needs_dwarf_armor())
            self.assertFalse(_make_stub_dive(diving=True)._needs_dwarf_armor())

    def test_alignment_margin_strict_when_armor_hunting(self):
        with patch.object(jf_config, 'DWARF_GEAR_HUNT_V1', True):
            # align_est=25: after -13 -> 12. Allowed for pick-axe hunt (margin 5), blocked for armor hunt (margin 18).
            dv_no_pick = _make_stub_dive(align_est=25, has_pick=False)
            dv_armor = _make_stub_dive(align_est=25, has_pick=True)
            dv_armor_high = _make_stub_dive(align_est=32, has_pick=True)
            self.assertTrue(dv_no_pick._may_kill_dwarf(witnesses=0))
            self.assertFalse(dv_armor._may_kill_dwarf(witnesses=0))
            self.assertTrue(dv_armor_high._may_kill_dwarf(witnesses=0))

    def test_hunt_targets_species_filter_for_armor(self):
        g_dw = int(MON.from_name('dwarf'))
        g_dl = int(MON.from_name('dwarf lord'))
        g_dk = int(MON.from_name('dwarf king'))
        with patch.object(jf_config, 'DWARF_GEAR_HUNT_V1', True):
            # XL 6 without Excalibur: only regular dwarf allowed (never lord or king)
            dv = _make_stub_dive(xl=6, align_est=80, has_pick=True, inv_texts=())
            dv.agent.glyphs[5, 5] = g_dw
            dv.agent.glyphs[5, 6] = g_dl
            dv.agent.glyphs[5, 7] = g_dk
            dv._peaceful_dwarves = lambda: [(1, 5, 5), (2, 5, 6), (3, 5, 7)]
            dv._grind_hunting = lambda: True
            got = dv._hunt_targets()
            self.assertEqual(got, [(1, 5, 5)])

            # XL 7 with Excalibur: regular dwarf + dwarf lord allowed; dwarf king still excluded
            dv2 = _make_stub_dive(xl=7, align_est=80, has_pick=True, inv_texts=('the blessed +1 Excalibur',))
            dv2.agent.glyphs[5, 5] = g_dw
            dv2.agent.glyphs[5, 6] = g_dl
            dv2.agent.glyphs[5, 7] = g_dk
            dv2._peaceful_dwarves = lambda: [(1, 5, 5), (2, 5, 6), (3, 5, 7)]
            dv2._grind_hunting = lambda: True
            got2 = dv2._hunt_targets()
            self.assertEqual(got2, [(1, 5, 5), (2, 5, 6)])


if __name__ == '__main__':
    unittest.main()
