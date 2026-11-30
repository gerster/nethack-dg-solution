import types
import unittest
from unittest.mock import patch

import numpy as np

from autoascend import jf_config
from autoascend.global_logic import GlobalLogic
from autoascend.glyph import Hunger
from autoascend.level import Level


def _make_logic(*, xl=4, ac=5, hp=40, max_hp=40, hunger=Hunger.NOT_HUNGRY,
                t=2000, gold=500, pf=False, dnum=Level.DUNGEONS_OF_DOOM, dlvl=2,
                shop=False, altars=None, pray_safe=True):
    gl = GlobalLogic.__new__(GlobalLogic)
    gl.minetown_level = None
    cur = types.SimpleNamespace(
        dungeon_number=dnum,
        level_number=dlvl,
        key=lambda: (dnum, dlvl),
        shop=np.array([[shop]], dtype=bool),
        altars=set(altars or ()),
    )
    bl = types.SimpleNamespace(
        experience_level=xl, armor_class=ac, hitpoints=hp, max_hitpoints=max_hp,
        hunger_state=hunger, time=t, gold=gold,
    )
    ag = types.SimpleNamespace(
        blstats=bl,
        prayer_failed=pf,
        current_level=lambda: cur,
        is_safe_to_pray=lambda gap: pray_safe,
        get_visible_monsters=lambda: [],
        log=lambda *a, **kw: None,
    )
    gl.agent = ag
    return gl, ag, bl


class TestPeacefulMinesGearup(unittest.TestCase):
    def test_m1_starts_at_xl4_advances_to_mines2_and_exits_on_ac(self):
        gl, ag, bl = _make_logic(xl=3, ac=5)
        with patch.object(jf_config, 'PEACEFUL_MINES12_GEARUP_V1', True), \
                patch.object(jf_config, 'PEACEFUL_MINETOWN_GEARUP_V1', False):
            self.assertIsNone(gl._peaceful_mines_target())
            bl.experience_level = 4
            self.assertEqual(gl._peaceful_mines_target(), (Level.GNOMISH_MINES, 1))
            # Arrive on Mines 1, stay 450t -> advance to Mines 2
            cur1 = types.SimpleNamespace(
                dungeon_number=Level.GNOMISH_MINES, level_number=1,
                key=lambda: (Level.GNOMISH_MINES, 1), shop=np.array([[False]]), altars=set(),
            )
            ag.current_level = lambda: cur1
            self.assertEqual(gl._peaceful_mines_target(), (Level.GNOMISH_MINES, 1))
            bl.time = 2500
            self.assertEqual(gl._peaceful_mines_target(), (Level.GNOMISH_MINES, 2))
            # Reach AC -2 at XL 6 -> cleanly complete
            bl.experience_level = 6
            bl.armor_class = -2
            self.assertIsNone(gl._peaceful_mines_target())
            self.assertTrue(getattr(gl, '_peaceful_mines_done', False))

    def test_m2_locks_to_minetown_and_exits_after_gearing(self):
        gl, ag, bl = _make_logic(xl=4, ac=5, gold=2000, t=2000)
        with patch.object(jf_config, 'PEACEFUL_MINES12_GEARUP_V1', False), \
                patch.object(jf_config, 'PEACEFUL_MINETOWN_GEARUP_V1', True), \
                patch.object(jf_config, 'BUY_PROTECTION', True):
            self.assertEqual(gl._peaceful_mines_target(), (Level.GNOMISH_MINES, 4))
            # Discover Minetown on Mines 3 via shop/altar
            cur3 = types.SimpleNamespace(
                dungeon_number=Level.GNOMISH_MINES, level_number=3,
                key=lambda: (Level.GNOMISH_MINES, 3), shop=np.array([[True]]), altars={(5, 5)},
            )
            ag.current_level = lambda: cur3
            bl.time = 2600
            self.assertEqual(gl._peaceful_mines_target(), (Level.GNOMISH_MINES, 3))
            # After 360t in Minetown with AC -3 and protection bought -> cleanly exit
            ag._protection_bought = 2
            bl.armor_class = -3
            bl.time = 2960
            self.assertIsNone(gl._peaceful_mines_target())
            self.assertTrue(getattr(gl, '_peaceful_mines_done', False))

    def test_low_hp_without_prayer_aborts_in_mines(self):
        gl, ag, bl = _make_logic(xl=5, ac=4, hp=40, max_hp=40, t=2000, pray_safe=False)
        with patch.object(jf_config, 'PEACEFUL_MINES12_GEARUP_V1', True), \
                patch.object(jf_config, 'PEACEFUL_MINETOWN_GEARUP_V1', False):
            self.assertEqual(gl._peaceful_mines_target(), (Level.GNOMISH_MINES, 1))
            cur1 = types.SimpleNamespace(
                dungeon_number=Level.GNOMISH_MINES, level_number=1,
                key=lambda: (Level.GNOMISH_MINES, 1), shop=np.array([[False]]), altars=set(),
            )
            ag.current_level = lambda: cur1
            bl.hitpoints = 15
            self.assertIsNone(gl._peaceful_mines_target())
            self.assertTrue(getattr(gl, '_peaceful_mines_done', False))

    def test_outer_branch_search_cap_aborts_before_entering_mines(self):
        gl, ag, bl = _make_logic(xl=4, ac=5, t=2000)
        with patch.object(jf_config, 'PEACEFUL_MINES12_GEARUP_V1', False), \
                patch.object(jf_config, 'PEACEFUL_MINETOWN_GEARUP_V1', True):
            self.assertEqual(gl._peaceful_mines_target(), (Level.GNOMISH_MINES, 4))
            bl.time = 2760
            self.assertIsNone(gl._peaceful_mines_target())
            self.assertTrue(getattr(gl, '_peaceful_mines_done', False))


if __name__ == '__main__':
    unittest.main()
