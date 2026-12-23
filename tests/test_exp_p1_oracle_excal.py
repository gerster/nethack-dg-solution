import types
import unittest

import numpy as np

from autoascend.character import Character
from autoascend.global_logic import GlobalLogic
from autoascend.glyph import G, Hunger
from autoascend.level import Level
from autoascend.milestone import Milestone


def _make_gl(*, milestone=Milestone.FIND_SOKOBAN, alignment=Character.LAWFUL,
             xl=8, poly=False, pf=False, hunger=Hunger.NOT_HUNGRY,
             has_plain_ls=True, level_key=(Level.DUNGEONS_OF_DOOM, 6),
             oracle_level=(Level.DUNGEONS_OF_DOOM, 6),
             has_reachable_fountain=False, safe_to_dip=True, now_t=15000):
    gl = GlobalLogic.__new__(GlobalLogic)
    gl.milestone = milestone
    gl.oracle_level = oracle_level

    objs = np.zeros((21, 79), dtype=np.int16)
    dis = np.full((21, 79), -1, dtype=np.int32)
    if has_reachable_fountain:
        objs[5, 5] = next(iter(G.FOUNTAIN))
        dis[5, 5] = 3

    cur_lv = types.SimpleNamespace(
        dungeon_number=level_key[0],
        level_number=level_key[1],
        key=lambda: level_key,
        objects=objs,
    )
    bl = types.SimpleNamespace(
        experience_level=xl,
        hunger_state=hunger,
        time=now_t,
    )
    ag = types.SimpleNamespace(
        blstats=bl,
        character=types.SimpleNamespace(
            alignment=alignment,
            prop=types.SimpleNamespace(polymorph=poly),
        ),
        prayer_failed=pf,
        current_level=lambda: cur_lv,
        bfs=lambda: dis,
        log=lambda *a, **k: None,
    )
    gl.agent = ag
    gl._excalibur_swords = lambda: ([object()] if has_plain_ls else [])
    gl._safe_to_dip = lambda: safe_to_dip
    return gl


class TestExpP1OracleExcalHold(unittest.TestCase):
    def test_zero_churn_when_already_has_excalibur(self):
        gl = _make_gl(has_plain_ls=False, has_reachable_fountain=True)
        self.assertFalse(gl._oracle_excal_hold_active())

    def test_holds_on_oracle_level_until_budget_or_excal(self):
        gl = _make_gl(now_t=15000)
        self.assertTrue(gl._oracle_excal_hold_active())
        gl.agent.blstats.time = 15349
        self.assertTrue(gl._oracle_excal_hold_active())
        gl.agent.blstats.time = 15350
        self.assertFalse(gl._oracle_excal_hold_active())

    def test_holds_on_any_main_dungeon_reachable_fountain(self):
        gl = _make_gl(
            level_key=(Level.DUNGEONS_OF_DOOM, 4),
            oracle_level=None,
            has_reachable_fountain=True,
            safe_to_dip=True,
            now_t=14000,
        )
        self.assertTrue(gl._oracle_excal_hold_active())
        gl.agent.blstats.time = 14180
        self.assertFalse(gl._oracle_excal_hold_active())

    def test_disabled_when_weak_pf_or_low_xl(self):
        self.assertFalse(_make_gl(xl=6)._oracle_excal_hold_active())
        self.assertFalse(_make_gl(pf=True)._oracle_excal_hold_active())
        self.assertFalse(_make_gl(hunger=Hunger.WEAK)._oracle_excal_hold_active())
        self.assertFalse(_make_gl(milestone=Milestone.BE_ON_FIRST_LEVEL)._oracle_excal_hold_active())


if __name__ == '__main__':
    unittest.main()
