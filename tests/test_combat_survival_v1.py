"""Unit tests for Wave 3 (COMBAT_SURVIVAL_V1) combat and survival mechanics."""
import types
import unittest

import numpy as np

from autoascend import jf_config
from autoascend.combat.tactical_engine_v2 import _wand_effect
from autoascend.dive_logic import DiveLogic
from autoascend.glyph import G, MON
from autoascend.level import Level


class TestCombatSurvivalV1(unittest.TestCase):
    def setUp(self):
        self._orig = jf_config.COMBAT_SURVIVAL_V1
        self._orig_wd = jf_config.EARLY_WATER_DEMON_FIX_V1
        jf_config.COMBAT_SURVIVAL_V1 = True
        jf_config.EARLY_WATER_DEMON_FIX_V1 = False

    def tearDown(self):
        jf_config.COMBAT_SURVIVAL_V1 = self._orig
        jf_config.EARLY_WATER_DEMON_FIX_V1 = self._orig_wd

    def test_water_demon_vigil_persists_beyond_150_turns_and_rewrites_dust_typo(self):
        if DiveLogic.WATER_DEMON is None:
            DiveLogic.WATER_DEMON = MON.from_name('water demon')
        glyphs = np.zeros((21, 79), dtype=np.int16)
        glyphs[10, 12] = DiveLogic.WATER_DEMON

        lv = types.SimpleNamespace(
            dungeon_number=Level.DUNGEONS_OF_DOOM,
            level_number=3,
            objects=np.zeros((21, 79), dtype=np.int16),
            walkable=np.ones((21, 79), dtype=bool),
            intact_doors=np.zeros((21, 79), dtype=bool),
            key=lambda: (Level.DUNGEONS_OF_DOOM, 3),
        )
        engr_calls = []
        inv = types.SimpleNamespace(engraving_below_me='')

        def fake_engrave(text):
            engr_calls.append(text)
            # First write makes a dust typo; second write succeeds cleanly
            inv.engraving_below_me = 'Elber)th' if len(engr_calls) == 1 else 'Elbereth'

        bl = types.SimpleNamespace(y=10, x=10, time=10500, depth=3, hitpoints=70, max_hitpoints=70)
        mt = types.SimpleNamespace(peaceful_monster_mask=np.zeros((21, 79), dtype=bool))
        ag = types.SimpleNamespace(
            blstats=bl,
            step_count=100,
            message='',
            glyphs=glyphs,
            inventory=inv,
            monster_tracker=mt,
            character=types.SimpleNamespace(prop=types.SimpleNamespace(blind=False, hallu=False)),
            current_level=lambda: lv,
            can_engrave=lambda: True,
            engrave=fake_engrave,
            search=lambda n=1: None,
            log=lambda m: None,
        )
        dl = object.__new__(DiveLogic)
        dl.agent = ag
        dl._demon_vigil_until = 9000  # Expired 1,500 turns ago!
        dl.shot_recently = lambda: False

        # Even though _demon_vigil_until expired, visible hostile water demon on D3 re-arms vigil
        # and immediately rewrites dust typo 'Elber)th' -> 'Elbereth'.
        strat = dl.water_demon_vigil()
        self.assertTrue(strat.check_condition())
        strat.run()
        self.assertGreaterEqual(dl._demon_vigil_until, 10530)
        self.assertEqual(engr_calls, ['Elbereth', 'Elbereth'])
        self.assertEqual(inv.engraving_below_me, 'Elbereth')
        # Must NOT extend infinitely once per-level cap (+150 turns) is exceeded!
        bl.time = 10700
        self.assertFalse(dl.water_demon_vigil().check_condition())

    def test_te2_wand_physics_death_nonliving_and_shock_alias(self):
        dmg_golem, _, _ = _wand_effect('death', frozenset(), 'stone golem')
        self.assertEqual(dmg_golem, 0.0)
        dmg_demon, _, _ = _wand_effect('death', frozenset(), 'water demon')
        self.assertEqual(dmg_demon, 0.0)
        dmg_leo, _, _ = _wand_effect('death', frozenset(), 'leocrotta')
        self.assertEqual(dmg_leo, 999.0)
        dmg_shock, _, _ = _wand_effect('lightning', frozenset({'shock'}), 'energy vortex')
        self.assertEqual(dmg_shock, 0.0)
        dmg_norm, _, _ = _wand_effect('lightning', frozenset(), 'leocrotta')
        self.assertEqual(dmg_norm, 21.0)

    def test_wave3_config_defaults_enabled(self):
        self.assertFalse(self._orig)
        self.assertFalse(jf_config.COCKATRICE_CORPSE_GUARD_V1)
        self.assertTrue(jf_config.SOKO_PRIZE_SWEEP_V9)
        self.assertTrue(jf_config.PRAYER_INTEGRITY_V1)
        self.assertEqual(jf_config.PRAYER_GOVERNOR_MODE, 'calm_1250')
        self.assertFalse(jf_config.PRE_SOKO_RAY_RETREAT_V1)
        self.assertFalse(jf_config.ZERO_RISK_INTRINSICS_V1)
        self.assertFalse(jf_config.P35_ELB_IMPAIRED_V1)
        self.assertFalse(jf_config.P35_EMERGENCY_WAND_STAIR_V1)
        self.assertFalse(jf_config.P35_TE2_ZAPPER_WAND_V1)
        self.assertFalse(jf_config.P35_PARALYSIS_DROP_V1)
        self.assertEqual(jf_config.GEAR_RECOVERY_MODE, '')


if __name__ == '__main__':
    unittest.main()
