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
    def test_wave3_config_defaults_enabled(self):
        self.assertTrue(jf_config.SOKO_PRIZE_SWEEP_V9)
        self.assertTrue(jf_config.PRAYER_INTEGRITY_V1)
        self.assertEqual(jf_config.PRAYER_GOVERNOR_MODE, 'calm_1250')


if __name__ == '__main__':
    unittest.main()
