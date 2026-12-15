"""Unit tests for the Strangler-Fig GearRecovery module."""
import unittest
from unittest import mock

from autoascend import jf_config, objects as O
from autoascend.gear_recovery import (
    allow_empty_slot_risky_armor,
    cross_level_refetch_limits,
    current_mode,
    lycan_recovery_enabled,
)
from autoascend.item import Item


class TestGearRecovery(unittest.TestCase):
    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            current_mode('nonexistent')

    def test_parity_matches_legacy(self):
        self.assertTrue(allow_empty_slot_risky_armor(2, mode='parity'))
        self.assertFalse(lycan_recovery_enabled(mode='parity'))
        self.assertEqual(cross_level_refetch_limits(need_gear=True, mode='parity'), (2, 3))

    def test_armor_risk_fix_blocks_zero_and_one_ac_unknown_cloaks_and_allows_real_upgrades(self):
        # Plain 0-AC cloaks (mummy wrapping, dwarvish cloak) -> penalized ac = 0 + 2 = +2 -> REFUSED
        self.assertFalse(allow_empty_slot_risky_armor(2, mode='armor_risk_fix'))
        # Plain -1-AC items (leather cloak, orcish helm, low boots, leather gloves) -> penalized ac = +1 -> REFUSED
        self.assertFalse(allow_empty_slot_risky_armor(1, mode='armor_risk_fix'))
        # Plain >=2-AC items (iron helm -2, iron shoes -2, leather armor -2, scale -4, mithril -6) -> ac <= 0 -> ALLOWED
        self.assertTrue(allow_empty_slot_risky_armor(0, mode='armor_risk_fix'))
        self.assertTrue(allow_empty_slot_risky_armor(-2, mode='armor_risk_fix'))
        self.assertTrue(allow_empty_slot_risky_armor(-4, mode='armor_risk_fix'))

    def test_lycan_recover_and_v1_capabilities(self):
        self.assertTrue(lycan_recovery_enabled(mode='lycan_recover'))
        self.assertTrue(allow_empty_slot_risky_armor(2, mode='lycan_recover'))
        self.assertEqual(cross_level_refetch_limits(need_gear=True, mode='lycan_recover'), (4, 5))
        self.assertEqual(cross_level_refetch_limits(need_gear=False, mode='lycan_recover'), (2, 3))

        self.assertTrue(lycan_recovery_enabled(mode='v1'))
        self.assertFalse(allow_empty_slot_risky_armor(2, mode='v1'))
        self.assertTrue(allow_empty_slot_risky_armor(0, mode='v1'))


if __name__ == '__main__':
    unittest.main()
