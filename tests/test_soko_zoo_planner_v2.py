import types
import unittest
from unittest.mock import patch

from autoascend import jf_config
from autoascend.soko_zoo_commander import SokoZooCommander


def _mock_agent():
    a = types.SimpleNamespace()
    a.blstats = types.SimpleNamespace(
        y=16, x=49, hitpoints=45, max_hitpoints=80,
        armor_class=-4, experience_level=9, hunger_state=1,
        carrying_capacity=0, time=18000, prop_mask=0,
    )
    a._fast_intrinsic = False
    logs = []
    a.log = logs.append
    a._logs = logs
    return a


class TestSokoZooPlannerV2(unittest.TestCase):
    def test_default_flag_is_promoted_true(self):
        self.assertTrue(jf_config.SOKO_ZOO_PLANNER_V2)

    def test_pyrolisk_los_prefers_zap_or_step_cover(self):
        a = _mock_agent()
        cmd = SokoZooCommander(a, call_fn=lambda **kw: (_ for _ in ()).throw(AssertionError('no API calls allowed')))
        menu = {
            'fight_choke': {'kind': 'fight_choke', 'desc': 'fight'},
            'step:N': {
                'kind': 'step', 'pos': [15, 50], 'from_pos': [16, 49],
                'hold_after': True, 'breaks_pyro': True, 'choke': True, 'adj_after': 0,
                'desc': 'Step N',
            },
        }
        ctx = {
            'hp': 50, 'hpmax': 80, 'turn': 18000, 'pos': [16, 49],
            'pyrolisk_gaze_exposed': True, 'intact_elbereth': False,
            'losing_fight': False, 'shot_recently': False,
            'observed_intrinsics': [],
            'visible_hostiles': [
                {'name': 'orc', 'dist': 1, 'dpt': 4.0, 'ignores_elbereth': False, 'danger': False},
                {'name': 'pyrolisk', 'dist': 4, 'dpt': 7.0, 'ignores_elbereth': True, 'danger': True},
            ],
        }
        choice, reason = cmd._choose_deterministic_v2([1, 2], menu, ctx)
        self.assertEqual(choice, 'step:N')
        self.assertIn('pyro', reason)

    def test_snipes_fire_elemental_without_fire_res_over_trash(self):
        a = _mock_agent()
        cmd = SokoZooCommander(a, call_fn=lambda **kw: (_ for _ in ()).throw(AssertionError('no API calls allowed')))
        menu = {
            'fight_choke': {'kind': 'fight_choke', 'desc': 'fight'},
            'zap_wand:f:W': {
                'kind': 'zap_wand', 'letter': 'f', 'wand_name': 'cold',
                'dlab': 'W', 'dir': [0, -1],
                'targets': [(2, 'fire elemental', True), (4, 'leocrotta', True)],
                'desc': 'Zap cold W',
            },
        }
        ctx = {
            'hp': 60, 'hpmax': 80, 'turn': 18005, 'pos': [16, 49],
            'pyrolisk_gaze_exposed': False, 'intact_elbereth': False,
            'losing_fight': False, 'shot_recently': False,
            'observed_intrinsics': ['speed'],
            'visible_hostiles': [
                {'name': 'fire elemental', 'dist': 2, 'dpt': 18.0, 'ignores_elbereth': True, 'danger': True},
                {'name': 'leocrotta', 'dist': 4, 'dpt': 10.0, 'ignores_elbereth': False, 'danger': True},
            ],
        }
        choice, reason = cmd._choose_deterministic_v2([1, 2], menu, ctx)
        self.assertEqual(choice, 'zap_wand:f:W')
        self.assertIn('det_wand_cold', reason)

    def test_delegates_to_fight2_against_harmless_mobs(self):
        a = _mock_agent()
        cmd = SokoZooCommander(a, call_fn=lambda **kw: (_ for _ in ()).throw(AssertionError('no API calls allowed')))
        menu = {
            'fight_choke': {'kind': 'fight_choke', 'desc': 'fight'},
            'zap_wand:f:W': {
                'kind': 'zap_wand', 'letter': 'f', 'wand_name': 'magic missile',
                'dlab': 'W', 'dir': [0, -1],
                'targets': [(1, 'goblin', False)],
                'desc': 'Zap mm W',
            },
        }
        ctx = {
            'hp': 70, 'hpmax': 80, 'turn': 18010, 'pos': [16, 49],
            'pyrolisk_gaze_exposed': False, 'intact_elbereth': False,
            'losing_fight': False, 'shot_recently': False,
            'observed_intrinsics': ['speed'],
            'visible_hostiles': [
                {'name': 'goblin', 'dist': 1, 'dpt': 1.0, 'ignores_elbereth': False, 'danger': False},
            ],
        }
        choice, _ = cmd._choose_deterministic_v2([1], menu, ctx)
        self.assertEqual(choice, 'fight_choke')


if __name__ == '__main__':
    unittest.main()
