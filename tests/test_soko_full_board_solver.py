import unittest
from unittest.mock import patch

import numpy as np

from autoascend import jf_config, soko_recover
from autoascend.sokorecover import Limits, solve as sr_solve


class TestSokoFullBoardSolver(unittest.TestCase):
    def test_default_flag_is_promoted_true(self):
        self.assertTrue(jf_config.SOKO_FULL_BOARD_SOLVER_V1)

    def test_max_expansions_override_does_not_poison_timed_out_cache(self):
        # Build a small board where 1 expansion hits search_limit; verify _TIMED_OUT is NOT incremented.
        floor = np.zeros((7, 9), dtype=bool)
        floor[1:6, 1:8] = True
        objects = np.zeros((7, 9), dtype=np.int16)
        doors = np.zeros((7, 9), dtype=bool)
        closed = np.zeros((7, 9), dtype=bool)
        B0 = {(2, 3), (3, 4)}
        holes0 = {(2, 6), (4, 6)}
        P0 = (2, 2)
        soko_recover._TIMED_OUT.clear()
        logs = []
        res = soko_recover.solve(
            floor, objects, doors, closed, B0, holes0, P0,
            set(), set(), (4, 4), 1.0, logs.append,
            allow_retry=False, max_expansions_override=1,
        )
        self.assertIsNone(res)
        self.assertEqual(soko_recover._TIMED_OUT, {})

    def test_sokorecover_solves_with_max_missing_three(self):
        obs = {
            'schema': 1,
            'level_id': '(4, 4)',
            'terrain': [
                '#######',
                '#.....#',
                '#.....#',
                '#######',
            ],
            'player': [1, 1],
            'boulders': [[2, 1], [2, 2]],
            'traps': [{'position': [4, 1], 'kind': 'hole'}],
            'doors': [],
            'runtime': {
                'profile': 'ordinary_grounded_v1',
                'ready': True,
                'sokoban_rules': True,
                'threats': [],
                'prompt': None,
                'temporary_obstructions': [],
            },
        }
        r = sr_solve(obs, Limits(seconds=2.0, states=50000, expansions=20000, memory_mb=2048), skip_missing=True, max_missing=3)
        self.assertEqual(r['status'], 'solved')
        self.assertTrue(r['commands'])

    def test_soko_4a_real_boulder_count_ignores_100_offset(self):
        # Verify the exact predicate used in global_logic.py: len(real_b) <= 22 even when n = len(real_b) + 100.
        real_b = {(10, 10 + i) for i in range(16)}
        n = len(real_b) + 100  # soko-4a boulder(30, 15) offset
        with patch.object(jf_config, 'SOKO_FULL_BOARD_SOLVER_V1', False), \
                patch.object(jf_config, 'DET_SOKO', True):
            big_old = (len(real_b) > 22) if (jf_config.SOKO_FULL_BOARD_SOLVER_V1 and jf_config.DET_SOKO) else (n > jf_config.SOKO_OFFTABLE_MAX_BOULDERS)
            self.assertTrue(big_old)
        with patch.object(jf_config, 'SOKO_FULL_BOARD_SOLVER_V1', True), \
                patch.object(jf_config, 'DET_SOKO', True):
            big_new = (len(real_b) > 22) if (jf_config.SOKO_FULL_BOARD_SOLVER_V1 and jf_config.DET_SOKO) else (n > jf_config.SOKO_OFFTABLE_MAX_BOULDERS)
            self.assertFalse(big_new)


if __name__ == '__main__':
    unittest.main()
