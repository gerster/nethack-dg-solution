import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'tactical_value'))
import nh_travel as T  # noqa: E402


def grid(rows):
    """'.' floor, '-' wall, '+' open door, 'C' closed door, '^' trap, 'M' monster, 'B' boulder, ' ' unknown."""
    H, W = len(rows), max(len(r) for r in rows)
    ter = np.full((H, W), T.UNKNOWN, np.int8)
    bould = np.zeros((H, W), bool)
    mon = np.zeros((H, W), bool)
    m = {'.': T.FLOOR, '-': T.ROCK, '+': T.DOOR, 'C': T.CLOSED, '^': T.TRAP, 'M': T.FLOOR, 'B': T.FLOOR,
         'd': T.DOORLESS}
    for y, r in enumerate(rows):
        for x, ch in enumerate(r):
            if ch in m:
                ter[y, x] = m[ch]
            mon[y, x] = ch == 'M'
            bould[y, x] = ch == 'B'
    return ter, bould, mon


class NhTravelTest(unittest.TestCase):
    def test_straight(self):
        g = grid(['-------', '-.....-', '-------'])
        self.assertEqual(T.findtravelpath(*g, (1, 1), (5, 1)), (1, 0))

    def test_no_diagonal_into_door(self):
        g = grid(['--------',
                  '-......-',
                  '----+---',
                  '   ...  '])
        # hero right above-left of the door must step orthogonally first, never diagonally into it
        step = T.findtravelpath(*g, (3, 1), (4, 3))
        self.assertEqual(step, (1, 0))

    def test_avoid_trap_and_monster(self):
        g = grid(['-------', '-.....-', '-.^M..-', '-.....-', '-------'])
        step = T.findtravelpath(*g, (1, 2), (5, 2))
        self.assertIn(step, [(1, -1), (1, 1)])

    def test_guess_toward_unreachable(self):
        g = grid(['-------', '-...- .', '-------'])
        self.assertEqual(T.findtravelpath(*g, (1, 1), (6, 1)), (1, 0))
        self.assertIsNone(T.findtravelpath(*g, (1, 1), (6, 1), guess=False))

    def test_boulder_glyph_detection(self):
        import nle.nethack as nh
        gl = np.full((3, 5), nh.GLYPH_CMAP_OFF + 19, np.int32)
        self.assertGreaterEqual(T._boulder_idx(), 0)
        gl[1, 2] = nh.GLYPH_OBJ_OFF + T._boulder_idx()
        ter, b, _ = T.terrain_from_glyphs(gl)
        self.assertTrue(b[1, 2])
        self.assertEqual(int(b.sum()), 1)


if __name__ == '__main__':
    unittest.main()
