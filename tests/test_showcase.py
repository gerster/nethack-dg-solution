import tempfile
import unittest
from pathlib import Path

import numpy as np

import showcase


class TestShowcase(unittest.TestCase):
    def test_coolness_ranks_dramatic_deep_prize_run_above_early_death(self):
        boring = {
            "soko_prize": False,
            "reached_41": False,
            "forged_excalibur": False,
            "wishes": 0,
            "max_depth": 2,
            "branches": [0],
            "close_calls": 0,
            "kills": 5,
            "unique_kills": 3,
            "notable_kills": 0,
            "max_xl": 3,
            "best_ac": 6,
            "score": 120,
            "steps": 4000,
            "highlights": [(4000, "finale", "died")],
        }
        epic = {
            "soko_prize": True,
            "reached_41": True,
            "forged_excalibur": True,
            "wishes": 0,
            "max_depth": 14,
            "branches": [0, 2, 4],
            "close_calls": 3,
            "kills": 95,
            "unique_kills": 28,
            "notable_kills": 7,
            "max_xl": 12,
            "best_ac": -6,
            "score": 24000,
            "steps": 42000,
            "highlights": [(1000, "excalibur", "EXCALIBUR"), (20000, "prize", "PRIZE")],
        }
        self.assertGreater(
            showcase.compute_coolness_score(epic),
            showcase.compute_coolness_score(boring) + 120.0,
        )

    def test_build_highlight_windows_merges_overlaps(self):
        hls = [
            (100, "excalibur", "Excalibur"),
            (130, "clutch", "Close call"),
            (500, "prize", "Prize"),
        ]
        wins = showcase.build_highlight_windows(hls, total_steps=600, pre=40, post=30)
        self.assertEqual(len(wins), 2)
        self.assertEqual(wins[0][:2], (60, 160))
        self.assertIn("Excalibur", wins[0][2])
        self.assertIn("Close call", wins[0][2])
        self.assertEqual(wins[1][:2], (460, 530))

    def test_save_and_load_replay_roundtrip(self):
        run = {
            "seed": 975200001,
            "character": "val-dwa-law-fem",
            "max_steps": 500,
            "steps": 5,
            "turns": 3,
            "score": 42,
            "coolness": 12.5,
            "max_depth": 1,
            "max_xl": 1,
            "best_ac": 7,
            "branches": [0],
            "soko_prize": False,
            "kills": 1,
            "close_calls": 0,
            "end_dlevel": "0:1",
            "highlights": [(3, "kill", "Slain: newt!")],
            "actions": np.array([1, 2, 3, 4, 5], dtype=np.uint16),
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rep.npz"
            showcase.save_replay(run, p)
            loaded = showcase.load_replay(p)
            self.assertEqual(loaded["seed"], 975200001)
            self.assertEqual(loaded["highlights"], [(3, "kill", "Slain: newt!")])
            np.testing.assert_array_equal(loaded["actions"], run["actions"])

    def test_notable_monster_word_boundaries_and_deterministic_replay(self):
        self.assertIsNone(showcase._NOTABLE_RE.search("lichen"))
        self.assertIsNotNone(showcase._NOTABLE_RE.search("master lich"))
        self.assertIsNotNone(showcase._NOTABLE_RE.search("jabberwock"))

        run = showcase.scout_seed(975200001, max_steps=120)
        self.assertGreater(run["turns"], 10)
        self.assertLess(run["wall_s"], 30.0)
        # Replaying the exact recorded action tape must reproduce identical end blstats
        import nle.nethack as nh
        env = showcase._make_env(run["character"], max_steps=run["max_steps"])
        try:
            obs = showcase._reset_env(env, run["seed"])
            last_bl = obs["blstats"].copy()
            for act in run["actions"]:
                obs, _r, done, _info = showcase._step_env(env, int(act))
                if int(obs["blstats"][nh.NLE_BL_HPMAX]) > 0:
                    last_bl = obs["blstats"].copy()
                if done:
                    break
        finally:
            env.close()
        self.assertEqual(int(last_bl[nh.NLE_BL_TIME]), run["turns"])
        self.assertEqual(int(last_bl[nh.NLE_BL_SCORE]), run["score"])


if __name__ == "__main__":
    unittest.main()
