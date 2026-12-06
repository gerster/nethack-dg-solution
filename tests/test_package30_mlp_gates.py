"""Unit tests for Package 30 calibrated MLP gated override & split disengage hooks."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from autoascend import jf_config
from autoascend.combat.tactical_engine_v2 import MonStatic, SimContext, SimState
from autoascend.combat.tactical_features import (
    FEATURE_DIM,
    PublicMonster,
    PublicTacticalSnapshot,
    extract_sim_leaf_features,
)
from autoascend.combat.tactical_mlp import TacticalValueMLP, get_cached_model
from autoascend.macro_value import MACRO_FEATURE_DIM, MacroValueMLP, get_cached_macro_model
from scripts.tactical_value.train_p30_tactical_models import calibrate_temperature


class TestPackage30MLPGates(unittest.TestCase):
    def test_promoted_package30_defaults_and_bundled_weights(self):
        # Promoted Package 30: 4-ply TE2 Pre-Sokoban calibrated Combat Leaf NN gate
        self.assertTrue(jf_config.P30_TE2_NN_LEAF_GATE_V1)
        self.assertEqual(jf_config.P30_MLP_PRE_PATH, 'weights/p30_pre_state_h30.npz')
        self.assertEqual(jf_config.P30_MLP_PRE_GATE_CUT, 0.25)
        self.assertEqual(jf_config.P30_MLP_PRE_GATE_DELTA, 0.09)
        m = get_cached_model(jf_config.P30_MLP_PRE_PATH)
        self.assertIsNotNone(m)
        self.assertTrue(m.state_only)
        self.assertEqual(m.w1.shape, (FEATURE_DIM, 128))
        # Non-promoted experimental ML hooks stay off by default
        self.assertFalse(jf_config.P30_MLP_GATED_OVERRIDE_V1)
        self.assertFalse(jf_config.P30_MLP_DISENGAGE_SPLIT_V1)
        self.assertEqual(jf_config.P30_MLP_SOKO_GATE_CUT, 0.0)
        self.assertEqual(jf_config.P30_MLP_SOKO41_GATE_CUT, 0.0)
        self.assertEqual(jf_config.P30_MLP_DISENGAGE_PRE_THR, 0.0)
        self.assertEqual(jf_config.P30_MLP_DISENGAGE_SOKO_THR, 0.0)

    def test_extract_sim_leaf_features_reflects_kills_hp_and_elbereth(self):
        sw = np.ones((10, 10), dtype=bool)
        snap = PublicTacticalSnapshot(
            turn=100, y=5, x=5, hp=40, max_hp=80, pw=10, max_pw=10,
            ac=2, xl=8, str_eff=18, dex=14, con=16, hunger_state=1, burden_tier=0,
            is_fast=False, is_blind=False, is_stunned=False, is_confused=False,
            is_hallu=False, is_polymorphed=False, in_pit_or_engulfed=False,
            has_reflection=False, has_poison_res=True, depth=8, branch=4, level_num=1,
            on_escape_stair=False, dist_escape_stair=5.0, free_walkable_neighbors=8,
            is_corridor_or_doorway=False, on_intact_elbereth=False, can_engrave_dust=True,
            has_burn_elbereth_wand=False, elbereth_blocked=False, pray_safe_500=False,
            pray_desperate_250=False, known_heal_potions=0, known_attack_ray_wands=1,
            known_escape_items=0, ranged_ammo=5, est_melee_dpt=15.0,
            hurt_or_shot_recently=True, pyrolisk_gaze_exposed=False,
            current_fight_outlook=0.2, turns_in_encounter=3,
            monsters=(PublicMonster(5, 6, 'leocrotta', 6, 18, 20.0, 27.0, False, False, False),),
            seen_walkable=sw, seen_escape_stairs=frozenset({(5, 2)}),
        )
        ms = MonStatic(
            name='leocrotta', speed=18.0, ac=4, level=6, exp_dmg_act=12.0,
            burst95_act=20.0, special_act=0.0, ranged_dmg_act=0.0, ranged_burst_act=0.0,
            respects_elbereth=True, is_stalker=False, is_feye=False, is_spore=False,
            is_pyrolisk=False, resists=frozenset(), max_hp=27.0,
        )
        ctx = SimContext(
            H=10, W=10, walkable=sw, doors=np.zeros((10, 10), dtype=bool),
            boulders=None, objects=np.zeros((10, 10), dtype=np.int16),
            h_speed=12.0, hp_max=80.0, melee_dmg=15.0, ranged_dmg=6.0, ranged_range=5,
            ammo_count=5, can_ranged=True, can_engrave=True, engrave_prob=0.72,
            pray_ok=False, in_soko=True, stairs_dist=None, usable_stairs_mask=None,
            zoo_choke_wall_x=None, mon_statics=(ms,),
        )
        st_danger = SimState(hy=5, hx=5, hp=15.0, p_dead=0.2, elbereth=0.0, escaped=False,
                             resource_cost=0.0, monsters=((5, 6, 0, 20.0, 6.0, 0),))
        st_cleared = SimState(hy=5, hx=5, hp=35.0, p_dead=0.0, elbereth=1.0, escaped=False,
                              resource_cost=0.0, monsters=())
        X = extract_sim_leaf_features(snap, [st_danger, st_cleared], ctx)
        self.assertEqual(X.shape, (2, FEATURE_DIM))
        self.assertTrue(np.all(X[:, 60:] == 0.0))  # Block E strictly zeroed for state_only MLPs
        self.assertLess(X[0, 2], X[1, 2])          # hp_frac lower in danger state
        self.assertEqual(X[0, 30], 0.0)            # no Elbereth
        self.assertEqual(X[1, 30], 1.0)            # intact Elbereth
        self.assertEqual(X[0, 42], 1.0)            # 1 adjacent monster
        self.assertEqual(X[1, 42], 0.0)            # 0 adjacent monsters after kill

    def test_macro_value_mlp_roundtrip(self):
        rng = np.random.default_rng(13)
        d = MACRO_FEATURE_DIM
        m = MacroValueMLP(
            w1=rng.normal(0.0, 0.1, (d, 16)).astype(np.float32),
            b1=np.zeros(16, dtype=np.float32),
            w2=rng.normal(0.0, 0.1, (16, 8)).astype(np.float32),
            b2=np.zeros(8, dtype=np.float32),
            w3=rng.normal(0.0, 0.1, (8, 2)).astype(np.float32),
            b3=np.zeros(2, dtype=np.float32),
            mean=np.zeros(d, dtype=np.float32),
            std=np.ones(d, dtype=np.float32),
        )
        s0 = np.zeros(d, dtype=np.float32)
        s1 = s0.copy()
        s1[-1] = 1.0
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'macro_test.npz'
            m.save(p)
            loaded = get_cached_macro_model(str(p))
            self.assertIsInstance(loaded, MacroValueMLP)
            self.assertAlmostEqual(m.counterfactual_delta(s1, s0), loaded.counterfactual_delta(s1, s0), places=6)

    def test_temperature_calibration_reduces_overconfident_bce(self):
        rng = np.random.default_rng(7)
        d = FEATURE_DIM
        X = rng.normal(0.0, 1.0, (400, d)).astype(np.float32)
        # True log-odds = 0.8 * x0, model is 3x overconfident (2.4 * x0)
        true_p = 1.0 / (1.0 + np.exp(-0.8 * X[:, 0]))
        y = (rng.random(400) < true_p).astype(np.float32)
        w = np.ones(400, dtype=np.float32)

        w1 = np.zeros((d, 8), dtype=np.float32)
        w1[0, 0] = 1.0
        w1[0, 1] = -1.0
        w2 = np.zeros((8, 4), dtype=np.float32)
        w2[0, 0] = 1.0
        w2[1, 1] = 1.0
        w3 = np.zeros((4, 2), dtype=np.float32)
        w3[0, 0] = 2.4
        w3[1, 0] = -2.4
        model = TacticalValueMLP(
            w1=w1, b1=np.zeros(8, dtype=np.float32),
            w2=w2, b2=np.zeros(4, dtype=np.float32),
            w3=w3, b3=np.zeros(2, dtype=np.float32),
            mean=np.zeros(d, dtype=np.float32),
            std=np.ones(d, dtype=np.float32),
            state_only=True,
        )
        cal_model, T_opt, brier, ece = calibrate_temperature(model, X, y, w)
        self.assertGreater(T_opt, 1.5)
        self.assertLess(brier, 0.25)
        self.assertLess(ece, 0.10)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'cal_test.npz'
            cal_model.save(p)
            loaded = TacticalValueMLP.load(p)
            p1, h1 = cal_model.predict_batch(X[:10])
            p2, h2 = loaded.predict_batch(X[:10])
            np.testing.assert_allclose(p1, p2, atol=1e-6)
            np.testing.assert_allclose(h1, h2, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
