"""Unit tests + automated 0-bit leakage audit for the Tactical Leaf Value MLP."""
from __future__ import annotations

import ast
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import nle.nethack as nh
import numpy as np

from autoascend import jf_config
from autoascend.combat.tactical_features import (
    FEATURE_CLAMP_BOUNDS,
    FEATURE_DIM,
    FEATURE_NAMES,
    FEATURE_SCHEMA_SHA256,
    capture_public_tactical_snapshot,
    compute_sample_weight,
    extract_action_features,
    extract_base_features,
)
from autoascend.combat.tactical_logger import TacticalEpisodeLogger
from autoascend.combat.tactical_mlp import TacticalValueMLP, train_tactical_mlp
from autoascend.glyph import G, MON, SS
from autoascend.level import Level
from autoascend.macro_value import MACRO_FEATURE_DIM, MACRO_SCHEMA_SHA256, MacroValueEnsemble, extract_macro_features
from scripts.tactical_value.build_dataset import _is_noncombat_starvation, _is_truncated_episode, label_episode
from scripts.tactical_value.train_macro_ensemble import compute_soko_progress, train_macro_ensemble
from scripts.tactical_value.train_tactical_mlp import split_by_run_id
from tests.test_soko_top_fixes import _make_agent, _make_level


class TestZeroPeekingLeakageAudit(unittest.TestCase):
    """Automated 0-bit leakage verification (static AST + hidden-state mutation)."""

    FORBIDDEN_ATTRS = frozenset({
        'nethack', 'unwrapped', '_nethack', 'rng', 'seed', 'true_name',
        'true_buc', 'hidden_hp', 'monster_hp', 'mhp', 'mhpmax', 'msleeping',
    })

    def test_static_ast_forbids_hidden_simulator_access(self):
        repo_root = Path(__file__).resolve().parents[1]
        for rel in (
            Path('autoascend') / 'combat' / 'tactical_features.py',
            Path('autoascend') / 'macro_value.py',
        ):
            src_path = repo_root / rel
            tree = ast.parse(src_path.read_text(encoding='utf-8'))
            found = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in self.FORBIDDEN_ATTRS:
                    found.append(node.attr)
            self.assertEqual(found, [], f'{rel}: Forbidden hidden-state attributes referenced: {found}')

    def test_bit_exact_invariance_under_hidden_state_mutation(self):
        """Mutating unexplored tiles, hidden monster attrs, and unidentified BUC must change 0 bits."""
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.seen = np.zeros((21, 79), dtype=bool)
        lv.seen[7:14, 7:14] = True  # only local 7x7 window is publicly seen

        leo_pm = MON.permonst(MON.from_name('leocrotta'))
        leo = (1, 10, 11, leo_pm, MON.from_name('leocrotta'))
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=65, hpmax=100, time=18000, monsters=[leo])
        ag.blstats.depth = 4
        ag.blstats.armor_class = -2
        ag.blstats.experience_level = 9
        ag.blstats.strength_percentage = 18
        ag.blstats.dexterity = 14
        ag.blstats.constitution = 16
        ag.blstats.hunger_state = 1
        ag.blstats.carrying_capacity = 0
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        ag.has_reflection = lambda: False
        ag.in_pit = lambda: False
        ag.can_engrave = lambda: True
        ag._elbereth_wand = lambda: None
        ag.elbereth_blocked = lambda: False
        ag.is_safe_to_pray = lambda limit=500: True
        ag._hurt_recently = lambda turns=3: False
        ag.fight_outlook = lambda mons=None: 0.25
        dive.shot_recently = lambda: False
        dive.pyrolisk_gaze_exposed = lambda: False
        dive._melee_ignores_elbereth = lambda _m: False
        # Unshadow Agent.losing_fight stubbed by _make_agent
        del ag.losing_fight

        # Unidentified potion with hidden true_name/hidden BUC that must NEVER leak
        unk_pot = types.SimpleNamespace(
            category=nh.POTION_CLASS, count=2, equipped=False, text='a ruby potion',
            is_unambiguous=lambda: False, is_thrown_projectile=lambda: False,
            object=types.SimpleNamespace(name='full healing'),
            objs=[types.SimpleNamespace(name='full healing'), types.SimpleNamespace(name='booze')],
            true_buc='blessed',
        )
        ag.inventory = types.SimpleNamespace(
            items=[unk_pot], engraving_below_me='', is_known_empty=lambda _w: False,
        )
        cand_actions = [('melee', 0, 1), ('move', 0, -1), ('elbereth',), ('wait',)]

        snap1 = capture_public_tactical_snapshot(ag, monsters=[leo])
        base1 = extract_base_features(snap1)
        act1 = extract_action_features(snap1, cand_actions)

        # Mutate UNEXPLORED tiles (outside seen 7:14, 7:14) with stairs, walls, traps!
        rng = np.random.default_rng(12345)
        lv.objects[0:6, :] = next(iter(G.STAIR_DOWN))
        lv.walkable[0:6, :] = False
        lv.objects[15:21, :] = next(iter(G.WALL))
        # Mutate unidentified potion's hidden identity/BUC
        unk_pot.object = types.SimpleNamespace(name='poison')
        unk_pot.true_buc = 'cursed'
        # Attach hidden simulator noise
        ag._hidden_rng_state = rng.integers(0, 10**9)

        snap2 = capture_public_tactical_snapshot(ag, monsters=[leo])
        base2 = extract_base_features(snap2)
        act2 = extract_action_features(snap2, cand_actions)

        self.assertTrue(np.array_equal(base1, base2), 'Base features leaked hidden state!')
        self.assertTrue(np.array_equal(act1, act2), 'Action features leaked hidden state!')
        self.assertEqual(base1.shape, (FEATURE_DIM,))
        self.assertEqual(act1.shape, (len(cand_actions), FEATURE_DIM))
        self.assertTrue(np.all(np.isfinite(act1)))
        # Ensure clamp bounds respected
        self.assertTrue(np.all(act1 >= FEATURE_CLAMP_BOUNDS[:, 0] - 1e-6))
        self.assertTrue(np.all(act1 <= FEATURE_CLAMP_BOUNDS[:, 1] + 1e-6))
        # High-risk 4:1 leocrotta must get 2.5x sample weight
        self.assertEqual(compute_sample_weight(snap1), 2.5)


class TestLabelHygieneAndPureNumpyMLP(unittest.TestCase):
    def test_truncation_and_starvation_label_hygiene_and_encounter_cap(self):
        # Truncated non-prize run -> MUST be flagged truncated
        self.assertTrue(_is_truncated_episode(
            {'status': 'valid', 'finish_sokoban': False},
            {'cause_of_death': '', 'end_status': 'timeout', 'error': None},
        ))
        self.assertTrue(_is_truncated_episode(
            {'status': 'invalid', 'finish_sokoban': False},
            {'cause_of_death': 'killed by an orc', 'end_status': '1', 'error': None},
        ))
        # Valid prize win -> NOT truncated
        self.assertFalse(_is_truncated_episode(
            {'status': 'valid', 'finish_sokoban': True},
            {'cause_of_death': None, 'end_status': '0', 'error': None},
        ))
        # Pure starvation with 0 nearby hostiles -> excluded from combat death labels
        self.assertTrue(_is_noncombat_starvation(
            {'cause_of_death': 'died of starvation'}, np.array([0, 0, 0, 0, 0], dtype=np.int16)
        ))
        # Starvation while surrounded -> kept
        self.assertFalse(_is_noncombat_starvation(
            {'cause_of_death': 'died of starvation'}, np.array([0, 0, 1, 2, 2], dtype=np.int16)
        ))

        # Test encounter row cap (<= 25) and H=30 encounter-bounded targets
        n_rows = 80
        X = np.zeros((n_rows, FEATURE_DIM), dtype=np.float32)
        turns = np.arange(1000, 1000 + n_rows, dtype=np.int32)
        hps = np.linspace(100, 20, n_rows, dtype=np.int32)
        max_hps = np.full(n_rows, 100, dtype=np.int32)
        enc_ids = np.ones(n_rows, dtype=np.int32)
        weights = np.full(n_rows, 2.5, dtype=np.float32)
        act_fams = np.zeros(n_rows, dtype=np.int8)
        tl_turn = np.arange(1000, 1085, dtype=np.int32)
        tl_hp = np.concatenate([hps, np.array([15, 10, 5, 1, 0], dtype=np.int32)])
        tl_branch = np.full(len(tl_turn), Level.SOKOBAN, dtype=np.int16)
        tl_lvl = np.full(len(tl_turn), 1, dtype=np.int16)
        tl_h6 = np.full(len(tl_turn), 2, dtype=np.int16)
        npz_fake = dict(
            X=X, turn=turns, hp=hps, max_hp=max_hps, enc_id=enc_ids,
            weight=weights, act_fam=act_fams, tl_turn=tl_turn, tl_hp=tl_hp,
            tl_branch=tl_branch, tl_lvl=tl_lvl, tl_hostiles_r6=tl_h6,
        )
        Xo, yso, ydo, yeo, wo, rido, eido, to = label_episode(
            npz_fake, run_id=975000001, died_in_combat=True, finish_sokoban=False,
            horizon=30, max_per_encounter=25,
        )
        self.assertEqual(len(Xo), 25)
        # Early rows (t=1000..1009, >35t before death at t=1084) survived the 30t horizon
        self.assertEqual(float(yso[0]), 1.0)
        # Late rows near death (t >= 1050) labeled as combat death (y_surv = 0, end_hp = 0)
        self.assertEqual(float(yso[-1]), 0.0)
        self.assertEqual(float(yeo[-1]), 0.0)
        self.assertLess(float(ydo[-1]), 0.0)

    def test_pure_numpy_mlp_trains_saves_loads_and_runs_fast(self):
        rng = np.random.default_rng(7)
        n = 2400
        X = rng.normal(0.0, 0.3, (n, FEATURE_DIM)).astype(np.float32)
        X[:, 2] = rng.uniform(0.05, 1.0, n).astype(np.float32)    # realistic hp_frac
        X[:, 46] = rng.uniform(0.0, 2.0, n).astype(np.float32)    # realistic adj_dpt_over_hp
        X = np.clip(X, FEATURE_CLAMP_BOUNDS[:, 0], FEATURE_CLAMP_BOUNDS[:, 1])
        # Ground-truth synthetic signal on hp_frac (idx 2) and adj_dpt_over_hp (idx 46)
        signal = 5.0 * X[:, 2] - 3.0 * X[:, 46] + 0.5
        p_true = 1.0 / (1.0 + np.exp(-signal))
        y_surv = (rng.uniform(0.0, 1.0, n) < p_true).astype(np.float32)
        y_dhp = np.clip(0.3 * X[:, 2] - 0.5 * X[:, 46], -1.0, 0.5).astype(np.float32)
        weights = np.ones(n, dtype=np.float32)
        run_ids = rng.integers(1, 41, size=n, dtype=np.int64)

        tr, va, n_tr, n_va = split_by_run_id(run_ids, val_frac=0.2, seed=42)
        self.assertTrue(set(run_ids[tr].tolist()).isdisjoint(set(run_ids[va].tolist())))

        model, vm = train_tactical_mlp(
            X[tr], y_surv[tr], y_dhp[tr], weights[tr],
            X[va], y_surv[va], y_dhp[va], weights[va],
            hp_target_mode='dhp', epochs=20, batch_size=128, lr=3e-3, state_only=True, seed=42,
        )
        self.assertGreater(vm['auc'], 0.75)
        baseline_mae = float(np.mean(np.abs(y_dhp[va] - y_dhp[tr].mean())))
        self.assertLess(vm['hp_mae'], baseline_mae * 0.75)
        # Verify state_only=True produces bit-exact invariance to Block E action tags [60:]
        X_mut = X[:16].copy()
        X_mut[:, 60:] = 1.0 - X_mut[:, 60:]
        self.assertTrue(np.array_equal(model.score_actions(X[:16]), model.score_actions(X_mut)))

        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / 'mlp_dhp.npz'
            model.save(wp)
            loaded = TacticalValueMLP.load(wp)
            self.assertEqual(loaded.schema_sha256, FEATURE_SCHEMA_SHA256)
            p1, h1 = model.predict_batch(X[:16])
            p2, h2 = loaded.predict_batch(X[:16])
            self.assertTrue(np.allclose(p1, p2, atol=1e-6))
            self.assertTrue(np.allclose(h1, h2, atol=1e-6))

            # Verify fast batched inference (~16 candidates well under 2ms even on loaded CPU)
            batch16 = X[:16]
            t0 = time.perf_counter()
            for _ in range(100):
                loaded.score_actions(batch16)
            avg_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
            self.assertLess(avg_ms, 2.0)

    def test_tactical_logger_flushes_valid_npz(self):
        lv = _make_level(key=(Level.SOKOBAN, 2), holes_filled=False)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.seen = np.ones((21, 79), dtype=bool)
        orc = (1, 10, 11, MON.permonst(MON.from_name('hill orc')), MON.from_name('hill orc'))
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=80, hpmax=90, time=15000, monsters=[orc])
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        ag.has_reflection = lambda: False
        ag.in_pit = lambda: False
        ag.can_engrave = lambda: True
        ag._elbereth_wand = lambda: None
        ag.elbereth_blocked = lambda: False
        ag.is_safe_to_pray = lambda limit=500: True
        ag._hurt_recently = lambda turns=3: False
        ag.fight_outlook = lambda mons=None: 0.7
        ag.inventory = types.SimpleNamespace(items=[], engraving_below_me='', is_known_empty=lambda _w: False)
        dive.shot_recently = lambda: False
        dive.pyrolisk_gaze_exposed = lambda: False
        dive._melee_ignores_elbereth = lambda _m: False
        # Unshadow Agent.losing_fight stubbed by _make_agent
        del ag.losing_fight

        with tempfile.TemporaryDirectory() as td:
            lg = TacticalEpisodeLogger(td)
            lg.note_turn(ag)
            snap = capture_public_tactical_snapshot(ag, monsters=[orc])
            lg.record_combat_step(snap, chosen_action=('melee', 0, 1))
            out_p = lg.flush(reason='test')
            self.assertIsNotNone(out_p)
            d = np.load(out_p, allow_pickle=False)
            self.assertEqual(d['X'].shape, (1, FEATURE_DIM))
            self.assertEqual(int(d['tl_turn'][0]), 15000)
            self.assertEqual(d['macro_X'].shape, (1, MACRO_FEATURE_DIM))


class TestMacroEnsembleAndLiveHooks(unittest.TestCase):
    def test_macro_features_zero_peeking_and_ensemble_roundtrip(self):
        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 3), holes_filled=False)
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=60, hpmax=70, time=9000, monsters=[])
        ag.blstats.experience_level = 7
        ag.blstats.depth = 3
        ag.blstats.armor_class = 0
        ag.blstats.strength_percentage = 18
        ag.blstats.dexterity = 14
        ag.blstats.constitution = 16
        ag.blstats.gold = 250
        ag.has_reflection = lambda: False
        ag.is_safe_to_pray = lambda limit=500: True
        unk_pot = types.SimpleNamespace(
            category=nh.POTION_CLASS, count=1, equipped=False, text='a milky potion',
            is_unambiguous=lambda: False, is_thrown_projectile=lambda: False,
            object=types.SimpleNamespace(name='full healing'),
            true_buc='blessed',
        )
        ag.inventory = types.SimpleNamespace(items=[unk_pot], is_known_empty=lambda _w: False)
        v1 = extract_macro_features(ag, action_advance_soko=1.0)
        # Mutate hidden item identity/BUC and unseen tiles -> must change 0 bits
        unk_pot.object = types.SimpleNamespace(name='acid')
        unk_pot.true_buc = 'cursed'
        ag._hidden_seed = 999999
        v2 = extract_macro_features(ag, action_advance_soko=1.0)
        self.assertTrue(np.array_equal(v1, v2))
        self.assertEqual(v1.shape, (MACRO_FEATURE_DIM,))

        # Train synthetic MacroValueEnsemble, save/load, and verify counterfactual delta
        rng = np.random.default_rng(11)
        n = 600
        X = rng.normal(0.0, 0.3, (n, MACRO_FEATURE_DIM)).astype(np.float32)
        X[:, 0] = rng.uniform(0.2, 0.8, n).astype(np.float32)    # xl_norm
        X[:, -1] = rng.integers(0, 2, size=n).astype(np.float32) # action_advance_soko
        # Higher XL + advance_soko -> higher win & progress
        logits = 6.0 * (X[:, 0] - 0.5) + 2.0 * X[:, -1] - 0.8
        p = 1.0 / (1.0 + np.exp(-logits))
        yw = (rng.uniform(0.0, 1.0, n) < p).astype(np.float32)
        yp = np.clip(0.2 + 0.6 * X[:, 0] + 0.2 * X[:, -1] + rng.normal(0, 0.05, n), 0.0, 1.0).astype(np.float32)
        w = np.ones(n, dtype=np.float32)
        rids = rng.integers(1, 61, size=n, dtype=np.int64)
        tr, va, _, _ = split_by_run_id(rids, val_frac=0.2, seed=7)
        model, metrics = train_macro_ensemble(X[tr], yw[tr], yp[tr], w[tr], X[va], yw[va], yp[va], seed=7)
        self.assertGreater(metrics['val_auc_ens'], 0.72)
        s0 = np.zeros(MACRO_FEATURE_DIM, dtype=np.float32)
        s0[0] = 0.4
        s1 = s0.copy()
        s1[-1] = 1.0
        self.assertGreater(model.counterfactual_delta(s1, s0), 0.0)
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / 'macro.pkl'
            model.save(mp)
            loaded = MacroValueEnsemble.load(mp)
            self.assertEqual(loaded.schema_sha256, MACRO_SCHEMA_SHA256)
            self.assertAlmostEqual(loaded.counterfactual_delta(s1, s0), model.counterfactual_delta(s1, s0), places=5)

    def test_tactical_mlp_disengage_hook_in_losing_fight(self):
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.seen = np.ones((21, 79), dtype=bool)
        leo = (1, 10, 11, MON.permonst(MON.from_name('leocrotta')), MON.from_name('leocrotta'))
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=55, hpmax=100, time=18000, monsters=[leo])
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        ag.has_reflection = lambda: False
        ag.in_pit = lambda: False
        ag.can_engrave = lambda: True
        ag._elbereth_wand = lambda: None
        ag.elbereth_blocked = lambda: False
        ag.is_safe_to_pray = lambda limit=500: True
        ag._hurt_recently = lambda turns=3: False
        ag.fight_outlook = lambda mons=None: 0.45  # above crude losing threshold
        ag.fight_monsters = lambda: [leo]
        ag.inventory = types.SimpleNamespace(items=[], engraving_below_me='', is_known_empty=lambda _w: False)
        dive.shot_recently = lambda: False
        dive.pyrolisk_gaze_exposed = lambda: False
        dive._melee_ignores_elbereth = lambda _m: False
        # Unshadow Agent.losing_fight stubbed by _make_agent
        del ag.losing_fight

        fake_low = types.SimpleNamespace(predict_batch=lambda X: (np.array([0.60], dtype=np.float32), np.array([-0.4], dtype=np.float32)))
        fake_high = types.SimpleNamespace(predict_batch=lambda X: (np.array([0.96], dtype=np.float32), np.array([0.0], dtype=np.float32)))

        with mock.patch.object(jf_config, 'TACTICAL_MLP_DISENGAGE_V1', True), \
             mock.patch.object(jf_config, 'TACTICAL_MLP_DISENGAGE_THR', 0.85), \
             mock.patch.object(jf_config, 'TACTICAL_VALUE_MLP_PATH', '/tmp/fake.npz'):
            with mock.patch('autoascend.combat.tactical_mlp.get_cached_model', return_value=fake_low):
                ag._tactical_disengage_cache = None
                self.assertTrue(ag.losing_fight())
            with mock.patch('autoascend.combat.tactical_mlp.get_cached_model', return_value=fake_high):
                ag._tactical_disengage_cache = None
                self.assertFalse(ag.losing_fight())

    def test_macro_progress_helper(self):
        self.assertEqual(compute_soko_progress(True, np.array([0]), np.array([1])), 1.0)
        self.assertEqual(compute_soko_progress(False, np.array([0, Level.SOKOBAN]), np.array([6, 1])), 0.75)
        self.assertEqual(compute_soko_progress(False, np.array([0, Level.SOKOBAN]), np.array([6, 4])), 0.35)
        self.assertEqual(compute_soko_progress(False, np.array([0, 0]), np.array([1, 7])), 0.15)
        self.assertEqual(compute_soko_progress(False, np.array([0, 0]), np.array([1, 3])), 0.0)


if __name__ == '__main__':
    unittest.main()
