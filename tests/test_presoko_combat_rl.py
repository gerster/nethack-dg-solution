"""Unit tests for Part 1B Pre-Sokoban Encounter-Scoped Flat 1-Turn Combat RL."""
import tempfile
import types
import unittest
from pathlib import Path

import nle.nethack as nh
import numpy as np

from autoascend import jf_config
from autoascend.glyph import G, Hunger
from autoascend.level import Level
from autoascend.presoko_combat_rl.actions import (
    ACT_ELBERETH,
    ACT_MOVE_BASE,
    ACT_PRAY,
    ACT_WAIT,
    ACT_YIELD,
    NUM_ACTIONS,
    compute_action_mask,
)
from autoascend.presoko_combat_rl.controller import PreSokoCombatRLController
from autoascend.presoko_combat_rl.features import (
    GRID_CHANNELS,
    GRID_SIZE,
    MON_ENC_DIM,
    MON_ENC_TABLE,
    MON_VOCAB_SIZE,
    VEC_DIM,
    _MNAME_TO_SPECIES_ID,
    extract_presoko_combat_features,
)
from autoascend.presoko_combat_rl.numpy_policy import HIDDEN_DIM, NumpyPreSokoCombatPolicy


def _make_stub_agent(*, dnum=Level.DUNGEONS_OF_DOOM, dlvl=3, hp=50, hpmax=65, mons=(), inv_items=()):
    ag = types.SimpleNamespace()
    H, W = 21, 79
    objs = np.full((H, W), int(nh.GLYPH_CMAP_OFF), dtype=np.int32)
    walk = np.ones((H, W), dtype=bool)
    walk[0, :] = False
    walk[-1, :] = False
    walk[:, 0] = False
    walk[:, -1] = False
    glyphs = np.full((H, W), int(nh.GLYPH_CMAP_OFF), dtype=np.int32)
    lv = types.SimpleNamespace(
        dungeon_number=dnum, level_number=dlvl, key=lambda: (dnum, dlvl),
        objects=objs, walkable=walk,
    )
    bl = types.SimpleNamespace(
        y=10, x=20, time=4000, depth=dlvl, experience_level=6,
        hitpoints=hp, max_hitpoints=hpmax, armor_class=1,
        hunger_state=Hunger.NOT_HUNGRY, carrying_capacity=0, constitution=16,
    )
    bl_arr = np.zeros((27,), dtype=np.int64)
    ag.blstats = bl
    ag.last_observation = {'blstats': bl_arr}
    ag.current_level = lambda: lv
    ag.glyphs = glyphs
    ag.message = ''
    ag.last_prayer_turn = 2500
    ag.prayer_failed = False
    ag.character = types.SimpleNamespace(
        role=11, VALKYRIE=11,
        prop=types.SimpleNamespace(blind=False, conf=False, stun=False, hallu=False, sick=False, polymorph=False, fast=False, very_fast=False),
        known_passive_intrinsics=lambda: (),
    )
    pm = np.zeros((H, W), dtype=bool)
    ag.monster_tracker = types.SimpleNamespace(peaceful_monster_mask=pm)
    class _StubItems(list):
        main_hand = None
    ag.inventory = types.SimpleNamespace(
        items=_StubItems(inv_items), engraving_below_me='', engraving_type_below_me='',
        is_known_empty=lambda it: False,
    )
    ag.global_logic = types.SimpleNamespace(dive=types.SimpleNamespace(diving=False, _ignores_elbereth=lambda m: False))
    ag.get_visible_monsters = lambda: list(mons)
    ag.can_engrave = lambda: True
    ag.hands_welded = lambda: False
    ag.has_reflection = lambda: False
    ag.is_safe_to_pray = lambda gap=900: True
    ag.uhunger_weak_estimate = lambda: 40
    return ag


class TestPreSokoCombatRL(unittest.TestCase):
    def test_flags_default_off(self):
        self.assertFalse(jf_config.PRESOKO_COMBAT_RL_V1)
        self.assertFalse(jf_config.PRESOKO_MACRO_RL_V1)
        self.assertFalse(jf_config.SOKO41_RL_COMBAT_V1)

    def test_full_monster_encyclopedia_table(self):
        self.assertEqual(MON_ENC_TABLE.shape, (MON_VOCAB_SIZE, MON_ENC_DIM))
        self.assertTrue(np.all(np.isfinite(MON_ENC_TABLE)))
        self.assertTrue(np.all(MON_ENC_TABLE[0] == 0.0))
        # Soldier ant: fast (18), poison attack (idx 13), poison resist (idx 10)
        sa_id = _MNAME_TO_SPECIES_ID['soldier ant']
        self.assertGreater(MON_ENC_TABLE[sa_id, 1], 0.7)   # speed 18/24 = 0.75
        self.assertEqual(MON_ENC_TABLE[sa_id, 10], 1.0)    # poison resist
        self.assertEqual(MON_ENC_TABLE[sa_id, 13], 1.0)    # poison sting
        # Fire ant: fire resist (idx 6)
        fa_id = _MNAME_TO_SPECIES_ID['fire ant']
        self.assertEqual(MON_ENC_TABLE[fa_id, 6], 1.0)
        # Woodland-elf: sleep resist (idx 8) + ignores Elbereth (idx 23)
        we_id = _MNAME_TO_SPECIES_ID['woodland-elf']
        self.assertEqual(MON_ENC_TABLE[we_id, 8], 1.0)
        self.assertEqual(MON_ENC_TABLE[we_id, 23], 1.0)

    def test_pytorch_numpy_exact_parity_multistep(self):
        import torch
        from autoascend.presoko_combat_rl.model import PreSokoCombatActorCritic

        torch.manual_seed(7)
        pt = PreSokoCombatActorCritic()
        pt.eval()
        np_pol = pt.export_numpy()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'combat_pol.npz'
            np_pol.save(p)
            np_pol2 = NumpyPreSokoCombatPolicy.load(p)

        rng = np.random.default_rng(123)
        h_np = np_pol2.init_hidden()
        h_pt = torch.zeros((1, HIDDEN_DIM), dtype=torch.float32)
        for _ in range(3):
            g = rng.normal(0.0, 0.5, size=(GRID_CHANNELS, GRID_SIZE, GRID_SIZE)).astype(np.float32)
            # Populate real species IDs in ch24 (0=empty, soldier ant, fire ant, woodland-elf)
            sids = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
            sids[10, 11] = float(_MNAME_TO_SPECIES_ID['soldier ant'])
            sids[9, 10] = float(_MNAME_TO_SPECIES_ID['woodland-elf'])
            g[24] = sids
            v = rng.normal(0.0, 0.5, size=(VEC_DIM,)).astype(np.float32)
            mask = np.ones((NUM_ACTIONS,), dtype=bool)
            mask[3] = False
            mask[18] = False

            lg_np, val_np, h_np = np_pol2.forward(g, v, h_np, mask)
            with torch.no_grad():
                lg_pt, val_pt, h_pt = pt.forward_step(
                    torch.from_numpy(g).unsqueeze(0),
                    torch.from_numpy(v).unsqueeze(0),
                    h_pt,
                    torch.from_numpy(mask).unsqueeze(0),
                )
            lg_pt_np = lg_pt.squeeze(0).numpy()
            for a in range(NUM_ACTIONS):
                if mask[a]:
                    self.assertAlmostEqual(float(lg_np[a]), float(lg_pt_np[a]), places=4)
            self.assertAlmostEqual(float(val_np), float(val_pt.item()), places=4)
            self.assertLess(float(np.max(np.abs(h_np - h_pt.squeeze(0).numpy()))), 1e-4)

    def test_features_mask_and_soko_isolation(self):
        # 1. Floating eye adjacent: melee into N (idx 0) must be masked out!
        fe_mon = types.SimpleNamespace(mname='floating eye', mnum=_MNAME_TO_SPECIES_ID['floating eye'] - 1, mlevel=2)
        sa_mon = types.SimpleNamespace(mname='soldier ant', mnum=_MNAME_TO_SPECIES_ID['soldier ant'] - 1, mlevel=3)
        ag = _make_stub_agent(mons=[(1, 9, 20, fe_mon, None), (2, 10, 22, sa_mon, None)])
        g, v = extract_presoko_combat_features(ag)
        self.assertEqual(g.shape, (GRID_CHANNELS, GRID_SIZE, GRID_SIZE))
        self.assertEqual(v.shape, (VEC_DIM,))
        self.assertTrue(np.all(np.isfinite(g)) and np.all(np.isfinite(v)))
        self.assertEqual(int(g[24, 9, 10]), _MNAME_TO_SPECIES_ID['floating eye'])
        self.assertEqual(int(g[24, 10, 12]), _MNAME_TO_SPECIES_ID['soldier ant'])
        mask = compute_action_mask(ag)
        self.assertFalse(mask[ACT_MOVE_BASE + 0])  # N = floating eye -> VETOED!
        self.assertTrue(mask[ACT_ELBERETH])
        self.assertTrue(mask[ACT_YIELD])  # 1-turn DEFER_TO_PKG34 is always legal

        # 2. Strict Sokoban isolation: inside dnum==4, should_control is ALWAYS False!
        import torch
        from autoascend.presoko_combat_rl.model import PreSokoCombatActorCritic
        np_pol = PreSokoCombatActorCritic().export_numpy()
        ag_soko = _make_stub_agent(dnum=Level.SOKOBAN, dlvl=4, mons=[(1, 10, 21, sa_mon, None)])
        ctrl_soko = PreSokoCombatRLController(ag_soko, policy=np_pol)
        self.assertFalse(ctrl_soko.should_control(ag_soko))

        # Outside Sokoban with soldier ant at dist 2 -> should_control is True!
        ctrl_pre = PreSokoCombatRLController(ag, policy=np_pol)
        self.assertTrue(ctrl_pre.should_control(ag))

    def test_tactical_fast_mask_short_circuit_and_recorder_modes(self):
        from autoascend.presoko_combat_rl.controller import CombatTrajectoryRecorder
        from autoascend.presoko_combat_rl.features import _bfs_to_glyphs

        sa_mon = types.SimpleNamespace(mname='soldier ant', mnum=_MNAME_TO_SPECIES_ID['soldier ant'] - 1, mlevel=3)
        ag = _make_stub_agent(mons=[(2, 10, 22, sa_mon, None)])

        # Fast tactical mask with allow_elbereth=False, allow_stairs=False must match full mask post-filtered
        m_fast = compute_action_mask(ag, tactical_only=True, allow_elbereth=False, allow_stairs=False)
        m_full = compute_action_mask(ag)
        m_full[ACT_MOVE_BASE:ACT_MOVE_BASE + 8] = False
        m_full[16] = False  # ACT_THROW_RANGED
        m_full[ACT_WAIT] = False
        m_full[ACT_ELBERETH] = False
        m_full[26] = False  # ACT_STAIRS
        m_full[ACT_YIELD] = True
        self.assertTrue(np.array_equal(m_fast, m_full))
        # With empty inventory, healthy HP, and stairs/elbereth disabled, ONLY ACT_YIELD is legal
        self.assertFalse(bool(m_fast[:ACT_YIELD].any()))
        self.assertTrue(bool(m_fast[ACT_YIELD]))

        # Short-circuit: controller defers without calling policy.select_action or recording grids
        class _FailIfCalledPolicy:
            def init_hidden(self):
                return np.zeros((HIDDEN_DIM,), dtype=np.float32)

            def select_action(self, *a, **kw):
                raise AssertionError('select_action should be short-circuited when only ACT_YIELD is legal')

        prev_elb = jf_config.PRESOKO_COMBAT_RL_ALLOW_ELBERETH
        prev_st = jf_config.PRESOKO_COMBAT_RL_ALLOW_STAIRS
        try:
            jf_config.PRESOKO_COMBAT_RL_ALLOW_ELBERETH = False
            jf_config.PRESOKO_COMBAT_RL_ALLOW_STAIRS = False
            rec = CombatTrajectoryRecorder(store_obs=True, grid_dtype=np.float16)
            ctrl = PreSokoCombatRLController(ag, policy=_FailIfCalledPolicy(), tactical_only=True, recorder=rec)
            gen = ctrl.strategy().strategy()
            self.assertFalse(next(gen))
            self.assertEqual(len(rec.actions), 0)
            self.assertEqual(len(rec.grids), 0)
        finally:
            jf_config.PRESOKO_COMBAT_RL_ALLOW_ELBERETH = prev_elb
            jf_config.PRESOKO_COMBAT_RL_ALLOW_STAIRS = prev_st

        # Eval recorder (store_obs=False) tracks actions/turns with zero grid memory
        rec_eval = CombatTrajectoryRecorder(store_obs=False)
        g0 = np.zeros((GRID_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        v0 = np.zeros((VEC_DIM,), dtype=np.float32)
        rec_eval.record(g0, v0, m_fast, ACT_YIELD, 0.0, 0.0, 123)
        self.assertEqual(rec_eval.actions, [ACT_YIELD])
        self.assertEqual(rec_eval.turns, [123])
        self.assertEqual(len(rec_eval.grids), 0)

        # _bfs_to_glyphs fast path: stair at (10, 23) -> distance 3 from (10, 20)
        lv = ag.current_level()
        lv.objects[10, 23] = next(iter(G.STAIR_UP))
        dmap, rc = _bfs_to_glyphs(lv, set(G.STAIR_UP), max_dist=10)
        self.assertEqual(rc, 0)
        self.assertEqual(int(dmap[10, 23]), 0)
        self.assertEqual(int(dmap[10, 20]), 3)


if __name__ == '__main__':
    unittest.main()
