"""Unit tests for UnifiedCombatController and C++17 in-tree NNUE leaf parity."""
from __future__ import annotations

import time
import unittest

import numpy as np

from autoascend import jf_config
from autoascend.combat.tactical_engine_v2 import (
    MonStatic,
    SimContext,
    SimState,
    _precompute_deg_map,
    beam_expectimax_search,
)
from autoascend.combat.tactical_features import (
    PublicMonster,
    PublicTacticalSnapshot,
    extract_sim_leaf_features,
)
from autoascend.combat.tactical_mlp import get_cached_model
from autoascend.combat.unified_combat import (
    NN_DYN_INDICES,
    NN_STATIC_INDICES,
    UnifiedCombatController,
    build_nn_pack,
)


def _make_scene():
    H, W = 21, 79
    walkable = np.zeros((H, W), dtype=bool)
    walkable[4:16, 10:30] = True
    # Add a 1-wide corridor on the left
    walkable[10, 4:10] = True
    doors = np.zeros((H, W), dtype=bool)
    doors[10, 10] = True
    objects = np.zeros((H, W), dtype=np.int16)
    usable_stairs = np.zeros((H, W), dtype=bool)
    usable_stairs[10, 5] = True
    stairs_dist = np.full((H, W), -1, dtype=np.int16)
    for x in range(4, 30):
        stairs_dist[10, x] = abs(x - 5)

    mon_statics = (
        MonStatic(
            name='soldier ant', speed=18.0, ac=3, level=6,
            exp_dmg_act=8.5, burst95_act=17.0, special_act=6.0,
            ranged_dmg_act=0.0, ranged_burst_act=0.0,
            respects_elbereth=True, is_stalker=False, is_feye=False,
            is_spore=False, is_pyrolisk=False, resists=frozenset(),
            max_hp=27.0, is_cancellable=False,
        ),
        MonStatic(
            name='hill orc', speed=9.0, ac=6, level=2,
            exp_dmg_act=4.0, burst95_act=9.0, special_act=0.0,
            ranged_dmg_act=0.0, ranged_burst_act=0.0,
            respects_elbereth=True, is_stalker=False, is_feye=False,
            is_spore=False, is_pyrolisk=False, resists=frozenset(),
            max_hp=12.0, is_cancellable=False,
        ),
        MonStatic(
            name='gnome king', speed=6.0, ac=5, level=5,
            exp_dmg_act=5.0, burst95_act=10.0, special_act=0.0,
            ranged_dmg_act=12.0, ranged_burst_act=20.0,
            respects_elbereth=True, is_stalker=False, is_feye=False,
            is_spore=False, is_pyrolisk=False, resists=frozenset(),
            max_hp=22.0, is_cancellable=False,
        ),
    )

    deg_map = _precompute_deg_map(walkable, None)
    ctx = SimContext(
        H=H, W=W, walkable=walkable, doors=doors, boulders=None,
        objects=objects, h_speed=12.0, hp_max=72.0, melee_dmg=11.0,
        ranged_dmg=6.5, ranged_range=6, ammo_count=8, can_ranged=True,
        can_engrave=True, engrave_prob=0.72, pray_ok=True, in_soko=False,
        stairs_dist=stairs_dist, usable_stairs_mask=usable_stairs,
        zoo_choke_wall_x=None, mon_statics=mon_statics,
        best_wand_name='cold', best_wand_dmg=21.0, deg_map=deg_map,
    )

    root = SimState(
        hy=10, hx=12, hp=34.0, p_dead=0.0, elbereth=0.0,
        escaped=False, resource_cost=0.0,
        monsters=(
            (10, 13, 0, 22.0, 6.0, 0),
            (11, 13, 1, 10.0, 6.0, 0),
            (10, 16, 2, 22.0, 6.0, 0),
        ),
    )

    snap = PublicTacticalSnapshot(
        turn=4200, y=10, x=12, hp=34, max_hp=72, pw=18, max_pw=22, ac=1, xl=6,
        str_eff=18, dex=12, con=17, hunger_state=1, burden_tier=0,
        is_fast=False, is_blind=False, is_stunned=False, is_confused=False,
        is_hallu=False, is_polymorphed=False, in_pit_or_engulfed=False,
        has_reflection=False, has_poison_res=False,
        depth=5, branch=0, level_num=5,
        on_escape_stair=False, dist_escape_stair=7.0,
        free_walkable_neighbors=8, is_corridor_or_doorway=False,
        on_intact_elbereth=False, can_engrave_dust=True,
        has_burn_elbereth_wand=False, elbereth_blocked=False,
        pray_safe_500=True, pray_desperate_250=True,
        known_heal_potions=1, known_attack_ray_wands=1, known_escape_items=0,
        ranged_ammo=8, est_melee_dpt=11.0, hurt_or_shot_recently=True,
        pyrolisk_gaze_exposed=False, current_fight_outlook=-0.25,
        turns_in_encounter=3,
        seen_escape_stairs=frozenset({(10, 5)}),
        seen_walkable=walkable,
        monsters=(
            PublicMonster(
                y=10, x=13, mname='soldier ant', mlevel=6, mmove=18,
                dpt=12.75, avg_hp=27.0, ignores_elbereth=False,
                is_stalker=False, is_zapper=False,
            ),
            PublicMonster(
                y=11, x=13, mname='hill orc', mlevel=2, mmove=9,
                dpt=3.0, avg_hp=12.0, ignores_elbereth=False,
                is_stalker=False, is_zapper=False,
            ),
            PublicMonster(
                y=10, x=16, mname='gnome king', mlevel=5, mmove=6,
                dpt=2.5, avg_hp=22.0, ignores_elbereth=False,
                is_stalker=False, is_zapper=True,
            ),
        ),
    )

    root_acts = [
        ('melee', 0, 1),
        ('melee', 1, 1),
        ('move', 0, -1),
        ('move', -1, -1),
        ('ranged', 0, 1),
        ('elbereth',),
        ('wait',),
    ]
    return ctx, root, snap, root_acts


class TestUnifiedCombat(unittest.TestCase):
    def test_defaults_and_validation(self):
        self.assertEqual(jf_config.UNIFIED_COMBAT_MODE, '')
        self.assertEqual(len(NN_DYN_INDICES), 24)
        self.assertEqual(len(NN_STATIC_INDICES), 36)
        self.assertEqual(set(NN_DYN_INDICES) | set(NN_STATIC_INDICES), set(range(60)))
        self.assertEqual(set(NN_DYN_INDICES) & set(NN_STATIC_INDICES), set())
        with self.assertRaises(ValueError):
            UnifiedCombatController('bogus_mode')

    def test_cpp_nnue_exact_parity_with_python_mlp(self):
        model = get_cached_model(jf_config.P30_MLP_PRE_PATH)
        self.assertIsNotNone(model, 'Expected calibrated p30_pre_state_h30.npz to load')

        ctx, root, snap, root_acts = _make_scene()
        w_surv, w_hp, anchor = 40.0, 12.0, 0.85
        nn_pack = build_nn_pack(
            model, snap, ctx.mon_statics,
            nn_mode=0, w_surv=w_surv, w_hp=w_hp, surv_anchor=anchor,
        )
        self.assertIsNotNone(nn_pack)

        def py_leaf_scorer(states):
            X = extract_sim_leaf_features(snap, states, ctx)
            ps, dhp = model.predict_batch(X)
            bon = np.zeros(len(states), dtype=np.float64)
            for i, st in enumerate(states):
                if st.hp <= 0.0:
                    pt = 0.0
                    dh = -1.0
                elif st.escaped:
                    pt = max(0.0, 1.0 - float(st.p_dead)) * 0.999
                    dh = 0.0
                elif not st.monsters:
                    pt = max(0.0, 1.0 - float(st.p_dead)) * 0.995
                    dh = 0.25
                else:
                    pt = max(0.0, 1.0 - float(st.p_dead)) * float(ps[i])
                    dh = float(np.clip(dhp[i], -1.0, 0.5))
                bon[i] = w_surv * (pt - anchor) + w_hp * dh
            return bon

        for depth in (1, 4):
            cpp_res = beam_expectimax_search(root, root_acts, ctx, depth=depth, beam_width=3, nn_pack=nn_pack)
            py_res = beam_expectimax_search(root, root_acts, ctx, depth=depth, beam_width=3, leaf_scorer=py_leaf_scorer)
            self.assertEqual(len(cpp_res), len(py_res))
            for idx, ((c_sc, _c_st), (p_sc, _p_st)) in enumerate(zip(cpp_res, py_res)):
                self.assertAlmostEqual(
                    c_sc, p_sc, delta=1e-3,
                    msg=f'depth={depth} act={root_acts[idx]} cpp={c_sc:.6f} py={p_sc:.6f}',
                )

    def test_pure_nnue_leaf_mode_and_speed(self):
        model = get_cached_model(jf_config.P30_MLP_PRE_PATH)
        self.assertIsNotNone(model)
        ctx, root, snap, root_acts = _make_scene()
        nn_pack = build_nn_pack(
            model, snap, ctx.mon_statics,
            nn_mode=1, w_surv=120.0, w_hp=25.0, surv_anchor=0.85,
        )
        t0 = time.perf_counter()
        for _ in range(50):
            res = beam_expectimax_search(root, root_acts, ctx, depth=4, beam_width=3, nn_pack=nn_pack)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(len(res), len(root_acts))
        for sc, _ in res:
            self.assertTrue(np.isfinite(sc))
        # 50 full 4-ply C++17 NNUE searches must easily finish in < 250ms (<5ms each, usually <0.2ms)
        self.assertLess(dt_ms, 250.0, f'50 4-ply NNUE searches too slow: {dt_ms:.1f}ms')


if __name__ == '__main__':
    unittest.main()
