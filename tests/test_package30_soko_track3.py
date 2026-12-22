"""Unit tests for Package 30 Track 3 upgrades (100% dnum == 4 / Sokoban):
  - P30_DET_SOKORECOVER_V1 (deterministic sokorecover without 1s/2s/30s wall-clock cutoffs)
  - P30_TE2_ZOO_SEARCH_V1 (physics-exact Sokoban TacticalEngineV2 + safe_striking_path + pyrolisk cover)
"""
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from autoascend import jf_config
from autoascend.combat.tactical_engine_v2 import (
    MonStatic,
    SimContext,
    SimState,
    _wand_effect,
    beam_expectimax_search,
    simulate_ply,
)
from autoascend.combat.wand_safety import safe_striking_path
from autoascend.glyph import G, SS
from autoascend.level import Level
from autoascend.sokorecover import production as sr_prod
from autoascend.sokorecover.search import Limits


def _make_striking_agent(dnum, corridor_tiles, boulder_at=None, hostile_at=None, dlvl=1, top_solved=False):
    H, W = 10, 10
    objs = np.full((H, W), int(SS.S_stone), dtype=np.int16)
    walkable = np.zeros((H, W), dtype=bool)
    for y, x in corridor_tiles:
        objs[y, x] = int(SS.S_corr)
        walkable[y, x] = True
    glyphs = objs.copy()
    if boulder_at is not None:
        by, bx = boulder_at
        glyphs[by, bx] = int(next(iter(G.BOULDER)))
    mons = []
    if hostile_at is not None:
        hy, hx = hostile_at
        mons.append((0, hy, hx, SimpleNamespace(mname='floating eye'), int(next(iter(G.MONS)))))
    lv = SimpleNamespace(
        dungeon_number=dnum,
        key=lambda: (dnum, dlvl),
        objects=objs,
        walkable=walkable,
        shop=np.zeros((H, W), dtype=bool),
        shop_interior=np.zeros((H, W), dtype=bool),
        items=np.empty((H, W), dtype=object),
    )
    for y in range(H):
        for x in range(W):
            lv.items[y, x] = []
    return SimpleNamespace(
        blstats=SimpleNamespace(y=5, x=5),
        glyphs=glyphs,
        character=SimpleNamespace(prop=SimpleNamespace(blind=False, hallu=False)),
        monster_tracker=SimpleNamespace(peaceful_monster_mask=np.zeros((H, W), dtype=bool)),
        current_level=lambda: lv,
        get_visible_monsters=lambda: mons,
        _soko_top_solved=lambda: top_solved,
    )


class TestPackage30SokoTrack3(unittest.TestCase):
    def test_det_sokorecover_ignores_wall_clock_in_deliveries_and_bridge(self):
        obs = {
            'schema': 1,
            'terrain': [
                '#######',
                '#.....#',
                '#.....#',
                '#.....#',
                '#######',
            ],
            'player': [2, 2],
            'boulders': [[3, 2]],
            'traps': [{'position': [5, 2], 'kind': 'hole'}],
            'doors': [],
            'level_id': 'soko-test',
            'runtime': {
                'profile': 'ordinary_grounded_v1',
                'ready': True,
                'threats': [],
                'temporary_obstructions': [],
                'prompt': None,
                'sokoban_rules': True,
            },
        }
        clock = [0.0]

        def fake_monotonic():
            clock[0] += 2.0
            return clock[0]

        with mock.patch.object(sr_prod.time, 'monotonic', side_effect=fake_monotonic):
            r = sr_prod.solve(
                obs,
                Limits(seconds=180.0, states=50_000, expansions=5_000, memory_mb=512.0),
                references=True,
                det_mode=True,
            )
        self.assertEqual(r['status'], 'solved')
        self.assertTrue(bool(r['commands']))

    def test_te2_pyrolisk_l_corner_cover_and_wand_physics(self):
        H, W = 9, 9
        walkable = np.zeros((H, W), dtype=bool)
        walkable[5, 1:6] = True
        walkable[3:6, 5] = True
        opaque = ~walkable
        doors = np.zeros((H, W), dtype=bool)
        objs = np.zeros((H, W), dtype=np.int16)

        pyro = MonStatic(
            name='pyrolisk', speed=6.0, ac=6, level=6,
            exp_dmg_act=4.0, burst95_act=8.0, special_act=0.0,
            ranged_dmg_act=7.0, ranged_burst_act=12.0,
            respects_elbereth=True, is_stalker=False,
            is_feye=False, is_spore=False, is_pyrolisk=True,
            resists=frozenset({'fire'}), max_hp=27.0, is_cancellable=True,
        )
        ctx = SimContext(
            H=H, W=W, walkable=walkable, doors=doors, boulders=None, objects=objs,
            h_speed=12.0, hp_max=80.0, melee_dmg=12.0, ranged_dmg=5.0, ranged_range=6,
            ammo_count=0, can_ranged=False, can_engrave=True, engrave_prob=0.72,
            pray_ok=False, in_soko=True, stairs_dist=None, usable_stairs_mask=None,
            zoo_choke_wall_x=None, mon_statics=(pyro,), opaque=opaque,
            avail_wands=('cancellation', 'cold'), soko_zoo_v1=True,
        )
        root = SimState(
            hy=5, hx=5, hp=14.0, p_dead=0.0, elbereth=0.0, escaped=False,
            resource_cost=0.0, monsters=((5, 2, 0, 27.0, 12.0, 0),),
        )
        st_wait = simulate_ply(root, ('wait',), ctx)
        st_cover = simulate_ply(root, ('move', -1, 0), ctx)
        self.assertLess(st_wait.hp, root.hp)
        self.assertAlmostEqual(st_cover.hp, root.hp)

        st_cancel = simulate_ply(root, ('zap', 0, -1, 'cancellation'), ctx)
        self.assertAlmostEqual(st_cancel.hp, root.hp)
        self.assertEqual(st_cancel.monsters[0][5], -1)

        dmg, dis, _ = _wand_effect('cold', frozenset({'fire'}), 'fire elemental')
        self.assertAlmostEqual(dmg, 32.0)
        self.assertEqual(dis, 0)

        st_heal = simulate_ply(root, ('quaff', SimpleNamespace(object=SimpleNamespace(name='full healing'))), ctx)
        self.assertGreater(st_heal.hp, 65.0)
        self.assertLess(st_heal.p_dead, 0.01)

        res = beam_expectimax_search(
            root, [('wait',), ('move', -1, 0), ('zap', 0, -1, 'cancellation')], ctx, depth=3, beam_width=3,
        )
        self.assertGreater(max(res[1][0], res[2][0]), res[0][0] + 50.0)


if __name__ == '__main__':
    unittest.main()
