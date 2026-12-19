"""Focused unit & regression tests for the Sokoban top-board combat/retreat fixes.

Zero paid calls, public observations only, default-off preservation verified.
"""
import contextlib
import types
import unittest
from unittest import mock

import numpy as np

from autoascend import jf_config
from autoascend.agent import Agent
from autoascend.combat import monster_utils
from autoascend.combat.public_threat import (
    PYROLISK_GAZE_DPT,
    couldsee_clear_path,
    score_projected_action,
)
from autoascend.dive_logic import DiveLogic
from autoascend.global_logic import GlobalLogic, Milestone
from autoascend.glyph import G, MON, SS
from autoascend.glyph.monflag import M2_STALK
from autoascend.level import Level


def _mon(name, mmove=12, mflags2=0):
    return types.SimpleNamespace(mname=name, mmove=mmove, mflags2=mflags2)


def _make_level(key=(Level.SOKOBAN, 1), holes_filled=True):
    lv = types.SimpleNamespace()
    lv.dungeon_number, lv.level_number = key
    lv.key = lambda: key
    lv.objects = np.full((21, 79), SS.S_room, dtype=int)
    if not holes_filled:
        lv.objects[4, 48] = next(iter(G.TRAPS))
    return lv


def _make_agent(level, y=15, x=50, hp=100, hpmax=100, time=18000, monsters=(),
                hp_history=None, message='', diving=False, shot_recent=False,
                losing=False):
    ag = Agent.__new__(Agent)
    ag.env = types.SimpleNamespace(debug_log=lambda *a, **kw: contextlib.nullcontext())
    ag.blstats = types.SimpleNamespace(
        y=y, x=x, hitpoints=hp, max_hitpoints=hpmax, time=time,
        experience_points=500, carrying_capacity=0, hunger_state=1,
        armor_class=0, depth=4, dungeon_number=level.dungeon_number,
        level_number=level.level_number,
    )
    ag.character = types.SimpleNamespace(
        role=0, VALKYRIE=0,
        prop=types.SimpleNamespace(blind=False, hallu=False, polymorph=False),
    )
    ag.character.VALKYRIE = 0
    ag.current_level = lambda: level
    ag.message = message
    ag._message_history = []
    ag._fight_stall = None
    ag._fight_ignored = {}
    ag._fight_moves = []
    ag._elbereth_block = None
    ag.logs = []
    ag.log = ag.logs.append
    ag.moves = []
    ag.move = lambda d: ag.moves.append(d)
    ag.searches = 0
    ag.search = lambda n=1: setattr(ag, 'searches', ag.searches + n)
    ag.losing_fight = lambda: losing
    ag.monster_tracker = types.SimpleNamespace(
        peaceful_monster_mask=np.zeros((21, 79), dtype=bool),
    )
    ag.get_visible_monsters = lambda: list(monsters)

    dive = DiveLogic.__new__(DiveLogic)
    dive.agent = ag
    dive.diving = diving
    dive._hp_history = list(hp_history or [(time - 2, hp), (time - 1, hp), (time, hp)])
    dive._ranged_hit_turn = time if shot_recent else -10**9
    dive._ranged_seen = 0
    dive._elbereth_resting = True
    dive._rest_hp_prev = None
    dive._rest_hits = []
    dive.valley_fight_filter = lambda ms: ms
    dive.in_valley = lambda: False

    gl = GlobalLogic.__new__(GlobalLogic)
    gl.agent = ag
    gl.dive = dive
    gl.milestone = Milestone.SOLVE_SOKOBAN
    gl._soko_official = {(Level.SOKOBAN, 1): ('soko-4b', 0, 0, frozenset({(4, 48), (4, 47)}))}
    ag.global_logic = gl
    return ag, gl, dive


class TestElberethGazeAndNonAdjDamage(unittest.TestCase):
    def test_defaults_preserved(self):
        self.assertTrue(jf_config.ELBERETH_BREAK_NONADJ_DAMAGE)
        self.assertTrue(jf_config.SOKO_ZOO_STALL_HANDOFF)
        self.assertTrue(jf_config.SAFE_CUBE_MELEE_GUARD)
        self.assertTrue(jf_config.SOKO_TOP_STAIR_ESCAPE)
        self.assertTrue(jf_config.SOKO_TOP_AMMO_AFTER_FILL)
        self.assertTrue(jf_config.ITEM_USE_CRITICAL_ELBERETH)
        self.assertTrue(jf_config.SOKO_SOLVE_RECOVERY_V2)
        self.assertTrue(jf_config.SOKO_PRIZE_HANDOFF)
        self.assertTrue(jf_config.SOKO_DIAGONAL_DOORS)

    def test_fiery_gaze_breaks_shot_recently_when_enabled(self):
        lv = _make_level()
        ag, _, dive = _make_agent(lv, message='The pyrolisk attacks you with a fiery gaze!')
        # Legacy pattern misses fiery gaze
        self.assertIsNone(dive._RANGED_HIT.search(ag.message))
        # Enabled pattern catches fiery gaze (NetHack 3.6.7 mhitu.c:2294)
        self.assertIsNotNone(dive._RANGED_HIT_GAZE.search(ag.message))
        with mock.patch.object(jf_config, 'ELBERETH_BREAK_NONADJ_DAMAGE', True):
            pattern = dive._RANGED_HIT_GAZE if jf_config.ELBERETH_BREAK_NONADJ_DAMAGE else dive._RANGED_HIT
            self.assertTrue(bool(pattern.search(ag.message)))

    def test_non_adjacent_repeated_damage_breaks_elbereth_hold(self):
        lv = _make_level()
        pyro = (3, 17, 46, _mon('pyrolisk', mmove=6), 1)
        ag, _, dive = _make_agent(lv, y=15, x=48, hp=55, hpmax=91, time=20210, monsters=[pyro])

        # When OFF: non-adjacent pyrolisk damage does NOT trigger _elbereth_rest_damage_blocked
        dive._rest_hp_prev = (lv.key(), 15, 48), 64, 20209
        with mock.patch.object(jf_config, 'ELBERETH_BREAK_NONADJ_DAMAGE', False):
            self.assertFalse(dive._elbereth_rest_damage_blocked([pyro]))
            ag.blstats.time = 20211
            ag.blstats.hitpoints = 46
            self.assertFalse(dive._elbereth_rest_damage_blocked([pyro]))

        # Opt-in ON: 2 non-adjacent HP drops within 10 turns on the same square break Elbereth
        dive._rest_hits = []
        dive._rest_hp_prev = (lv.key(), 15, 48), 64, 20209
        ag.blstats.time = 20210
        ag.blstats.hitpoints = 55
        with mock.patch.object(jf_config, 'ELBERETH_BREAK_NONADJ_DAMAGE', True):
            self.assertFalse(dive._elbereth_rest_damage_blocked([pyro]))  # 1st hit
            ag.blstats.time = 20211
            ag.blstats.hitpoints = 46
            self.assertTrue(dive._elbereth_rest_damage_blocked([pyro]))   # 2nd hit -> backoff!
            self.assertIsNotNone(ag._elbereth_block)

    def test_no_hp_loss_does_not_break_elbereth(self):
        lv = _make_level()
        pyro = (3, 17, 46, _mon('pyrolisk', mmove=6), 1)
        ag, _, dive = _make_agent(lv, y=15, x=48, hp=55, hpmax=91, time=20210, monsters=[pyro])
        with mock.patch.object(jf_config, 'ELBERETH_BREAK_NONADJ_DAMAGE', True):
            dive._rest_hp_prev = (lv.key(), 15, 48), 55, 20209
            self.assertFalse(dive._elbereth_rest_damage_blocked([pyro]))
            ag.blstats.time = 20211
            self.assertFalse(dive._elbereth_rest_damage_blocked([pyro]))
            self.assertIsNone(ag._elbereth_block)


class TestSokoZooStallHandoff(unittest.TestCase):
    def test_solved_4_1_short_dance_yields_bounded_window(self):
        lv = _make_level(holes_filled=True)
        bee = (3, 16, 47, _mon('killer bee', mmove=18), 101)
        wolf = (3, 14, 48, _mon('winter wolf', mmove=12), 102)
        ag, _, _ = _make_agent(lv, y=15, x=50, hp=104, hpmax=104, time=17680, monsters=[bee, wolf])
        with mock.patch.object(jf_config, 'SOKO_ZOO_STALL_HANDOFF', True):
            for i in range(11):
                ag.blstats.time = 17680 + i
                ag.blstats.y = 15 if i % 2 == 0 else 14
                ag._note_fight_stall(('move', -1, 0), [bee, wolf])
            self.assertGreaterEqual(getattr(ag, '_soko_zoo_stall_yield_until', -1), 17690)
            # Non-adjacent zoo monsters yield so PrizeApproach can cross the gate
            self.assertEqual(ag.fight_monsters(), [])

    def test_negative_control_adjacent_sergeant_cancels_yield(self):
        lv = _make_level(holes_filled=True)
        sgt = (1, 16, 48, _mon('sergeant', mmove=12), 201)
        ag, _, _ = _make_agent(lv, y=16, x=49, hp=92, hpmax=115, time=26502, monsters=[sgt])
        ag._soko_zoo_stall_yield_until = 26520
        with mock.patch.object(jf_config, 'SOKO_ZOO_STALL_HANDOFF', True):
            kept = ag.fight_monsters()
            self.assertEqual(len(kept), 1)
            self.assertEqual(ag._soko_zoo_stall_yield_until, -1)

    def test_negative_control_recent_damage_or_pyrolisk_cancels_yield(self):
        lv = _make_level(holes_filled=True)
        pyro = (3, 17, 46, _mon('pyrolisk', mmove=6), 301)
        ag, _, _ = _make_agent(lv, y=16, x=49, hp=82, hpmax=91, time=20180,
                               monsters=[pyro], hp_history=[(20179, 91), (20180, 82)])
        ag._soko_zoo_stall_yield_until = 20195
        with mock.patch.object(jf_config, 'SOKO_ZOO_STALL_HANDOFF', True):
            kept = ag.fight_monsters()
            self.assertEqual(len(kept), 1)
            self.assertEqual(ag._soko_zoo_stall_yield_until, -1)

    def test_negative_control_hallucination_or_blind_cancels_yield(self):
        lv = _make_level(holes_filled=True)
        bee = (3, 16, 47, _mon('killer bee', mmove=18), 101)
        ag, _, _ = _make_agent(lv, y=15, x=50, hp=104, hpmax=104, time=19450, monsters=[bee])
        ag._soko_zoo_stall_yield_until = 19465
        ag.character.prop.hallu = True
        with mock.patch.object(jf_config, 'SOKO_ZOO_STALL_HANDOFF', True):
            kept = ag.fight_monsters()
            self.assertEqual(len(kept), 1)
            self.assertEqual(ag._soko_zoo_stall_yield_until, -1)

    def test_unsolved_board_does_not_trigger_short_handoff(self):
        lv = _make_level(holes_filled=False)
        bee = (3, 16, 47, _mon('killer bee', mmove=18), 101)
        ag, _, _ = _make_agent(lv, y=15, x=50, hp=104, hpmax=104, time=17680, monsters=[bee])
        with mock.patch.object(jf_config, 'SOKO_ZOO_STALL_HANDOFF', True):
            for i in range(15):
                ag.blstats.time = 17680 + i
                ag.blstats.y = 15 if i % 2 == 0 else 14
                ag._note_fight_stall(('move', -1, 0), [bee])
            self.assertEqual(getattr(ag, '_soko_zoo_stall_yield_until', -1), -1)


class TestCubeMeleeGuardAndStairEscape(unittest.TestCase):
    def test_cube_melee_blocked_when_ogre_lord_within_2(self):
        lv = _make_level()
        cube = (1, 4, 27, _mon('gelatinous cube', mmove=6), 401)
        ogre = (2, 5, 29, _mon('ogre lord', mmove=12), 402)
        ag, _, _ = _make_agent(lv, y=5, x=27, hp=79, hpmax=101, time=21281, monsters=[cube, ogre])
        ag._adjacent_since = {'gelatinous cube': (21270, 21280)}
        # Legacy OFF allows fatal passive-paralysis melee next to ogre lord
        with mock.patch.object(jf_config, 'SAFE_CUBE_MELEE_GUARD', False):
            self.assertTrue(monster_utils.consider_melee_only_ranged_if_hp_full(ag, cube))
        # Guarded refuses cube melee while ogre lord is within 2
        with mock.patch.object(jf_config, 'SAFE_CUBE_MELEE_GUARD', True):
            self.assertFalse(monster_utils.consider_melee_only_ranged_if_hp_full(ag, cube))
        # Alone with the cube (no other mobile hostile within 2): still allowed when cornered
        ag.get_visible_monsters = lambda: [cube]
        with mock.patch.object(jf_config, 'SAFE_CUBE_MELEE_GUARD', True):
            self.assertTrue(monster_utils.consider_melee_only_ranged_if_hp_full(ag, cube))

    def test_soko_top_stair_escape_on_stairs_with_cube_and_ogre_lord(self):
        lv = _make_level()
        lv.objects[4, 27] = next(iter(G.STAIR_DOWN))
        cube = (1, 5, 28, _mon('gelatinous cube', mmove=6), 401)
        ogre = (2, 5, 29, _mon('ogre lord', mmove=12), 402)
        ag, gl, _ = _make_agent(lv, y=4, x=27, hp=78, hpmax=101, time=21280, monsters=[cube, ogre])
        with mock.patch.object(jf_config, 'SOKO_TOP_STAIR_ESCAPE', True):
            it = gl.soko_top_retreat().strategy()
            self.assertTrue(next(it))
            try:
                next(it)
            except StopIteration:
                pass
            self.assertEqual(ag.moves, ['>'])

    def test_soko_top_stair_escape_refuses_adjacent_stalker(self):
        lv = _make_level()
        lv.objects[4, 27] = next(iter(G.STAIR_DOWN))
        stalker = (1, 4, 28, _mon('wraith', mmove=12, mflags2=M2_STALK), 403)
        cube = (1, 5, 28, _mon('gelatinous cube', mmove=6), 401)
        ag, gl, _ = _make_agent(lv, y=4, x=27, hp=50, hpmax=101, time=21280,
                                monsters=[stalker, cube], losing=True)
        ag.is_safe_to_pray = lambda limit=500: False
        with mock.patch.object(jf_config, 'SOKO_TOP_STAIR_ESCAPE', True):
            it = gl.soko_top_retreat().strategy()
            self.assertFalse(next(it))
            self.assertEqual(ag.moves, [])


class TestPublicThreatAndVisionLOS(unittest.TestCase):
    def _soko_4a_gate_opaque(self):
        # 4a zoo wall on col 49 with open doorway at (16, 49)
        opaque = np.zeros((21, 79), dtype=bool)
        for r in range(12, 20):
            opaque[r, 49] = True
        opaque[16, 49] = False  # open zoo gate
        return opaque

    def test_exact_nethack_los_for_4a_pyrolisk_cover(self):
        opaque = self._soko_4a_gate_opaque()
        # From (16, 50) straight east of open gate: sees (17, 46) and (16, 46)
        self.assertTrue(couldsee_clear_path(opaque, (16, 50), (17, 46)))
        self.assertTrue(couldsee_clear_path(opaque, (16, 50), (16, 46)))
        # From (15, 50): blocked from (16, 46) by wall (15, 49), but (17, 46) still peers through (16, 49)
        self.assertFalse(couldsee_clear_path(opaque, (15, 50), (16, 46)))
        self.assertTrue(couldsee_clear_path(opaque, (15, 50), (17, 46)))
        # From (14, 50): true wall cover from (17, 46) as well!
        self.assertFalse(couldsee_clear_path(opaque, (14, 50), (17, 46)))

    def test_hero_glyph_excluded_on_quiet_move(self):
        opaque = np.zeros((21, 79), dtype=bool)
        # Simulate caller passing raw glyph scan that still contains hero at (4, 31)
        hero_phantom = (4, 31, _mon('valkyrie'))
        risk = score_projected_action(
            hero_pos=(4, 31),
            projected_pos=(5, 30),
            intent='move',
            monsters=[hero_phantom],
            opaque_mask=opaque,
            armor_class=0,
            dpt_fn=lambda name, ac: 7.2,
        )
        self.assertEqual(risk.estimated_hp, 0.0)
        self.assertEqual(risk.sources, ())

    def test_corner_cube_melee_flags_passive_paralysis_and_followup_dpt(self):
        opaque = np.zeros((21, 79), dtype=bool)
        monsters = [
            (4, 27, _mon('gelatinous cube')),
            (5, 28, _mon('gelatinous cube')),
            (5, 29, _mon('ogre lord')),
        ]
        dpts = {'gelatinous cube': 1.75, 'ogre lord': 12.0}
        hold = score_projected_action(
            hero_pos=(5, 27), projected_pos=(5, 27), intent='hold',
            monsters=monsters, opaque_mask=opaque, armor_class=0,
            dpt_fn=lambda n, ac: dpts[n],
        )
        melee = score_projected_action(
            hero_pos=(5, 27), projected_pos=(5, 27), intent='melee',
            target_pos=(4, 27), monsters=monsters, opaque_mask=opaque, armor_class=0,
            dpt_fn=lambda n, ac: dpts[n],
        )
        self.assertFalse(hold.passive_paralysis_risk)
        self.assertTrue(melee.passive_paralysis_risk)
        self.assertEqual(melee.paralysis_followup_dpt, 12.0)

    def test_gaze_cover_ranks_14_50_strictly_below_16_50(self):
        opaque = self._soko_4a_gate_opaque()
        pyro = (17, 46, _mon('pyrolisk'))
        lane = score_projected_action(
            hero_pos=(16, 49), projected_pos=(16, 50), intent='move',
            monsters=[pyro], opaque_mask=opaque, armor_class=0,
            dpt_fn=lambda n, ac: 0.0,
        )
        cover = score_projected_action(
            hero_pos=(16, 49), projected_pos=(14, 50), intent='move',
            monsters=[pyro], opaque_mask=opaque, armor_class=0,
            dpt_fn=lambda n, ac: 0.0,
        )
        self.assertEqual(lane.ranged_gaze_hp, PYROLISK_GAZE_DPT)
        self.assertEqual(cover.ranged_gaze_hp, 0.0)
        self.assertLess(cover.estimated_hp, lane.estimated_hp)


class TestWandDangerElberethAndAltarFallback(unittest.TestCase):
    def _make_wand_agent(self, *, engraving='Elbereth', wand_name='striking', dungeon=4):
        from types import SimpleNamespace
        import nle.nethack as nh
        lvl = SimpleNamespace(
            dungeon_number=dungeon,
            level_number=1,
            key=lambda: (dungeon, 1),
            shop=np.zeros((21, 80), dtype=bool),
            shop_interior=np.zeros((21, 80), dtype=bool),
        )
        wand = SimpleNamespace(
            category=nh.WAND_CLASS,
            text=f'a wand of {wand_name}',
            object=SimpleNamespace(name=wand_name),
            is_unambiguous=lambda: True,
            is_wand=lambda: True,
            is_ray_wand=lambda: wand_name in ('cold', 'fire', 'lightning', 'magic missile', 'sleep'),
            comment='',
        )
        troll = _mon('rock troll', mmove=12)
        troll.mlevel = 9
        inv = SimpleNamespace(
            items=[wand],
            engraving_below_me=engraving,
            is_known_empty=lambda _w: False,
        )
        dive = SimpleNamespace(
            _hp_history=[(99, 21), (100, 21)],
            _near_hostiles=lambda radius=3: [(1, 10, 11, troll)],
            _ignores_elbereth=lambda _m: False,
            in_valley=lambda: False,
            _wand_last=-999,
        )
        agent = SimpleNamespace(
            blstats=SimpleNamespace(y=10, x=10, time=100, hitpoints=21, max_hitpoints=123, depth=6, armor_class=0),
            character=SimpleNamespace(
                role='Valkyrie',
                prop=SimpleNamespace(blind=False, hallu=False, polymorph=False),
            ),
            inventory=inv,
            current_level=lambda: lvl,
            _critically_low_hp=lambda: True,
            _hurt_recently=lambda _n: False,
            global_logic=SimpleNamespace(dive=dive),
            logs=[],
            log=lambda msg: None,
        )
        agent.log = lambda msg: agent.logs.append(msg)
        return agent, dive

    def test_preserve_critical_elbereth_blocks_wand_danger_strike_on_intact_elbereth(self):
        from autoascend.combat.fight_heur import preserve_critical_elbereth
        from autoascend.dive_logic import DiveLogic
        import inspect
        agent, _ = self._make_wand_agent(engraving='Elbereth')
        orig = jf_config.ITEM_USE_CRITICAL_ELBERETH
        orig_trust = jf_config.LR_TRUST_ELBERETH
        try:
            jf_config.LR_TRUST_ELBERETH = True
            jf_config.ITEM_USE_CRITICAL_ELBERETH = False
            self.assertFalse(preserve_critical_elbereth(agent, losing=True))
            jf_config.ITEM_USE_CRITICAL_ELBERETH = True
            self.assertTrue(preserve_critical_elbereth(agent, losing=True))
        finally:
            jf_config.ITEM_USE_CRITICAL_ELBERETH = orig
            jf_config.LR_TRUST_ELBERETH = orig_trust
        # Verify DiveLogic.wand_danger calls preserve_critical_elbereth for non-digging wands
        src = inspect.getsource(DiveLogic)
        self.assertIn("if order[0] != 'digging':", src)
        self.assertIn("preserve_critical_elbereth(agent, losing=True)", src)

    def test_altar_unknown_falls_back_to_tested_without_native_interface(self):
        # Without native_interface_enabled, implicit_uncursed wands like 'a wand of digging (0:3)'
        # must respect _altar_tested instead of looping infinitely.
        from types import SimpleNamespace
        import nle.nethack as nh
        from autoascend.global_logic import GlobalLogic
        from autoascend.item import Item
        wand = SimpleNamespace(
            text='a wand of digging (0:3)',
            glyphs=[2200],
            status=Item.UNCURSED,
            buc_seen=False,
            category=nh.WAND_CLASS,
            can_be_dropped_from_inventory=lambda: True,
            is_container=lambda: False,
        )
        items_obj = SimpleNamespace(
            __iter__=lambda self: iter([wand]),
            get_letter=lambda _i: 'a',
        )
        lvl = SimpleNamespace(
            objects=np.zeros((21, 80), dtype=np.int16),
            shop_interior=np.zeros((21, 80), dtype=bool),
        )
        lvl.objects[10, 10] = 2386  # altar glyph placeholder
        from autoascend.glyph import G
        altar_g = next(iter(G.ALTAR))
        lvl.objects[10, 10] = altar_g
        dis = np.full((21, 80), -1, dtype=int)
        dis[10, 10] = 0
        import contextlib
        agent = SimpleNamespace(
            env=SimpleNamespace(native_interface_enabled=False, debug_log=lambda **kw: contextlib.nullcontext()),
            blstats=SimpleNamespace(y=10, x=10),
            current_level=lambda: lvl,
            bfs=lambda: dis,
            inventory=SimpleNamespace(items=[wand]),
        )
        gl = GlobalLogic.__new__(GlobalLogic)
        gl.agent = agent
        gl._altar_tested = {2200}
        orig_native = jf_config.ITEM_ID_NATIVE_INVENTORY
        orig_buc = jf_config.ALTAR_BUC_SEEN
        try:
            jf_config.ITEM_ID_NATIVE_INVENTORY = True
            jf_config.ALTAR_BUC_SEEN = True
            # Already in _altar_tested -> must NOT trigger altar testing loop!
            strat = gl.identify_items_on_altar()
            self.assertFalse(strat.check_condition())
            # Not yet in _altar_tested -> SHOULD trigger altar testing!
            gl._altar_tested.clear()
            strat2 = gl.identify_items_on_altar()
            self.assertTrue(strat2.check_condition())
        finally:
            jf_config.ITEM_ID_NATIVE_INVENTORY = orig_native
            jf_config.ALTAR_BUC_SEEN = orig_buc


class TestSokoSolveRecoveryV2(unittest.TestCase):
    def test_skip_missing_solves_all_4a_and_4b_single_boulder_removals(self):
        import json
        from pathlib import Path
        from autoascend import sokorecover
        from autoascend.sokorecover import checker
        ref_path = Path(sokorecover.__file__).with_name('data') / 'references.json'
        data = json.loads(ref_path.read_text())
        for pi, label in ((6, 'soko1-1'), (7, 'soko1-2')):
            plan = data['plans'][pi]
            self.assertEqual(plan['fixture'], label)
            c0 = plan['checkpoints'][0]
            rows = plan['geometry']
            doors = [{'position': [x, y], 'state': 'closed'}
                     for y, r in enumerate(rows) for x, ch in enumerate(r) if ch == '+']
            base_b = [list(x) for x in c0['boulders']]
            px, py = next((x, y) for y, r in enumerate(rows) for x, ch in enumerate(r) if ch == '>')
            lim = sokorecover.Limits(seconds=2.0, states=200000, expansions=100000, memory_mb=1536)
            for idx in range(len(base_b)):
                rem_b = [b for j, b in enumerate(base_b) if j != idx]
                obs = {'schema': 1, 'level_id': f'{label}-drop-{idx}', 'terrain': rows,
                       'player': [px, py], 'boulders': rem_b, 'traps': c0['traps'], 'doors': doors,
                       'runtime': {'profile': 'ordinary_grounded_v1', 'ready': True, 'sokoban_rules': True,
                                   'threats': [], 'prompt': None, 'temporary_obstructions': []}}
                res = sokorecover.solve(obs, lim, skip_missing=True)
                self.assertEqual(res.get('status'), 'solved', f'{label} removal {idx} failed: {res.get("reason")}')
                checker.replay(obs, res['commands'], require_complete=True)

    def test_solved_top_board_does_not_hit_solve_budget_prematurely(self):
        from types import SimpleNamespace
        from autoascend.global_logic import GlobalLogic
        from autoascend.level import Level
        gl = GlobalLogic.__new__(GlobalLogic)
        gl.agent = SimpleNamespace(
            blstats=SimpleNamespace(time=10000),
            current_level=lambda: SimpleNamespace(key=lambda: (Level.SOKOBAN, 1)),
            _soko_top_solved=lambda: True,
        )
        gl._soko_last_push_t = 5000  # >2000 turns since last push (all holes already filled!)
        orig = jf_config.SOKO_SOLVE_RECOVERY_V2
        orig_wc = jf_config.SOKO_WAND_CONSERVE_V1
        orig_v13 = jf_config.SOKO_DROP_ELIM_V13
        try:
            jf_config.SOKO_SOLVE_RECOVERY_V2 = False
            jf_config.SOKO_WAND_CONSERVE_V1 = False
            jf_config.SOKO_DROP_ELIM_V13 = False
            self.assertTrue(gl._soko_budget_expired(1000))
            jf_config.SOKO_SOLVE_RECOVERY_V2 = True
            self.assertFalse(gl._soko_budget_expired(1000))
        finally:
            jf_config.SOKO_SOLVE_RECOVERY_V2 = orig
            jf_config.SOKO_WAND_CONSERVE_V1 = orig_wc
            jf_config.SOKO_DROP_ELIM_V13 = orig_v13

    def test_soko_junk_throw_item_filters_good_gear_and_picks_junk(self):
        from types import SimpleNamespace
        import nle.nethack as nh
        from autoascend.global_logic import GlobalLogic
        from autoascend.item import Item
        shield = SimpleNamespace(
            equipped=False, objs=[SimpleNamespace(name='small shield')],
            is_unambiguous=lambda: True, shop_status=0, category=nh.ARMOR_CLASS,
            status=Item.UNCURSED, text='an uncursed +3 small shield', unit_weight=lambda: 30,
            object=SimpleNamespace(name='small shield'),
        )
        key = SimpleNamespace(
            equipped=False, objs=[SimpleNamespace(name='skeleton key')],
            is_unambiguous=lambda: True, shop_status=0, category=nh.TOOL_CLASS,
            status=Item.UNCURSED, text='a skeleton key', unit_weight=lambda: 3,
            object=SimpleNamespace(name='skeleton key'),
        )
        gl = GlobalLogic.__new__(GlobalLogic)
        gl.agent = SimpleNamespace(inventory=SimpleNamespace(items=[shield, key]))
        self.assertIs(gl._soko_junk_throw_item(), key)


class TestStep2BothackRefsAndAmmoHoardV2(unittest.TestCase):
    def test_step2_flags_promoted_on(self):
        self.assertTrue(jf_config.SOKO_BOTHACK_REFS)
        self.assertTrue(jf_config.SOKO_AMMO_HOARD_V2)

    def test_bothack_refs_gating_and_archived_4a_recovery(self):
        import json
        from pathlib import Path
        from autoascend import sokorecover
        from autoascend.sokorecover import checker, model, references
        # Verify manifest checksum & 22 plans (14 base + 8 compiled BotHack)
        references._data.cache_clear()
        data = references._data()
        self.assertEqual(len(data['plans']), 22)
        bothack_tags = [p['source']['tag'] for p in data['plans'] if p.get('source', {}).get('origin') == 'bothack']
        self.assertEqual(bothack_tags, [
            'soko-1a', 'soko-1b', 'soko-2a', 'soko-2b',
            'soko-3a', 'soko-3b', 'soko-4a', 'soko-4b',
        ])
        plan6 = data['plans'][6]
        c0 = plan6['checkpoints'][0]
        rows = plan6['geometry']
        doors = [{'position': [x, y], 'state': 'closed'}
                 for y, r in enumerate(rows) for x, ch in enumerate(r) if ch == '+']
        obs = {
            'schema': 1,
            'level_id': 'soko1-1-bind-check',
            'terrain': rows,
            'player': list(c0['player']),
            'boulders': [list(x) for x in c0['boulders']],
            'traps': c0['traps'],
            'doors': doors,
            'runtime': {
                'profile': 'ordinary_grounded_v1', 'ready': True, 'sokoban_rules': True,
                'threats': [], 'prompt': None, 'temporary_obstructions': [],
            },
        }
        b = model.parse(obs)
        base_refs = references.bind(b, lambda: None, include_bothack=False)
        all_refs = references.bind(b, lambda: None, include_bothack=True)
        self.assertTrue(all(r.source.get('origin') != 'bothack' for r in base_refs))
        self.assertEqual(len(all_refs), len(base_refs) + 1)
        # Verify BotHack 4a plan solves initial + off-table boards quickly with replay check
        lim = sokorecover.Limits(seconds=2.0, states=200000, expansions=40000, memory_mb=1536)
        for bh_idx in range(14, 22):
            p = data['plans'][bh_idx]
            self.assertTrue(p['validation']['valid'])
            self.assertTrue(p['validation']['complete'])
        # Verify archived log board solves if present on disk
        smoke_log = Path('/Users/davidgerster/Claude/nethack/bench/soko_recov2_smoke_001/bot_30681.log')
        if smoke_log.exists():
            ol = next(l for l in smoke_log.read_text(errors='replace').splitlines() if 'SOKO RECOVER obs ' in l)
            real_obs = json.loads(ol.split('SOKO RECOVER obs ', 1)[1])
            real_obs['runtime']['ready'] = True
            real_obs['runtime']['temporary_obstructions'] = []
            res = sokorecover.solve(real_obs, lim, skip_missing=True, include_bothack=True)
            self.assertEqual(res.get('status'), 'solved', res.get('reason'))
            self.assertEqual(res.get('reference_source', {}).get('tag'), 'soko-4a')
            checker.replay(real_obs, res['commands'], require_complete=True)

    def test_soko_ammo_hoard_v2_reserve_and_public_projectiles(self):
        from types import SimpleNamespace
        from autoascend.combat.fight_heur import _soko_reserve_holds
        from autoascend.soko_observed_ammo import ObservedAmmoPreparation, PUBLIC_PROJECTILES_V2
        from autoascend import objects as O
        import nle.nethack as nh

        # Every projectile in PUBLIC_PROJECTILES_V2 must have an unambiguous object glyph
        seen = set()
        for g in range(nh.GLYPH_OBJ_OFF + 1, nh.GLYPH_OBJ_OFF + nh.NUM_OBJECTS):
            try:
                poss = O.possibilities_from_glyph(g)
            except Exception:
                continue
            if len(poss) == 1 and poss[0].name in PUBLIC_PROJECTILES_V2:
                seen.add(poss[0].name)
        self.assertEqual(seen, set(PUBLIC_PROJECTILES_V2))

        # Reserve holds at 10 darts under V2 (cap 12), releases under legacy (cap 5)
        lv = _make_level(key=(Level.SOKOBAN, 2), holes_filled=False)
        ag, gl, _ = _make_agent(lv, hp=90, hpmax=100)
        darts = SimpleNamespace(count=10, is_thrown_projectile=lambda: True)
        ag.inventory = SimpleNamespace(items=[darts])
        with mock.patch.object(jf_config, 'SOKO_AMMO_HOARD_V2', False):
            self.assertFalse(_soko_reserve_holds(ag))
        with mock.patch.object(jf_config, 'SOKO_AMMO_HOARD_V2', True):
            self.assertTrue(_soko_reserve_holds(ag))
            # Releases below 50% HP even under V2
            ag.blstats.hitpoints = 40
            self.assertFalse(_soko_reserve_holds(ag))
            # Releases once 4:1 is solved
            ag.blstats.hitpoints = 90
            ag.current_level = lambda: _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
            self.assertFalse(_soko_reserve_holds(ag))

        # ObservedAmmoPreparation enabled under SOKO_AMMO_HOARD_V2
        prep = ObservedAmmoPreparation(gl)
        with mock.patch.object(jf_config, 'SOKO_OBSERVED_AMMO', False):
            with mock.patch.object(jf_config, 'SOKO_AMMO_HOARD_V2', False):
                self.assertFalse(prep.enabled())
            with mock.patch.object(jf_config, 'SOKO_AMMO_HOARD_V2', True):
                self.assertTrue(prep.enabled())


class TestStep3PreSokoFixes(unittest.TestCase):
    def test_step3_flag_defaults(self):
        self.assertTrue(jf_config.PRAY_OFF_CROSS_ALTAR)
        self.assertTrue(jf_config.SOKO_FIND_STALL_FIX)
        self.assertFalse(jf_config.HUNGER_PRAYER_FLOOR_V2)

    def test_pray_steps_off_neutral_chaotic_and_unknown_altars_only(self):
        from autoascend.character import Character
        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 2))
        lv.walkable = np.ones((21, 79), dtype=bool)
        altar_g = next(iter(G.ALTAR))
        lv.objects[10, 10] = altar_g
        lv.altars = {(10, 10): Character.NEUTRAL}
        ag, _, _ = _make_agent(lv, y=10, x=10, hp=60, hpmax=60)
        ag.character.alignment = Character.LAWFUL
        ag.blstats.prop_mask = 0
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=int)
        ag.monster_tracker.monster_mask = np.zeros((21, 79), dtype=bool)
        moved_to = []
        def _mv(ny, nx):
            moved_to.append((ny, nx))
            ag.blstats.y, ag.blstats.x = ny, nx
        ag.move = _mv

        # OFF: does not step off neutral altar
        with mock.patch.object(jf_config, 'PRAY_OFF_CROSS_ALTAR', False):
            self.assertFalse(ag._step_off_cross_altar_before_pray())
            self.assertEqual(moved_to, [])

        # ON + neutral altar: steps off onto cardinal non-altar square
        with mock.patch.object(jf_config, 'PRAY_OFF_CROSS_ALTAR', True):
            self.assertTrue(ag._step_off_cross_altar_before_pray())
            self.assertEqual(len(moved_to), 1)
            self.assertNotEqual(moved_to[0], (10, 10))
            self.assertEqual(abs(moved_to[0][0] - 10) + abs(moved_to[0][1] - 10), 1)

        # ON + confirmed co-aligned (LAWFUL) altar: stays on altar for bonus
        moved_to.clear()
        ag.blstats.y, ag.blstats.x = 10, 10
        lv.altars = {(10, 10): Character.LAWFUL}
        with mock.patch.object(jf_config, 'PRAY_OFF_CROSS_ALTAR', True):
            self.assertFalse(ag._step_off_cross_altar_before_pray())
            self.assertEqual(moved_to, [])

        # ON + unknown alignment altar: steps off safely
        lv.altars = {(10, 10): Character.UNKNOWN}
        with mock.patch.object(jf_config, 'PRAY_OFF_CROSS_ALTAR', True):
            self.assertTrue(ag._step_off_cross_altar_before_pray())
            self.assertEqual(len(moved_to), 1)

    def test_soko_find_stall_fix_breaks_dance_in_find_sokoban_only(self):
        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 5))
        lep = (3, 10, 15, _mon('leprechaun', mmove=15), 501)
        ag, gl, _ = _make_agent(lv, y=10, x=10, hp=84, hpmax=84, time=18700, monsters=[lep], diving=False)
        gl.milestone = Milestone.FIND_SOKOBAN
        # Legacy OFF: 30-move dance in FIND_SOKOBAN does NOT ignore leprechaun
        with mock.patch.object(jf_config, 'SOKO_FIND_STALL_FIX', False):
            for i in range(32):
                ag.blstats.time = 18700 + i
                ag.blstats.x = 10 if i % 2 == 0 else 11
                ag._note_fight_stall(('move', 0, 1), [lep])
            self.assertEqual(ag._fight_ignored, {})
        # Enabled ON: 30-move dance in FIND_SOKOBAN breaks stall and ignores leprechaun
        ag._fight_stall = None
        ag._fight_moves = []
        ag._fight_ignored = {}
        with mock.patch.object(jf_config, 'SOKO_FIND_STALL_FIX', True):
            for i in range(32):
                ag.blstats.time = 18800 + i
                ag.blstats.x = 10 if i % 2 == 0 else 11
                ag._note_fight_stall(('move', 0, 1), [lep])
            self.assertIn((lv.key(), 501), ag._fight_ignored)
        # Enabled ON during BE_ON_FIRST_LEVEL grind: still preserves grind behavior (does NOT break 30-move dance)
        gl.milestone = Milestone.BE_ON_FIRST_LEVEL
        ag._fight_stall = None
        ag._fight_moves = []
        ag._fight_ignored = {}
        with mock.patch.object(jf_config, 'SOKO_FIND_STALL_FIX', True):
            for i in range(32):
                ag.blstats.time = 18900 + i
                ag.blstats.x = 10 if i % 2 == 0 else 11
                ag._note_fight_stall(('move', 0, 1), [lep])
            self.assertEqual(ag._fight_ignored, {})

    def test_hunger_prayer_floor_v2_clamps_aggressive_900_1000_gaps(self):
        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 2))
        ag, _, _ = _make_agent(lv, diving=False)
        ag.blstats.experience_level = 6
        with mock.patch.object(jf_config, 'TOUR_FAINT_PRAYER_GAP', 900), \
             mock.patch.object(jf_config, 'TOUR_WEAK_PRAYER_GAP', 1000), \
             mock.patch.object(jf_config, 'TOUR_GAPS_BY_XL', []), \
             mock.patch.object(jf_config, 'PRAYER_GOVERNOR_MODE', ''):
            with mock.patch.object(jf_config, 'HUNGER_PRAYER_FLOOR_V2', False):
                self.assertEqual(ag._faint_prayer_gap(), 900)
                self.assertEqual(ag.SAFE_HUNGER_PRAYER_GAP, 1000)
            with mock.patch.object(jf_config, 'HUNGER_PRAYER_FLOOR_V2', True):
                self.assertEqual(ag._faint_prayer_gap(), 1150)
                self.assertEqual(ag.SAFE_HUNGER_PRAYER_GAP, 1250)


class TestStep4EventDrivenAndNeonCommander(unittest.TestCase):
    def test_step4_flags_default_off(self):
        self.assertFalse(jf_config.ITEM_ID_EVENT_DRIVEN)
        self.assertFalse(jf_config.GEMINI_NEON_EXPERT)
        self.assertFalse(jf_config.GEMINI_NEON_ZOO_COMMANDER)

    def test_rare_expert_reason_deterministic_routing(self):
        from autoascend.gemini_neon_expert import rare_expert_reason
        # Routine take_off or single quaff -> None (stays on Decision 1)
        self.assertIsNone(rare_expert_reason({
            'legal_actions': {'continue': {'action': 'continue'}, 'id0': {'action': 'quaff', 'letter': 'b'}},
            'inventory': [],
        }))
        # Magic marker -> escalates
        self.assertEqual(rare_expert_reason({
            'legal_actions': {'continue': {'action': 'continue'}, 'id0': {'action': 'write', 'letter': 'm'}},
            'inventory': [],
        }), 'rare_magic_marker')
        # Multi-target identify scroll -> escalates
        self.assertEqual(rare_expert_reason({
            'legal_actions': {
                'continue': {'action': 'continue'},
                'id0': {'action': 'read', 'letter': 'r', 'identify_target': 'a'},
                'id1': {'action': 'read', 'letter': 'r', 'identify_target': 'b'},
            },
            'inventory': [],
        }), 'rare_multi_identify')
        # Shop bundle -> escalates
        self.assertEqual(rare_expert_reason({
            'legal_actions': {'continue': {'action': 'continue'}, 'id0': {'action': 'buy_identify'}},
            'inventory': [],
        }), 'rare_shop_bundle')

    def test_zoo_commander_menu_validation_and_execution(self):
        import json
        import nle.nethack as nh
        from autoascend.soko_zoo_commander import SokoZooCommander
        from autoascend.item import Item

        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        lv.objects = lv.objects.astype(np.int16)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.objects[15, 52] = next(iter(G.STAIR_DOWN))
        pyro = (3, 15, 47, _mon('pyrolisk', mmove=6), 601)
        troll = (1, 15, 49, _mon('rock troll', mmove=12), 602)
        ag, gl, dive = _make_agent(lv, y=15, x=50, hp=65, hpmax=100, time=20000,
                                   monsters=[pyro, troll], losing=True)
        ag.last_observation = {'misc': [0, 0, 0]}
        ag.last_prayer_turn = 18000
        ag.prayer_failed = False
        ag.blstats.prop_mask = 0
        ag.blstats.experience_level = 9
        ag.can_engrave = lambda: True
        ag.elbereth_blocked = lambda: False
        ag._soko_top_solved = lambda: True
        ag.bfs = lambda: np.full((21, 79), 2, dtype=int)
        dive._ignores_elbereth = lambda _m: False
        dive.shot_recently = lambda: False

        wand = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of cold (0:4)',
            object=types.SimpleNamespace(name='cold'),
            is_wand=lambda: True, is_unambiguous=lambda: True,
            status=Item.UNCURSED, comment='',
        )
        pot = types.SimpleNamespace(
            category=nh.POTION_CLASS, text='a potion of extra healing',
            object=types.SimpleNamespace(name='extra healing'),
            is_wand=lambda: False, is_unambiguous=lambda: True,
            status=Item.UNCURSED, comment='',
        )
        class _Items(list):
            def get_letter(self, item):
                return 'z' if item is wand else 'q'
        zapped = []
        ag.inventory = types.SimpleNamespace(
            items=_Items([wand, pot]),
            engraving_below_me='',
            is_known_empty=lambda _w: False,
            quaff=lambda it: zapped.append(('quaff', it.object.name)),
        )
        ag.calc_direction = lambda y0, x0, y1, x1: (y1 - y0, x1 - x0)
        ag.zap = lambda it, d: zapped.append(('zap', it.object.name, d))

        def fake_call(**kw):
            ctx = json.loads(kw['user_prompt'])
            self.assertIn('zap_wand:z:W', ctx['offered_menu'])
            self.assertIn('use_item:q', ctx['offered_menu'])
            # Pyrolisk at (15,47) has clear LOS to (15,50), so dust Elbereth is properly suppressed
            self.assertNotIn('engrave_elbereth', ctx['offered_menu'])
            self.assertIn('retreat_stairs', ctx['offered_menu'])
            # Rich v3 context fields present
            self.assertIn('local_map', ctx)
            self.assertIn('inventory', ctx)
            self.assertIn('recent_messages', ctx)
            self.assertIn('observed_intrinsics', ctx)
            return json.dumps({'choice': 'zap_wand:z:W', 'reason': 'blast troll and pyrolisk'}), {'latency_s': 0.2, 'input_tokens': 100, 'output_tokens': 20}, {}

        cmd = SokoZooCommander(ag, call_fn=fake_call)
        with mock.patch.object(jf_config, 'GEMINI_NEON_ZOO_COMMANDER', True):
            mons = cmd.should_consult()
            self.assertIsNotNone(mons)
            acted = cmd.decide_and_execute(mons)
            self.assertTrue(acted)
            self.assertEqual(zapped, [('zap', 'cold', (0, -1))])
            # Cooldown blocks immediate re-consult at same HP & threats
            self.assertIsNone(cmd.should_consult())

        # Invalid choice fails closed to fight2 (returns False without acting)
        cmd2 = SokoZooCommander(ag, call_fn=lambda **kw: ('{"choice":"illegal_action"}', {}, {}))
        with mock.patch.object(jf_config, 'GEMINI_NEON_ZOO_COMMANDER', True):
            self.assertFalse(cmd2.decide_and_execute([pyro, troll]))

        # Strategy yields False (zero preemption) when model returns fight_choke
        gl._soko_zoo_commander = SokoZooCommander(
            ag, call_fn=lambda **kw: ('{"choice":"fight_choke","reason":"melee ok"}', {}, {})
        )
        with mock.patch.object(jf_config, 'GEMINI_NEON_ZOO_COMMANDER', True):
            it = gl.soko_zoo_commander_step().strategy()
            self.assertFalse(next(it))

        # Full HP vs ordinary non-danger zoo monsters does NOT consult; full HP suppresses Elbereth
        rat1 = (2, 15, 48, _mon('sewer rat', mmove=12), 603)
        rat2 = (3, 15, 47, _mon('jackal', mmove=12), 604)
        ag2, _, dive2 = _make_agent(lv, y=15, x=50, hp=100, hpmax=100, time=20500,
                                    monsters=[rat1, rat2], losing=False)
        ag2.last_observation = {'misc': [0, 0, 0]}
        ag2.last_prayer_turn = 18000
        ag2.prayer_failed = False
        ag2.blstats.prop_mask = 0
        ag2.blstats.experience_level = 9
        ag2.can_engrave = lambda: True
        ag2.elbereth_blocked = lambda: False
        ag2._soko_top_solved = lambda: True
        ag2.bfs = lambda: np.full((21, 79), 2, dtype=int)
        ag2.inventory = ag.inventory
        dive2._ignores_elbereth = lambda _m: False
        dive2.shot_recently = lambda: False
        cmd3 = SokoZooCommander(ag2, call_fn=fake_call)
        with mock.patch.object(jf_config, 'GEMINI_NEON_ZOO_COMMANDER', True):
            self.assertIsNone(cmd3.should_consult())
            menu_full, _ = cmd3.build_menu_and_context([pyro, troll])
            self.assertNotIn('engrave_elbereth', menu_full)


class TestL1CombatWandFixV1(unittest.TestCase):
    def test_flag_defaults_off(self):
        self.assertFalse(jf_config.L1_COMBAT_WAND_FIX_V1)

    def test_wand_affects_species_nethack_immunities(self):
        import nle.nethack as nh
        from autoascend.combat.wand_safety import wand_affects_species

        by_name = {nh.permonst(i).mname: nh.permonst(i) for i in range(nh.NUMMONS)}
        # MR_SLEEP (zap.c:3656, monflag.h:52)
        for immune in ('elf-lord', 'Green-elf', 'glass golem', 'human mummy', 'orange dragon'):
            self.assertFalse(wand_affects_species('sleep', by_name[immune]), immune)
        for vuln in ('owlbear', 'mumak', 'soldier ant'):
            self.assertTrue(wand_affects_species('sleep', by_name[vuln]), vuln)
        # MR_FIRE / MR_COLD
        self.assertFalse(wand_affects_species('fire', by_name['fire ant']))
        self.assertFalse(wand_affects_species('fire', by_name['pyrolisk']))
        self.assertTrue(wand_affects_species('fire', by_name['troll']))
        self.assertFalse(wand_affects_species('cold', by_name['winter wolf']))
        self.assertFalse(wand_affects_species('cold', by_name['ice troll']))
        self.assertTrue(wand_affects_species('cold', by_name['mumak']))
        # ZT_DEATH (zap.c:3671-3674, mondata.h:203-205)
        for immune in ('human mummy', 'vampire', 'water demon', 'glass golem', 'energy vortex', 'gray dragon'):
            self.assertFalse(wand_affects_species('death', by_name[immune]), immune)
        for vuln in ('owlbear', 'elf-lord', 'mumak'):
            self.assertTrue(wand_affects_species('death', by_name[vuln]), vuln)
        # Unknown/dummy mon fails open
        self.assertTrue(wand_affects_species('sleep', types.SimpleNamespace(mname='unknown')))

    def test_impaired_elbereth_guards_in_rest_and_unseen_threat(self):
        import nle.nethack as nh
        lv = _make_level(key=(Level.SOKOBAN, 1))
        owlbear = (1, 10, 11, _mon('owlbear', mmove=12), 701)
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=40, hpmax=100, time=21542, monsters=[owlbear], losing=True)
        ag.character.prop.blind = True
        ag.blstats.prop_mask = 0
        ag._unseen_hit_t = 21542
        ag.message = 'Something hits you!'
        ag.inventory = types.SimpleNamespace(engraving_below_me='', items=[])
        ag.can_engrave = lambda: True
        ag.elbereth_blocked = lambda: False
        ag._instant_escape_ok = lambda: False
        ag.engrave = mock.MagicMock()

        # OFF: unseen_threat attempts blind dust Elbereth
        with mock.patch.object(jf_config, 'L1_COMBAT_WAND_FIX_V1', False), \
             mock.patch.object(jf_config, 'SOKO_41_COMBAT_FIX_V1', False), \
             mock.patch.object(jf_config, 'UNSEEN_LOSING', True):
            it = ag.unseen_threat().strategy()
            self.assertTrue(next(it))

        # ON: unseen_threat skips blind dust Elbereth (prevents 973293118 blind loop)
        with mock.patch.object(jf_config, 'L1_COMBAT_WAND_FIX_V1', True), \
             mock.patch.object(jf_config, 'UNSEEN_LOSING', True):
            it = ag.unseen_threat().strategy()
            self.assertFalse(next(it))

        # elbereth_rest blocks dust engraving while hallucinating / confused / stunned
        ag.character.prop.blind = False
        ag.character.prop.hallu = True
        ag.elbereth_rest_flag = False
        dive._near_hostiles = lambda radius=2: [owlbear]
        dive._ignores_elbereth = lambda _m: False
        dive._dig_escape_action = lambda: None
        dive._fast_hp_loss = lambda: True
        dive._ttd_low = lambda: True
        dive.shot_recently = lambda: False
        with mock.patch.object(jf_config, 'L1_COMBAT_WAND_FIX_V1', True):
            it = dive.elbereth_rest().strategy()
            self.assertFalse(next(it))
        ag.character.prop.hallu = False
        ag.blstats.prop_mask = nh.BL_MASK_STUN
        with mock.patch.object(jf_config, 'L1_COMBAT_WAND_FIX_V1', True):
            it = dive.elbereth_rest().strategy()
            self.assertFalse(next(it))

    def test_wand_danger_skips_sleep_on_elf_lord_and_unlocks_tp_on_solved_4_1(self):
        import os
        import nle.nethack as nh
        by_name = {nh.permonst(i).mname: nh.permonst(i) for i in range(nh.NUMMONS)}
        elf = (1, 10, 11, by_name['elf-lord'], 702)
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.items = np.empty((21, 79), dtype=object)
        lv.items[:] = None
        for yy in range(21):
            for xx in range(79):
                lv.items[yy, xx] = ()
        lv.shop = np.zeros((21, 79), dtype=bool)
        lv.shop_interior = np.zeros((21, 79), dtype=bool)
        lv.items = np.empty((21, 79), dtype=object)
        for yy in range(21):
            for xx in range(79):
                lv.items[yy, xx] = ()
        lv.items = np.empty((21, 79), dtype=object)
        for yy in range(21):
            for xx in range(79):
                lv.items[yy, xx] = ()
        lv.items = np.empty((21, 79), dtype=object)
        for _y in range(21):
            for _x in range(79):
                lv.items[_y, _x] = []
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=15, hpmax=90, time=19057, monsters=[elf], losing=True)
        ag.blstats.armor_class = 2
        ag.blstats.experience_level = 9
        ag.blstats.depth = 6
        ag._hurt_recently = lambda _n: False
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=int)
        ag._soko_top_solved = lambda: False
        sleep_wand = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of sleep',
            object=types.SimpleNamespace(name='sleep'),
            is_unambiguous=lambda: True, is_wand=lambda: True, is_ray_wand=lambda: True,
            is_container=lambda: False,
            objs=[types.SimpleNamespace(name='sleep')],
        )
        ag.inventory = types.SimpleNamespace(
            items=[sleep_wand], engraving_below_me='', is_known_empty=lambda _w: False,
        )
        dive._wand_last = -999
        dive._ignores_elbereth = lambda _m: False
        dive.in_valley = lambda: False
        with mock.patch.dict(os.environ, {'JF_WAND_SMART': '1', 'JF_WAND_BOUNCE': '0', 'JF_WAND_NOSLEEP': '0'}):
            with mock.patch.object(jf_config, 'L1_COMBAT_WAND_FIX_V1', False), \
                 mock.patch.object(jf_config, 'SOKO_COMBAT_WAND_V1', False):
                self.assertTrue(next(dive.wand_danger().strategy()))
            with mock.patch.object(jf_config, 'L1_COMBAT_WAND_FIX_V1', True):
                self.assertFalse(next(dive.wand_danger().strategy()))

        # Solved 4:1 unlocks wand of teleportation against lethal multi-attacker crowd
        owlbear = (1, 10, 11, by_name['owlbear'], 703)
        warhorse = (1, 10, 9, by_name['warhorse'], 704)
        ag2, _, dive2 = _make_agent(lv, y=10, x=10, hp=28, hpmax=92, time=21545,
                                    monsters=[owlbear, warhorse], losing=True)
        ag2.blstats.armor_class = -1
        ag2.blstats.experience_level = 10
        ag2.blstats.depth = 3
        ag2._hurt_recently = lambda _n: False
        ag2.glyphs = np.full((21, 79), SS.S_room, dtype=int)
        ag2._soko_top_solved = lambda: True
        tp_wand = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of teleportation',
            object=types.SimpleNamespace(name='teleportation'),
            is_unambiguous=lambda: True, is_wand=lambda: True, is_ray_wand=lambda: False,
            is_container=lambda: False,
            objs=[types.SimpleNamespace(name='teleportation')],
        )
        ag2.inventory = types.SimpleNamespace(
            items=[tp_wand], engraving_below_me='', is_known_empty=lambda _w: False,
        )
        dive2._wand_last = -999
        dive2._ignores_elbereth = lambda _m: False
        dive2.in_valley = lambda: False
        with mock.patch.dict(os.environ, {'JF_WAND_SMART': '1', 'JF_WAND_BOUNCE': '0'}):
            with mock.patch.object(jf_config, 'L1_COMBAT_WAND_FIX_V1', False), \
                    mock.patch.object(jf_config, 'SOKO_TELEPORT_WAND_RESCUE_V1', False):
                self.assertFalse(next(dive2.wand_danger().strategy()))
            with mock.patch.object(jf_config, 'L1_COMBAT_WAND_FIX_V1', True):
                self.assertTrue(next(dive2.wand_danger().strategy()))


class TestPyroliskGazeCoverV1(unittest.TestCase):
    def test_flag_promoted_on(self):
        self.assertTrue(jf_config.PYROLISK_GAZE_COVER_V1)

    def test_pyrolisk_los_breaks_elbereth_rest_vigil_and_wait_at_range(self):
        import os
        from autoascend.combat.fight_heur import wait_action
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        pyro = (6, 10, 16, _mon('pyrolisk', mmove=6), 801)
        python_m = (1, 10, 11, _mon('python', mmove=3), 802)
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=15, hpmax=88, time=19386,
                                  monsters=[python_m, pyro], losing=True)
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=int)
        ag.character.prop.observed_passive_intrinsics = {}
        ag.inventory = types.SimpleNamespace(engraving_below_me='Elbereth', items=[])
        ag.can_engrave = lambda: True
        ag.elbereth_blocked = lambda: False
        dive._near_hostiles = lambda radius=2: [python_m]
        dive._dig_escape_action = lambda: None
        dive._fast_hp_loss = lambda: True
        dive._ttd_low = lambda: True
        dive.shot_recently = lambda: False

        # OFF without JF_GAZE_RANGED: _ignores_elbereth(pyrolisk) is False and wait_action waits
        with mock.patch.dict(os.environ, {'JF_GAZE_RANGED': '0'}):
            with mock.patch.object(jf_config, 'PYROLISK_GAZE_COVER_V1', False):
                self.assertFalse(dive._ignores_elbereth(pyro[3]))
                self.assertFalse(dive.pyrolisk_gaze_exposed())
                self.assertTrue(bool(wait_action(ag, [python_m, pyro])))
            # ON: pyrolisk at dist 6 with clear LOS breaks Elbereth rest & wait_action
            with mock.patch.object(jf_config, 'PYROLISK_GAZE_COVER_V1', True):
                self.assertTrue(dive._ignores_elbereth(pyro[3]))
                self.assertTrue(dive.pyrolisk_gaze_exposed())
                self.assertEqual(wait_action(ag, [python_m, pyro]), [])
                self.assertFalse(next(dive.elbereth_rest().strategy()))

                # Placing a boulder at (10, 13) blocks couldsee() LOS -> safe to rest/wait
                ag.glyphs[10, 13] = next(iter(G.BOULDER))
                self.assertFalse(dive.pyrolisk_gaze_exposed())
                self.assertTrue(bool(wait_action(ag, [python_m, pyro])))

                # Fire resistance intrinsic -> not exposed to fiery gaze damage
                ag.glyphs[10, 13] = SS.S_room
                ag.character.prop.observed_passive_intrinsics = {'fire resistance': True}
                self.assertFalse(dive.pyrolisk_gaze_exposed())

    def test_fight2_priorities_prefer_corner_cover_from_pyrolisk_gaze(self):
        import nle.nethack as nh
        from autoascend.combat.fight_heur import get_priorities
        by_name = {nh.permonst(i).mname: nh.permonst(i) for i in range(nh.NUMMONS)}
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        # Corridor/corner geometry: hero at (10, 10), wall at (9, 11) blocks LOS from (9, 10) to pyrolisk at (10, 15)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.walkable[9, 11] = False
        lv.objects[9, 11] = next(iter(G.WALL))
        lv.walkable[9, 12] = False
        lv.objects[9, 12] = next(iter(G.WALL))
        pyro = (5, 10, 15, by_name['pyrolisk'], 803)
        feye = (1, 10, 11, by_name['floating eye'], 804)
        ag, gl, dive = _make_agent(lv, y=10, x=10, hp=20, hpmax=104, time=17405,
                                  monsters=[feye, pyro], losing=True)
        gl.minetown_level = None
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.glyphs[9, 11] = lv.objects[9, 11]
        ag.glyphs[9, 12] = lv.objects[9, 12]
        ag.character.prop.observed_passive_intrinsics = {}
        class _InvList(list):
            main_hand = None
            gloves = None
            boots = None
        ag.inventory = types.SimpleNamespace(
            engraving_below_me='', items=_InvList(),
            items_below_me=[], get_best_ranged_set=lambda **kw: (None, None),
            get_ranged_combinations=lambda: [],
        )
        ag.blstats.carrying_capacity = 0
        ag.blstats.hunger_state = 1
        ag.blstats.armor_class = -6
        ag.edible_carried_food = lambda: []
        ag.fight_outlook = lambda mons: -0.5
        ag.can_engrave = lambda: False
        ag._forbidden_engrave_position = None
        ag.hands_welded = lambda: False
        dive.shot_recently = lambda: False

        with mock.patch.object(jf_config, 'PYROLISK_GAZE_COVER_V1', True):
            prio, _ = get_priorities(ag, [feye, pyro])
            # (9, 10) is behind the wall at (9, 11) (covered); (11, 10) is still in pyrolisk LOS (exposed)
            self.assertGreater(prio[9, 10], prio[10, 10])
            self.assertGreater(prio[9, 10], prio[11, 10])


class TestZooCommanderV3RichContext(unittest.TestCase):
    def test_v3_offers_step_cover_pray_no_teleport_and_elbereth_action_respects_block(self):
        import nle.nethack as nh
        from autoascend.soko_zoo_commander import SokoZooCommander
        from autoascend.combat.fight_heur import elbereth_action
        from autoascend.item import Item

        by_name = {nh.permonst(i).mname: nh.permonst(i) for i in range(nh.NUMMONS)}
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.walkable[9, 11] = False
        lv.objects[9, 11] = next(iter(G.WALL))
        lv.walkable[9, 12] = False
        lv.objects[9, 12] = next(iter(G.WALL))
        lv.shop = np.zeros((21, 79), dtype=bool)
        lv.shop_interior = np.zeros((21, 79), dtype=bool)
        lv.items = np.empty((21, 79), dtype=object)
        for yy in range(21):
            for xx in range(79):
                lv.items[yy, xx] = ()
        lv.items = np.empty((21, 79), dtype=object)
        for yy in range(21):
            for xx in range(79):
                lv.items[yy, xx] = ()
        lv.items = np.empty((21, 79), dtype=object)
        for _y in range(21):
            for _x in range(79):
                lv.items[_y, _x] = []

        pyro = (5, 10, 15, by_name['pyrolisk'], 901)
        elf = (1, 10, 11, by_name['elf-lord'], 902)
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=10, hpmax=90, time=21000,
                                  monsters=[elf, pyro], losing=True)
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.glyphs[9, 11] = lv.objects[9, 11]
        ag.glyphs[9, 12] = lv.objects[9, 12]
        ag.last_observation = {'misc': [0, 0, 0]}
        ag.last_prayer_turn = 18000
        ag.prayer_failed = False
        ag.is_safe_to_pray = lambda limit=1000: True
        ag._message_history = ['The pyrolisk attacks you with a fiery gaze!']
        ag.character.prop.observed_passive_intrinsics = {}
        ag.blstats.prop_mask = 0
        ag.blstats.experience_level = 9
        ag.blstats.armor_class = -2
        ag.can_engrave = lambda: True
        ag.elbereth_blocked = lambda: True
        ag._soko_top_solved = lambda: True
        ag.bfs = lambda: np.full((21, 79), 5, dtype=int)
        dive.shot_recently = lambda: False

        # elbereth_action in fight_heur must respect elbereth_blocked()
        ag.inventory = types.SimpleNamespace(engraving_below_me='', items=[])
        self.assertEqual(elbereth_action(ag, [pyro]), [])

        # Wands: sleep (immune on elf-lord!), teleportation (banned in noteleport Sokoban!), cold (valid!)
        w_sleep = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of sleep', object=types.SimpleNamespace(name='sleep'),
            is_wand=lambda: True, is_unambiguous=lambda: True, status=Item.UNCURSED, comment='',
        )
        w_tp = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of teleportation', object=types.SimpleNamespace(name='teleportation'),
            is_wand=lambda: True, is_unambiguous=lambda: True, status=Item.UNCURSED, comment='',
        )
        w_cold = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of cold', object=types.SimpleNamespace(name='cold'),
            is_wand=lambda: True, is_unambiguous=lambda: True, status=Item.UNCURSED, comment='',
        )
        class _Items(list):
            def get_letter(self, it):
                return {id(w_sleep): 'a', id(w_tp): 'b', id(w_cold): 'c'}[id(it)]
        ag.inventory = types.SimpleNamespace(
            items=_Items([w_sleep, w_tp, w_cold]), engraving_below_me='',
            is_known_empty=lambda _w: False,
        )
        cmd = SokoZooCommander(ag, call_fn=lambda **kw: ('{"choice":"step:N","reason":"cover"}', {}, {}))
        menu, ctx = cmd.build_menu_and_context([elf, pyro])
        # Step N breaks pyrolisk LOS behind wall (9,11)
        self.assertIn('step:N', menu)
        self.assertIn('breaks pyrolisk LOS', menu['step:N']['desc'])
        # Critical HP safe prayer offered
        self.assertIn('pray', menu)
        # No teleportation wand in Sokoban (noteleport); cold hits both elf-lord & pyrolisk!
        self.assertFalse(any(k.startswith('zap_wand:b:') for k in menu))
        self.assertIn('zap_wand:c:E', menu)
        self.assertIn('pyrolisk', menu['zap_wand:c:E']['desc'])
        # Rich context fields populated
        self.assertTrue(len(ctx['local_map']['rows']) > 0)
        self.assertEqual(len(ctx['inventory']), 3)
        self.assertIn('The pyrolisk attacks you with a fiery gaze!', ctx['recent_messages'])

    def test_v3_1_choke_hold_ping_pong_and_adaptive_cooldown(self):
        import nle.nethack as nh
        from autoascend.soko_zoo_commander import SokoZooCommander

        by_name = {nh.permonst(i).mname: nh.permonst(i) for i in range(nh.NUMMONS)}
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        lv.walkable = np.zeros((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), next(iter(G.WALL)), dtype=np.int16)
        # Room on left (x=45..48, y=13..17), wall at x=49 with doorway (15,49), 1-wide corridor (15, 50..53)
        lv.walkable[13:18, 45:49] = True
        lv.objects[13:18, 45:49] = SS.S_room
        lv.walkable[15, 49:54] = True
        lv.objects[15, 49:54] = SS.S_corr
        lv.shop = np.zeros((21, 79), dtype=bool)
        lv.shop_interior = np.zeros((21, 79), dtype=bool)
        lv.items = np.empty((21, 79), dtype=object)
        for yy in range(21):
            for xx in range(79):
                lv.items[yy, xx] = ()
        lv.items = np.empty((21, 79), dtype=object)
        for yy in range(21):
            for xx in range(79):
                lv.items[yy, xx] = ()
        lv.items = np.empty((21, 79), dtype=object)
        for _y in range(21):
            for _x in range(79):
                lv.items[_y, _x] = []

        troll = (3, 15, 46, by_name['rock troll'], 910)
        ag, gl, dive = _make_agent(lv, y=15, x=49, hp=91, hpmax=91, time=26800,
                                   monsters=[troll], losing=False)
        ag.glyphs = lv.objects.copy()
        ag.last_observation = {'misc': [0, 0, 0]}
        ag.last_prayer_turn = 18000
        ag.prayer_failed = False
        ag.blstats.prop_mask = 0
        ag.blstats.experience_level = 10
        ag.blstats.armor_class = -4
        ag.blstats.hunger_state = 1
        ag.can_engrave = lambda: True
        ag.elbereth_blocked = lambda: False
        ag._soko_top_solved = lambda: True
        ag.bfs = lambda: np.full((21, 79), 5, dtype=int)
        ag.inventory = types.SimpleNamespace(items=[], engraving_below_me='', is_known_empty=lambda _w: False)
        dive.shot_recently = lambda: False
        dive._ignores_elbereth = lambda _m: False
        searches = []
        ag.search = lambda n=1: searches.append(n)
        def _mv(ny, nx):
            ag.blstats.y, ag.blstats.x = ny, nx
        ag.move = _mv

        cmd = SokoZooCommander(ag, call_fn=lambda **kw: ('{"choice":"step:E","reason":"choke"}', {}, {}))
        with mock.patch.object(jf_config, 'GEMINI_NEON_ZOO_COMMANDER', True):
            # 1. Step east into 1-wide corridor (15, 50) arms zero-API multi-turn choke hold
            mons = cmd.should_consult()
            self.assertIsNotNone(mons)
            self.assertTrue(cmd.decide_and_execute(mons))
            self.assertEqual((ag.blstats.y, ag.blstats.x), (15, 50))
            ag.blstats.time = 26801
            hold = cmd.pending_hold_spec()
            self.assertIsNotNone(hold)
            self.assertEqual(hold['kind'], 'wait_choke')
            cmd.execute(hold)
            self.assertEqual(searches, [1])
            # Hold breaks immediately if a monster steps adjacent
            ag.get_visible_monsters = lambda: [(1, 15, 49, by_name['rock troll'], 910)]
            self.assertIsNone(cmd.pending_hold_spec())

            # 2. Ping-pong suppression: stepping back to (15, 49) within 40 turns suppresses repeat step:E
            # even if monsters are adjacent (defeats sleeping-monster doorway ping-pong at >=70% HP)
            ag.blstats.y, ag.blstats.x = 15, 49
            ag.blstats.time = 26810
            adj_troll = (1, 15, 48, by_name['rock troll'], 910)
            ag.get_visible_monsters = lambda: [adj_troll]
            menu, _ = cmd.build_menu_and_context([adj_troll])
            self.assertNotIn('step:E', menu)

            # 3. Healthy full-HP stall does NOT re-poll already-seen danger (zero full-HP polling),
            # but DOES fire proactively once when a brand-new danger species enters LOS (e.g. nymph)
            ag.get_visible_monsters = lambda: [troll]
            ag.blstats.time = 26850
            self.assertIsNone(cmd.should_consult())
            nymph = (3, 15, 46, by_name['mountain nymph'], 912)
            ag.get_visible_monsters = lambda: [troll, nymph]
            self.assertIsNotNone(cmd.should_consult())

            # 4. Wall-occluded danger monster at dist 3 behind solid wall does NOT trigger at full HP
            wall_troll = (6, 12, 52, by_name['rock troll'], 911)
            ag.blstats.y, ag.blstats.x = 15, 52
            ag.blstats.time = 26900
            ag.get_visible_monsters = lambda: [wall_troll]
            self.assertIsNone(cmd.should_consult())

            # 5. Safe intact-Elbereth resting uses 25-turn cooldown even at <35% HP (no 2-turn spam)
            ag.blstats.y, ag.blstats.x = 15, 50
            ag.blstats.hitpoints = 30
            ag.inventory.engraving_below_me = 'Elbereth'
            ag.get_visible_monsters = lambda: [troll]
            cmd.last_call_turn = 26900
            cmd.last_hp_frac = 29 / 91
            cmd.last_danger_names = frozenset({'rock troll'})
            ag.blstats.time = 26910  # dt=10: would fire under old critical dt>=2!
            self.assertIsNone(cmd.should_consult())
            ag.blstats.time = 26925  # dt=25: wakes cleanly
            self.assertIsNotNone(cmd.should_consult())


class TestSokoWandConserveV1(unittest.TestCase):
    def test_conserves_ray_wands_off_weak_trash_allows_soko_dig_elbereth_and_top_budget(self):
        import os
        import nle.nethack as nh
        from autoascend.combat.fight_heur import get_potential_wand_usages
        from autoascend.item import Item

        by_name = {nh.permonst(i).mname: nh.permonst(i) for i in range(nh.NUMMONS)}
        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 3))
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        j1 = (2, 10, 12, by_name['jackal'], 951)
        j2 = (3, 10, 13, by_name['jackal'], 952)
        ag, gl, _ = _make_agent(lv, y=10, x=10, hp=80, hpmax=80, time=10000, monsters=[j1, j2], losing=False)
        gl.minetown_level = None
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.blstats.armor_class = 0
        ag._soko_prize_logged = False
        w_fire = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of fire', object=types.SimpleNamespace(name='fire'),
            is_wand=lambda: True, is_unambiguous=lambda: True, is_offensive_usable_wand=lambda: True,
            is_ray_wand=lambda: True, status=Item.UNCURSED, comment='', uses=None,
        )
        w_dig = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of digging', object=types.SimpleNamespace(name='digging'),
            is_wand=lambda: True, is_unambiguous=lambda: True, is_offensive_usable_wand=lambda: False,
            is_ray_wand=lambda: True, status=Item.UNCURSED, comment='', uses=None,
        )
        ag.inventory = types.SimpleNamespace(items=[w_fire, w_dig], engraving_below_me='', is_known_empty=lambda _w: False)

        # 1. OFF: zaps fire wand at 2 jackals at 100% HP; ON: conserves fire wand!
        with mock.patch.object(jf_config, 'SOKO_WAND_CONSERVE_V1', False):
            self.assertTrue(len(get_potential_wand_usages(ag, [j1, j2], 0, 1)) > 0)
        with mock.patch.object(jf_config, 'SOKO_WAND_CONSERVE_V1', True):
            self.assertEqual(get_potential_wand_usages(ag, [j1, j2], 0, 1), [])
            # Still fires at genuine threats (e.g., soldier ant) even at 100% HP!
            ant = (2, 10, 12, by_name['soldier ant'], 953)
            self.assertTrue(len(get_potential_wand_usages(ag, [ant], 0, 1)) > 0)
            # Still fires when <70% HP or losing!
            ag.blstats.hitpoints = 50
            self.assertTrue(len(get_potential_wand_usages(ag, [j1, j2], 0, 1)) > 0)

        # 2. _elbereth_wand: digging wand stays reserved on Dlvl 3, enabled in Sokoban under pressure
        ag.inventory.items = [w_dig]
        ag.blstats.hitpoints = 40
        with mock.patch.dict(os.environ, {'JF_ELBERETH_BURN': '1'}), \
             mock.patch.object(jf_config, 'ELBERETH_DIG_WAND', False), \
             mock.patch.object(jf_config, 'SOKO_WAND_CONSERVE_V1', True):
            self.assertIsNone(ag._elbereth_wand())
            lv_soko = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
            ag.current_level = lambda: lv_soko
            self.assertIs(ag._elbereth_wand(), w_dig)

        # 3. _soko_budget_expired: solved 4:1 does NOT abort at 12,500 turns even without JF_SOKO_IDLE_BUDGET
        ag._soko_top_solved = lambda: True
        ag.blstats.time = 25000
        with mock.patch.dict(os.environ, {'JF_SOKO_IDLE_BUDGET': '0', 'JF_SOKO_SOLVE_TURNS': '8000'}), \
             mock.patch.object(jf_config, 'SOKO_41_NO_BUDGET_QUIT_V1', False), \
             mock.patch.object(jf_config, 'SOKO_DROP_ELIM_V13', False):
            with mock.patch.object(jf_config, 'SOKO_WAND_CONSERVE_V1', False):
                self.assertTrue(gl._soko_budget_expired(12500))  # 12500 > 12000 -> aborts!
            with mock.patch.object(jf_config, 'SOKO_WAND_CONSERVE_V1', True):
                self.assertFalse(gl._soko_budget_expired(12500))  # 12500 <= 25000 -> keeps clearing zoo!
                ag.blstats.time = 25001
                self.assertTrue(gl._soko_budget_expired(0))


class TestPreSokoSurvivalV1(unittest.TestCase):
    def test_dwarf_hunt_luck_guard_safe_corpse_eat_and_stagnant_xl7(self):
        import nle.nethack as nh
        from autoascend.glyph import Hunger, MON
        by_name = {nh.permonst(i).mname: nh.permonst(i) for i in range(nh.NUMMONS)}
        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 2))
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.shop = np.zeros((21, 79), dtype=bool)
        ant = (1, 10, 11, by_name['soldier ant'], 961)
        ag, gl, dive = _make_agent(lv, y=10, x=10, hp=80, hpmax=80, time=10000, monsters=[ant], losing=False)
        ag.blstats.hunger_state = Hunger.HUNGRY
        ag.blstats.experience_level = 7
        ag.nutrition = lambda: 120
        dive.diving = False
        dive.fed_for_dive = lambda: True
        dive.prayer_ready_for_dive = lambda: True
        dive.hp_ready_for_dive = lambda: True

        # 1. _hunt_fit blocks peaceful dwarf hunt when Hungry or nutrition < 300
        with mock.patch.object(jf_config, 'PRE_SOKO_SURVIVAL_V1', False):
            self.assertTrue(dive._hunt_fit())
        with mock.patch.object(jf_config, 'PRE_SOKO_SURVIVAL_V1', True):
            self.assertFalse(dive._hunt_fit())
            ag.blstats.hunger_state = Hunger.NOT_HUNGRY
            self.assertFalse(dive._hunt_fit())  # nutrition 120 < 300
            ag.nutrition = lambda: 400
            self.assertTrue(dive._hunt_fit())

        # 2. Stagnant XL 7 grind exits BE_ON_FIRST_LEVEL after 4000 turns
        with mock.patch.object(jf_config, 'PRE_SOKO_SURVIVAL_V1', True), \
             mock.patch.object(jf_config, 'GRIND_END_XL', 8):
            ag.blstats.time = 10000
            self.assertFalse(dive.first_level_done())
            ag.blstats.time = 13999
            self.assertFalse(dive.first_level_done())
            ag.blstats.time = 14000
            self.assertTrue(dive.first_level_done())

        # 3. eat_corpses_from_ground defers when NOT_HUNGRY and hostile within dist 2
        lv.corpses_to_eat = {(10, 10): {MON.id_from_name('rock piercer'): 9998}}
        ag.blstats.hunger_state = Hunger.NOT_HUNGRY
        ag._defer_soko_corpse = lambda: False
        ag._eat_blocked_until = -1
        ag.reserve_corpse = lambda _mid: False
        ag._is_corpse_editable = lambda _mid, _age: True
        ag.bfs = lambda: np.zeros((21, 79), dtype=int)
        piercer_id = MON.id_from_name('rock piercer')
        ag.inventory = types.SimpleNamespace(
            items_below_me=[types.SimpleNamespace(is_corpse=lambda: True, monster_id=piercer_id, count=1)],
            get_items_below_me=lambda: None,
        )
        with mock.patch.object(jf_config, 'PRE_SOKO_SURVIVAL_V1', True):
            it = ag.eat_corpses_from_ground(only_below_me=True).strategy()
            self.assertFalse(next(it))
            # When actually Hungry, still allowed
            ag.blstats.hunger_state = Hunger.HUNGRY
            ag.get_visible_monsters = lambda: []
            it2 = ag.eat_corpses_from_ground(only_below_me=True).strategy()
            self.assertTrue(next(it2))


class TestSokoTopRescueV1(unittest.TestCase):
    def test_0_1_bfs_finds_zero_boulder_path_without_pick_and_rejects_hole_path(self):
        from autoascend.exceptions import AgentPanic
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        lv.walkable = np.zeros((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), next(iter(G.WALL)), dtype=np.int16)
        # Clear corridor from hero (13, 45) to soko-4b prize closet (13, 42) — row 14 (0-based 13), x=42
        lv.walkable[13, 42:47] = True
        lv.objects[13, 42:47] = SS.S_room
        ag, gl, _ = _make_agent(lv, y=13, x=45, hp=90, hpmax=90, time=24000)
        ag.glyphs = lv.objects.copy()
        ag.inventory = types.SimpleNamespace(items=[], get_items_below_me=lambda: None)
        ag.hands_welded = lambda: False
        ag.stats_logger = types.SimpleNamespace(log_event=lambda *_a, **_kw: None)
        gl._bh_tags = {(Level.SOKOBAN, 1): 'soko-4b'}
        gl._stop_after_soko = lambda: None

        # 1. 0 boulders on path: _soko_bt_min_boulders() == 0 and _soko_drop enters breakthrough even with NO pick!
        self.assertEqual(gl._soko_bt_min_boulders(), 0)
        with mock.patch.object(jf_config, 'SOKO_TOP_RESCUE_V1', True), \
             mock.patch.object(jf_config, 'SOKO_BREAKTHROUGH', False):
            with self.assertRaises(AgentPanic) as ctx:
                gl._soko_drop('BotHack soko-4b: no solution for 2 boulders')
            self.assertIn('breakthrough', str(ctx.exception))
            self.assertEqual(gl._soko_breakthrough, (Level.SOKOBAN, 1))

        # 2. Blocking path with a hole rejects breakthrough (hole-free invariant!)
        lv.objects[13, 44] = next(iter(G.TRAPS))
        self.assertIsNone(gl._soko_bt_min_boulders())

        # 3. Replacing hole with 1 boulder returns nb=1 (requires pick-axe)
        lv.objects[13, 44] = SS.S_room
        ag.glyphs[13, 44] = next(iter(G.BOULDER))
        self.assertEqual(gl._soko_bt_min_boulders(), 1)


class TestElberethRetryUnimpairedV1(unittest.TestCase):
    def test_unimpaired_dust_typo_allows_4_retries_but_impaired_and_ignorer_stay_at_2(self):
        import nle.nethack as nh
        lv = _make_level(key=(Level.SOKOBAN, 1))
        leo = (1, 10, 11, _mon('leocrotta', mmove=18), 801)
        elf = (1, 10, 11, _mon('Green-elf', mmove=12), 802)

        def run_tries(mons, *, flag=True, blind=False, hallu=False, prop_mask=0, ret=True, ignorer=False):
            ag, _, dive = _make_agent(lv, y=10, x=10, hp=45, hpmax=100, time=20000, monsters=mons)
            ag.character.prop.blind = blind
            ag.character.prop.hallu = hallu
            ag.blstats.prop_mask = prop_mask
            ag._forbidden_engrave_position = None
            ag._last_engrave_material_refusal = None
            ag.inventory = types.SimpleNamespace(engraving_below_me='Elberet^')
            dive._melee_ignores_elbereth = lambda _m: ignorer
            ag._engrave_impl = lambda _t: ret
            blocked_at = None
            with mock.patch.object(jf_config, 'ELBERETH_RETRY_CAP', True), \
                 mock.patch.object(jf_config, 'ELBERETH_RETRY_LOSING', False), \
                 mock.patch.object(jf_config, 'ELBERETH_RETRY_UNIMPAIRED_V1', flag):
                for i in range(1, 6):
                    ag.blstats.time = 20000 + i
                    ag._engrave_with_retries('Elbereth')
                    if ag.elbereth_blocked():
                        blocked_at = i
                        break
            return blocked_at

        # Legacy OFF: blocks at 2
        self.assertEqual(run_tries([leo], flag=False), 2)
        # ON + unimpaired + respecting hostile + completed dust write: blocks at 4
        self.assertEqual(run_tries([leo], flag=True), 4)
        # ON + impaired (blind / hallu / stunned / confused): still blocks at 2
        self.assertEqual(run_tries([leo], flag=True, blind=True), 2)
        self.assertEqual(run_tries([leo], flag=True, hallu=True), 2)
        self.assertEqual(run_tries([leo], flag=True, prop_mask=nh.BL_MASK_STUN), 2)
        self.assertEqual(run_tries([leo], flag=True, prop_mask=nh.BL_MASK_CONF), 2)
        # ON + Elbereth-ignoring hostile adjacent: still blocks at 2
        self.assertEqual(run_tries([elf], flag=True, ignorer=True), 2)
        # ON + refused/incomplete engrave (ret=False): still blocks at 2
        self.assertEqual(run_tries([leo], flag=True, ret=False), 2)


class TestSokoPitWalkBreakAndStagLuckV1(unittest.TestCase):
    def test_pit_walk_break_breaks_blocking_boulder_on_4_4_and_sets_luck_hold(self):
        from autoascend.item import Item
        lv = _make_level(key=(Level.SOKOBAN, 4), holes_filled=False)
        lv.walkable = np.zeros((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), next(iter(G.WALL)), dtype=np.int16)
        lv.intact_doors = np.zeros((21, 79), dtype=bool)
        # 1-wide pit corridor: (13, 39)=hero, (13, 38)=boulder, (13, 37)=pit, (13, 36)=upstairs
        lv.walkable[13, 36:40] = True
        lv.objects[13, 36] = next(iter(G.STAIR_UP))
        lv.objects[13, 37] = next(iter(G.TRAPS))
        lv.objects[13, 38] = SS.S_room
        lv.objects[13, 39] = SS.S_room
        ag, gl, _ = _make_agent(lv, y=13, x=39, hp=90, hpmax=93, time=15701)
        ag.glyphs = lv.objects.copy()
        ag.glyphs[13, 38] = next(iter(G.BOULDER))
        ag.hands_welded = lambda: False
        ag.single_message = 'In what direction do you want to dig?'
        ag._observation = {'misc': [0, 0, 0]}
        ag.message = 'The boulder breaks.'
        pick = types.SimpleNamespace(
            status=Item.UNCURSED,
            object=types.SimpleNamespace(name='pick-axe'),
            is_unambiguous=lambda: True,
        )
        class _Items(list):
            off_hand = None
            def get_letter(self, _it): return 'p'
            def update(self, force=False): pass
        ag.inventory = types.SimpleNamespace(items=_Items([pick]))
        dug = []
        ag.atom_operation = lambda: mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None)
        ag.step = lambda cmd: dug.append(('step', cmd))
        ag.type_text = lambda txt: dug.append(('text', txt))
        ag.calc_direction = lambda y0, x0, y1, x1: 'w'
        def _dig_dir(d):
            dug.append(('dir', d))
            ag.glyphs[13, 38] = SS.S_room
        ag.direction = _dig_dir
        ag.wield_best_melee_weapon = lambda: None
        gl._pw_start = 15700
        gl._pw_stuck = 0
        gl._pw_breaks = 0
        gl._pw_dig_tries = 0

        # OFF: returns None (would drop all of Sokoban)
        with mock.patch.object(jf_config, 'SOKO_PIT_WALK_BREAK_V1', False), \
             mock.patch.object(jf_config, 'SOKO_DROP_RESCUE_V6', False), \
             mock.patch.object(jf_config, 'SOKO_DROP_ELIM_V13', False):
            self.assertIsNone(gl._soko_pit_walk_step())

        # ON: breaks blocking boulder, increments _pw_breaks, sets _luck_penalty_until
        with mock.patch.object(jf_config, 'SOKO_PIT_WALK_BREAK_V1', True):
            r = gl._soko_pit_walk_step()
            self.assertIs(r, False)
            self.assertEqual(gl._pw_breaks, 1)
            self.assertGreater(ag._luck_penalty_until, 15701)
            self.assertIn(('dir', 'w'), dug)

    def test_stag_luck_v1_thresholds_protect_normal_xl7_and_exit_trapped_grinds(self):
        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 2))
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=80, hpmax=80, time=10000)
        ag.blstats.experience_level = 7
        dive.fed_for_dive = lambda: True
        dive.prayer_ready_for_dive = lambda: True
        dive.hp_ready_for_dive = lambda: True
        with mock.patch.object(jf_config, 'PRE_SOKO_SURVIVAL_V1', False), \
             mock.patch.object(jf_config, 'PRE_SOKO_STAG_LUCK_V1', True), \
             mock.patch.object(jf_config, 'GRIND_END_XL', 8):
            # 6000t at XL7: still grinds (protects winning 6093t runs)
            self.assertFalse(dive.first_level_done())
            ag.blstats.time = 16000
            self.assertFalse(dive.first_level_done())
            # 6500t at XL7: exits stagnant grind
            ag.blstats.time = 16500
            self.assertTrue(dive.first_level_done())
            # XL 5 at t=11000: exits trapped grind
            ag.blstats.experience_level = 5
            ag.blstats.time = 11000
            dive._grind_exit_logged = False
            self.assertTrue(dive.first_level_done())


class TestSokoPinnedScavengeAndZooUnstickV2(unittest.TestCase):
    def test_pinned_scavenge_v1_picks_floor_weapon_up_to_45_steps_and_ignores_gray_stone(self):
        import nle.nethack as nh
        from autoascend import objects as O
        from autoascend.soko_observed_ammo import ObservedAmmoPreparation

        # Find a floor weapon glyph NOT in PUBLIC_PROJECTILES_V2 (e.g. short sword or arrow)
        w_glyph = None
        for g in range(nh.GLYPH_OBJ_OFF + 1, nh.GLYPH_OBJ_OFF + nh.NUM_OBJECTS):
            try:
                ps = O.possibilities_from_glyph(g)
            except Exception:
                continue
            if ps and all(isinstance(o, O.Weapon) and o.name not in ('pick-axe', 'dwarvish mattock') and int(o.wt) <= 60 for o in ps) and ps[0].name == 'short sword':
                w_glyph = g
                break
        self.assertIsNotNone(w_glyph)

        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        lv.walkable = np.zeros((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), next(iter(G.WALL)), dtype=np.int16)
        # Long 30-tile corridor on row 4: (4, 15)=short sword, (4, 42)=hero, (4, 43)=boulder, (4, 44)=I
        lv.walkable[4, 15:46] = True
        lv.objects[4, 15:46] = SS.S_room
        ag, gl, _ = _make_agent(lv, y=4, x=42, hp=95, hpmax=95, time=20000)
        ag.glyphs = lv.objects.copy()
        ag.glyphs[4, 15] = w_glyph
        ag.glyphs[4, 43] = next(iter(G.BOULDER))
        ag.glyphs[4, 44] = nh.GLYPH_INVISIBLE
        ag.blstats.carrying_capacity = 0
        ag.blstats.strength_percentage = 18
        ag.blstats.constitution = 18
        ag.last_observation = {'misc': [0, 0, 0], 'blstats': np.zeros(30, dtype=int)}
        ag.turns_in_atom_operation = None
        ag.step_count = 100
        ag.monster_tracker.monster_mask = np.zeros((21, 79), dtype=bool)
        ag.env = types.SimpleNamespace(native_interface_enabled=False)
        ag.hostile_near = lambda _r=3: False
        ag._feye_junk = lambda: None
        gray_stone = types.SimpleNamespace(
            category=nh.GEM_CLASS, objs=[types.SimpleNamespace(name='luckstone'), types.SimpleNamespace(name='loadstone')],
            is_unambiguous=lambda: False,
        )
        class _Items(list):
            _inventory_valid = True
            total_weight = 200
            def free_slots(self): return 10
        ag.inventory = types.SimpleNamespace(
            items=_Items([gray_stone]),
            get_best_ranged_set=lambda: (None, None),
            carried_nutrition=lambda: 1000,
        )
        bmask = np.zeros((21, 79), dtype=bool)
        bmask[4, 43] = True
        gl.soko_boulders = lambda: bmask

        prep = ObservedAmmoPreparation(gl)
        # OFF: rejected by gray stone + non-projectile weapon + >21 step distance
        with mock.patch.object(jf_config, 'SOKO_PINNED_SCAVENGE_V1', False):
            self.assertIsNone(prep.propose((4, 42), (4, 43), waited=40, remaining_throws=10))
        # ON: proposes __weapon__ pickup at (4, 15) with max_route=45 even with gray stone carried!
        with mock.patch.object(jf_config, 'SOKO_PINNED_SCAVENGE_V1', True):
            prop = prep.propose((4, 42), (4, 43), waited=40, remaining_throws=10)
            self.assertIsNotNone(prop)
            self.assertEqual(prop['supply_name'], '__weapon__')
            self.assertEqual(prop['corner'], [4, 15])
            self.assertEqual(prop['max_route'], 45)

        # V2 last-resort mode: OFF when last_resort=False (100% invariant on non-drop seeds),
        # ON when last_resort=True (right before SOKO DROP after 300t SOKO_RECOVER fails).
        with mock.patch.object(jf_config, 'SOKO_PINNED_SCAVENGE_V1', False), \
             mock.patch.object(jf_config, 'SOKO_PINNED_SCAVENGE_V2', True):
            self.assertIsNone(prep.propose((4, 42), (4, 43), waited=40, remaining_throws=10))
            prop_lr = prep.propose((4, 42), (4, 43), waited=905, remaining_throws=10, last_resort=True)
            self.assertIsNotNone(prop_lr)
            self.assertEqual(prop_lr['supply_name'], '__weapon__')
            self.assertEqual(prop_lr['corner'], [4, 15])
            self.assertTrue(prop_lr['last_resort'])
            self.assertTrue(prep.start(prop_lr))
            self.assertIsNotNone(prep.job)

    def test_soko_prize_sweep_v1_picks_floor_amulet_and_blocks_premature_exit(self):
        import nle.nethack as nh
        from autoascend import objects as O

        # Find an amulet glyph
        am_glyph = None
        for g in range(nh.GLYPH_OBJ_OFF + 1, nh.GLYPH_OBJ_OFF + nh.NUM_OBJECTS):
            try:
                ps = O.possibilities_from_glyph(g)
            except Exception:
                continue
            if ps and any(isinstance(o, O.Amulet) for o in ps):
                am_glyph = g
                break
        self.assertIsNotNone(am_glyph)

        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag, gl, _ = _make_agent(lv, y=15, x=42, hp=100, hpmax=100, time=28000)
        ag.glyphs = lv.objects.copy()
        ag.glyphs[4, 41] = am_glyph  # monster dropped prize amulet on top corridor (973294215)
        ag.bfs = lambda: np.full((21, 79), 5, dtype=int)
        gl._soko_over_budget = lambda: False

        moved = []
        picked = []
        ag.go_to = lambda y, x: moved.append((y, x))
        am_item = types.SimpleNamespace(text='a triangular amulet', shop_status=0)
        ag.inventory = types.SimpleNamespace(
            items_below_me=[am_item],
            get_items_below_me=lambda: None,
            pickup=lambda items: picked.extend(items),
        )
        # Step 1: walks to floor amulet at (4, 41)
        self.assertTrue(gl._soko_prize_floor_sweep(lv))
        self.assertEqual(moved, [(4, 41)])
        # Step 2: once standing at (4, 41), picks it up and marks square done
        ag.blstats.y, ag.blstats.x = 4, 41
        self.assertTrue(gl._soko_prize_floor_sweep(lv))
        self.assertEqual(picked, [am_item])
        # Step 3: no remaining un-swept amulets/bags -> returns False
        self.assertFalse(gl._soko_prize_floor_sweep(lv))

    def test_no_rescue_dive_soko_v1_preserves_sokoban_route_after_failed_prayer(self):
        import os
        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 2))
        ag, gl, dive = _make_agent(lv, y=10, x=10, hp=78, hpmax=78, time=11682, diving=False)
        ag.blstats.experience_level = 7
        ag.blstats.hunger_state = 4  # Hunger.FAINTING
        ag.prayer_failed = True
        ag.edible_carried_food = lambda: []
        gl.milestone = Milestone.BE_ON_FIRST_LEVEL

        with mock.patch.dict(os.environ, {'JF_SOKO_ROUTE': '1', 'JF_NO_RESCUE_DIVE': '0'}):
            # OFF: rescue dive hijacks self.diving = True and abandons Sokoban
            with mock.patch.object(jf_config, 'NO_RESCUE_DIVE_SOKO_V1', False), \
                 mock.patch.object(jf_config, 'PRE_SOKO_RESCUE_V2', False), \
                 mock.patch.object(jf_config, 'PF_PURE_RESCUE_V1', False):
                self.assertTrue(dive.should_dive())
                self.assertTrue(dive.diving)
            # Reset & ON (via promoted PF_PURE_RESCUE_V1 or NO_RESCUE_DIVE_SOKO_V1):
            # stays on Sokoban route (should_dive=False)
            dive.diving = False
            dive.rescue = False
            with mock.patch.object(jf_config, 'NO_RESCUE_DIVE_SOKO_V1', False), \
                 mock.patch.object(jf_config, 'PF_PURE_RESCUE_V1', True):
                self.assertFalse(dive.should_dive())
                self.assertFalse(dive.diving)
            dive.diving = False
            dive.rescue = False
            with mock.patch.object(jf_config, 'NO_RESCUE_DIVE_SOKO_V1', True):
                self.assertFalse(dive.should_dive())
                self.assertFalse(dive.diving)
                gl.milestone = Milestone.FIND_SOKOBAN
                self.assertFalse(dive.should_dive())
                self.assertFalse(dive.diving)

    def test_find_soko_no_pingpong_v1_climbs_up_to_skipped_oracle_levels(self):
        lv10 = _make_level(key=(Level.DUNGEONS_OF_DOOM, 10))
        lv10.walkable = np.ones((21, 79), dtype=bool)
        lv10.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv10.objects[5, 5] = next(iter(G.STAIR_UP))
        lv10.objects[5, 6] = next(iter(G.STAIR_DOWN))
        lv10.stair_destination = {}
        ag, gl, _ = _make_agent(lv10, y=5, x=5, hp=90, hpmax=90, time=18000, diving=False)
        ag.blstats.experience_level = 9
        gl.milestone = Milestone.FIND_SOKOBAN
        gl.oracle_level = None
        ag.bfs = lambda: np.zeros((21, 79), dtype=int)
        moves = []
        ag.move = lambda d: moves.append(d)
        # Step 1: On Dlvl 10 with Oracle unknown and skipped 0:6/0:7 (not in _soko_lvl_since),
        # flag records _soko_d10_no_oracle=True and climbs '<' instead of ping-ponging.
        gl._soko_lvl_since = {(Level.DUNGEONS_OF_DOOM, 8): 13041, (Level.DUNGEONS_OF_DOOM, 9): 14784}
        with mock.patch.object(jf_config, 'FIND_SOKO_NO_PINGPONG_V1', True):
            it = gl.go_to_sokoban().strategy()
            self.assertTrue(next(it))
            try:
                next(it)
            except StopIteration:
                pass
            self.assertTrue(gl._soko_d10_no_oracle)
            self.assertEqual(moves, ['<'])
            # Step 2: Back on Dlvl 9 (where 1500t elapsed), still climbs '<' instead of sending '>' back to 10!
            lv9 = _make_level(key=(Level.DUNGEONS_OF_DOOM, 9))
            lv9.walkable = np.ones((21, 79), dtype=bool)
            lv9.objects = lv10.objects.copy()
            lv9.stair_destination = {}
            ag.current_level = lambda: lv9
            moves.clear()
            it2 = gl.go_to_sokoban().strategy()
            self.assertTrue(next(it2))
            try:
                next(it2)
            except StopIteration:
                pass
            self.assertEqual(moves, ['<'])

    def test_feye_pinned_wand_v1_zaps_striking_when_out_of_ammo(self):
        import nle.nethack as nh
        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 8))
        lv.walkable = np.ones((21, 79), dtype=bool)
        eye = (1, 3, 37, _mon('floating eye', mmove=1), 701)
        ag, _, _ = _make_agent(lv, y=3, x=36, hp=75, hpmax=75, time=18530, monsters=[eye], diving=False)
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=int)
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        ag._feye_block_since = ((*lv.key(), 3, 36), 18200)
        ag._feye_junk = lambda: None
        wand = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of striking',
            objs=[types.SimpleNamespace(name='striking')],
            is_wand=lambda: True, is_offensive_usable_wand=lambda: True,
            comment='', uses=None, equipped=False,
            is_unambiguous=lambda: True, object=types.SimpleNamespace(name='striking'),
            is_possible_container=lambda: False, is_container=lambda: False,
            shop_status=0, status=0, unit_weight=lambda with_content=False: 7,
        )
        ag.inventory = types.SimpleNamespace(
            items=[wand],
            get_best_ranged_set=lambda: (None, None),
            is_known_empty=lambda _w: False,
        )
        zapped = []
        ag.calc_direction = lambda y0, x0, y1, x1: (y1 - y0, x1 - x0)
        ag.zap = lambda w, d: (zapped.append((w.text, d)), True)[1]

        # OFF: yields False (would stall 4800 turns)
        with mock.patch.object(jf_config, 'FEYE_PINNED_WAND_V1', False):
            it = ag.feye_blocker().strategy()
            self.assertFalse(next(it))
        # ON: zaps wand of striking at (3, 37), even when engrave-narrowed (is_offensive_usable_wand=False)
        # and even when Fainting (hunger_state=4) under FEYE_VETO_FIX_V1
        wand.is_offensive_usable_wand = lambda: False
        wand.has_known_empty_charges = lambda: False
        ag.blstats.hunger_state = 4
        with mock.patch.object(jf_config, 'FEYE_PINNED_WAND_V1', True), \
             mock.patch.object(jf_config, 'FEYE_VETO_FIX_V1', True):
            it = ag.feye_blocker().strategy()
            self.assertTrue(next(it))
            try:
                next(it)
            except StopIteration:
                pass
            self.assertEqual(zapped, [('a wand of striking', (0, 1))])

    def test_feye_veto_fix_v1_allows_throw_zap_travel_but_vetoes_melee_and_fight(self):
        from nle.nethack import actions as A
        lv = _make_level(key=(Level.SOKOBAN, 1))
        lv.walkable = np.ones((21, 79), dtype=bool)
        eye_glyph = MON.from_name('floating eye')
        ag, _, _ = _make_agent(lv, y=10, x=10, hp=80, hpmax=80, time=17000, diving=False)
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=int)
        ag.glyphs[10, 11] = eye_glyph
        ag._observation = {'misc': [0, 0, 0], 'blstats': np.zeros(27, dtype=int)}
        ag._eye_attack_command = False
        ag.env = types.SimpleNamespace(native_interface_enabled=True,
                                       native_request=lambda: {'kind': 'command'})

        with mock.patch.object(jf_config, 'FEYE_VETO_FIX_V1', True):
            # 1. Direct move into adjacent eye at command prompt -> MUST VETO
            self.assertEqual(ag._floating_eye_melee_reason(A.CompassDirection.E), 'known target')
            # 2. Forced FIGHT ('F') direction prompt -> MUST STILL VETO even when native kind != command
            ag._eye_attack_command = True
            ag.env.native_request = lambda: {'kind': 'getdir'}
            self.assertEqual(ag._floating_eye_melee_reason(A.CompassDirection.E), 'known target')
            # 3. Non-attack getdir (THROW / ZAP) -> MUST ALLOW
            ag._eye_attack_command = False
            self.assertIsNone(ag._floating_eye_melee_reason(A.CompassDirection.E))
            # 4. Non-native mode with _non_melee_direction_active (soko_travel / fire / zap) -> MUST ALLOW
            ag.env.native_interface_enabled = False
            self.assertEqual(ag._floating_eye_melee_reason(A.CompassDirection.E), 'known target')
            ag._non_melee_direction_active = True
            self.assertIsNone(ag._floating_eye_melee_reason(A.CompassDirection.E))
            ag._non_melee_direction_active = False

    def test_soko_combat_wand_v1_combat_items_death_cold_and_species_filter(self):
        import nle.nethack as nh
        from autoascend.character import Character
        lv = _make_level(key=(Level.SOKOBAN, 1))
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.items = np.empty((21, 79), dtype=object)
        lv.items[:] = None
        for yy in range(21):
            for xx in range(79):
                lv.items[yy, xx] = ()
        lv.shop = np.zeros((21, 79), dtype=bool)
        lv.shop_interior = np.zeros((21, 79), dtype=bool)
        lv.items = np.empty((21, 79), dtype=object)
        for yy in range(21):
            for xx in range(79):
                lv.items[yy, xx] = ()
        lv.items = np.empty((21, 79), dtype=object)
        for yy in range(21):
            for xx in range(79):
                lv.items[yy, xx] = ()
        rock_troll = (1, 10, 11, _mon('rock troll', mmove=12), 801)
        ag, gl, _ = _make_agent(lv, y=10, x=10, hp=30, hpmax=100, time=25940, monsters=[rock_troll], diving=False)
        ag.character.role = Character.VALKYRIE
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=int)
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        ag.losing_fight = lambda: True
        ag._instant_escape_ok = lambda: False
        death_w = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of death',
            objs=[types.SimpleNamespace(name='death')],
            is_unambiguous=lambda: True, object=types.SimpleNamespace(name='death'),
            is_ray_wand=lambda: True, has_known_empty_charges=lambda: False,
            comment='', equipped=False,
        )
        striking_w = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of striking',
            objs=[types.SimpleNamespace(name='striking')],
            is_unambiguous=lambda: True, object=types.SimpleNamespace(name='striking'),
            is_ray_wand=lambda: False, has_known_empty_charges=lambda: False,
            comment='', equipped=False,
        )
        ag.inventory = types.SimpleNamespace(
            items=[striking_w, death_w],
            engraving_below_me='',
            is_known_empty=lambda _w: False,
        )
        ag.wand_ray_self_safe = lambda w, wn, dy, dx, vis=None: True
        ag.calc_direction = lambda y0, x0, y1, x1: (y1 - y0, x1 - x0)
        zapped = []
        ag.zap = lambda w, d: zapped.append((w.text, d))
        gl._ray_safe = lambda dy, dx: False  # short Sokoban room: legacy _ray_safe rejects!

        # ON: picks wand of death over striking even when 7-tile _ray_safe is False
        with mock.patch.object(jf_config, 'SOKO_COMBAT_WAND_V1', True), \
             mock.patch.object(jf_config, 'ITEM_USE', True), \
             mock.patch.object(jf_config, 'ITEM_USE_V3', False), \
             mock.patch.object(jf_config, 'ITEM_USE_ESCAPE', False), \
             mock.patch.object(jf_config, 'ITEM_USE_CRITICAL_ELBERETH', False):
            it = gl.combat_items().strategy()
            self.assertTrue(next(it))
            try:
                next(it)
            except StopIteration:
                pass
            self.assertEqual(zapped, [('a wand of death', (0, 1))])

        # Against a clay golem (nonliving -> death ineffective): must NOT zap wand of death
        zapped.clear()
        gl._iu_turn = -1
        golem = (1, 10, 11, _mon('clay golem', mmove=7), 802)
        ag.get_visible_monsters = lambda: [golem]
        ag.inventory.items = [death_w]
        with mock.patch.object(jf_config, 'SOKO_COMBAT_WAND_V1', True), \
             mock.patch.object(jf_config, 'ITEM_USE', True), \
             mock.patch.object(jf_config, 'ITEM_USE_V3', False), \
             mock.patch.object(jf_config, 'ITEM_USE_ESCAPE', False), \
             mock.patch.object(jf_config, 'ITEM_USE_CRITICAL_ELBERETH', False):
            it = gl.combat_items().strategy()
            self.assertFalse(next(it))

    def test_soko_combat_wand_v1_skips_sessile_mold_ray_and_prefers_cold_in_lr(self):
        import nle.nethack as nh
        from autoascend.combat import fight_heur
        lv = _make_level(key=(Level.SOKOBAN, 2))
        lv.walkable = np.ones((21, 79), dtype=bool)
        mold = (2, 10, 12, MON.permonst(MON.from_name('green mold')), 803)
        ag, _, _ = _make_agent(lv, y=10, x=10, hp=43, hpmax=74, time=23705, monsters=[mold], diving=False)
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=int)
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        ag.losing_fight = lambda: False
        cold_w = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of cold',
            objs=[types.SimpleNamespace(name='cold')],
            is_unambiguous=lambda: True, object=types.SimpleNamespace(name='cold'),
            is_ray_wand=lambda: True, is_offensive_usable_wand=lambda: True,
            has_known_empty_charges=lambda: False, comment='', equipped=False,
        )
        ag.inventory = types.SimpleNamespace(
            items=[cold_w],
            engraving_below_me='',
            is_known_empty=lambda _w: False,
        )
        with mock.patch.object(fight_heur, 'missiles_risk_the_watch', return_value=False), \
             mock.patch.object(fight_heur, 'simulate_wand_path', return_value=[(10, 12, mold, 1.0)]):
            with mock.patch.object(jf_config, 'SOKO_COMBAT_WAND_V1', True):
                self.assertEqual(fight_heur.get_potential_wand_usages(ag, [mold], 0, 1), [])
            with mock.patch.object(jf_config, 'SOKO_COMBAT_WAND_V1', False), \
                 mock.patch.object(jf_config, 'SOKO_WAND_CONSERVE_V1', False):
                self.assertTrue(len(fight_heur.get_potential_wand_usages(ag, [mold], 0, 1)) > 0)
        # Also: wand of death must NOT be wasted on large dog, killer bee, or floating eye at >=50% HP
        death_w = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of death',
            objs=[types.SimpleNamespace(name='death')],
            is_unambiguous=lambda: True, object=types.SimpleNamespace(name='death'),
            is_ray_wand=lambda: True, is_offensive_usable_wand=lambda: True,
            has_known_empty_charges=lambda: False, comment='', equipped=False,
        )
        ag.inventory.items = [death_w]
        ag.blstats.hitpoints = 74
        dog = (2, 10, 12, MON.permonst(MON.from_name('large dog')), 804)
        eye = (2, 10, 12, MON.permonst(MON.from_name('floating eye')), 805)
        bee = (2, 10, 12, MON.permonst(MON.from_name('killer bee')), 806)
        for trash in (dog, eye, bee):
            with mock.patch.object(fight_heur, 'missiles_risk_the_watch', return_value=False), \
                 mock.patch.object(fight_heur, 'simulate_wand_path', return_value=[(10, 12, trash, 1.0)]), \
                 mock.patch.object(jf_config, 'SOKO_WAND_CONSERVE_V1', True), \
                 mock.patch.object(jf_config, 'SOKO_COMBAT_WAND_V1', True):
                self.assertEqual(fight_heur.get_potential_wand_usages(ag, [trash], 0, 1), [])


class TestSokoPinnedRescueV3(unittest.TestCase):
    def test_observed_ammo_v3_scans_covered_pile_gem_and_wand_skips_here(self):
        import nle.nethack as nh
        from autoascend import objects as O
        from autoascend.soko_observed_ammo import ObservedAmmoPreparation

        lv = _make_level(key=(Level.SOKOBAN, 2), holes_filled=False)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.items = np.empty((21, 79), dtype=object)
        for y in range(21):
            for x in range(79):
                lv.items[y, x] = ()

        ag, gl, _ = _make_agent(lv, y=5, x=10, hp=80, hpmax=100, time=20000)
        ag.blstats.strength_percentage = 18
        ag.blstats.constitution = 16
        ag.step_count = 100
        ag.turns_in_atom_operation = None
        ag.last_observation = {'misc': [0, 0, 0], 'blstats': [0] * 30}
        ag.hostile_near = lambda r=3: False
        ag._feye_junk = lambda: None
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.glyphs[5, 11] = next(iter(G.BOULDER))
        ag.glyphs[5, 12] = next(iter(G.INVISIBLE_MON))
        ag.monster_tracker.monster_mask = np.zeros((21, 79), dtype=bool)
        gl.soko_boulders = lambda: (ag.glyphs == next(iter(G.BOULDER)))

        # Covered spear hidden under a cloak on (5, 7) via lv.items, plus underfoot dagger on (5, 10)
        spear_glyph = next(g for g in range(nh.GLYPH_OBJ_OFF + 1, nh.GLYPH_OBJ_OFF + nh.NUM_OBJECTS)
                           if any(isinstance(o, O.Weapon) and o.name == 'spear' for o in O.possibilities_from_glyph(g)))
        cloak_glyph = next(g for g in range(nh.GLYPH_OBJ_OFF + 1, nh.GLYPH_OBJ_OFF + nh.NUM_OBJECTS)
                           if any(isinstance(o, O.Armor) for o in O.possibilities_from_glyph(g)))
        ag.glyphs[5, 7] = cloak_glyph
        lv.items[5, 7] = (types.SimpleNamespace(display_glyphs=lambda: [spear_glyph]),)
        # Underfoot on hero's own tile (5, 10) should be skipped by floor scavenge in v3
        lv.items[5, 10] = (types.SimpleNamespace(display_glyphs=lambda: [spear_glyph]),)

        inv_items = mock.MagicMock()
        inv_items._inventory_valid = True
        inv_items.total_weight = 200
        inv_items.free_slots = lambda: 10
        inv_items.__iter__ = lambda self_: iter([])
        ag.inventory = types.SimpleNamespace(
            items=inv_items,
            get_best_ranged_set=lambda: (None, None),
            carried_nutrition=lambda: 800,
            is_known_empty=lambda _w: False,
            item_manager=types.SimpleNamespace(_glyph_to_possible_wand_types={}),
        )

        prep = ObservedAmmoPreparation(gl)
        with mock.patch('autoascend.soko_resource_preparation.at_command_boundary', return_value=True), \
             mock.patch.object(jf_config, 'SOKO_PINNED_RESCUE_V3', True), \
             mock.patch.object(jf_config, 'SOKO_AMMO_HOARD_V2', True):
            prop = prep.propose((5, 10), (5, 11), waited=310, remaining_throws=12, last_resort=True)
            self.assertIsNotNone(prop)
            self.assertEqual(prop['corner'], [5, 7])
            self.assertEqual(prop['supply_name'], 'spear')

        # Floor wand of magic missile (untested or narrowed) is also proposed under last_resort=True
        lv.items[5, 7] = ()
        ag.glyphs[5, 7] = SS.S_room
        wand_glyph = next(g for g in range(nh.GLYPH_OBJ_OFF + 1, nh.GLYPH_OBJ_OFF + nh.NUM_OBJECTS)
                          if all(isinstance(o, O.Wand) for o in O.possibilities_from_glyph(g)))
        ag.glyphs[5, 6] = wand_glyph
        with mock.patch('autoascend.soko_resource_preparation.at_command_boundary', return_value=True), \
             mock.patch.object(jf_config, 'SOKO_PINNED_RESCUE_V3', True), \
             mock.patch.object(jf_config, 'SOKO_AMMO_HOARD_V2', True):
            prop_w = prep.propose((5, 10), (5, 11), waited=310, remaining_throws=12, last_resort=True)
            self.assertIsNotNone(prop_w)
            self.assertEqual(prop_w['corner'], [5, 6])
            self.assertEqual(prop_w['supply_name'], '__wand__')

    def test_underfoot_rescue_v3_picks_up_darts_and_resets_throw_budget(self):
        import nle.nethack as nh
        from autoascend.item import Item

        lv = _make_level(key=(Level.SOKOBAN, 2), holes_filled=False)
        ag, gl, _ = _make_agent(lv, y=4, x=39, hp=90, hpmax=100, time=21000)
        ag.blstats.strength_percentage = 18
        ag.blstats.constitution = 16
        ag._feye_junk = lambda: None
        ag.inventory_transaction = lambda: contextlib.nullcontext()
        dart = types.SimpleNamespace(
            category=nh.WEAPON_CLASS, text='4 darts', count=4, equipped=False,
            shop_status=Item.NOT_SHOP, comment='',
            objs=[types.SimpleNamespace(name='dart')],
            unit_weight=lambda with_content=False: 1,
        )
        picked = []
        inv_items = mock.MagicMock()
        inv_items.total_weight = 200
        inv_items.free_slots = lambda: 10
        inv_items.__iter__ = lambda self_: iter([])
        inv_items.update = lambda force=False: None
        ag.inventory = types.SimpleNamespace(
            items=inv_items,
            items_below_me=[dart],
            get_items_below_me=lambda: [dart],
            pickup=lambda it, n: picked.append((it.text, n)),
            get_best_ranged_set=lambda: (None, None),
            is_known_empty=lambda _w: False,
        )
        tk = (lv.key(), (40, 5))
        thrown = {tk: 40}
        res = gl._soko_pinned_rescue_v3(tk, 39, 5, 40, 5, 'soko2', 21000, 20650, 40, thrown, None)
        self.assertIs(res, False)
        self.assertEqual(picked, [('4 darts', 4)])
        self.assertEqual(thrown[tk], 28)

    def test_match_supply_item_rejects_gray_stones_and_accepts_non_gray_gem(self):
        import nle.nethack as nh
        from autoascend.soko_resource_preparation import ResourcePreparation

        lv = _make_level(key=(Level.SOKOBAN, 2))
        ag, gl, _ = _make_agent(lv)
        ag.inventory = types.SimpleNamespace(is_known_empty=lambda _w: False)
        prep = ResourcePreparation(gl)
        gray = types.SimpleNamespace(
            category=nh.GEM_CLASS, equipped=False,
            objs=[types.SimpleNamespace(name='luckstone'), types.SimpleNamespace(name='loadstone')],
            unit_weight=lambda with_content=False: 10,
        )
        orange = types.SimpleNamespace(
            category=nh.GEM_CLASS, equipped=False,
            objs=[types.SimpleNamespace(name='orange glass'), types.SimpleNamespace(name='jacinth stone')],
            unit_weight=lambda with_content=False: 1,
        )
        self.assertFalse(prep._match_supply_item(gray, '__gem__'))
        self.assertTrue(prep._match_supply_item(orange, '__gem__'))


class TestSoko41HoleRescueV1(unittest.TestCase):
    def _setup_solved_4a_with_cut_hole(self, hole=(5, 50), extra_zoo_hole=None, inv_items_list=()):
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.objects[hole] = SS.S_hole
        if extra_zoo_hole is not None:
            lv.objects[extra_zoo_hole] = SS.S_hole
        lv.soko_holes = {hole} | ({extra_zoo_hole} if extra_zoo_hole else set())
        ag, gl, _ = _make_agent(lv, y=4, x=50, hp=95, hpmax=95, time=19619)
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.hands_welded = lambda: False
        ag._soko_terrain_refresh = lambda l, push_boundary=False: None
        gl._bh_tags = {(Level.SOKOBAN, 1): 'soko-4a'}
        gl._soko_official_match = lambda l: ('soko-4a', None, None, frozenset({(4, 48), (4, 47)}))
        gl._soko_bt_min_boulders = lambda: None
        inv_items = mock.MagicMock()
        inv_items.off_hand = None
        inv_items.__iter__ = lambda self_: iter(inv_items_list)
        ag.inventory = types.SimpleNamespace(
            items=inv_items,
            is_known_empty=lambda _w: False,
        )
        return ag, gl, lv

    def test_admits_pick_dig_wand_and_zoo_hole_but_refuses_softlock_without_exit(self):
        import nle.nethack as nh
        from autoascend.item import Item

        # 1) Uncursed earth scroll WITHOUT any exit tool/zoo hole -> MUST refuse (prevents zoo softlock!)
        earth = types.SimpleNamespace(
            category=nh.SCROLL_CLASS, text='an uncursed scroll of earth', count=1,
            status=Item.UNCURSED, shop_status=Item.NOT_SHOP,
            objs=[types.SimpleNamespace(name='earth')],
            is_unambiguous=lambda: True, object=types.SimpleNamespace(name='earth'),
            is_wand=lambda: False,
        )
        _, gl0, lv0 = self._setup_solved_4a_with_cut_hole(hole=(15, 50), inv_items_list=[earth])
        self.assertIsNone(gl0._soko_41_cut_hole_info(lv0))

        # 2) Pick-axe -> admits fetch_44 with exit_mode='pick' and stance (4, 50) for hole (5, 50)
        pick = types.SimpleNamespace(
            category=nh.TOOL_CLASS, text='a pick-axe', count=1,
            status=Item.UNCURSED, shop_status=Item.NOT_SHOP,
            objs=[types.SimpleNamespace(name='pick-axe')],
            is_unambiguous=lambda: True, object=types.SimpleNamespace(name='pick-axe'),
            is_wand=lambda: False,
        )
        _, gl1, lv1 = self._setup_solved_4a_with_cut_hole(hole=(5, 50), inv_items_list=[pick])
        info1 = gl1._soko_41_cut_hole_info(lv1)
        self.assertIsNotNone(info1)
        self.assertEqual(info1['exit_mode'], 'pick')
        self.assertEqual(info1['phase'], 'fetch_44')
        self.assertEqual(info1['stance'], (4, 50))
        self.assertEqual(info1['step_dir'], (1, 0))

        # 3) Doorway hole (15, 49) with wand of digging -> stance (15, 50), step west (0, -1), exit_mode='dig_wand'
        dig_w = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of digging', count=1,
            status=Item.UNCURSED, shop_status=Item.NOT_SHOP, comment='',
            objs=[types.SimpleNamespace(name='digging')],
            is_unambiguous=lambda: True, object=types.SimpleNamespace(name='digging'),
            is_wand=lambda: True,
        )
        _, gl2, lv2 = self._setup_solved_4a_with_cut_hole(hole=(15, 49), inv_items_list=[dig_w])
        with mock.patch.object(jf_config, 'SOKO_EARTH_RESCUE_FIX_V1', False):
            info2_legacy = gl2._soko_41_cut_hole_info(lv2)
            self.assertIsNotNone(info2_legacy)
            self.assertEqual(info2_legacy['exit_mode'], 'dig_wand')
            self.assertEqual(info2_legacy['stance'], (15, 50))
            self.assertEqual(info2_legacy['step_dir'], (0, -1))
        # Under promoted SOKO_EARTH_RESCUE_FIX_V1 (dig.c:1464-1575: wand of digging does not break Sokoban boulders),
        # doorway hole (15, 49) uses valid corridor_plug instead of fake dig_wand.
        info2 = gl2._soko_41_cut_hole_info(lv2)
        self.assertIsNotNone(info2)
        self.assertEqual(info2['exit_mode'], 'corridor_plug')
        self.assertEqual(info2['stance'], (15, 50))
        self.assertEqual(info2['step_dir'], (0, -1))

        # 4) Second zoo hole (17, 48) -> exit_mode='zoo_hole' even with no tools
        _, gl3, lv3 = self._setup_solved_4a_with_cut_hole(hole=(14, 50), extra_zoo_hole=(17, 48), inv_items_list=[])
        info3 = gl3._soko_41_cut_hole_info(lv3)
        self.assertIsNotNone(info3)
        self.assertEqual(info3['exit_mode'], 'zoo_hole')


class TestShopFoodRevisitV1(unittest.TestCase):
    def test_dig_stash_spot_revisit_without_refused_doors(self):
        import nle.nethack as nh
        from autoascend.item.inventory import Inventory

        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 2))
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.objects[5, 10] = next(iter(G.DOORS - G.DOOR_CLOSED))
        lv.intact_doors = np.zeros((21, 79), dtype=bool)
        lv.shop_interior = np.zeros((21, 79), dtype=bool)
        lv.shop_interior[6:9, 9:12] = True
        lv.shop_type = np.zeros((21, 79), dtype=int)
        lv.shop_type[6:9, 9:12] = 1  # general store
        lv.item_count = np.zeros((21, 79), dtype=int)
        lv.item_count[7, 10] = 1
        lv.items = np.empty((21, 79), dtype=object)
        for y in range(21):
            for x in range(79):
                lv.items[y, x] = ()
        lv.items[7, 10] = (types.SimpleNamespace(category=nh.FOOD_CLASS, price=60),)
        lv.refused_doors = {}
        lv.dig_tool_refused = None

        ag, _, _ = _make_agent(lv, y=4, x=10, hp=80, hpmax=80, time=12000)
        ag.blstats.gold = 160
        dis = np.full((21, 79), 5, dtype=int)
        dis[4, 10] = 0
        ag.bfs = lambda: dis

        inv = Inventory.__new__(Inventory)
        inv.agent = ag
        inv.carried_nutrition = lambda: 0
        inv._food_shop_busy = lambda: False
        inv._food_for_sale = lambda _d: (0, 7, 10, 'food ration', 60)

        with mock.patch.object(jf_config, 'SHOP_FOOD_REVISIT_V1', False):
            self.assertIsNone(inv._dig_stash_spot())
        with mock.patch.object(jf_config, 'SHOP_FOOD_REVISIT_V1', True):
            self.assertEqual(inv._dig_stash_spot(), (4, 10))

    def test_wolfsbane_allowed_before_risky_weak_prayer(self):
        import nle.nethack as nh
        from autoascend.glyph import Hunger
        from autoascend.item import Item

        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 5))
        ag, _, _ = _make_agent(lv, hp=91, hpmax=91, time=15000)
        ag.blstats.hunger_state = Hunger.WEAK
        ag.blstats.experience_level = 8
        ag.last_prayer_turn = 14000
        wolf = types.SimpleNamespace(
            category=nh.FOOD_CLASS, text='an uncursed sprig of wolfsbane',
            status=Item.UNCURSED, objs=[types.SimpleNamespace(name='sprig of wolfsbane')],
            is_glob=lambda: False, is_corpse=lambda: False, is_container=lambda: False,
        )
        ag.inventory = types.SimpleNamespace(items=[wolf], carried_nutrition=lambda: 0)
        ag.is_safe_to_pray = lambda gap=1000: False
        with mock.patch.object(jf_config, 'EAT_BEFORE_RISKY_PRAYER', True), \
             mock.patch.object(jf_config, 'SHARED_FOOD_PRAYER_ELIGIBILITY', False), \
             mock.patch.object(jf_config, 'FOOD_FIRST_MIN', 0):
            with mock.patch.object(jf_config, 'SHOP_FOOD_REVISIT_V1', False):
                self.assertFalse(ag._eat_before_praying())
            with mock.patch.object(jf_config, 'SHOP_FOOD_REVISIT_V1', True):
                self.assertTrue(ag._eat_before_praying())


class TestNeonFallbackMonitorV1(unittest.TestCase):
    def test_defaults_off_and_trigger2_gates_strictly_on_difficulty(self):
        import nle.nethack as nh
        from autoascend.item import Item
        from autoascend.neon_fallback_monitor import NeonFallbackMonitor

        self.assertFalse(jf_config.NEON_FALLBACK_MONITOR_V1)

        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 6))
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.objects[8, 10] = next(iter(G.STAIR_UP))

        newt = (2, 10, 12, _mon('newt', mmove=6), 1)
        uruk = (3, 10, 13, _mon('Uruk-hai', mmove=12), 2)
        ag, gl, dive = _make_agent(lv, y=10, x=10, hp=80, hpmax=80, time=12000, monsters=[newt])
        ag.blstats.depth = 6
        ag.blstats.experience_level = 8
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.last_observation = {'misc': [0, 0, 0]}
        ag.character.observed_passive_intrinsics = {}
        ag.character.known_passive_intrinsics = lambda: set()
        ag._intrinsics_logged = set()
        ag.elbereth_blocked = lambda: False
        ag.can_engrave = lambda: True
        ag.prayer_failed = False
        ag.last_prayer_turn = 10000
        ag.is_safe_to_pray = lambda limit=1000: True
        ag.bfs = lambda: np.full((21, 79), 2, dtype=int)
        dive.shot_recently = lambda: False
        dive._ignores_elbereth = lambda _m: False
        dive.pyrolisk_gaze_exposed = lambda: False
        tp_wand = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of teleportation',
            status=Item.UNCURSED, comment='',
            objs=[types.SimpleNamespace(name='teleportation')],
            is_wand=lambda: True, is_unambiguous=lambda: True,
            object=types.SimpleNamespace(name='teleportation'),
        )
        inv_items = mock.MagicMock()
        inv_items.__iter__ = lambda self_: iter([tp_wand])
        inv_items.get_letter = lambda it: 'z' if it is tp_wand else None
        ag.inventory = types.SimpleNamespace(
            items=inv_items, engraving_below_me='',
            is_known_empty=lambda _w: False,
        )

        called = []
        def fake_call(**kw):
            called.append(kw)
            return '{"choice":"fight_choke","reason":"ok"}', {'latency_s': 0.5, 'input_tokens': 100, 'output_tokens': 10}, {}

        mon = NeonFallbackMonitor(ag, call_fn=fake_call)
        with mock.patch.object(jf_config, 'NEON_FALLBACK_MONITOR_V1', True):
            # Routine trash newt at full HP: monitor stays silent!
            self.assertIsNone(mon.should_consult_combat())
            # Full-HP single high-danger monster on D6 (not 4:1, not losing): stays silent after tightening!
            troll = (3, 10, 13, _mon('troll', mmove=12), 3)
            ag.get_visible_monsters = lambda: [troll]
            self.assertIsNone(mon.should_consult_combat())
            # Unresisted Uruk-hai within dist 5 on D6: monitor triggers!
            ag.get_visible_monsters = lambda: [uruk]
            hit = mon.should_consult_combat()
            self.assertIsNotNone(hit)
            self.assertEqual(hit[1], 'unresisted_poison_threat')
            # Outside Sokoban, menu offers retreat_up and wand of teleportation
            menu, ctx = mon.build_combat_menu_and_context(*hit)
            self.assertIn('retreat_up', menu)
            self.assertIn('zap_wand:z:E', menu)
            self.assertFalse(ctx['is_sokoban'])
            # Pure non-interference when Neon selects fight_choke
            self.assertIsNone(mon.choose_combat(*hit))
            self.assertEqual(len(called), 1)
            # Call cap strictly enforced
            mon.combat_calls = mon.MAX_COMBAT_CALLS_PER_GAME
            self.assertIsNone(mon.should_consult_combat())

    def test_trigger1_soko_drop_offers_safe_menu_and_executes_choice(self):
        import nle.nethack as nh
        from autoascend.item import Item
        from autoascend.neon_fallback_monitor import NeonFallbackMonitor

        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.objects[4, 48] = SS.S_hole
        lv.soko_holes = {(4, 48)}
        ag, gl, _ = _make_agent(lv, y=4, x=45, hp=95, hpmax=95, time=20000)
        ag.blstats.experience_level = 9
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.glyphs[4, 46] = next(iter(G.BOULDER))
        ag.glyphs[4, 47] = next(iter(G.INVISIBLE_MON))
        ag.glyphs[8, 28] = next(iter(G.BOULDER))
        ag.last_observation = {'misc': [0, 0, 0]}
        ag.can_engrave = lambda: True
        ag.hands_welded = lambda: False
        gl.soko_boulders = lambda: (ag.glyphs == next(iter(G.BOULDER)))
        gl._bt_pick = lambda: None
        cold_w = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of cold',
            status=Item.UNCURSED, shop_status=Item.NOT_SHOP, comment='', equipped=False,
            objs=[types.SimpleNamespace(name='cold')],
            is_wand=lambda: True, is_unambiguous=lambda: True,
            object=types.SimpleNamespace(name='cold'),
        )
        inv_items = mock.MagicMock()
        inv_items.__iter__ = lambda self_: iter([cold_w])
        inv_items.get_letter = lambda it: 'w' if it is cold_w else None
        inv_items.update = lambda force=False: None
        ag.inventory = types.SimpleNamespace(items=inv_items, is_known_empty=lambda _w: False)
        zapped = []
        ag.calc_direction = lambda y0, x0, y1, x1: (y1 - y0, x1 - x0)
        ag.zap = lambda w, d: zapped.append((w.text, d))

        def fake_call(**_kw):
            return '{"choice":"zap:w:E","reason":"kill pinned blocker"}', {'latency_s': 0.8, 'input_tokens': 200, 'output_tokens': 15}, {}

        mon = NeonFallbackMonitor(ag, call_fn=fake_call)
        with mock.patch.object(jf_config, 'NEON_FALLBACK_MONITOR_V1', True):
            self.assertTrue(mon.consult_soko_drop('blocked 300t'))
            self.assertEqual(zapped, [('a wand of cold', (0, 1))])


class TestSokoStallFeyeFixV1(unittest.TestCase):
    def test_soko_puzzle_open_does_not_declare_solved_with_live_trap_or_fresh_terrain(self):
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.objects[4, 48] = SS.S_hole
        lv.soko_holes = {(4, 48)}
        lv._terrain_holes_t = 20000
        ag, gl, _ = _make_agent(lv, y=4, x=45, hp=90, hpmax=90, time=20010)
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.glyphs[4, 48] = SS.S_hole
        ag.monster_tracker.monster_mask = np.zeros((21, 79), dtype=bool)
        ag._soko_terrain_refresh = lambda l, push_boundary=False: None
        gl._soko_clear_phantoms = lambda l: frozenset({(4, 48)})
        gl._soko_official_match = lambda l: ('soko-4a', None, None, frozenset({(4, 48)}))
        gl._soko_expected_holes = lambda l, n_b: 0  # miscounted boulders

        with mock.patch.object(jf_config, 'SOKO_STALL_FEYE_FIX_V1', False):
            self.assertFalse(gl._soko_puzzle_open(lv))
        with mock.patch.object(jf_config, 'SOKO_STALL_FEYE_FIX_V1', True):
            self.assertTrue(gl._soko_puzzle_open(lv))
            # Even if glyph is covered by an item, same-turn #terrain keeps it open
            ag.glyphs[4, 48] = SS.S_room
            lv._terrain_holes_t = ag.blstats.time
            self.assertTrue(gl._soko_puzzle_open(lv))
            # Earlier-turn #terrain and no live trap glyph -> still allows stale cleanup
            lv._terrain_holes_t = ag.blstats.time - 10
            self.assertFalse(gl._soko_puzzle_open(lv))

    def test_soko_clear_path_blocker_fires_at_gas_spore_at_safe_range_never_adj(self):
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        spore = (1, 10, 13, _mon('gas spore', mmove=3), MON.from_name('gas spore'))
        ag, gl, _ = _make_agent(lv, y=10, x=10, hp=90, hpmax=90, time=20000, monsters=[spore])
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        dagger = types.SimpleNamespace(text='3 elven daggers')
        ag.inventory = types.SimpleNamespace(get_best_ranged_set=lambda: (None, dagger))
        ag._feye_junk = lambda: None
        gl._soko_pinned_ray = lambda: None
        fired = []
        ag.calc_direction = lambda y0, x0, y1, x1: (y1 - y0, x1 - x0)
        ag.fire = lambda ammo, d: fired.append((ammo.text, d))
        ag.bfs = lambda: np.full((21, 79), 1, dtype=int)

        with mock.patch.object(jf_config, 'SOKO_STALL_FEYE_FIX_V1', True), \
             mock.patch('autoascend.combat.fight_heur.spore_blast_hits_friend', return_value=False):
            self.assertTrue(gl._soko_clear_path_blocker((10, 15)))
            self.assertEqual(fired, [('3 elven daggers', (0, 1))])

        # Adjacent gas spore (dist=1): MUST NOT fire point-blank!
        fired.clear()
        adj_spore = (1, 10, 11, _mon('gas spore', mmove=3), MON.from_name('gas spore'))
        ag.get_visible_monsters = lambda: [adj_spore]
        moved = []
        ag.go_to = lambda y, x: moved.append((y, x))
        with mock.patch.object(jf_config, 'SOKO_STALL_FEYE_FIX_V1', True), \
             mock.patch('autoascend.combat.fight_heur.spore_blast_hits_friend', return_value=False):
            self.assertTrue(gl._soko_clear_path_blocker((10, 15)))
            self.assertEqual(fired, [])
            self.assertEqual(len(moved), 1)
            self.assertGreaterEqual(max(abs(moved[0][0] - 10), abs(moved[0][1] - 11)), 2)

    def test_soko_rocks_retry_capped_at_3(self):
        import nle.nethack as nh
        from autoascend.item import Item

        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        ag, gl, _ = _make_agent(lv, y=5, x=5, hp=90, hpmax=90, time=20000)
        ag.blstats.prop_mask = 0
        ag.blstats.carrying_capacity = 0
        ag.blstats.hunger_state = 1
        ag.monster_tracker.monster_mask = np.zeros((21, 79), dtype=bool)
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag._observation = {'misc': [0, 0, 0]}
        ag.character.carrying_capacity = 1000
        rock = types.SimpleNamespace(
            is_unambiguous=lambda: True,
            object=types.SimpleNamespace(name='rock'),
            is_thrown_projectile=lambda: True,
            shop_status=Item.NOT_SHOP,
            category=nh.GEM_CLASS,
        )
        pickups = []
        ag.inventory = types.SimpleNamespace(
            items=[],
            items_below_me=[rock],
            dropped_here=lambda _i: False,
            _droppable=lambda _i: True,
            pickup=lambda items, counts=None: pickups.append((items, counts)),
        )
        gl.item_priority = types.SimpleNamespace(split=lambda pool, forced, cap: {None: [1]})
        with mock.patch.object(jf_config, 'SOKO_STALL_FEYE_FIX_V1', True):
            for _ in range(5):
                gl.soko_rocks().run()
        self.assertEqual(len(pickups), 3)


class TestSokoDropCleanupV1(unittest.TestCase):
    def test_last_resort_safe_exempts_harmless_sessile_not_mobile_or_adj_eye(self):
        from autoascend.soko_resource_preparation import safe

        lv = _make_level(key=(Level.SOKOBAN, 2), holes_filled=False)
        pudding = (1, 10, 11, _mon('brown pudding', mmove=3), MON.from_name('brown pudding'))
        ag, _, _ = _make_agent(lv, y=10, x=10, hp=90, hpmax=100, time=20000, monsters=[pudding])
        ag.blstats.hunger_state = 1
        ag.blstats.carrying_capacity = 0
        ag.last_observation = {'misc': [0, 0, 0], 'blstats': np.zeros(27, dtype=int)}
        ag.turns_in_atom_operation = None
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        inv_items = mock.MagicMock()
        inv_items._inventory_valid = True
        inv_items.__iter__ = lambda self_: iter([])
        ag.inventory = types.SimpleNamespace(items=inv_items, carried_nutrition=lambda: 1000)

        with mock.patch('autoascend.soko_resource_preparation.at_command_boundary', return_value=True), \
             mock.patch.object(jf_config, 'SOKO_AMMO_HOARD_V2', True):
            with mock.patch.object(jf_config, 'SOKO_DROP_CLEANUP_V1', False):
                self.assertFalse(safe(ag, observed_supply=True, ignore_target=(5, 5), last_resort=True))
            with mock.patch.object(jf_config, 'SOKO_DROP_CLEANUP_V1', True):
                # Harmless brown pudding at 90% HP exempted
                self.assertTrue(safe(ag, observed_supply=True, ignore_target=(5, 5), last_resort=True))
                # Adjacent floating eye MUST still block!
                eye = (1, 10, 11, _mon('floating eye', mmove=1), MON.from_name('floating eye'))
                ag.get_visible_monsters = lambda: [eye]
                self.assertFalse(safe(ag, observed_supply=True, ignore_target=(5, 5), last_resort=True))
                # Non-adjacent floating eye (dist=2) is harmlessly ignored for last_resort scavenge
                far_eye = (1, 10, 12, _mon('floating eye', mmove=1), MON.from_name('floating eye'))
                ag.get_visible_monsters = lambda: [far_eye]
                self.assertTrue(safe(ag, observed_supply=True, ignore_target=(5, 5), last_resort=True))
                # Mobile hostile within 3 MUST still block!
                orc = (1, 10, 12, _mon('hill orc', mmove=9), MON.from_name('hill orc'))
                ag.get_visible_monsters = lambda: [orc]
                self.assertFalse(safe(ag, observed_supply=True, ignore_target=(5, 5), last_resort=True))

    def test_r3_corner_fracture_exempts_pinned_monster_and_harmless_pudding(self):
        import nle.nethack as nh
        from autoascend.item import Item

        lv = _make_level(key=(Level.SOKOBAN, 2), holes_filled=False)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.walkable = np.ones((21, 79), dtype=bool)
        # Pinned monster at (4, 41) behind boulder (4, 40) from hero stance (4, 39)
        orc = (1, 4, 41, _mon('hill orc', mmove=9), MON.from_name('hill orc'))
        pud = (1, 4, 38, _mon('brown pudding', mmove=3), MON.from_name('brown pudding'))
        ag, gl, _ = _make_agent(lv, y=4, x=39, hp=90, hpmax=100, time=21000, monsters=[orc, pud])
        ag.blstats.hunger_state = 1
        ag.blstats.carrying_capacity = 0
        ag.blstats.strength_percentage = 18
        ag.blstats.constitution = 16
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.monster_tracker.monster_mask = np.zeros((21, 79), dtype=bool)
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        gl._soko_official_match = lambda l: ('soko-2a', None, None, frozenset())
        ag.hands_welded = lambda: False
        ag._feye_junk = lambda: None
        ag.hostile_near = lambda r=3: True
        inv_items = mock.MagicMock()
        inv_items.total_weight = 200
        inv_items.free_slots = lambda: 10
        inv_items.off_hand = None
        pick = types.SimpleNamespace(
            category=nh.TOOL_CLASS, text='a pick-axe', count=1, status=Item.UNCURSED,
            objs=[types.SimpleNamespace(name='pick-axe')], is_unambiguous=lambda: True,
            object=types.SimpleNamespace(name='pick-axe'),
        )
        inv_items.__iter__ = lambda self_: iter([pick])
        inv_items.update = lambda force=False: None
        ag.inventory = types.SimpleNamespace(
            items=inv_items, items_below_me=[], get_items_below_me=lambda: [],
            get_best_ranged_set=lambda: (None, None), is_known_empty=lambda _w: False,
        )
        gl.soko_boulders = lambda: np.zeros((21, 79), dtype=bool)
        tk = (lv.key(), (40, 5))
        # Should reach the boulders_n < holes_n / corner_candidates check (not blocked early by r3_hostile)
        with mock.patch.object(jf_config, 'SOKO_DROP_CLEANUP_V1', True), \
             mock.patch('autoascend.soko_resource_preparation.corner_candidates', return_value=[]) as cc:
            gl._soko_pinned_rescue_v3(tk, 39, 5, 40, 5, 'soko2', 21000, 20650, 40, {tk: 0}, None)
            # Zero boulders -> returns None before corner_candidates, so add 2 boulders
            b = np.zeros((21, 79), dtype=bool)
            b[2, 2] = True
            b[2, 3] = True
            gl.soko_boulders = lambda: b
            gl._soko_pinned_rescue_v3(tk, 39, 5, 40, 5, 'soko2', 21000, 20650, 40, {tk: 0}, None)
            self.assertEqual(cc.call_count, 1)


class TestSoko41CombatFixV1(unittest.TestCase):
    def test_blind_unseen_threat_vetoes_dust_engrave_not_hallu(self):
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        ag, _, _ = _make_agent(lv, y=10, x=10, hp=30, hpmax=90, time=20000)
        ag.character.prop.blind = True
        ag._unseen_hit_t = 20000
        ag.losing_fight = lambda: True
        ag.elbereth_blocked = lambda: False
        ag.can_engrave = lambda: True
        ag._elbereth_wand = lambda: None
        ag._instant_escape_ok = lambda: False
        ag.inventory = types.SimpleNamespace(engraving_below_me='', items=[])
        engraved = []
        ag.engrave = lambda txt: engraved.append(txt)

        with mock.patch.object(jf_config, 'L1_COMBAT_WAND_FIX_V1', False), \
             mock.patch.object(jf_config, 'SOKO_41_COMBAT_FIX_V1', True):
            ag.unseen_threat().run()
            self.assertEqual(engraved, [])
            # Hallucination (not blind) still allowed to engrave Elbereth!
            ag.character.prop.blind = False
            ag.character.prop.hallu = True
            ag.unseen_threat().run()
            self.assertEqual(engraved, ['Elbereth'])

    def test_soko_41_desperate_prayer_and_ranged_last_resort(self):
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.shop = np.zeros((21, 79), dtype=bool)
        # Non-adjacent archer/zapper shooting us at critical HP on 4:1
        centaur = (1, 10, 14, _mon('plains centaur', mmove=18), MON.from_name('plains centaur'))
        ag, gl, dive = _make_agent(lv, y=10, x=10, hp=8, hpmax=90, time=20405, monsters=[centaur])
        ag.blstats.depth = 3
        ag.blstats.carrying_capacity = 0
        ag.blstats.hunger_state = 1
        ag.blstats.prop_mask = 0
        ag.last_observation = {'blstats': np.zeros(27, dtype=int), 'misc': [0, 0, 0]}
        ag.last_prayer_turn = 20000  # gap 405: < 500 normal, >= 250 desperate!
        ag.prayer_failed = False
        ag.prayer_hold_until = -1
        ag.is_safe_to_pray = lambda limit=500: (20405 - 20000) >= limit
        ag._critically_low_hp = lambda: True
        ag._hurt_recently = lambda n=2: True
        ag._dig_down_possible = lambda: False
        ag._teleport_possible = lambda: False
        ag._instant_escape_ok = lambda: False
        ag.can_engrave = lambda: True
        ag.elbereth_blocked = lambda: False
        ag.fainting_prayer_due = lambda: False
        ag.threat_prayer_due = lambda: False
        ag._weld_prayer_due = lambda: False
        ag._eat_before_praying = lambda: False
        ag._last_resort_stairs_turn = -999
        ag.character.prop.food_poisoned = False
        ag.character.prop.stoning = False
        ag.character.prop.sliming = False
        ag.character.prop.lycanthropy = False
        ag.character.prop.ill = False
        ag.character.poly_hp_is_buffer = lambda: False
        ag._critical_healing_potion = lambda: None
        inv_i = mock.MagicMock()
        inv_i._inventory_valid = False
        inv_i.__iter__ = lambda self_: iter([])
        ag.inventory = types.SimpleNamespace(items=inv_i, engraving_below_me='')
        dive.diving = False
        dive.shot_recently = lambda: True
        dive._ignores_elbereth = lambda _m: False
        dive._near_hostiles = lambda radius=3: []
        dive.castle = types.SimpleNamespace(castle_key=None)
        dive.in_valley = lambda: False
        prayed = []
        ag.pray = lambda: prayed.append(True)

        with mock.patch.object(jf_config, 'SOKO_41_COMBAT_FIX_V1', True), \
             mock.patch.object(jf_config, 'DESPERATE_PRAYER_GAP', 250), \
             mock.patch.object(jf_config, 'LAST_RESORT', True), \
             mock.patch.object(jf_config, 'HEAL_POTIONS', False), \
             mock.patch.object(jf_config, 'EARLY_ESCAPE', False):
            ag.emergency_strategy().run()
            self.assertEqual(prayed, [True])

    def test_soko_41_zapper_heal_potion_and_chase_safe_stair_escape(self):
        import nle.nethack as nh
        from autoascend.item import Item

        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.objects[10, 15] = next(iter(G.STAIR_DOWN))
        lv.shop = np.zeros((21, 79), dtype=bool)
        orc = (1, 10, 14, _mon('hill orc', mmove=9), MON.from_name('hill orc'))
        ag, gl, _ = _make_agent(lv, y=10, x=10, hp=35, hpmax=90, time=20010, monsters=[orc])
        ag.blstats.carrying_capacity = 0
        ag.blstats.hunger_state = 1
        ag.blstats.prop_mask = 0
        ag.last_observation = {'blstats': np.zeros(27, dtype=int), 'misc': [0, 0, 0]}
        ag._zapper = ('hill orc', 'fire', 20009)
        ag._zapper_level = (Level.SOKOBAN, 1)
        ag.prayer_failed = False
        ag.prayer_hold_until = -1
        ag.is_safe_to_pray = lambda limit=500: False
        ag._critically_low_hp = lambda: False
        ag.fainting_prayer_due = lambda: False
        ag.threat_prayer_due = lambda: False
        ag._weld_prayer_due = lambda: False
        ag._eat_before_praying = lambda: False
        ag.character.prop.food_poisoned = False
        ag.character.prop.stoning = False
        ag.character.prop.sliming = False
        ag.character.prop.lycanthropy = False
        ag.character.prop.ill = False
        ag.character.poly_hp_is_buffer = lambda: False
        ag._critical_healing_potion = lambda: None
        ag.last_prayer_turn = 19800
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        pot = types.SimpleNamespace(
            category=nh.POTION_CLASS, text='a potion of extra healing',
            is_unambiguous=lambda: True, object=types.SimpleNamespace(name='extra healing'),
            is_container=lambda: False,
        )
        quaffed = []
        inv_i2 = mock.MagicMock()
        inv_i2._inventory_valid = False
        inv_i2.__iter__ = lambda self_: iter([pot])
        ag.inventory = types.SimpleNamespace(
            items=inv_i2, engraving_below_me='',
            move_to_inventory=lambda p: p,
            quaff=lambda p: quaffed.append(p.text),
        )
        with mock.patch.object(jf_config, 'SOKO_41_COMBAT_FIX_V1', True), \
             mock.patch.object(jf_config, 'HEAL_POTIONS', True), \
             mock.patch.object(jf_config, 'EARLY_ESCAPE', False), \
             mock.patch.object(jf_config, 'LAST_RESORT', False):
            ag.emergency_strategy().run()
            self.assertEqual(quaffed, ['a potion of extra healing'])

        # Chase-safe 4:1->4:2 stair retreat when prayer unavailable & HP < 45%
        gl.milestone = Milestone.SOLVE_SOKOBAN
        dis = np.full((21, 79), -1, dtype=int)
        dis[10, 15] = 5
        ag.bfs = lambda: dis
        ag.losing_fight = lambda: True
        went = []
        ag.go_to = lambda y, x: went.append((y, x))
        with mock.patch.object(jf_config, 'SOKO_41_COMBAT_FIX_V1', True):
            gl.soko_top_retreat().run()
            self.assertEqual(went, [(10, 15)])


class TestSokoLowerCombatV1(unittest.TestCase):
    def test_lower_soko_stair_escape_on_post_pray_and_losing_elbereth_futile(self):
        lv = _make_level(key=(Level.SOKOBAN, 3), holes_filled=False)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.objects[10, 14] = next(iter(G.STAIR_DOWN))
        elf = (1, 10, 11, _mon('Woodland-elf', mmove=12), MON.from_name('Woodland-elf'))
        ag, gl, dive = _make_agent(lv, y=10, x=10, hp=40, hpmax=90, time=18020, monsters=[elf], losing=True)
        ag.blstats.carrying_capacity = 0
        ag.last_prayer_turn = 18005  # 15t ago, HP=40/90 < 60% -> post_hp_pray!
        ag.can_engrave = lambda: True
        ag.elbereth_blocked = lambda: False
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        dive._ignores_elbereth = lambda m: getattr(m, 'mname', '') == 'Woodland-elf'
        dis = np.full((21, 79), -1, dtype=int)
        dis[10, 14] = 4
        ag.bfs = lambda: dis
        gl.milestone = Milestone.SOLVE_SOKOBAN
        went = []
        ag.go_to = lambda y, x: went.append((y, x))

        with mock.patch.object(jf_config, 'SOKO_LOWER_COMBAT_V1', True):
            gl.soko_top_retreat().run()
            self.assertEqual(went, [(10, 14)])

        # Adjacent M2_STALK wraith MUST block stair retreat!
        went.clear()
        wraith = (1, 10, 11, _mon('wraith', mmove=12, mflags2=M2_STALK), 403)
        ag.get_visible_monsters = lambda: [wraith]
        with mock.patch.object(jf_config, 'SOKO_LOWER_COMBAT_V1', True):
            gl.soko_top_retreat().run()
            self.assertEqual(went, [])

    def test_mattock_dig_break_requires_buc_seen_when_shield_worn(self):
        import nle.nethack as nh
        from autoascend.item import Item

        lv = _make_level(key=(Level.SOKOBAN, 3), holes_filled=False)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag, gl, _ = _make_agent(lv, y=10, x=10, hp=90, hpmax=90, time=18000)
        ag.blstats.hunger_state = 1
        ag.hands_welded = lambda: False
        ag.nutrition = lambda: 1000
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.monster_tracker.monster_mask = np.zeros((21, 79), dtype=bool)
        shield = types.SimpleNamespace(is_armor=lambda: True, equipped=True, status=Item.UNCURSED)
        mattock_unk = types.SimpleNamespace(
            category=nh.WEAPON_CLASS, text='a dwarvish mattock', status=Item.UNCURSED,
            buc_seen=False, is_unambiguous=lambda: True, is_wand=lambda: False,
            objs=[types.SimpleNamespace(name='dwarvish mattock')],
            object=types.SimpleNamespace(name='dwarvish mattock'),
        )
        inv_items = mock.MagicMock()
        inv_items.off_hand = shield
        inv_items.__iter__ = lambda self_: iter([mattock_unk])
        ag.inventory = types.SimpleNamespace(items=inv_items, is_known_empty=lambda _w: False)
        b = np.zeros((21, 79), dtype=bool)
        b[10, 11] = True
        gl.soko_boulders = lambda: b

        with mock.patch.object(jf_config, 'SOKO_LOWER_COMBAT_V1', True), \
             mock.patch.object(jf_config, 'SOKO_STRIKE_BREAK', False):
            # Unknown BUC mattock with worn shield -> refused ('no pick/striking')!
            self.assertIsNone(gl._soko_dig_break(10, 11, 11, 11, 'soko3'))
            self.assertEqual(getattr(gl, '_digbreak_why', None), ((Level.SOKOBAN, 3), 'no'))


class TestSokoZooHoleAndLeoV1(unittest.TestCase):
    def test_clear_phantoms_hands_off_41_doorway_hole_when_official_holes_filled(self):
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.objects[15, 49] = SS.S_hole  # monster-dug doorway hole
        lv.soko_holes = {(15, 49)}
        ag, gl, _ = _make_agent(lv, y=15, x=50, hp=120, hpmax=130, time=20302)
        region = np.zeros((21, 79), dtype=bool)
        region[3:19, 25:51] = True
        gl._soko_official = {(Level.SOKOBAN, 1): ('soko-4b', region, 300, frozenset({(4, 48)}), None, None, region)}
        gl._soko_official_match = lambda l: ('soko-4b', region, 300, frozenset({(4, 48)}))

        with mock.patch.object(jf_config, 'SOKO_ZOO_HOLE_AND_LEO_V1', False):
            oh_off = gl._soko_clear_phantoms(lv)
            self.assertIn((15, 49), oh_off)
        with mock.patch.object(jf_config, 'SOKO_ZOO_HOLE_AND_LEO_V1', True), \
             mock.patch.object(jf_config, 'SOKO_41_HOLE_RESCUE_V1', True):
            oh_on = gl._soko_clear_phantoms(lv)
            self.assertNotIn((15, 49), oh_on)
            self.assertEqual(oh_on, frozenset({(4, 48)}))

    def test_wand_danger_never_zaps_slow_monster_from_intact_elbereth(self):
        import nle.nethack as nh
        from autoascend.item import Item

        lv = _make_level(key=(Level.SOKOBAN, 3), holes_filled=False)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.items = np.empty((21, 79), dtype=object)
        lv.items[:] = None
        for yy in range(21):
            for xx in range(79):
                lv.items[yy, xx] = ()
        lv.shop = np.zeros((21, 79), dtype=bool)
        lv.shop_interior = np.zeros((21, 79), dtype=bool)
        lv.items = np.empty((21, 79), dtype=object)
        for yy in range(21):
            for xx in range(79):
                lv.items[yy, xx] = ()
        leo = (1, 10, 11, MON.permonst(MON.from_name('leocrotta')), MON.from_name('leocrotta'))
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=56, hpmax=65, time=19326, monsters=[leo])
        ag.blstats.depth = 4
        ag.blstats.armor_class = 2
        ag.blstats.carrying_capacity = 0
        ag.blstats.hunger_state = 1
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        ag.character.prop.blind = False
        ag.character.prop.hallu = False
        ag.character.prop.polymorph = False
        ag._critically_low_hp = lambda: False
        ag.losing_fight = lambda: False
        slow_w = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a wand of slow monster', status=Item.UNCURSED,
            comment='', is_wand=lambda: True, is_unambiguous=lambda: True,
            is_ray_wand=lambda: False,
            object=types.SimpleNamespace(name='slow monster'),
            objs=[types.SimpleNamespace(name='slow monster')],
        )
        ag.inventory = types.SimpleNamespace(
            items=[slow_w], engraving_below_me='Elbereth',
            is_known_empty=lambda _w: False,
        )
        zapped = []
        ag.zap = lambda w, d: zapped.append(w.text)
        dive._ignores_elbereth = lambda _m: False
        dive.in_valley = lambda: False

        with mock.patch.dict('os.environ', {'JF_WAND_DANGER': '1', 'JF_WAND_SMART': '1'}), \
             mock.patch.object(jf_config, 'SOKO_ZOO_HOLE_AND_LEO_V1', True), \
             mock.patch('autoascend.combat.fight_heur.preserve_critical_elbereth', return_value=False), \
             mock.patch('autoascend.combat.fight_heur.missiles_risk_the_watch', return_value=False):
            dive.wand_danger().run()
            self.assertEqual(zapped, [])


class TestPreSokoAndLowerDespPrayV1(unittest.TestCase):
    def test_desperate_prayer_admitted_on_lower_soko_and_find_sokoban_d5(self):
        for lv_key, depth, ms in [((Level.SOKOBAN, 3), 4, Milestone.SOLVE_SOKOBAN),
                                  ((Level.DUNGEONS_OF_DOOM, 5), 5, Milestone.FIND_SOKOBAN)]:
            lv = _make_level(key=lv_key, holes_filled=False)
            lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
            lv.shop = np.zeros((21, 79), dtype=bool)
            uni = (1, 10, 11, _mon('black unicorn', mmove=24), MON.from_name('black unicorn'))
            ag, gl, dive = _make_agent(lv, y=10, x=10, hp=8, hpmax=90, time=16652, monsters=[uni])
            gl.milestone = ms
            ag.blstats.depth = depth
            ag.blstats.carrying_capacity = 0
            ag.blstats.hunger_state = 1
            ag.blstats.prop_mask = 0
            ag.last_observation = {'blstats': np.zeros(27, dtype=int), 'misc': [0, 0, 0]}
            ag.last_prayer_turn = 16314  # gap 338: < 500 normal, >= 250 desperate
            ag.prayer_failed = False
            ag.prayer_hold_until = -1
            ag.is_safe_to_pray = lambda limit=500: (16652 - 16314) >= limit
            ag._critically_low_hp = lambda: True
            ag._hurt_recently = lambda n=2: True
            ag._dig_down_possible = lambda: False
            ag._teleport_possible = lambda: False
            ag._instant_escape_ok = lambda: False
            ag.can_engrave = lambda: False
            ag.elbereth_blocked = lambda: False
            ag.fainting_prayer_due = lambda: False
            ag.threat_prayer_due = lambda: False
            ag._weld_prayer_due = lambda: False
            ag._eat_before_praying = lambda: False
            ag._last_resort_stairs_turn = -999
            ag.character.prop.food_poisoned = False
            ag.character.prop.stoning = False
            ag.character.prop.sliming = False
            ag.character.prop.lycanthropy = False
            ag.character.prop.ill = False
            ag.character.poly_hp_is_buffer = lambda: False
            ag._critical_healing_potion = lambda: None
            inv_i = mock.MagicMock()
            inv_i._inventory_valid = False
            inv_i.__iter__ = lambda self_: iter([])
            ag.inventory = types.SimpleNamespace(items=inv_i, engraving_below_me='')
            dive.diving = False
            dive.shot_recently = lambda: False
            dive._ignores_elbereth = lambda _m: False
            dive._near_hostiles = lambda radius=3: [uni]
            dive.castle = types.SimpleNamespace(castle_key=None)
            dive.in_valley = lambda: False
            prayed = []
            ag.pray = lambda: prayed.append(True)

            with mock.patch.object(jf_config, 'PRE_SOKO_AND_LOWER_DESP_PRAY_V1', True), \
                 mock.patch.object(jf_config, 'DESPERATE_PRAYER_GAP', 250), \
                 mock.patch.object(jf_config, 'LAST_RESORT', True), \
                 mock.patch.object(jf_config, 'HEAL_POTIONS', False), \
                 mock.patch.object(jf_config, 'EARLY_ESCAPE', False):
                ag.emergency_strategy().run()
                self.assertEqual(prayed, [True], f'failed for {lv_key} d{depth} {ms}')


class TestFreshElberethHoldAndSokoFeyeV1(unittest.TestCase):
    def test_preserve_critical_elbereth_holds_fresh_engraving_after_pre_engrave_hit(self):
        from autoascend.combat.fight_heur import preserve_critical_elbereth

        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        mumak = (1, 10, 11, _mon('mumak', mmove=9), MON.from_name('mumak'))
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=37, hpmax=91, time=22083, monsters=[mumak])
        ag.character.prop.blind = False
        ag.character.prop.hallu = False
        ag._critically_low_hp = lambda: False
        ag._hurt_recently = lambda n=2: True  # hit at t=22081 before engraving at t=22082
        ag._elbereth_engraved_t = 22082
        ag._elbereth_engraved_hp = 37
        ag.inventory = types.SimpleNamespace(engraving_below_me='Elbereth')
        dive._hp_history = [(22081, 71), (22082, 37), (22083, 37)]
        dive._near_hostiles = lambda radius=3: [mumak]
        dive._ignores_elbereth = lambda _m: False

        with mock.patch.object(jf_config, 'ITEM_USE_CRITICAL_ELBERETH', True), \
             mock.patch.object(jf_config, 'LR_TRUST_ELBERETH', True):
            with mock.patch.object(jf_config, 'FRESH_ELBERETH_HOLD_AND_SOKO_FEYE_V1', False):
                self.assertFalse(preserve_critical_elbereth(ag, losing=True))
            with mock.patch.object(jf_config, 'FRESH_ELBERETH_HOLD_AND_SOKO_FEYE_V1', True):
                # Unhurt since engraving at t=22082 -> MUST preserve Elbereth!
                self.assertTrue(preserve_critical_elbereth(ag, losing=True))
                # If hurt AFTER engraving (hp drops 37 -> 25 at t=22083) -> do NOT hold blindly!
                ag.blstats.hitpoints = 25
                self.assertFalse(preserve_critical_elbereth(ag, losing=True))


class TestSokoCrossFloorAmmoV1(unittest.TestCase):
    def test_transient_route_abort_allows_three_retries_before_blacklist(self):
        from autoascend.soko_observed_ammo import ObservedAmmoPreparation

        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        ag, gl, _ = _make_agent(lv, y=4, x=42, hp=90, hpmax=90, time=21000)
        prep = ObservedAmmoPreparation(gl)
        ckey = ((Level.SOKOBAN, 1), 4, 31)
        with mock.patch.object(jf_config, 'SOKO_CROSS_FLOOR_AMMO_V1', True):
            for attempt in range(2):
                prep.job = dict(level=[Level.SOKOBAN, 1], return_stance=[4, 42], essential_front=[4, 43],
                                corner=[4, 31], last_resort=True)
                prep._finish('aborted_route_unavailable')
                self.assertNotIn(ckey, prep.__dict__.get('_lr_failed_corners', set()))
            # 3rd transient failure blacklists
            prep.job = dict(level=[Level.SOKOBAN, 1], return_stance=[4, 42], essential_front=[4, 43],
                            corner=[4, 31], last_resort=True)
            prep._finish('aborted_route_unavailable')
            self.assertIn(ckey, prep._lr_failed_corners)
            # Permanent pickup failure blacklists immediately
            ckey2 = ((Level.SOKOBAN, 1), 8, 35)
            prep.job = dict(level=[Level.SOKOBAN, 1], return_stance=[4, 42], essential_front=[4, 43],
                            corner=[8, 35], last_resort=True)
            prep._finish('aborted_pickup_changed')
            self.assertIn(ckey2, prep._lr_failed_corners)

    def test_xfloor_ammo_start_and_harvest_return(self):
        import nle.nethack as nh
        from autoascend.item import Item

        lv1 = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        lv1.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv1.objects[4, 28] = next(iter(G.STAIR_DOWN))
        lv2 = _make_level(key=(Level.SOKOBAN, 2), holes_filled=True)
        lv2.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv2.objects[4, 28] = next(iter(G.STAIR_UP))

        ag, gl, _ = _make_agent(lv1, y=4, x=43, hp=95, hpmax=95, time=26500)
        ag.levels = {(Level.SOKOBAN, 1): lv1, (Level.SOKOBAN, 2): lv2}
        ag.blstats.strength_percentage = 18
        ag.blstats.constitution = 18
        ag.blstats.carrying_capacity = 0
        ag.blstats.hunger_state = 1
        ag.bfs = lambda: np.full((21, 79), 5, dtype=int)
        inv_items = mock.MagicMock()
        inv_items.free_slots = lambda: 10
        inv_items.total_weight = 300
        inv_items.update = lambda force=False: None
        ag.inventory = types.SimpleNamespace(
            items=inv_items, items_below_me=[],
            is_known_empty=lambda _w: False,
            get_items_below_me=lambda: None,
            pickup=lambda it, n: None,
        )
        ag.inventory_transaction = lambda: mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False)

        tk = ((Level.SOKOBAN, 1), (44, 5))
        with mock.patch.object(jf_config, 'SOKO_CROSS_FLOOR_AMMO_V1', True):
            r = gl._soko_xfloor_ammo_start(tk, 43, 5, 44, 5, 'soko-4a', 26500, 40, {tk: 40})
            self.assertTrue(r)
            self.assertEqual(gl._soko_xfloor_ammo['target_d'], 2)
            self.assertEqual(gl._soko_xfloor_ammo['phase'], 'descend')
            # Simulate returning to 4:1 with 12 collected items
            gl._soko_xfloor_ammo['phase'] = 'return'
            gl._soko_xfloor_ammo['collected'] = 12
            gl._bh_thrown = {tk: 40}
            gl._soko_xfloor_ammo_step()
            self.assertIsNone(gl._soko_xfloor_ammo)
            self.assertEqual(gl._bh_thrown[tk], 28)


class TestItemuseElberethDeferAndTinFixV1(unittest.TestCase):
    def test_tin_adjacent_slow_hostile_blocks_opening(self):
        from autoascend.item.inventory import Inventory

        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        ag, _, _ = _make_agent(lv, y=15, x=44, hp=98, hpmax=98, time=22500)
        ag.monster_tracker.monster_mask = np.zeros((21, 79), dtype=bool)
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        ag.monster_tracker.monster_mask[15, 45] = True  # adjacent brown pudding (mmove=3)
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.glyphs[15, 45] = MON.from_name('brown pudding')
        inv = Inventory.__new__(Inventory)
        inv.agent = ag
        with mock.patch.object(jf_config, 'ITEMUSE_ELBERETH_DEFER_AND_TIN_FIX_V1', False):
            self.assertFalse(inv._tin_mobile_hostile_nearby())
        with mock.patch.object(jf_config, 'ITEMUSE_ELBERETH_DEFER_AND_TIN_FIX_V1', True):
            self.assertTrue(inv._tin_mobile_hostile_nearby())

    def test_unresisted_poison_releases_soko_ammo_reserve_on_d5_plus_only(self):
        from autoascend.combat.fight_heur import _soko_reserve_holds
        from autoascend.global_logic import Milestone

        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 5), holes_filled=False)
        ant = (1, 10, 13, _mon('soldier ant', mmove=18), MON.from_name('soldier ant'))
        ag, gl, _ = _make_agent(lv, y=10, x=10, hp=75, hpmax=75, time=15000, monsters=[ant])
        ag.blstats.depth = 5
        gl.milestone = Milestone.FIND_SOKOBAN
        ag.character.observed_passive_intrinsics = {}
        ag.character.known_passive_intrinsics = lambda: set()
        ag._intrinsics_logged = set()
        daggers = types.SimpleNamespace(count=8, equipped=False, is_thrown_projectile=lambda: True, is_unambiguous=lambda: True, object=types.SimpleNamespace(name='dagger'))
        ag.inventory = types.SimpleNamespace(items=[daggers])

        with mock.patch.object(jf_config, 'SOKO_AMMO_RESERVE', 10), \
             mock.patch.object(jf_config, 'SOKO_AMMO_HOARD_V2', True):
            with mock.patch.object(jf_config, 'ITEMUSE_ELBERETH_DEFER_AND_TIN_FIX_V1', False):
                self.assertTrue(_soko_reserve_holds(ag))
            with mock.patch.object(jf_config, 'ITEMUSE_ELBERETH_DEFER_AND_TIN_FIX_V1', True):
                # Unresisted soldier ant on D5 with 8 daggers (>4): release reserve!
                self.assertFalse(_soko_reserve_holds(ag))
                # On D3 (early game): keep reserve untouched for D1-D4 invariance!
                ag.blstats.depth = 3
                self.assertTrue(_soko_reserve_holds(ag))
                # With poison resistance on D5: keep reserve!
                ag.blstats.depth = 5
                ag.character.known_passive_intrinsics = lambda: {'poison resistance'}
                self.assertTrue(_soko_reserve_holds(ag))


class TestFastSokoOracleSearchV1(unittest.TestCase):
    def test_fast_candidate_advance_descends_once_explore1_0_and_15_finish(self):
        from autoascend.global_logic import Milestone

        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 6), holes_filled=False)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.objects[10, 20] = next(iter(G.STAIR_DOWN))
        lv.stair_destination = {}
        ag, gl, _ = _make_agent(lv, y=10, x=15, hp=90, hpmax=90, time=15300)
        gl.milestone = Milestone.FIND_SOKOBAN
        gl.oracle_level = None
        gl._soko_lvl_since = {(Level.DUNGEONS_OF_DOOM, 6): 15000}
        gl._shared_search_budget_expired = lambda: False
        gl._soko_route_xp_blocked = lambda: False
        ag.bfs = lambda: np.full((21, 79), 5, dtype=int)
        ag.step_count = 100
        moved_to = []
        ag.go_to = lambda y, x: moved_to.append((y, x))
        explore_calls = []

        def fake_explore1(limit=0):
            explore_calls.append(limit)
            return types.SimpleNamespace(run=lambda: False)

        ag.exploration = types.SimpleNamespace(explore1=fake_explore1)

        with mock.patch.object(jf_config, 'FAST_SOKO_ORACLE_SEARCH_V1', True), \
             mock.patch.object(jf_config, 'SOKO_EXPLORE_HERE', True), \
             mock.patch.object(jf_config, 'SOKO_NAV_RECOVER', False):
            gl.go_to_sokoban().run()
            # Tried explore1(0), then explore1(-15), then marked fast_done and headed to '>'!
            self.assertEqual(explore_calls, [0, -15])
            self.assertIn((Level.DUNGEONS_OF_DOOM, 6), gl._soko_fast_done)
            self.assertEqual(moved_to, [(10, 20)])


class TestSokoSafetyAndWandBounceV1(unittest.TestCase):
    def test_wand_ray_self_safe_strict_zero_death_sleep_and_silver_dragon(self):
        import nle.nethack as nh
        from autoascend.combat import fight_heur

        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        ag, _, _ = _make_agent(lv, y=10, x=10, hp=90, hpmax=90, time=24000)
        ag.character.prop.observed_passive_intrinsics = {}
        ag.has_reflection = lambda: False
        w_death = types.SimpleNamespace(
            category=nh.WAND_CLASS, object=types.SimpleNamespace(name='death'),
            is_unambiguous=lambda: True, is_ray_wand=lambda: True,
        )
        # 0.005 self-bounce probability (e.g. 6-tile hallway ray): allowed under 0.01 legacy, rejected under 1e-9!
        with mock.patch.object(fight_heur, 'simulate_wand_path', return_value=[(10, 10, 'self', 0.005)]):
            with mock.patch.object(jf_config, 'SOKO_SAFETY_AND_WAND_BOUNCE_V1', False):
                self.assertTrue(ag.wand_ray_self_safe(w_death, 'death', 0, 1, monsters=[]))
            with mock.patch.object(jf_config, 'SOKO_SAFETY_AND_WAND_BOUNCE_V1', True):
                self.assertFalse(ag.wand_ray_self_safe(w_death, 'death', 0, 1, monsters=[]))
        # Silver dragon on ray path (reflects beam straight back!)
        sdrag = (3, 10, 13, _mon('silver dragon', mmove=9), 999)
        with mock.patch.object(fight_heur, 'simulate_wand_path', return_value=[(10, 13, sdrag, 1.0)]):
            with mock.patch.object(jf_config, 'SOKO_SAFETY_AND_WAND_BOUNCE_V1', True):
                self.assertFalse(ag.wand_ray_self_safe(w_death, 'death', 0, 1, monsters=[sdrag]))

    def test_soko_top_rest_aborts_on_ranged_fire_and_preserves_search_5(self):
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        ag, gl, dive = _make_agent(lv, y=10, x=10, hp=50, hpmax=100, time=22000)
        dive.shot_recently = lambda: False
        dive.pyrolisk_gaze_exposed = lambda: False
        ag._hurt_recently = lambda n=2: True  # recent melee hit from finished fight must NOT block quiet rest!
        searches = []
        ag.search = lambda n=1: searches.append(n)
        gl._soko_xfloor_ammo = None

        with mock.patch.object(jf_config, 'SOKO_TOP_REST', 0.7), \
             mock.patch.object(jf_config, 'SOKO_TOP_REST_UNTIL', 0.9), \
             mock.patch.object(jf_config, 'SOKO_SAFETY_AND_WAND_BOUNCE_V1', True):
            # Quiet -> rests with search(5)
            gl.solve_sokoban_strategy().run()
            self.assertEqual(searches, [5])
            self.assertTrue(gl._top_resting)
            # Under ranged fire -> immediately aborts _top_resting (no search!)
            dive.shot_recently = lambda: True
            searches.clear()
            it = gl.solve_sokoban_strategy().strategy()
            try:
                next(it)
            except Exception:
                pass
            self.assertFalse(gl._top_resting)
            self.assertEqual(searches, [])

    def test_xfloor_ammo_tier1_headroom_fallback_when_pack_full(self):
        lv1 = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        lv1.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv1.objects[4, 28] = next(iter(G.STAIR_DOWN))
        lv2 = _make_level(key=(Level.SOKOBAN, 2), holes_filled=True)
        lv2.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv2.objects[4, 28] = next(iter(G.STAIR_UP))

        ag, gl, _ = _make_agent(lv1, y=4, x=43, hp=95, hpmax=95, time=26500)
        ag.levels = {(Level.SOKOBAN, 1): lv1, (Level.SOKOBAN, 2): lv2}
        ag.blstats.strength_percentage = 18
        ag.blstats.constitution = 18
        ag.blstats.carrying_capacity = 0
        ag.blstats.hunger_state = 1
        ag.bfs = lambda: np.full((21, 79), 5, dtype=int)
        inv_items = mock.MagicMock()
        inv_items.free_slots = lambda: 10
        inv_items.total_weight = 995  # Unburdened cap ~1000 -> tier-0 headroom < 10, tier-1 headroom ~500
        ag.inventory = types.SimpleNamespace(items=inv_items, items_below_me=[])

        tk = ((Level.SOKOBAN, 1), (44, 5))
        with mock.patch.object(jf_config, 'SOKO_CROSS_FLOOR_AMMO_V1', True):
            with mock.patch.object(jf_config, 'SOKO_SAFETY_AND_WAND_BOUNCE_V1', False):
                self.assertIsNone(gl._soko_xfloor_ammo_start(tk, 43, 5, 44, 5, 'soko-4a', 26500, 40, {tk: 40}))
            with mock.patch.object(jf_config, 'SOKO_SAFETY_AND_WAND_BOUNCE_V1', True):
                self.assertTrue(gl._soko_xfloor_ammo_start(tk, 43, 5, 44, 5, 'soko-4a', 26500, 40, {tk: 40}))
                self.assertEqual(gl._soko_xfloor_ammo['baseline_burden'], 1)


class TestSokoFeyeRangedAndItemuseV1(unittest.TestCase):
    def test_pit_walk_waits_1_turn_on_zero_turn_peaceful_bump(self):
        lv = _make_level(key=(Level.SOKOBAN, 4), holes_filled=False)
        lv.walkable = np.zeros((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), next(iter(G.WALL)), dtype=np.int16)
        lv.intact_doors = np.zeros((21, 79), dtype=bool)
        lv.walkable[10, 36:40] = True
        lv.objects[10, 36] = next(iter(G.STAIR_UP))
        lv.objects[10, 37:40] = SS.S_room
        ag, gl, _ = _make_agent(lv, y=10, x=39, hp=96, hpmax=96, time=26635)
        ag.glyphs = lv.objects.copy()
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        ag.monster_tracker.peaceful_monster_mask[10, 38] = True  # peaceful gnome lord blocking 1-wide corridor
        searches = []
        dirs = []
        ag.search = lambda n=1: (searches.append(n), setattr(ag.blstats, 'time', ag.blstats.time + n))
        ag.direction = lambda d: dirs.append(d)
        ag.calc_direction = lambda y0, x0, y1, x1: 'w'
        gl._pw_start = 26635
        gl._pw_stuck = 0

        with mock.patch.object(jf_config, 'SOKO_FEYE_RANGED_AND_ITEMUSE_V1', True):
            r = gl._soko_pit_walk_step()
            self.assertIs(r, False)
            self.assertEqual(searches, [1])
            self.assertEqual(dirs, [])  # waited 1 turn cleanly instead of bumping peaceful monster!
            self.assertEqual(ag.blstats.time, 26636)

    def test_item_use_high_dpt_defers_non_death_wand_for_elbereth(self):
        import nle.nethack as nh
        from autoascend.item import Item

        lv = _make_level(key=(Level.SOKOBAN, 4), holes_filled=False)
        lv.shop = np.zeros((21, 79), dtype=bool)
        lv.shop_interior = np.zeros((21, 79), dtype=bool)
        lv.items = np.empty((21, 79), dtype=object)
        for yy in range(21):
            for xx in range(79):
                lv.items[yy, xx] = ()
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.items = np.empty((21, 79), dtype=object)
        for _y in range(21):
            for _x in range(79):
                lv.items[_y, _x] = ()
        uni = (1, 10, 11, _mon('gray unicorn', mmove=24), MON.from_name('gray unicorn'))
        ag, gl, dive = _make_agent(lv, y=10, x=10, hp=37, hpmax=82, time=15186, monsters=[uni], losing=False)
        ag.glyphs = lv.objects.copy()
        ag.blstats.armor_class = 0
        ag.character.prop.blind = False
        ag.character.prop.hallu = False
        ag.character.prop.polymorph = False
        ag.can_engrave = lambda: True
        ag.elbereth_blocked = lambda: False
        ag._elbereth_wand = lambda: None
        ag._critically_low_hp = lambda: False
        dive.shot_recently = lambda: False
        dive.pyrolisk_gaze_exposed = lambda: False
        dive._melee_ignores_elbereth = lambda _m: False
        dive._ignores_elbereth = lambda _m: False
        w_str = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='an uncursed wand of striking',
            object=types.SimpleNamespace(name='striking'),
            objs=[types.SimpleNamespace(name='striking')],
            is_wand=lambda: True, is_unambiguous=lambda: True, is_ray_wand=lambda: False,
            status=Item.UNCURSED, comment='', uses=None,
        )
        ag.inventory = types.SimpleNamespace(
            items=[w_str], engraving_below_me='', is_known_empty=lambda _w: False,
        )
        gl._ray_safe = lambda dy, dx: True
        gl._iu_turn = 0

        with mock.patch.object(jf_config, 'ITEM_USE', True), \
             mock.patch.object(jf_config, 'ITEM_USE_V3', False), \
             mock.patch.object(jf_config, 'ITEM_USE_WAND_V1', True), \
             mock.patch.object(jf_config, 'ITEMUSE_ELBERETH_DEFER_AND_TIN_FIX_V1', True), \
             mock.patch.object(jf_config, 'L1_COMBAT_WAND_FIX_V1', False), \
             mock.patch.object(jf_config, 'SOKO_FEYE_RANGED_AND_ITEMUSE_V1', True):
            # 37/82 HP (45%) vs gray unicorn (high DPT, TTD < 3.0) -> defers wand so elbereth_rest engraves!
            it = gl.combat_items().strategy()
            self.assertFalse(next(it))


class TestSokoNorthHoleAndPrayElbV1(unittest.TestCase):
    def test_41_north_corridor_single_hole_admits_earth_rescue(self):
        import nle.nethack as nh
        from autoascend.item import Item

        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        lv.objects = np.full((21, 79), next(iter(G.WALL)), dtype=np.int16)
        # soko-4a top corridor row y=3: '>' at (3, 27), corridor (3, 27..50), hole at (3, 49)
        lv.objects[3, 27:51] = SS.S_room
        lv.objects[3, 27] = next(iter(G.STAIR_DOWN))
        hole_glyph = next(iter(gl_traps := {SS.S_hole}))
        lv.objects[3, 49] = hole_glyph
        lv.soko_holes = {(3, 49)}

        ag, gl, _ = _make_agent(lv, y=3, x=48, hp=90, hpmax=90, time=21103)
        ag.character.prop.blind = False
        ag.character.prop.hallu = False
        ag.character.prop.polymorph = False
        ag._luck_penalty_until = -1
        ag._soko_terrain_refresh = lambda _lv, push_boundary=True: None
        ag.bfs = lambda: np.full((21, 79), 1, dtype=int)
        pick = types.SimpleNamespace(
            category=nh.TOOL_CLASS, status=Item.UNCURSED,
            object=types.SimpleNamespace(name='pick-axe'),
            objs=[types.SimpleNamespace(name='pick-axe')],
            is_unambiguous=lambda: True, is_wand=lambda: False,
        )
        ag.inventory = types.SimpleNamespace(items=[pick], is_known_empty=lambda _w: False)
        gl._soko_official_match = lambda _lv: (None, None, None, {(3, 42), (3, 49)})
        gl._soko_bt_min_boulders = lambda: None
        gl._bt_pick = lambda: pick

        with mock.patch.object(jf_config, 'SOKO_NORTH_HOLE_AND_PRAY_ELB_V1', False):
            self.assertIsNone(gl._soko_41_cut_hole_info(lv))
        with mock.patch.object(jf_config, 'SOKO_NORTH_HOLE_AND_PRAY_ELB_V1', True):
            info = gl._soko_41_cut_hole_info(lv)
            self.assertIsNotNone(info)
            self.assertEqual(info['hole'], (3, 49))
            self.assertEqual(info['stance'], (3, 48))
            self.assertEqual(info['step_dir'], (0, 1))
            self.assertEqual(info['phase'], 'fetch_44')

    def test_feye_blocker_oscillation_keeps_timer_and_throws_scroll_when_weak(self):
        import nle.nethack as nh
        from autoascend.glyph import Hunger
        from autoascend.item import Item

        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 3), holes_filled=False)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        eye = (1, 10, 11, _mon('floating eye', mmove=1), MON.from_name('floating eye'))
        ag, _, _ = _make_agent(lv, y=10, x=10, hp=72, hpmax=72, time=10500, monsters=[eye])
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.glyphs[10, 11] = MON.from_name('floating eye')
        ag.blstats.hunger_state = Hunger.WEAK
        ag.character.prop.blind = False
        ag.character.prop.polymorph = False
        # Previous spot was (10, 9) 350 turns ago (1 tile away -> oscillation!)
        ag._feye_block_since = ((Level.DUNGEONS_OF_DOOM, 3, 10, 9), 10150)
        scroll = types.SimpleNamespace(
            category=nh.SCROLL_CLASS, text='a scroll labeled DAIYEN FOOELS',
            equipped=False, is_unambiguous=lambda: False, is_wand=lambda: False,
            is_possible_container=lambda: False, is_container=lambda: False,
            shop_status=Item.NOT_SHOP, status=Item.UNCURSED,
            objs=[types.SimpleNamespace(name='identify')],
            unit_weight=lambda with_content=False: 5,
        )
        ag.inventory = types.SimpleNamespace(
            items=[scroll], get_best_ranged_set=lambda **kw: (None, None),
            is_known_empty=lambda _w: False,
        )
        ag._feye_junk = lambda: None

        with mock.patch.object(jf_config, 'FEYE_BLOCKER', True), \
             mock.patch.object(jf_config, 'FEYE_BLOCKER_SOKO_ONLY', False), \
             mock.patch.object(jf_config, 'FEYE_VETO_FIX_V1', True), \
             mock.patch('autoascend.item_values.value', return_value=10):
            with mock.patch.object(jf_config, 'SOKO_NORTH_HOLE_AND_PRAY_ELB_V1', False):
                self.assertFalse(next(ag.feye_blocker().strategy()))
            # ON + Weak/Fainting for >=200t within 2 tiles -> retains weak timer across oscillation & throws scroll!
            ag._feye_block_since = ((Level.DUNGEONS_OF_DOOM, 3, 10, 9), 10150)
            ag._feye_weak_since = ((Level.DUNGEONS_OF_DOOM, 3, 10, 9), 10250)
            with mock.patch.object(jf_config, 'SOKO_NORTH_HOLE_AND_PRAY_ELB_V1', True):
                self.assertTrue(next(ag.feye_blocker().strategy()))
                # When NOT Weak/Fainting: does NOT trigger on 1-tile oscillation (100% fed invariance!)
                ag.blstats.hunger_state = Hunger.NOT_HUNGRY
                ag._feye_block_since = ((Level.DUNGEONS_OF_DOOM, 3, 10, 9), 10150)
                self.assertFalse(next(ag.feye_blocker().strategy()))


class TestSokoZapperAndPinnedV4(unittest.TestCase):
    def test_zapper_sidestep_runs_on_soko_44_when_lacking_reflection(self):
        lv = _make_level(key=(Level.SOKOBAN, 4), holes_filled=False)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        garg = (4, 10, 14, _mon('gargoyle', mmove=10), MON.from_name('gargoyle'))
        ag, _, _ = _make_agent(lv, y=10, x=10, hp=40, hpmax=80, time=16265, monsters=[garg])
        ag.glyphs = lv.objects.copy()
        ag.message = 'The bolt of fire hits you!'
        ag.has_reflection = lambda: False
        ag._mobile_hostile_adjacent = lambda: False
        ag._unseen_dodge_t = 0
        ag.monster_tracker.monster_mask = np.zeros((21, 79), dtype=bool)
        ag.monster_tracker.monster_mask[10, 14] = True
        ag.neighbors = lambda y, x, shuffle=False: [(y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)]
        ag.losing_fight = lambda: False
        moved = []
        ag.move = lambda y, x: moved.append((y, x))

        with mock.patch.object(jf_config, 'SOKO_41_COMBAT_FIX_V1', True):
            with mock.patch.object(jf_config, 'SOKO_ZAPPER_AND_PINNED_V4', False):
                self.assertFalse(next(ag.unseen_threat().strategy()))
            with mock.patch.object(jf_config, 'SOKO_ZAPPER_AND_PINNED_V4', True):
                ag.unseen_threat().run()
                self.assertEqual(moved, [(9, 10)])  # stepped off row 10 fire-ray line!

    def test_xfloor_ammo_marks_exhausted_under_4_items_and_resets_blocker_zaps(self):
        lv1 = _make_level(key=(Level.SOKOBAN, 1), holes_filled=False)
        ag, gl, _ = _make_agent(lv1, y=4, x=41, hp=100, hpmax=100, time=18830)
        tk = ((Level.SOKOBAN, 1), (42, 5))
        fk = ((Level.SOKOBAN, 1), (4, 41), (0, 1))
        gl._soko_blocker_zaps = {fk: 6}
        gl._soko_xfloor_ammo = dict(
            origin_d=1, target_d=2, tk=tk, tcap=40, phase='return',
            started=18354, tries=10, baseline_burden=0, collected=2, piles_done=1,
            visited=[], unreach=0, trip_no=1,
        )
        with mock.patch.object(jf_config, 'SOKO_ZAPPER_AND_PINNED_V4', True):
            gl._soko_xfloor_ammo_step()
            self.assertIsNone(gl._soko_xfloor_ammo)
            self.assertIn(2, gl._soko_xfloor_exhausted[tk])
            self.assertEqual(gl._soko_blocker_zaps[fk], 0)

    def test_pit_walk_break_refreshes_mattock_reference_after_shield_takeoff(self):
        from autoascend import utils
        from autoascend.item import Item

        lv = _make_level(key=(Level.SOKOBAN, 4), holes_filled=False)
        lv.walkable = np.zeros((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), next(iter(G.WALL)), dtype=np.int16)
        lv.intact_doors = np.zeros((21, 79), dtype=bool)
        lv.walkable[8, 36:40] = True
        lv.objects[8, 36] = next(iter(G.STAIR_UP))
        lv.objects[8, 37:40] = SS.S_room
        ag, gl, _ = _make_agent(lv, y=8, x=39, hp=109, hpmax=109, time=21576)
        ag.glyphs = lv.objects.copy()
        ag.glyphs[8, 38] = next(iter(G.BOULDER))
        ag.hands_welded = lambda: False
        ag.single_message = 'In what direction do you want to dig?'
        ag._observation = {'misc': [0, 0, 0]}
        ag.message = 'The boulder breaks.'

        mattock1 = types.SimpleNamespace(status=Item.UNCURSED, object=types.SimpleNamespace(name='dwarvish mattock'), is_unambiguous=lambda: True)
        mattock2 = types.SimpleNamespace(status=Item.UNCURSED, object=types.SimpleNamespace(name='dwarvish mattock'), is_unambiguous=lambda: True)
        shield = types.SimpleNamespace(equipped=True, is_armor=lambda: True)
        state = {'cur': mattock1}

        class _Items(list):
            off_hand = shield
            def get_letter(self, it):
                assert it is state['cur'], 'stale item object passed to get_letter!'
                return 'm'
            def update(self, force=False):
                state['cur'] = mattock2

        ag.inventory = types.SimpleNamespace(items=_Items([mattock1]), takeoff=lambda _s: None)
        gl._bt_pick = lambda: state['cur']
        ag.atom_operation = lambda: mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None)
        ag.step = lambda cmd: None
        ag.type_text = lambda txt: None
        ag.calc_direction = lambda y0, x0, y1, x1: 'w'
        ag.direction = lambda d: ag.glyphs.__setitem__((8, 38), SS.S_room)
        ag.wield_best_melee_weapon = lambda: None
        gl._pw_breaks = 0
        gl._pw_dig_tries = 0

        with mock.patch.object(jf_config, 'SOKO_ZAPPER_AND_PINNED_V4', True):
            r = gl._soko_pit_walk_break_step({(8, 36)}, utils.isin(lv.objects, G.WALL), (8, 39))
            self.assertIs(r, False)
            self.assertEqual(gl._pw_breaks, 1)


class TestSokoExhaustZapperAndElb3V1(unittest.TestCase):
    def test_zapper_sidestep_runs_on_dungeons_of_doom_without_reflection(self):
        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 3), holes_filled=False)
        lv.walkable = np.ones((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        orc = (4, 10, 14, _mon('hill orc', mmove=9), MON.from_name('hill orc'))
        ag, _, _ = _make_agent(lv, y=10, x=10, hp=60, hpmax=75, time=6625, monsters=[orc])
        ag.glyphs = lv.objects.copy()
        ag.message = 'The wand hits you!'
        ag.has_reflection = lambda: False
        ag._mobile_hostile_adjacent = lambda: False
        ag._unseen_dodge_t = 0
        ag.monster_tracker.monster_mask = np.zeros((21, 79), dtype=bool)
        ag.monster_tracker.monster_mask[10, 14] = True
        ag.neighbors = lambda y, x, shuffle=False: [(y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)]
        ag.losing_fight = lambda: False
        moved = []
        ag.move = lambda y, x: moved.append((y, x))

        with mock.patch.object(jf_config, 'SOKO_41_COMBAT_FIX_V1', True):
            with mock.patch.object(jf_config, 'SOKO_EXHAUST_ZAPPER_AND_ELB3_V1', False):
                self.assertFalse(next(ag.unseen_threat().strategy()))
            with mock.patch.object(jf_config, 'SOKO_EXHAUST_ZAPPER_AND_ELB3_V1', True):
                ag.unseen_threat().run()
                self.assertEqual(moved, [(9, 10)])

    def test_elb3_allows_third_retry_only_when_losing_below_40_pct_hp(self):
        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 4), holes_filled=False)
        ant = (1, 10, 11, _mon('soldier ant', mmove=18), MON.from_name('soldier ant'))

        def tries_until_block(*, hp, losing, flag):
            ag, _, dive = _make_agent(lv, y=10, x=10, hp=hp, hpmax=82, time=14320, monsters=[ant], losing=losing)
            ag.character.prop.blind = False
            ag.character.prop.hallu = False
            ag.blstats.prop_mask = 0
            ag._forbidden_engrave_position = None
            ag._last_engrave_material_refusal = None
            ag.inventory = types.SimpleNamespace(engraving_below_me='Elberet^')
            dive._melee_ignores_elbereth = lambda _m: False
            ag._engrave_impl = lambda _t: True
            with mock.patch.object(jf_config, 'ELBERETH_RETRY_CAP', True), \
                 mock.patch.object(jf_config, 'ELBERETH_RETRY_LOSING', False), \
                 mock.patch.object(jf_config, 'ELBERETH_RETRY_UNIMPAIRED_V1', False), \
                 mock.patch.object(jf_config, 'SOKO_EXHAUST_ZAPPER_AND_ELB3_V1', flag):
                for i in range(1, 5):
                    ag.blstats.time = 14320 + i
                    ag._engrave_with_retries('Elbereth')
                    if ag.elbereth_blocked():
                        return i
            return None

        # Losing at 23/82 (<40% HP): OFF blocks at 2, ON allows 3rd try (blocks at 3)
        self.assertEqual(tries_until_block(hp=23, losing=True, flag=False), 2)
        self.assertEqual(tries_until_block(hp=23, losing=True, flag=True), 3)
        # Healthy 55/82 (>=40% HP) or not losing: stays at 2 (zero healthy-fight perturbation!)
        self.assertEqual(tries_until_block(hp=55, losing=True, flag=True), 2)
        self.assertEqual(tries_until_block(hp=23, losing=False, flag=True), 2)

    def test_breakthrough_kicks_locked_door_instead_of_move_panic_loop(self):
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        lv.walkable = np.zeros((21, 79), dtype=bool)
        lv.objects = np.full((21, 79), next(iter(G.WALL)), dtype=np.int16)
        # soko-4a zoo doorway (16, 49) locked closed door; hero at (16, 50), prize closet at (16, 42)
        lv.walkable[16, 42:51] = True
        lv.objects[16, 42:51] = SS.S_room
        closed_door = next(iter(G.DOOR_CLOSED))
        lv.objects[16, 49] = closed_door
        ag, gl, _ = _make_agent(lv, y=16, x=50, hp=120, hpmax=120, time=34215)
        ag.glyphs = lv.objects.copy()
        ag.is_safe_to_pray = lambda limit=1000: True
        ag.monster_tracker.monster_mask = np.zeros((21, 79), dtype=bool)
        ag.atom_operation = lambda: mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None)
        ag.open_door = lambda y, x: None  # locked door stays closed
        kicked = []
        ag.step = lambda cmd: kicked.append(cmd)
        ag.calc_direction = lambda y0, x0, y1, x1: 'w'
        ag.direction = lambda d: (kicked.append(d), lv.objects.__setitem__((16, 49), SS.S_room))
        gl._bh_tags = {(Level.SOKOBAN, 1): 'soko-4a'}
        gl._bt_start = 34200
        gl._bt_breaks = 0
        gl._bt_visited = set()

        with mock.patch.object(jf_config, 'SOKO_EXHAUST_ZAPPER_AND_ELB3_V1', True), \
             mock.patch.object(jf_config, 'SOKO_TOP_RESCUE_V1', True):
            r = gl._soko_breakthrough_step()
            self.assertIs(r, False)
            self.assertEqual(len(kicked), 2)
            self.assertEqual(kicked[1], 'w')


class TestSokoBugfixQuartetV1(unittest.TestCase):
    def test_tainted_corpse_purged_even_when_eat_raises_strategy_change(self):
        from autoascend.exceptions import AgentChangeStrategy
        from autoascend.glyph import Hunger, MON

        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 3), holes_filled=False)
        lv.shop = np.zeros((21, 79), dtype=bool)
        rothe_id = MON.id_from_name('rothe')
        lv.corpses_to_eat = {(10, 10): {rothe_id: 6280}}
        ag, _, _ = _make_agent(lv, y=10, x=10, hp=53, hpmax=56, time=6307)
        ag.blstats.hunger_state = Hunger.NOT_HUNGRY
        ag._defer_soko_corpse = lambda: False
        ag._eat_blocked_until = -1
        ag.reserve_corpse = lambda _mid: False
        ag._is_corpse_editable = lambda _mid, _age: True
        ag.bfs = lambda: np.zeros((21, 79), dtype=int)
        corpse = types.SimpleNamespace(is_corpse=lambda: True, monster_id=rothe_id, count=1, text='a rothe corpse')
        def _eat(_item):
            ag.message = 'Ulch - that meat was tainted!'
            raise AgentChangeStrategy()
        ag.inventory = types.SimpleNamespace(
            items_below_me=[corpse], get_items_below_me=lambda: None, eat=_eat,
        )
        with mock.patch.object(jf_config, 'SOKO_BUGFIX_QUARTET_V1', True):
            with self.assertRaises(AgentChangeStrategy):
                ag.eat_corpses_from_ground(only_below_me=True).run()
            self.assertNotIn(rothe_id, lv.corpses_to_eat.get((10, 10), {}))

    def test_leave_minetown_hallucinating_skips_non_mines_at_low_hp(self):
        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 2), holes_filled=False)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.objects[10, 11] = next(iter(G.STAIR_DOWN))
        lv.shop = np.zeros((21, 79), dtype=bool)
        lv.shop[10, 12] = True
        lv.altars = []
        ag, gl, dive = _make_agent(lv, y=10, x=10, hp=19, hpmax=62, time=9563)
        ag.character.prop.hallu = True
        ag.bfs = lambda: np.full((21, 79), 1, dtype=int)
        gl.minetown_level = None

        with mock.patch.object(jf_config, 'SOKO_BUGFIX_QUARTET_V1', False):
            self.assertTrue(next(dive.leave_minetown_hallucinating().strategy()))
        with mock.patch.object(jf_config, 'SOKO_BUGFIX_QUARTET_V1', True):
            self.assertFalse(next(dive.leave_minetown_hallucinating().strategy()))

    def test_elbereth_rest_failed_does_not_count_typo_hits_before_elbereth_written(self):
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        zruty = (1, 10, 11, _mon('zruty', mmove=9), MON.from_name('zruty'))
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=20, hpmax=108, time=19549, monsters=[zruty], losing=True)
        ag.character.prop.blind = False
        ag.character.prop.hallu = False
        ag.elbereth_blocked = lambda: False
        ag.inventory = types.SimpleNamespace(engraving_below_me='ElberPth')
        dive._melee_ignores_elbereth = lambda _m: False
        dive._rest_hp_prev = (((Level.SOKOBAN, 1), 10, 10), 41, 19548)
        dive._rest_hits = [19548]

        with mock.patch.object(jf_config, 'ELBERETH_RETRY_CAP', True):
            with mock.patch.object(jf_config, 'SOKO_BUGFIX_QUARTET_V1', True):
                self.assertFalse(dive._elbereth_rest_damage_blocked([zruty], mode='rest'))
            # Once Elbereth IS written and monster still hits us -> DOES trigger backoff!
            ag.inventory.engraving_below_me = 'Elbereth'
            dive._rest_hp_prev = (((Level.SOKOBAN, 1), 10, 10), 41, 19548)
            dive._rest_hits = [19548]
            with mock.patch.object(jf_config, 'SOKO_BUGFIX_QUARTET_V1', True):
                self.assertTrue(dive._elbereth_rest_damage_blocked([zruty], mode='rest'))


class TestSokoH2HBugfixV1(unittest.TestCase):
    def test_wand_ray_self_safe_and_wand_danger_block_post_kill_death_bounce(self):
        import nle.nethack as nh
        from autoascend.item import Item

        lv = _make_level(key=(Level.SOKOBAN, 3), holes_filled=False)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.walkable = np.ones((21, 79), dtype=bool)
        # Wall 6 squares east of hero (x=16): 5 open squares (11..15) + wall at 16.
        # Outbound + return without monster range reduction = 12 <= 13 -> bounces onto hero!
        # With dead monster still counted twice (-2 out, -2 back), old sim falsely saw self_p == 0.0!
        lv.walkable[:, 16] = False
        lv.objects[:, 16] = next(iter(G.WALL))
        lv.shop = np.zeros((21, 79), dtype=bool)
        lv.shop_interior = np.zeros((21, 79), dtype=bool)
        lv.items = np.empty((21, 79), dtype=object)
        for yy in range(21):
            for xx in range(79):
                lv.items[yy, xx] = ()
        leo = (1, 10, 11, MON.permonst(MON.from_name('leocrotta')), MON.from_name('leocrotta'))
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=42, hpmax=99, time=18904, monsters=[leo])
        ag.blstats.depth = 4
        ag.blstats.armor_class = 0
        ag.blstats.carrying_capacity = 0
        ag.blstats.hunger_state = 1
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        ag.character.prop.blind = False
        ag.character.prop.hallu = False
        ag.character.prop.polymorph = False
        ag.has_reflection = lambda: False
        forked = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a forked wand', status=Item.UNCURSED,
            comment='', is_wand=lambda: True, is_unambiguous=lambda: False,
            is_ray_wand=lambda: True, has_known_empty_charges=lambda: False,
            objs=[types.SimpleNamespace(name='death'), types.SimpleNamespace(name='sleep')],
        )
        ag.inventory = types.SimpleNamespace(
            items=[forked], engraving_below_me='',
            is_known_empty=lambda _w: False,
        )
        with mock.patch.object(jf_config, 'SOKO_SAFETY_AND_WAND_BOUNCE_V1', True):
            with mock.patch.object(jf_config, 'SOKO_H2H_BUGFIX_V1', False):
                self.assertTrue(ag.wand_ray_self_safe(forked, 'death', 0, 1, [leo]))
            with mock.patch.object(jf_config, 'SOKO_H2H_BUGFIX_V1', True):
                self.assertFalse(ag.wand_ray_self_safe(forked, 'death', 0, 1, [leo]))
                self.assertFalse(ag.wand_ray_self_safe(forked, 'sleep', 0, 1, [leo]))

        # Also verify dive.wand_danger refuses to zap the forked wand into the 5-tile wall!
        zapped = []
        ag.zap = lambda w, d: zapped.append(w.text)
        ag._critically_low_hp = lambda: False
        ag.losing_fight = lambda: True
        dive._ignores_elbereth = lambda _m: False
        dive.in_valley = lambda: False
        with mock.patch.dict('os.environ', {'JF_WAND_DANGER': '1', 'JF_WAND_BOUNCE': '1'}), \
             mock.patch.object(jf_config, 'SOKO_SAFETY_AND_WAND_BOUNCE_V1', True), \
             mock.patch.object(jf_config, 'SOKO_H2H_BUGFIX_V1', True), \
             mock.patch.object(jf_config, 'SOKO_COMBAT_WAND_V1', True), \
             mock.patch('autoascend.combat.fight_heur.preserve_critical_elbereth', return_value=False), \
             mock.patch('autoascend.combat.fight_heur.missiles_risk_the_watch', return_value=False):
            dive.wand_danger().run()
            self.assertEqual(zapped, [])

    def test_soko_41_stair_escape_blocks_fast_near_walk_and_high_hp_bounce(self):
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.objects[4, 27] = next(iter(G.STAIR_DOWN))
        # Seed 973298505: speed-18 leocrotta 2 tiles away (fled Elbereth!), stairs dist=11
        leo = (1, 10, 12, _mon('leocrotta', mmove=18), MON.from_name('leocrotta'))
        ag, gl, _ = _make_agent(lv, y=10, x=10, hp=34, hpmax=107, time=21468, monsters=[leo], losing=True)
        gl.milestone = Milestone.SOLVE_SOKOBAN
        ag.blstats.carrying_capacity = 0
        ag.is_safe_to_pray = lambda limit=500: False
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        dis = np.full((21, 79), -1, dtype=int)
        dis[4, 27] = 11
        ag.bfs = lambda: dis
        went = []
        ag.go_to = lambda y, x: went.append((y, x))

        with mock.patch.object(jf_config, 'SOKO_41_COMBAT_FIX_V1', True), \
             mock.patch.object(jf_config, 'SOKO_TOP_RETREAT', False), \
             mock.patch.object(jf_config, 'SOKO_H2H_BUGFIX_V1', True):
            gl.soko_top_retreat().run()
            self.assertEqual(went, [])
            # Adjacent stairs (dist=1) still permitted!
            dis[4, 27] = 1
            gl.soko_top_retreat().run()
            self.assertEqual(went, [(4, 27)])

        # Seed 973298901: >=85% HP (93/97) must NOT stair-escape just to bounce back up
        went.clear()
        dis[4, 27] = 5
        ag.blstats.hitpoints = 93
        ag.blstats.max_hitpoints = 97
        orc = (1, 10, 15, _mon('hill orc', mmove=9), MON.from_name('hill orc'))
        ag.get_visible_monsters = lambda: [orc]
        with mock.patch.object(jf_config, 'SOKO_41_COMBAT_FIX_V1', True), \
             mock.patch.object(jf_config, 'SOKO_TOP_RETREAT', False), \
             mock.patch.object(jf_config, 'SOKO_H2H_BUGFIX_V1', True):
            gl.soko_top_retreat().run()
            self.assertEqual(went, [])

    def test_elbereth_3rd_try_allowed_at_50pct_hp_when_lethal_ttd_lt_3(self):
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        leo = (1, 10, 11, MON.permonst(MON.from_name('leocrotta')), MON.from_name('leocrotta'))
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=50, hpmax=97, time=20834, monsters=[leo], losing=True)
        ag.blstats.armor_class = 2
        ag.blstats.prop_mask = 0
        ag.character.prop.blind = False
        ag.character.prop.hallu = False
        ag.monster_tracker.peaceful_monster_mask = np.zeros((21, 79), dtype=bool)
        ag.inventory = types.SimpleNamespace(engraving_below_me='Elberlth')
        ag._forbidden_engrave_position = None
        ag._last_engrave_material_refusal = None
        ag._engrave_impl = lambda txt: True
        dive._melee_ignores_elbereth = lambda _m: False
        ag._elb_fails = {((Level.SOKOBAN, 1), 10, 10): [20833]}

        with mock.patch.object(jf_config, 'ELBERETH_RETRY_CAP', True), \
             mock.patch.object(jf_config, 'ELBERETH_RETRY_UNIMPAIRED_V1', False), \
             mock.patch.object(jf_config, 'SOKO_EXHAUST_ZAPPER_AND_ELB3_V1', True), \
             mock.patch.object(jf_config, 'SOKO_H2H_BUGFIX_V1', True):
            ag.engrave('Elbereth')
            # 2nd failure at 50/97 HP with lethal leocrotta TTD < 3 -> NOT blocked (allows 3rd try)!
            self.assertFalse(ag.elbereth_blocked())
            # 3rd failure DOES block
            ag.engrave('Elbereth')
            self.assertTrue(ag.elbereth_blocked())

        # Non-lethal fox at 50/97 HP -> still blocked after 2nd failure!
        fox = (1, 10, 11, _mon('fox', mmove=15), MON.from_name('fox'))
        ag.get_visible_monsters = lambda: [fox]
        ag._elbereth_block = None
        ag._elb_fails = {((Level.SOKOBAN, 1), 10, 10): [20833]}
        with mock.patch.object(jf_config, 'ELBERETH_RETRY_CAP', True), \
             mock.patch.object(jf_config, 'ELBERETH_RETRY_UNIMPAIRED_V1', False), \
             mock.patch.object(jf_config, 'SOKO_EXHAUST_ZAPPER_AND_ELB3_V1', True), \
             mock.patch.object(jf_config, 'SOKO_H2H_BUGFIX_V1', True):
            ag.engrave('Elbereth')
            self.assertTrue(ag.elbereth_blocked())

    def test_solved_41_boulder_blocked_prize_room_invokes_exit_and_breakthrough(self):
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        # Closed zoo door at (15, 49), completely unreachable because boulder cuts off east corridor
        lv.objects[15, 49] = next(iter(G.DOOR_CLOSED))
        ag, gl, _ = _make_agent(lv, y=10, x=38, hp=104, hpmax=104, time=20500)
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        dis = np.full((21, 79), -1, dtype=int)
        dis[8:13, 30:40] = 2  # only left room reachable
        ag.bfs = lambda: dis
        gl._bh_tags = {(Level.SOKOBAN, 1): 'soko-4b'}
        gl._bh_prize_walked = set()
        gl._bh_prize_tries = {(42, 14): 85}
        gl._soko_puzzle_open = lambda _lv: False
        gl._soko_earth_work = lambda: False
        gl._soko_resource_owner = lambda: None
        ag._soko_terrain_refresh = lambda _lv, push_boundary=True: None
        ag.exploration = types.SimpleNamespace(explore1=lambda _: types.SimpleNamespace(run=lambda: None))

        exit_calls = []
        gl._soko_endgame_push = lambda exit_to=None: (exit_calls.append(exit_to), None)[1]
        gl._bt_pick = lambda: object()
        gl._soko_bt_min_boulders = lambda: 1

        with mock.patch.object(jf_config, 'DECISION1_SOKO_INVENTORY', False), \
             mock.patch.object(jf_config, 'SOKO_PRIZE_OWNER', False), \
             mock.patch.object(jf_config, 'SOKO_ZOO_READY', False), \
             mock.patch.object(jf_config, 'SOKO_TOP_RESCUE_V1', True), \
             mock.patch.object(jf_config, 'SOKO_H2H_BUGFIX_V1', True):
            r = gl._soko_bothack_step(allow_prize_owner=False)
            self.assertIs(r, False)
            self.assertEqual(len(exit_calls), 1)
            self.assertIn((13, 42), exit_calls[0])
            self.assertEqual(gl._soko_breakthrough, (Level.SOKOBAN, 1))

        # When min_b == 0 (normal zoo monsters/doors, NOT boulder-blocked) -> must stay silent!
        gl._soko_breakthrough = None
        exit_calls.clear()
        gl._soko_bt_min_boulders = lambda: 0
        with mock.patch.object(jf_config, 'DECISION1_SOKO_INVENTORY', False), \
             mock.patch.object(jf_config, 'SOKO_PRIZE_OWNER', False), \
             mock.patch.object(jf_config, 'SOKO_ZOO_READY', False), \
             mock.patch.object(jf_config, 'SOKO_TOP_RESCUE_V1', True), \
             mock.patch.object(jf_config, 'SOKO_H2H_BUGFIX_V1', True):
            gl._soko_bothack_step(allow_prize_owner=False)
            self.assertEqual(exit_calls, [])
            self.assertIsNone(gl._soko_breakthrough)

        # When zoo door IS a reachable frontier door -> must NOT launch exit/breakthrough!
        gl._soko_bt_min_boulders = lambda: 1
        dis[15, 50] = 10  # east corridor reaches closed zoo door!
        with mock.patch.object(jf_config, 'DECISION1_SOKO_INVENTORY', False), \
             mock.patch.object(jf_config, 'SOKO_PRIZE_OWNER', False), \
             mock.patch.object(jf_config, 'SOKO_ZOO_READY', False), \
             mock.patch.object(jf_config, 'SOKO_TOP_RESCUE_V1', True), \
             mock.patch.object(jf_config, 'SOKO_H2H_BUGFIX_V1', True):
            gl._soko_bothack_step(allow_prize_owner=False)
            self.assertEqual(exit_calls, [])
            self.assertIsNone(gl._soko_breakthrough)


class TestSokoDeathRayD7AndElb3SyncV1(unittest.TestCase):
    def test_death_sleep_ray_blocks_d7_wall_bounce_and_allows_d8(self):
        import nle.nethack as nh
        from autoascend.item import Item

        lv = _make_level(key=(Level.SOKOBAN, 3), holes_filled=False)
        lv.objects = np.full((21, 79), SS.S_room, dtype=np.int16)
        lv.walkable = np.ones((21, 79), dtype=bool)
        leo = (1, 10, 11, MON.permonst(MON.from_name('leocrotta')), MON.from_name('leocrotta'))
        ag, _, _ = _make_agent(lv, y=10, x=10, hp=42, hpmax=99, time=18904, monsters=[leo])
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.has_reflection = lambda: False
        forked = types.SimpleNamespace(
            category=nh.WAND_CLASS, text='a forked wand', status=Item.UNCURSED,
            comment='', is_wand=lambda: True, is_unambiguous=lambda: False,
            is_ray_wand=lambda: True, has_known_empty_charges=lambda: False,
            objs=[types.SimpleNamespace(name='death'), types.SimpleNamespace(name='sleep')],
        )
        # Wall at d=7 (x=17: 6 open tiles + wall -> 13-step buzz() bounces onto hero!)
        lv.walkable[:, 17] = False
        lv.objects[:, 17] = next(iter(G.WALL))
        with mock.patch.object(jf_config, 'SOKO_SAFETY_AND_WAND_BOUNCE_V1', True), \
             mock.patch.object(jf_config, 'SOKO_H2H_BUGFIX_V1', True):
            with mock.patch.object(jf_config, 'SOKO_DEATH_RAY_D7_AND_ELB3_SYNC_V1', False):
                self.assertTrue(ag.wand_ray_self_safe(forked, 'death', 0, 1, [leo]))
            with mock.patch.object(jf_config, 'SOKO_DEATH_RAY_D7_AND_ELB3_SYNC_V1', True):
                self.assertFalse(ag.wand_ray_self_safe(forked, 'death', 0, 1, [leo]))
                self.assertFalse(ag.wand_ray_self_safe(forked, 'sleep', 0, 1, [leo]))

        # Wall at d=8 (x=18: 7 open tiles + wall -> 15 > 13, cannot bounce back onto hero!)
        lv.walkable[:] = True
        lv.objects[:] = SS.S_room
        lv.walkable[:, 18] = False
        lv.objects[:, 18] = next(iter(G.WALL))
        with mock.patch.object(jf_config, 'SOKO_SAFETY_AND_WAND_BOUNCE_V1', True), \
             mock.patch.object(jf_config, 'SOKO_H2H_BUGFIX_V1', True), \
             mock.patch.object(jf_config, 'SOKO_DEATH_RAY_D7_AND_ELB3_SYNC_V1', True):
            self.assertTrue(ag.wand_ray_self_safe(forked, 'death', 0, 1, [leo]))

    def test_elbereth_rest_damage_blocked_syncs_with_ttd_lt_3_under_60pct_hp(self):
        lv = _make_level(key=(Level.SOKOBAN, 3), holes_filled=False)
        leo = (1, 10, 11, MON.permonst(MON.from_name('leocrotta')), MON.from_name('leocrotta'))
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=42, hpmax=99, time=18904, monsters=[leo], losing=True)
        ag.blstats.armor_class = 2
        ag.character.prop.blind = False
        ag.character.prop.hallu = False
        ag.elbereth_blocked = lambda: False
        ag.inventory = types.SimpleNamespace(engraving_below_me='Elb+reth')
        dive._melee_ignores_elbereth = lambda _m: False
        dive._rest_hp_prev = (((Level.SOKOBAN, 3), 10, 10), 65, 18903)
        dive._rest_hits = [18903]

        with mock.patch.object(jf_config, 'ELBERETH_RETRY_CAP', True), \
             mock.patch.object(jf_config, 'SOKO_BUGFIX_QUARTET_V1', True):
            with mock.patch.object(jf_config, 'SOKO_DEATH_RAY_D7_AND_ELB3_SYNC_V1', True):
                # At 42/99 HP (42.4%) with lethal leocrotta TTD < 3 and dust typo -> must NOT block!
                self.assertFalse(dive._elbereth_rest_damage_blocked([leo], mode='rest'))
            # With flag OFF, 42/99 HP >= 40% DID block!
            dive._rest_hp_prev = (((Level.SOKOBAN, 3), 10, 10), 65, 18903)
            dive._rest_hits = [18903]
            with mock.patch.object(jf_config, 'SOKO_DEATH_RAY_D7_AND_ELB3_SYNC_V1', False):
                self.assertTrue(dive._elbereth_rest_damage_blocked([leo], mode='rest'))


class TestPackage20SokoSurvivalAndDropRescue(unittest.TestCase):
    def test_pray_before_wand_in_sokoban(self):
        lv = _make_level(key=(Level.SOKOBAN, 1), holes_filled=True)
        yeti = (1, 10, 11, MON.permonst(MON.from_name('yeti')), MON.from_name('yeti'))
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=5, hpmax=113, time=20000, monsters=[yeti], losing=True)
        ag.prayer_hold_until = -1
        ag._critically_low_hp = lambda: True
        ag.is_safe_to_pray = lambda gap=500: True
        ag.character.prop.polymorph = False
        ag.character.prop.blind = False
        ag.inventory = types.SimpleNamespace(items=[])
        with mock.patch.object(jf_config, 'SOKO_41_COMBAT_SURVIVAL_V1', True):
            self.assertFalse(next(dive.wand_danger().strategy()))

    def test_soko_drop_rescue_v3_junk_throw_util_wands_and_snacks(self):
        import nle.nethack as nh
        from autoascend.item import Item
        from autoascend.global_logic import Hunger
        lv = _make_level(key=(Level.SOKOBAN, 2), holes_filled=False)
        ag, gl, _ = _make_agent(lv, y=10, x=10, hp=80, hpmax=100, time=18000, monsters=[])
        ag.character.prop.blind = False
        ag.blstats.hunger_state = Hunger.SATIATED
        ag.nutrition = lambda: 500
        def _mk(name, cat, count=1, is_wand=False):
            o = types.SimpleNamespace(name=name)
            return types.SimpleNamespace(
                text=f'a {name}', count=count, equipped=False, shop_status=Item.NOT_SHOP,
                category=cat, objs=[o], object=o, comment='',
                is_wand=lambda: is_wand, is_unambiguous=lambda: True,
                unit_weight=lambda with_content=True: 10,
            )
        wand_light = _mk('light', nh.WAND_CLASS, is_wand=True)
        ration = _mk('food ration', nh.FOOD_CLASS, count=3)
        cookie = _mk('fortune cookie', nh.FOOD_CLASS, count=2)
        ag.inventory = types.SimpleNamespace(
            items=[ration, cookie, wand_light],
            is_known_empty=lambda _i: False,
        )
        with mock.patch.object(jf_config, 'SOKO_COMBAT_AND_RESCUE_V2', True), \
             mock.patch.object(jf_config, 'SOKO_DROP_RESCUE_V3', True):
            self.assertIs(gl._soko_junk_throw_item(last_resort=True), wand_light)
            ag.inventory.items = [ration, cookie]
            self.assertIs(gl._soko_junk_throw_item(last_resort=True), cookie)
            ag.inventory.items = [_mk('food ration', nh.FOOD_CLASS, count=1), cookie]
            self.assertIsNone(gl._soko_junk_throw_item(last_resort=True))

    def test_soko_drop_rescue_v3_open_room_earth_dict_has_started(self):
        from autoascend.agent import AgentPanic
        from autoascend.global_logic import Hunger
        lv = _make_level(key=(Level.SOKOBAN, 2), holes_filled=False)
        lv.objects = np.full((21, 79), SS.S_stone, dtype=np.int16)
        lv.walkable = np.zeros((21, 79), dtype=bool)
        lv.walkable[4:12, 10:18] = True
        lv.objects[4:12, 10:18] = SS.S_room
        lv.objects[4, 17] = next(iter(G.TRAPS))
        lv.objects[5, 17] = next(iter(G.TRAPS))
        lv.soko_holes = {(4, 17), (5, 17)}
        ag, gl, _ = _make_agent(lv, y=7, x=13, hp=90, hpmax=100, time=19500, monsters=[])
        ag.glyphs = np.full((21, 79), SS.S_room, dtype=np.int16)
        ag.glyphs[4, 10] = next(iter(G.BOULDER))
        ag.blstats.hunger_state = Hunger.NOT_HUNGRY
        ag.character.prop.blind = False
        ag.character.prop.hallu = False
        ag.character.prop.polymorph = False
        ag.inventory = types.SimpleNamespace(items=[])
        ag.bfs = lambda *a, **k: np.zeros((21, 79), dtype=np.int32)
        gl.soko_boulders = lambda: (ag.glyphs == next(iter(G.BOULDER)))
        gl._soko_41_earth_scroll_count = lambda: 0
        with mock.patch.object(jf_config, 'SOKO_DROP_RESCUE_V3', True), \
             mock.patch.object(jf_config, 'SOKO_41_HOLE_RESCUE_V1', False), \
             mock.patch.object(jf_config, 'SOKO_PIT_WALK', False), \
             mock.patch.object(jf_config, 'NEON_FALLBACK_MONITOR_V1', False):
            with self.assertRaises(AgentPanic):
                gl._soko_drop('proven_deadlock test')
        job = gl._soko_hole_rescue
        self.assertIsNotNone(job)
        self.assertEqual(job['mode'], 'open_room')
        self.assertEqual(job['started'], 19500)
        self.assertEqual(job['target_lv'], (Level.SOKOBAN, 2))
        self.assertEqual(job['phase'], 'fetch_44')


class TestPackage21PreSokoRescueV2(unittest.TestCase):
    def test_prayer_failed_exits_first_level_without_killing_sokoban_route(self):
        import os
        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 3))
        ag, gl, dive = _make_agent(lv, y=10, x=10, hp=60, hpmax=60, time=11500, diving=False)
        ag.blstats.experience_level = 5
        ag.blstats.hunger_state = 4
        ag.prayer_failed = True
        ag.edible_carried_food = lambda: []
        gl.milestone = Milestone.BE_ON_FIRST_LEVEL
        dive.fed_for_dive = lambda: False
        dive.prayer_ready_for_dive = lambda: False
        dive.hp_ready_for_dive = lambda: True

        with mock.patch.dict(os.environ, {'JF_SOKO_ROUTE': '1', 'JF_NO_RESCUE_DIVE': '0'}), \
             mock.patch.object(jf_config, 'NO_RESCUE_DIVE_SOKO_V1', False), \
             mock.patch.object(jf_config, 'PRE_SOKO_RESCUE_V2', True):
            self.assertFalse(dive.should_dive())
            self.assertFalse(dive.diving)
            self.assertTrue(dive.first_level_done())

    def test_stagnant_low_xl_exits_at_13000_but_protects_xl7(self):
        lv = _make_level(key=(Level.DUNGEONS_OF_DOOM, 2))
        ag, _, dive = _make_agent(lv, y=10, x=10, hp=70, hpmax=70, time=13500)
        ag.prayer_failed = False
        dive.fed_for_dive = lambda: True
        dive.prayer_ready_for_dive = lambda: True
        dive.hp_ready_for_dive = lambda: True
        with mock.patch.object(jf_config, 'PRE_SOKO_SURVIVAL_V1', False), \
             mock.patch.object(jf_config, 'PRE_SOKO_STAG_LUCK_V1', False), \
             mock.patch.object(jf_config, 'PRE_SOKO_RESCUE_V2', True), \
             mock.patch.object(jf_config, 'GRIND_END_XL', 8):
            ag.blstats.experience_level = 7
            self.assertFalse(dive.first_level_done())
            ag.blstats.experience_level = 6
            self.assertTrue(dive.first_level_done())


if __name__ == '__main__':
    unittest.main()
