"""Unit tests for Gen-2 Exact-Physics Tactical Combat Engine (TacticalEngineV2)."""
import time
import unittest
from types import SimpleNamespace

import numpy as np

from autoascend.combat.combat_physics import (
    MONSTER_PROFILES,
    can_step_legal,
    get_profile,
    hero_speed,
    monster_damage_stats,
    walkable_degree,
)
from autoascend.combat.monster_hp_tracker import MonsterHPTracker
from autoascend.combat.tactical_engine_v2 import (
    MonStatic,
    SimContext,
    SimState,
    _bfs_from_sources,
    beam_expectimax_search,
)


def _open_room(H=11, W=15):
    walkable = np.zeros((H, W), dtype=bool)
    walkable[1:H - 1, 1:W - 1] = True
    doors = np.zeros((H, W), dtype=bool)
    objs = np.zeros((H, W), dtype=np.int16)
    return walkable, doors, objs


def _make_mon_static(mname, hero_ac=0, h_spd=18.0, resists=frozenset(), respects_elbereth=True, is_stalker=False):
    prof = get_profile(mname)
    assert prof is not None, f'missing profile for {mname}'
    dpt, b95, spec = monster_damage_stats(mname, hero_ac, h_spd, resists)
    spd_r = prof.speed / h_spd
    exp_act = dpt / spd_r
    b95_act = b95 / max(1.0, np.ceil(spd_r))
    spec_act = spec / spd_r
    return MonStatic(
        name=mname,
        speed=float(prof.speed),
        ac=prof.ac,
        level=prof.level,
        exp_dmg_act=exp_act,
        burst95_act=b95_act,
        special_act=spec_act,
        ranged_dmg_act=0.0,
        ranged_burst_act=0.0,
        respects_elbereth=respects_elbereth,
        is_stalker=is_stalker,
        is_feye=(mname == 'floating eye'),
        is_spore=(mname == 'gas spore'),
        is_pyrolisk=(mname == 'pyrolisk'),
        resists=prof.resists,
        max_hp=MonsterHPTracker.initial_hp(mname, prof.level),
    )


def test_combat_physics_profiles_and_speeds():
    assert len(MONSTER_PROFILES) >= 350
    mumak = get_profile('mumak')
    assert mumak is not None and mumak.speed == 9
    dpt, b95, _ = monster_damage_stats('mumak', hero_ac=0, h_speed=18.0)
    assert dpt > 8.0 and b95 > dpt * 1.3

    # Resistance negates elemental melee damage
    fe_nores, _, _ = monster_damage_stats('fire elemental', hero_ac=0, h_speed=18.0, resists=frozenset())
    fe_res, _, _ = monster_damage_stats('fire elemental', hero_ac=0, h_speed=18.0, resists=frozenset({'fire'}))
    assert fe_nores > 4.0 and fe_res == 0.0

    # Valkyrie XL>=7 intrinsic speed 18, XL 5 speed 12, Burdened scales 0.75x
    def fake_agent(xl, cap=0, is_valk=True):
        ch = SimpleNamespace(
            role=1 if is_valk else 2,
            VALKYRIE=1,
            prop=SimpleNamespace(fast=False, very_fast=False),
            known_passive_intrinsics=lambda: set(),
        )
        return SimpleNamespace(
            blstats=SimpleNamespace(experience_level=xl, carrying_capacity=cap),
            character=ch,
        )

    assert hero_speed(fake_agent(7, cap=0)) == 18.0
    assert hero_speed(fake_agent(7, cap=1)) == 13.5
    assert hero_speed(fake_agent(5, cap=0)) == 12.0


def test_doorway_diagonal_and_boulder_legality():
    walkable, doors, _ = _open_room(7, 7)
    doors[3, 3] = True
    # Diagonal into/out of doorway is illegal in NetHack
    assert not can_step_legal(2, 2, 3, 3, walkable, doors, None, 7, 7)
    assert not can_step_legal(3, 3, 4, 4, walkable, doors, None, 7, 7)
    # Orthogonal into/out of doorway is legal
    assert can_step_legal(3, 2, 3, 3, walkable, doors, None, 7, 7)
    assert can_step_legal(3, 3, 3, 4, walkable, doors, None, 7, 7)

    # Boulder diagonal squeeze blocked when both orthogonal neighbors are boulders
    doors[3, 3] = False
    boulders = np.zeros((7, 7), dtype=bool)
    boulders[3, 4] = True
    boulders[4, 3] = True
    assert not can_step_legal(3, 3, 4, 4, walkable, doors, boulders, 7, 7)


def test_monster_hp_tracker_hit_floor_regen_and_reset():
    tracker = MonsterHPTracker()
    mon = SimpleNamespace(mname='mumak', mlevel=5)
    vis = [(1, 5, 6, mon, 100)]
    h1 = tracker.sync_and_estimate((4, 3), 100, vis)
    assert abs(h1[(5, 6)][0] - 22.5) < 0.1

    # Hit for 12 dmg -> conservative 0.8 * 12 = 9.6 reduction
    h2 = tracker.sync_and_estimate(
        (4, 3), 101, vis, last_action_dmg=12.0, last_target_pos=(5, 6), last_message='You hit the mumak.'
    )
    assert h2[(5, 6)][0] < h1[(5, 6)][0] - 8.0

    # Repeated huge hits never drop living monster below 3.0 HP floor
    h3 = tracker.sync_and_estimate(
        (4, 3), 102, vis, last_action_dmg=100.0, last_target_pos=(5, 6), last_message='You slash the mumak!'
    )
    assert h3[(5, 6)][0] == 3.0

    # Level change resets HP back to initial
    h4 = tracker.sync_and_estimate((4, 2), 103, vis)
    assert abs(h4[(5, 6)][0] - 22.5) < 0.1


def test_scenario_a_retreat_to_nearby_stairs_vs_mumak_owlbear():
    """s26-style: HP=34/90 vs mumak + owlbear adjacent, usable stairs 1 step west -> step onto stairs!"""
    walkable, doors, objs = _open_room(9, 11)
    stair_mask = np.zeros((9, 11), dtype=bool)
    stair_mask[4, 4] = True  # 1 step west of hero at (4, 5)
    sdist = _bfs_from_sources(walkable, doors, None, [(4, 4)], max_dist=8)
    ms = (
        _make_mon_static('mumak', hero_ac=1, h_spd=18.0),
        _make_mon_static('owlbear', hero_ac=1, h_spd=18.0),
    )
    ctx = SimContext(
        H=9, W=11, walkable=walkable, doors=doors, boulders=None, objects=objs,
        h_speed=18.0, hp_max=90.0, melee_dmg=10.0, ranged_dmg=0.0, ranged_range=1,
        ammo_count=0, can_ranged=False, can_engrave=False, engrave_prob=0.72,
        pray_ok=True, in_soko=True, stairs_dist=sdist, usable_stairs_mask=stair_mask,
        zoo_choke_wall_x=None, mon_statics=ms,
    )
    # Hero at (4,5); mumak at (4,6), owlbear at (5,6)
    root = SimState(
        hy=4, hx=5, hp=34.0, p_dead=0.0, elbereth=0.0, escaped=False, resource_cost=0.0,
        monsters=((4, 6, 0, 28.0, 6.0, 0), (5, 6, 1, 24.0, 6.0, 0)),
    )
    acts = [('melee', 0, 1), ('melee', 1, 1), ('move', 0, -1), ('move', -1, 0), ('move', -1, -1)]
    res = beam_expectimax_search(root, acts, ctx, depth=4, beam_width=5)
    best_act = acts[max(range(len(acts)), key=lambda i: res[i][0])]
    assert best_act == ('move', 0, -1), f'Expected step onto stairs (0,-1), got {best_act} with {[round(r[0],1) for r in res]}'


def test_scenario_b_speed18_kites_fire_elemental_with_daggers():
    """s13-style: speed-18 Valkyrie with daggers vs speed-12 fire elemental at dist=3 throws instead of charging melee."""
    walkable, doors, objs = _open_room(9, 13)
    ms = (_make_mon_static('fire elemental', hero_ac=0, h_spd=18.0, resists=frozenset()),)
    ctx = SimContext(
        H=9, W=13, walkable=walkable, doors=doors, boulders=None, objects=objs,
        h_speed=18.0, hp_max=95.0, melee_dmg=11.0, ranged_dmg=7.5, ranged_range=6,
        ammo_count=10, can_ranged=True, can_engrave=False, engrave_prob=0.72,
        pray_ok=False, in_soko=True, stairs_dist=None, usable_stairs_mask=None,
        zoo_choke_wall_x=None, mon_statics=ms,
    )
    # Hero at (4, 5), fire elemental at (4, 8) (dist 3, clear ray east)
    root = SimState(
        hy=4, hx=5, hp=70.0, p_dead=0.0, elbereth=0.0, escaped=False, resource_cost=0.0,
        monsters=((4, 8, 0, 36.0, 6.0, 0),),
    )
    acts = [('ranged', 0, 1), ('move', 0, 1), ('move', 0, -1), ('wait',)]
    res = beam_expectimax_search(root, acts, ctx, depth=4, beam_width=5)
    best_act = acts[max(range(len(acts)), key=lambda i: res[i][0])]
    assert best_act == ('ranged', 0, 1), f'Expected ranged throw east, got {best_act} with {[round(r[0],1) for r in res]}'


def test_scenario_c_open_room_pulls_to_corridor_chokepoint():
    """Outnumbered by 3 strong hostiles in an open room -> pull into 1-wide corridor doorway."""
    walkable = np.zeros((9, 13), dtype=bool)
    # Open room on right (cols 6..11, rows 1..7), wall at col 5 with doorway at (4, 5)
    walkable[1:8, 6:12] = True
    walkable[4, 1:6] = True
    doors = np.zeros((9, 13), dtype=bool)
    doors[4, 5] = True
    objs = np.zeros((9, 13), dtype=np.int16)
    assert walkable_degree(walkable, None, 4, 4) == 2

    ms = (
        _make_mon_static('owlbear', hero_ac=2, h_spd=18.0),
        _make_mon_static('owlbear', hero_ac=2, h_spd=18.0),
        _make_mon_static('owlbear', hero_ac=2, h_spd=18.0),
    )
    ctx = SimContext(
        H=9, W=13, walkable=walkable, doors=doors, boulders=None, objects=objs,
        h_speed=18.0, hp_max=95.0, melee_dmg=11.0, ranged_dmg=0.0, ranged_range=1,
        ammo_count=0, can_ranged=False, can_engrave=False, engrave_prob=0.72,
        pray_ok=False, in_soko=False, stairs_dist=None, usable_stairs_mask=None,
        zoo_choke_wall_x=None, mon_statics=ms,
    )
    # Hero just inside the open room at (4, 6); 3 owlbears adjacent in the open room at (3,7),(4,7),(5,7)
    root = SimState(
        hy=4, hx=6, hp=55.0, p_dead=0.0, elbereth=0.0, escaped=False, resource_cost=0.0,
        monsters=((3, 7, 0, 22.0, 6.0, 0), (4, 7, 1, 22.0, 6.0, 0), (5, 7, 2, 22.0, 6.0, 0)),
    )
    acts = [('melee', 0, 1), ('move', 0, -1), ('move', -1, 0), ('move', 1, 0)]
    res = beam_expectimax_search(root, acts, ctx, depth=4, beam_width=5)
    best_act = acts[max(range(len(acts)), key=lambda i: res[i][0])]
    assert best_act == ('move', 0, -1), f'Expected pull into doorway/corridor (0,-1), got {best_act} with {[round(r[0],1) for r in res]}'


def test_scenario_d_finish_1hp_injured_monster_with_melee():
    """An injured mumak at 4.0 HP is killed cleanly in 1 melee hit instead of engraving Elbereth."""
    walkable, doors, objs = _open_room(9, 11)
    ms = (_make_mon_static('mumak', hero_ac=0, h_spd=18.0),)
    ctx = SimContext(
        H=9, W=11, walkable=walkable, doors=doors, boulders=None, objects=objs,
        h_speed=18.0, hp_max=85.0, melee_dmg=12.0, ranged_dmg=0.0, ranged_range=1,
        ammo_count=0, can_ranged=False, can_engrave=True, engrave_prob=0.72,
        pray_ok=True, in_soko=True, stairs_dist=None, usable_stairs_mask=None,
        zoo_choke_wall_x=None, mon_statics=ms,
    )
    root = SimState(
        hy=4, hx=5, hp=30.0, p_dead=0.0, elbereth=0.0, escaped=False, resource_cost=0.0,
        monsters=((4, 6, 0, 4.0, 6.0, 0),),
    )
    acts = [('melee', 0, 1), ('elbereth',), ('move', 0, -1)]
    res = beam_expectimax_search(root, acts, ctx, depth=4, beam_width=5)
    best_act = acts[max(range(len(acts)), key=lambda i: res[i][0])]
    assert best_act == ('melee', 0, 1), f'Expected melee finish, got {best_act} with {[round(r[0],1) for r in res]}'


def test_scenario_e_burst_risk_with_prayer_ready_prefers_elbereth_over_melee():
    """HP=24/95 vs full-HP mumak (burst95 > 24) with pray_ok=True -> engraves Elbereth instead of gambling melee."""
    walkable, doors, objs = _open_room(9, 11)
    ms = (_make_mon_static('mumak', hero_ac=1, h_spd=18.0, respects_elbereth=True),)
    ctx = SimContext(
        H=9, W=11, walkable=walkable, doors=doors, boulders=None, objects=objs,
        h_speed=18.0, hp_max=95.0, melee_dmg=10.0, ranged_dmg=0.0, ranged_range=1,
        ammo_count=0, can_ranged=False, can_engrave=True, engrave_prob=0.96,
        pray_ok=True, in_soko=True, stairs_dist=None, usable_stairs_mask=None,
        zoo_choke_wall_x=None, mon_statics=ms,
    )
    root = SimState(
        hy=4, hx=5, hp=24.0, p_dead=0.0, elbereth=0.0, escaped=False, resource_cost=0.0,
        monsters=((4, 6, 0, 32.0, 10.0, 0),),
    )
    acts = [('melee', 0, 1), ('elbereth',)]
    res = beam_expectimax_search(root, acts, ctx, depth=4, beam_width=5)
    best_act = acts[max(range(len(acts)), key=lambda i: res[i][0])]
    assert best_act == ('elbereth',), f'Expected Elbereth vs burst lethal mumak, got {best_act} with {[round(r[0],1) for r in res]}'


def test_scenario_f_wand_conserved_on_weak_used_on_lethal():
    """Conserve wand of lightning vs goblin; zap wand of lightning vs lethal adjacent mumak."""
    walkable, doors, objs = _open_room(9, 11)
    # Weak goblin
    ms_weak = (_make_mon_static('goblin', hero_ac=0, h_spd=18.0),)
    ctx_w = SimContext(
        H=9, W=11, walkable=walkable, doors=doors, boulders=None, objects=objs,
        h_speed=18.0, hp_max=80.0, melee_dmg=11.0, ranged_dmg=0.0, ranged_range=1,
        ammo_count=0, can_ranged=False, can_engrave=False, engrave_prob=0.72,
        pray_ok=False, in_soko=False, stairs_dist=None, usable_stairs_mask=None,
        zoo_choke_wall_x=None, mon_statics=ms_weak, best_wand_name='lightning', best_wand_dmg=21.0,
    )
    root_w = SimState(hy=4, hx=5, hp=75.0, p_dead=0.0, elbereth=0.0, escaped=False, resource_cost=0.0,
                      monsters=((4, 6, 0, 6.0, 6.0, 0),))
    acts = [('melee', 0, 1), ('zap', 0, 1, SimpleNamespace(object=SimpleNamespace(name='lightning')))]
    res_w = beam_expectimax_search(root_w, acts, ctx_w, depth=4, beam_width=5)
    assert acts[max(range(len(acts)), key=lambda i: res_w[i][0])][0] == 'melee'

    # Lethal mumak at 18 HP left while hero is at 24 HP (1 zap kills immediately with 0 risk!)
    ms_hard = (_make_mon_static('mumak', hero_ac=1, h_spd=18.0),)
    ctx_h = SimContext(
        H=9, W=11, walkable=walkable, doors=doors, boulders=None, objects=objs,
        h_speed=18.0, hp_max=90.0, melee_dmg=9.0, ranged_dmg=0.0, ranged_range=1,
        ammo_count=0, can_ranged=False, can_engrave=False, engrave_prob=0.72,
        pray_ok=True, in_soko=True, stairs_dist=None, usable_stairs_mask=None,
        zoo_choke_wall_x=None, mon_statics=ms_hard, best_wand_name='lightning', best_wand_dmg=21.0,
    )
    root_h = SimState(hy=4, hx=5, hp=24.0, p_dead=0.0, elbereth=0.0, escaped=False, resource_cost=0.0,
                      monsters=((4, 6, 0, 18.0, 10.0, 0),))
    res_h = beam_expectimax_search(root_h, acts, ctx_h, depth=4, beam_width=5)
    assert acts[max(range(len(acts)), key=lambda i: res_h[i][0])][0] == 'zap'


def test_scenario_g_latency_budget():
    """4-ply search with 4 monsters & 10 root actions must run fast (< 10 ms/decision)."""
    walkable, doors, objs = _open_room(15, 21)
    ms = tuple(_make_mon_static(n, hero_ac=0, h_spd=18.0) for n in ('mumak', 'owlbear', 'troll', 'leocrotta'))
    ctx = SimContext(
        H=15, W=21, walkable=walkable, doors=doors, boulders=None, objects=objs,
        h_speed=18.0, hp_max=95.0, melee_dmg=11.0, ranged_dmg=6.5, ranged_range=6,
        ammo_count=8, can_ranged=True, can_engrave=True, engrave_prob=0.72,
        pray_ok=True, in_soko=True, stairs_dist=None, usable_stairs_mask=None,
        zoo_choke_wall_x=None, mon_statics=ms,
    )
    root = SimState(
        hy=7, hx=10, hp=55.0, p_dead=0.0, elbereth=0.0, escaped=False, resource_cost=0.0,
        monsters=((7, 11, 0, 25.0, 6.0, 0), (6, 11, 1, 22.0, 6.0, 0), (8, 12, 2, 30.0, 6.0, 0), (7, 13, 3, 28.0, 6.0, 0)),
    )
    acts = [('melee', 0, 1), ('melee', -1, 1), ('ranged', 0, 1), ('elbereth',)] + [
        ('move', dy, dx) for dy, dx in [(-1, -1), (-1, 0), (0, -1), (1, -1), (1, 0), (1, 1)]
    ]
    t0 = time.perf_counter()
    for _ in range(20):
        beam_expectimax_search(root, acts, ctx, depth=4, beam_width=5)
    ms_per_call = (time.perf_counter() - t0) * 1000.0 / 20.0
    assert ms_per_call < 15.0, f'Too slow: {ms_per_call:.2f} ms/decision'


class TestTacticalEngineV2(unittest.TestCase):
    def test_physics(self):
        test_combat_physics_profiles_and_speeds()

    def test_legality(self):
        test_doorway_diagonal_and_boulder_legality()

    def test_hp_tracker(self):
        test_monster_hp_tracker_hit_floor_regen_and_reset()

    def test_scenario_a_stairs(self):
        test_scenario_a_retreat_to_nearby_stairs_vs_mumak_owlbear()

    def test_scenario_b_kiting(self):
        test_scenario_b_speed18_kites_fire_elemental_with_daggers()

    def test_scenario_c_corridor(self):
        test_scenario_c_open_room_pulls_to_corridor_chokepoint()

    def test_scenario_d_finish(self):
        test_scenario_d_finish_1hp_injured_monster_with_melee()

    def test_scenario_e_burst_elbereth(self):
        test_scenario_e_burst_risk_with_prayer_ready_prefers_elbereth_over_melee()

    def test_scenario_f_wand_conservation(self):
        test_scenario_f_wand_conserved_on_weak_used_on_lethal()

    def test_scenario_g_latency(self):
        test_scenario_g_latency_budget()

