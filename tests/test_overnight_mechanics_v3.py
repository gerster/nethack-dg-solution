"""Unit tests for Overnight Mechanics Sprint v3 promoted fixes and runner telemetry."""
from types import SimpleNamespace
import contextlib
import sys
import unittest
from unittest import mock
from pathlib import Path

import nle.nethack as nh
import numpy as np

from autoascend import jf_config
from autoascend.agent import Agent
from autoascend.character import Character
from autoascend.combat import fight_heur
from autoascend.combat.soko_lightning_retreat import LightningRetreat, _ready as ray_ready
from autoascend.dive_logic import DiveLogic
from autoascend.global_logic import GlobalLogic
from autoascend.glyph import G, Hunger
from autoascend.item.item import Item
from autoascend.level import Level


class _MockLevel:
    def __init__(self, dnum=Level.SOKOBAN, dlevel=2, H=21, W=79):
        self.dungeon_number = dnum
        self.level_number = dlevel
        self.objects = np.full((H, W), -1, dtype=np.int32)
        self.walkable = np.ones((H, W), dtype=bool)
        self.shop = np.zeros((H, W), dtype=bool)
        self.intact_doors = np.zeros((H, W), dtype=bool)
        self.forbidden = np.zeros((H, W), dtype=bool)
        self.forbidden_until = np.zeros((H, W), dtype=np.int32)
        self.petrify_until = np.zeros((H, W), dtype=np.int32)
        self.visited = np.ones((H, W), dtype=bool)

    def key(self):
        return (self.dungeon_number, self.level_number)


def _make_item(text, *, category=nh.ARMOR_CLASS, status=Item.UNCURSED,
               shop_status=Item.NOT_SHOP, equipped=False, name=None,
               is_corpse=False, is_armor=False, is_weapon=False, is_wand=False,
               unambig=True, dmg_bonus=None):
    obj = SimpleNamespace(name=name or text)
    return SimpleNamespace(
        text=text,
        category=category,
        status=status,
        shop_status=shop_status,
        equipped=equipped,
        object=obj,
        objs=[obj] if unambig else [],
        dmg_bonus=dmg_bonus,
        is_unambiguous=lambda: unambig,
        is_corpse=lambda: is_corpse,
        is_armor=lambda: is_armor,
        is_weapon=lambda: is_weapon,
        is_wand=lambda: is_wand,
        has_known_empty_charges=lambda: False,
        can_be_dropped_from_inventory=lambda: True,
    )


def _make_char(agent):
    ch = Character.__new__(Character)
    ch.agent = agent
    ch.is_lycanthrope = False
    ch.lycanthrope_kind = None
    ch._was_polymorphed = False
    ch._history_seen = 0
    ch.prop = SimpleNamespace(polymorph=False, blind=False, hallu=False, confusion=False, stun=False)
    ch._track_passive_history = lambda: None
    ch._track_teleport = lambda msg: None
    ch._track_telepathy = lambda msg: None
    return ch


class TestOvernightMechanicsV3(unittest.TestCase):
    def test_promoted_flags_enabled_by_default(self):
        for name in (
            'SHOP_SAFE_LYCAN_V1',
            'FIND_SOKO_ORACLE_FIX_V1',
            'EXCAL_DOORSTEP_FIX_V1',
            'SOKO_RAY_COVER_ALL_FLOORS_V1',
            'SOKO_GEAR_AND_COCKATRICE_V1',
            'SOKO_DROP_ELIM_V12_CLEAN',
        ):
            self.assertTrue(getattr(jf_config, name), f'{name} should default to True')

    def test_shop_safe_lycan_records_were_pile_and_excludes_shop_items_in_were_refetch(self):
        lv = _MockLevel(dnum=Level.DUNGEONS_OF_DOOM, dlevel=3)
        ag = SimpleNamespace(
            blstats=SimpleNamespace(y=10, x=20, time=500, hitpoints=40, max_hitpoints=50, armor_class=10),
            current_level=lambda: lv,
            _message_history=[],
            message='You turn into a wererat!',
            log=lambda *a, **k: None,
        )
        ch = _make_char(ag)
        ch.update()
        self.assertTrue(ch.is_lycanthrope)
        self.assertEqual(len(ag._were_piles), 1)
        self.assertEqual(ag._were_piles[0][:4], (Level.DUNGEONS_OF_DOOM, 3, 10, 20))

        # Verify were_refetch strictly excludes FOR_SALE and UNPAID items
        own_mail = _make_item('uncursed dwarvish mithril-coat', is_armor=True, shop_status=Item.NOT_SHOP)
        shop_helm = _make_item('helm of brilliance (for sale, 200 zorkmids)', is_armor=True, shop_status=Item.FOR_SALE)
        unpaid_ring = _make_item('ring of protection (unpaid, 150 zorkmids)', category=nh.RING_CLASS, shop_status=Item.UNPAID)
        picked = []
        dis = np.zeros((21, 79), dtype=np.int32)
        ag2 = Agent.__new__(Agent)
        ag2.env = SimpleNamespace(debug_log=lambda *a, **k: contextlib.nullcontext())
        ag2.blstats = SimpleNamespace(y=10, x=20, time=520, hitpoints=40, max_hitpoints=50, armor_class=10)
        ag2.character = SimpleNamespace(prop=SimpleNamespace(polymorph=False, blind=False, stun=False, confusion=False))
        ag2._were_piles = [(Level.DUNGEONS_OF_DOOM, 3, 10, 20, 500)]
        ag2.current_level = lambda: lv
        ag2.glyphs = np.zeros((21, 79), dtype=np.int32)
        ag2.bfs = lambda: dis
        ag2._mobile_hostile_adjacent = lambda r=2: False
        ag2.log = lambda *a, **k: None
        ag2.inventory = SimpleNamespace(
            items=SimpleNamespace(main_hand=None),
            items_below_me=[own_mail, shop_helm, unpaid_ring],
            unreachable_items_until={},
            get_items_below_me=lambda: None,
            pickup=lambda items: (picked.extend(items), ag2.inventory.items_below_me.remove(own_mail)),
            get_best_melee_weapon=lambda: None,
            wear_best_stuff=lambda: SimpleNamespace(run=lambda: None),
        )
        with mock.patch.object(jf_config, 'SHOP_SAFE_LYCAN_V1', True):
            self.assertTrue(ag2.were_refetch().check_condition())
            ag2.were_refetch().run()
        self.assertEqual(picked, [own_mail])
        # Pile should be removed because remaining items are FOR_SALE/UNPAID only!
        self.assertEqual(ag2._were_piles, [])

    def test_shop_safe_naked_combat_recovery_excludes_shop_items_and_accepts_dagger(self):
        lv = _MockLevel(dnum=Level.DUNGEONS_OF_DOOM, dlevel=2)
        dagger = _make_item('a +0 dagger', category=nh.WEAPON_CLASS, equipped=True, name='dagger', is_weapon=True)
        own_sword = _make_item('a +1 long sword', category=nh.WEAPON_CLASS, shop_status=Item.NOT_SHOP, is_weapon=True)
        shop_cloak = _make_item('cloak of protection (for sale, 100 zorkmids)', is_armor=True, shop_status=Item.FOR_SALE)
        picked = []
        dis = np.zeros((21, 79), dtype=np.int32)
        ag = Agent.__new__(Agent)
        ag.env = SimpleNamespace(debug_log=lambda *a, **k: contextlib.nullcontext())
        ag.blstats = SimpleNamespace(y=10, x=20, time=600, hitpoints=45, max_hitpoints=50, armor_class=10)
        ag.character = SimpleNamespace(prop=SimpleNamespace(polymorph=False, blind=False, stun=False, confusion=False))
        ag._were_piles = [(Level.DUNGEONS_OF_DOOM, 2, 10, 20, 580)]
        ag.current_level = lambda: lv
        ag.bfs = lambda: dis
        ag._critically_low_hp = lambda: False
        ag._mobile_hostile_adjacent = lambda r=2: True
        ag.get_visible_monsters = lambda: []
        ag.monster_tracker = SimpleNamespace(peaceful_monster_mask=np.zeros((21, 79), dtype=bool))
        ag.log = lambda *a, **k: None
        ag.inventory = SimpleNamespace(
            items=SimpleNamespace(main_hand=dagger),
            items_below_me=[own_sword, shop_cloak],
            unreachable_items_until={},
            get_items_below_me=lambda: None,
            pickup=lambda items: picked.extend(items),
            get_best_melee_weapon=lambda: None,
        )
        with mock.patch.object(jf_config, 'SHOP_SAFE_LYCAN_V1', True):
            self.assertTrue(ag.naked_combat_recovery().check_condition())
            ag.naked_combat_recovery().run()
        self.assertEqual(picked, [own_sword])

    def test_friday13_unluck_disables_faint_guard_idle_hold_without_luckstone(self):
        lv = _MockLevel(dnum=Level.DUNGEONS_OF_DOOM, dlevel=1)
        ag = SimpleNamespace(
            blstats=SimpleNamespace(hunger_state=Hunger.FAINTING, time=1500, hitpoints=40, max_hitpoints=50),
            prayer_failed=False,
            _friday13_unluck=True,
            current_level=lambda: lv,
            character=SimpleNamespace(prop=SimpleNamespace(blind=False)),
            edible_carried_food=lambda: [],
            inventory=SimpleNamespace(items=[]),
            glyphs=np.zeros((21, 79), dtype=np.int32),
        )
        dive = DiveLogic.__new__(DiveLogic)
        dive.agent = ag
        dive.diving = False
        dive.rescue = False
        dive.digging_tool = lambda: None
        with mock.patch.object(jf_config, 'SHOP_SAFE_LYCAN_V1', True), \
             mock.patch.object(jf_config, 'FAINT_GUARD', True):
            self.assertFalse(dive.faint_guard().check_condition())

    def test_excal_doorstep_fix_allows_welded_cursed_long_sword_with_pick(self):
        ls = _make_item('a cursed +0 long sword', category=nh.WEAPON_CLASS, status=Item.CURSED, equipped=True, name='long sword', is_weapon=True)
        gl = GlobalLogic.__new__(GlobalLogic)
        gl._doorstep_excal_active = True
        gl._excalibur_swords = lambda: [ls]
        gl.dive = SimpleNamespace(digging_tool=lambda: object(), _demon_vigil_until=-1)
        gl.agent = SimpleNamespace(
            blstats=SimpleNamespace(experience_level=8, hitpoints=70, max_hitpoints=80, hunger_state=Hunger.NOT_HUNGRY, time=5000),
            character=SimpleNamespace(alignment=1, prop=SimpleNamespace(polymorph=False, blind=False, confusion=False, hallu=False, stun=False)),
            hands_welded=lambda: True,
            inventory=SimpleNamespace(items=SimpleNamespace(main_hand=ls)),
            hostile_near=lambda r=1: False,
            prayer_failed=False,
            is_safe_to_pray=lambda g=500: True,
        )
        with mock.patch.object(jf_config, 'NO_DIP_WITH_TOOL', True), \
             mock.patch.object(jf_config, 'SOKO_DOORSTEP_EXCAL_V2', False), \
             mock.patch.object(jf_config, 'EXCAL_DOORSTEP_FIX_V1', True):
            self.assertTrue(gl._safe_to_dip())
        with mock.patch.object(jf_config, 'NO_DIP_WITH_TOOL', True), \
             mock.patch.object(jf_config, 'SOKO_DOORSTEP_EXCAL_V2', False), \
             mock.patch.object(jf_config, 'EXCAL_DOORSTEP_FIX_V1', False):
            self.assertFalse(gl._safe_to_dip())

    def test_soko_ray_cover_all_floors_reacts_on_4_3_and_blind_fallback(self):
        lr = LightningRetreat()
        bl = np.zeros(27, dtype=np.int64)
        bl[nh.NLE_BL_X] = 30
        bl[nh.NLE_BL_Y] = 10
        bl[nh.NLE_BL_TIME] = 100
        bl[nh.NLE_BL_DNUM] = Level.SOKOBAN
        bl[nh.NLE_BL_DLEVEL] = 3
        bl[nh.NLE_BL_CONDITION] = nh.BL_MASK_BLIND
        obs = {'blstats': bl, 'message': np.frombuffer(b'The bolt of lightning whizzes by you!', dtype=np.uint8)}
        with mock.patch.object(jf_config, 'SOKO_RAY_COVER_ALL_FLOORS_V1', True):
            lr.observe(obs)
            self.assertEqual(lr.hit, (100, (10, 30)))
            lv = _MockLevel(dnum=Level.SOKOBAN, dlevel=3)
            ag = SimpleNamespace(
                blstats=SimpleNamespace(y=10, x=30, time=100),
                last_observation=obs,
                current_level=lambda: lv,
                character=SimpleNamespace(prop=SimpleNamespace(blind=True, hallu=False, confusion=False, stun=False, polymorph=False)),
                monster_tracker=SimpleNamespace(monster_mask=np.zeros((21, 79), dtype=bool), peaceful_monster_mask=np.zeros((21, 79), dtype=bool)),
                glyphs=np.zeros((21, 79), dtype=np.int32),
                get_visible_monsters=lambda: [],
                hostile_near=lambda r=1: True,
                env=SimpleNamespace(native_interface_enabled=False),
                _blind_ray_failed_sq=(9, 30),
            )
            self.assertTrue(ray_ready(ag))
            route = lr.route(ag)
            self.assertEqual(len(route), 1)
            self.assertNotEqual(route[0], (9, 30))

    def test_soko_cockatrice_corpse_wielder_avoids_melee_and_prefers_elbereth(self):
        lv = _MockLevel(dnum=Level.SOKOBAN, dlevel=1)
        ag = SimpleNamespace(
            blstats=SimpleNamespace(y=10, x=20, time=2000, hitpoints=60, max_hitpoints=80, prop_mask=0),
            current_level=lambda: lv,
            _message_history=[],
            message='The soldier ant wields a cockatrice corpse!',
            character=SimpleNamespace(prop=SimpleNamespace(blind=False, hallu=False, confusion=False, stun=False, polymorph=False)),
            inventory=SimpleNamespace(
                engraving_below_me='',
                items=SimpleNamespace(main_hand=None, gloves=None),
            ),
            elbereth_blocked=lambda: False,
            can_engrave=lambda: True,
            hands_welded=lambda: False,
            _forbidden_engrave_position=None,
            global_logic=SimpleNamespace(dive=SimpleNamespace(
                _melee_ignores_elbereth=lambda m: False,
                shot_recently=lambda: False,
                pyrolisk_gaze_exposed=lambda: False,
            )),
            log=lambda *a, **k: None,
        )
        ch = _make_char(ag)
        with mock.patch.object(jf_config, 'SOKO_GEAR_AND_COCKATRICE_V1', True):
            ch.update()
            self.assertIsNotNone(getattr(ag, '_c_corpse_wielder', None))
            mon = SimpleNamespace(mname='soldier ant', mmove=18, mlevel=3, mr=0, mflags1=0, mflags2=0, mflags3=0, attacks=[])
            m_entry = (0, 10, 21, mon, 0)
            self.assertTrue(fight_heur._is_cockatrice_corpse_wielder(ag, mon))
            self.assertLess(fight_heur.melee_monster_priority(ag, [m_entry], m_entry), -100)
            elb = fight_heur.elbereth_action(ag, [m_entry])
            self.assertEqual(elb, [(45.0, ('elbereth',))])

    def test_soko_nymph_kill_queues_adjacent_non_boulder_piles(self):
        lv = _MockLevel(dnum=Level.SOKOBAN, dlevel=3)
        glyphs = np.zeros((21, 79), dtype=np.int32)
        obj_g = nh.GLYPH_OBJ_OFF + 1
        boulder_g = next(iter(G.BOULDER))
        glyphs[10, 21] = obj_g
        glyphs[10, 19] = boulder_g
        ag = SimpleNamespace(
            blstats=SimpleNamespace(y=10, x=20, time=3000, hitpoints=60, max_hitpoints=80),
            current_level=lambda: lv,
            glyphs=glyphs,
            _message_history=[],
            message='The wood nymph stole your +1 Excalibur!',
            log=lambda *a, **k: None,
        )
        ch = _make_char(ag)
        with mock.patch.object(jf_config, 'SOKO_GEAR_AND_COCKATRICE_V1', True):
            ch.update()
            ag.message = 'You kill the wood nymph!'
            ch.update()
        coords = [(p[2], p[3]) for p in getattr(ag, '_were_piles', [])]
        self.assertIn((10, 21), coords)
        self.assertNotIn((10, 19), coords)

    def test_soko_drop_elim_v12_clean_protects_excalibur_from_feye_junk(self):
        lv = _MockLevel(dnum=Level.SOKOBAN, dlevel=2)
        excal = _make_item('a blessed rustproof +1 Excalibur', category=nh.WEAPON_CLASS, is_weapon=True, name='long sword', dmg_bonus=1)
        dagger = _make_item('an uncursed +0 dagger', category=nh.WEAPON_CLASS, is_weapon=True, name='dagger')
        ag = SimpleNamespace(
            current_level=lambda: lv,
            inventory=SimpleNamespace(items=[excal, dagger]),
            log=lambda *a, **k: None,
        )
        with mock.patch.object(jf_config, 'SOKO_DROP_ELIM_V12_CLEAN', True), \
             mock.patch.object(jf_config, 'PROTECT_EXCALIBUR_JUNK_V1', False), \
             mock.patch.object(jf_config, 'P35_WAVE_A_V1', False):
            self.assertIs(Agent._feye_junk(ag), dagger)

    def test_soko_drop_elim_v12_clean_bt_cap_raises_to_6_with_pick(self):
        gl = SimpleNamespace(
            agent=SimpleNamespace(inventory=object()),
            _soko_bt_plan_path=lambda: ([(5, 5)], 5),
            _bt_pick=lambda: object(),
        )
        with mock.patch.object(jf_config, 'SOKO_DROP_ELIM_V12_CLEAN', False):
            self.assertIsNone(GlobalLogic._soko_bt_min_boulders(gl))
        with mock.patch.object(jf_config, 'SOKO_DROP_ELIM_V12_CLEAN', True):
            self.assertEqual(GlobalLogic._soko_bt_min_boulders(gl), 5)

    def test_runner_tracks_last_alive_blstats_and_d123_turns(self):
        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from scripts.tactical_value.fast_soko_runner import DirectNLEAdapter

        bl0 = np.zeros(27, dtype=np.int64)
        bl0[10] = 20; bl0[11] = 20; bl0[16] = 4; bl0[18] = 1; bl0[20] = 1; bl0[21] = 1; bl0[23] = 0; bl0[24] = 1
        bl1 = bl0.copy()
        bl1[10] = 5; bl1[16] = 9; bl1[20] = 500; bl1[21] = 5; bl1[22] = 3; bl1[24] = 2
        bl_dead = np.zeros(27, dtype=np.int64)

        steps_data = [
            ({'blstats': bl1}, 0.0, False, False, {}),
            ({'blstats': bl_dead}, 0.0, True, False, {'end_status': '1'}),
        ]

        class _FakeEnv:
            def __init__(self):
                self._i = 0
            def step(self, idx):
                out = steps_data[self._i]
                self._i += 1
                return out

        ad = DirectNLEAdapter(_FakeEnv(), {'blstats': bl0}, None, seed=1, max_steps=100)
        ad.step(nh.ACTIONS[0])
        self.assertEqual(ad.d123_turns, 499)
        try:
            ad.step(nh.ACTIONS[0])
        except Exception:
            pass
        self.assertEqual(int(ad.last_obs['blstats'][11]), 0)
        self.assertEqual(int(ad.last_alive_bl[11]), 20)
        self.assertEqual(int(ad.last_alive_bl[16]), 9)
        self.assertEqual(int(ad.last_alive_bl[21]), 5)
        self.assertEqual(int(ad.last_alive_bl[22]), 3)


if __name__ == '__main__':
    unittest.main()
