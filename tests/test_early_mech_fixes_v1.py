"""Unit tests for EARLY_MECH_FIXES_V1 (7 zero-churn source-verified early-level mechanical fixes)."""
import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import nle.nethack as nh

from autoascend import glyph as G
from autoascend import jf_config
from autoascend.agent import Agent
from autoascend.character import Character
from autoascend.combat.fight_heur import decide_what_to_pickup, get_available_actions
from autoascend.dive_logic import DiveLogic
from autoascend.glyph import Hunger, MON
from autoascend.global_logic import GlobalLogic
from autoascend.item.item import Item
from autoascend.level import Level


class TestEarlyMechFixesV1(unittest.TestCase):
    def test_1_bad_tin_blocks_yellow_mold_and_violet_fungi_when_enabled(self):
        ag = object.__new__(Agent)
        ag._observation = {'blstats': {nh.NLE_BL_CONDITION: 0}}
        ag.character = SimpleNamespace(race=2, were_family=lambda: ())  # DWARF
        self.assertTrue(ag._bad_tin('It smells like yellow molds. Eat it? [yn] (n)'))
        self.assertTrue(ag._bad_tin('It smells like violet fungi. Eat it? [yn] (n)'))
        self.assertFalse(ag._bad_tin('It smells like foxes. Eat it? [yn] (n)'))
        with mock.patch.object(jf_config, 'EARLY_MECH_FIXES_V1', False):
            self.assertFalse(ag._bad_tin('It smells like yellow molds. Eat it? [yn] (n)'))

    def test_2_leave_minetown_hallucinating_does_not_leave_elbereth_or_ping_pong_main_dungeon(self):
        lv = SimpleNamespace(
            dungeon_number=Level.DUNGEONS_OF_DOOM,
            level_number=2,
            key=lambda: (0, 2),
            objects=np.zeros((21, 79), dtype=np.int16),
            shop=np.zeros((21, 79), dtype=bool),
            shop_interior=np.zeros((21, 79), dtype=bool),
            altars={(5, 5)},
        )
        ag = SimpleNamespace(
            current_level=lambda: lv,
            global_logic=SimpleNamespace(minetown_level=None),
            character=SimpleNamespace(prop=SimpleNamespace(hallu=True)),
            blstats=SimpleNamespace(y=10, x=10, hitpoints=50, max_hitpoints=50, time=5000),
            inventory=SimpleNamespace(engraving_below_me='Elbereth'),
        )
        dl = object.__new__(DiveLogic)
        dl.agent = ag
        self.assertFalse(dl.leave_minetown_hallucinating().check_condition())
        ag.inventory.engraving_below_me = ''
        dl._hallu_left_levels = {(0, 2)}
        self.assertFalse(dl.leave_minetown_hallucinating().check_condition())

    def test_3_conflict_ring_off_removes_identified_levitation_ring_on_safe_floor(self):
        objs = np.zeros((21, 79), dtype=np.int16)
        objs[13, 6] = next(iter(G.G.STAIR_DOWN))
        lv = SimpleNamespace(
            dungeon_number=Level.DUNGEONS_OF_DOOM,
            key=lambda: (0, 1),
            objects=objs,
            shop=np.zeros((21, 79), dtype=bool),
            altars=set(),
        )
        lev = SimpleNamespace(
            category=nh.RING_CLASS,
            equipped=True,
            status=Item.UNCURSED,
            is_unambiguous=lambda: True,
            object=SimpleNamespace(name='levitation'),
            objs=[SimpleNamespace(name='levitation')],
            glyphs=[2222],
            text='an uncursed ring of levitation (on right hand)',
        )
        ag = SimpleNamespace(
            env=SimpleNamespace(debug_log=lambda *a, **kw: contextlib.nullcontext()),
            current_level=lambda: lv,
            blstats=SimpleNamespace(y=13, x=6, depth=1, time=17042),
            character=SimpleNamespace(prop=SimpleNamespace(polymorph=False, hallu=False)),
            inventory=SimpleNamespace(items=[lev]),
            monster_tracker=SimpleNamespace(peaceful_monster_mask=np.zeros((21, 79), dtype=bool)),
            glyphs=np.zeros((21, 79), dtype=np.int16),
            message='',
        )
        gl = object.__new__(GlobalLogic)
        gl.agent = ag
        gl._ring_trial = None
        gl._ring_rejected = set()
        gl._ring_access_blocked = lambda _r: False
        removed = []
        gl._remove_ring = lambda r, reason: (removed.append((r, reason)) or True)
        strat = gl.conflict_ring_off()
        self.assertTrue(strat.check_condition())
        strat.run()
        self.assertEqual(len(removed), 1)
        self.assertIs(removed[0][0], lev)
        self.assertIn(2222, gl._ring_rejected)
        objs[13, 6] = next(iter(G.G.TRAPS))
        self.assertFalse(gl.conflict_ring_off().check_condition())

    def test_4_conflict_ring_off_removes_stale_unidentified_ring_near_shop_or_temple_not_empty_altar(self):
        lv = SimpleNamespace(
            key=lambda: (0, 9),
            shop=np.zeros((21, 79), dtype=bool),
            altars={(8, 12)},
        )
        ring = SimpleNamespace(
            category=nh.RING_CLASS,
            equipped=True,
            status=Item.UNCURSED,
            is_unambiguous=lambda: False,
            objs=[SimpleNamespace(name='conflict'), SimpleNamespace(name='adornment')],
            glyphs=[1234],
            text='an uncursed agate ring (on right hand)',
        )
        ag = SimpleNamespace(
            env=SimpleNamespace(debug_log=lambda *a, **kw: contextlib.nullcontext()),
            current_level=lambda: lv,
            blstats=SimpleNamespace(y=8, x=10, time=5368),
            inventory=SimpleNamespace(items=[ring]),
            get_visible_monsters=lambda: [],
            monster_tracker=SimpleNamespace(peaceful_monster_mask=np.zeros((21, 79), dtype=bool)),
            glyphs=np.zeros((21, 79), dtype=np.int16),
            message='',
        )
        gl = object.__new__(GlobalLogic)
        gl.agent = ag
        gl._ring_trial = None
        gl._ring_trial_t = 3503
        removed = []
        gl._remove_ring = lambda r, reason: removed.append((r, reason))
        # Empty dungeon altar (no priest seen) -> MUST NOT churn ring
        self.assertFalse(gl.conflict_ring_off().check_condition())
        # Real temple (peaceful priest on peaceful_monster_mask even when get_visible_monsters() == [])
        pm = np.zeros((21, 79), dtype=bool)
        pm[8, 12] = True
        ag.monster_tracker = SimpleNamespace(peaceful_monster_mask=pm)
        ag.glyphs[8, 12] = MON.from_name('aligned priest')
        strat = gl.conflict_ring_off()
        self.assertTrue(strat.check_condition())
        strat.run()
        self.assertEqual(len(removed), 1)
        self.assertIs(removed[0][0], ring)
        self.assertIn((0, 9), gl._priest_levels)

    def test_5_decide_what_to_pickup_skips_unreachable_pit_tile(self):
        ag = object.__new__(Agent)
        ag.blstats = SimpleNamespace(time=16736, carrying_capacity=0, hunger_state=Hunger.NOT_HUNGRY)
        ag.inventory = SimpleNamespace(
            _here=lambda: (0, 7, 14, 22),
            unreachable_items_until={(0, 7, 14, 22): 17036},
            items_below_me=[SimpleNamespace(is_thrown_projectile=lambda: True, shop_status=Item.NOT_SHOP)],
        )
        self.assertEqual(decide_what_to_pickup(ag), [])

    def test_6_passive_melee_hard_veto_blocks_lethal_acid_blob_attack(self):
        blob = SimpleNamespace(mname='acid blob', mlet='b', difficulty=1, mmove=3)

        class EmptyItems(list):
            main_hand = None
            off_hand = None
            gloves = None
            boots = None

        ag = SimpleNamespace(
            blstats=SimpleNamespace(y=16, x=22, hitpoints=6, max_hitpoints=63, time=17590, carrying_capacity=0, hunger_state=Hunger.NOT_HUNGRY, experience_level=7, prop_mask=0),
            character=SimpleNamespace(prop=SimpleNamespace(blind=False, hallu=False, polymorph=False), role=0),
            current_level=lambda: SimpleNamespace(
                dungeon_number=Level.DUNGEONS_OF_DOOM, key=lambda: (0, 3),
                walkable=np.ones((21, 79), dtype=bool), objects=np.zeros((21, 79), dtype=np.int16),
            ),
            global_logic=SimpleNamespace(dive=SimpleNamespace(
                _melee_ignores_elbereth=lambda _m: False,
                shot_recently=lambda: False,
                pyrolisk_gaze_exposed=lambda: False,
                pet_seen={},
            )),
            inventory=SimpleNamespace(
                items=EmptyItems(),
                items_below_me=[],
                engraving_below_me='',
                get_best_ranged_set=lambda *a, **kw: (None, None),
                _here=lambda: (0, 3, 16, 22),
                unreachable_items_until={},
            ),
            monster_tracker=SimpleNamespace(
                monster_mask=np.zeros((21, 79), dtype=bool),
                peaceful_monster_mask=np.zeros((21, 79), dtype=bool),
            ),
            glyphs=np.zeros((21, 79), dtype=np.int16),
            elbereth_blocked=lambda: True,
            can_engrave=lambda: False,
            hands_welded=lambda: False,
            losing_fight=lambda: True,
            _mobile_hostile_adjacent=lambda radius=1: False,
            _forbidden_engrave_position=None,
            message='',
            log=lambda _m: None,
        )
        acts = get_available_actions(ag, [(1, 17, 23, blob, 0)])
        self.assertFalse(any(a[1][0] in ('melee', 'kick') for a in acts))
        ag.blstats.hitpoints = 30
        acts2 = get_available_actions(ag, [(1, 17, 23, blob, 0)])
        self.assertTrue(any(a[1][0] in ('melee', 'kick') for a in acts2))

    def test_7_friday13_luck_decay_window_and_poly_hp_buffer(self):
        ag = object.__new__(Agent)
        ag.blstats = SimpleNamespace(time=599)
        ag.last_prayer_turn = None
        ag.prayer_failed = False
        ag.prayer_hold_until = -1
        ag._luck_penalty_until = -1
        ag._public_divine_anger = False
        ag._friday13_unluck = True
        ag._friday13_luck_safe_until = 600
        ag._prayer_timeout_zero_turn = None
        ag.inventory = SimpleNamespace(items=[])
        ag.current_level = lambda: SimpleNamespace(dungeon_number=0)
        self.assertTrue(ag.is_safe_to_pray(900))
        ag.blstats.time = 828
        self.assertFalse(ag.is_safe_to_pray(900))
        self.assertTrue(ag.is_safe_to_pray(900, certain_death=True))

        ch = object.__new__(Character)
        ch.prop = SimpleNamespace(polymorph=True)
        ch.hp_before_poly = (7, 61)
        self.assertTrue(ch.poly_hp_is_buffer())
        ch.hp_before_poly = (3, 61)
        self.assertFalse(ch.poly_hp_is_buffer())


if __name__ == '__main__':
    unittest.main()
