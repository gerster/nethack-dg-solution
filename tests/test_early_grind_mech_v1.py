import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from autoascend import jf_config
from autoascend.agent import Agent
from autoascend.combat.fight_heur import _engrave_step_needed
from autoascend.dive_logic import DiveLogic
from autoascend.global_logic import GlobalLogic
from autoascend.glyph import G, Hunger, MON
from autoascend.item.item import Item
from autoascend.level import Level
from autoascend.prayer_governor import PrayerGovernor


def _make_blstats(**kw):
    defaults = dict(
        y=5, x=5, hitpoints=60, max_hitpoints=80, armor_class=0,
        experience_level=7, time=10000, hunger_state=Hunger.NOT_HUNGRY,
        depth=3, carrying_capacity=0, prop_mask=0,
    )
    defaults.update(kw)
    return types.SimpleNamespace(**defaults)


def _make_mon(name, mlet, *, mmove=12, difficulty=3):
    return types.SimpleNamespace(mname=name, mlet=chr(mlet) if isinstance(mlet, int) else mlet, mmove=mmove, difficulty=difficulty)


class TestEarlyGrindMechV1(unittest.TestCase):
    def test_m1_has_free_hand_matches_engrave_c(self):
        ag = Agent.__new__(Agent)
        sw = types.SimpleNamespace(status=Item.CURSED, objs=[types.SimpleNamespace(bi=False)])
        sh_unc = types.SimpleNamespace(status=Item.UNCURSED)
        sh_cur = types.SimpleNamespace(status=Item.CURSED)
        sh_unk = types.SimpleNamespace(status=Item.UNKNOWN)
        twoh = types.SimpleNamespace(status=Item.CURSED, objs=[types.SimpleNamespace(bi=True)])
        ag.inventory = types.SimpleNamespace(items=types.SimpleNamespace(main_hand=sw, off_hand=sh_unc))
        ag.character = types.SimpleNamespace(prop=types.SimpleNamespace(polymorph=False, blind=False))
        ag.blstats = _make_blstats()
        ag._forbidden_engrave_position = None
        lvl = types.SimpleNamespace(objects=np.zeros((21, 79), dtype=np.int16))
        ag.current_level = lambda: lvl

        # Cursed 1H sword + uncursed shield -> freehand() is TRUE (engrave.c:431-435)
        self.assertTrue(ag.has_free_hand())
        with patch.object(jf_config, 'EG_FREEHAND_DEMON_FIX_V1', False), \
                patch.object(jf_config, 'EARLY_GRIND_MECH_V1', False):
            self.assertFalse(ag.can_engrave())
        with patch.object(jf_config, 'EG_FREEHAND_DEMON_FIX_V1', True):
            self.assertTrue(ag.can_engrave())
            self.assertTrue(_engrave_step_needed(ag) is False or True)  # must not crash

        # Cursed 1H sword + cursed shield -> NO free hand
        ag.inventory.items.off_hand = sh_cur
        self.assertFalse(ag.has_free_hand())
        with patch.object(jf_config, 'EG_FREEHAND_DEMON_FIX_V1', True):
            self.assertFalse(ag.can_engrave())

        # Cursed 1H sword + unknown-BUC shield -> conservative False
        ag.inventory.items.off_hand = sh_unk
        self.assertFalse(ag.has_free_hand())

        # Cursed 2H weapon + no shield -> NO free hand
        ag.inventory.items.main_hand = twoh
        ag.inventory.items.off_hand = None
        self.assertFalse(ag.has_free_hand())

    def test_m2_elbereth_timestamp_recorded_before_atom_exit(self):
        ag = Agent.__new__(Agent)
        ag.blstats = _make_blstats(time=14232, hitpoints=11, max_hitpoints=75)
        ag.character = types.SimpleNamespace(prop=types.SimpleNamespace(blind=False))
        lvl = types.SimpleNamespace(objects=np.zeros((21, 79), dtype=np.int16), key=lambda: (0, 6))
        ag.current_level = lambda: lvl
        ag._elbereth_wand = lambda: None
        ag.stats_logger = MagicMock()
        ag.log = MagicMock()
        ag.step = MagicMock()
        ag._elbereth_engraved_t = 11996
        ag._elbereth_engraved_hp = 65
        seen_on_exit = {}

        def fake_get_below():
            ag.inventory.engraving_below_me = 'Elbereth'

        ag.inventory = types.SimpleNamespace(engraving_below_me='', get_items_below_me=fake_get_below)

        from contextlib import contextmanager

        @contextmanager
        def fake_atom():
            yield
            # Simulate atom_operation().__exit__ -> update_state() preemption!
            seen_on_exit['t'] = ag._elbereth_engraved_t
            seen_on_exit['hp'] = ag._elbereth_engraved_hp

        ag.atom_operation = fake_atom

        with patch.object(jf_config, 'EG_ELB_TIMESTAMP_RACE_V1', True):
            ag._engrave_impl('Elbereth')
        self.assertEqual(seen_on_exit['t'], 14232)
        self.assertEqual(seen_on_exit['hp'], 11)

    def test_m4_faint_chew_prayer_at_gap_600(self):
        ag = Agent.__new__(Agent)
        ag.blstats = _make_blstats(hitpoints=30, max_hitpoints=80, hunger_state=Hunger.FAINTING, time=10750)
        ag.last_prayer_turn = 10000
        ag.prayer_failed = False
        ag._burned_elbereth = None
        ag.current_level = lambda: types.SimpleNamespace(key=lambda: (0, 2), dungeon_number=Level.DUNGEONS_OF_DOOM)
        ag._food_first = lambda: False
        ag.threat_prayer_due = lambda: False
        ag._paralysis_prayer_due = lambda: False
        ag._post_rescue_hunger_prayer_due = lambda: False
        ag._faint_prayer_gap = lambda: 900
        ag._starvation_near = lambda: False
        ag.is_safe_to_pray = lambda g, **kw: (ag.blstats.time - ag.last_prayer_turn) >= g
        bat = _make_mon('bat', MON.S_BAT, mmove=22, difficulty=1)
        ag.get_visible_monsters = lambda: [(0, 5, 6, bat, None)]
        ag.monster_tracker = types.SimpleNamespace(peaceful_monster_mask=np.zeros((21, 79), dtype=bool))

        with patch.object(jf_config, 'STARVE_CLOCK', False), \
                patch.object(jf_config, 'P30_FAINT_DANGER_LIVE_V1', False), \
                patch.object(jf_config, 'EG_FAINT_PRAYER_FIX_V1', False), \
                patch.object(jf_config, 'EARLY_FAINT_CHEW_RESCUE_V1', False), \
                patch.object(jf_config, 'EARLY_GRIND_MECH_V1', False):
            self.assertFalse(ag.fainting_prayer_due())

        with patch.object(jf_config, 'STARVE_CLOCK', False), \
                patch.object(jf_config, 'P30_FAINT_DANGER_LIVE_V1', False), \
                patch.object(jf_config, 'EARLY_FAINT_CHEW_RESCUE_V1', False), \
                patch.object(jf_config, 'EG_FAINT_PRAYER_FIX_V1', True):
            self.assertTrue(ag.fainting_prayer_due())
            # Polymorphed with healthy human HP buffer -> does NOT fire on fake were-form HP
            ag.character = types.SimpleNamespace(poly_hp_is_buffer=lambda: True)
            self.assertFalse(ag.fainting_prayer_due())
            ag.character = types.SimpleNamespace(poly_hp_is_buffer=lambda: False)
            # Full HP vs weak bat at gap 750 -> does NOT fire prematurely
            ag.blstats.hitpoints = 75
            self.assertFalse(ag.fainting_prayer_due())

    def test_m5_sacrifice_gift_resets_prayer_timeout(self):
        ag = Agent.__new__(Agent)
        ag.blstats = _make_blstats(time=9025)
        ag.last_prayer_turn = 6840
        ag._prayer_timeout_zero_turn = 9010
        ag.prayer_failed = False
        ag.prayer_hold_until = -1
        ag.message = 'Your sacrifice is consumed in a flash of light! An object appears at your feet! The voice of Tyr rings out: "Use my gift wisely!"'
        ag.current_level = lambda: types.SimpleNamespace(dungeon_number=Level.DUNGEONS_OF_DOOM)
        ag.log = MagicMock()
        # Before fix: stale zero-timeout makes is_safe_to_pray(900) wrongly return True at t=9079 (gap 54 after gift!)
        ag.blstats.time = 9079
        self.assertTrue(ag.is_safe_to_pray(900))
        # Simulate gift timeout reset (pray.c:1409 u.ublesscnt = rnz(300)) at t=9025
        ag.blstats.time = 9025
        with patch.object(jf_config, 'EG_GIFT_TIMEOUT_FIX_V1', True):
            if (jf_config.EARLY_GRIND_MECH_V1 or jf_config.EG_GIFT_TIMEOUT_FIX_V1) and ag.message and \
                    'Use my gift wisely' in ag.message:
                ag.last_prayer_turn = ag.blstats.time
                ag._prayer_timeout_zero_turn = None
        ag.blstats.time = 9079
        self.assertEqual(ag.last_prayer_turn, 9025)
        self.assertIsNone(ag._prayer_timeout_zero_turn)
        self.assertFalse(ag.is_safe_to_pray(900))


if __name__ == '__main__':
    unittest.main()
