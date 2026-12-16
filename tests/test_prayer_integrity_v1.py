"""Unit tests for Wave 1 NetHack 3.6.7 Prayer Integrity, Calendar & Luck Physics."""
import unittest
from types import SimpleNamespace
from unittest import mock

from autoascend import jf_config
from autoascend.agent import Agent
from autoascend.character import Character
from autoascend.glyph import Hunger
from autoascend.item.hunger import before_hunger_prayer_meal


class TestPrayerIntegrityV1(unittest.TestCase):
    def test_friday13_parsing_and_full_moon_cancellation(self):
        # NetHack 3.6.7 allmain.c:64-68 & timeout.c:486-489
        ag = SimpleNamespace(_friday13_unluck=False, log=lambda *a, **kw: None)
        ch = Character(ag)
        ch._parse(
            'You are a Skirmisher, a level 1 dwarven Valkyrie. '
            'You are lawful, on a mission for Tyr. '
            'Bad things can happen on Friday the 13th.'
        )
        self.assertTrue(ch.friday13)
        self.assertFalse(ch.full_moon)
        self.assertTrue(ag._friday13_unluck)

        # Full moon (+1) + Friday 13th (-1) -> baseluck 0 (timeout.c:486-489)
        ag2 = SimpleNamespace(_friday13_unluck=False, log=lambda *a, **kw: None)
        ch2 = Character(ag2)
        ch2._parse(
            'You are a Skirmisher, a level 1 dwarven Valkyrie. '
            'You are lawful, on a mission for Tyr. '
            'You are lucky! Full moon tonight. '
            'Bad things can happen on Friday the 13th.'
        )
        self.assertTrue(ch2.friday13)
        self.assertTrue(ch2.full_moon)
        self.assertFalse(ag2._friday13_unluck)

    def test_is_safe_to_pray_blocks_friday13_unless_luckstone_or_certain_death(self):
        ag = object.__new__(Agent)
        ag.blstats = SimpleNamespace(time=2000)
        ag.last_prayer_turn = None
        ag.prayer_failed = False
        ag.prayer_hold_until = -1
        ag._luck_penalty_until = -1
        ag._public_divine_anger = False
        ag._friday13_unluck = True
        ag._prayer_timeout_zero_turn = None
        ag.inventory = SimpleNamespace(items=[])
        ag.current_level = lambda: SimpleNamespace(dungeon_number=0)

        self.assertFalse(ag.is_safe_to_pray(900, certain_death=False))
        self.assertTrue(ag.is_safe_to_pray(900, certain_death=True))

        from autoascend.item.item import Item
        # Cursed luckstone (-3 Luck!) must NOT restore safety
        cursed_ls = SimpleNamespace(
            is_unambiguous=lambda: True,
            object=SimpleNamespace(name='luckstone'),
            status=Item.CURSED,
            items=None,
        )
        ag.inventory = SimpleNamespace(items=[cursed_ls])
        self.assertFalse(ag.is_safe_to_pray(900, certain_death=False))

        # Carrying an identified uncursed luckstone (+3 Luck, you.h:362-363) restores safety
        luckstone = SimpleNamespace(
            is_unambiguous=lambda: True,
            object=SimpleNamespace(name='luckstone'),
            status=Item.UNCURSED,
            items=None,
        )
        ag.inventory = SimpleNamespace(items=[luckstone])
        self.assertTrue(ag.is_safe_to_pray(900, certain_death=False))

    def test_before_hunger_prayer_meal_allows_75pct_hp_when_not_adj_hostile(self):
        # Fix 975200051: 40/41 HP with a fortune cookie must eat before risking prayer
        import nle.nethack as nh
        from autoascend.item.item import Item

        cookie = SimpleNamespace(
            category=nh.FOOD_CLASS,
            is_unambiguous=lambda: True,
            is_glob=lambda: False,
            is_corpse=lambda: False,
            status=Item.UNCURSED,
            shop_status=0,
            object=SimpleNamespace(name='fortune cookie', nutrition=40),
            text='a fortune cookie',
            count=1,
        )
        ag = SimpleNamespace(
            blstats=SimpleNamespace(
                hunger_state=Hunger.WEAK,
                hitpoints=40,
                max_hitpoints=41,
                carrying_capacity=0,
                time=3211,
            ),
            character=SimpleNamespace(prop=SimpleNamespace(polymorph=False)),
            _observation={'misc': [0, 0, 0]},
            inventory=SimpleNamespace(
                items=[cookie],
                tin_eating_blocked=lambda _i: False,
            ),
            edible_carried_food=lambda: [cookie],
            hostile_near=lambda _r=1: False,
            prayer_failed=False,
            is_safe_to_pray=lambda _g: True,
            _hunger_prayer_gap=lambda: 1200,
        )
        from unittest.mock import patch
        with patch.object(jf_config, 'PRAYER_MEAL_HP75_V1', True):
            self.assertIs(before_hunger_prayer_meal(ag), cookie)

            # Must NOT bypass HP prayer when below 75% HP or adjacent hostile
            ag.blstats.hitpoints = 20
            self.assertIsNone(before_hunger_prayer_meal(ag))
            ag.blstats.hitpoints = 40
            ag.hostile_near = lambda _r=1: True
            self.assertIsNone(before_hunger_prayer_meal(ag))

    def test_threat_prayer_due_respects_elbereth_shelter_and_dive_ranged(self):
        import numpy as np
        ag = object.__new__(Agent)
        ag.prayer_failed = False
        ag._weak_since = None
        ag.blstats = SimpleNamespace(
            hunger_state=Hunger.FAINTING,
            hitpoints=60,
            max_hitpoints=80,
            y=10,
            x=10,
            time=5000,
        )
        ag.inventory = SimpleNamespace(engraving_below_me='Elbereth')
        ag.character = SimpleNamespace(prop=SimpleNamespace(
            blind=False, hallu=False, confusion=False, stun=False, polymorph=False
        ))
        ag.monster_tracker = SimpleNamespace(peaceful_monster_mask=np.zeros((21, 79), dtype=bool))
        orc = (0, 10, 12, SimpleNamespace(mname='hill orc', difficulty=4, mmove=12), 0)
        ag.get_visible_monsters = lambda: [orc]
        ag.is_safe_to_pray = lambda _g: True
        ag._hunger_threat = lambda: 'hill orc'
        ag.global_logic = SimpleNamespace(dive=SimpleNamespace(
            diving=False,
            shot_recently=lambda: False,
            pyrolisk_gaze_exposed=lambda: False,
            _ignores_elbereth=lambda m: m.mname == 'minotaur',
        ))
        # Intact Elbereth + Elbereth-respecting orc -> do NOT fire premature gap=1100 threat prayer
        self.assertFalse(ag.threat_prayer_due())

        # Shot recently -> DO fire threat prayer
        ag.global_logic.dive.shot_recently = lambda: True
        self.assertTrue(ag.threat_prayer_due())


if __name__ == '__main__':
    unittest.main()
