"""Unit tests for verified early-Sokoban mechanics stack and 4:4 telemetry fixes."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
SCRIPTS_TV = os.path.join(REPO_ROOT, 'scripts', 'tactical_value')
if SCRIPTS_TV not in sys.path:
    sys.path.insert(0, SCRIPTS_TV)

from autoascend import jf_config
from autoascend.agent import Agent
from autoascend.glyph import Hunger
from autoascend.level import Level
from autoascend.mines_progression import MinesProgressionController
from entry_quality import extract_entry_snapshot


class TestEarlySokoMechanics(unittest.TestCase):
    def test_defaults_enabled_cleanly(self):
        self.assertTrue(jf_config.EARLY_FAINT_CHEW_RESCUE_V1)
        self.assertTrue(jf_config.EARLY_WATER_DEMON_FIX_V1)
        self.assertTrue(jf_config.EARLY_EXCAL_PICK_SAFE_V1)
        self.assertTrue(jf_config.MINETOWN_EARLY_PROG_V1)
        self.assertEqual(jf_config.MINES_ROUTE_MODE, 'main_plus_rescue')
        self.assertTrue(jf_config.MINES_PF_RESCUE)
        self.assertEqual(jf_config.MINES_SKIP_AC, 99)

    def test_faint_chew_rescue_500_and_700(self):
        agent = object.__new__(Agent)
        agent.prayer_failed = False
        agent.blstats = SimpleNamespace(
            y=5, x=5, hitpoints=25, max_hitpoints=60, armor_class=3,
            hunger_state=Hunger.FAINTING, time=2000,
        )
        agent.last_prayer_turn = 1450  # gap = 550 (>= 500, < 600 so eg-faint-chew doesn't pre-empt)
        agent._paralysis_end_turn = -999
        agent.inventory = SimpleNamespace(engraving_below_me='')
        agent._burned_elbereth = None
        agent.current_level = lambda: SimpleNamespace(key=lambda: (0, 2), dungeon_number=0)
        agent.is_safe_to_pray = lambda gap, **kw: (2000 - agent.last_prayer_turn) >= gap
        agent.monster_tracker = SimpleNamespace(peaceful_monster_mask=np.zeros((21, 80), dtype=bool))
        rothe = SimpleNamespace(mname='rothe', mmove=9, difficulty=4)
        agent.get_visible_monsters = lambda: [(1, 5, 6, rothe, None)]
        agent._starvation_near = lambda: False
        agent.global_logic = SimpleNamespace(dive=SimpleNamespace(diving=False))
        agent.character = SimpleNamespace(prop=SimpleNamespace(blind=False, hallu=False, confusion=False, stun=False, polymorph=False))
        agent._eat_before_praying = lambda: False

        # Hurt (25/60 < 55%) + adjacent mobile hostile at gap=550 -> fires faint-chew-500
        with patch.object(jf_config, 'EARLY_FAINT_CHEW_RESCUE_V1', True), \
             patch.object(jf_config, 'FAINT_PRAYER_GAP_LONG', 1100), \
             patch.object(jf_config, 'STARVE_DEADLINE', False):
            # Test the direct block through fainting_prayer_due
            self.assertTrue(agent.fainting_prayer_due())
            self.assertIn('faint-chew-500', agent._pray_reason)

            # Burned Elbereth suppresses faint-chew
            agent._burned_elbereth = ((0, 2), 5, 5)
            self.assertFalse(agent.fainting_prayer_due())

            # d=2 mobile hostile at gap=750 without Elbereth threatening 12-turn lethal faint -> fires faint-chew-700
            agent._burned_elbereth = None
            agent.blstats.hitpoints = 40
            agent.blstats.max_hitpoints = 40
            agent.last_prayer_turn = 1250  # gap = 750
            agent.get_visible_monsters = lambda: [(1, 5, 7, rothe, None)]
            self.assertTrue(agent.fainting_prayer_due())
            self.assertIn('faint-chew-700', agent._pray_reason)

    def test_water_demon_grind_evacuation_and_no_redip(self):
        from autoascend.global_logic import GlobalLogic

        gl = object.__new__(GlobalLogic)
        gl.agent = SimpleNamespace(
            blstats=SimpleNamespace(experience_level=7, time=9600, hitpoints=80, max_hitpoints=80, hunger_state=1),
            current_level=lambda: SimpleNamespace(key=lambda: (Level.DUNGEONS_OF_DOOM, 2)),
            hands_welded=lambda: False,
            hostile_near=lambda r: False,
        )
        gl.dive = SimpleNamespace(
            _water_demon_levels={(Level.DUNGEONS_OF_DOOM, 2)},
            _demon_vigil_until=-1,
            digging_tool=lambda: None,
        )
        with patch.object(jf_config, 'EARLY_WATER_DEMON_FIX_V1', True), \
             patch.object(jf_config, 'GRIND_LEVELS', {5: 3, 7: 2}), \
             patch.object(jf_config, 'GRIND_STAGNANT', 0):
            # XL 7 normally grinds D:2, but D:2 has a water demon -> evacuates to D:1
            self.assertEqual(gl._grind_level(), 1)
            # And refuses to dip again on the infested floor
            self.assertFalse(gl._safe_to_dip())

    def test_excal_pick_safe_allows_safe_dip_with_tool(self):
        from autoascend.global_logic import GlobalLogic

        gl = object.__new__(GlobalLogic)
        fake_pick = SimpleNamespace(object=SimpleNamespace(name='pick-axe'))
        gl.agent = SimpleNamespace(
            blstats=SimpleNamespace(experience_level=7, time=9600, hitpoints=70, max_hitpoints=80, hunger_state=1),
            current_level=lambda: SimpleNamespace(key=lambda: (Level.DUNGEONS_OF_DOOM, 2), dungeon_number=0),
            hands_welded=lambda: False,
            hostile_near=lambda r: False,
            character=SimpleNamespace(prop=SimpleNamespace(hallu=False)),
            monster_tracker=SimpleNamespace(peaceful_monster_mask=None),
            get_visible_monsters=lambda: [],
        )
        gl.dive = SimpleNamespace(
            _water_demon_levels=set(),
            _demon_vigil_until=-1,
            digging_tool=lambda: fake_pick,
        )
        gl._mines_prog_active = lambda: False

        with patch.object(jf_config, 'NO_DIP_WITH_TOOL', True), \
             patch.object(jf_config, 'EARLY_EXCAL_PICK_SAFE_V1', True), \
             patch.object(jf_config, 'EXCAL_GUARANTEED_V2', False), \
             patch.object(jf_config, 'EXCAL_GUARANTEED_V3', False), \
             patch.object(jf_config, 'SOKO_DOORSTEP_EXCAL_V2', False):
            # Healthy (70/80 >= 80%), XL 7, Not Hungry, no hostiles -> allowed!
            self.assertTrue(gl._safe_to_dip())
            # Hungry -> blocked
            gl.agent.blstats.hunger_state = Hunger.HUNGRY
            self.assertFalse(gl._safe_to_dip())
            # Welded hands -> blocked
            gl.agent.blstats.hunger_state = 1
            gl.agent.hands_welded = lambda: True
            self.assertFalse(gl._safe_to_dip())

    def test_pf_only_mines_zero_churn_on_non_pf(self):
        from autoascend.global_logic import Milestone

        gl = SimpleNamespace(
            milestone=Milestone.BE_ON_FIRST_LEVEL,
            agent=SimpleNamespace(
                prayer_failed=False,
                blstats=SimpleNamespace(armor_class=5),
                inventory=SimpleNamespace(items=[]),
            ),
        )
        mp = MinesProgressionController(gl)
        with patch.object(jf_config, 'MINETOWN_EARLY_PROG_V1', True), \
             patch.object(jf_config, 'MINES_ROUTE_MODE', 'main_plus_rescue'), \
             patch.object(jf_config, 'MINES_PF_RESCUE', True), \
             patch.object(jf_config, 'MINES_SKIP_AC', 99):
            self.assertFalse(mp.is_mines_trip_active())
            self.assertTrue(mp.should_skip_mines_entirely())
            gl.agent.prayer_failed = True
            self.assertFalse(mp.should_skip_mines_entirely())

    def test_entry_quality_str25_and_empty_wand_telemetry(self):
        import nle.nethack as nh

        bl = np.zeros(27, dtype=np.int64)
        bl[2] = 18     # NLE_BL_STR25
        bl[3] = 118    # NLE_BL_STR125
        bl[10] = 80    # hp
        bl[11] = 80    # hpmax
        bl[18] = 8     # xl
        bl[17] = -3    # ac
        bl[20] = 12000
        bl[21] = 1

        empty_fire = SimpleNamespace(
            category=nh.WAND_CLASS,
            object=SimpleNamespace(name='fire'),
            text='a wand of fire (0:0)',
            count=1,
            comment='',
            is_unambiguous=lambda: True,
            has_known_empty_charges=lambda: True,
        )
        charged_cold = SimpleNamespace(
            category=nh.WAND_CLASS,
            object=SimpleNamespace(name='cold'),
            text='a wand of cold (0:4)',
            count=1,
            comment='',
            is_unambiguous=lambda: True,
            has_known_empty_charges=lambda: False,
        )
        inv = SimpleNamespace(
            items=[empty_fire, charged_cold],
            is_known_empty=lambda it: it is empty_fire,
            carried_nutrition=lambda: 800,
        )
        agent = SimpleNamespace(
            inventory=inv,
            character=SimpleNamespace(prop=SimpleNamespace(), telepathic=False),
            prayer_failed=False,
            last_prayer_turn=9000,
            _intrinsics_logged=set(),
            uhunger_estimate=lambda: 700,
        )
        snap = extract_entry_snapshot(agent, bl, d123_turns=10000)
        self.assertEqual(snap['str'], 18)
        self.assertEqual(snap['str_pct'], 118)
        self.assertEqual(snap['atk_wands'], 1)       # only charged_cold, not empty_fire
        self.assertFalse(snap['has_elb_burner'])     # empty_fire must NOT count as burner


if __name__ == '__main__':
    unittest.main()
