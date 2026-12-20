"""Unit tests for FOOD_NUTRITION_ACCOUNTING_V1 (NetHack 3.6.7 eat.c / uhitm.c nutrition tracking)."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest

import numpy as np

from autoascend import jf_config
from autoascend.agent import Agent
from autoascend.character import Character
from autoascend.dive_logic import DiveLogic
from autoascend.glyph import G


def _make_stub_agent(*, time=100, hunger_state=1, race=Character.DWARF, carrying_capacity=0):
    ag = object.__new__(Agent)
    ag.blstats = SimpleNamespace(
        time=time,
        hunger_state=hunger_state,
        carrying_capacity=carrying_capacity,
        experience_level=5,
        hitpoints=50,
        max_hitpoints=50,
        y=5,
        x=5,
        dungeon_number=0,
        level_number=1,
        depth=1,
    )
    ag.character = SimpleNamespace(race=race)
    ag.inventory = SimpleNamespace(items=[])
    ag.message = ''
    ag.single_message = ''
    ag._logs = []
    ag.log = lambda msg: ag._logs.append(str(msg))
    return ag


class TestNutritionAccounting(unittest.TestCase):
    def setUp(self):
        self._orig = jf_config.FOOD_NUTRITION_ACCOUNTING_V1
        jf_config.FOOD_NUTRITION_ACCOUNTING_V1 = True

    def tearDown(self):
        jf_config.FOOD_NUTRITION_ACCOUNTING_V1 = self._orig

    def test_default_flag_enabled(self):
        self.assertTrue(self._orig)

    def test_no_double_credit_after_eat_returns(self):
        """Post-eat() stale self.message must not credit the finished meal a second time."""
        ag = _make_stub_agent(time=1000, hunger_state=3)
        ag._nut = {'est': 50.0, 't': 1000, 'hs': 3, 'eating_since': None}
        msg = 'This lichen corpse tastes okay.  You finish eating the lichen corpse.'

        # 1) Inside inventory.eat() transaction
        ag._nutrition_food_transaction = {'noncorpse': False, 'full': True, 'rotten': False, 'credited': False}
        ag.message = msg
        ag._nutrition_update()
        self.assertAlmostEqual(ag.nutrition(), 250.0)
        self.assertTrue(ag._nutrition_food_transaction['credited'])

        # 2) eat() clears transaction in finally:, then 4 turns later update runs with same stale msg
        del ag._nutrition_food_transaction
        ag.blstats.time = 1004
        ag.blstats.hunger_state = 1
        ag.message = msg
        ag._nutrition_update()
        # 250 - 4 turns = 246 (NOT 446!)
        self.assertAlmostEqual(ag.nutrition(), 246.0)

        # 3) A genuine second lichen meal inside a new eat() transaction MUST still credit +200
        ag._nutrition_food_transaction = {'noncorpse': False, 'full': True, 'rotten': False, 'credited': False}
        ag.blstats.time = 1010
        ag.message = msg
        ag._nutrition_update()
        self.assertAlmostEqual(ag.nutrition(), 440.0)

    def test_resumed_rotten_corpse_credits_quarter(self):
        """Resuming a previously rotten corpse credits cnutrit // 4 (eat.c:1668), not full cnutrit."""
        ag = _make_stub_agent(time=2019, hunger_state=1)
        ag._nut = {'est': 697.0, 't': 2019, 'hs': 1, 'eating_since': None}
        ag.message = 'Blecch!  Rotten food!  You feel rather light headed.'
        ag._nutrition_update()

        ag.blstats.time = 2021
        ag.message = 'This jackal corpse tastes okay.  You stop eating the jackal corpse.'
        ag._nutrition_update()

        ag.blstats.time = 2026
        ag._nutrition_food_transaction = {'noncorpse': False, 'full': False, 'rotten': False, 'credited': False}
        ag.message = 'You resume your meal.  You finish eating the jackal corpse.'
        ag._nutrition_update()
        # 697 - 7 turns = 690 + (250 // 4 = 62) = 752 (not 940!)
        self.assertAlmostEqual(ag.nutrition(), 752.0)

    def test_dwarf_cram_ration_is_700(self):
        """NetHack 3.6.7 eat.c:320 gives dwarves 700 nutrition for a cram ration (vs 600 non-dwarf)."""
        dwarf = _make_stub_agent(race=Character.DWARF)
        human = _make_stub_agent(race=Character.HUMAN)
        self.assertEqual(dwarf._food_nutrition('cram ration'), 700)
        self.assertEqual(human._food_nutrition('cram ration'), 600)

    def test_tins_potions_and_vomiting_deduped(self):
        ag = _make_stub_agent(time=500, hunger_state=1)
        ag._nut = {'est': 300.0, 't': 500, 'hs': 1, 'eating_since': None}

        # Spinach tin (+600) and duplicate update on same turn
        ag.message = 'It contains spinach.  This makes you feel like Popeye!'
        ag._nutrition_update()
        self.assertAlmostEqual(ag.nutrition(), 900.0)
        ag._nutrition_update()
        self.assertAlmostEqual(ag.nutrition(), 900.0)

        # Meat tin (+100)
        ag.blstats.time = 510
        ag.message = 'You consume homemade fox.'
        ag._nutrition_update()
        self.assertAlmostEqual(ag.nutrition(), 990.0)

        # Fruit juice (+50) -> exceeds 1000 while in grace
        ag.blstats.time = 520
        ag.message = 'This tastes like fruit juice.'
        ag._nutrition_update()
        self.assertAlmostEqual(ag.nutrition(), 1030.0)

        # Booze (+40)
        ag.blstats.time = 530
        ag.message = 'Ooph!  This tastes like liquid fire!'
        ag._nutrition_update()
        self.assertAlmostEqual(ag.nutrition(), 1060.0)

        # Vomiting (-20), deduped on same turn
        ag.blstats.time = 540
        ag.message = 'You vomit.'
        ag._nutrition_update()
        self.assertAlmostEqual(ag.nutrition(), 1030.0)
        ag._nutrition_update()
        self.assertAlmostEqual(ag.nutrition(), 1030.0)

    def test_message_anchors_and_fainting_no_upward_clamp(self):
        ag = _make_stub_agent(time=100, hunger_state=1)
        ag._nut = {'est': 185.0, 't': 100, 'hs': 1, 'eating_since': None}

        # Message arrives 1 turn before blstats.hunger_state flips to 2 -> clamped to lo=151 while hs=1
        ag.blstats.time = 101
        ag.message = 'You are beginning to feel hungry.'
        ag._nutrition_update()
        self.assertAlmostEqual(ag.nutrition(), 151.0)
        # Next turn hunger_state flips to 2 -> exact 150.0
        ag.blstats.time = 102
        ag.blstats.hunger_state = 2
        ag.message = ''
        ag._nutrition_update()
        self.assertAlmostEqual(ag.nutrition(), 150.0)

        # Weak -> Fainting with a 9-turn faint leaves est = -9; must not clamp UP to 0.0
        ag._nut = {'est': 1.0, 't': 200, 'hs': 3, 'eating_since': None}
        ag.blstats.time = 210
        ag.blstats.hunger_state = 4
        ag.message = 'You faint from lack of food.  You regain consciousness.'
        ag._nutrition_update()
        self.assertAlmostEqual(ag.nutrition(), -9.0)

    def test_melee_attack_drains_one_nutrition_except_declined_peaceful(self):
        ag = _make_stub_agent(time=300, hunger_state=1)
        ag._nut = {'est': 500.0, 't': 300, 'hs': 1, 'eating_since': None}
        ag.glyphs = np.zeros((10, 10), dtype=int)
        ag.glyphs[5, 6] = next(iter(G.MONS))
        ag._is_floating_eye_at = lambda y, x: False
        ag._note_attack = lambda target=None: None

        @contextmanager
        def _noop():
            yield

        ag.panic_if_position_changes = _noop

        # Real swing -> -1 nutrition
        ag.direction = lambda y, x: setattr(ag, 'message', 'You hit the jackal!')
        self.assertTrue(ag.melee_attack(5, 6))
        self.assertAlmostEqual(ag.nutrition(), 499.0)

        # Declined peaceful attack -> 0 extra drain
        ag.direction = lambda y, x: setattr(ag, 'message', 'Really attack the dwarf? [yn] (n)')
        self.assertTrue(ag.melee_attack(5, 6))
        self.assertAlmostEqual(ag.nutrition(), 499.0)

    def test_faint_measure_syncs_into_nutrition_est(self):
        ag = _make_stub_agent(time=1025, hunger_state=4)
        ag.blstats.experience_level = 6  # speed = 1
        ag._nut = {'est': -10.0, 't': 1000, 'hs': 4, 'eating_since': None}
        ag._fainting_since = 950
        ag._faint_measure = None

        dive = object.__new__(DiveLogic)
        dive.agent = ag
        dive._faint_start = 1000  # 25 moves -> (10 - 25)*10 = -150
        dive._apply_faint_measure(1025, uncertain=False)
        self.assertEqual(ag._faint_measure, (1025, -150))
        self.assertAlmostEqual(ag.nutrition(), -150.0)
        self.assertIsNone(dive._faint_start)

        # Uncertain first faint must clamp est <= 0.0 without clamping upward
        ag._nut = {'est': -9.0, 't': 1050, 'hs': 4, 'eating_since': None}
        ag._fainting_since = 1050
        dive._faint_start = 1040
        dive._apply_faint_measure(1050, uncertain=True)
        self.assertEqual(ag._faint_measure, (1050, 0.0))
        self.assertAlmostEqual(ag.nutrition(), -9.0)

    def test_continue_eating_prompt_answers_no(self):
        """FOOD_NUTRITION_ACCOUNTING_V1 answers 'n' to 'Continue eating?' so hero never chokes."""
        ag = _make_stub_agent(time=200, hunger_state=0)
        ag._env_eat_satiated = False
        ag._env_nutrition = False
        ag._fp_logged = True
        ag._idstate_mark = 0
        ag._text_prompt_escapes = 0
        ag._teleport_prompt_escapes = 0
        ag._more_count = 0
        ag._is_reading_message_or_popup = False
        ag._prev_single_message = ''
        ag.prayer_failed = False
        ag.env = SimpleNamespace(native_interface_enabled=False)
        ag.popup = []
        ag.single_message = 'You have a hard time getting it all down.  Continue eating? [yn] (n)'
        ag.message = ag.single_message
        ag.update_message_and_popup = lambda obs: True
        typed = []
        ag.type_text = lambda s: typed.append(s)

        tty = np.zeros((24, 80), dtype=np.uint8)
        prompt = b'Continue eating? [yn] (n)'
        tty[0, :len(prompt)] = list(prompt)
        msg_arr = np.zeros(256, dtype=np.uint8)
        msg_bytes = ag.single_message.encode('ascii')
        msg_arr[:len(msg_bytes)] = list(msg_bytes)
        obs = {
            'misc': np.array([0, 0, 0], dtype=np.int64),
            'tty_chars': tty,
            'message': msg_arr,
            'blstats': np.zeros(27, dtype=np.int64),
            'glyphs': np.zeros((21, 79), dtype=np.int64),
        }
        ag.update(obs)
        self.assertEqual(typed, ['n'])


if __name__ == '__main__':
    unittest.main()
