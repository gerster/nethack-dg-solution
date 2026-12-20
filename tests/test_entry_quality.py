"""Unit tests for leak-free Sokoban 4:4 entry-quality telemetry & ESWR scoring."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / 'scripts' / 'tactical_value')
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from entry_quality import (
    extract_entry_snapshot,
    format_guardrail_bar,
    score_entry_44,
    summarize_entry_44,
)


def _make_bl(
    *,
    ac=-3,
    hp=85,
    hpmax=90,
    xl=8,
    turns=14000,
    hunger=1,
    cap=0,
    strength=18,
    str_pct=50,
    dnum=4,
    dlvl=4,
):
    bl = np.zeros(27, dtype=np.int64)
    bl[2] = str_pct
    bl[3] = strength
    bl[10] = hp
    bl[11] = hpmax
    bl[16] = ac
    bl[18] = xl
    bl[20] = turns
    bl[21] = hunger
    bl[22] = cap
    bl[23] = dnum
    bl[24] = dlvl
    return bl


class _FakeItem:
    def __init__(self, text, name='', count=1, category=None, status=2, modifier=None, unamb=True):
        self.text = text
        self.count = count
        self.category = category
        self.status = status
        self.modifier = modifier
        self._unamb = unamb
        self.object = SimpleNamespace(name=name) if name else None
        self.items = None

    def is_unambiguous(self):
        return self._unamb


class TestEntryQuality(unittest.TestCase):
    def test_score_entry_44_monotonic_and_calibrated(self):
        p_weak = score_entry_44({'ac': 4, 'has_excal': False})
        p_no_excal = score_entry_44({'ac': -3, 'has_excal': False})
        p_avg = score_entry_44({'ac': -2, 'has_excal': True})
        p_tank = score_entry_44({'ac': -7, 'has_excal': True})

        self.assertTrue(0.0 < p_weak < p_no_excal < p_avg < p_tank < 1.0)
        self.assertTrue(0.58 <= p_avg <= 0.68)
        self.assertTrue(0.72 <= p_tank <= 0.82)
        self.assertEqual(score_entry_44(None), 0.0)

        base = {'ac': -2, 'has_excal': True, 'has_mithril': False, 'hpmax': 85, 'heal_pots': 0, 'prayer_failed': False}
        self.assertGreater(score_entry_44({**base, 'has_mithril': True}, model='mono8'), score_entry_44(base, model='mono8'))
        self.assertGreater(score_entry_44({**base, 'heal_pots': 2}, model='mono8'), score_entry_44(base, model='mono8'))
        self.assertLess(score_entry_44({**base, 'prayer_failed': True}, model='mono8'), score_entry_44(base, model='mono8'))

    def test_extract_entry_snapshot_full_fields_and_cursed_unihorn(self):
        import nle.nethack as nh

        items = [
            _FakeItem('the blessed rustproof +2 Excalibur (weapon in hand)', 'Excalibur', modifier=2),
            _FakeItem('an uncursed +1 dwarvish mithril-coat (being worn)', 'dwarvish mithril-coat', modifier=1),
            _FakeItem('2 potions of extra healing', 'extra healing', count=2),
            _FakeItem('a wand of fire', 'fire', category=nh.WAND_CLASS),
            _FakeItem('a cursed unicorn horn', 'unicorn horn', status=1),
            _FakeItem('3 tins', 'tin', count=3),
        ]
        agent = SimpleNamespace(
            inventory=SimpleNamespace(items=items),
            prayer_count=4,
            prayer_failed=False,
            last_prayer_turn=13200,
            nutrition=lambda: 650.0,
            carried_food_nutrition=lambda: 1200,
            character=SimpleNamespace(
                known_passive_intrinsics=lambda: {'cold resistance', 'poison resistance'},
                telepathic=True,
            ),
        )
        bl = _make_bl(ac=-5, hp=80, hpmax=100, xl=9, turns=14000, strength=18, str_pct=75)
        snap = extract_entry_snapshot(agent, bl, d123_turns=9500)

        self.assertEqual(snap['ac'], -5)
        self.assertEqual(snap['xl'], 9)
        self.assertEqual(snap['hp_frac'], 0.8)
        self.assertEqual(snap['str'], 18)
        self.assertEqual(snap['str_pct'], 75)
        self.assertEqual(snap['d123_turns'], 9500)
        self.assertTrue(snap['has_excal'])
        self.assertTrue(snap['has_mithril'])
        self.assertFalse(snap['has_pick'])
        self.assertEqual(snap['heal_pots'], 2)
        self.assertEqual(snap['atk_wands'], 1)
        self.assertEqual(snap['carried_tins'], 3)
        self.assertTrue(snap['has_elb_burner'])
        self.assertFalse(snap['has_unihorn'])  # cursed horn excluded
        self.assertEqual(snap['weapon_eroded'], 0)
        self.assertEqual(snap['wielded_enchant'], 2)
        self.assertEqual(snap['prayer_count'], 4)
        self.assertEqual(snap['prayer_gap'], 800)
        self.assertEqual(snap['est_nutrition'], 650.0)
        self.assertEqual(snap['carried_food_nut'], 1200)
        self.assertEqual(snap['food_runway_nut'], 1850.0)
        self.assertTrue(snap['has_poison_res'])
        self.assertIn('telepathy', snap['known_intrinsics'])
        self.assertTrue(0.70 <= snap['p_win_44'] <= 0.80)

    def test_extract_entry_snapshot_erosion_and_uncursed_unihorn(self):
        items = [
            _FakeItem('an uncursed very rusty +1 long sword (weapon in hand)', 'long sword', modifier=1),
            _FakeItem('an uncursed unicorn horn', 'unicorn horn', status=2),
        ]
        agent = SimpleNamespace(
            inventory=SimpleNamespace(items=items),
            prayer_count=0,
            prayer_failed=False,
            last_prayer_turn=None,
            nutrition=lambda: 400.0,
            carried_food_nutrition=lambda: 0,
            character=SimpleNamespace(known_passive_intrinsics=lambda: set(), telepathic=False),
        )
        snap = extract_entry_snapshot(agent, _make_bl(ac=1, turns=9000))
        self.assertEqual(snap['weapon_eroded'], 2)
        self.assertTrue(snap['has_unihorn'])
        self.assertEqual(snap['prayer_gap'], 9000)
        self.assertEqual(snap['food_runway_nut'], 400.0)

    def test_summarize_entry_44_and_guardrail_bar(self):
        s1 = extract_entry_snapshot(None, _make_bl(ac=-4, turns=12000))
        s1.update(has_excal=True, has_mithril=True, carried_food_nut=1600, est_nutrition=500.0, food_runway_nut=2100.0, prayer_gap=1400)
        s1['p_win_44'] = round(score_entry_44(s1, 'core'), 4)
        s1['p_win_44_mono8'] = round(score_entry_44(s1, 'mono8'), 4)

        s2 = extract_entry_snapshot(None, _make_bl(ac=2, turns=10000))
        s2.update(has_excal=True, has_mithril=False, carried_food_nut=200, est_nutrition=250.0, food_runway_nut=450.0, prayer_gap=600)
        s2['p_win_44'] = round(score_entry_44(s2, 'core'), 4)
        s2['p_win_44_mono8'] = round(score_entry_44(s2, 'mono8'), 4)

        results = [
            {'entered_soko': True, 'soko_entry_44': s1, 'eswr_p': s1['p_win_44']},
            {'entered_soko': True, 'soko_entry_44': s2, 'eswr_p': s2['p_win_44']},
            {'entered_soko': False, 'soko_entry_44': None, 'eswr_p': 0.0},
        ]
        summ = summarize_entry_44(results)
        summ['entered_soko_pct'] = 66.7
        expected_eswr = round(100.0 * (s1['p_win_44'] + s2['p_win_44']) / 3.0, 2)
        self.assertEqual(summ['eswr_pct'], expected_eswr)
        self.assertEqual(summ['arr44_low_food_pct'], 50.0)
        self.assertEqual(summ['arr44_heavy_food_pct'], 50.0)
        self.assertEqual(summ['arr44_low_runway_pct'], 50.0)
        self.assertEqual(summ['arr44_hot_prayer_pct'], 50.0)
        self.assertEqual(summ['arr44_str18_pct'], 100.0)
        bar = format_guardrail_bar(summ)
        self.assertIn('[4:4 GUARDRAIL]', bar)
        self.assertIn('ESWR=', bar)
        self.assertIn('Str=', bar)
        self.assertIn('food_pack=', bar)
        self.assertIn('pray_gap=', bar)


if __name__ == '__main__':
    unittest.main()
