"""Unit tests for the Strangler-Fig PrayerGovernor module."""
from types import SimpleNamespace
import unittest

import numpy as np

from autoascend.level import Level
from autoascend.prayer_governor import PrayerGovernor


def _make_agent(
    *,
    dnum=Level.DUNGEONS_OF_DOOM,
    diving=False,
    hp=60,
    max_hp=60,
    y=10,
    x=10,
    monsters=(),
    peaceful_coords=(),
    weak_est=30,
):
    bl = SimpleNamespace(hitpoints=hp, max_hitpoints=max_hp, y=y, x=x)
    pm = np.zeros((21, 79), dtype=bool)
    for py, px in peaceful_coords:
        pm[py, px] = True
    lv = SimpleNamespace(dungeon_number=dnum)
    dive = SimpleNamespace(diving=diving)
    return SimpleNamespace(
        blstats=bl,
        current_level=lambda: lv,
        global_logic=SimpleNamespace(dive=dive),
        monster_tracker=SimpleNamespace(peaceful_monster_mask=pm),
        get_visible_monsters=lambda: list(monsters),
        uhunger_weak_estimate=lambda: weak_est,
    )


def _mon(y, x, name='hill orc', mmove=12):
    return (0, y, x, SimpleNamespace(mname=name, mmove=mmove), 0)


class TestPrayerGovernor(unittest.TestCase):
    def test_default_mode_is_calm_1250(self):
        from autoascend import jf_config
        self.assertEqual(jf_config.PRAYER_GOVERNOR_MODE, 'calm_1250')

    def test_calm_1250_extends_to_sokoban_and_elbereth_shelter(self):
        gov_soko = PrayerGovernor(_make_agent(dnum=Level.SOKOBAN), mode='calm_1250')
        self.assertEqual(gov_soko.target_gap(is_fainting=True, base_gap=900), 1200)
        self.assertEqual(gov_soko.target_gap(is_fainting=False, base_gap=1000), 1200)

        gov_pre = PrayerGovernor(_make_agent(dnum=Level.DUNGEONS_OF_DOOM), mode='calm_1250')
        self.assertEqual(gov_pre.target_gap(is_fainting=False, base_gap=1000), 1250)
        self.assertEqual(gov_pre.target_gap(is_fainting=True, base_gap=900), 1200)

        # Elbereth shelter keeps calm against Elbereth-respecters, but NOT Elbereth-ignorers
        orc = _mon(10, 12, 'hill orc')
        ag_elb = _make_agent(monsters=[orc])
        ag_elb.inventory = SimpleNamespace(engraving_below_me='Elbereth')
        ag_elb.character = SimpleNamespace(prop=SimpleNamespace(blind=False, hallu=False, confusion=False, stun=False, polymorph=False))
        ag_elb.global_logic.dive._ignores_elbereth = lambda m: m.mname in ('minotaur', 'elf-lord')
        gov_elb = PrayerGovernor(ag_elb, mode='calm_1250')
        self.assertEqual(gov_elb.target_gap(is_fainting=True, base_gap=900), 1200)

        mino = _mon(10, 12, 'minotaur')
        ag_mino = _make_agent(monsters=[mino])
        ag_mino.inventory = SimpleNamespace(engraving_below_me='Elbereth')
        ag_mino.character = SimpleNamespace(prop=SimpleNamespace(blind=False, hallu=False, confusion=False, stun=False, polymorph=False))
        ag_mino.global_logic.dive._ignores_elbereth = lambda m: m.mname in ('minotaur', 'elf-lord')
        gov_mino = PrayerGovernor(ag_mino, mode='calm_1250')
        self.assertEqual(gov_mino.target_gap(is_fainting=True, base_gap=900), 900)

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            PrayerGovernor(_make_agent(), mode='invalid_mode')

    def test_parity_returns_exact_base_gap(self):
        gov = PrayerGovernor(_make_agent(), mode='parity')
        self.assertEqual(gov.target_gap(is_fainting=True, base_gap=900), 900)
        self.assertEqual(gov.target_gap(is_fainting=False, base_gap=1000), 1000)

    def test_calm_1200_delays_when_calm_and_reverts_in_sokoban_or_diving_or_low_hp(self):
        gov = PrayerGovernor(_make_agent(), mode='calm_1200')
        self.assertEqual(gov.target_gap(is_fainting=True, base_gap=900), 1200)
        self.assertEqual(gov.target_gap(is_fainting=False, base_gap=1000), 1200)

        gov_soko = PrayerGovernor(_make_agent(dnum=Level.SOKOBAN), mode='calm_1200')
        self.assertEqual(gov_soko.target_gap(is_fainting=True, base_gap=900), 900)

        gov_dive = PrayerGovernor(_make_agent(diving=True), mode='calm_1200')
        self.assertEqual(gov_dive.target_gap(is_fainting=True, base_gap=900), 900)

        gov_hp = PrayerGovernor(_make_agent(hp=44, max_hp=60), mode='calm_1200')
        self.assertEqual(gov_hp.target_gap(is_fainting=True, base_gap=900), 900)

    def test_calm_1200_reverts_immediately_on_mobile_hostile_while_fainting_or_imminent_weak(self):
        orc = _mon(10, 14, 'hill orc')
        gov = PrayerGovernor(_make_agent(monsters=[orc], weak_est=25), mode='calm_1200')
        self.assertEqual(gov.target_gap(is_fainting=True, base_gap=900), 900)
        self.assertEqual(gov.target_gap(is_fainting=False, base_gap=1000), 1200)

        gov_imm = PrayerGovernor(_make_agent(monsters=[orc], weak_est=10), mode='calm_1200')
        self.assertEqual(gov_imm.target_gap(is_fainting=False, base_gap=1000), 1000)

    def test_peaceful_and_sessile_monsters_do_not_break_calm(self):
        peaceful_dwarf = _mon(10, 11, 'dwarf')
        lichen = _mon(10, 12, 'lichen', mmove=1)
        gov = PrayerGovernor(
            _make_agent(monsters=[peaceful_dwarf, lichen], peaceful_coords=[(10, 11)]),
            mode='calm_1200',
        )
        self.assertEqual(gov.target_gap(is_fainting=True, base_gap=900), 1200)


if __name__ == '__main__':
    unittest.main()
