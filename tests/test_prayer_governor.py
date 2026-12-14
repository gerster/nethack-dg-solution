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
    engraving='',
    ignorer_names=(),
):
    bl = SimpleNamespace(hitpoints=hp, max_hitpoints=max_hp, y=y, x=x)
    pm = np.zeros((21, 79), dtype=bool)
    for py, px in peaceful_coords:
        pm[py, px] = True
    lv = SimpleNamespace(dungeon_number=dnum)
    dive = SimpleNamespace(
        diving=diving,
        _ignores_elbereth=lambda mon: getattr(mon, 'mname', '') in ignorer_names,
    )
    return SimpleNamespace(
        blstats=bl,
        current_level=lambda: lv,
        global_logic=SimpleNamespace(dive=dive),
        monster_tracker=SimpleNamespace(peaceful_monster_mask=pm),
        get_visible_monsters=lambda: list(monsters),
        uhunger_weak_estimate=lambda: weak_est,
        inventory=SimpleNamespace(engraving_below_me=engraving),
    )


def _mon(y, x, name='hill orc', mmove=12):
    return (0, y, x, SimpleNamespace(mname=name, mmove=mmove), 0)


class TestPrayerGovernor(unittest.TestCase):
    def test_default_mode_is_calm_1200(self):
        from autoascend import jf_config
        self.assertEqual(jf_config.PRAYER_GOVERNOR_MODE, 'calm_1200')

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            PrayerGovernor(_make_agent(), mode='invalid_mode')

    def test_parity_returns_exact_base_gap(self):
        gov = PrayerGovernor(_make_agent(), mode='parity')
        self.assertEqual(gov.target_gap(is_fainting=True, base_gap=900), 900)
        self.assertEqual(gov.target_gap(is_fainting=False, base_gap=1000), 1000)

    def test_calm_1200_delays_when_calm_and_reverts_in_sokoban_or_diving_or_low_hp(self):
        # Calm pre-Soko room -> delays to 1200
        gov = PrayerGovernor(_make_agent(), mode='calm_1200')
        self.assertEqual(gov.target_gap(is_fainting=True, base_gap=900), 1200)
        self.assertEqual(gov.target_gap(is_fainting=False, base_gap=1000), 1200)

        # Inside Sokoban -> 0% Post-4:4 churn (strictly base_gap)
        gov_soko = PrayerGovernor(_make_agent(dnum=Level.SOKOBAN), mode='calm_1200')
        self.assertEqual(gov_soko.target_gap(is_fainting=True, base_gap=900), 900)

        # Diving -> strictly base_gap
        gov_dive = PrayerGovernor(_make_agent(diving=True), mode='calm_1200')
        self.assertEqual(gov_dive.target_gap(is_fainting=True, base_gap=900), 900)

        # Low HP (<75%) -> strictly base_gap
        gov_hp = PrayerGovernor(_make_agent(hp=44, max_hp=60), mode='calm_1200')
        self.assertEqual(gov_hp.target_gap(is_fainting=True, base_gap=900), 900)

    def test_calm_1200_reverts_immediately_on_mobile_hostile_while_fainting_or_imminent_weak(self):
        orc = _mon(10, 14, 'hill orc')  # dist 4 <= 6
        gov = PrayerGovernor(_make_agent(monsters=[orc], weak_est=25), mode='calm_1200')
        # Fainting + mobile hostile in R=6 -> pray immediately at 900
        self.assertEqual(gov.target_gap(is_fainting=True, base_gap=900), 900)
        # Weak with >15 nutrition runway -> still safe to wait to 1200
        self.assertEqual(gov.target_gap(is_fainting=False, base_gap=1000), 1200)

        # Weak with <=15 nutrition runway (imminent transition faint) -> pray at 1000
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

    def test_calm_1350_and_calm_1200_elb(self):
        gov1350 = PrayerGovernor(_make_agent(), mode='calm_1350')
        self.assertEqual(gov1350.target_gap(is_fainting=True, base_gap=900), 1350)

        # Distant (d=5) Elbereth-respecting orc while standing on Elbereth -> calm_1200_elb waits
        far_orc = _mon(10, 15, 'hill orc')
        gov_elb = PrayerGovernor(
            _make_agent(monsters=[far_orc], engraving='Elbereth'),
            mode='calm_1200_elb',
        )
        self.assertEqual(gov_elb.target_gap(is_fainting=True, base_gap=900), 1200)

        # Close (d=4) orc OR Elbereth-ignorer -> prays immediately at 900
        close_orc = _mon(10, 14, 'hill orc')
        gov_close = PrayerGovernor(
            _make_agent(monsters=[close_orc], engraving='Elbereth'),
            mode='calm_1200_elb',
        )
        self.assertEqual(gov_close.target_gap(is_fainting=True, base_gap=900), 900)

        far_elf = _mon(10, 15, 'Woodland-elf')
        gov_ign = PrayerGovernor(
            _make_agent(monsters=[far_elf], engraving='Elbereth', ignorer_names=('Woodland-elf',)),
            mode='calm_1200_elb',
        )
        self.assertEqual(gov_ign.target_gap(is_fainting=True, base_gap=900), 900)


if __name__ == '__main__':
    unittest.main()
