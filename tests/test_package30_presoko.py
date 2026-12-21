import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from nle import nethack as nh

from autoascend import jf_config
from autoascend.agent import Agent
from autoascend.glyph import G, Hunger
from autoascend.global_logic import GlobalLogic
from autoascend.item import Item
from autoascend.level import Level


class TestPackage30PreSoko(unittest.TestCase):
    def test_default_flags_are_false(self):
        self.assertFalse(jf_config.ZERO_RISK_INTRINSICS_V1)
        self.assertFalse(jf_config.P30_CRITICAL_PREEMPT_V1)
        self.assertFalse(jf_config.P30_SHOP_RING_AND_DEPTH17_V1)
        self.assertFalse(jf_config.P30_CURSE_UNLOCK_WT_GUARD_V1)
        self.assertFalse(jf_config.P30_FAINT_DANGER_LIVE_V1)
        self.assertFalse(jf_config.P30_NAKED_RECOVERY_V1)
        self.assertFalse(jf_config.P30_TYPO_LR_UNBLOCK_V1)
        self.assertFalse(jf_config.P30_GRIND_XL7_EXIT_V1)
        self.assertFalse(jf_config.STARVE_CLOCK)

    def test_faint_danger_live_fires_when_starve_clock_false(self):
        ag = Agent.__new__(Agent)
        ag.blstats = SimpleNamespace(
            hunger_state=Hunger.FAINTING,
            hitpoints=45,
            max_hitpoints=75,
            armor_class=2,
            y=10,
            x=10,
            time=12000,
        )
        ag.prayer_failed = False
        ag.last_prayer_turn = 12000 - 720
        ag._food_first = lambda: False
        ag.threat_prayer_due = lambda: False
        ag._paralysis_prayer_due = lambda: False
        ag._post_rescue_hunger_prayer_due = lambda: False
        ag._faint_prayer_gap = lambda: 900
        ag._starvation_near = lambda: False
        ag.is_safe_to_pray = lambda gap, certain_death=False: (ag.blstats.time - ag.last_prayer_turn) >= gap
        ag.inventory = SimpleNamespace(engraving_below_me='')
        ag.monster_tracker = SimpleNamespace(peaceful_monster_mask=np.zeros((21, 79), dtype=bool))
        mon = SimpleNamespace(mname='rothe', difficulty=4, mmove=9)
        ag.get_visible_monsters = lambda: [(1, 10, 11, mon, None)]
        ag.global_logic = SimpleNamespace(dive=SimpleNamespace(_ignores_elbereth=lambda m: False))

        # Baseline (flag False): waits for gap 900 -> False at gap 650
        with patch.object(jf_config, 'STARVE_CLOCK', False), \
             patch.object(jf_config, 'P30_FAINT_DANGER_LIVE_V1', False), \
             patch.object(jf_config, 'EARLY_MECH_FIXES_V1', False), \
             patch.object(jf_config, 'EARLY_GRIND_MECH_V1', False), \
             patch.object(jf_config, 'EARLY_FAINT_CHEW_RESCUE_V1', False):
            self.assertFalse(ag.fainting_prayer_due())

        # Enabled (flag True): fires inside the live `not STARVE_CLOCK` path!
        with patch.object(jf_config, 'STARVE_CLOCK', False), \
             patch.object(jf_config, 'P30_FAINT_DANGER_LIVE_V1', True):
            self.assertTrue(ag.fainting_prayer_due())
            self.assertIn('p30-faint-danger', ag._pray_reason)

    def test_shop_conflict_ring_guard_removes_trial_ring_near_shop(self):
        gl = GlobalLogic.__new__(GlobalLogic)
        gl._ring_trial = 4242
        gl._ring_trial_t = 100
        gl._ring_rejected = set()
        gl._remove_ring = MagicMock()

        ring = SimpleNamespace(category=nh.RING_CLASS, equipped=True, glyphs=(4242,), status=Item.UNCURSED)
        shop_mask = np.zeros((21, 79), dtype=bool)
        shop_mask[10, 12] = True
        lv = SimpleNamespace(shop=shop_mask)
        ag = SimpleNamespace(
            env=SimpleNamespace(debug_log=lambda *a, **kw: contextlib.nullcontext()),
            blstats=SimpleNamespace(time=120, y=10, x=10),
            inventory=SimpleNamespace(items=[ring]),
            current_level=lambda: lv,
            get_visible_monsters=lambda: [],
            glyphs=np.zeros((21, 79), dtype=np.int16),
            monster_tracker=SimpleNamespace(peaceful_monster_mask=np.zeros((21, 79), dtype=bool)),
            message='',
        )
        gl.agent = ag

        with patch.object(jf_config, 'P30_SHOP_RING_AND_DEPTH17_V1', False), \
             patch.object(jf_config, 'TRACK_A_SAFETY_V1', False), \
             patch.object(jf_config, 'EARLY_MECH_FIXES_V1', False):
            self.assertFalse(gl.conflict_ring_off().check_condition())

        with patch.object(jf_config, 'P30_SHOP_RING_AND_DEPTH17_V1', True):
            self.assertTrue(gl.conflict_ring_off().check_condition())
            gl.conflict_ring_off().run()
            gl._remove_ring.assert_called_once()
            self.assertIsNone(gl._ring_trial)

    def test_naked_combat_recovery_wields_pack_weapon_when_unarmed_and_naked(self):
        ag = Agent.__new__(Agent)
        ag.env = SimpleNamespace(debug_log=lambda *a, **kw: contextlib.nullcontext())
        ag.character = SimpleNamespace(prop=SimpleNamespace(polymorph=False, blind=False, stun=False, confusion=False))
        ag.blstats = SimpleNamespace(armor_class=10, hitpoints=50, max_hitpoints=60, y=10, x=10, time=500)
        ag._critically_low_hp = lambda: False
        ag._mobile_hostile_adjacent = lambda r=1: True
        ag.get_visible_monsters = lambda: [(1, 10, 11, SimpleNamespace(mname='werewolf', difficulty=5), None)]
        ag.log = MagicMock()
        best_wep = SimpleNamespace(text='a +1 long sword', equipped=False, status=Item.UNCURSED)
        ag.inventory = SimpleNamespace(
            items=SimpleNamespace(main_hand=None),
            get_best_melee_weapon=lambda: best_wep,
            wield=MagicMock(),
        )

        with patch.object(jf_config, 'P30_NAKED_RECOVERY_V1', False), \
             patch.object(jf_config, 'SHOP_SAFE_LYCAN_V1', False), \
             patch.object(jf_config, 'GEAR_RECOVERY_MODE', ''):
            self.assertFalse(ag.naked_combat_recovery().check_condition())

        with patch.object(jf_config, 'P30_NAKED_RECOVERY_V1', True):
            self.assertTrue(ag.naked_combat_recovery().check_condition())
            ag.naked_combat_recovery().run()
            ag.inventory.wield.assert_called_once_with(best_wep)

    def test_grind_xl7_exit_unblocks_soko_route_at_xl7(self):
        gl = GlobalLogic.__new__(GlobalLogic)
        gl.oracle_level = None
        gl.dive = SimpleNamespace(_grind_exited=False)
        gl.agent = SimpleNamespace(
            prayer_failed=False,
            blstats=SimpleNamespace(experience_level=7),
            current_level=lambda: SimpleNamespace(dungeon_number=Level.DUNGEONS_OF_DOOM, level_number=3),
        )
        with patch.dict('os.environ', {'JF_SOKO_MIN_XL': '8', 'JF_SOKO_OVERSHOOT': '0'}), \
             patch.object(jf_config, 'P30_GRIND_XL7_EXIT_V1', False):
            self.assertTrue(gl._soko_route_xp_blocked())
        with patch.dict('os.environ', {'JF_SOKO_MIN_XL': '8', 'JF_SOKO_OVERSHOOT': '0'}), \
             patch.object(jf_config, 'P30_GRIND_XL7_EXIT_V1', True):
            self.assertFalse(gl._soko_route_xp_blocked())

    def test_curse_unlock_wt_guard_blocks_extract_when_still_cursed(self):
        from autoascend import curse_unlock, objects as O
        cloak = SimpleNamespace(is_armor=lambda: True, equipped=True, status=Item.CURSED, objs=[SimpleNamespace(sub=O.ARM_CLOAK)])
        upgrade = SimpleNamespace(
            is_armor=lambda: True, equipped=False, status=Item.UNCURSED,
            is_unambiguous=lambda: True, object=SimpleNamespace(sub=O.ARM_SUIT),
            weight=lambda: 450, get_ac=lambda: -6,
        )
        items = MagicMock()
        items.__iter__.return_value = iter([cloak])
        items.cloak = cloak
        items.suit = None
        items.total_weight = 500
        ag = SimpleNamespace(
            inventory=SimpleNamespace(items=items, wear_best_stuff=lambda: SimpleNamespace(run=lambda: None)),
            character=SimpleNamespace(carrying_capacity=850),
        )
        with patch.object(jf_config, 'P30_CURSE_UNLOCK_WT_GUARD_V1', True), \
             patch.object(curse_unlock, 'item_in_container', return_value=True), \
             patch.object(curse_unlock, 'ensure_in_main_inventory') as mock_ext:
            curse_unlock._restore_and_upgrade_armor(ag, upgrade)
            mock_ext.assert_not_called()


if __name__ == '__main__':
    unittest.main()
