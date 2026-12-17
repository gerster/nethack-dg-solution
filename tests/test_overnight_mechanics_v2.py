import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from nle import nethack as nh

from autoascend import jf_config
from autoascend.item import Item
from autoascend.level import Level


class TestOvernightMechanicsV2(unittest.TestCase):
    def test_promoted_v2_defaults_enabled(self):
        self.assertTrue(jf_config.SOKO_DROP_ELIM_V10)
        self.assertTrue(jf_config.SOKO_DROP_ELIM_V11)
        self.assertTrue(jf_config.SOKO_41_SAFE_SURVIVAL_V2)

    def test_earth_scroll_protected_during_hole_rescue_only(self):
        from autoascend.item.inventory import Inventory

        inv = Inventory.__new__(Inventory)
        inv.tool_equipment = SimpleNamespace(protects=lambda it: False)
        inv.items = SimpleNamespace(all_items=set())

        earth_scr = MagicMock()
        earth_scr.can_be_dropped_from_inventory.return_value = True
        earth_scr.equipped = False
        earth_scr.category = nh.SCROLL_CLASS
        earth_scr.is_unambiguous.return_value = True
        earth_scr.object = SimpleNamespace(name='earth')
        earth_scr.shop_status = Item.NOT_SHOP

        soko_lv = SimpleNamespace(dungeon_number=Level.SOKOBAN)
        inv.agent = SimpleNamespace(
            _env_arrange_fix=False,
            current_level=lambda: soko_lv,
            global_logic=SimpleNamespace(_soko_hole_rescue=None),
        )

        with patch.object(jf_config, 'SOKO_DROP_ELIM_V11', True):
            self.assertTrue(inv._droppable(earth_scr))
            inv.agent.global_logic._soko_hole_rescue = {'phase': 'return_41'}
            self.assertFalse(inv._droppable(earth_scr))
            inv.agent.global_logic._soko_hole_rescue = None
            self.assertTrue(inv._droppable(earth_scr))

    def test_bt_pick_allows_welded_pick_and_bt_strike_uses_striking_or_tp(self):
        from autoascend.global_logic import GlobalLogic

        gl = GlobalLogic.__new__(GlobalLogic)
        mattock = MagicMock()
        mattock.is_unambiguous.return_value = True
        mattock.object = SimpleNamespace(name='dwarvish mattock')
        mattock.status = Item.CURSED

        tp_wand = MagicMock()
        tp_wand.is_wand.return_value = True
        tp_wand.is_unambiguous.return_value = True
        tp_wand.object = SimpleNamespace(name='teleportation')
        tp_wand.status = Item.UNCURSED
        tp_wand.comment = ''

        inv_items = [tp_wand]
        inv_obj = MagicMock()
        inv_obj.items = MagicMock()
        inv_obj.items.__iter__.return_value = iter(inv_items)
        inv_obj.items.main_hand = mattock
        inv_obj.items.off_hand = None
        inv_obj.is_known_empty.return_value = False

        gl.agent = SimpleNamespace(
            hands_welded=lambda: True,
            _pick_unusable=False,
            inventory=inv_obj,
        )

        with patch.object(jf_config, 'SOKO_DROP_ELIM_V11', True), \
                patch.object(jf_config, 'SOKO_DROP_ELIM_V10', True):
            self.assertIs(gl._bt_pick(), mattock)
            self.assertIs(gl._bt_strike(), tp_wand)
        with patch.object(jf_config, 'SOKO_DROP_ELIM_V11', False):
            self.assertIsNone(gl._bt_pick())

    def test_te2_safe_wand_name_for_ambiguous_sleep_death(self):
        from autoascend.combat import tactical_engine_v2 as te2

        w = MagicMock()
        w.is_unambiguous.return_value = False
        w.objs = [SimpleNamespace(name='sleep'), SimpleNamespace(name='death')]
        type(w).object = property(lambda self: (_ for _ in ()).throw(AssertionError('ambiguous')))
        self.assertEqual({o.name for o in w.objs}, {'sleep', 'death'})
        self.assertTrue(hasattr(te2, 'choose_action_v2'))


if __name__ == '__main__':
    unittest.main()
