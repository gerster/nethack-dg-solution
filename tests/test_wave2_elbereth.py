"""Unit tests for Wave 2 Elbereth burner, athame/digging engraving, empty-wand return, and wand conservation."""
import types
import unittest
import numpy as np

from autoascend import jf_config
from autoascend.agent import Agent
from autoascend.glyph import SS
from autoascend.item import Item
from autoascend.level import Level


def _make_item(name, *, wand=False, weapon=False, status=Item.UNCURSED, ench=0, uses=None, comment=''):
    return types.SimpleNamespace(
        is_wand=lambda: wand,
        is_weapon=lambda: weapon,
        is_unambiguous=lambda: True,
        object=types.SimpleNamespace(name=name),
        status=status,
        enchantment=ench,
        uses=uses,
        comment=comment,
        text=f'an uncursed {name}',
    )


def _make_agent(items, *, dnum=Level.DUNGEONS_OF_DOOM, hp=80, max_hp=80, blind=False):
    ag = object.__new__(Agent)
    ag.character = types.SimpleNamespace(prop=types.SimpleNamespace(blind=blind, polymorph=False))
    ag.blstats = types.SimpleNamespace(y=5, x=5, hitpoints=hp, max_hitpoints=max_hp)
    lv = types.SimpleNamespace(
        dungeon_number=dnum,
        key=lambda: (dnum, 1),
        objects=np.full((21, 79), SS.S_room, dtype=np.int32),
    )
    ag.current_level = lambda: lv
    ag.inventory = types.SimpleNamespace(items=items, is_known_empty=lambda _i: False)
    ag.has_free_hand = lambda: True
    ag._forbidden_engrave_position = None
    ag._last_engrave_material_refusal = None
    return ag


class TestWave2Elbereth(unittest.TestCase):
    def test_soko_dig_wand_enabled_by_default(self):
        self.assertTrue(jf_config.SOKO_DIG_WAND_ELBERETH_V1)

    def test_athame_beats_wand_and_works_when_allow_wand_false(self):
        ath = _make_item('athame', weapon=True, status=Item.UNCURSED, ench=0)
        wfire = _make_item('fire', wand=True, status=Item.UNCURSED)
        ag = _make_agent([wfire, ath])
        self.assertIs(ag._elbereth_wand(allow_wand=True), ath)
        self.assertIs(ag._elbereth_wand(allow_wand=False), ath)

    def test_unknown_or_cursed_athame_rejected_per_engrave_c_1086(self):
        ath_unk = _make_item('athame', weapon=True, status=Item.UNKNOWN, ench=0)
        ath_cur = _make_item('athame', weapon=True, status=Item.CURSED, ench=0)
        ath_dull = _make_item('athame', weapon=True, status=Item.UNCURSED, ench=-3)
        ag = _make_agent([ath_unk, ath_cur, ath_dull])
        self.assertIsNone(ag._elbereth_wand(allow_wand=False))

    def test_allow_wand_false_preserves_fire_wand_charges(self):
        wfire = _make_item('fire', wand=True, status=Item.UNCURSED)
        ag = _make_agent([wfire])
        self.assertIs(ag._elbereth_wand(allow_wand=True), wfire)
        self.assertIsNone(ag._elbereth_wand(allow_wand=False))

    def test_sokoban_prefers_digging_wand_over_fire(self):
        wfire = _make_item('fire', wand=True, status=Item.UNCURSED)
        wdig = _make_item('digging', wand=True, status=Item.UNCURSED)
        ag_main = _make_agent([wfire, wdig], dnum=Level.DUNGEONS_OF_DOOM)
        self.assertIs(ag_main._elbereth_wand(), wfire)
        ag_soko = _make_agent([wfire, wdig], dnum=Level.SOKOBAN)
        self.assertIs(ag_soko._elbereth_wand(), wdig)

    def test_can_engrave_blocks_dust_retry_after_material_refusal(self):
        ag = _make_agent([])
        self.assertTrue(ag.can_engrave())
        ag._last_engrave_material_refusal = ((Level.DUNGEONS_OF_DOOM, 1), 5, 5)
        self.assertFalse(ag.can_engrave())
        # With a permanent burner available, can still engrave over existing BURN/ENGRAVE
        ag.inventory.items = [_make_item('fire', wand=True, status=Item.UNCURSED)]
        self.assertTrue(ag.can_engrave())


if __name__ == '__main__':
    unittest.main()
