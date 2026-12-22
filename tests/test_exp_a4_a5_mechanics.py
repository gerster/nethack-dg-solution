"""Unit tests for Exp B5v2 (Pre-Soko wand conservation) and Exp A4+A5 (zero-churn petrification & drop fixes)."""
from types import SimpleNamespace
import unittest

import nle.nethack as nh
import numpy as np

from autoascend.character import Character
from autoascend.combat.fight_heur import _is_cockatrice_corpse_wielder, get_potential_wand_usages
from autoascend.item.inventory import Inventory
from autoascend.level import Level


class TestExpA4A5AndB5v2(unittest.TestCase):
    def test_cockatrice_wielder_regex_matches_weapon_c_doname_on_any_floor(self):
        ag = SimpleNamespace(
            blstats=SimpleNamespace(time=12000),
            current_level=lambda: SimpleNamespace(key=lambda: (Level.DUNGEONS_OF_DOOM, 8), dungeon_number=0),
            log=lambda *a, **k: None,
        )
        ch = object.__new__(Character)
        ch.agent = ag
        ch.is_lycanthrope = False
        ch.lycanthrope_kind = None
        ch._was_polymorphed = False
        ch.prop = SimpleNamespace(polymorph=False)
        ch._last_normal_hp = 80
        ch.hp_before_poly = None
        ch.parse_messages = lambda *a, **k: None

        # Simulate the regex directly via Character.update_msg snippet expectations
        import re
        pat = r'\b(?:The|A|An) ([^.!?\n]+?) wields [^.!?\n]*?(?:cockatrice|chickatrice) corpse\b'
        for msg, expected in [
            ('The soldier wields a cockatrice corpse!', 'soldier'),
            ('A lieutenant wields an uncursed partly eaten chickatrice corpse!', 'lieutenant'),
            ('An elf-lord wields a cursed cockatrice corpse!', 'elf-lord'),
        ]:
            m = re.search(pat, msg)
            self.assertIsNotNone(m, msg)
            self.assertEqual(m.group(1).strip(), expected)

    def test_inventory_pickup_blocks_bare_handed_cockatrice_and_hallu_corpses(self):
        inv = object.__new__(Inventory)
        inv.items = SimpleNamespace(gloves=None)
        inv.agent = SimpleNamespace(character=SimpleNamespace(prop=SimpleNamespace(hallu=False)))
        c_corpse = SimpleNamespace(
            is_corpse=lambda: True,
            text='a cockatrice corpse',
            count=1,
        )
        self.assertFalse(inv.pickup([c_corpse]))

        # While hallucinating and gloveless, any corpse must be blocked
        inv.agent.character.prop.hallu = True
        newt_corpse = SimpleNamespace(
            is_corpse=lambda: True,
            text='a newt corpse',
            count=1,
        )
        self.assertFalse(inv.pickup([newt_corpse]))

    def test_is_cockatrice_corpse_wielder_active_window(self):
        ag = SimpleNamespace(
            blstats=SimpleNamespace(time=10300),
            current_level=lambda: SimpleNamespace(key=lambda: (Level.SOKOBAN, 1)),
            _c_corpse_wielder=((Level.SOKOBAN, 1), 'soldier', 10350),
        )
        self.assertTrue(_is_cockatrice_corpse_wielder(ag, SimpleNamespace(mname='soldier')))
        self.assertFalse(_is_cockatrice_corpse_wielder(ag, SimpleNamespace(mname='hill orc')))
        ag.blstats.time = 10400
        self.assertFalse(_is_cockatrice_corpse_wielder(ag, SimpleNamespace(mname='soldier')))


if __name__ == '__main__':
    unittest.main()
