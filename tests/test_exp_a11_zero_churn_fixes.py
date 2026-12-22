"""Unit tests for Exp A11v3 strictly zero-churn Sokoban & FIND_SOKOBAN bugfixes."""
import unittest
from types import SimpleNamespace

import nle.nethack as nh
import numpy as np

from autoascend.combat.agent_combat import AgentCombatMixin
from autoascend.level import Level
from autoascend.sokoban.rescue import SokobanRescueMixin


class _FakeItem:
    def __init__(self, name, category=nh.WEAPON_CLASS, *, equipped=False, empty=False,
                 shop_status=0, comment=''):
        self.text = f'a {name}'
        self.category = category
        self.equipped = equipped
        self.shop_status = shop_status
        self.comment = comment
        self.object = SimpleNamespace(name=name)
        self.objs = [self.object]
        self.status = 0
        self.count = 1

    def is_unambiguous(self):
        return True

    def is_wand(self):
        return self.category == nh.WAND_CLASS

    def unit_weight(self, with_content=True):
        return 10


class TestExpA11v3ZeroChurnFixes(unittest.TestCase):
    def test_feye_safe_attack_throws_junk_in_soko_corridor_blocker_mode(self):
        """Regression: _feye_safe_attack previously passed _ranged_set=None to ranged_priority(),
        making _feye_junk() dead code whenever permitted_ranged_set() returned (None, None)."""
        fired = []
        junk = _FakeItem('tallow candle', category=nh.TOOL_CLASS)

        class _DummyAgent(AgentCombatMixin):
            pass

        ag = _DummyAgent()
        ag.blstats = SimpleNamespace(y=10, x=50)
        ag.character = SimpleNamespace(prop=SimpleNamespace(polymorph=False))
        ag.inventory = SimpleNamespace(get_best_ranged_set=lambda: (None, None))
        ag._feye_junk = lambda: None
        ag.current_level = lambda: SimpleNamespace(dungeon_number=Level.SOKOBAN)
        ag.global_logic = SimpleNamespace(_soko_junk_throw_item=lambda last_resort=False: junk if last_resort else None)
        ag.monster_tracker = SimpleNamespace(peaceful_monster_mask=np.zeros((21, 79), dtype=bool))
        ag.calc_direction = lambda y0, x0, y1, x1: 'N'
        ag.log = lambda msg: None
        ag.fire = lambda item, d: fired.append((item, d)) or True

        # Default mode (Pre-Soko / normal combat): no change
        self.assertFalse(ag._feye_safe_attack(9, 50))
        self.assertEqual(fired, [])

        # Sokoban corridor-blocker mode: throws safe junk at adjacent eye
        self.assertTrue(ag._feye_safe_attack(9, 50, allow_soko_junk=True))
        self.assertEqual(fired, [(junk, 'N')])

    def test_soko_junk_throw_never_throws_wand_of_wishing(self):
        """Regression: s979000177 threw a (0:0) wand of wishing as last-resort junk."""
        wish_wand = _FakeItem('wishing', category=nh.WAND_CLASS, empty=True, comment='EMPT')
        other_wand = _FakeItem('nothing', category=nh.WAND_CLASS, empty=True, comment='EMPT')

        class _DummyRescue(SokobanRescueMixin):
            pass

        r = _DummyRescue()
        r.agent = SimpleNamespace(
            inventory=SimpleNamespace(
                items=[wish_wand],
                is_known_empty=lambda it: True,
            ),
            character=SimpleNamespace(prop=SimpleNamespace(blind=False)),
            blstats=SimpleNamespace(hunger_state=1),
        )
        self.assertIsNone(r._soko_junk_throw_item(last_resort=True))
        r.agent.inventory.items = [wish_wand, other_wand]
        self.assertIs(r._soko_junk_throw_item(last_resort=True), other_wand)


if __name__ == '__main__':
    unittest.main()
