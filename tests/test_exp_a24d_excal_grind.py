import types
import unittest

from autoascend.dive_logic import DiveLogic
from autoascend.global_logic import GlobalLogic
from autoascend.glyph import Hunger


def _make_blstats(**kw):
    defaults = dict(
        y=5,
        x=5,
        hitpoints=60,
        max_hitpoints=70,
        armor_class=-2,
        experience_level=6,
        time=9000,
        hunger_state=Hunger.NOT_HUNGRY,
        depth=3,
        carrying_capacity=0,
        prop_mask=0,
    )
    defaults.update(kw)
    return types.SimpleNamespace(**defaults)


def _make_item(text, *, name='', unambiguous=True, content=None):
    it = types.SimpleNamespace(
        text=text,
        object=types.SimpleNamespace(name=name),
        is_unambiguous=lambda: unambiguous,
    )
    if content is not None:
        it.content = content
    return it


class _FakeItems(list):
    def __init__(self, items, main_hand=None):
        super().__init__(items)
        self.main_hand = main_hand


class TestExpA24dExcalGrind(unittest.TestCase):
    def _make_gl(self, *, xl=6, hp=60, hpmax=70, hunger=Hunger.NOT_HUNGRY,
                 hostile=False, can_engrave=True, has_tool=False, welded=False):
        gl = GlobalLogic.__new__(GlobalLogic)
        ag = types.SimpleNamespace(
            blstats=_make_blstats(
                experience_level=xl,
                hitpoints=hp,
                max_hitpoints=hpmax,
                hunger_state=hunger,
            ),
            hostile_near=lambda r=6: hostile,
            can_engrave=lambda: can_engrave,
            hands_welded=lambda: welded,
            current_level=lambda: types.SimpleNamespace(key=lambda: (0, 2)),
            character=types.SimpleNamespace(prop=types.SimpleNamespace(hallu=False)),
            monster_tracker=types.SimpleNamespace(peaceful_monster_mask=None),
            get_visible_monsters=lambda: [],
            inventory=types.SimpleNamespace(items=_FakeItems([])),
        )
        gl.agent = ag
        gl.dive = types.SimpleNamespace(
            digging_tool=lambda: (_make_item('a pick-axe', name='pick-axe') if has_tool else None),
            _water_demon_levels=set(),
            _demon_vigil_until=-1,
        )
        return gl

    def test_xl6_safe_excalibur_dip_allowed_when_healthy_calm_and_can_engrave(self):
        gl = self._make_gl(xl=6, hp=60, hpmax=70, has_tool=False)
        self.assertTrue(gl._safe_to_dip())

        gl_tool = self._make_gl(xl=6, hp=60, hpmax=70, has_tool=True, welded=False)
        self.assertTrue(gl_tool._safe_to_dip())

    def test_xl6_safe_excalibur_dip_blocked_by_safety_guards(self):
        # Below 85% HP
        self.assertFalse(self._make_gl(xl=6, hp=58, hpmax=70)._safe_to_dip())
        # Hungry
        self.assertFalse(self._make_gl(xl=6, hp=65, hpmax=70, hunger=Hunger.HUNGRY)._safe_to_dip())
        # Hostile nearby
        self.assertFalse(self._make_gl(xl=6, hp=65, hpmax=70, hostile=True)._safe_to_dip())
        # Cannot engrave Elbereth against 1/30 water demon
        self.assertFalse(self._make_gl(xl=6, hp=65, hpmax=70, can_engrave=False)._safe_to_dip())
        # Welded weapon with digging tool
        self.assertFalse(self._make_gl(xl=6, hp=65, hpmax=70, has_tool=True, welded=True)._safe_to_dip())
        # XL 5 still refused
        self.assertFalse(self._make_gl(xl=5, hp=70, hpmax=70)._safe_to_dip())

    def _make_dive(self, *, xl=7, ac=-2, time=10000, items=(), dig_tool=None):
        dl = DiveLogic.__new__(DiveLogic)
        dl.agent = types.SimpleNamespace(
            blstats=_make_blstats(experience_level=xl, armor_class=ac, time=time),
            inventory=types.SimpleNamespace(items=_FakeItems(list(items))),
            prayer_failed=False,
            _friday13_unluck=False,
            _tactical_logger=None,
            log=lambda *a, **k: None,
        )
        dl.fed_for_dive = lambda: True
        dl.prayer_ready_for_dive = lambda: True
        dl.hp_ready_for_dive = lambda: True
        dl.digging_tool = lambda: dig_tool
        return dl

    def test_xl7_excal_grind_exit_requires_excal_strong_ac_and_pick_or_t13000(self):
        excal = _make_item('a +1 Excalibur (weapon in hand)', name='long sword')
        pick = _make_item('an uncursed pick-axe', name='pick-axe')
        mith = _make_item('a +0 dwarvish mithril-coat (being worn)', name='dwarvish mithril-coat')

        # Excalibur + AC<=-2 + pick -> exits early at XL 7
        self.assertTrue(self._make_dive(xl=7, ac=-2, time=9000, items=[excal, pick], dig_tool=pick).first_level_done())
        # Excalibur + mithril-coat (even with AC 0) + pick -> exits early at XL 7
        self.assertTrue(self._make_dive(xl=7, ac=0, time=9000, items=[excal, mith, pick], dig_tool=pick).first_level_done())
        # Excalibur + AC<=-2 + no pick at t=13000 -> exits early at XL 7
        self.assertTrue(self._make_dive(xl=7, ac=-2, time=13000, items=[excal]).first_level_done())

        # Missing Excalibur at t=10000 -> stays grinding
        self.assertFalse(self._make_dive(xl=7, ac=-3, time=10000, items=[pick], dig_tool=pick).first_level_done())
        # Soft AC (+1, no mithril) even with Excalibur + pick -> stays grinding
        self.assertFalse(self._make_dive(xl=7, ac=1, time=10000, items=[excal, pick], dig_tool=pick).first_level_done())
        # Missing pick before t=13000 -> stays grinding
        self.assertFalse(self._make_dive(xl=7, ac=-3, time=10000, items=[excal]).first_level_done())

    def test_xl7_stagnation_exit_at_t15000(self):
        self.assertFalse(self._make_dive(xl=7, ac=2, time=14999, items=[]).first_level_done())
        self.assertTrue(self._make_dive(xl=7, ac=2, time=15000, items=[]).first_level_done())


if __name__ == '__main__':
    unittest.main()
