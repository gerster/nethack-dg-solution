import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from nle import nethack as nh

from autoascend.glyph import G, MON
from autoascend.item import Item
from autoascend.level import Level
from autoascend.sokoban.rescue import SokobanRescueMixin


class _DummyRescue(SokobanRescueMixin):
    def __init__(self, agent):
        self.agent = agent


def _glyph_for_monster(name):
    for mnum in range(nh.NUMMONS):
        g = nh.GLYPH_MON_OFF + mnum
        if MON.permonst(g).mname == name:
            return g
    raise AssertionError(f'monster not found: {name}')


class TestExpA14ZeroChurnDropFixes(unittest.TestCase):
    def test_safe_clear_peaceful_strict_allowlist(self):
        glyphs = np.full((10, 10), nh.GLYPH_CMAP_OFF, dtype=int)
        dwarf_g = _glyph_for_monster('dwarf')
        gnome_king_g = _glyph_for_monster('gnome king')
        hobbit_g = _glyph_for_monster('hobbit')
        unicorn_g = _glyph_for_monster('white unicorn')
        human_g = _glyph_for_monster('watchman')
        shk_g = _glyph_for_monster('shopkeeper')
        pet_dwarf_g = nh.GLYPH_PET_OFF + (dwarf_g - nh.GLYPH_MON_OFF)

        glyphs[1, 1] = dwarf_g
        glyphs[1, 2] = gnome_king_g
        glyphs[1, 3] = hobbit_g
        glyphs[2, 1] = unicorn_g
        glyphs[2, 2] = human_g
        glyphs[2, 3] = shk_g
        glyphs[3, 1] = pet_dwarf_g

        r = _DummyRescue(SimpleNamespace(glyphs=glyphs))
        self.assertTrue(r._soko_safe_clear_peaceful(1, 1))
        self.assertTrue(r._soko_safe_clear_peaceful(1, 2))
        self.assertTrue(r._soko_safe_clear_peaceful(1, 3))
        self.assertFalse(r._soko_safe_clear_peaceful(2, 1))
        self.assertFalse(r._soko_safe_clear_peaceful(2, 2))
        self.assertFalse(r._soko_safe_clear_peaceful(2, 3))
        self.assertFalse(r._soko_safe_clear_peaceful(3, 1))
        self.assertFalse(r._soko_safe_clear_peaceful(0, 0))

    def test_pit_walk_break_dijkstra_monotonic_no_oscillation(self):
        # 5x9 corridor where 1-break path goes strictly east toward boulder at (2, 7) and < at (2, 8).
        H, W = 5, 9
        walls = np.ones((H, W), dtype=bool)
        walls[1:4, 1:8] = False
        walls[2, 8] = False
        objects = np.full((H, W), 2378, dtype=np.int16)
        objects[walls] = next(iter(G.WALL))
        objects[2, 8] = next(iter(G.STAIR_UP))
        walkable = ~walls
        glyphs = objects.copy()
        boulder_g = next(iter(G.BOULDER))
        glyphs[2, 7] = boulder_g
        objects[2, 7] = boulder_g

        pos = [2, 2]
        moves = []

        def fake_direction(d):
            if d == 'E':
                pos[1] += 1
            elif d == 'W':
                pos[1] -= 1
            elif d == 'N':
                pos[0] -= 1
            elif d == 'S':
                pos[0] += 1
            moves.append(tuple(pos))
            ag.blstats.y, ag.blstats.x = pos[0], pos[1]

        lv = SimpleNamespace(objects=objects, walkable=walkable, key=lambda: (Level.SOKOBAN, 4))
        pick = SimpleNamespace(
            is_unambiguous=lambda: True,
            object=SimpleNamespace(name='pick-axe'),
            status=Item.UNCURSED,
            text='an uncursed pick-axe',
        )
        ag = SimpleNamespace(
            current_level=lambda: lv,
            blstats=SimpleNamespace(y=pos[0], x=pos[1], hunger_state=1, time=1000),
            glyphs=glyphs,
            monster_tracker=SimpleNamespace(monster_mask=np.zeros((H, W), dtype=bool)),
            calc_direction=lambda y0, x0, y1, x1: ('E' if x1 > x0 else 'W' if x1 < x0 else 'S' if y1 > y0 else 'N'),
            direction=fake_direction,
            search=MagicMock(),
            log=MagicMock(),
            inventory=SimpleNamespace(items=SimpleNamespace(off_hand=None, __iter__=lambda s: iter([pick]))),
        )
        r = _DummyRescue(ag)
        r._bt_pick = lambda: pick
        r._bt_strike = lambda: None
        r._pw_breaks = 0
        r._pw_dig_tries = 0
        r._pw_stuck = 0

        for _ in range(4):
            res = r._soko_pit_walk_break_step({(2, 8)}, walls, (pos[0], pos[1]))
            self.assertIs(res, False)
        self.assertEqual(moves, [(2, 3), (2, 4), (2, 5), (2, 6)])

    def test_soko_junk_throw_item_last_resort_gems_and_spare_weapons(self):
        def _mk_item(cat, name, text, wt=10, eq=False, st=Item.UNCURSED):
            return SimpleNamespace(
                equipped=eq,
                shop_status=Item.NOT_SHOP,
                category=cat,
                status=st,
                text=text,
                objs=[SimpleNamespace(name=name)],
                is_unambiguous=lambda: True,
                is_wand=lambda: cat == nh.WAND_CLASS,
                object=SimpleNamespace(name=name),
                unit_weight=lambda with_content=True: wt,
                count=1,
            )

        excal = _mk_item(nh.WEAPON_CLASS, 'long sword', 'the blessed +5 Excalibur', wt=40, eq=True)
        luckstone = _mk_item(nh.GEM_CLASS, 'luckstone', 'a gray stone', wt=10)
        ruby = _mk_item(nh.GEM_CLASS, 'ruby', 'a red gem', wt=1)
        dagger = _mk_item(nh.WEAPON_CLASS, 'dagger', 'a +0 dagger', wt=10)
        plus_sword = _mk_item(nh.WEAPON_CLASS, 'short sword', 'a +2 short sword', wt=30)

        def _make_r(items_list):
            inv = SimpleNamespace(
                items=items_list,
                get_best_melee_weapon=lambda: excal,
                is_known_empty=lambda i: False,
            )
            ag = SimpleNamespace(
                inventory=inv,
                character=SimpleNamespace(prop=SimpleNamespace(blind=False)),
                blstats=SimpleNamespace(hunger_state=1),
                nutrition=lambda: 1000,
            )
            return _DummyRescue(ag)

        # Must NEVER throw gray stone / luckstone or enchanted +2 weapon
        self.assertIsNone(_make_r([excal, luckstone, plus_sword])._soko_junk_throw_item(last_resort=True))
        # Must pick non-gray gem before spare mundane weapon
        self.assertIs(_make_r([excal, luckstone, ruby, dagger])._soko_junk_throw_item(last_resort=True), ruby)
        # Must fall back to spare mundane +0 dagger when no gem exists
        self.assertIs(_make_r([excal, luckstone, plus_sword, dagger])._soko_junk_throw_item(last_resort=True), dagger)
        # Must NOT return gem/weapon when last_resort=False (zero churn on normal callers)
        self.assertIsNone(_make_r([excal, ruby, dagger])._soko_junk_throw_item(last_resort=False))


if __name__ == '__main__':
    unittest.main()
