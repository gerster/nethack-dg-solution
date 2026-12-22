"""Unit tests for Exp A8 zero-churn Sokoban loop, hole-rescue, and breakthrough fixes."""
import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import nle.nethack as nh

from autoascend.glyph import G, Hunger, SS
from autoascend.level import Level
from autoascend.sokoban.rescue import SokobanRescueMixin


class _DummyRescue(SokobanRescueMixin):
    _SOKO_FILLABLE = G.TRAPS

    def __init__(self, agent):
        self.agent = agent


def _make_agent(pos=(14, 50), hp=110, hpmax=110, time=20000):
    H, W = 21, 79
    objects = np.full((H, W), SS.S_room, dtype=np.int32)
    glyphs = np.full((H, W), int(SS.S_room), dtype=np.int32)
    walkable = np.ones((H, W), dtype=bool)
    mon_mask = np.zeros((H, W), dtype=bool)
    pea_mask = np.zeros((H, W), dtype=bool)
    lv = SimpleNamespace(
        dungeon_number=Level.SOKOBAN,
        level_number=1,
        key=lambda: (Level.SOKOBAN, 1),
        objects=objects,
        walkable=walkable,
        soko_holes=set(),
        forbidden_until=np.zeros((H, W), dtype=np.int64),
    )
    bl = SimpleNamespace(
        y=pos[0], x=pos[1], hitpoints=hp, max_hitpoints=hpmax,
        hunger_state=Hunger.NOT_HUNGRY, time=time,
    )
    inv_items = MagicMock()
    inv_items.__iter__ = lambda self: iter(self._list)
    inv_items._list = []
    inv_items.update = MagicMock()
    inv_items.get_letter = MagicMock(return_value='r')

    agent = SimpleNamespace(
        blstats=bl,
        glyphs=glyphs,
        current_level=lambda: lv,
        monster_tracker=SimpleNamespace(monster_mask=mon_mask, peaceful_monster_mask=pea_mask),
        character=SimpleNamespace(prop=SimpleNamespace(blind=False, hallu=False, polymorph=False)),
        inventory=SimpleNamespace(items=inv_items),
        log=MagicMock(),
        search=MagicMock(),
        add_bad_luck=MagicMock(),
        step=MagicMock(),
        type_text=MagicMock(),
        update_state=MagicMock(),
        atom_operation=lambda **kw: contextlib.nullcontext(),
        hostile_near=MagicMock(return_value=False),
        get_visible_monsters=MagicMock(return_value=[]),
        bfs=MagicMock(return_value=np.full((H, W), -1, dtype=np.int32)),
        _soko_terrain_refresh=MagicMock(return_value=True),
        _soko_break_boulder_toward_stairs=MagicMock(return_value=False),
        _soko_clear_monster_toward_stairs=MagicMock(return_value=False),
        calc_direction=lambda y0, x0, y1, x1: {(-1, 0): 'n', (1, 0): 's', (0, -1): 'w', (0, 1): 'e'}[(y1 - y0, x1 - x0)],
        direction=MagicMock(),
        go_to=MagicMock(),
        _is_floating_eye_at=MagicMock(return_value=False),
        _feye_safe_attack=MagicMock(return_value=False),
        single_message='',
        message='',
    )
    return agent, lv


class TestExpA8HoleRescueAndBreakthrough(unittest.TestCase):
    def test_should_act_ignores_unreachable_zoo_monsters_across_cut_hole(self):
        agent, lv = _make_agent(pos=(15, 50))
        dis = np.full((21, 79), -1, dtype=np.int32)
        dis[15, 50] = 0
        dis[14, 50] = 1
        # Zoo monster at (15, 48) is dist=2 across the cut hole (15, 49) -> dis == -1
        agent.bfs = MagicMock(return_value=dis)
        agent.hostile_near = MagicMock(side_effect=lambda r: r >= 2)
        agent.get_visible_monsters = MagicMock(return_value=[(0, 15, 48, SimpleNamespace(mname='leocrotta'), 0)])
        r = _DummyRescue(agent)
        r._soko_hole_rescue = dict(
            hole=(15, 49), stance=(15, 50), step_dir=(0, -1), exit_mode='pick',
            phase='plug', started=19900, tries=0, checked_cells=[],
        )
        self.assertTrue(r._soko_41_hole_rescue_should_act())

        # Reachable monster within dist 3 DOES yield False so combat clears it first
        dis[13, 50] = 2
        agent.get_visible_monsters = MagicMock(return_value=[(0, 13, 50, SimpleNamespace(mname='troll'), 0)])
        self.assertFalse(r._soko_41_hole_rescue_should_act())

    def test_atomic_step_and_read_from_adjacent_tile(self):
        agent, lv = _make_agent(pos=(14, 50))
        lv.objects[15, 49] = int(next(iter(G.TRAPS)))
        lv.soko_holes.add((15, 49))
        scroll = SimpleNamespace(
            category=nh.SCROLL_CLASS, is_unambiguous=lambda: True,
            object=SimpleNamespace(name='earth'), shop_status=0, count=1, text='a scroll of earth',
        )
        agent.inventory.items._list = [scroll]

        def _dir(d):
            if d == 's':
                agent.blstats.y = 15
                agent.blstats.x = 50
            elif d == 'w':
                agent.blstats.x = 49

        agent.direction = MagicMock(side_effect=_dir)

        def _read_refresh(_lv, push_boundary=False):
            if agent.step.called:
                lv.objects[15, 49] = int(SS.S_room)
                lv.soko_holes.discard((15, 49))
            return True

        agent._soko_terrain_refresh = MagicMock(side_effect=_read_refresh)
        r = _DummyRescue(agent)
        r._soko_41_earth_scroll = lambda: scroll
        r.soko_boulders = lambda: np.zeros((21, 79), dtype=bool)
        r._soko_hole_rescue = dict(
            hole=(15, 49), stance=(15, 50), step_dir=(0, -1), exit_mode='pick',
            phase='plug', started=19900, tries=0, checked_cells=[[16, 34]],
        )
        r._soko_41_hole_rescue_step()
        # Stepped to (15, 50), immediately read scroll, plugged (15, 49), and cleared job!
        self.assertTrue(agent.step.called)
        self.assertIsNone(r._soko_hole_rescue)

    def test_cursed_earth_one_push_plugs_corridor_hole(self):
        agent, lv = _make_agent(pos=(11, 50))
        lv.objects[12, 50] = int(next(iter(G.TRAPS)))
        lv.soko_holes.add((12, 50))
        scroll = SimpleNamespace(
            category=nh.SCROLL_CLASS, is_unambiguous=lambda: True,
            object=SimpleNamespace(name='earth'), shop_status=0, count=1, text='a scroll of earth',
        )
        agent.inventory.items._list = [scroll]
        dirs = []

        def _dir(d):
            dirs.append(d)
            if d == 'n':
                agent.blstats.y = 10
            elif d == 's':
                agent.blstats.y = 11
                lv.objects[12, 50] = int(SS.S_room)
                lv.soko_holes.discard((12, 50))

        agent.direction = MagicMock(side_effect=_dir)
        r = _DummyRescue(agent)
        r._soko_41_earth_scroll = lambda: scroll
        r.soko_boulders = lambda: np.zeros((21, 79), dtype=bool)
        r._soko_hole_rescue = dict(
            hole=(12, 50), stance=(11, 50), step_dir=(1, 0), exit_mode='pick',
            phase='plug', started=19900, tries=0, checked_cells=[[16, 34]],
        )
        r._soko_41_hole_rescue_step()
        # Stepped north to (10, 50) then pushed south into (12, 50) -> hole plugged!
        self.assertEqual(dirs, ['n', 's'])
        self.assertIsNone(r._soko_hole_rescue)
        self.assertFalse(getattr(r, '_soko_hole_rescue_failed', False))

    def test_missing_or_wallbacked_cursed_scroll_retries_second_44_scroll(self):
        agent, lv = _make_agent(pos=(15, 50))
        lv.objects[16, 49] = int(next(iter(G.TRAPS)))
        lv.soko_holes.add((16, 49))
        r = _DummyRescue(agent)
        r._soko_41_earth_scroll = lambda: None
        r._soko_hole_rescue = dict(
            hole=(16, 49), stance=(16, 50), step_dir=(0, -1), exit_mode='pick',
            phase='plug', started=19900, tries=50, checked_cells=[[14, 33]],
        )
        r._soko_41_hole_rescue_step()
        self.assertIsNotNone(r._soko_hole_rescue)
        self.assertEqual(r._soko_hole_rescue['phase'], 'fetch_44')
        self.assertEqual(r._soko_hole_rescue['scroll_retries'], 1)
        self.assertFalse(getattr(r, '_soko_hole_rescue_failed', False))


if __name__ == '__main__':
    unittest.main()
