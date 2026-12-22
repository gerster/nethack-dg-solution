import types
import unittest
import numpy as np

from autoascend.glyph import G, Hunger
from autoascend.level import Level
from autoascend.sokoban.rescue import SokobanRescueMixin


class _DummyRescue(SokobanRescueMixin):
    def __init__(self, agent, boulders_mask=None):
        self.agent = agent
        self._boulders_mask = boulders_mask

    def soko_boulders(self):
        return self._boulders_mask.copy()


def _make_agent(lv_key, y, x, objects, walkable, glyphs, pick=None, strike=None, hunger=Hunger.NOT_HUNGRY, soko_holes=()):
    lv = types.SimpleNamespace(
        key=lambda: lv_key,
        objects=objects,
        walkable=walkable,
        soko_holes=set(soko_holes),
    )
    bl = types.SimpleNamespace(y=y, x=x, time=1000, hunger_state=hunger)
    mt = types.SimpleNamespace(
        monster_mask=np.zeros_like(walkable, dtype=bool),
        peaceful_monster_mask=np.zeros_like(walkable, dtype=bool),
    )
    inv_items = types.SimpleNamespace(
        off_hand=None,
        main_hand=None,
        get_letter=lambda it: 'p',
        update=lambda force=False: None,
    )
    inv_items.__iter__ = lambda self=inv_items: iter([pick] if pick is not None else [])
    inv = types.SimpleNamespace(
        items=[pick] if pick is not None else [],
        mark_empty=lambda x: None,
    )
    # Give inv.items the attributes expected by _soko_breakthrough_step
    class _InvList(list):
        off_hand = None
        main_hand = None
        def get_letter(self, it):
            return 'p'
        def update(self, force=False):
            return None
    inv.items = _InvList([pick] if pick is not None else [])

    logs = []
    dirs = []
    agent = types.SimpleNamespace(
        current_level=lambda: lv,
        blstats=bl,
        glyphs=glyphs,
        monster_tracker=mt,
        inventory=inv,
        message='',
        single_message='',
        _observation={'misc': [0, 0, 0]},
        log=lambda m: logs.append(m),
        direction=lambda d: dirs.append(d),
        calc_direction=lambda y0, x0, y1, x1: 'l',
        atom_operation=lambda: _NullCtx(),
        step=lambda cmd: None,
        type_text=lambda s: None,
        wield_best_melee_weapon=lambda: None,
    )
    agent._logs = logs
    agent._dirs = dirs
    return agent


class _NullCtx:
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc, tb):
        return False


class TestSokoBreakthrough(unittest.TestCase):
    def test_upper_floor_hole_free_plan_and_hole_avoidance(self):
        H, W = 10, 15
        objects = np.full((H, W), -1, dtype=np.int16)
        walkable = np.zeros((H, W), dtype=bool)
        glyphs = np.zeros((H, W), dtype=np.int16)
        boulders = np.zeros((H, W), dtype=bool)
        # Corridor at row 3, cols 2..8: hero at (3,2), boulders at (3,4),(3,5),(3,6),(3,7), '<' at (3,8)
        for c in range(2, 9):
            walkable[3, c] = True
            objects[3, c] = 0
        st_up = next(iter(G.STAIR_UP))
        objects[3, 8] = st_up
        b_glyph = next(iter(G.BOULDER))
        for c in (4, 5, 6, 7):
            boulders[3, c] = True
            glyphs[3, c] = b_glyph

        pick = types.SimpleNamespace(
            is_unambiguous=lambda: True,
            status=1,
            object=types.SimpleNamespace(name='pick-axe'),
            text='a pick-axe',
        )
        ag = _make_agent((Level.SOKOBAN, 3), 3, 2, objects, walkable, glyphs, pick=pick)
        r = _DummyRescue(ag, boulders)
        r._bt_pick = lambda: pick
        r._bt_strike = lambda: None

        self.assertEqual(r._soko_bt_cap(), 10)
        path, nb = r._soko_bt_plan_path()
        self.assertIsNotNone(path)
        self.assertEqual(nb, 4)
        self.assertEqual(r._soko_bt_min_boulders(), 4)

        # Put an unfilled hole at (3, 3) -> MUST refuse (never walk onto a Sokoban hole!)
        trap = next(iter(G.TRAPS))
        objects[3, 3] = trap
        path2, nb2 = r._soko_bt_plan_path()
        self.assertIsNone(path2)
        self.assertIsNone(nb2)

    def test_bt_breaks_past_3_with_pick_on_41(self):
        H, W = 21, 60
        wall = next(iter(G.WALL))
        objects = np.full((H, W), wall, dtype=np.int16)
        walkable = np.zeros((H, W), dtype=bool)
        glyphs = np.full((H, W), wall, dtype=np.int16)
        boulders = np.zeros((H, W), dtype=bool)
        b_glyph = next(iter(G.BOULDER))
        # Prize for soko-4a is (x=42, tty_row=15) -> (y=14, x=42). 1-wide corridor at row 14: hero (14,40), boulder (14,41), prize (14,42)
        for c in (40, 41, 42):
            objects[14, c] = 0
            glyphs[14, c] = 0
            walkable[14, c] = True
        boulders[14, 41] = True
        glyphs[14, 41] = b_glyph
        pick = types.SimpleNamespace(
            is_unambiguous=lambda: True,
            status=1,
            object=types.SimpleNamespace(name='pick-axe'),
            text='a pick-axe',
        )
        ag = _make_agent((Level.SOKOBAN, 1), 14, 40, objects, walkable, glyphs, pick=pick, hunger=Hunger.WEAK)
        r = _DummyRescue(ag, boulders)
        r._bh_tags = {(Level.SOKOBAN, 1): 'soko-4a'}
        r._soko_breakthrough = (Level.SOKOBAN, 1)
        r._bt_start = 900
        r._bt_breaks = 4  # Previously aborted at >= 3!
        r._bt_tries = 4
        r._bt_pick = lambda: pick
        r._bt_strike = lambda: None

        def _fake_step(cmd):
            ag.message = 'The boulder falls apart.'
            glyphs[14, 41] = 0
            r._boulders_mask[14, 41] = False

        ag.step = _fake_step
        res = r._soko_breakthrough_step()
        self.assertIs(res, False)
        self.assertEqual(r._bt_breaks, 5)

    def test_upper_floor_climbs_up_stair_when_reached(self):
        H, W = 10, 15
        objects = np.full((H, W), -1, dtype=np.int16)
        walkable = np.zeros((H, W), dtype=bool)
        glyphs = np.zeros((H, W), dtype=np.int16)
        boulders = np.zeros((H, W), dtype=bool)
        st_up = next(iter(G.STAIR_UP))
        objects[3, 8] = st_up
        walkable[3, 8] = True
        ag = _make_agent((Level.SOKOBAN, 2), 3, 8, objects, walkable, glyphs)
        r = _DummyRescue(ag, boulders)
        r._soko_breakthrough = (Level.SOKOBAN, 2)
        r._bt_start = 950
        r._bt_breaks = 2
        r._bt_tries = 2
        res = r._soko_breakthrough_step()
        self.assertIs(res, True)
        self.assertEqual(ag._dirs, ['<'])
        self.assertIsNone(r._soko_breakthrough)


if __name__ == '__main__':
    unittest.main()
