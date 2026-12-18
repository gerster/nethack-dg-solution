"""Unit tests for the 7 promoted NetHack 3.6.7 Sokoban mechanics on feat/soko-drop-combat."""

import contextlib
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from nle import nethack as nh

from autoascend import jf_config
from autoascend.global_logic import GlobalLogic, Level
from autoascend.glyph import G
from autoascend.item.item import Item
from autoascend.soko_fixed_items import EARTH_CELLS, observe_first_visit


def _fake_item(
    name,
    category,
    *,
    wt=10,
    count=1,
    equipped=False,
    status=Item.UNCURSED,
    shop_status=Item.NOT_SHOP,
    text=None,
    is_wand=False,
    is_thrown=False,
    unambiguous=True,
    droppable=True,
):
    obj = SimpleNamespace(name=name)
    it = SimpleNamespace(
        objs=[obj],
        object=obj,
        category=category,
        count=count,
        equipped=equipped,
        status=status,
        shop_status=shop_status,
        text=text or f'an uncursed {name}',
        comment='',
        dmg_bonus=None,
        glyphs=[1900],
        is_unambiguous=lambda: unambiguous,
        is_wand=lambda: is_wand,
        is_thrown_projectile=lambda: is_thrown,
        is_container=lambda: False,
        unit_weight=lambda with_content=True, _w=wt: _w,
        weight=lambda _w=wt * count: _w,
        can_be_dropped_from_inventory=lambda _d=droppable: _d,
        has_known_empty_charges=lambda: False,
    )
    return it


class _FakeInventoryList(list):
    def __init__(self, items, *, main_hand=None, off_hand=None, suit=None, shirt=None, cloak=None, helm=None, gloves=None, boots=None):
        super().__init__(items)
        self.all_items = items
        self.main_hand = main_hand
        self.off_hand = off_hand
        self.suit = suit
        self.shirt = shirt
        self.cloak = cloak
        self.helm = helm
        self.gloves = gloves
        self.boots = boots

    def update(self, force=False):
        return None

    def free_slots(self):
        return 10


class TestSokoDropSprintV1(unittest.TestCase):
    def test_all_seven_promoted_flags_default_true(self):
        for flag in (
            'SOKO_FIXED_EARTH_ID_V1',
            'SOKO_EARTH_RESCUE_FIX_V1',
            'FIND_SOKO_DIG_GUARD_V1',
            'SOKO_RAY_COVER_V4',
            'SOKO_41_PRIZE_ACCESS_V1',
            'SOKO_TELEPORT_WAND_RESCUE_V1',
            'SOKO_SQUEEZE_PINNED_V1',
        ):
            self.assertTrue(getattr(jf_config, flag), f'{flag} must default True after promotion')

    def test_soko_fixed_earth_id_allows_direct_nle_adapter(self):
        """SOKO_FIXED_EARTH_ID_V1 (dat/sokoban.des:86-87,150-151) enables 4:4 earth-scroll ID without native_interface_enabled."""
        from autoascend.soko_maps import MAPS

        raw = MAPS['soko4-1']
        H, W = 21, 79
        floor_g = next(iter(G.FLOOR))
        wall_g = next(iter(G.WALL))
        objs = np.full((H, W), floor_g, dtype=np.int16)
        oy, ox = 2, 10
        for r, line in enumerate(raw):
            for c, ch in enumerate(line):
                if ch in ('-', '|'):
                    objs[oy + r, ox + c] = wall_g
        ey, ex = EARTH_CELLS['soko4-1'][0]
        pos = (oy + ey, ox + ex)

        scroll = _fake_item('earth', nh.SCROLL_CLASS, text='a scroll labeled FOOBIE BLETCH', unambiguous=False)
        scroll.objs = [SimpleNamespace(name='identify'), SimpleNamespace(name='earth')]
        scroll.glyphs = [2123]

        lv = SimpleNamespace(key=lambda: (4, 4), objects=objs)
        inv = SimpleNamespace(
            items_below_me=[scroll],
            get_items_below_me=mock.Mock(),
            _clipped_floor_items={},
        )
        agent = SimpleNamespace(
            env=SimpleNamespace(native_interface_enabled=False),
            in_atom_operation=False,
            character=SimpleNamespace(prop=SimpleNamespace(blind=False, hallu=False)),
            last_observation={'blstats': {nh.NLE_BL_CONDITION: 0}},
            blstats=SimpleNamespace(y=pos[0], x=pos[1], time=500),
            current_level=lambda: lv,
            inventory=inv,
            step_count=10,
            log=mock.Mock(),
        )

        with mock.patch.object(jf_config, 'SOKO_FIXED_ITEM_INFERENCE', False), \
                mock.patch.object(jf_config, 'SOKO_FIXED_EARTH_ID_V1', False):
            self.assertIsNone(observe_first_visit(agent, lv, first_visit=True))

        with mock.patch.object(jf_config, 'SOKO_FIXED_ITEM_INFERENCE', False), \
                mock.patch.object(jf_config, 'SOKO_FIXED_EARTH_ID_V1', True), \
                mock.patch('autoascend.item_id.learn_names', return_value=['earth']) as ln_mock:
            ev = observe_first_visit(agent, lv, first_visit=True)
            self.assertIsNotNone(ev)
            self.assertEqual(ev['inferred_type'], 'earth')
            self.assertEqual(ev['glyph'], 2123)
            ln_mock.assert_called_once()

    def test_soko_41_cut_hole_north_corridor_and_luck_waiver(self):
        """SOKO_EARTH_RESCUE_FIX_V1: soko-4a north-corridor hole (4, 49) gets stance (4, 48), north_push_back, and luck waiver."""
        gl = object.__new__(GlobalLogic)
        H, W = 21, 79
        objs = np.full((H, W), next(iter(G.FLOOR)), dtype=np.int16)
        wall_g = next(iter(G.WALL))
        objs[3, 45:52] = wall_g
        objs[5, 45:52] = wall_g
        objs[4, 49] = next(iter(gl._SOKO_FILLABLE))
        walkable = np.ones((H, W), dtype=bool)
        walkable[3, :] = False
        walkable[5, 45:52] = False
        dis = np.full((H, W), -1, dtype=np.int32)
        dis[4, 48] = 5
        dis[4, 47] = 6

        lv = SimpleNamespace(key=lambda: (Level.SOKOBAN, 1), objects=objs, walkable=walkable, dungeon_number=Level.SOKOBAN)
        gl._bh_tags = {(Level.SOKOBAN, 1): 'soko-4a'}
        gl._soko_official_match = lambda _lv: ('soko-4a', (0, 0), set(), {(4, 49)})
        gl._soko_bt_min_boulders = lambda: None
        gl._soko_41_earth_scroll_count = lambda: 1
        gl._bt_pick = lambda: None
        gl._bt_strike = lambda: None
        gl.soko_boulders = lambda: np.zeros((H, W), dtype=bool)
        gl.agent = SimpleNamespace(
            blstats=SimpleNamespace(hunger_state=1, time=1000, y=4, x=46),
            _luck_penalty_until=1500,
            character=SimpleNamespace(prop=SimpleNamespace(blind=False, hallu=False, polymorph=False)),
            inventory=SimpleNamespace(items=_FakeInventoryList([])),
            bfs=lambda: dis,
            _soko_terrain_refresh=mock.Mock(),
            current_level=lambda: lv,
            hands_welded=lambda: False,
            glyphs=np.full((H, W), next(iter(G.FLOOR)), dtype=np.int16),
        )

        with mock.patch.object(jf_config, 'SOKO_EARTH_RESCUE_FIX_V1', False):
            self.assertIsNone(gl._soko_41_cut_hole_info(lv))

        with mock.patch.object(jf_config, 'SOKO_EARTH_RESCUE_FIX_V1', True):
            info = gl._soko_41_cut_hole_info(lv)
            self.assertIsNotNone(info)
            self.assertEqual(info['hole'], (4, 49))
            self.assertEqual(info['stance'], (4, 48))
            self.assertEqual(info['exit_mode'], 'north_push_back')
            self.assertEqual(info['phase'], 'plug')

    def test_soko_ray_cover_v4_whiz_and_perpendicular_wall_step(self):
        """SOKO_RAY_COVER_V4 (zap.c:4215-4229, mthrowu.c:1054): reacts to death-ray near-misses and takes 1-step wall cover on 4:1."""
        from autoascend.combat.soko_lightning_retreat import LightningRetreat

        H, W = 21, 79
        floor_g = next(iter(G.FLOOR))
        wall_g = next(iter(G.WALL))
        door_g = next(iter(G.DOOR_OPENED))
        objs = np.full((H, W), floor_g, dtype=np.int16)
        objs[15, 49] = wall_g
        objs[17, 49] = wall_g
        objs[16, 49] = door_g
        walkable = np.ones((H, W), dtype=bool)
        walkable[15, 49] = False
        walkable[17, 49] = False
        lv = SimpleNamespace(
            dungeon_number=Level.SOKOBAN,
            key=lambda: (Level.SOKOBAN, 1),
            objects=objs,
            walkable=walkable,
            forbidden=np.zeros((H, W), dtype=bool),
            forbidden_until=np.zeros((H, W), dtype=np.int32),
            petrify_until=np.zeros((H, W), dtype=np.int32),
        )
        bl_arr = np.zeros(27, dtype=np.int64)
        bl_arr[nh.NLE_BL_DNUM] = Level.SOKOBAN
        bl_arr[nh.NLE_BL_DLEVEL] = 1
        bl_arr[nh.NLE_BL_Y] = 16
        bl_arr[nh.NLE_BL_X] = 50
        bl_arr[nh.NLE_BL_TIME] = 1000
        obs = {'blstats': bl_arr, 'message': np.frombuffer(b'The death ray whizzes by you!', dtype=np.uint8)}
        agent = SimpleNamespace(
            last_observation=obs,
            blstats=SimpleNamespace(y=16, x=50, time=1000),
            current_level=lambda: lv,
            env=SimpleNamespace(native_interface_enabled=False),
            glyphs=objs.copy(),
            monster_tracker=SimpleNamespace(
                monster_mask=np.zeros((H, W), dtype=bool),
                peaceful_monster_mask=np.zeros((H, W), dtype=bool),
            ),
            get_visible_monsters=lambda: [],
            hostile_near=lambda r=1: False,
            _zoo_sanctuary_pos=(15, 50),
        )

        lr_off = LightningRetreat()
        with mock.patch.object(jf_config, 'SOKO_RAY_COVER_V4', False), \
             mock.patch.object(jf_config, 'SOKO_RAY_COVER_ALL_FLOORS_V1', False):
            lr_off.observe(obs)
            self.assertIsNone(lr_off.hit)

        lr_on = LightningRetreat()
        with mock.patch.object(jf_config, 'SOKO_RAY_COVER_V4', True):
            lr_on.observe(obs)
            self.assertEqual(lr_on.hit, (1000, (16, 50)))
            self.assertEqual(lr_on.route(agent), ((15, 50),))

    def test_soko_teleport_wand_rescue_unlocked_in_bt_strike(self):
        """SOKO_TELEPORT_WAND_RESCUE_V1 (zap.c:295-300, teleport.c:1228-1582, dat/sokoban.des:12): unlocks wand of teleportation in _bt_strike."""
        gl = object.__new__(GlobalLogic)
        tp = _fake_item('teleportation', nh.WAND_CLASS, wt=7, is_wand=True, text='a wand of teleportation')
        inv = SimpleNamespace(items=_FakeInventoryList([tp]), is_known_empty=lambda _i: False)
        gl.agent = SimpleNamespace(inventory=inv, hands_welded=lambda: False)

        with mock.patch.object(jf_config, 'SOKO_TELEPORT_WAND_RESCUE_V1', False):
            self.assertIsNone(gl._bt_strike())
        with mock.patch.object(jf_config, 'SOKO_TELEPORT_WAND_RESCUE_V1', True):
            self.assertIs(gl._bt_strike(), tp)

    def test_soko_41_prize_access_does_not_block_visible_prize_after_tcap(self):
        """SOKO_41_PRIZE_ACCESS_V1 keeps visible prize glyphs eligible in _soko_prize_floor_sweep even after pile_cap_hit."""
        gl = object.__new__(GlobalLogic)
        H, W = 21, 79
        floor_g = next(iter(G.FLOOR))
        bag_g = next(iter(G.OBJECTS))
        objs = np.full((H, W), floor_g, dtype=np.int16)
        glyphs = np.full((H, W), floor_g, dtype=np.int16)
        # Put a bag-of-holding glyph on (16, 44)
        from autoascend import objects as O
        bag_g = next(
            int(g) for g in G.OBJECTS
            if nh.glyph_is_object(int(g)) and any(o.name == 'bag of holding' for o in O.possibilities_from_glyph(int(g)))
        )
        glyphs[16, 44] = bag_g
        items_grid = np.empty((H, W), dtype=object)
        for y in range(H):
            for x in range(W):
                items_grid[y, x] = []
        lv = SimpleNamespace(
            key=lambda: (Level.SOKOBAN, 1),
            objects=objs,
            walkable=np.ones((H, W), dtype=bool),
            items=items_grid,
        )
        bfs = np.full((H, W), 4, dtype=np.int32)
        bfs[16, 44] = 0
        gl._soko_sweep_start = 0
        gl._soko_sweep_done = {(16, 44)}  # Visited earlier before monster dropped the prize!
        gl._soko_over_budget = lambda: False
        gl._soko_prize_below = lambda _lv: [_fake_item('bag of holding', nh.TOOL_CLASS, text='a bag of holding')]
        inv = SimpleNamespace(
            items=_FakeInventoryList([]),
            items_below_me=[_fake_item('bag of holding', nh.TOOL_CLASS, text='a bag of holding')],
            get_items_below_me=mock.Mock(),
            pickup=mock.Mock(),
        )
        gl.agent = SimpleNamespace(
            current_level=lambda: lv,
            blstats=SimpleNamespace(y=16, x=44, time=5000, hunger_state=1, hitpoints=100, max_hitpoints=100),  # Way past sweep_tcap!
            character=SimpleNamespace(prop=SimpleNamespace(blind=False, hallu=False, polymorph=False)),
            glyphs=glyphs,
            bfs=lambda: bfs,
            inventory=inv,
            hostile_near=lambda r=1: False,
            log=mock.Mock(),
        )

        with mock.patch.object(jf_config, 'SOKO_41_PRIZE_ACCESS_V1', False):
            self.assertFalse(gl._soko_prize_floor_sweep(lv))

        with mock.patch.object(jf_config, 'SOKO_41_PRIZE_ACCESS_V1', True):
            self.assertTrue(gl._soko_prize_floor_sweep(lv))
            inv.pickup.assert_called_once()

    def test_find_soko_dig_guard_uses_dig_wand_in_stall_dig(self):
        """FIND_SOKO_DIG_GUARD_V1 enables wand of digging downward in _soko_stall_dig when no pick/mattock is carried."""
        gl = object.__new__(GlobalLogic)
        cur_lv = [SimpleNamespace(key=lambda: (Level.DUNGEONS_OF_DOOM, 6), dungeon_number=Level.DUNGEONS_OF_DOOM, level_number=6)]
        dig_w = _fake_item('digging', nh.WAND_CLASS, wt=7, is_wand=True, text='a wand of digging')
        inv = SimpleNamespace(
            items=_FakeInventoryList([dig_w]),
            is_known_empty=lambda _i: False,
        )
        def _zap(w, d):
            cur_lv[0] = SimpleNamespace(key=lambda: (Level.DUNGEONS_OF_DOOM, 7), dungeon_number=Level.DUNGEONS_OF_DOOM, level_number=7)
        zap_mock = mock.Mock(side_effect=_zap)
        gl.oracle_level = None
        gl.dive = SimpleNamespace(undiggable=set(), best_digging_tool=lambda _inv: None)
        gl.agent = SimpleNamespace(
            current_level=lambda: cur_lv[0],
            inventory=inv,
            blstats=SimpleNamespace(time=1000, depth=6),
            _dig_down_possible=lambda: True,
            zap=zap_mock,
            message='You dig a hole through the floor.',
            log=mock.Mock(),
            search=mock.Mock(),
        )

        with mock.patch.dict('os.environ', {'JF_SOKO_STALL_DIG': '1'}), \
                mock.patch.object(jf_config, 'FIND_SOKO_DIG_GUARD_V1', False):
            self.assertFalse(gl._soko_stall_dig())
            zap_mock.assert_not_called()

        with mock.patch.dict('os.environ', {'JF_SOKO_STALL_DIG': '1'}), \
                mock.patch.object(jf_config, 'FIND_SOKO_DIG_GUARD_V1', True):
            self.assertTrue(gl._soko_stall_dig())
            zap_mock.assert_called_once_with(dig_w, '>')

    def test_soko_squeeze_pinned_clear_drops_squeezes_kills_and_recovers(self):
        """SOKO_SQUEEZE_PINNED_V1 (hack.c:367-375, 1647-1710, 3023-3096): atomically drops excess weight, squeezes onto boulder, kills blocker, and restores gear."""
        gl = object.__new__(GlobalLogic)
        H, W = 21, 79
        floor_g = next(iter(G.FLOOR))
        invis_g = next(iter(G.INVISIBLE_MON))
        glyphs = np.full((H, W), floor_g, dtype=np.int16)
        glyphs[15, 46] = invis_g  # Unseen monster behind boulder at (15, 45)

        excal = _fake_item('long sword', nh.WEAPON_CLASS, wt=40, equipped=True, text='the blessed +1 Excalibur (weapon in hand)')
        plate = _fake_item('crystal plate mail', nh.ARMOR_CLASS, wt=450, equipped=True, text='a +0 crystal plate mail (being worn)')
        sack = _fake_item('sack', nh.TOOL_CLASS, wt=200, equipped=False, text='a sack')
        inv_items = _FakeInventoryList([excal, plate, sack], main_hand=excal, suit=plate)

        state = {'y': 15, 'x': 44, 'msg': '', 'single_msg': '', 'floor': [], 'took_off': [], 'dropped': [], 'picked': [], 'wore': False}

        def _drop(items, smart=False):
            for it in list(items):
                state['dropped'].append(it.text)
                state['floor'].append(it)
                if it in inv_items:
                    inv_items.remove(it)

        def _takeoff(it):
            state['took_off'].append(it.text)
            it.equipped = False
            inv_items.suit = None
            return True

        def _pickup(items):
            for it in list(items):
                state['picked'].append(it.text)
                if it in state['floor']:
                    state['floor'].remove(it)
                inv_items.append(it)

        def _direction(d):
            if d == 'l' and (state['y'], state['x']) == (15, 44):
                # Squeezing east onto boulder (15, 45)
                if sum(i.weight() for i in inv_items) <= 100:  # cap=950 -> 950-850=100
                    state['x'] = 45
                    state['msg'] = 'However, you can squeeze yourself into a small opening.'
                else:
                    state['msg'] = 'You try to move the boulder, but in vain.'
            elif d == 'l' and (state['y'], state['x']) == (15, 45):
                # Force-fighting blocker at (15, 46)
                glyphs[15, 46] = floor_g
                state['msg'] = 'You kill the rock mole!'
            elif d == 'h' and (state['y'], state['x']) == (15, 45):
                state['x'] = 44
                state['msg'] = ''

        @contextlib.contextmanager
        def _atom(allow_update=False):
            yield

        class _BlProxy:
            @property
            def y(self):
                return state['y']
            @property
            def x(self):
                return state['x']
            hitpoints = 95
            max_hitpoints = 95
            hunger_state = 1
            time = 16022
            prop_mask = 0

        class _Ag:
            blstats = _BlProxy()
            character = SimpleNamespace(
                carrying_capacity=950,
                prop=SimpleNamespace(blind=False, hallu=False, polymorph=False),
            )
            monster_tracker = SimpleNamespace(
                monster_mask=np.zeros((H, W), dtype=bool),
                peaceful_monster_mask=np.zeros((H, W), dtype=bool),
            )
            @property
            def message(self):
                return state['msg']
            @property
            def single_message(self):
                return state['single_msg']

        ag = _Ag()
        ag.glyphs = glyphs
        ag.atom_operation = _atom
        ag.update_state = lambda allow_update=True, allow_callbacks=False: None
        ag.hands_welded = lambda: False
        ag.direction = _direction
        ag.step = lambda cmd, *a, **kw: None
        ag.calc_direction = lambda y0, x0, y1, x1: 'l' if x1 > x0 else 'h'
        ag.wield_best_melee_weapon = mock.Mock()
        ag.log = mock.Mock()
        ag.inventory = SimpleNamespace(
            items=inv_items,
            items_below_me=state['floor'],
            get_items_below_me=lambda: None,
            drop=_drop,
            takeoff=_takeoff,
            pickup=_pickup,
            wear_best_stuff=lambda: SimpleNamespace(run=lambda: state.__setitem__('wore', True)),
        )
        gl.agent = ag

        cleared = gl._soko_squeeze_pinned_clear(15, 44, 15, 45, 15, 46, 'l')
        self.assertTrue(cleared)
        self.assertEqual((state['y'], state['x']), (15, 44))
        self.assertIn('a +0 crystal plate mail (being worn)', state['took_off'])
        self.assertIn('a sack', state['dropped'])
        self.assertIn('a sack', state['picked'])
        self.assertTrue(state['wore'])
        self.assertGreater(getattr(ag, '_luck_penalty_until', -1), 16022)

    def test_soko_squeeze_aborts_cleanly_when_cursed_and_low_cap(self):
        """SOKO_SQUEEZE_PINNED_V1 aborts BEFORE dropping anything if cap <= 870 and cursed armor blocks !invent."""
        gl = object.__new__(GlobalLogic)
        cursed_plate = _fake_item('splint mail', nh.ARMOR_CLASS, wt=400, equipped=True, status=Item.CURSED, droppable=False)
        inv_items = _FakeInventoryList([cursed_plate], suit=cursed_plate)
        drop_mock = mock.Mock()
        gl.agent = SimpleNamespace(
            blstats=SimpleNamespace(y=15, x=44, hitpoints=90, max_hitpoints=90, hunger_state=1, time=1000, prop_mask=0),
            character=SimpleNamespace(carrying_capacity=800, prop=SimpleNamespace(blind=False, hallu=False, polymorph=False)),
            inventory=SimpleNamespace(items=inv_items, drop=drop_mock, get_items_below_me=mock.Mock()),
            hands_welded=lambda: False,
            log=mock.Mock(),
        )
        self.assertFalse(gl._soko_squeeze_pinned_clear(15, 44, 15, 45, 15, 46, 'l'))
        drop_mock.assert_not_called()


if __name__ == '__main__':
    unittest.main()
