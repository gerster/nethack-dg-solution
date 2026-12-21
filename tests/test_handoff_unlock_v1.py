import contextlib
import types
import unittest
import numpy as np
from nle import nethack as nh

from autoascend import jf_config, objects as O
from autoascend.curse_unlock import (
    find_cursed_armor_blocker,
    item_in_container,
    try_unlock_cursed_armor,
)
from autoascend.door_reach import _run_zoo_prep_v1
from autoascend.glyph import Hunger, SS
from autoascend.global_logic import GlobalLogic
from autoascend.item import Item


class _FakeItemList(list):
    def __init__(self, items=()):
        super().__init__(items)
        self.cloak = None
        self.suit = None
        self.shirt = None
        self.off_hand = None
        self.helm = None
        self.gloves = None
        self.boots = None
        self.main_hand = None

    def sync_slots(self):
        self.cloak = next((i for i in self if i.is_armor() and i.equipped and i.objs[0].sub == O.ARM_CLOAK), None)
        self.suit = next((i for i in self if i.is_armor() and i.equipped and i.objs[0].sub == O.ARM_SUIT), None)
        self.shirt = next((i for i in self if i.is_armor() and i.equipped and i.objs[0].sub == O.ARM_SHIRT), None)
        self.off_hand = next((i for i in self if i.is_armor() and i.equipped and i.objs[0].sub == O.ARM_SHIELD), None)
        self.helm = next((i for i in self if i.is_armor() and i.equipped and i.objs[0].sub == O.ARM_HELM), None)
        self.gloves = next((i for i in self if i.is_armor() and i.equipped and i.objs[0].sub == O.ARM_GLOVES), None)
        self.boots = next((i for i in self if i.is_armor() and i.equipped and i.objs[0].sub == O.ARM_BOOTS), None)

    def get_letter(self, item):
        for idx, x in enumerate(self):
            if x is item:
                return chr(ord('a') + idx)
        return None

    def update(self, force=False):
        self.sync_slots()


def _glyph_for_cat(cat):
    for g in range(nh.GLYPH_OBJ_OFF, nh.GLYPH_OBJ_OFF + nh.NUM_OBJECTS):
        if ord(nh.objclass(nh.glyph_to_obj(g)).oc_class) == cat:
            return g
    return nh.GLYPH_OBJ_OFF


def _mk_armor(name, *, status=Item.UNCURSED, equipped=False, modifier=0, buc_seen=True):
    obj = O.from_name(name, nh.ARMOR_CLASS)
    it = Item([obj], [_glyph_for_cat(nh.ARMOR_CLASS)], 1, status=status, modifier=modifier, equipped=equipped, shop_status=Item.NOT_SHOP, text=name)
    it.buc_seen = buc_seen
    return it


def _mk_scroll(names, *, status=Item.UNCURSED, text='a scroll labeled ZELGO MER'):
    objs = [O.from_name(n, nh.SCROLL_CLASS) for n in names]
    it = Item(objs, [_glyph_for_cat(nh.SCROLL_CLASS)], 1, status=status, shop_status=Item.NOT_SHOP, text=text)
    it.buc_seen = True
    return it


def _mk_potion(name, *, status=Item.BLESSED, text='a potion of holy water'):
    obj = O.from_name(name, nh.POTION_CLASS)
    it = Item([obj], [_glyph_for_cat(nh.POTION_CLASS)], 1, status=status, shop_status=Item.NOT_SHOP, text=text)
    it.buc_seen = True
    return it


def _mk_wand(name, *, text='a wand of cold (0:5)'):
    obj = O.from_name(name, nh.WAND_CLASS)
    it = Item([obj], [_glyph_for_cat(nh.WAND_CLASS)], 1, status=Item.UNCURSED, uses='0:5', shop_status=Item.NOT_SHOP, text=text)
    it.buc_seen = True
    return it


def _mk_bag(contents):
    obj = O.from_name('bag of holding', nh.TOOL_CLASS)
    bag = Item([obj], [_glyph_for_cat(nh.TOOL_CLASS)], 1, status=Item.UNCURSED, shop_status=Item.NOT_SHOP, text='a bag of holding')
    bag.container_id = 'bag1'
    bag.content = list(contents)
    return bag


class TestHandoffUnlockV1(unittest.TestCase):
    def _make_agent(self, top_items):
        items = _FakeItemList(top_items)
        items.sync_slots()
        lv = types.SimpleNamespace(
            walkable=np.ones((21, 80), dtype=bool),
            objects=np.full((21, 80), SS.S_room, dtype=np.int16),
            shop=np.zeros((21, 80), dtype=bool),
            shop_interior=np.zeros((21, 80), dtype=bool),
            key=lambda: (0, 8),
        )
        bl = types.SimpleNamespace(
            y=10, x=10, hitpoints=80, max_hitpoints=80,
            hunger_state=Hunger.NOT_HUNGRY, carrying_capacity=0,
            armor_class=5, depth=8, time=12000, experience_level=8,
        )
        prop = types.SimpleNamespace(polymorph=False, blind=False, hallu=False, confusion=False, stun=False)
        char = types.SimpleNamespace(prop=prop, alignment=1)
        agent_holder = {}

        def _move_to_inv(it):
            for b in items:
                if getattr(b, 'content', None) and any(x is it for x in b.content):
                    b.content = [x for x in b.content if x is not it]
                    items.append(it)
                    items.sync_slots()
                    return it
            return it

        def _takeoff(it):
            assert it.status != Item.CURSED
            it.equipped = False
            items.sync_slots()

        def _wear(it):
            it.equipped = True
            items.sync_slots()

        def _wear_best_run():
            # Simulate equipping best non-blocked armor + restoring shield
            if (items.cloak is None or items.cloak.status != Item.CURSED) and items.suit is None:
                best_suit = next((i for i in items if i.is_armor() and not i.equipped and i.objs[0].sub == O.ARM_SUIT and i.status != Item.CURSED), None)
                if best_suit is not None:
                    if items.cloak is not None:
                        items.cloak.equipped = False
                    best_suit.equipped = True
                    items.sync_slots()
                    bl.armor_class = -4
            for sub in (O.ARM_SHIELD, O.ARM_CLOAK, O.ARM_HELM, O.ARM_GLOVES, O.ARM_BOOTS):
                cur = next((i for i in items if i.is_armor() and i.equipped and i.objs[0].sub == sub), None)
                if cur is None:
                    cand = next((i for i in items if i.is_armor() and not i.equipped and i.objs[0].sub == sub and i.status != Item.CURSED), None)
                    if cand is not None:
                        cand.equipped = True
            items.sync_slots()

        inv = types.SimpleNamespace(
            items=items,
            move_to_inventory=_move_to_inv,
            takeoff=_takeoff,
            wear=_wear,
            quaff=lambda _p: True,
            is_known_empty=lambda _w: False,
            wear_best_stuff=lambda: types.SimpleNamespace(run=_wear_best_run),
            engraving_below_me='',
        )
        agent = types.SimpleNamespace(
            inventory=inv,
            blstats=bl,
            character=char,
            current_level=lambda: lv,
            hostile_near=lambda _r: False,
            get_visible_monsters=lambda: [],
            glyphs=np.full((21, 80), SS.S_room, dtype=np.int16),
            neighbors=lambda y, x, shuffle=False: [
                (y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)
            ],
            last_observation={'blstats': np.zeros(30, dtype=np.int64), 'tty_chars': np.full((24, 80), 32, dtype=np.uint8)},
            single_message='',
            message='',
            log=lambda _m: None,
            atom_operation=lambda: contextlib.nullcontext(),
            wield_best_melee_weapon=lambda: None,
            hands_welded=lambda: False,
            can_engrave=lambda: False,
        )
        agent_holder['a'] = agent
        return agent

    def test_item_in_container_detects_bagged_items_without_attribute_error(self):
        wand = _mk_wand('cold')
        bag = _mk_bag([wand])
        shield = _mk_armor('small shield', equipped=True, modifier=3)
        agent = self._make_agent([shield, bag])
        self.assertFalse(hasattr(wand, 'container'))
        self.assertTrue(item_in_container(agent, wand))
        self.assertFalse(item_in_container(agent, shield))

    def test_strip_to_cursed_isolates_cursed_cloak_and_restores_shield(self):
        cloak = _mk_armor('mummy wrapping', status=Item.CURSED, equipped=True)
        shield = _mk_armor('small shield', status=Item.UNCURSED, equipped=True, modifier=3)
        mithril = _mk_armor('dwarvish mithril-coat', status=Item.UNCURSED, equipped=False)
        destroy_scr = _mk_scroll(['destroy armor', 'teleportation'], text='a scroll labeled JUYED AWK YACC')
        bag = _mk_bag([destroy_scr])
        agent = self._make_agent([cloak, shield, mithril, bag])

        found = find_cursed_armor_blocker(agent, min_ac_gain=2)
        self.assertIsNotNone(found)
        self.assertIs(found[0], cloak)
        self.assertIs(found[1], mithril)
        self.assertEqual(found[2], 6)

        worn_at_read = []

        def _step(cmd):
            agent.single_message = 'What do you want to read?'
            agent.message = 'What do you want to read?'

        def _type_text(_ltr):
            # Verify shield was stripped BEFORE reading destroy armor so ONLY cursed cloak is worn!
            worn_now = [i for i in agent.inventory.items if i.is_armor() and i.equipped]
            worn_at_read.extend(worn_now)
            # Simulate destroy_arm(uarmc) vaporizing the cursed mummy wrapping!
            agent.inventory.items.remove(cloak)
            agent.inventory.items.remove(destroy_scr)
            agent.single_message = 'Your cloak crumbles and turns to dust!'
            agent.message = 'Your cloak crumbles and turns to dust!'

        agent.step = _step
        agent.type_text = _type_text
        prev_msg = jf_config.ITEM_ID_MSGS
        jf_config.ITEM_ID_MSGS = False
        try:
            self.assertFalse(try_unlock_cursed_armor(agent, at_solved_41=False, min_ac_gain=2, allow_medium_scrolls=False))
            acted = try_unlock_cursed_armor(agent, at_solved_41=False, min_ac_gain=2, allow_medium_scrolls=True)
        finally:
            jf_config.ITEM_ID_MSGS = prev_msg

        self.assertTrue(acted)
        self.assertEqual(worn_at_read, [cloak])
        self.assertTrue(mithril.equipped)
        self.assertTrue(shield.equipped)
        self.assertIsNone(find_cursed_armor_blocker(agent, min_ac_gain=2))

    def test_zoo_prep_unpacks_bag_and_reads_enchant_armor_without_crash(self):
        shield = _mk_armor('small shield', status=Item.UNCURSED, equipped=True, modifier=2)
        mithril = _mk_armor('dwarvish mithril-coat', status=Item.UNCURSED, equipped=True, modifier=0)
        wand = _mk_wand('death')
        ea = _mk_scroll(['enchant armor'], text='an uncursed scroll of enchant armor')
        bag = _mk_bag([wand, ea])
        agent = self._make_agent([shield, mithril, bag])

        reads = []
        agent.step = lambda _cmd: setattr(agent, 'single_message', 'What do you want to read?')
        def _type(ltr):
            reads.append(ltr)
            if ea in agent.inventory.items:
                agent.inventory.items.remove(ea)
            agent.single_message = 'Your armor glows silver for a moment.'
            agent.message = 'Your armor glows silver for a moment.'
        agent.type_text = _type

        prev = jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1
        jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 = True
        try:
            _run_zoo_prep_v1(agent)
        finally:
            jf_config.SOKO_BAG_AND_CURSE_UNLOCK_V1 = prev

        self.assertIn(wand, agent.inventory.items)
        self.assertEqual(len(reads), 1)

    def test_doorstep_excal_v2_allows_safe_to_dip_only_during_doorstep_detour(self):
        gl = object.__new__(GlobalLogic)
        gl.dive = types.SimpleNamespace(
            digging_tool=lambda: types.SimpleNamespace(object=types.SimpleNamespace(name='pick-axe')),
            _demon_vigil_until=-1,
        )
        gl.agent = types.SimpleNamespace(
            blstats=types.SimpleNamespace(experience_level=8, hitpoints=75, max_hitpoints=80, hunger_state=Hunger.NOT_HUNGRY, time=10000),
            hands_welded=lambda: False,
            is_safe_to_pray=lambda _g: True,
        )
        prev_v2 = jf_config.SOKO_DOORSTEP_EXCAL_V2
        prev_ep = jf_config.EARLY_EXCAL_PICK_SAFE_V1
        jf_config.SOKO_DOORSTEP_EXCAL_V2 = True
        jf_config.EARLY_EXCAL_PICK_SAFE_V1 = False
        try:
            # Outside doorstep detour: NO_DIP_WITH_TOOL still blocks (0% D1-D10 churn!)
            gl._doorstep_excal_active = False
            self.assertFalse(gl._safe_to_dip())
            # Inside doorstep detour: unwielded dip is allowed!
            gl._doorstep_excal_active = True
            self.assertTrue(gl._safe_to_dip())
        finally:
            jf_config.SOKO_DOORSTEP_EXCAL_V2 = prev_v2
            jf_config.EARLY_EXCAL_PICK_SAFE_V1 = prev_ep


if __name__ == '__main__':
    unittest.main()
