"""Unit tests for EARLY_MECH_FIXES_V1 (7 source-verified early-level mechanical fixes)."""
import unittest
from types import SimpleNamespace

import numpy as np
import nle.nethack as nh

from autoascend import glyph as G
from autoascend import jf_config
from autoascend import objects as O
from autoascend.agent import Agent
from autoascend.combat.fight_heur import decide_what_to_pickup
from autoascend.dive_logic import DiveLogic
from autoascend.glyph import Hunger
from autoascend.global_logic import GlobalLogic
from autoascend.item.item import Item
from autoascend.level import Level


class TestEarlyMechFixesV1(unittest.TestCase):
    def test_1_bad_tin_blocks_yellow_mold_and_violet_fungi(self):
        ag = object.__new__(Agent)
        ag._observation = {'blstats': {nh.NLE_BL_CONDITION: 0}}
        ag.character = SimpleNamespace(race=2, were_family=lambda: ())  # DWARF
        self.assertTrue(ag._bad_tin('It smells like yellow molds. Eat it? [yn] (n)'))
        self.assertTrue(ag._bad_tin('It smells like violet fungi. Eat it? [yn] (n)'))
        self.assertFalse(ag._bad_tin('It smells like foxes. Eat it? [yn] (n)'))

    def test_2_no_free_hand_matches_nethack_engrave_c_freehand(self):
        # NetHack 3.6.7 engrave.c:431-435: cursed 1H + uncursed shield STILL has a free hand!
        ag = object.__new__(Agent)
        sw_1h_cursed = SimpleNamespace(status=Item.CURSED, objs=[SimpleNamespace(bi=False)])
        sw_2h_cursed = SimpleNamespace(status=Item.CURSED, objs=[SimpleNamespace(bi=True)])
        sh_uncursed = SimpleNamespace(status=Item.UNCURSED)
        sh_cursed = SimpleNamespace(status=Item.CURSED)

        ag.inventory = SimpleNamespace(items=SimpleNamespace(main_hand=sw_1h_cursed, off_hand=sh_uncursed))
        self.assertTrue(ag.hands_welded())
        self.assertFalse(ag.no_free_hand())

        ag.inventory = SimpleNamespace(items=SimpleNamespace(main_hand=sw_1h_cursed, off_hand=sh_cursed))
        self.assertTrue(ag.no_free_hand())

        ag.inventory = SimpleNamespace(items=SimpleNamespace(main_hand=sw_2h_cursed, off_hand=None))
        self.assertTrue(ag.no_free_hand())

    def test_3_pick_naked_elbereth_armor_uses_list_slots_and_prefers_shield(self):
        ag = object.__new__(Agent)
        ag.blstats = SimpleNamespace(hitpoints=12, max_hitpoints=60, armor_class=10)
        shield = SimpleNamespace(equipped=False, status=Item.UNCURSED, shop_status=Item.NOT_SHOP, text='+3 small shield')
        suit = SimpleNamespace(equipped=False, status=Item.UNCURSED, shop_status=Item.NOT_SHOP, text='+0 leather armor')
        sw = SimpleNamespace(equipped=True, status=Item.UNCURSED, objs=[SimpleNamespace(bi=False)])

        class FakeItems(list):
            main_hand = sw
            off_hand = None
            helm = None
            boots = None
            cloak = None
            gloves = None
            suit = None

        items_obj = FakeItems([sw, shield, suit])
        best = [None] * 7
        best[O.ARM_SHIELD] = shield
        best[O.ARM_SUIT] = suit
        ag.inventory = SimpleNamespace(
            items=items_obj,
            get_best_armorset=lambda _c: best,
        )
        # Adjacent mob, low HP: must pick 1-turn shield, never multi-turn suit
        self.assertIs(ag._pick_naked_elbereth_armor(adj_mob=True), shield)
        # Remove shield; low HP (<33%) + adj mob: must NOT start multi-turn suit
        best[O.ARM_SHIELD] = None
        self.assertIsNone(ag._pick_naked_elbereth_armor(adj_mob=True))
        # Safe (no adj mob): suit is allowed
        self.assertIs(ag._pick_naked_elbereth_armor(adj_mob=False), suit)

    def test_4_fainting_prayer_due_saves_unprotected_at_gap_700_without_breaking_calm_1250(self):
        ag = object.__new__(Agent)
        ag.blstats = SimpleNamespace(
            time=15260, y=14, x=58, hitpoints=50, max_hitpoints=84,
            armor_class=7, hunger_state=Hunger.FAINTING, constitution=18,
        )
        ag.last_prayer_turn = 14484  # gap = 776
        ag.prayer_failed = False
        ag._food_first = lambda: False
        ag.threat_prayer_due = lambda: False
        ag._paralysis_prayer_due = lambda: False
        ag._post_rescue_hunger_prayer_due = lambda: False
        ag._faint_prayer_gap = lambda: 1200
        ag._starvation_near = lambda: False
        ag.is_safe_to_pray = lambda limit, certain_death=False: (ag.blstats.time - ag.last_prayer_turn) >= limit
        ag.global_logic = SimpleNamespace(dive=SimpleNamespace(_ignores_elbereth=lambda _m: False))
        pm = np.zeros((21, 79), dtype=bool)
        ag.monster_tracker = SimpleNamespace(peaceful_monster_mask=pm)
        bat = SimpleNamespace(mname='bat', difficulty=2, mmove=22)
        ag.get_visible_monsters = lambda: [(1, 14, 59, bat, 0)]

        # On intact Elbereth with >=50% HP: must NOT pray early (preserves calm_1250!)
        ag.inventory = SimpleNamespace(engraving_below_me='Elbereth')
        self.assertFalse(ag.fainting_prayer_due())

        # Unprotected (no Elbereth) with adjacent bat at gap=776: MUST pray!
        ag.inventory = SimpleNamespace(engraving_below_me='')
        self.assertTrue(ag.fainting_prayer_due())

    def test_5_friday13_luck_decay_window_matches_timeout_c(self):
        # timeout.c:488-505: Friday 13th baseluck=-1; +1 Luck at t=364 decays back at t=600!
        ag = object.__new__(Agent)
        ag.blstats = SimpleNamespace(time=364)
        ag.last_prayer_turn = None
        ag.prayer_failed = False
        ag.prayer_hold_until = -1
        ag._luck_penalty_until = -1
        ag._public_divine_anger = False
        ag._friday13_unluck = True
        ag._friday13_luck_safe_until = 600
        ag._prayer_timeout_zero_turn = None
        ag.inventory = SimpleNamespace(items=[])
        ag.current_level = lambda: SimpleNamespace(dungeon_number=0)

        # t=599: still inside restored Luck window -> safe
        ag.blstats.time = 599
        self.assertTrue(ag.is_safe_to_pray(900))
        # t=600 (and t=828 as in s979000067!): Luck decayed back to -1 -> blocked!
        ag.blstats.time = 828
        self.assertFalse(ag.is_safe_to_pray(900))
        self.assertTrue(ag.is_safe_to_pray(900, certain_death=True))

    def test_6_decide_what_to_pickup_skips_unreachable_pit_tile(self):
        ag = object.__new__(Agent)
        ag.blstats = SimpleNamespace(time=16736, carrying_capacity=0, hunger_state=Hunger.NOT_HUNGRY)
        ag.inventory = SimpleNamespace(
            _here=lambda: (0, 7, 14, 22),
            unreachable_items_until={(0, 7, 14, 22): 17036},
            items_below_me=[SimpleNamespace(is_thrown_projectile=lambda: True, shop_status=Item.NOT_SHOP)],
        )
        self.assertEqual(decide_what_to_pickup(ag), [])

    def test_7_leave_minetown_hallucinating_does_not_leave_elbereth_or_ping_pong_main_dungeon(self):
        lv = SimpleNamespace(
            dungeon_number=Level.DUNGEONS_OF_DOOM,
            level_number=2,
            key=lambda: (0, 2),
            objects=np.zeros((21, 79), dtype=np.int16),
            shop=np.zeros((21, 79), dtype=bool),
            shop_interior=np.zeros((21, 79), dtype=bool),
            altars={(5, 5)},
        )
        ag = SimpleNamespace(
            current_level=lambda: lv,
            global_logic=SimpleNamespace(minetown_level=None),
            character=SimpleNamespace(prop=SimpleNamespace(hallu=True)),
            blstats=SimpleNamespace(y=10, x=10, hitpoints=50, max_hitpoints=50, time=5000),
            inventory=SimpleNamespace(engraving_below_me='Elbereth'),
        )
        dl = object.__new__(DiveLogic)
        dl.agent = ag
        # Standing on intact Elbereth outside shop on Main Dungeon -> must NOT leave Elbereth
        self.assertFalse(dl.leave_minetown_hallucinating().check_condition())
        # Already left (0, 2) during this hallucination spell -> must NOT ping-pong
        ag.inventory.engraving_below_me = ''
        dl._hallu_left_levels = {(0, 2)}
        self.assertFalse(dl.leave_minetown_hallucinating().check_condition())

    def test_8_conflict_ring_off_removes_stale_unidentified_ring_near_shop_or_temple_not_empty_altar(self):
        lv = SimpleNamespace(
            key=lambda: (0, 9),
            shop=np.zeros((21, 79), dtype=bool),
            altars={(8, 12)},
        )
        ring = SimpleNamespace(
            category=nh.RING_CLASS,
            equipped=True,
            status=Item.UNCURSED,
            is_unambiguous=lambda: False,
            objs=[SimpleNamespace(name='conflict'), SimpleNamespace(name='adornment')],
            glyphs=[1234],
            text='an uncursed agate ring (on right hand)',
        )
        import contextlib
        ag = SimpleNamespace(
            env=SimpleNamespace(debug_log=lambda *a, **kw: contextlib.nullcontext()),
            current_level=lambda: lv,
            blstats=SimpleNamespace(y=8, x=10, time=5368),
            inventory=SimpleNamespace(items=[ring]),
            get_visible_monsters=lambda: [],
            monster_tracker=SimpleNamespace(peaceful_monster_mask=np.zeros((21, 79), dtype=bool)),
            glyphs=np.zeros((21, 79), dtype=np.int16),
            message='',
        )
        gl = object.__new__(GlobalLogic)
        gl.agent = ag
        gl._ring_trial = None  # expired 1,800 turns ago (like s979000536!)
        gl._ring_trial_t = 3503
        removed = []
        gl._remove_ring = lambda r, reason: removed.append((r, reason))
        # Empty dungeon altar (no priest seen) -> MUST NOT churn ring!
        self.assertFalse(gl.conflict_ring_off().check_condition())
        # Real temple (visible peaceful priest on peaceful_monster_mask even when get_visible_monsters() == [])
        from autoascend.glyph import MON
        pm = np.zeros((21, 79), dtype=bool)
        pm[8, 12] = True
        ag.monster_tracker = SimpleNamespace(peaceful_monster_mask=pm)
        ag.glyphs[8, 12] = MON.from_name('aligned priest')
        strat = gl.conflict_ring_off()
        self.assertTrue(strat.check_condition())
        strat.run()
        self.assertEqual(len(removed), 1)
        self.assertIs(removed[0][0], ring)
        self.assertIn((0, 9), gl._priest_levels)

    def test_9_w2_blind_confused_elbereth_blocked_in_fight_heur(self):
        from autoascend.combat.fight_heur import elbereth_action
        ag = SimpleNamespace(
            blstats=SimpleNamespace(y=10, x=10, hitpoints=12, max_hitpoints=60, prop_mask=nh.BL_MASK_CONF, experience_level=6),
            character=SimpleNamespace(prop=SimpleNamespace(blind=False, hallu=False, polymorph=False)),
            current_level=lambda: SimpleNamespace(dungeon_number=Level.DUNGEONS_OF_DOOM, key=lambda: (0, 3), objects=np.zeros((21, 79), dtype=np.int16)),
            global_logic=SimpleNamespace(dive=SimpleNamespace(
                _melee_ignores_elbereth=lambda _m: False,
                shot_recently=lambda: False,
                pyrolisk_gaze_exposed=lambda: False,
            )),
            inventory=SimpleNamespace(engraving_below_me='', items=SimpleNamespace(main_hand=None, off_hand=None)),
            elbereth_blocked=lambda: False,
            can_engrave=lambda: True,
            hands_welded=lambda: False,
            losing_fight=lambda: True,
            _forbidden_engrave_position=None,
            message='',
        )
        mon = SimpleNamespace(mname='giant ant', difficulty=2, mmove=18)
        monsters = [(1, 10, 11, mon, 0)]
        # Confused -> MUST NOT engrave dust Elbereth (s979000181)
        self.assertEqual(elbereth_action(ag, monsters), [])
        # Blind -> MUST NOT engrave dust Elbereth (s979000168, s979000185)
        ag.blstats.prop_mask = 0
        ag.character.prop.blind = True
        self.assertEqual(elbereth_action(ag, monsters), [])
        # Healthy (clear mind & sight) -> normal Elbereth action still works
        ag.character.prop.blind = False
        acts = elbereth_action(ag, monsters)
        self.assertTrue(any(a[1][0] == 'elbereth' for a in acts))

    def test_10_w2_decide_what_to_pickup_blocked_at_critical_hp_or_strained(self):
        ag = object.__new__(Agent)
        ag.blstats = SimpleNamespace(time=13358, hitpoints=3, max_hitpoints=69, carrying_capacity=0, hunger_state=Hunger.NOT_HUNGRY)
        ag.inventory = SimpleNamespace(
            _here=lambda: (0, 3, 12, 16),
            unreachable_items_until={},
            items_below_me=[SimpleNamespace(is_thrown_projectile=lambda: True, shop_status=Item.NOT_SHOP)],
        )
        ag._mobile_hostile_adjacent = lambda radius=1: True
        ag.losing_fight = lambda: True
        # 3/69 HP with adjacent killer -> MUST NOT pickup (s979000043, s979000141)
        self.assertEqual(decide_what_to_pickup(ag), [])
        # Strained (cap=3) even at full HP -> MUST NOT pickup
        ag.blstats.hitpoints = 69
        ag.blstats.carrying_capacity = 3
        ag.losing_fight = lambda: False
        self.assertEqual(decide_what_to_pickup(ag), [])

    def test_11_w2_conflict_ring_off_removes_identified_levitation_ring_on_safe_floor(self):
        import contextlib
        objs = np.zeros((21, 79), dtype=np.int16)
        objs[13, 6] = next(iter(G.G.STAIR_DOWN))
        lv = SimpleNamespace(
            dungeon_number=Level.DUNGEONS_OF_DOOM,
            key=lambda: (0, 1),
            objects=objs,
            shop=np.zeros((21, 79), dtype=bool),
            altars=set(),
        )
        lev = SimpleNamespace(
            category=nh.RING_CLASS,
            equipped=True,
            status=Item.UNCURSED,
            is_unambiguous=lambda: True,
            object=SimpleNamespace(name='levitation'),
            objs=[SimpleNamespace(name='levitation')],
            glyphs=[2222],
            text='an uncursed ring of levitation (on right hand)',
        )
        ag = SimpleNamespace(
            env=SimpleNamespace(debug_log=lambda *a, **kw: contextlib.nullcontext()),
            current_level=lambda: lv,
            blstats=SimpleNamespace(y=13, x=6, depth=1, time=17042),
            character=SimpleNamespace(prop=SimpleNamespace(polymorph=False, hallu=False)),
            inventory=SimpleNamespace(items=[lev]),
            monster_tracker=SimpleNamespace(peaceful_monster_mask=np.zeros((21, 79), dtype=bool)),
            glyphs=np.zeros((21, 79), dtype=np.int16),
            message='',
        )
        gl = object.__new__(GlobalLogic)
        gl.agent = ag
        gl._ring_trial = None
        gl._ring_rejected = set()
        gl._ring_access_blocked = lambda _r: False
        removed = []
        gl._remove_ring = lambda r, reason: (removed.append((r, reason)) or True)
        strat = gl.conflict_ring_off()
        self.assertTrue(strat.check_condition())
        strat.run()
        self.assertEqual(len(removed), 1)
        self.assertIs(removed[0][0], lev)
        self.assertIn(2222, gl._ring_rejected)
        # Unsafe tile (e.g. pit trap) -> MUST NOT remove levitation ring!
        objs[13, 6] = next(iter(G.G.TRAPS))
        self.assertFalse(gl.conflict_ring_off().check_condition())

    def test_12_w2_poly_hp_is_buffer_protects_were_forms_down_to_6hp(self):
        from autoascend.character import Character
        ch = object.__new__(Character)
        ch.prop = SimpleNamespace(polymorph=True)
        # s979000334: human HP 7/61 waiting -> MUST still treat wererat HP as buffer!
        ch.hp_before_poly = (7, 61)
        self.assertTrue(ch.poly_hp_is_buffer())
        # Dangerously low human HP (3/61) -> NOT a safe buffer against multi-attack
        ch.hp_before_poly = (3, 61)
        self.assertFalse(ch.poly_hp_is_buffer())

    def test_13_w2_retreat_upstairs_blocked_when_strained_or_naked_with_distant_stairs(self):
        import contextlib
        objs = np.zeros((21, 79), dtype=np.int16)
        objs[10, 20] = next(iter(G.G.STAIR_UP))
        lv = SimpleNamespace(
            dungeon_number=Level.DUNGEONS_OF_DOOM,
            key=lambda: (0, 3),
            objects=objs,
        )
        dis = np.full((21, 79), -1, dtype=int)
        dis[10, 20] = 8  # stairs 8 tiles away
        rothe = SimpleNamespace(mname='rothe', mmove=9, difficulty=3)
        ag = SimpleNamespace(
            env=SimpleNamespace(debug_log=lambda *a, **kw: contextlib.nullcontext()),
            current_level=lambda: lv,
            blstats=SimpleNamespace(y=10, x=12, depth=3, hitpoints=10, max_hitpoints=65, armor_class=10, carrying_capacity=0, time=5745),
            character=SimpleNamespace(prop=SimpleNamespace(polymorph=False)),
            inventory=SimpleNamespace(engraving_below_me=''),
            bfs=lambda: dis,
            can_engrave=lambda: True,
            elbereth_blocked=lambda: False,
            losing_fight=lambda: True,
            log=lambda _m: None,
        )
        dl = object.__new__(DiveLogic)
        dl.agent = ag
        dl.castle = SimpleNamespace(castle_key=None)
        dl._retreat_blocked_until = -1
        dl._retreat_commit = None
        dl._arrived = None
        dl._arrival_square = None
        dl._avoid_stairs_until = {}
        dl._crowd_retreats = {}
        dl._near_hostiles = lambda radius=3: [(1, 10, 13, rothe, 0)]
        dl._dig_escape_action = lambda: None
        dl._fast_hp_loss = lambda: False
        dl._melee_ignores_elbereth = lambda _m: False
        dl.shot_recently = lambda: False
        # Naked (AC 10) with adjacent rothe and stairs 8 tiles away -> MUST NOT retreat past rothe!
        self.assertFalse(dl.retreat_upstairs().check_condition())
        # Stairs 1 tile away -> retreat IS allowed!
        dis[10, 20] = 1
        self.assertTrue(dl.retreat_upstairs().check_condition())
        # Strained (cap=2) even 1 tile away -> MUST NOT retreat!
        ag.blstats.carrying_capacity = 2
        self.assertFalse(dl.retreat_upstairs().check_condition())

    def test_14_w2_unload_to_eat_drops_heavy_item_when_combat_strained_not_hungry(self):
        import contextlib
        orb = SimpleNamespace(
            text='a glass orb', equipped=False, category=nh.TOOL_CLASS,
            can_be_dropped_from_inventory=lambda: True, is_container=lambda: False,
            weight=lambda: 150,
        )
        dropped = []
        ag = object.__new__(Agent)
        ag.env = SimpleNamespace(debug_log=lambda *a, **kw: contextlib.nullcontext())
        ag.blstats = SimpleNamespace(y=17, x=37, time=15540, carrying_capacity=3, hunger_state=Hunger.NOT_HUNGRY)
        ag.character = SimpleNamespace(prop=SimpleNamespace(polymorph=False))
        ag.global_logic = SimpleNamespace(dive=SimpleNamespace(digging_tool=lambda: None))
        ag.inventory = SimpleNamespace(items=[orb], drop=lambda xs, smart=False: dropped.extend(xs))
        ag.current_level = lambda: SimpleNamespace(key=lambda: (0, 2))
        ag.hostile_near = lambda r=4: True
        ag.edible_carried_food = lambda: []
        ag.log = lambda _m: None
        strat = ag.unload_to_eat()
        self.assertTrue(strat.check_condition())
        strat.run()
        self.assertEqual(dropped, [orb])
        self.assertEqual(ag._combat_unload_until, 15570)
        self.assertTrue(any(p[:4] == (0, 2, 17, 37) for p in ag._were_piles))
        # Fragile mirror (looking glass) or lightweight item MUST NOT be dropped in combat_strained
        mirror = SimpleNamespace(
            text='a looking glass', equipped=False, category=nh.TOOL_CLASS,
            can_be_dropped_from_inventory=lambda: True, is_container=lambda: False,
            weight=lambda: 13,
        )
        ag._combat_unload_cooldown = -1
        ag.inventory = SimpleNamespace(items=[mirror], drop=lambda xs, smart=False: dropped.extend(xs))
        self.assertFalse(ag.unload_to_eat().check_condition())

    def test_15_w2_passive_melee_hard_veto_blocks_lethal_acid_blob_attack(self):
        from autoascend.combat.fight_heur import get_available_actions
        blob = SimpleNamespace(mname='acid blob', mlet='b', difficulty=1, mmove=3)

        class EmptyItems(list):
            main_hand = None
            off_hand = None
            gloves = None
            boots = None

        ag = SimpleNamespace(
            blstats=SimpleNamespace(y=16, x=22, hitpoints=6, max_hitpoints=63, time=17590, carrying_capacity=0, hunger_state=Hunger.NOT_HUNGRY, experience_level=7, prop_mask=0),
            character=SimpleNamespace(prop=SimpleNamespace(blind=False, hallu=False, polymorph=False), role=0),
            current_level=lambda: SimpleNamespace(
                dungeon_number=Level.DUNGEONS_OF_DOOM, key=lambda: (0, 3),
                walkable=np.ones((21, 79), dtype=bool), objects=np.zeros((21, 79), dtype=np.int16),
            ),
            global_logic=SimpleNamespace(dive=SimpleNamespace(
                _melee_ignores_elbereth=lambda _m: False,
                shot_recently=lambda: False,
                pyrolisk_gaze_exposed=lambda: False,
                pet_seen={},
            )),
            inventory=SimpleNamespace(
                items=EmptyItems(),
                items_below_me=[],
                engraving_below_me='',
                get_best_ranged_set=lambda *a, **kw: (None, None),
                _here=lambda: (0, 3, 16, 22),
                unreachable_items_until={},
            ),
            monster_tracker=SimpleNamespace(
                monster_mask=np.zeros((21, 79), dtype=bool),
                peaceful_monster_mask=np.zeros((21, 79), dtype=bool),
            ),
            glyphs=np.zeros((21, 79), dtype=np.int16),
            elbereth_blocked=lambda: True,
            can_engrave=lambda: False,
            hands_welded=lambda: False,
            losing_fight=lambda: True,
            _mobile_hostile_adjacent=lambda radius=1: False,
            _forbidden_engrave_position=None,
            message='',
            log=lambda _m: None,
        )
        # 6 HP <= 8 worst acid blob splash -> melee MUST be hard-vetoed (not even in actions!)
        acts = get_available_actions(ag, [(1, 17, 23, blob, 0)])
        self.assertFalse(any(a[1][0] in ('melee', 'kick') for a in acts))
        # 30 HP > 8 -> melee action IS present (zero churn above lethal splash!)
        ag.blstats.hitpoints = 30
        acts2 = get_available_actions(ag, [(1, 17, 23, blob, 0)])
        self.assertTrue(any(a[1][0] in ('melee', 'kick') for a in acts2))


if __name__ == '__main__':
    unittest.main()
