"""Unit tests for the Strangler-Fig PreSokoMacroPlan module."""
from types import SimpleNamespace
import unittest

from autoascend.global_logic import Milestone
from autoascend.glyph import Hunger
from autoascend.level import Level
from autoascend.presoko_plan import PreSokoMacroPlan


def _make_fake_gl(
    *,
    milestone=Milestone.BE_ON_FIRST_LEVEL,
    xl=5,
    ac=0,
    hp=60,
    max_hp=60,
    turn=3000,
    hunger=Hunger.NOT_HUNGRY,
    prayer_failed=False,
    hallu=False,
    dnum=Level.DUNGEONS_OF_DOOM,
    dlvl=2,
    items=(),
    has_pick=False,
    grind_lv=3,
    first_level_done=False,
    gates_ok=True,
    safe_to_pray=True,
):
    bl = SimpleNamespace(
        experience_level=xl,
        armor_class=ac,
        hitpoints=hp,
        max_hitpoints=max_hp,
        time=turn,
        hunger_state=hunger,
    )
    lv = SimpleNamespace(
        dungeon_number=dnum,
        level_number=dlvl,
        key=lambda: (dnum, dlvl),
    )
    inv_items = [SimpleNamespace(text=t) for t in items]
    agent = SimpleNamespace(
        blstats=bl,
        inventory=SimpleNamespace(items=inv_items),
        character=SimpleNamespace(prop=SimpleNamespace(hallu=hallu)),
        prayer_failed=prayer_failed,
        current_level=lambda: lv,
        is_safe_to_pray=lambda gap=500: safe_to_pray,
        log=lambda msg: None,
    )
    dive = SimpleNamespace(
        _grind_exited=False,
        digging_tool=lambda: (SimpleNamespace(text='a pick-axe') if has_pick else None),
        first_level_done=lambda: first_level_done,
        fed_for_dive=lambda: gates_ok,
        prayer_ready_for_dive=lambda: gates_ok,
        hp_ready_for_dive=lambda: gates_ok,
    )
    gl = SimpleNamespace(
        agent=agent,
        dive=dive,
        milestone=milestone,
        _grind_level=lambda: grind_lv,
    )
    return gl


class TestPreSokoMacroPlan(unittest.TestCase):
    def test_invalid_mode_raises(self):
        gl = _make_fake_gl()
        with self.assertRaises(ValueError):
            PreSokoMacroPlan(gl, mode='bogus_mode')

    def test_parity_mode_invariants(self):
        gl = _make_fake_gl(xl=7, ac=-3, items=('Excalibur',), has_pick=True, grind_lv=2)
        plan = PreSokoMacroPlan(gl, mode='parity')
        self.assertTrue(plan.active)
        self.assertFalse(plan.should_block_balrog_dive())
        self.assertFalse(plan.allows_xl7_exit())
        self.assertFalse(plan.uses_peaceful_mines())
        self.assertFalse(plan.ready_to_exit_grind())
        dec = plan.choose_decision()
        self.assertIsNotNone(dec)
        self.assertEqual(dec.level, (Level.DUNGEONS_OF_DOOM, 2))
        self.assertFalse(dec.pick_trip)

    def test_balrog_dive_blocked_until_after_sokoban(self):
        gl = _make_fake_gl(milestone=Milestone.BE_ON_FIRST_LEVEL)
        plan = PreSokoMacroPlan(gl, mode='xl7_ready')
        self.assertTrue(plan.should_block_balrog_dive())
        gl.milestone = Milestone.SOLVE_SOKOBAN
        self.assertTrue(plan.should_block_balrog_dive())
        gl.milestone = Milestone.FIND_MINES_END
        self.assertFalse(plan.should_block_balrog_dive())

    def test_xl7_ready_respects_safety_gates_and_latches(self):
        # Gates fail -> must NOT exit early even with Excalibur + AC -2
        gl = _make_fake_gl(xl=7, ac=-2, items=('+1 Excalibur',), gates_ok=False)
        plan = PreSokoMacroPlan(gl, mode='xl7_ready')
        self.assertFalse(plan.ready_to_exit_grind())
        self.assertFalse(plan.has_exited_grind())

        # Gates pass -> exits and latches True permanently
        gl.dive.fed_for_dive = lambda: True
        gl.dive.prayer_ready_for_dive = lambda: True
        gl.dive.hp_ready_for_dive = lambda: True
        self.assertTrue(plan.ready_to_exit_grind())
        self.assertTrue(plan.has_exited_grind())
        self.assertTrue(gl.dive._grind_exited)

        # Even if HP drops later, latch stays monotonic (zero flip-flop)
        gl.dive.hp_ready_for_dive = lambda: False
        self.assertTrue(plan.ready_to_exit_grind())

    def test_xl7_kit_is_stricter_than_xl7_ready(self):
        # XL 7, Excalibur, AC 0, no pick, turn 7000: xl7_ready exits, xl7_kit waits
        gl1 = _make_fake_gl(xl=7, ac=0, turn=7000, items=('+1 Excalibur',), has_pick=False)
        self.assertTrue(PreSokoMacroPlan(gl1, mode='xl7_ready').ready_to_exit_grind())

        gl2 = _make_fake_gl(xl=7, ac=0, turn=7000, items=('+1 Excalibur',), has_pick=False)
        self.assertFalse(PreSokoMacroPlan(gl2, mode='xl7_kit').ready_to_exit_grind())

        # With Excalibur + AC -1 + pick -> xl7_kit exits
        gl3 = _make_fake_gl(xl=7, ac=-1, turn=7000, items=('+1 Excalibur',), has_pick=True)
        self.assertTrue(PreSokoMacroPlan(gl3, mode='xl7_kit').ready_to_exit_grind())

    def test_peaceful_mines_never_sets_pick_trip_and_respects_caps(self):
        gl = _make_fake_gl(xl=5, ac=0, hp=55, max_hp=60, turn=4000, has_pick=False)
        plan = PreSokoMacroPlan(gl, mode='mines_peaceful')
        dec = plan.choose_decision()
        self.assertIsNotNone(dec)
        self.assertEqual(dec.level, (Level.GNOMISH_MINES, 1))
        self.assertFalse(dec.pick_trip)  # CRITICAL: never hunt peaceful dwarves

        # Enter Mines 1 at t=4200
        gl.agent.blstats.time = 4200
        m1 = SimpleNamespace(dungeon_number=Level.GNOMISH_MINES, level_number=1, key=lambda: (Level.GNOMISH_MINES, 1))
        gl.agent.current_level = lambda: m1
        self.assertEqual(plan.active_mines_target(), (Level.GNOMISH_MINES, 1))

        # After 350t on Mines 1 -> descend to Mines 2 (never deeper!)
        gl.agent.blstats.time = 4600
        self.assertEqual(plan.active_mines_target(), (Level.GNOMISH_MINES, 2))

        # Finding mithril (AC <= -2) + pick finishes Mines and requests climb-out
        gl.agent.blstats.armor_class = -2
        gl.dive.digging_tool = lambda: SimpleNamespace(text='a pick-axe')
        self.assertIsNone(plan.active_mines_target())
        self.assertTrue(plan.should_climb_out_of_mines())

    def test_peaceful_mines_search_cap_and_low_hp_abort(self):
        gl = _make_fake_gl(xl=5, ac=0, turn=3000, has_pick=False)
        plan = PreSokoMacroPlan(gl, mode='mines_only')
        self.assertEqual(plan.active_mines_target(), (Level.GNOMISH_MINES, 1))
        gl.agent.blstats.time = 3700  # > 650t search cap without entering Mines
        self.assertIsNone(plan.active_mines_target())

        # Low HP abort inside Mines without safe prayer
        gl2 = _make_fake_gl(xl=5, ac=0, turn=3000, has_pick=False, safe_to_pray=False)
        plan2 = PreSokoMacroPlan(gl2, mode='mines_only')
        self.assertEqual(plan2.active_mines_target(), (Level.GNOMISH_MINES, 1))
        m1 = SimpleNamespace(dungeon_number=Level.GNOMISH_MINES, level_number=1, key=lambda: (Level.GNOMISH_MINES, 1))
        gl2.agent.current_level = lambda: m1
        gl2.agent.blstats.hitpoints = 20
        self.assertIsNone(plan2.active_mines_target())
        self.assertTrue(plan2.should_climb_out_of_mines())

    def test_non_first_level_returns_none(self):
        gl = _make_fake_gl(milestone=Milestone.FIND_SOKOBAN)
        plan = PreSokoMacroPlan(gl, mode='xl7_ready')
        self.assertIsNone(plan.choose_decision())


if __name__ == '__main__':
    unittest.main()
