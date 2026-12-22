"""Automated structural, invariant, StateFacts, and compilation tests for autoascend.rules."""
from types import SimpleNamespace
import unittest

import nle.nethack as nh

from autoascend.glyph import Hunger
from autoascend.level import Level
from autoascend.rules import (
    GLOBAL_RULES,
    KNOWN_INVERSIONS,
    ORDERING_INVARIANTS,
    OrderingInvariant,
    Rule,
    RuleLayer,
    RuleTable,
    StateFacts,
    Tier,
)
from autoascend.strategy import Strategy


def _make_fake_agent(**overrides):
    bl = SimpleNamespace(
        time=overrides.get('time', 1500),
        hitpoints=overrides.get('hp', 50),
        max_hitpoints=overrides.get('hp_max', 80),
        armor_class=overrides.get('ac', -2),
        experience_level=overrides.get('xl', 8),
        hunger_state=overrides.get('hunger', Hunger.NOT_HUNGRY),
        prop_mask=overrides.get('prop_mask', 0),
        y=overrides.get('y', 10),
        x=overrides.get('x', 20),
        depth=overrides.get('depth', 6),
        dungeon_number=overrides.get('dnum', Level.SOKOBAN),
        level_number=overrides.get('lnum', 1),
    )
    prop = SimpleNamespace(
        blind=overrides.get('blind', False),
        confusion=overrides.get('confusion', False),
        stun=overrides.get('stun', False),
        hallu=overrides.get('hallu', False),
        polymorph=overrides.get('polymorph', False),
    )
    lv = SimpleNamespace(key=lambda: (bl.dungeon_number, bl.level_number))
    inv = SimpleNamespace(engraving_below_me=overrides.get('engraving', ''))
    logs = []
    agent = SimpleNamespace(
        blstats=bl,
        step_count=overrides.get('step_count', 100),
        _update_cycle_id=overrides.get('cycle_id', 5),
        character=SimpleNamespace(prop=prop),
        inventory=inv,
        last_prayed=overrides.get('last_prayed', 400),
        prayer_failed=overrides.get('prayer_failed', False),
        _burned_elbereth=overrides.get('burned_elbereth', None),
        current_level=lambda: lv,
        can_engrave=lambda: overrides.get('can_engrave', True),
        elbereth_blocked=lambda: overrides.get('elbereth_blocked', False),
        losing_fight=lambda: overrides.get('losing_fight', False),
        _mobile_hostile_adjacent=lambda radius=1: overrides.get('hostile_adj', False),
        hostile_near=lambda r=5: overrides.get('hostile_near', False),
        on_update=[],
        _no_step_calls=False,
        log=logs.append,
        logs=logs,
    )
    return agent


class TestGlobalRuleTableInvariants(unittest.TestCase):
    def test_global_rules_valid_structure_and_invariants(self):
        errors = GLOBAL_RULES.validate_invariants(
            invariants=ORDERING_INVARIANTS,
            known_inversions=KNOWN_INVERSIONS,
        )
        self.assertEqual(errors, [], f'RuleTable invariant violations: {errors}')

    def test_global_rules_expected_scale_and_format(self):
        self.assertEqual(len(GLOBAL_RULES.layers), 37)
        self.assertEqual(KNOWN_INVERSIONS, frozenset())
        self.assertGreaterEqual(len(GLOBAL_RULES.all_rules()), 72)
        rendered = GLOBAL_RULES.format_table()
        self.assertIn('unihorn_deadly', rendered)
        self.assertIn('emergency_critical', rendered)
        self.assertIn('critical_healing', rendered)
        self.assertIn('elbereth_rest', rendered)
        self.assertIn('wand_danger', rendered)
        self.assertIn('fight2', rendered)
        self.assertIn('solve_sokoban', rendered)

    def test_known_inversions_are_real_inversions(self):
        """Every KNOWN_INVERSIONS entry must genuinely fail today (no stale debt)."""
        inv_map = {inv.id: inv for inv in ORDERING_INVARIANTS}
        for inv_id in KNOWN_INVERSIONS:
            inv = inv_map[inv_id]
            ok = (
                GLOBAL_RULES.can_preempt(inv.higher, inv.lower)
                if inv.must_preempt
                else GLOBAL_RULES.outranks(inv.higher, inv.lower)
            )
            self.assertFalse(ok, f'KNOWN_INVERSIONS entry {inv_id} already passes!')

    def test_validator_catches_non_monotonic_tiers_and_duplicates(self):
        noop = lambda _logic: Strategy(lambda: (yield False))
        bad = RuleTable([
            RuleLayer('low', Tier.COMBAT_PREP_AND_ENGAGE, (Rule('a', Tier.COMBAT_PREP_AND_ENGAGE, noop),)),
            RuleLayer('high', Tier.CRITICAL_SURVIVAL, (Rule('a', Tier.CRITICAL_SURVIVAL, noop),)),
        ])
        errs = bad.validate_invariants()
        self.assertTrue(any('Non-monotonic tier' in e for e in errs))
        self.assertTrue(any('Duplicate rule name' in e for e in errs))

    def test_validator_catches_broken_invariant_not_in_known_inversions(self):
        noop = lambda _logic: Strategy(lambda: (yield False))
        tbl = RuleTable([
            RuleLayer('l1', Tier.COMBAT_SURVIVAL, (Rule('first', Tier.COMBAT_SURVIVAL, noop),)),
            RuleLayer('l2', Tier.COMBAT_SURVIVAL, (Rule('second', Tier.COMBAT_SURVIVAL, noop),)),
        ])
        inv = OrderingInvariant('TEST_INV', higher='second', lower='first', must_preempt=True)
        errs = tbl.validate_invariants([inv])
        self.assertEqual(len(errs), 1)
        self.assertIn('TEST_INV', errs[0])


class TestRuleTableCompilationAndTracing(unittest.TestCase):
    def test_compile_executes_highest_priority_layer_first(self):
        events = []

        class MiniAgent:
            def __init__(self):
                self.step_count = 0
                self._update_cycle_id = 1
                self._no_step_calls = False
                self.on_update = []
                self.logs = []
                self.blstats = SimpleNamespace(
                    time=100, hitpoints=50, max_hitpoints=50, armor_class=0,
                    experience_level=5, hunger_state=Hunger.NOT_HUNGRY,
                    prop_mask=0, y=5, x=5, depth=1, dungeon_number=0, level_number=1,
                )
                self.character = SimpleNamespace(prop=SimpleNamespace(
                    blind=False, confusion=False, stun=False, hallu=False, polymorph=False,
                ))
                self.inventory = SimpleNamespace(engraving_below_me='')
                self.last_prayed = 0
                self.prayer_failed = False

            def current_level(self):
                return SimpleNamespace(key=lambda: (0, 1))

            def log(self, msg):
                self.logs.append(msg)

            def add_on_update(self, funcs):
                from contextlib import contextmanager
                @contextmanager
                def _cm():
                    for f in funcs:
                        self.on_update.append(f)
                    try:
                        yield
                    finally:
                        for f in funcs:
                            self.on_update.pop(self.on_update.index(f))
                return _cm()

            def call_update_functions(self, funcs=None):
                for f in list(funcs if funcs is not None else self.on_update):
                    f()

            def preempt(self, strategies, func, first_func=None, continue_after_preemption=True):
                from autoascend.exceptions import AgentChangeStrategy
                id2fun = {}
                for strat in strategies:
                    iden = (id(id2fun), id(strat))
                    id2fun[iden] = strat.build_preempt_checker(iden, AgentChangeStrategy)
                call_update = True
                is_first = True
                while True:
                    it = None
                    try:
                        with self.add_on_update(list(id2fun.values())):
                            if call_update:
                                call_update = False
                                self.call_update_functions(list(id2fun.values()))
                            f = (first_func or func) if is_first else func
                            return f.run() if isinstance(f, Strategy) else f()
                    except AgentChangeStrategy as e:
                        if e.args[0] not in id2fun:
                            raise
                        it = e.args[1]
                    if it is not None:
                        try:
                            next(it)
                            assert 0
                        except StopIteration:
                            pass
                        if not continue_after_preemption:
                            break
                    is_first = False

        agent = MiniAgent()
        logic = SimpleNamespace(agent=agent)
        state = {'high_fired': False, 'low_fired': False}

        @Strategy.wrap
        def high_strat():
            if state['high_fired']:
                yield False
                return
            yield True
            state['high_fired'] = True
            agent.step_count += 1
            events.append('high')

        @Strategy.wrap
        def low_strat():
            if state['low_fired']:
                yield False
                return
            yield True
            state['low_fired'] = True
            agent.step_count += 1
            events.append('low')

        @Strategy.wrap
        def base_strat():
            yield True
            agent.step_count += 1
            events.append('base')

        table = RuleTable([
            RuleLayer('high_layer', Tier.CRITICAL_SURVIVAL, (Rule('high', Tier.CRITICAL_SURVIVAL, lambda _: high_strat()),)),
            RuleLayer('low_layer', Tier.COMBAT_SURVIVAL, (Rule('low', Tier.COMBAT_SURVIVAL, lambda _: low_strat()),)),
        ])
        compiled = table.compile(logic, base_strat(), trace=True)
        compiled.run()
        self.assertEqual(events, ['high', 'low', 'base'])
        traced_names = [e['rule'] for e in agent._rule_trace_events]
        self.assertEqual(traced_names, ['high', 'low'])
        self.assertTrue(any('[RULE_TRACE] high_layer/high' in m for m in agent.logs))


class TestStateFacts(unittest.TestCase):
    def test_facts_caching_and_invalidation(self):
        agent = _make_fake_agent(hp=30, hp_max=100, hunger=Hunger.FAINTING, engraving='Elbereth')
        f1 = StateFacts.for_agent(agent)
        f2 = StateFacts.for_agent(agent)
        self.assertIs(f1, f2)
        self.assertAlmostEqual(f1.hp_frac, 0.3)
        self.assertTrue(f1.is_fainting)
        self.assertTrue(f1.on_elbereth)
        self.assertTrue(f1.on_dust_elbereth)
        self.assertFalse(f1.on_burned_elbereth)
        self.assertEqual(f1.prayer_gap, 1100)

        # Advance turn/step -> cache invalidates automatically
        agent.step_count += 1
        agent._burned_elbereth = ((Level.SOKOBAN, 1), 10, 20)
        f3 = StateFacts.for_agent(agent)
        self.assertIsNot(f1, f3)
        self.assertTrue(f3.on_burned_elbereth)
        self.assertFalse(f3.on_dust_elbereth)

    def test_deadly_status_and_scroll_read_contract(self):
        agent = _make_fake_agent(
            prop_mask=nh.BL_MASK_STONE | nh.BL_MASK_BLIND,
            blind=True,
        )
        facts = StateFacts.for_agent(agent)
        self.assertTrue(facts.has_deadly_status)
        self.assertFalse(facts.has_deadly_illness)
        self.assertTrue(facts.is_blind)
        self.assertFalse(facts.can_read_scroll)
        d = facts.to_dict()
        self.assertTrue(d['deadly'])
        self.assertTrue(d['blind'])


class TestSurvivalSplitAndTE2Guards(unittest.TestCase):
    def test_unihorn_deadly_only_vs_nondeadly_split(self):
        from autoascend.agent import Agent
        from autoascend.item import Item

        horn = SimpleNamespace(
            category=nh.TOOL_CLASS,
            status=Item.UNCURSED,
            equipped=False,
            shop_status=Item.NOT_SHOP,
            objs=[SimpleNamespace(name='unicorn horn')],
            is_unambiguous=lambda: True,
            object=SimpleNamespace(name='unicorn horn'),
            text='an uncursed unicorn horn',
        )

        class _Items(list):
            def get_letter(self, _item):
                return 'a'

        def make_ag(cond_mask):
            import contextlib
            ag = Agent.__new__(Agent)
            ag.env = SimpleNamespace(debug_log=lambda **kw: contextlib.nullcontext())
            ag.verbose = False
            ag.character = SimpleNamespace(prop=SimpleNamespace(polymorph=False))
            ag.blstats = SimpleNamespace(time=500)
            ag.last_observation = {'blstats': [0] * (nh.NLE_BL_CONDITION + 1)}
            ag.last_observation['blstats'][nh.NLE_BL_CONDITION] = cond_mask
            ag._observation = {}
            ag.inventory = SimpleNamespace(items=_Items([horn]))
            ag._unihorn_turn = -99
            return ag

        # Non-deadly blindness: deadly_only=True must NOT fire; deadly_only=False MUST fire
        ag_blind = make_ag(nh.BL_MASK_BLIND)
        self.assertFalse(ag_blind.unihorn(deadly_only=True).check_condition())
        self.assertTrue(ag_blind.unihorn(deadly_only=False).check_condition())

        # Deadly food poisoning: deadly_only=True MUST fire; deadly_only=False must NOT fire
        ag_fp = make_ag(nh.BL_MASK_FOODPOIS)
        self.assertTrue(ag_fp.unihorn(deadly_only=True).check_condition())
        self.assertFalse(ag_fp.unihorn(deadly_only=False).check_condition())

        # Stoning: neither unihorn mode fires (unihorn cannot cure stoning!)
        ag_stone = make_ag(nh.BL_MASK_STONE)
        self.assertFalse(ag_stone.unihorn(deadly_only=True).check_condition())
        self.assertFalse(ag_stone.unihorn(deadly_only=False).check_condition())

    def test_elbereth_rest_damage_blocked_precedes_yield_true(self):
        import inspect
        from autoascend.combat.active_combat import ActiveCombatMixin
        src = inspect.getsource(ActiveCombatMixin)
        start = src.index('def elbereth_rest(')
        end = src.index('WATER_DEMON = None', start)
        body = src[start:end]
        # Ensure the final _elbereth_rest_damage_blocked(near) check happens BEFORE yield True
        pos_check = body.rfind('_elbereth_rest_damage_blocked(near)')
        pos_yield = body.rfind('yield True')
        self.assertGreater(pos_check, 0)
        self.assertLess(pos_check, pos_yield)


if __name__ == '__main__':
    unittest.main()
