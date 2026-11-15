"""Separate purpose-driven orchestration; no legacy tour/global policy call.

Native survival, combat, recovery and puzzle skills are composed explicitly.
The bot.py/make_agent shim activates this controller only when the explicit
DECISION1_PURPOSE_AGENT mode flag is true.
"""
from autoascend import jf_config
from autoascend.exceptions import AgentPanic
from autoascend.global_logic import Milestone
from autoascend.glyph import Hunger
from autoascend.level import Level
from autoascend.strategy import Strategy
from autoascend.decision1_transport import Decision1TransportError
from .decisions import DecisionOwner
from .loot import here, public_binding
from .purpose import Phase, Purpose
from .world import PurposeWorld


class PurposeController:
    def __init__(self, agent, journal, *, transport=None, book=None):
        self.agent, self.journal = agent, journal
        self.owner = DecisionOwner(agent, journal, transport=transport, book=book)
        self.world = PurposeWorld(agent, journal)
        self.blocked = set()
        self.last_selected_operation = None
        self.solver_started = False

    def _active(self):
        value = self.owner.book.public()['purpose']
        return None if value is None else Purpose(**value)

    def assess(self):
        purpose = self._active()
        if purpose is None or self.owner.book.phase == Phase.COMPLETED:
            return
        evidence = self.world.completion(purpose)
        if evidence is not None:
            self.owner.book.complete_from_observation(purpose_id=purpose.id,
                criterion=purpose.completion, public_evidence=evidence)
            self.journal(dict(event='purpose_completed_publicly', book=self.owner.book.public()))

    def tick(self):
        a = self.agent
        self.assess()
        if not self.world.loot.ready():
            raise AgentPanic('Purpose controller requires a calm native command boundary')
        self.owner.book.resume_at_safe_boundary()
        with a.disallow_step_calling():
            state = self.world.observe(self.owner.book)
        packet = state['packet']
        offered = {pid:p for pid,p in state['purposes'].items()
                   if packet['available_work_by_purpose'][pid] and (packet['binding'], pid) not in self.blocked}
        if not offered:
            raise AgentPanic('No physically executable purpose at current public boundary')
        recovery = False
        try:
            pid = self.owner.purpose(offered, packet, lambda:public_binding(a))
        except Decision1TransportError:
            # Continue only the exact last model-selected work, in the same
            # purpose and origin floor, if it is freshly physically available.
            # This cannot choose a new route/target or silently restore training.
            last, purpose = self.last_selected_operation, self._active()
            if (last is None or purpose is None or last['purpose_id'] != purpose.id
                    or last['origin'] != here(a)[:2] or purpose.id not in offered):
                raise
            pid, recovery = purpose.id, True
            self.journal(dict(event='provider_error_retained_exact_continuation', previous=last))
        if pid is None:
            return
        purpose = self._active()
        with a.disallow_step_calling():
            current = self.world.observe(self.owner.book)
            tasks = self.world.operations(purpose, current)
        if recovery:
            oid = self.last_selected_operation['operation_id']
            if oid not in tasks:
                raise AgentPanic('Retained model operation unavailable after provider error')
        else:
            oid = self.owner.operation({k:t['facts'] for k,t in tasks.items()}, current['packet'], lambda:public_binding(a))
        if oid is None:
            return
        self.last_selected_operation = dict(purpose_id=pid, operation_id=oid, origin=here(a)[:2])
        receipt = self.world.execute(purpose, tasks[oid])
        if receipt.get('status') == 'stale':
            self.blocked.add((current['packet']['binding'], pid))
            return
        self.owner.book.operation_receipt(purpose_id=pid, operation_id=oid,
            before=receipt['before'], after=receipt['after'],
            public_effects={k:receipt[k] for k in ('status', 'public_message', 'acquired', 'equipped', 'traversed', 'observed_hunger', 'response_available') if k in receipt})
        if receipt['native_inputs'] == 0 and not receipt.get('response_available'):
            self.blocked.add((current['packet']['binding'], pid))
        self.assess()
        self.journal(dict(event='controller_boundary', purpose=self.owner.book.public()))

    @Strategy.wrap
    def _turn(self):
        yield True
        self.tick()

    @Strategy.wrap
    def _native(self, skill, name):
        if not skill.check_condition():
            yield False
        yield True
        self.owner.book.suspend_for_native_emergency(name)
        self.journal(dict(event='native_preemption', skill=name, purpose=self.owner.book.public()))
        skill.run()

    @Strategy.wrap
    def _puzzle(self):
        a, gl = self.agent, self.agent.global_logic
        if a.current_level().dungeon_number != Level.SOKOBAN:
            yield False
        yield True
        self.assess()
        if self.solver_started and gl.milestone > Milestone.SOLVE_SOKOBAN:
            gl._stop_after_soko()
            return  # Never reset a reported terminal solver result and retry it.
        self.solver_started = True
        gl.milestone = Milestone.SOLVE_SOKOBAN
        if gl._soko_over_budget():
            return
        self.journal(dict(event='native_solver_handoff', here=here(a), purpose=self.owner.book.public()))
        if jf_config.SOKO_PRIZE_OWNER and gl.soko_prize_priority().check_condition():
            gl.soko_prize_priority().run()
        else:
            gl.solve_sokoban_strategy().run()

    @Strategy.wrap
    def _inventory_followup(self):
        gl = self.agent.global_logic
        advisor = gl.__dict__.get('_item_id_advisor')
        if (advisor is None or self.agent.current_level().dungeon_number == Level.SOKOBAN
                or not (advisor.handoff.pending_decision or advisor.planning_memory.plan is not None)):
            yield False
        skill = gl.item_id_advisor_step()
        if not skill.check_condition():
            yield False
        yield True
        self.owner.book.suspend_for_native_emergency('complete_existing_inventory_advisor_handoff')
        self.journal(dict(event='native_inventory_followup', purpose=self.owner.book.public()))
        skill.run()

    @Strategy.wrap
    def _restore_armor(self):
        if not self.world.equipment.restoration_candidates():
            yield False
        yield True
        self.world.equipment.restore_pending()

    def strategy(self):
        """Explicit priorities from the native survival substrate, not its tour."""
        a, gl = self.agent, self.agent.global_logic
        skills = [
            ('critical_healing', a.critical_healing()),
            ('blind_combat_escape', a.blind_combat_escape()),
            ('unihorn', a.unihorn()),
            ('deadly_status_and_hunger', a.emergency_strategy()),
            ('unseen_threat', a.unseen_threat()),
            ('urgent_sustenance_sequence', gl.sustenance_sequence().condition(lambda: jf_config.SUSTENANCE_PLAN)),
            ('fight_or_flight', a.fight_or_flight()),
            ('conflict_recovery', gl.conflict_ring_off()),
            ('combat_items', gl.combat_items()),
            ('passive_eye_blocker', a.feye_blocker()),
            ('engulfed_fight', a.engulfed_fight()),
            ('meal_equipment_recovery', a.inventory.meal_equipment.strategy()),
            ('were_unload', a.were_unload().condition(lambda: jf_config.LYCAN_FIXES)),
            ('unload_to_eat', a.unload_to_eat()),
            ('faint_shelter', gl.dive.faint_shelter()),
            ('faint_guard', gl.dive.faint_guard().condition(lambda: jf_config.FAINT_GUARD)),
            ('retreat_and_heal', gl.dive.elbereth_rest().condition(lambda: jf_config.SURVIVAL_IN_TOUR)),
            ('retreat_upstairs', gl.dive.retreat_upstairs().condition(lambda: jf_config.SURVIVAL_IN_TOUR)),
            ('sokoban_top_retreat', gl.soko_top_retreat()),
            ('sokoban_blind_wait', gl.soko_blind_wait()),
            ('water_demon_vigil', gl.dive.water_demon_vigil()),
            ('food_shop_obligations', a.inventory.recover_food_shop_obligations()),
            ('ring_recovery', gl.recover_ring_trial()),
            ('amulet_recovery', gl.recover_amulet_trial()),
            ('armor_restoration', self._restore_armor()),
            ('owned_tool_equipment', a.inventory.tool_equipment.strategy()),
            ('owned_floor_recovery', a.inventory.floor_recovery.strategy()),
            ('urgent_carried_food', a.eat_from_inventory().condition(lambda: a.blstats.hunger_state >= Hunger.WEAK)),
            ('urgent_floor_food', a.eat_staple_from_ground().condition(lambda: a.blstats.hunger_state >= Hunger.WEAK)),
            ('urgent_corpse_food', a.eat_corpses_from_ground(only_below_me=False).condition(lambda: a.blstats.hunger_state >= Hunger.WEAK)),
            ('fight', a.fight2()),
            ('bear_trap_escape', a.escape_bear_trap()),
            ('follow_guard', gl.follow_guard()),
            ('unsqueeze', a.unsqueeze()),
            ('unbox_boulders', a.unbox_boulders()),
            ('rust_exit', a.recover_rust_exit()),
            ('sokoban_exit', a.soko_exit_break()),
            ('gas_escape', a.gas_escape()),
            ('blindfold_recovery', a.unstick_blindfold()),
            ('cure_disease', a.cure_disease()),
            ('unexpected_status', gl.wait_out_unexpected_state_strategy()),
            ('sokoban_food', gl.soko_food().condition(lambda: jf_config.SOKO_GATHER
                and a.current_level().dungeon_number == Level.SOKOBAN and not a.hostile_near(5))),
            ('sokoban_rock_reserve', gl.soko_rocks()),
            ('wear_sokoban_prize', gl.wear_soko_prize()),
        ]
        native = [self._native(skill, name) for name,skill in skills]
        recovery_index = next(i for i,(name,_) in enumerate(skills) if name == 'armor_restoration')
        native.insert(recovery_index, self._inventory_followup())
        native.append(self._puzzle())
        return self._turn().repeat().preempt(a, native, continue_after_preemption=False).repeat()
