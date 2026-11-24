"""One Decision1 owner for discretionary calm work; native skills are executors.

No combat or Sokoban tactics. Mandatory recovery and emergency layers stay
outside this selector. A navigation choice binds a public floor objective to
native exploration; it does not invent coordinates or override safety vetoes.
"""
import hashlib
import json
from .command_protocol import at_command_boundary
from .level import Level
from . import jf_config
from .decision1_transport import Decision1Transport

RULES = '''Choose one offered calm intent to improve survival and preparation for
Sokoban. Food-empty travel repeatedly required risky hunger prayers in recorded
games. Prefer a currently useful safe food opportunity over discretionary item
experiments; do not assume food can be bought without funds. Item uncertainty
can be delegated to the existing inventory advisor, which retains its stronger
expert fallback. Continue the current milestone when no offered preparation is
worth its time or resources. Candidate availability proves admission only, not
benefit. No action has succeeded until its public receipt is observed. Never
invent objects, commands, tactics, prices, curse status or hidden counters.
Observed staircase goals are strategic alternatives to staying on the current
floor. Unknown destination and food availability remain unknown. Use public
preparation, threats, carried nutrition and actual prior travel receipts to
compare exploration with changing floors; do not alternate stairs without a
concrete public objective. A selected goal persists through guarded single-step
movement until actual traversal, a resource change, or invalidation. After successful traversal, continue retains the observed destination as a
shared floor objective and uses native local exploration there. The explicit
release_shared_progression choice gives strategic routing back to the legacy
milestone, which may return to a previous training floor. Emergency level
changes and milestone completion end that floor lease. Continue without a
floor objective normally means the legacy milestone. If its offered description
explicitly specifies bounded current-floor execution, that choice establishes
and retains the current-floor objective instead; explicit release restores the
legacy route. No Sokoban puzzle or
combat choices are offered.
Normal play is a lawful dwarven female Valkyrie seeking the engine-verified
Sokoban prize. Deeper survival alone is not that objective. Training can improve
survival, but repeated searching spends food/time without guaranteed useful
encounters. Compare staying with food income, prayer uncertainty, equipment,
known routes and progression; do not invent a fixed experience threshold or
assume grinding is sustainable from full HP. Travel does not itself acquire
food. A detour needs a concrete public objective and a way to resume progress.
Carried nutrition is an estimate, especially for partly eaten food; hunger is
ordinal and exact remaining nutrition/prayer timeout are unknown.'''


class CandidateSet(list):
    """Executable candidates plus one shared, source-backed item context."""
    def __init__(self, values=(), *, context_text=None, on_continue=None, public_navigation=None):
        super().__init__(values)
        self.context_text = context_text
        self.on_continue = on_continue
        self.public_navigation = public_navigation
        self.continue_strategy = None


class CalmPolicy:
    def __init__(self, logic, transport=None):
        self.logic = logic
        self.agent = logic.agent
        self.transport = transport if transport is not None else Decision1Transport(max_service_attempts=3, recover_transient=True, agent=self.agent)
        self.last_turn = -1000
        self.last_result = None
        self.failed = False
        self.active_snapshot = None
        self.executor_status = None
        self.acknowledged_food_events = frozenset()
        self.no_input_state = None
        self.no_input_operations = set()

    def ready(self):
        return not self.failed and self.boundary_ready()

    def boundary_ready(self):
        a = self.agent
        from .soko_inventory import active
        return (not a.in_atom_operation and a.last_observation is not None
                and not any(a.last_observation['misc']) and at_command_boundary(a)
                and not getattr(a, '_haiku_item_transaction', False)
                and (a.current_level().dungeon_number != Level.SOKOBAN or active(a))
                and not a.character.prop.blind and not a.character.prop.polymorph
                and not a.character.prop.hallu and int(a.blstats.prop_mask) == 0
                and not a.hostile_near(5)
                and a.blstats.hitpoints >= .75 * a.blstats.max_hitpoints
                and a.blstats.hunger_state < 3
                and a.inventory.items._inventory_valid)

    def food_events(self, available):
        if not jf_config.DECISION1_FOOD_DISCOVERY:
            return frozenset()
        from .calm_food_events import underfoot_events
        return underfoot_events(self.agent, available)

    def pending_food_discovery(self):
        if not jf_config.DECISION1_FOOD_DISCOVERY or not self.ready():
            return False
        from .calm_food import candidates
        with self.agent.disallow_step_calling():
            available = {name: (description, strategy)
                         for name, description, strategy in candidates(self.logic)
                         if strategy.check_condition()}
            return bool(self.food_events(available) - self.acknowledged_food_events)

    def operation_state(self):
        """Bind no-input retry protection to public state, never utility ranking."""
        a = self.agent
        digest = hashlib.sha256()
        public = dict(step=int(a.step_count), turn=int(a.blstats.time),
                      level=list(map(int, a.current_level().key())),
                      inventory=[(a.inventory.items.get_letter(i),i.text,int(i.count))
                                 for i in a.inventory.items])
        digest.update(json.dumps(public,sort_keys=True).encode())
        for key,value in sorted((getattr(a,'last_observation',None) or {}).items()):
            if key.startswith('public_native_'):
                continue  # Opaque native session/binding is not gameplay evidence.
            digest.update(key.encode());digest.update(value.tobytes())
        return digest.hexdigest()

    def note_no_input(self, choice):
        state = self.operation_state()
        if self.no_input_state != state:
            self.no_input_state = state
            self.no_input_operations.clear()
        self.no_input_operations.add(choice)

    def prepare(self, candidates):
        a = self.agent
        strategic = bool(getattr(candidates, "strategic_progression", False))
        if (not self.ready() or (not strategic and a.blstats.time - self.last_turn < 10
                                 and not jf_config.DECISION1_FOOD_DISCOVERY)):
            return None
        if strategic and self.no_input_state != self.operation_state():
            self.no_input_state = self.operation_state()
            self.no_input_operations.clear()
        available = {}
        # Admission cannot issue commands, refresh the map or consult a model.
        with a.disallow_step_calling():
            continue_available = (not strategic or
                                  (candidates.continue_strategy is not None and
                                   candidates.continue_strategy.check_condition()))
            if strategic and "continue_milestone" in self.no_input_operations:
                continue_available = False
            for name, description, strategy in candidates:
                if strategic and name in self.no_input_operations:
                    continue
                if strategy.check_condition():
                    available[name] = (description, strategy)
        if not available and not (strategic and continue_available):
            return None
        if (not strategic and a.blstats.time - self.last_turn < 10
                and not (self.food_events(available) - self.acknowledged_food_events)):
            return None
        b = a.blstats
        packet = dict(schema='calm_intent_v1', step=int(a.step_count), turn=int(b.time),
                      level=list(map(int, a.current_level().key())), position=[int(b.y), int(b.x)],
                      hero=dict(hp=int(b.hitpoints), hpmax=int(b.max_hitpoints),
                                xl=int(b.experience_level), ac=int(b.armor_class),
                                hunger=int(b.hunger_state), gold=int(b.gold), burden=int(b.carrying_capacity)),
                      milestone=getattr(self.logic.milestone, 'name', str(self.logic.milestone)),
                      inventory=[dict(ref=a.inventory.items.get_letter(i), text=i.text, count=int(i.count))
                                 for i in a.inventory.items],
                      candidates={k:v[0] for k,v in available.items()},
                      last_result=self.last_result)
        if strategic:
            from .calm_strategic_progression import context
            packet['strategic_progression'] = context(self.logic)
            packet['strategic_progression']['unavailable_no_input_operations'] = sorted(self.no_input_operations)
        if jf_config.DECISION1_FOOD_DISCOVERY:
            packet['food_discovery'] = dict(
                new_underfoot_meals=len(self.food_events(available) - self.acknowledged_food_events),
                cooldown_bypassed=bool(a.blstats.time - self.last_turn < 10))
        if jf_config.DECISION1_CALM_FOUNTAIN:
            trip = self.logic.__dict__.get('_shared_fountain_trip')
            packet['fountain_preparation'] = dict(
                active_trip=(dict(destination=list(map(int, trip['target'])),
                                  departed=trip['departed']) if trip else None),
                limits='A bounded approach never authorizes a dip. Another selected objective releases this trip.')
        if hasattr(self.logic, '_known_armor_restore'):
            from .known_item_actions import restoration_context
            packet['equipment_recovery'] = restoration_context(self.logic)
        if getattr(candidates, 'public_navigation', None) is not None:
            packet['navigation'] = candidates.public_navigation
        if jf_config.DECISION1_CALM_WANDS:
            from .calm_wands import context as wand_context
            packet['wand_experiments'] = wand_context(self.logic)
        if jf_config.DECISION1_PUBLIC_PROGRESS:
            from .calm_public_progress import PublicProgress
            if not hasattr(self, '_public_progress'):
                self._public_progress = PublicProgress()
            packet['public_progress'] = self._public_progress.observe(packet, getattr(a, '_ta', None))
        if getattr(candidates, 'context_text', None):
            packet['inventory_context'] = candidates.context_text
        if getattr(candidates, 'inventory_only', False):
            packet['authority'] = 'Inventory preparation only; resume the suspended native Sokoban solver. No movement, puzzle, exploration or combat authority.'
        if continue_available:
            packet['candidates']['continue_milestone'] = (
                'Explore this current floor for one bounded segment, then return to Decision1. No legacy training target, Sokoban search route, experience gate or automatic floor choice is delegated. Existing native exploration executes without inventory gathering; choose the explicit inventory-work option for that delegation. No guaranteed food or progress.'
                if strategic else
                'Advance native routing toward the explicitly selected Sokoban entrance-search objective with a 12-input budget at command boundaries. Do not replace it with a local training-floor lease. Existing search abandonment, safety and emergency guards remain. No entrance or prize is assumed.'
                if getattr(candidates,'searching_sokoban',False) else
                'Explore/search only the current public floor with a 12-input budget checked at native command boundaries, then return to shared arbitration. Retain the current-floor objective between consultations; release_shared_progression explicitly restores legacy training routing. No automatic staircase traversal. Emergency guards retain priority; food and discoveries are not guaranteed.'
                if getattr(candidates, 'continue_strategy', None) is not None else
                'Resume the native Sokoban solver without an inventory command or new navigation objective.'
                if getattr(candidates, 'inventory_only', False) else
                'Continue native local exploration on the shared destination floor; preserve its progression objective, no inventory command.'
                if packet.get('navigation', {}).get('floor_objective') is not None else
                'Return control to existing public navigation/milestone executor; no inventory command.')
        return packet, available

    def execute(self, prepared, rebuild):
        packet, available = prepared
        try:
            encoded = json.dumps(packet, sort_keys=True)
        except (TypeError, ValueError) as error:
            self.failed = True
            self.agent.log('CALM_POLICY failure '+json.dumps(dict(
                status='public_packet_not_json_no_call', error_type=type(error).__name__)))
            raise
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        dynamic = {k:v for k,v in packet.items() if k != 'inventory_context'}
        rules = RULES
        if packet.get("strategic_progression") is not None:
            from .calm_strategic_progression import RULES as strategic_rules
            rules += "\n"+strategic_rules
        if jf_config.DECISION1_CALM_WANDS:
            from .calm_wands import RULES as wand_rules
            rules += '\n'+wand_rules
        if jf_config.DECISION1_PUBLIC_PROGRESS:
            from .calm_public_progress import RULES as progress_rules
            rules += '\n'+progress_rules
        if jf_config.DECISION1_CALM_FOUNTAIN:
            from .calm_fountain import RULES as fountain_rules
            rules += '\n'+fountain_rules
        context = rules+'\n'+packet.get('inventory_context', '')+'\n'+json.dumps(dynamic)
        body = dict(model='gemini-decision-1', input=[dict(type='text', text=context)],
                    questions=dict(intent=dict(type='choice', instructions='Select exactly one currently offered intent.',
                                               criteria=packet['candidates'])))
        objective_mode = (jf_config.DECISION1_OBJECTIVE_SELECTOR and
                          (getattr(rebuild(), 'continue_strategy', None) is not None or
                           any(key.startswith('wand_') for key in packet['candidates'])))
        from .calm_objectives import groups
        question_groups = groups(packet) if objective_mode else {'intent':packet['candidates']}
        sole_strategic = (packet.get('strategic_progression') is not None
                          and len(packet['candidates']) == 1)
        if ((len(packet['candidates']) < 2 and not sole_strategic) or len(question_groups) > 255 or
                any(not 1 <= len(actions) <= 255 for actions in question_groups.values())):
            self.failed = True
            self.agent.log('CALM_POLICY failure invalid_choice_capacity_no_call')
            raise ValueError('Shared choice capacity exceeded; no action filtered')
        self.agent.log('CALM_POLICY request '+json.dumps(dict(snapshot=digest, packet=packet), sort_keys=True))
        try:
            if sole_strategic:
                # No choice exists: don't bill a one-option model request or
                # pretend it is a model preference. Still use fresh binding.
                value = dict(answers=dict(intent=dict(choice=next(iter(packet['candidates'])))),
                             objective='only_available_operation')
                self.agent.log('DECISION1_STRATEGIC only_available_operation_no_api')
            elif objective_mode:
                from .calm_objectives import choose
                def still_fresh():
                    current = self.prepare(rebuild())
                    return current is not None and current[0] == packet
                value = choose(packet, body, rules, self.transport, still_fresh, self.agent.log)
                if value.get('objective_stale'):
                    self.agent.log('CALM_POLICY receipt '+json.dumps(dict(status='stale_objective_no_input')))
                    return
            else:
                value = self.transport(body)
        except Exception as error:
            self.failed = True
            failure = dict(status='transport_refused_after_bounded_attempts', error_type=type(error).__name__)
            if isinstance(self.transport, Decision1Transport):
                failure['http_attempts'] = self.transport.last_attempts
            metadata = getattr(error, 'metadata', None)
            if isinstance(metadata, dict):
                # Provider status only: never arbitrary exception text, headers,
                # URLs, response bodies or credential-loader output.
                if type(metadata.get('http_status')) is int:
                    failure['http_status'] = metadata['http_status']
                if metadata.get('status') in ('http_error', 'transport_failure',
                        'credential_unavailable', 'invalid_request', 'invalid_response', 'invalid_usage'):
                    failure['provider_status'] = metadata['status']
            self.agent.log('CALM_POLICY failure '+json.dumps(failure))
            raise
        if 'objective' not in value:
            self.agent.log('CALM_POLICY usage '+json.dumps(dict(actual_api_call=True, model='gemini-decision-1',
                              usage=value.get('usage'), http_attempts=(self.transport.last_attempts if isinstance(self.transport, Decision1Transport) else None), actual_invoice='UNKNOWN'), sort_keys=True))
        answers = value.get('answers')
        if (not isinstance(answers, dict) or set(answers) != {'intent'}
                or not isinstance(answers['intent'], dict)):
            self.failed = True
            self.agent.log('CALM_POLICY failure invalid_answer_no_retry')
            raise ValueError('Invalid calm intent answer')
        choice = answers['intent'].get('choice')
        if not isinstance(choice, str) or choice not in packet['candidates']:
            self.failed = True
            self.agent.log('CALM_POLICY failure unoffered_intent_no_retry')
            raise ValueError('Unoffered calm intent')
        # Native execution can be preempted before it writes a receipt.
        self.agent.log('CALM_POLICY selected '+json.dumps(dict(
            snapshot=digest, choice=choice, objective=value.get('objective'),
            actual_api_call=not sole_strategic), sort_keys=True))
        rebuilt = rebuild()
        fresh = self.prepare(rebuilt)
        if fresh is None or fresh[0] != packet:
            self.agent.log('CALM_POLICY receipt '+json.dumps(dict(choice=choice, status='stale_no_input')))
            return
        # Acknowledge only after the reply and fresh binding. Read-only prepare
        # calls (including objective-stage freshness checks) cannot consume it.
        self.acknowledged_food_events = self.food_events(fresh[1])
        if jf_config.DECISION1_CALM_FOUNTAIN:
            from .calm_fountain import selected
            selected(self.logic, choice)
        before_execution = dict(turn=int(self.agent.blstats.time), step=int(self.agent.step_count),
                                level=list(map(int, self.agent.current_level().key())))
        self.last_turn = int(self.agent.blstats.time)
        if choice == 'continue_milestone':
            if getattr(rebuilt, 'on_continue', None) is not None:
                rebuilt.on_continue()
            strategy = getattr(rebuilt, 'continue_strategy', None)
            if strategy is None:
                self.last_result = dict(choice=choice, status='returned_to_milestone_no_command')
            else:
                self.active_snapshot = digest
                try:
                    acted = strategy.run(return_condition=True)
                finally:
                    self.active_snapshot = None
                self.last_result = dict(choice=choice, status='bounded_local_exploration_returned',
                                        admitted=bool(acted), turn=int(self.agent.blstats.time),
                                        step=int(self.agent.step_count), message=self.agent.message)
        else:
            # The admitted production Strategy rechecks its own state and
            # native command transaction, including any stronger advisor call.
            self.active_snapshot = digest
            self.executor_status = None
            try:
                acted = fresh[1][choice][1].run(return_condition=True)
            finally:
                self.active_snapshot = None
            self.last_result = dict(choice=choice, status=self.executor_status or 'executor_returned', admitted=bool(acted),
                                    turn=int(self.agent.blstats.time), step=int(self.agent.step_count),
                                    message=self.agent.message)
        if 'objective' in value:
            self.last_result['selected_objective'] = value['objective']
        if jf_config.DECISION1_STRATEGIC_PROGRESSION and not packet.get('authority'):
            if self.agent.step_count == before_execution['step']:
                self.note_no_input(choice)
                self.last_result['status'] = 'no_native_input_reconsider_operation'
            from .calm_strategic_progression import record
            record(self.logic, before_execution, self.last_result)
        self.agent.log('CALM_POLICY receipt '+json.dumps(self.last_result, sort_keys=True))
