"""Arena driver and explicit public-only state transfer across actor restarts.

Never copy an Agent, advisor client, transport, environment, callback, native
request or secret. Retain parsed public maps/knowledge, purposes, receipts and
inventory-plan intentions; new commands always need a fresh native binding.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import traceback

from arena_adapter import AutoAscendDriver
from .controller import PurposeController
from .loops import LoopDetector
from .loot import scalar
from .purpose import PurposeBook


class DurableJournal:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def __call__(self, event):
        line = json.dumps(dict(recorded_unix=time.time(), **event), sort_keys=True, default=scalar) + '\n'
        with self.lock, self.path.open('a') as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())


KNOWLEDGE_FIELDS = ('object_to_glyph', 'glyph_to_object', '_glyph_to_price_range',
    '_glyph_to_possible_wand_types', '_glyph_to_allowed_names', '_already_engraved_glyphs',
    'game_discovered_scrolls', '_is_not_bag_of_tricks', 'container_contents', '_last_container_identifier')
PLAN_FIELDS = ('plan', 'observed_at_adoption', 'events', 'ledger')
ADVISOR_FIELDS = ('calls', 'opportunities', 'last_turn', 'seen', 'attempted_methods', 'observed_inventories')
PUBLIC_AGENT_FIELDS = ('last_prayer_turn', 'prayer_failed', '_calendar_luck_may_have_changed', '_haiku_worn', '_haiku_dropped',
                       '_fast_intrinsic', '_fire_res_intrinsic', '_poison_res_intrinsic')
INVENTORY_FIELDS = ('_dig_stash', 'unreachable_items_until', 'dropped_scrolls', '_collection_retry_after')
RECOVERY_FIELDS = {
    'floor_recovery': ('jobs', 'serial'),
    'tool_equipment': ('pending', 'weapon', 'shield', 'tool_name', 'site', 'phase', 'reason', 'last_attempt'),
    'meal_equipment': ('expected', 'drop', 'safe_after', 'pending', 'outcome', 'failure', '_last_slip'),
}


class PublicResume:
    def __init__(self, controller):
        a = controller.agent
        self.book = deepcopy(controller.owner.book)
        self.book.suspend_for_native_emergency('arena_driver_restart')
        self.levels = deepcopy(a.levels)
        self.knowledge = {key:deepcopy(getattr(a.inventory.item_manager, key)) for key in KNOWLEDGE_FIELDS}
        self.agent_fields = {key:deepcopy(getattr(a, key)) for key in PUBLIC_AGENT_FIELDS if hasattr(a, key)}
        self.acquisitions = deepcopy(controller.world.acquisitions)
        self.equipped_evidence = deepcopy(controller.world.equipped_evidence)
        self.expert_completed = deepcopy(controller.world.expert_completed)
        self.pending_stair = deepcopy(controller.world.navigation.pending_stair)
        self.traversals = deepcopy(controller.world.navigation.traversals)
        self.last_observed_level = deepcopy(controller.world.navigation.last_observed_level)
        self.solver_started = controller.solver_started
        self.milestone = a.global_logic.milestone
        self.milestone_since = deepcopy(a.global_logic._milestone_since)
        self.armor_restore = deepcopy(getattr(a.global_logic, '_known_armor_restore', []))
        self.inventory_service = {key:getattr(a.global_logic, key) for key in
            ('_soko_inventory_service_retry_at', '_soko_inventory_service_paused') if hasattr(a.global_logic, key)}
        self.inventory_fields = {key:deepcopy(getattr(a.inventory, key)) for key in INVENTORY_FIELDS if hasattr(a.inventory, key)}
        self.recoveries = {name:{key:deepcopy(getattr(getattr(a.inventory,name),key)) for key in fields}
                           for name,fields in RECOVERY_FIELDS.items()}
        advisor = a.global_logic.__dict__.get('_item_id_advisor')
        self.planning = None if advisor is None else {key:deepcopy(getattr(advisor.planning_memory, key)) for key in PLAN_FIELDS}
        self.advisor_fields = {} if advisor is None else {key:deepcopy(getattr(advisor, key)) for key in ADVISOR_FIELDS}
        # Native pending commands/bindings are deliberately discarded. Preserve
        # public intention and request a fresh plan/rebind after initialization.
        self.interrupted_handoff = bool(advisor is not None and advisor.handoff.pending_decision)

    def install(self, agent, journal, transport=None):
        agent.levels = deepcopy(self.levels)
        for key,value in self.knowledge.items():
            setattr(agent.inventory.item_manager, key, deepcopy(value))
        for key,value in self.agent_fields.items():
            setattr(agent, key, deepcopy(value))
        agent.global_logic._known_armor_restore = deepcopy(self.armor_restore)
        agent.global_logic.milestone = self.milestone
        agent.global_logic._milestone_since = deepcopy(self.milestone_since)
        for key,value in self.inventory_service.items():
            setattr(agent.global_logic, key, value)
        for key,value in self.inventory_fields.items():
            setattr(agent.inventory, key, deepcopy(value))
        for name,fields in self.recoveries.items():
            for key,value in fields.items():
                setattr(getattr(agent.inventory,name), key, deepcopy(value))
        controller = PurposeController(agent, journal, transport=transport, book=deepcopy(self.book))
        controller.world.acquisitions = deepcopy(self.acquisitions)
        controller.world.equipped_evidence = deepcopy(self.equipped_evidence)
        controller.world.expert_completed = deepcopy(self.expert_completed)
        controller.world.navigation.pending_stair = deepcopy(self.pending_stair)
        controller.world.navigation.traversals = deepcopy(self.traversals)
        controller.world.navigation.last_observed_level = deepcopy(self.last_observed_level)
        controller.solver_started = self.solver_started
        if self.planning is not None:
            advisor = agent.global_logic._shared_item_advisor()
            for key,value in self.planning.items():
                setattr(advisor.planning_memory, key, deepcopy(value))
            for key,value in self.advisor_fields.items():
                setattr(advisor, key, deepcopy(value))
            advisor.plan_replan = advisor.planning_memory.plan is not None or self.interrupted_handoff
        journal(dict(event='public_state_restored', purpose=controller.owner.book.public(),
                     levels=len(self.levels), inventory_plan=self.planning,
                     interrupted_handoff=self.interrupted_handoff,
                     limits='No prior pending native command/binding, client, transport or credentials restored.'))
        return controller


class PurposeDriver(AutoAscendDriver):
    def __init__(self, *args, transport_factory=None, journal_factory=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._purpose_controller = None
        self._public_resume = None
        self._transport_factory = transport_factory
        self._journal_factory = journal_factory
        self._purpose_journal = None
        self._purpose_game = 0
        self._last_public_resume = None
        self._loop_detector = LoopDetector()

    def act(self, observation):
        try:
            event = self._loop_detector.observe(observation)
            if event is not None and self._purpose_journal is not None:
                self._purpose_journal(event)
        except (KeyError, OSError, ValueError):
            # Let the existing driver handle a malformed observation or keep
            # playing if the diagnostic journal can't be written.
            pass
        action = super().act(observation)
        try:
            self._loop_detector.action(observation, action)
        except (KeyError, ValueError):
            pass
        return action

    def _start(self, fresh_game):
        if fresh_game:
            self._loop_detector = LoopDetector()
            self._purpose_game += 1
            self._public_resume = None
            self._last_public_resume = None
            directory = Path(os.environ.get('AA_FORENSICS_DIR') or tempfile.gettempdir())
            path = directory / f'decision1-purpose-{os.getpid()}-{self._purpose_game}.jsonl'
            self._purpose_journal = (self._journal_factory(path) if self._journal_factory else DurableJournal(path))
        elif self._purpose_controller is not None:
            # Checkpoints are made by the actor at safe public boundaries.
            # Do not race a killed/late provider thread while copying live state.
            if self._last_public_resume is not None:
                self._public_resume = self._last_public_resume
            else:
                old = self._thread
                if old is not None and old.is_alive():
                    old.join(timeout=.25)
                self._public_resume = PublicResume(self._purpose_controller)
        super()._start(fresh_game)

    def _run_agent(self, agent):
        try:
            sink = self._purpose_journal
            def checkpoint():
                if agent is self._agent and self._purpose_controller is not None:
                    value = PublicResume(self._purpose_controller)
                    if agent is self._agent:
                        self._last_public_resume = value
            def journal(event):
                sink(event)
                if (event.get('event') in ('decision_request', 'purpose_selected',
                        'purpose_completed_publicly', 'controller_boundary',
                        'native_gear_layer_reserved', 'native_gear_layer_removed',
                        'native_solver_handoff') and agent is self._agent):
                    checkpoint()
            transport = self._transport_factory(agent) if self._transport_factory else None
            self._purpose_controller = (self._public_resume.install(agent, journal, transport)
                if self._public_resume is not None else PurposeController(agent, journal, transport=transport))
            # Retain native Agent.main initialization/protocol recovery,
            # replacing only outer orchestration; never run the legacy tour.
            agent.global_logic.global_strategy = self._purpose_controller.strategy
            original_log = agent.log
            def public_log(message):
                original_log(message)
                if message.startswith(('INVENTORY recovery checkpoint', 'CALM_POLICY request ', 'ITEM_ID request ')):
                    checkpoint()
            agent.log = public_log
            journal(dict(event='purpose_driver_active', game=self._purpose_game,
                         resumed=self._public_resume is not None, controller='decision1_agent.controller.PurposeController'))
        except BaseException:
            if agent is self._agent:
                self._thread_error = traceback.format_exc(limit=20)[-8000:]
            return
        super()._run_agent(agent)
