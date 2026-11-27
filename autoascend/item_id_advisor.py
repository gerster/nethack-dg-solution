"""Default-off identification-only consultation. Public state, bounded menu, one action.

Mechanics: read.c identify effect; objnam.c:1344-1380 knowledge dimensions;
invent.c:2944-2980 BUC category inspection reads existing knowledge only.
"""
import hashlib,json,time
from copy import deepcopy
from pathlib import Path
import nle.nethack as nh
from . import jf_config
from .item_id_limits import DEEPSEEK_HANDOFF_TIMEOUT
from .haiku_items import HaikuItems
from .item.consultation import facts,observation_state
from . import item_id_methods as methods
from . import item_id_acquire as acquire
from . import item_id_ground as ground
from . import item_id_charging as charging
from . import item_id_grease as grease
from . import item_id_food_horn as food_horn
from . import item_id_horn as horn
from . import item_id_asset_identify as asset_identify
from . import item_id_food_trade as food_trade
from . import item_id_armor_acquire as armor_acquire
from .item_id_hero_context import decision_signature as hero_decision_signature, attribute_history
from .item_id_healing_context import healing_effect

from .item_id_knowledge_version import improved as improved_knowledge
_PREPARATION_CORE = 'inventory_preparation_context.txt' if improved_knowledge() else 'item_id_baseline_850_preparation.txt'
SYSTEM=(Path(__file__).with_name(_PREPARATION_CORE if jf_config.ITEM_ID_PREPARATION else 'item_id_context.txt').read_text()+'\nStatic source-backed base price catalogue:\n'+Path(__file__).with_name('item_id_spoilers.json').read_text())
from .item_id_knowledge import extend_context
SYSTEM=extend_context(SYSTEM)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

class IdentificationExecutor(HaikuItems):
    def ask(self):
        raise RuntimeError('Identification executor cannot consult a broad advisor')
    def _calls_available(self):
        return False
    def _follow_up(self,A):
        # Known identify menus are owned by Agent._identify_menu_choice.
        # Never invoke the legacy model-driven charging/genocide follow-up.
        if any(q in (self.agent.single_message or self.agent.message or '') for q in self.FOLLOW_UPS):
            self.agent.log('ITEM_ID refused unexpected scroll follow-up')
            self.agent.step(A.Command.ESC)
    def _refuse(self,act,item,freeing_accessories=()):
        if act=='read' and item.is_unambiguous() and item.object.name=='identify':
            return super()._refuse(act,item,freeing_accessories)
        return 'outside identification-only authority'
    def _candidate_actions(self):
        return [p for p in super()._candidate_actions()
                if p['action']=='read' and p.get('identify_target')]

class PreparationExecutor(IdentificationExecutor):
    ALLOW_FOOD_DETECTION = True
    ALLOW_UNKNOWN_INK = True
    ACTIONS=frozenset(('wear','wield','put_on','remove','take_off','read','quaff','eat','dip','write','rub'))
    def _refuse(self,act,item,freeing_accessories=()):
        if act not in self.ACTIONS:
            return 'outside calm preparation authority'
        from . import equipment_policy
        shared_armor = equipment_policy.enabled() and act == 'wear' and item.is_armor()
        if not item.is_unambiguous() and not shared_armor:
            return 'preparation requires a known item type'
        if (act=='read' and item.object.name=='food detection'
                and jf_config.ITEM_ID_FOOD_DETECTION is True
                and self._public_buc(item) not in ('uncursed','blessed')):
            return 'food detection requires publicly known noncursed BUC'
        if act=='rub' and self._public_buc(item)!='blessed':
            return 'lamp rubbing requires publicly known blessed BUC'
        if act in ('wear','wield','put_on') and not shared_armor and self._public_buc(item) not in ('uncursed','blessed'):
            return 'new equipment requires publicly known noncursed BUC'
        return HaikuItems._refuse(self,act,item,freeing_accessories)
    def _candidate_actions(self):
        return [p for p in HaikuItems._candidate_actions(self)
                if p['action']in self.ACTIONS and '.'not in p.get('letter','')
                and not (p['action']=='read' and self._peek(p['letter']).object.name=='identify'
                         and not p.get('identify_target'))]

class ItemIDAdvisor:
    def __init__(self,agent,client_factory=None):
        self.agent=agent;self.executor=(PreparationExecutor(agent) if jf_config.ITEM_ID_PREPARATION else IdentificationExecutor(agent));self.client_factory=client_factory
        from .item_id_planning import InventoryPlanningMemory
        self.planning_memory = InventoryPlanningMemory(agent)
        from .item_id_handoff import InventoryHandoff
        self.handoff = InventoryHandoff()
        self.calls=0;self.opportunities=0;self.last_turn=-10**9;self.seen=set();self.client=None;self.attempted_methods=set();self.observed_inventories=set()
        self.read_replan = False
        self.trade_replan = False
        self.plan_replan = False
        self._followup_retry_at = 0.
        self._followup_failures = 0
    def _identify_stock(self):
        return sum(int(i.count) for i in self.agent.inventory.items
                   if i.is_unambiguous() and i.object.name == 'identify'
                   and i.shop_status not in (i.UNPAID, i.FOR_SALE))
    def _observation_key(self):
        a=self.agent;public={f['ref']:f for f in facts(a)}
        unresolved=[public[a.inventory.items.get_letter(i)] for i in a.inventory.items
                    if i.category==nh.WAND_CLASS and not i.is_unambiguous()
                    and public[a.inventory.items.get_letter(i)]['public_buc']is None]
        return digest(unresolved)if unresolved else None
    def observation_needed(self):
        a=self.agent
        if (not (jf_config.GEMINI_ITEM_ID or jf_config.ITEM_ID_OBSERVE) or a.in_atom_operation
                or not self.executor._calm() or any(a.last_observation['misc']) or int(a.blstats.hunger_state)>=2):return False
        if jf_config.HAIKU_ITEMS or jf_config.DEEPSEEK_STRATEGIC or jf_config.GEMINI_CACHED_CORE:return False
        key=self._observation_key()
        return key is not None and key not in self.observed_inventories
    def observe(self):
        if not self.observation_needed():return
        self.observed_inventories.add(self._observation_key())
        methods.refresh_buc(self.agent)
    def _method_key(self,plan):
        a=self.agent
        target=next((f for f in facts(a) if f['ref']==plan.get('letter',plan.get('identify_target'))),None)
        extra = {'hunger':int(a.blstats.hunger_state),'gold':int(a.blstats.gold)} if plan['action'] in ('quote_food_for_trade','sell_for_food','buy_food') else {}
        if plan['action']=='quote_shop_item' and jf_config.ITEM_ID_KNOWN_ID_QUOTE_REFRESH is True:
            inv=a.inventory
            receipt=inv.__dict__.get('_shop_quotes',{}).get((a.current_level().key(),plan['y'],plan['x']))
            extra={'quote_receipt':receipt,'quote_context':inv.item_id_shop_quote_context()}
        if plan['action']=='fund_identify':extra={'subject_stock':list(map(int,a.inventory._identify_local_stock_offer()or()))}
        if plan['action']=='apply_unicorn_horn':extra=horn.context(a)
        if plan['action']in ('probe_food_horn','use_food_horn'):extra={'generation':getattr(a,'_food_horn_generation',0)}
        if plan['action']=='grease':extra={'application_generation':getattr(a,'_grease_application_generation',0)}
        return digest({'plan':plan,'target':target,'level':list(map(int,a.current_level().key())),
                       'charisma':int(a.blstats.charisma),**extra})
    def _methods(self):
        public=facts(self.agent)
        useful={f['ref']for f in public if set(f['missing'])-{'buc'} and not f['known_empty']}
        useful.update(horn.identification_targets(self.agent, self.executor))
        return [p for p in methods.candidates(self.agent)+horn.candidates(self.agent,self.executor)+asset_identify.candidates(self.agent,self.executor)+acquire.candidates(self.agent,useful,self.executor)+armor_acquire.candidates(self.agent,self.executor)+food_trade.candidates(self.agent,self.executor)+grease.candidates(self.agent,self.executor)+food_horn.candidates(self.agent,self.executor) if self._method_key(p)not in self.attempted_methods]
    def _calls_available(self):
        cap=jf_config.ITEM_ID_MAX_CALLS
        return cap is None or (type(cap)is int and cap>=1
                               and max(self.calls,self.opportunities)<cap)

    def prepare(self, shadow=False):
        """Pure opportunity gate, with independent public diagnostic receipts."""
        trace={}
        proposal=self._prepare(shadow=shadow,trace=trace)
        from .item_id_opportunity_audit import record
        record(self.agent,'prepare',trace)
        return proposal

    def _prepare(self, shadow=False, *, trace=None, inspect_schedule=False):
        # inspect_schedule is diagnostic-only: no caller may execute its
        # counterfactual proposal. Safety, public binding and capability guards
        # remain in force; only timing/cap/seen suppression is inspected past.
        trace={} if trace is None else trace
        trace['schedule_blocks']=[]
        def stop(reason):
            trace['outcome']=reason
            return None
        def scheduled_block(reason):
            trace['schedule_blocks'].append(reason)
            return not inspect_schedule
        a=self.agent;e=self.executor
        if not jf_config.GEMINI_ITEM_ID and not (shadow and jf_config.ITEM_ID_OBSERVE):return stop('disabled')
        from .soko_resource_preparation import owns_discretionary_inventory
        if owns_discretionary_inventory(a):return stop('blocked_task_preparation_owned')
        if time.monotonic() < self._followup_retry_at and scheduled_block('service_backoff'):return stop('service_backoff')
        gap=20 if jf_config.ITEM_ID_EVENT_DRIVEN else jf_config.ITEM_ID_MIN_GAP
        if not self._calls_available() and scheduled_block('call_limit'):return stop('call_limit')
        if type(gap)is not int or gap<1:return stop('invalid_min_gap')
        in_gap = int(a.blstats.time)-self.last_turn<gap and not self.handoff.pending_decision and not self.read_replan and not self.trade_replan and not self.plan_replan
        if in_gap and jf_config.ITEM_ID_ASSET_IDENTIFY is not True and scheduled_block('turn_gap'):return stop('turn_gap')
        # This route cannot silently run beside a broader model controller.
        if jf_config.HAIKU_ITEMS or jf_config.DEEPSEEK_STRATEGIC or jf_config.GEMINI_CACHED_CORE:return stop('conflicting_controller')
        if a.in_atom_operation:return stop('atomic_operation')
        if not e._calm():return stop('not_calm')
        if any(a.last_observation['misc']):return stop('pending_input')
        if int(a.blstats.hunger_state)>=(4 if jf_config.ITEM_ID_PREPARATION else 2):return stop('hunger_guard')
        # A newly actionable local funding quote can override the turn gap.
        if (in_gap and jf_config.ITEM_ID_ASSET_IDENTIFY is True
                and not any(self._method_key(p)not in self.attempted_methods
                            for p in asset_identify.candidates(a,e))
                and scheduled_block('turn_gap')):return stop('turn_gap')
        item_facts=facts(a);by_ref={f['ref']:f for f in item_facts}
        categories={nh.POTION_CLASS:'potion',nh.WAND_CLASS:'wand',nh.RING_CLASS:'ring',nh.AMULET_CLASS:'amulet',nh.SCROLL_CLASS:'scroll',nh.ARMOR_CLASS:'armor',nh.WEAPON_CLASS:'weapon',nh.TOOL_CLASS:'tool',nh.FOOD_CLASS:'food'}
        for item in a.inventory.items:
            by_ref[a.inventory.items.get_letter(item)]['class']=categories.get(item.category,'other')
        # eat.c:1481-1502; wield.c:64-66: known noncursed openers speed
        # tins, while unknown BUC cannot authorize wielding. Identification
        # may resolve that food-preparation prerequisite; it never opens a tin.
        tin_opener_refs={f['ref']for f in item_facts
                         if jf_config.ITEM_ID_PREPARATION is True
                         and f['class']=='tool'and f['known_type']=='tin opener'
                         and any(t['class']=='food'and t['known_type']=='tin'for t in item_facts)}
        # apply.c:1484-1499: knowing magic versus oil changes the existing
        # blessed-lamp rub/blessing plan. The executor already supports ID;
        # do not discard this tool target before the advisor can evaluate it.
        lamp_id_refs={f['ref'] for f in item_facts
                      if f['class']=='tool' and
                      (f['known_type']=='magic lamp' or
                       'magic lamp' in f['possible_types'])}
        buc_prerequisite_refs = horn.identification_targets(a, e)
        useful=set()
        for item in a.inventory.items:
            ref=a.inventory.items.get_letter(item);f=by_ref[ref]
            # Leave prioritization to Gemini; screen out information with no
            # supported utility (coins, known empty redundant wands, full knowledge).
            category=item.category
            relevant=category in (nh.POTION_CLASS,nh.WAND_CLASS,nh.RING_CLASS,nh.AMULET_CLASS,
                                  nh.ARMOR_CLASS,nh.WEAPON_CLASS,nh.SCROLL_CLASS)
            relevant |= category==nh.TOOL_CLASS and (f['known_type']=='magic marker'or ref in tin_opener_refs or ref in lamp_id_refs)
            relevant |= grease.identification_useful(a,item)
            relevant |= ref in buc_prerequisite_refs
            missing=set(f['missing'])
            # BUC alone on a wand does not reveal identity/charges or unlock use.
            if category==nh.WAND_CLASS and (f['known_empty']or missing<= {'buc'}):relevant=False
            if relevant and missing:useful.add(ref)
        actions=[]
        backend_actions=e._candidate_actions()
        trace['backend_candidates']=deepcopy(backend_actions)
        for plan in backend_actions:
            if '.'in plan.get('letter',''):continue # First version: main pack only.
            if jf_config.ITEM_ID_PREPARATION and not plan.get('identify_target'):
                actions.append(plan)
            elif (plan['action']=='read' and plan.get('identify_target')in useful
                    and (set(by_ref[plan['identify_target']]['missing'])-{'buc'}
                         or plan['identify_target']in tin_opener_refs
                         or plan['identify_target']in lamp_id_refs
                         or plan['identify_target']in buc_prerequisite_refs)):actions.append(plan)
        actions.extend(self._methods())
        actions.extend(ground.candidates(a))
        actions.extend(charging.candidates(a,e))
        trace['offered_candidates']=deepcopy(actions)
        if not actions:return stop('no_supported_actions')
        if jf_config.ITEM_ID_EVENT_DRIVEN:
            # Suppress trivial take_off/remove-only menus and unchanged actionable menus
            # for up to 1500 turns, cutting redundant Decision 1 polling 5-10x while
            # reacting immediately to newly acquired items/shops/methods.
            if all(p.get('action') in ('take_off', 'remove') for p in actions):
                return stop('event_take_off_only')
            action_refs = {p.get('letter') for p in actions if p.get('letter')} | {
                p.get('identify_target') for p in actions if p.get('identify_target')
            } | {p.get('target') for p in actions if p.get('target')}
            ev_sig = digest({
                'actions': [
                    (p.get('action'), p.get('letter'), p.get('identify_target'), p.get('target'))
                    for p in actions
                ],
                'items': sorted(
                    (f['ref'], f.get('known_type'), tuple(sorted(f.get('missing') or ())), f.get('buc'))
                    for f in item_facts if f['ref'] in action_refs
                ),
                'level': list(map(int, a.current_level().key())),
                'in_shop': bool(a.current_level().shop_interior[int(a.blstats.y), int(a.blstats.x)]),
            })
            ev_cache = self.__dict__.setdefault('_event_sig_turns', {})
            prev_t = ev_cache.get(ev_sig)
            if prev_t is not None and int(a.blstats.time) - prev_t < 1500 and scheduled_block('event_unchanged'):
                return stop('event_unchanged')
            trace['event_signature'] = ev_sig
            if not inspect_schedule and not shadow:
                ev_cache[ev_sig] = int(a.blstats.time)
        menu={'continue':{'action':'continue'}}
        menu.update({f'id{i}':p for i,p in enumerate(actions)})
        healing=any(f['class']=='potion'and f['known_type']in ('healing','extra healing','full healing')for f in item_facts)
        escape=any(f['class']in ('scroll','wand')and f['known_type']in ('teleportation','digging')and not f['known_empty']for f in item_facts)
        needs={'known_healing_potion_carried':healing,'known_escape_scroll_or_wand_carried':escape}
        signature=digest({'items':item_facts,'actions':actions,'needs':needs,
                          **({'hunger':int(a.blstats.hunger_state),
                              'public_skill_levels':dict(getattr(a.character,'public_skill_observations',{})),
                              'public_hero_status':hero_decision_signature(a, health_relevant=any(
                                  p['action']=='quaff' and healing_effect(
                                      {'hp':int(a.blstats.hitpoints),'hpmax':int(a.blstats.max_hitpoints)},
                                      by_ref.get(p.get('letter'),{})) is not None for p in actions)),
                              'public_attribute_history':attribute_history(a)}
                             if jf_config.ITEM_ID_PREPARATION else {})})
        if any(p['action']=='apply_unicorn_horn'for p in actions):
            signature=digest({'base':signature,'horn_restoration':horn.context(a)})
        from . import item_id_mapping_context as mapping
        mapping_facts = mapping.context(a) if mapping.offered(actions, item_facts) else None
        if mapping_facts is not None:
            signature=digest({'base':signature,'public_mapping_context':mapping_facts})
        trace['opportunity_signature']=signature
        if signature in self.seen and scheduled_block('seen_signature'):return stop('seen_signature')
        state=observation_state(a)
        if not state.get('available'):return stop('public_observation_unavailable')
        if state.get('parsed_inventory_disagreements'):return stop('inventory_disagreement')
        if not state.get('normal_input'):return stop('pending_public_input')
        try:
            environment=self._environment()
        except ValueError as error:
            a.log('ITEM_ID refused native inventory: '+str(error))
            return stop('invalid_public_inventory')
        packet={'scope':'inventory_preparation_v1' if jf_config.ITEM_ID_PREPARATION else 'item_identification_only_v1','snapshot_id':digest({'observation':state,'environment':environment}),
                'environment':environment,
                'items':item_facts,'needs':needs,
                'safety':{'hp':int(a.blstats.hitpoints),'hpmax':int(a.blstats.max_hitpoints),
                          'hunger':int(a.blstats.hunger_state),'calm':True,'normal_input':True},
                'legal_actions':menu,
                'capability_limits':['Only the offered actions can be requested.',
                  'Local altar/engraving/quotes plus offered buy_identify_target and contingent quote_identify_target chains are callable; purchase chains reuse existing adjacent-shop navigation, food reserve, ownership verification and a bound target read.',
                  'Public BUC-menu observations are not paid identification opportunities.']}
        if jf_config.ITEM_ID_PREPARATION and jf_config.ITEM_ID_PERSISTENT_PLANS:
            packet['plan_ack_contract'] = 'retain_revise_clear_v1'
            packet['plan_text_contract'] = 'bounded_plan_text_v2'
        from .item_id_decision_context import enrich
        from .item_id_food_context import normal_race_name
        enrich(packet, public_normal_race=normal_race_name(a.character))
        mapping.enrich(packet, mapping_facts)
        from .equipment_policy import enrich_packet
        enrich_packet(a, packet)
        if jf_config.ITEM_ID_ACCESSORY_CAPABILITY_CONTEXT:
            from .equipment_capabilities import enrich_packet as enrich_capabilities
            enrich_capabilities(a, packet)
        from .item_id_plan_contract import enrich as enrich_plan_contract
        enrich_plan_contract(packet)
        trace['outcome']='scheduling_blocked' if trace['schedule_blocks'] else 'ready'
        trace['snapshot_id']=packet['snapshot_id']
        return {'packet':packet,'signature':signature}
    def shadow_continue(self,proposal):
        """Match a consultation's scheduler/cadence without constructing a client."""
        if self.prepare(shadow=True)!=proposal:return
        self.seen.add(proposal['signature']);self.last_turn=int(self.agent.blstats.time);self.opportunities+=1
        self.read_replan = False
        self.trade_replan = False
        self.plan_replan = False
        self.handoff.consume_decision()
        self.agent.log('ITEM_ID shadow_continue '+json.dumps({'snapshot_id':proposal['packet']['snapshot_id']},sort_keys=True))
    def execute_shared_choice(self, proposal, choice, *, shared_snapshot):
        """Consume an externally selected, still-current legal item action.

        The shared Decision1 owner already paid for this choice. Reuse the
        existing parser, transaction owner and native executor without a second
        model consultation. Existing persistent goals remain on the expert route.
        """
        if not isinstance(shared_snapshot, str) or len(shared_snapshot) != 64:
            raise ValueError('Missing shared decision binding')
        fresh = self.prepare()
        if fresh is None or fresh != proposal:
            return None
        p = proposal['packet']
        if p.get('environment', {}).get('inventory_planning', {}).get('plan') is not None:
            raise ValueError('Shared direct choice cannot replace an existing objective')
        from .item_id_response import parse_response
        decision = dict(choice=choice, reason='Selected by the bound shared Decision1 owner.',
                        inventory_plan=None)
        if p.get('plan_ack_contract') == 'retain_revise_clear_v1':
            decision['plan_ack'] = 'clear'
        decision = parse_response(json.dumps(decision), p, planning=bool(
            jf_config.ITEM_ID_PERSISTENT_PLANS and p.get('scope') == 'inventory_preparation_v1'))
        self.seen.add(proposal['signature'])
        self.last_turn = int(self.agent.blstats.time)
        self.opportunities += 1
        self.read_replan = self.trade_replan = self.plan_replan = False
        self.handoff.consume_decision()
        self.agent.log('CALM_POLICY item_choice '+json.dumps(dict(
            shared_snapshot=shared_snapshot, item_snapshot=p['snapshot_id'], decision=decision), sort_keys=True))
        return self.execute(dict(proposal=proposal, decision=decision))

    def consult_shared_expert(self, proposal):
        """Explicit shared-selector referral goes straight to the existing expert."""
        fresh = self.prepare()
        if fresh != proposal or fresh is None:
            return None
        return self._consult_ready(proposal, shared_expert=True)

    def consult(self,proposal):
        fresh=self.prepare()
        if fresh!=proposal:return None
        return self._consult_ready(proposal)
    def consult_native_menu(self, packet, request):
        """Already-open public identify menu; no reading/movement authority."""
        a = self.agent
        if (not jf_config.GEMINI_ITEM_ID or not jf_config.ITEM_ID_NATIVE_MENU
                or not self._calls_available()
                or not self.executor._calm(native_identify_request=request) or a.env.native_request() != request
                or request['kind'] != 'menu'):
            return None
        if jf_config.HAIKU_ITEMS or jf_config.DEEPSEEK_STRATEGIC or jf_config.GEMINI_CACHED_CORE:
            return None
        # Native target choices belong to the same recorded decision stream.
        # The prefix client still matches the full packet and refuses paid
        # release until its exact declared opportunity; do not skip entries.
        result = self._consult_ready({'packet':packet,'signature':digest(packet)})
        if a.env.native_request() != request:
            return None
        return result
    def _consult_ready(self,proposal, *, shared_expert=False):
        from .item_id_opportunity_audit import record
        record(self.agent,'consultation_start',dict(outcome='requested',
            opportunity_signature=proposal['signature'],snapshot_id=proposal['packet']['snapshot_id'],
            pending_decision=self.handoff.pending_decision),force=True)
        p=proposal['packet'];self.seen.add(proposal['signature']);self.last_turn=int(self.agent.blstats.time);self.calls+=1;self.opportunities+=1
        if p.get('decision_boundary') != 'native_identify_menu':
            self.read_replan = False
            self.trade_replan = False
            self.plan_replan = False
            self.handoff.consume_decision()
        self.agent.log('ITEM_ID request '+json.dumps(p,sort_keys=True))
        request_digest=digest(p)
        started=time.monotonic();accepted=False
        timeout=DEEPSEEK_HANDOFF_TIMEOUT if jf_config.ITEM_ID_PROVIDER=='deepseek' else 30.
        self.agent._advisor_request_deadline=started+timeout
        try:
            if shared_expert:
                from .decision1_expert_client import CompactInventoryExpert
                selected_client = CompactInventoryExpert(model=jf_config.ITEM_ID_DECISION1_EXPERT_MODEL)
            else:
                if self.client is None:
                    factory=self.client_factory or make_client
                    self.client=factory() if self.client_factory else make_client(agent=self.agent)
                selected_client = self.client
            from .item_id_prompt_profiles import select_system
            system,profile=select_system(SYSTEM,p)
            if profile!='base':self.agent.log('ITEM_ID prompt_profile '+json.dumps({'profile':profile,'system_sha256':hashlib.sha256(system.encode()).hexdigest()},sort_keys=True))
            response=selected_client.create(system=system,messages=[{'role':'user','content':json.dumps(p,sort_keys=True)}])
            self.agent.log('ITEM_ID usage '+json.dumps(getattr(response,'metadata',{}),sort_keys=True))
            raw=''.join(block.text for block in response.content if getattr(block,'type','text')=='text')
            a_response={'text':raw}
            self.agent.log('ITEM_ID response '+json.dumps(a_response,sort_keys=True))
            if digest(p)!=request_digest:
                raise ValueError('Request packet mutated during consultation')
            from .item_id_response import parse_response
            try:
                decision=parse_response(raw,p,planning=bool(jf_config.ITEM_ID_PERSISTENT_PLANS
                    and p.get('scope')=='inventory_preparation_v1'))
            except ValueError as error:
                # Broker-owned validation messages only, never transport/key
                # exceptions. Keep raw response separately and explain refusal.
                self.agent.log('ITEM_ID reply_validation '+json.dumps({
                    'error_type': type(error).__name__, 'reason': str(error)}, sort_keys=True))
                if jf_config.ITEM_ID_PERSISTENT_PLANS and p.get('scope') == 'inventory_preparation_v1':
                    self.planning_memory.rejected_reply(raw, p, str(error))
                raise
            self.agent.log('ITEM_ID decision '+json.dumps(decision,sort_keys=True));accepted=True
            self._followup_retry_at=0.;self._followup_failures=0
            return {'proposal':proposal,'decision':decision}
        except Exception as exc:
            self.agent.log('ITEM_ID refusal '+type(exc).__name__)
            metadata=getattr(exc,'metadata',None)
            if isinstance(metadata,dict):
                self.agent.log('ITEM_ID failure '+json.dumps(metadata,sort_keys=True))
            if (p.get('decision_boundary') != 'native_identify_menu'
                    and p.get('scope') in ('inventory_preparation_v1','item_identification_only_v1')):
                # Requesting advice does not acknowledge the opportunity when
                # no valid decision returned. Rebuild public state on retry;
                # never cache/replay the failed response or repeat an action.
                self.seen.discard(proposal['signature'])
                self.handoff.request_decision()
                self._followup_failures=min(self._followup_failures+1,5)
                delay=min(30.*2**(self._followup_failures-1),300.)
                self._followup_retry_at=time.monotonic()+delay
                self.agent.log('ITEM_ID consultation_deferred '+json.dumps(
                    dict(reason=type(exc).__name__,retry_after_seconds=delay),sort_keys=True))
            return None
        finally:
            finished=time.monotonic()
            self.agent._advisor_request_deadline=None
            self.agent._advisor_request_finished=finished
            self.agent._advisor_wait_seconds=float(getattr(self.agent,'_advisor_wait_seconds',0.))+min(finished-started,timeout+0.5)
            self.agent.log('ITEM_ID timing '+json.dumps({'snapshot_id':p['snapshot_id'],'elapsed_seconds':round(finished-started,6),'handoff_timeout_seconds':timeout,'decision_returned':accepted,'provider':jf_config.ITEM_ID_PROVIDER},sort_keys=True))
    def _environment(self):
        environment=methods.context(self.agent)
        from .native_inventory_context import context
        native_inventory=context(self.agent)
        if native_inventory is not None:
            environment=dict(environment,native_inventory=native_inventory)
        if jf_config.ITEM_ID_PREPARATION:
            from .item_id_armor_context import enrich as armor_context
            context=armor_context(self.agent,self.executor._strategic_context())
            # potion.c:629-635 restores drained levels. The current XL alone
            # omits this public preparation need; never read u.ulevelmax.
            from .item_id_hero_context import experience_level_history
            experience = experience_level_history(self.agent)
            if experience:
                context['public_experience_level_history'] = experience
            from .item.public_quaff_knowledge import public_evidence
            quaff_effects = public_evidence(self.agent.character)
            if quaff_effects:
                context['verified_public_quaff_effects'] = quaff_effects
            from .item_id_tool_context import context as tool_context
            if improved_knowledge():
                context['recent_public_excavation_observations'] = tool_context(self.agent)
            hunger=context.get('hunger_planning',{})
            for key in ('minimum_reconsultation_gap_turns','maximum_reconsultation_gap_turns'):
                hunger.pop(key,None)
            for food in hunger.get('food',[]):
                food.pop('nominal_coverage_at_minimum_reconsultation',None)
            context['consultation_schedule']={'minimum_gap_turns':jf_config.ITEM_ID_MIN_GAP,
                'future_calm_consultation_guaranteed':False}
            context['recent_executor_outcomes']=getattr(self.executor,'_outcomes',[])[-4:]
            environment=dict(environment,inventory_preparation=context)
            if jf_config.ITEM_ID_GROUND_PICKUP:environment['ground_acquisition']=ground.context(self.agent)
            if jf_config.ITEM_ID_SHOP_ARMOR_BUY:environment['armor_acquisition']=armor_acquire.context(self.agent,self.executor)
            if jf_config.ITEM_ID_SHOP_FOOD_TRADE:environment['shop_food_trade']=food_trade.context(self.agent,self.executor)
            if jf_config.ITEM_ID_FOOD_HORN:environment['food_horn']=food_horn.context(self.agent,self.executor)
            if jf_config.ITEM_ID_GREASE:environment['grease_preparation']=grease.context(self.agent,self.executor)
            funding=asset_identify.context(self.agent,self.executor)
            if funding:environment['identify_funding']=funding
            if horn.candidates(self.agent,self.executor):
                environment['horn_restoration']=dict(horn.context(self.agent),available_actions=horn.candidates(self.agent,self.executor))
        if jf_config.ITEM_ID_PERSISTENT_PLANS and jf_config.ITEM_ID_PREPARATION:
            # Same bounded public receipts as the native identify route.
            # Observations are not proof of semantic success or future commands.
            environment = dict(environment, recent_bot_item_receipts=deepcopy(
                list(getattr(self.agent, '_bot_item_receipts', ()))[-4:]))
            planning = self.planning_memory.context(facts(self.agent))
            blocked = []
            primary = {nh.ARMOR_CLASS:'wear', nh.WEAPON_CLASS:'wield', nh.RING_CLASS:'put_on',
                       nh.AMULET_CLASS:'put_on', nh.SCROLL_CLASS:'read', nh.POTION_CLASS:'quaff', nh.TOOL_CLASS:'rub'}
            from .item_id_prerequisites import enabled as prerequisite_context_enabled
            for item in self.agent.inventory.items:
                act = primary.get(item.category)
                if prerequisite_context_enabled() and item.category == nh.TOOL_CLASS:
                    act = 'rub' if item.is_unambiguous() and item.object.name == 'magic lamp' else None
                if act is None:continue
                reason = self.executor._refuse(act,item)
                if reason:blocked.append(dict(ref=self.agent.inventory.items.get_letter(item),action=act,blocker=reason))
            from .item_id_equipment_intent import context as equipment_intent_context
            planning['ordinary_equipment_handoff'] = equipment_intent_context(self.agent)
            planning['blocked_preparation_actions'] = blocked
            environment = dict(environment,inventory_planning=planning)
        environment['inventory_execution'] = self.handoff.context()
        from .item_id_prerequisites import enrich_environment
        enrich_environment(environment, facts(self.agent), observed_turn=int(self.agent.blstats.time),
                           horn=horn.context(self.agent), attempt_history=horn.attempt_history(self.agent))
        from .item_id_general_prerequisites import enrich_environment as enrich_general_prerequisites
        enrich_general_prerequisites(environment, facts(self.agent))
        return environment
    def execute(self,result):
        if not result:return 0
        from .item_id_handoff import input_kind, observed_effect_changed
        from .exceptions import AgentPanic
        a=self.agent;p=result['proposal']['packet'];d=result['decision']
        plan=p['legal_actions'].get(d.get('choice'))
        if plan is None:return 0
        before=observation_state(a)
        input_steps_before=a.step_count
        ready=self.handoff.begin(p['snapshot_id'],plan,before,input_kind(a))
        did=0;error=None;self._handoff_rejection=None;self._public_item_facts_changed=False
        try:
            if ready:did=self._execute_backend(result)
            return did
        except Exception as exc:
            error=type(exc).__name__
            raise
        finally:
            try:after=observation_state(a)
            except Exception:after=None
            # Existing action-specific verification stays in its backend.
            # Continuing a real nonfood result must not depend on optional
            # prose being present in inventory_plan.
            observed_progress=bool(plan['action']!='eat'
                and observed_effect_changed(before,after))
            # Missing observation cannot prove that a submitted action had no
            # effect. Retain a decision need, never an executable retry.
            uncertain_progress=bool(plan['action'] not in ('eat','continue')
                and (did or a.step_count>input_steps_before)
                and (not after or not after.get('available')
                     or after.get('parsed_inventory_disagreements')))
            receipt=self.handoff.finish(after,input_kind(a),did,error=error,
                reconsider=observed_progress or uncertain_progress or self._public_item_facts_changed or self.read_replan or self.trade_replan or self.plan_replan,
                rejection=self._handoff_rejection,
                public_item_facts_changed=self._public_item_facts_changed)
            a.log('ITEM_ID transaction '+json.dumps(receipt,sort_keys=True))
            if receipt['status']=='protocol_pending' and error is None:
                raise AgentPanic('Inventory transaction left native input pending')

    def followup_must_wait(self):
        from .item_id_handoff import input_kind
        a=self.agent
        if (a.in_atom_operation or input_kind(a)!='command' or not self.executor._calm()
                or time.monotonic() < self._followup_retry_at
                or not self._calls_available() or int(a.blstats.hunger_state)>=
                (4 if jf_config.ITEM_ID_PREPARATION else 2)):
            return True
        state=observation_state(a)
        return not state.get('available') or bool(state.get('parsed_inventory_disagreements'))

    def _reject_handoff(self,reason):
        self._handoff_rejection=reason
        return 0

    def _execute_backend(self,result):
        if not result:return 0
        proposal=result['proposal'];p=proposal['packet'];d=result['decision'];e=self.executor;a=self.agent
        try:
            environment=self._environment()
        except ValueError:
            return self._reject_handoff('invalid_public_inventory')
        if digest({'observation':observation_state(a),'environment':environment})!=p['snapshot_id']:
            return self._reject_handoff('stale_snapshot')
        if a.in_atom_operation or not e._calm()or any(a.last_observation['misc'])or int(a.blstats.hunger_state)>=(4 if jf_config.ITEM_ID_PREPARATION else 2):
            return self._reject_handoff('unsafe_boundary')
        if d['snapshot_id']!=p['snapshot_id']or d['choice']not in p['legal_actions']:
            return self._reject_handoff('unbound_decision')
        plan=p['legal_actions'][d['choice']]
        mapping_card=p.get('decision_context',{}).get('actions',{}).get(d['choice'],{}).get('public_mapping_context')
        if mapping_card is not None:
            from .item_id_mapping_context import context as mapping_context
            if mapping_card != mapping_context(a):
                return self._reject_handoff('mapping_context_changed')
        if plan['action']=='continue':
            if jf_config.ITEM_ID_PERSISTENT_PLANS and p.get('scope')=='inventory_preparation_v1':
                self.planning_memory.accept(d,p)
            return 0
        # Recheck each backend's actual capabilities, independently of model output.
        ground_pickup=plan['action']=='pickup_ground'
        bound_charge=plan['action']=='charge'
        bound_food_horn=plan['action']in ('probe_food_horn','use_food_horn')
        bound_grease=plan['action']=='grease'
        bound_horn=plan['action']=='apply_unicorn_horn'
        bound_id_funding=plan['action']=='fund_identify'
        armor_purchase=plan['action']=='buy_armor'
        trade=plan['action']in ('quote_food_for_trade','sell_for_food','buy_food')
        local=armor_purchase or bound_id_funding or bound_horn or bound_grease or bound_food_horn or trade or bound_charge or ground_pickup or plan['action']in ('altar_test','engrave_wand','quote_shop_item','buy_identify_target','quote_identify_target')
        if local:
            if plan not in (food_horn.candidates(a,e)if bound_food_horn else grease.candidates(a,e)if bound_grease else charging.candidates(a,e)if bound_charge else ground.candidates(a)if ground_pickup else self._methods()):return self._reject_handoff('capability_changed')
            self.attempted_methods.add(self._method_key(plan))
        else:
            if plan not in e._candidate_actions():return self._reject_handoff('capability_changed')
            executable=e.executable([dict(plan)])
            if len(executable)!=1:return self._reject_handoff('executor_refused')
        if jf_config.ITEM_ID_PERSISTENT_PLANS and p.get('scope')=='inventory_preparation_v1':
            self.planning_memory.accept(d,p)
        if jf_config.ITEM_ID_PERSISTENT_PLANS:
            from .item_id_equipment_intent import before_action
            before_action(a,plan)
        horn_before=horn.attributes(a) if bound_horn else None
        information_before=facts(a)
        from .item_id_plan_contract import record_progress
        record_progress(a, plan, 'selected', request_snapshot=p['snapshot_id'])
        # A refused purchase may still discover a changed public stock price.
        # Retain that information without treating the acquisition as completed.
        from .item_id_plan_contract import enabled as shared_plan_contract
        quote_key = ((a.current_level().key(), plan['y'], plan['x'])
                     if plan['action'] == 'buy_identify_target' or
                     (shared_plan_contract() and plan['action'] in
                      ('quote_identify_target', 'quote_shop_item')) else None)
        quote_before = deepcopy(a.inventory.__dict__.get('_shop_quotes', {}).get(quote_key))
        identify_before = self._identify_stock()
        native_before=a.step_count
        # The executor retains a rolling history for later context. A receipt
        # must bind only new outcome objects to this execution, even when that
        # history is full and appending truncates it back to four entries.
        prior_outcomes=tuple(getattr(e,'_outcomes',()))
        previous=getattr(a,'_haiku_item_transaction',False);a._haiku_item_transaction=True
        try:
            e._deepseek_bound_state=observation_state(a)
            if local:
                if armor_purchase:
                    outcome=armor_acquire.execute(a,e,plan);did=int(bool(outcome and outcome['verified_inventory_result']))
                    if outcome:e._outcomes=(getattr(e,'_outcomes',[])+[dict(outcome,t=int(a.blstats.time))])[-4:]
                elif bound_id_funding:
                    outcome=asset_identify.execute(a,e,plan,p['snapshot_id']);did=int(bool(outcome and outcome['verified_inventory_result']))
                    if outcome:e._outcomes=(getattr(e,'_outcomes',[])+[dict(outcome,t=int(a.blstats.time))])[-4:]
                elif bound_horn:
                    outcome=horn.execute(a,e,plan);did=int(outcome is not None)
                    if outcome:e._outcomes=(getattr(e,'_outcomes',[])+[dict(outcome,t=int(a.blstats.time))])[-4:]
                elif bound_food_horn:
                    outcome=food_horn.execute(a,e,plan);did=int(bool(outcome and (outcome['verified_inventory_result']or outcome['stage']=='musical_cancelled')))
                    if outcome:e._outcomes=(getattr(e,'_outcomes',[])+[dict(outcome,t=int(a.blstats.time))])[-4:]
                elif bound_grease:
                    outcome=grease.execute(a,e,plan);did=int(bool(outcome and outcome['verified_inventory_result']))
                    if outcome:e._outcomes=(getattr(e,'_outcomes',[])+[dict(outcome,t=int(a.blstats.time))])[-4:]
                elif trade:
                    outcome=food_trade.execute(a,e,plan,p['snapshot_id'])
                    did=int(bool(outcome and (outcome.get('information_gained')or outcome.get('verified_inventory_result'))))
                    if outcome:e._outcomes=(getattr(e,'_outcomes',[])+[dict(outcome,t=int(a.blstats.time))])[-4:]
                    self.trade_replan=bool(plan['action']=='quote_food_for_trade'and did)
                elif bound_charge:
                    outcome=charging.execute(a,e,plan);did=int(bool(outcome and outcome['verified_inventory_result']))
                    if outcome:e._outcomes=(getattr(e,'_outcomes',[])+[dict(outcome,t=int(a.blstats.time))])[-4:]
                    a.log('ITEM_ID charging_outcome '+json.dumps(outcome,sort_keys=True))
                elif ground_pickup:
                    outcome=ground.execute(a,plan);did=int(bool(outcome and outcome['verified_inventory_result']))
                    # The next planner sees observed acquisition, not just its previous intention.
                    if outcome:
                        e._outcomes=(getattr(e,'_outcomes',[])+[dict(outcome,t=int(a.blstats.time))])[-4:]
                    a.log('ITEM_ID ground_outcome '+json.dumps(outcome,sort_keys=True))
                elif plan['action']=='quote_identify_target':did=int(acquire.quote_identify(a,plan,e))
                else:did=int(acquire.execute(a,plan,e)if plan['action']=='buy_identify_target'else methods.execute(a,plan))
                if plan['action']=='altar_test':self.observed_inventories.clear()
            else:did=e.execute(executable)
            information_after=facts(a)
            # A source-backed price clue can resolve a carried item's type
            # without changing native inventory text (informal identification).
            # Reconsider the actual public effect even if no optional model
            # objective was supplied. Clock/history bookkeeping is not in facts.
            self._public_item_facts_changed = bool(did and plan['action'] not in ('eat','continue')
                                                   and information_before != information_after)
            if quote_key is not None:
                quote_after = a.inventory.__dict__.get('_shop_quotes', {}).get(quote_key)
                from .item_id_plan_contract import quote_evidence
                self._public_item_facts_changed |= quote_evidence(quote_before) != quote_evidence(quote_after)
            if jf_config.ITEM_ID_PERSISTENT_PLANS:
                self.plan_replan = self.planning_memory.outcome(plan,information_before,information_after,did,
                    **({'effect_before':horn_before,'effect_after':horn.attributes(a)}if bound_horn else {}))
                # apply.c:1987-2008: one application need not restore the
                # observed loss. A real public attribute change deserves a
                # fresh decision even when the optional objective was omitted.
                # This never queues another horn action or advances on no-op.
                if (bound_id_funding or armor_purchase) and did:
                    self.plan_replan = True
                if bound_horn and did and horn_before != horn.attributes(a):
                    self.plan_replan = True
                if self.plan_replan:a.log('ITEM_ID planning_handoff '+json.dumps({'action':plan,'reason':'observed public attributes changed; fresh decision required'if bound_horn else 'observed public inventory changed; fresh decision required'},sort_keys=True))
            # read.c:1482-1506 consumes the scroll before identifying. Replan
            # only after actual public knowledge gain and verified stock loss.
            old = {f['ref']: f for f in information_before}
            # invent.c:2267-2273: identification also discovers the global type.
            # Refresh through the public discoveries UI, not inferred item types,
            # before the next planner builds its writing menu and recipe context.
            if did and any(f['ref'] in old and 'type' in old[f['ref']]['missing']
                           and 'type' not in f['missing'] for f in information_after):
                a.inventory.item_manager.update_object_glyph_mapping()
            gain = any(f['ref'] in old and
                       (set(old[f['ref']]['missing']) - set(f['missing'])) - {'buc'}
                       for f in information_after)
            remaining = self._identify_stock()
            self.read_replan = bool(jf_config.ITEM_ID_READ_REPLAN and did and gain
                                    and 0 < remaining < identify_before)
            if self.read_replan:
                a.log('ITEM_ID replan_granted '+json.dumps(
                    {'identify_before':identify_before,'identify_remaining':remaining,
                     'reason':'verified public knowledge gain after identify consumption'},sort_keys=True))
            scope={}
            if plan['action']=='quote_identify_target':
                ref=plan['identify_target']
                before=next((f for f in information_before if f['ref']==ref),None)
                after=next((f for f in information_after if f['ref']==ref),None)
                scope={'information_scope':'carried' if before and after and before!=after else 'ground'}
            record_progress(a, plan, 'step_returned', executor_reported=did,
                            public_inventory_changed=information_before != information_after,
                            information_scope=scope.get('information_scope'))
            a.log('ITEM_ID receipt '+json.dumps({'choice':d['choice'],'plan':plan,'executed':did,'native_steps':a.step_count-native_before,'outcomes':([outcome]if (armor_purchase or bound_id_funding or bound_horn or bound_grease or bound_food_horn or trade or ground_pickup or bound_charge) and outcome else [])if local else [o for o in getattr(e,'_outcomes',[]) if not any(o is old for old in prior_outcomes)],'information_before':information_before,'information_after':information_after,'public_after':observation_state(a),**scope},sort_keys=True))
            return did
        except Exception as exc:
            # Preemption can happen after item consumption but before the final
            # refresh/receipt. Preserve the public evidence without inferring
            # completion, issuing recovery input, or swallowing the handoff.
            if jf_config.ITEM_ID_PERSISTENT_PLANS:
                self.planning_memory.interrupted(plan,type(exc).__name__)
            interrupted = {'snapshot_id': p['snapshot_id'], 'choice': d['choice'],
                           'plan': plan, 'status': 'interrupted', 'executed': None,
                           'error_type': type(exc).__name__,
                           'native_steps': a.step_count-native_before,
                           'outcomes': [o for o in getattr(e, '_outcomes', [])
                                        if not any(o is old for old in prior_outcomes)]}
            try:
                interrupted['public_after'] = observation_state(a)
            except Exception as observation_error:
                interrupted['public_after'] = None
                interrupted['observation_error_type'] = type(observation_error).__name__
            a.log('ITEM_ID interrupted_receipt '+json.dumps(interrupted, sort_keys=True))
            if ground_pickup:
                # A refresh can be preempted before pickup; never infer acquisition from a choice.
                e._outcomes=(getattr(e,'_outcomes',[])+[dict(action='pickup_ground',
                    status='interrupted',error_type=type(exc).__name__,
                    count_requested=plan['count'],count_observed=None,
                    verified_inventory_result=None,t=int(a.blstats.time))])[-4:]
            a.log('ITEM_ID execution interrupted '+type(exc).__name__)
            record_progress(a, plan, 'interrupted', error_type=type(exc).__name__)
            raise
        finally:
            if jf_config.ITEM_ID_PERSISTENT_PLANS:
                from .item_id_equipment_intent import observe
                observe(a,finish=True)
            a._haiku_item_transaction=previous

def make_client(agent=None):
    if type(jf_config.ITEM_ID_DECISION1_NATIVE_SELECTOR) is not bool:
        raise ValueError('Invalid native Decision 1 selector flag')
    if jf_config.ITEM_ID_DECISION1_NATIVE_SELECTOR and not (jf_config.ITEM_ID_DECISION1_TIERED and jf_config.ITEM_ID_DECISION1_HYBRID and jf_config.ITEM_ID_NATIVE_MENU):
        raise ValueError('Native Decision 1 selector requires tiered hybrid native menus')
    if type(jf_config.ITEM_ID_DECISION1_FOCUSED) is not bool:
        raise ValueError('Invalid focused Decision 1 context flag')
    if jf_config.ITEM_ID_DECISION1_FOCUSED and not (jf_config.ITEM_ID_DECISION1_TIERED and jf_config.ITEM_ID_DECISION1_HYBRID):
        raise ValueError('Focused context requires tiered Decision 1 route')
    if type(jf_config.ITEM_ID_DECISION1_TIERED) is not bool:
        raise ValueError('Invalid Decision 1 tiered flag')
    if jf_config.ITEM_ID_DECISION1_TIERED and not jf_config.ITEM_ID_DECISION1_HYBRID:
        raise ValueError('Tiered selector requires explicit hybrid enablement')
    if type(jf_config.ITEM_ID_DECISION1_HYBRID) is not bool:
        raise ValueError('Invalid Decision 1 hybrid flag')
    if jf_config.ITEM_ID_DECISION1_HYBRID:
        if (jf_config.ITEM_ID_PROVIDER != 'deepseek'
                or jf_config.ITEM_ID_PREPARATION is not True
                or jf_config.ITEM_ID_PERSISTENT_PLANS is not True
                or jf_config.ITEM_ID_NATIVE_INVENTORY is not True
                or (jf_config.ITEM_ID_RECORDED_PREFIX is not None and not jf_config.ITEM_ID_DECISION1_TIERED)):
            raise ValueError('Unsupported Decision 1 hybrid configuration')
        if jf_config.ITEM_ID_DECISION1_TIERED:
            from .decision1_tiered_adapter import Decision1TieredAdapter
            from .decision1_expert_client import CompactInventoryExpert
            from .decision1_transport import Decision1Transport
            from .decision1_context.selected_candidate_v2 import build_request
            from .decision1_context.plan_route_v3 import build_route
            from .decision1_context.action_or_expert_v1 import build_request as build_empty_request
            if jf_config.ITEM_ID_DECISION1_FOCUSED:
                from .decision1_context.focused_state_v1 import build_request as build_empty_request
            if jf_config.GEMINI_NEON_EXPERT:
                from .gemini_neon_expert import GeminiNeonExpert
                expert = GeminiNeonExpert()
            else:
                expert = CompactInventoryExpert(model=jf_config.ITEM_ID_DECISION1_EXPERT_MODEL)
            transport = Decision1Transport(max_service_attempts=3, recover_transient=agent is not None, agent=agent)
            native_selector = None
            if jf_config.ITEM_ID_DECISION1_NATIVE_SELECTOR:
                from .decision1_native_menu import Decision1NativeMenu
                native_selector = Decision1NativeMenu(transport=transport, full_planner=expert)
            client = Decision1TieredAdapter(build_request=build_request, build_route=build_route,
                build_empty_request=build_empty_request,
                context_profile='focused_state_v1' if jf_config.ITEM_ID_DECISION1_FOCUSED else 'action_or_expert_v1',
                transport=transport, native_selector=native_selector, full_planner=expert)
            if jf_config.ITEM_ID_RECORDED_PREFIX is not None:
                from .decision1_diagnostic_prefix import Decision1DiagnosticPrefix
                client = Decision1DiagnosticPrefix(client, jf_config.ITEM_ID_RECORDED_PREFIX)
                if (client.opportunity is not None and client.opportunity['boundary']=='native_identify_menu'
                        and native_selector is None):
                    raise ValueError('Diagnostic native prefix requires opt-in native selector')
            return client
        from .decision1_hybrid_adapter import Decision1HybridAdapter
        from .decision1_reconciliation_planner import Decision1ReconciliationPlanner
        from .decision1_transport import Decision1Transport
        from .decision1_context.selected_candidate_v2 import build_request
        from .decision1_context.plan_route_v3 import build_route
        return Decision1HybridAdapter(build_request=build_request, build_route=build_route,
            transport=Decision1Transport(max_service_attempts=3, recover_transient=agent is not None, agent=agent), full_planner=Decision1ReconciliationPlanner())
    if jf_config.ITEM_ID_PROVIDER == 'anthropic':
        from .anthropic_item_id import AnthropicItemIDClient
        return AnthropicItemIDClient()
    if jf_config.ITEM_ID_PROVIDER == 'deepseek':
        from .deepseek_item_id import DeepSeekItemIDClient
        client=DeepSeekItemIDClient()
        if jf_config.ITEM_ID_RECORDED_PREFIX is not None:
            from .item_id_replay import RecordedPrefixClient
            client=RecordedPrefixClient(client,jf_config.ITEM_ID_RECORDED_PREFIX)
        return client
    if jf_config.ITEM_ID_PROVIDER != 'gemini':
        raise ValueError('Unknown item-ID provider')
    from .gemini_item_id import GeminiItemIDClient
    return GeminiItemIDClient()
