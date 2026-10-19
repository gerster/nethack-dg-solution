"""Explicit local model→public menu→existing native executor; never a model API.

Opt-in consumer only, not wired into the global controller. Learned preferences
remain subordinate to current legality, calm state and item-reference binding.
"""
import hashlib,json
from pathlib import Path
from .haiku_items import HaikuItems
from . import deepseek_strategy
from .local_ranker import rank_supported
from .item.consultation import observation_state
from .item.hunger import meal_refusal,knowledge

class LocalItemExecutor(HaikuItems):
    def ask(self):
        raise RuntimeError('Local item executor forbids model API calls')

    def _calls_available(self):
        return False

    def _refuse(self,act,item,freeing_accessories=()):
        if act=='eat':
            if not self._calm() or any(self.agent.last_observation['misc']):return 'local meal requires calm normal input'
            return meal_refusal(self.agent,item)
        return super()._refuse(act,item,freeing_accessories)

    def _candidate_actions(self):
        # Existing public item proposals; no strategy/travel/prayer expansion.
        allowed={'wear','take_off','wield','put_on','remove','eat'}
        actions=[p for p in super()._candidate_actions() if p['action'] in allowed]
        for item in self.agent.inventory.items:
            if self._refuse('eat',item) is None:
                p=dict(action='eat',letter=self.agent.inventory.items.get_letter(item))
                if p not in actions:actions.append(p)
        return actions

    def _strategic_context(self):
        return dict(super()._strategic_context(),hunger_planning=knowledge(self.agent))

class LocalItemPolicy:
    def __init__(self,agent,model_path):
        self.agent=agent;raw=Path(model_path).read_bytes();self.model=json.loads(raw)
        self.sha256=hashlib.sha256(raw).hexdigest();self.executor=LocalItemExecutor(agent)
        if self.model.get('support',{}).get('domain')!='calm_item_preference':raise ValueError('wrong local decision domain')

    def propose(self):
        e=self.executor
        if not e._calm():return None
        candidates=e._candidate_actions();p=deepseek_strategy.build_packet(self.agent,e,candidates)
        if not p.get('available'):return None
        from .deepseek_compact import request
        p=json.loads(request(p)[0])
        from .local_food_facts import target_food_facts
        p.setdefault('controller',{}).setdefault('public_context',{})['food_target_observations']=target_food_facts(self.agent,p.get('targets',{}))
        p['legal_actions']={k:a for k,a in p['legal_actions'].items() if a.get('action') in ('continue_bot','item')}
        selected=rank_supported(p,p['snapshot_id'],self.model,decision_domain='calm_item_preference')
        return dict(packet=p,selected=selected,model_sha256=self.sha256)

    def execute(self,proposal):
        if not proposal or proposal.get('model_sha256')!=self.sha256:return 0
        p=proposal['packet'];key=proposal.get('selected');e=self.executor
        if deepseek_strategy.current_snapshot_id(self.agent,e)!=p['snapshot_id']:return 0
        fresh=self.propose()
        if fresh!=proposal:return 0  # Reject changed menus/facts as well as stale native state.
        if rank_supported(p,p['snapshot_id'],self.model,decision_domain='calm_item_preference')!=key:return 0
        action=p['legal_actions'].get(key)
        if not action or action.get('action')!='item':return 0
        plan=dict(action['item_action']);item=e._peek(plan.get('letter',''))
        if item is None or e._refuse(plan['action'],item) is not None or not e._bind_plan_references(plan):return 0
        # Existing provider-specific executor boundary still requires exact current
        # public state. No ask/client/consultation loop is called.
        e._deepseek_bound_state=observation_state(self.agent)
        result=e.execute([plan])
        self.agent.log('LOCAL item receipt '+json.dumps(dict(model_sha256=self.sha256,snapshot_id=p['snapshot_id'],selected=key,action=action,executor_result=result,calls=e.calls),sort_keys=True))
        assert e.calls==0
        return result
