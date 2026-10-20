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

    def select(self,p):
        return rank_supported(p,p['snapshot_id'],self.model,decision_domain='calm_item_preference')

    def execute(self,proposal):
        if not proposal or proposal.get('model_sha256')!=self.sha256:return 0
        p=proposal['packet'];key=proposal.get('selected');e=self.executor
        if deepseek_strategy.current_snapshot_id(self.agent,e)!=p['snapshot_id']:return 0
        fresh=self.propose()
        if fresh!=proposal:return 0  # Reject changed menus/facts as well as stale native state.
        if self.select(p)!=key:return 0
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


class LocalPrizeCriticPolicy(LocalItemPolicy):
    """Experimental fixed-controller critic; legal meals only, fallback otherwise."""
    def __init__(self,agent,model_path):
        from .learned_critic.numpy_prize_critic import NumpyPrizeCritic
        self.agent=agent;raw=Path(model_path).read_bytes();self.model=json.loads(raw)
        self.sha256=hashlib.sha256(raw).hexdigest();self.executor=LocalItemExecutor(agent)
        support=self.model.get('support',{})
        if support.get('domain')!='calm_item_prize_critic':raise ValueError('Wrong critic domain')
        self.support=support['allowed_action_identities']
        if set(self.support)!={'continue_bot','item/eat'}:raise ValueError('Unmeasured critic action support')
        self.critic=NumpyPrizeCritic(self.model)

    def select(self,p):
        from .learned_critic.strategy_features import vectorize
        from .learned_critic.strategy_action_features_v3 import action_vector
        from .learned_critic.supported_candidate_selection import select
        obs={k:p.get(k) for k in ('hero','level','inventory','readiness','map','monsters','last_message','targets','summary')}
        obs['controller_public_context']=(p.get('controller') or {}).get('public_context') or {}
        inputs={'observation':obs,'offered_actions':p['legal_actions']}
        state=vectorize(inputs);keys=list(p['legal_actions']);features=[]
        for key in keys:
            action=action_vector(inputs,p['legal_actions'][key])
            features.append({**{'state/'+k:v for k,v in state.items()},**{'action/'+k:v for k,v in action.items()}})
        scores=dict(zip(keys,map(float,self.critic.predict(features))))
        return select(p['legal_actions'],scores,self.support)['selected']

    def propose(self):
        e=self.executor
        if not e._calm():return None
        candidates=HaikuItems._candidate_actions(e)
        for action in e._candidate_actions():
            if action not in candidates:candidates.append(action)
        raw=deepseek_strategy.build_packet(self.agent,e,candidates)
        if not raw.get('available'):return None
        from .deepseek_compact import request
        p=json.loads(request(raw)[0])
        p['legal_actions']={k:a for k,a in p['legal_actions'].items() if a.get('action') in ('continue_bot','item')}
        return dict(packet=p,selected=self.select(p),model_sha256=self.sha256)


def load_local_item_policy(agent,model_path):
    kind=json.loads(Path(model_path).read_text()).get('kind')
    if kind=='local_reinforce_v1':
        from .local_rl_policy import LocalRLPolicy
        return LocalRLPolicy(agent,model_path)
    cls=LocalPrizeCriticPolicy if kind=='public_prize_critic_mlp_v1' else LocalItemPolicy
    return cls(agent,model_path)
