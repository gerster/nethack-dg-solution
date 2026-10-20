"""Local episodic policy-gradient actor; public features and guarded item actions."""
import hashlib,json,math
import numpy as np
from .local_item_policy import LocalPrizeCriticPolicy,LocalItemExecutor
from .learned_critic.strategy_features import vectorize
from .learned_critic.strategy_action_features_v3 import action_vector

DIM=512
VERBS={'eat','wear','take_off','wield','put_on','remove','read','quaff'}
def encode(packet,action):
    obs={k:packet.get(k) for k in ('hero','level','inventory','readiness','map','monsters','last_message','targets','summary')}
    obs['controller_public_context']=(packet.get('controller') or {}).get('public_context') or {}
    inputs={'observation':obs,'offered_actions':packet['legal_actions']}
    state=vectorize(inputs);av=action_vector(inputs,action)
    # Shared state bias cancels under softmax; interactions carry conditional preferences.
    values={'action/'+k:v for k,v in av.items()}
    x=np.zeros(DIM,dtype=np.float64)
    for name,value in values.items():
        digest=hashlib.sha256(name.encode()).digest();index=int.from_bytes(digest[:4],'little')%DIM
        x[index]+=(1 if digest[4]&1 else -1)*math.copysign(math.log1p(abs(value)),value)
    norm=np.linalg.norm(x)
    return x/max(1.,norm)

class LocalRLPolicy(LocalPrizeCriticPolicy):
    def __init__(self,agent,model_path):
        from pathlib import Path
        self.agent=agent;raw=Path(model_path).read_bytes();self.model=json.loads(raw);self.sha256=hashlib.sha256(raw).hexdigest();self.executor=LocalItemExecutor(agent)
        if self.model.get('kind')!='local_reinforce_v1':raise ValueError('Wrong RL schema')
        self.weights=np.asarray(self.model['weights'],float)
        if self.weights.shape!=(DIM,) or not np.isfinite(self.weights).all():raise ValueError('Invalid RL weights')
        self._cached=None;self._last_turn=-1000

    def select(self,p):
        menu=p['legal_actions'];keys=[k for k,a in menu.items() if a['action']=='continue_bot' or (a['action']=='item' and a['item_action']['action'] in VERBS)]
        xs=np.array([encode(p,menu[k]) for k in keys]);logits=xs@self.weights
        for i,k in enumerate(keys):
            if menu[k]['action']=='continue_bot':logits[i]+=self.model['continue_prior_logit']+math.log(max(1,len(keys)-1))
        logits-=logits.max();probs=np.exp(logits);probs/=probs.sum()
        if self.model['sample']:
            digest=hashlib.sha256((str(self.model['rollout_seed'])+p['snapshot_id']).encode()).digest()
            rng=np.random.default_rng(int.from_bytes(digest[:8],'little'));index=int(rng.choice(len(keys),p=probs))
        else:index=int(np.argmax(probs))
        override=getattr(self.agent,'_local_policy_fork_override',None)
        if override and override['snapshot_id']==p['snapshot_id']:
            index=keys.index(override['selected'])
        self._decision={'keys':keys,'features':xs.tolist(),'probabilities':probs.tolist(),'selected_index':index,'snapshot_id':p['snapshot_id'],'turn':p['hero']['time'],'model_sha256':self.sha256}
        return keys[index]

    def propose(self):
        now=int(self.agent.blstats.time)
        # Repeated execution validation must reproduce the same bound proposal.
        from . import deepseek_strategy
        snapshot=deepseek_strategy.current_snapshot_id(self.agent,self.executor)
        if self._cached and self._cached['packet']['snapshot_id']==snapshot:return self._cached
        if now-self._last_turn<100:return None
        p=super().propose()
        if p:
            hook=getattr(self.agent,'_local_policy_fork_observer',None)
            if hook is not None:
                override=hook(p,self.executor)
                if override is not None:
                    p['selected']=override
                    self._decision=dict(self._decision,selected_index=self._decision['keys'].index(override),fork_override=True)
            self._last_turn=now;self._cached=p
            self.agent.log('LOCAL item RL decision '+json.dumps(self._decision,sort_keys=True))
        return p
