"""Optional weighted best-first ordering over the existing complete push graph.

Movement, pruning, duplicate handling and replay are inherited unchanged.
First-discovery handling is retained for the controlled ordering experiment;
this is not an optimality or bounded-suboptimality guarantee.
"""
from dataclasses import asdict
import heapq,itertools,math
from .model import parse,InputError,indices
from .search import Engine,Limits,Halt,INF
from . import checker


class WeightedEngine(Engine):
    def __init__(self,b,limits,cancel=None,heuristic_weight=3.0):
        super().__init__(b,limits,cancel)
        self.heuristic_weight=heuristic_weight

    def run_graph(self,state,phase=False):
        """Complete push graph unless phase=True; failures in phase are unknown."""
        p,boxes,goals=state
        reach,_=self.reach(*state);canon=(boxes,goals,(reach&-reach).bit_length()-1)
        root_h=self.matching(boxes,goals)
        if root_h>=INF:return None,'matching'
        nodes=[(state,-1,None,0)];seen={canon:0};heap=[(root_h,0,0)]
        serial=itertools.count(1);self.states+=1
        if self.states>self.limits.states:raise Halt('search_limit','state budget')
        phase_start=self.expansions
        candidates=[]
        phase_dist=self.delivery_distance(goals)
        while heap:
            self.check()
            if phase and self.expansions-phase_start>=5000:return (candidates or None),'phase expansion cutoff'
            _,_,node_id=heapq.heappop(heap);s,parent,push,depth=nodes[node_id]
            if not s[2] or (phase and s[2].bit_count()<goals.bit_count()):
                moves=[]
                while nodes[node_id][1]!=-1:
                    item=nodes[node_id];moves.append(item[2]);node_id=item[1]
                answer=(s,list(reversed(moves)))
                if not phase:return answer,'found'
                candidates.append(answer)
                if len(candidates)>=4:return candidates,'found candidates'
                continue
            if self.expansions>=self.limits.expansions:raise Halt('search_limit','expansion budget')
            self.expansions+=1
            r,_=self.reach(*s)
            for ns,move in self.successors(*s,r):
                self.generated+=1
                nr,_=self.reach(*ns);key=(ns[1],ns[2],(nr&-nr).bit_length()-1)
                if key in seen:continue
                h=self.matching(ns[1],ns[2])
                if h>=INF:self.pruned+=1;continue
                if self.states>=self.limits.states:raise Halt('search_limit','state budget')
                self.states+=1;nid=len(nodes);seen[key]=nid;nodes.append((ns, node_id,move,depth+1))
                # In phase mode prioritize remaining transport cost; in full
                # mode weighted graph search keeps every non-pruned state.
                distances=phase_dist if phase else self.delivery_distance(ns[2])
                delivery=min((distances[x] for x in indices(ns[1])),default=INF) if ns[2] else 0
                if phase and ns[2]!=goals:delivery=0
                score=(3*delivery+depth+1+0.001*h) if phase else (depth+1+self.heuristic_weight*h)
                heapq.heappush(heap,(score,next(serial),nid))
                if self.generated%64==0:self.check()
        return (candidates or None),'phase exhausted' if phase else 'exhaustion'

    def metrics(self):
        return dict(super().metrics(),heuristic_weight=self.heuristic_weight)


def solve_weighted(observation,limits=None,cancel=None,heuristic_weight=3.0):
    """Current-state weighted best-first search, with independent replay."""
    limits=limits or Limits()
    try:
        limits.validate()
        if type(heuristic_weight) not in (float,int) or not math.isfinite(heuristic_weight) or heuristic_weight<=0:
            raise ValueError('heuristic_weight must be positive and finite')
        b=parse(observation)
    except InputError as e:return {'status':e.status,'reason':str(e),'commands':''}
    except (TypeError,KeyError,ValueError) as e:return {'status':'invalid_state','reason':str(e),'commands':''}
    engine=None;origin=(b.player,b.boxes,b.goals)
    try:
        engine=WeightedEngine(b,limits,cancel,float(heuristic_weight))
        commands='';proof=None;verified=None
        if b.boxes.bit_count()<b.goals.bit_count():
            status='proven_deadlock';reason='each remaining trap consumes a distinct boulder'
            proof={'kind':'boulder_shortage','boulders':b.boxes.bit_count(),'traps':b.goals.bit_count()}
        elif engine.matching(b.boxes,b.goals)>=INF:
            status='proven_deadlock';reason='insufficient distinct statically usable boulders'
            proof={'kind':'relaxed_matching_with_freeze','frozen_boulders':[b.xy(i) for i in indices(engine.frozen(b.boxes))],'explanation':'no injective assignment after excluding proven immobile boxes'}
        else:
            found,reason=engine.run_graph(origin)
            if found is None:
                status='proven_deadlock';proof={'kind':'push_graph_exhaustion','stored_states':engine.states,'matching_pruned':engine.pruned,'profile':'ordinary_grounded_v1'}
            else:
                _,moves=found;commands=engine.commands(origin,moves)
                verified=checker.replay(observation,commands,require_complete=True,check=engine.check)
                engine.check();status='solved'
        result={'status':status,'reason':reason,'commands':commands,'algorithm':'weighted_matching_best_first','accelerator_used':False,
                'heuristic_weight':float(heuristic_weight),'limits':asdict(limits),'metrics':engine.metrics()}
        if proof:result['proof']=proof
        if verified:result['validation']={k:v for k,v in verified.items() if k!='final'}
        return result
    except Halt as e:
        return {'status':e.status,'reason':e.reason,'commands':'','algorithm':'weighted_matching_best_first',
                'heuristic_weight':float(heuristic_weight),'limits':asdict(limits),'metrics':engine.metrics() if engine else {}}
    except KeyboardInterrupt:return {'status':'cancelled','reason':'keyboard interrupt','commands':'','metrics':engine.metrics() if engine else {}}
    except MemoryError:return {'status':'search_limit','reason':'allocation failed','commands':'','metrics':engine.metrics() if engine else {}}
    except (checker.IllegalCommand,RuntimeError) as e:
        return {'status':'unknown','reason':'internal witness verification failed: '+str(e),'commands':'','metrics':engine.metrics() if engine else {}}
