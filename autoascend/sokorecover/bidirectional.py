"""Experimental two-frontier recovery with exact reverse push transitions.

Terminal spare positions are candidates, never assumptions about the input.
Only the complete forward frontier can certify exhaustion. Backward exhaustion
or omitted terminal candidates carry no impossibility claim.
"""
from collections import deque
from dataclasses import asdict
import heapq,itertools,math
from .model import parse,InputError,indices
from .search import Engine,Limits,Halt,INF
from . import checker


def assignment(costs):
    """Minimum square assignment, including zero-distance spare assignments."""
    n=len(costs)
    if not n:return 0
    u=[0]*(n+1);v=[0]*(n+1);p=[0]*(n+1);way=[0]*(n+1)
    for i in range(1,n+1):
        p[0]=i;j0=0;minv=[INF*100]*(n+1);used=[False]*(n+1)
        while True:
            used[j0]=True;i0=p[j0];delta=INF*100;j1=0
            for j in range(1,n+1):
                if used[j]:continue
                cur=costs[i0-1][j-1]-u[i0]-v[j]
                if cur<minv[j]:minv[j]=cur;way[j]=j0
                if minv[j]<delta:delta=minv[j];j1=j
            for j in range(n+1):
                if used[j]:u[p[j]]+=delta;v[j]-=delta
                else:minv[j]-=delta
            j0=j1
            if p[j0]==0:break
        while True:
            j1=way[j0];p[j0]=p[j1];j0=j1
            if not j0:break
    return sum(costs[p[j]-1][j-1] for j in range(1,n+1) if p[j])


class BidirectionalEngine(Engine):
    def __init__(self,b,limits,cancel=None,terminal_masks=10000,matching_cache_states=2000000):
        super().__init__(b,limits,cancel)
        self.terminal_limit=terminal_masks
        self.forward_expansions=0;self.backward_expansions=0
        self.terminal_masks_seeded=0;self.terminal_regions_seeded=0
        self.backward_pruned=0;self.reverse_cache={};self.reverse_distance={}
        self.cache_limit=min(matching_cache_states,limits.states);self.forward_only=False
        self.seed_space=0;self.seed_complete=False;self.meeting=None
        self.initial_boxes=list(indices(b.boxes))

    def matching(self,boxes,goals):
        # Additional memory stores repeated relaxed-matching evaluations.
        answer=super().matching(boxes,goals)
        if len(self.cache)<self.cache_limit:self.cache[(boxes,goals)]=answer
        return answer

    def canonical(self,s,reachable=None):
        if reachable is None:reachable,_=self.reach(*s)
        return s[1],s[2],(reachable&-reachable).bit_length()-1

    def predecessors(self,s,reachable=None):
        """All exact predecessors of a push-region state under fixed rules.

        The reverse of consumption restores a trap from the INPUT universe
        and a boulder on its prior square; it does not pull a surviving box.
        Returned moves always describe the FORWARD predecessor -> s push.
        """
        p,boxes,goals=s;b=self.b
        if reachable is None:reachable,_=self.reach(*s)
        filled=b.goals & ~goals
        for source in indices(reachable):
            x,y=source%b.width,source//b.width
            for target,key,dx,dy in b.orth[source]:
                sx,sy=x-dx,y-dy
                if not (0<=sx<b.width and 0<=sy<b.height):continue
                support=sy*b.width+sx;support_bit=b.bits[support]
                if not b.floor&support_bit or (boxes|goals)&support_bit:continue
                if boxes&b.bits[target]:
                    nb=(boxes^b.bits[target])|b.bits[source]
                    yield (support,nb,goals),(support,key)
                elif filled&b.bits[target]:
                    yield (support,boxes|b.bits[source],goals|b.bits[target]),(support,key)

    def target_distance(self,target):
        if target in self.reverse_distance:return self.reverse_distance[target]
        b=self.b;dist=[INF]*(b.width*b.height);dist[target]=0;q=deque([target])
        while q:
            t=q.popleft();x,y=t%b.width,t//b.width
            for dx,dy in ((-1,0),(1,0),(0,-1),(0,1)):
                bx,by=x-dx,y-dy;sx,sy=bx-dx,by-dy
                if not (0<=bx<b.width and 0<=by<b.height and 0<=sx<b.width and 0<=sy<b.height):continue
                box=by*b.width+bx;support=sy*b.width+sx
                if not (b.floor&b.bits[box] and b.floor&b.bits[support]):continue
                if dist[box]>dist[t]+1:dist[box]=dist[t]+1;q.append(box)
        self.reverse_distance[target]=dist
        return dist

    def reverse_matching(self,boxes,goals):
        key=boxes,goals
        if key in self.reverse_cache:return self.reverse_cache[key]
        # A forward prefix assigns every input box to either a surviving box
        # here, or to a trap already consumed here. Keep duplicate targets:
        # a later spare may occupy the square of a previously filled trap.
        targets=list(indices(boxes))+list(indices(self.b.goals & ~goals))
        if len(targets)!=len(self.initial_boxes):return INF
        costs=[[self.target_distance(t)[i] for i in self.initial_boxes] for t in targets]
        answer=assignment(costs)
        if len(self.reverse_cache)<self.cache_limit:self.reverse_cache[key]=answer
        return answer

    def terminal_layouts(self):
        b=self.b;component,_=self.reach(b.player,0,0)
        # Boxes outside the static player component and proven frozen boxes
        # cannot move and must survive at these exact cells.
        fixed=(b.boxes & ~component)|self.frozen(b.boxes)
        free_spares=b.boxes.bit_count()-b.goals.bit_count()-fixed.bit_count()
        slots=component & ~fixed
        if free_spares<0:return
        self.seed_space=math.comb(slots.bit_count(),free_spares)
        initial=list(indices(b.boxes & slots));corners=[]
        for i in indices(slots):
            x,y=i%b.width,i//b.width
            if not any(0<=x-dx<b.width and 0<=y-dy<b.height and b.floor&b.bits[(y-dy)*b.width+x-dx] for _,_,dx,dy in b.orth[i]):corners.append(i)
        # Generic ordering: unchanged spare positions, then immobile terrain
        # destinations, then all floor cells. No witness or board name used.
        pools=(initial,sorted(set(initial+corners)),list(indices(slots)))
        seen=set()
        for pool in pools:
            for cells in itertools.combinations(pool,free_spares):
                self.check();mask=fixed
                for i in cells:mask|=b.bits[i]
                if mask in seen:continue
                seen.add(mask)
                if len(seen)>self.terminal_limit:
                    self.seed_complete=False;return
                yield mask
        self.seed_complete=True

    def store(self,nodes,seen,heap,state,parent,move,depth,score,key=None):
        if self.states>=self.limits.states:raise Halt('search_limit','state budget')
        nid=len(nodes);seen[key or self.canonical(state)]=nid
        nodes.append((state,parent,move,depth));self.states+=1
        heapq.heappush(heap,(score,nid))
        return nid

    def join(self,forward,fi,backward,bi):
        moves=[]
        while forward[fi][1]!=-1:
            _,parent,move,_=forward[fi];moves.append(move);fi=parent
        moves.reverse()
        while backward and backward[bi][1]!=-1:
            _,parent,move,_=backward[bi];moves.append(move);bi=parent
        return moves

    def run_bidirectional(self,origin):
        forward=[];fseen={};fheap=[];backward=[];bseen={};bheap=[]
        self.store(forward,fseen,fheap,origin,-1,None,0,self.matching(origin[1],origin[2]))
        # Every player region is represented for each candidate box layout.
        # The seed budget concerns layouts, not arbitrary player cells.
        component,_=self.reach(self.b.player,0,0)
        for boxes in self.terminal_layouts():
            self.terminal_masks_seeded+=1
            h=self.reverse_matching(boxes,0)
            if h>=INF:self.backward_pruned+=1;continue
            todo=component & ~boxes
            while todo:
                self.check();p=(todo&-todo).bit_length()-1;s=(p,boxes,0)
                r,_=self.reach(*s);todo &= ~r
                self.store(backward,bseen,bheap,s,-1,None,0,3*h)
                self.terminal_regions_seeded+=1
        # Equal batches let both frontiers progress. Backward exhaustion does
        # not certify the origin: terminal seeds may have been restricted.
        turn=0
        while fheap:
            self.check();reverse=bool(bheap) and bool(turn%2);turn+=1
            nodes,seen,heap,other=(backward,bseen,bheap,fseen) if reverse else (forward,fseen,fheap,bseen)
            for _ in range(32):
                if not heap:break
                self.check();_,nid=heapq.heappop(heap);s,parent,move,depth=nodes[nid]
                key=self.canonical(s)
                if key in other:
                    fi,bi=(other[key],nid) if reverse else (nid,other[key])
                    self.meeting={'forward_pushes':forward[fi][3],'backward_pushes':backward[bi][3],'remaining_traps':s[2].bit_count()}
                    return self.join(forward,fi,backward,bi),'frontiers met'
                if not reverse and not s[2]:
                    return self.join(forward,nid,[],0),'forward frontier completed'
                if self.expansions>=self.limits.expansions:raise Halt('search_limit','expansion budget')
                self.expansions+=1
                if reverse:self.backward_expansions+=1
                else:self.forward_expansions+=1
                r,_=self.reach(*s)
                generator=self.predecessors(s,r) if reverse else self.successors(*s,r)
                for ns,push in generator:
                    self.generated+=1;k=self.canonical(ns)
                    if k in seen:continue
                    h=self.reverse_matching(ns[1],ns[2]) if reverse else self.matching(ns[1],ns[2])
                    if h>=INF:
                        if reverse:self.backward_pruned+=1
                        else:self.pruned+=1
                        continue
                    if reverse:score=depth+1+3*h
                    else:
                        distances=self.delivery_distance(ns[2])
                        delivery=min((distances[x] for x in indices(ns[1])),default=INF) if ns[2] else 0
                        score=10000000*ns[2].bit_count()+3*delivery+depth+1+0.001*h
                    new_id=self.store(nodes,seen,heap,ns,nid,push,depth+1,score,k)
                    if k in other:
                        fi,bi=(other[k],new_id) if reverse else (new_id,other[k])
                        self.meeting={'forward_pushes':forward[fi][3],'backward_pushes':backward[bi][3],'remaining_traps':ns[2].bit_count()}
                        return self.join(forward,fi,backward,bi),'frontiers met'
                    if self.generated%64==0:self.check()
        return None,'complete forward frontier exhausted'

    def metrics(self):
        return dict(super().metrics(),forward_expansions=self.expansions if self.forward_only else self.forward_expansions,backward_expansions=self.backward_expansions,
                    matching_cache_capacity=self.cache_limit,
                    backward_matching_pruned=self.backward_pruned,terminal_masks_seeded=self.terminal_masks_seeded,
                    terminal_regions_seeded=self.terminal_regions_seeded,terminal_layout_space=self.seed_space,
                    terminal_layouts_complete=self.seed_complete,forward_matching_cache=len(self.cache),
                    backward_matching_cache=len(self.reverse_cache),meeting=self.meeting)


def _solve(observation,limits=None,cancel=None,terminal_masks=10000,forward_only=False,matching_cache_states=2000000):
    """Optional experimental solver; accepted witnesses use independent replay."""
    limits=limits or Limits()
    algorithm="forward_large_cache" if forward_only else "bidirectional_experimental"
    try:
        limits.validate()
        if type(terminal_masks)!=int or terminal_masks<1:raise ValueError('terminal_masks must be a positive integer')
        if type(matching_cache_states)!=int or matching_cache_states<1:raise ValueError('matching_cache_states must be a positive integer')
        b=parse(observation)
    except InputError as e:return {'status':e.status,'reason':str(e),'commands':''}
    except (TypeError,KeyError,ValueError) as e:return {'status':'invalid_state','reason':str(e),'commands':''}
    engine=None;origin=(b.player,b.boxes,b.goals)
    try:
        engine=BidirectionalEngine(b,limits,cancel,terminal_masks,matching_cache_states)
        engine.forward_only=forward_only
        proof=None;commands='';verified=None
        if not b.goals:
            status='solved';reason='already complete';verified=checker.replay(observation,'',check=engine.check)
        elif b.boxes.bit_count()<b.goals.bit_count():
            status='proven_deadlock';reason='each remaining trap consumes a distinct boulder'
            proof={'kind':'boulder_shortage','boulders':b.boxes.bit_count(),'traps':b.goals.bit_count()}
        elif engine.matching(b.boxes,b.goals)>=INF:
            status='proven_deadlock';reason='insufficient distinct statically usable boulders'
            proof={'kind':'relaxed_matching_with_freeze','frozen_boulders':[b.xy(i) for i in indices(engine.frozen(b.boxes))],'explanation':'no injective assignment after excluding proven immobile boxes'}
        else:
            if forward_only:
                found,reason=engine.run_graph(origin)
                moves=found[1] if found is not None else None
            else:moves,reason=engine.run_bidirectional(origin)
            if moves is None:
                status='proven_deadlock';proof={'kind':'push_graph_exhaustion','stored_states':engine.states,'matching_pruned':engine.pruned,'profile':'ordinary_grounded_v1'}
            else:
                commands=engine.commands(origin,moves)
                verified=checker.replay(observation,commands,require_complete=True,check=engine.check)
                engine.check();status='solved'
        result={'status':status,'reason':reason,'commands':commands,'algorithm':algorithm,'accelerator_used':False,
                'limits':asdict(limits),'terminal_mask_limit':terminal_masks,'metrics':engine.metrics()}
        if proof:result['proof']=proof
        if verified:result['validation']={k:v for k,v in verified.items() if k!='final'}
        return result
    except Halt as e:
        return {'status':e.status,'reason':e.reason,'commands':'','algorithm':algorithm,'limits':asdict(limits),'metrics':engine.metrics() if engine else {}}
    except KeyboardInterrupt:return {'status':'cancelled','reason':'keyboard interrupt','commands':'','metrics':engine.metrics() if engine else {}}
    except MemoryError:return {'status':'search_limit','reason':'allocation failed','commands':'','metrics':engine.metrics() if engine else {}}
    except (checker.IllegalCommand,RuntimeError) as e:
        return {'status':'unknown','reason':'internal witness verification failed: '+str(e),'commands':'','metrics':engine.metrics() if engine else {}}


def solve_bidirectional(observation,limits=None,cancel=None,terminal_masks=10000):
    """Exact two-frontier search, accepted only after independent replay."""
    return _solve(observation,limits,cancel,terminal_masks)


def solve_cached(observation,limits=None,cancel=None,matching_cache_states=20000000):
    """Original forward graph and ordering with a larger matching cache.

    No terminal seeds or reverse search. The cache affects retained work only.
    """
    return _solve(observation,limits,cancel,forward_only=True,matching_cache_states=matching_cache_states)
