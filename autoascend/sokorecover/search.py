"""Current-state consuming-goal push search. Standard library only."""
from collections import deque
from dataclasses import dataclass,asdict
import heapq,itertools,time,resource,sys,math
from .model import parse,InputError,indices
from . import checker

INF=1000000000
@dataclass(frozen=True)
class Limits:
    seconds:float=10.0
    states:int=100000
    expansions:int=50000
    memory_mb:float=512.0
    def validate(self):
        if not math.isfinite(self.seconds) or self.seconds<=0 or type(self.states)!=int or self.states<1 or type(self.expansions)!=int or self.expansions<1 or not math.isfinite(self.memory_mb) or self.memory_mb<=0:
            raise ValueError('limits must be positive finite numbers; counts must be positive integers')

class Halt(Exception):
    def __init__(self,status,reason):self.status=status;self.reason=reason

def rss_mb():
    n=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return n/(1024*1024 if sys.platform=='darwin' else 1024)

class Engine:
    def __init__(self,b,limits,cancel=None):
        self.b=b;self.limits=limits;self.cancel=cancel;self.start=time.monotonic()
        self.expansions=0;self.generated=0;self.states=0;self.pruned=0;self.phase_attempts=0
        self.distance={};self.cache={};self.delivery_cache={}
        for goal in indices(b.goals):
            dist=[INF]*(b.width*b.height);dist[goal]=0;q=deque([goal])
            while q:
                target=q.popleft();tx,ty=target%b.width,target//b.width
                for dx,dy in ((-1,0),(1,0),(0,-1),(0,1)):
                    x,y=tx-dx,ty-dy;sx,sy=x-dx,y-dy
                    if not (0<=x<b.width and 0<=y<b.height and 0<=sx<b.width and 0<=sy<b.height):continue
                    box=y*b.width+x;support=sy*b.width+sx
                    if not (b.floor&b.bits[box] and b.floor&b.bits[support]):continue
                    if dist[box]>dist[target]+1:dist[box]=dist[target]+1;q.append(box)
            self.distance[goal]=dist
            self.check()
    def check(self):
        if self.cancel and self.cancel():raise Halt('cancelled','cancellation requested')
        if time.monotonic()-self.start>=self.limits.seconds:raise Halt('search_limit','time budget')
        if rss_mb()>self.limits.memory_mb:raise Halt('search_limit','process peak RSS budget')
    def reach(self,p,boxes,goals,paths=False):
        b=self.b;forbidden=boxes|goals;bad=b.rock|boxes
        seen=b.bits[p];queue=[p];parent={p:None} if paths else None
        for i in queue:
            for q,key,sides in b.edges[i]:
                bit=b.bits[q]
                if seen&bit or forbidden&bit or (sides and bad&sides==sides):continue
                seen|=bit;queue.append(q)
                if paths:parent[q]=(i,key)
        return seen,parent
    def frozen(self,boxes):
        # Greatest fixed point. In the surviving set every box has an
        # immovable neighbor on BOTH axes. No member can be the first moved:
        # either destination or support is blocked in each direction.
        b=self.b;candidate=boxes
        while True:
            next_set=candidate
            for i in indices(candidate):
                x,y=i%b.width,i//b.width
                def blocked(nx,ny):
                    if not (0<=nx<b.width and 0<=ny<b.height):return True
                    bit=b.bits[ny*b.width+nx]
                    return not b.floor&bit or bool(candidate&bit)
                if not ((blocked(x-1,y) or blocked(x+1,y)) and (blocked(x,y-1) or blocked(x,y+1))):next_set^=b.bits[i]
            if next_set==candidate:return candidate
            candidate=next_set
    def matching(self,boxes,goals):
        """Rectangular Hungarian: rows=goals; columns=boxes; spares unassigned."""
        key=(boxes,goals)
        if key in self.cache:return self.cache[key]
        bs=list(indices(boxes & ~self.frozen(boxes)));gs=list(indices(goals));n=len(gs);m=len(bs)
        if n>m:return INF
        if not n:return 0
        costs=[[self.distance[g][x] for x in bs] for g in gs]
        u=[0]*(n+1);v=[0]*(m+1);p=[0]*(m+1);way=[0]*(m+1)
        for i in range(1,n+1):
            self.check()
            p[0]=i;j0=0;minv=[INF*100]*(m+1);used=[False]*(m+1)
            while True:
                self.check()
                used[j0]=True;i0=p[j0];delta=INF*100;j1=0
                for j in range(1,m+1):
                    if used[j]:continue
                    cur=costs[i0-1][j-1]-u[i0]-v[j]
                    if cur<minv[j]:minv[j]=cur;way[j]=j0
                    if minv[j]<delta:delta=minv[j];j1=j
                for j in range(m+1):
                    if used[j]:u[p[j]]+=delta;v[j]-=delta
                    else:minv[j]-=delta
                j0=j1
                if p[j0]==0:break
            while True:
                j1=way[j0];p[j0]=p[j1];j0=j1
                if not j0:break
        result=sum(costs[p[j]-1][j-1] for j in range(1,m+1) if p[j])
        # This cache is explicitly bounded and discarded between phases.
        if len(self.cache)<min(20000,self.limits.states):self.cache[key]=result
        return result
    def successors(self,p,boxes,goals,reachable=None):
        b=self.b
        if reachable is None:reachable,_=self.reach(p,boxes,goals)
        for box in indices(boxes):
            x,y=box%b.width,box//b.width
            for target,key,dx,dy in b.orth[box]:
                sx,sy=x-dx,y-dy
                if not (0<=sx<b.width and 0<=sy<b.height):continue
                support=sy*b.width+sx
                if not reachable&b.bits[support] or boxes&b.bits[target]:continue
                nb=boxes^b.bits[box];ng=goals
                if goals&b.bits[target]:ng^=b.bits[target]
                else:nb|=b.bits[target]
                yield (box,nb,ng),(support,key)
    def delivery_distance(self,goals):
        if goals in self.delivery_cache:return self.delivery_cache[goals]
        board=self.b;phase_dist=[INF]*(board.width*board.height)
        for goal in indices(goals):
            self.check()
            distances=[INF]*len(phase_dist);distances[goal]=0;queue=deque([goal])
            while queue:
                target=queue.popleft();tx,ty=target%board.width,target//board.width
                for dx,dy in ((-1,0),(1,0),(0,-1),(0,1)):
                    x,y=tx-dx,ty-dy;sx,sy=x-dx,y-dy
                    if not (0<=x<board.width and 0<=y<board.height and 0<=sx<board.width and 0<=sy<board.height):continue
                    box=y*board.width+x;support=sy*board.width+sx
                    if not (board.floor&board.bits[box] and board.floor&board.bits[support]):continue
                    if goals&(board.bits[box]|board.bits[support]):continue
                    if distances[box]>distances[target]+1:distances[box]=distances[target]+1;queue.append(box)
            phase_dist=[min(a,b) for a,b in zip(phase_dist,distances)]
        if len(self.delivery_cache)<128:self.delivery_cache[goals]=phase_dist
        return phase_dist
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
                score=(3*delivery+depth+1+0.001*h) if phase else (10000000*ns[2].bit_count()+3*delivery+depth+1+0.001*h)
                heapq.heappush(heap,(score,next(serial),nid))
                if self.generated%64==0:self.check()
        return (candidates or None),'phase exhausted' if phase else 'exhaustion'
    def accelerator(self,state):
        # A bounded graph of consumption boundaries permits reconsidering an
        # earlier greedy delivery. Boundary successors are only candidates;
        # failure never carries a deadlock claim.
        todo=[(state[2].bit_count(),0,0,state,[])]
        serial=itertools.count(1);seen=set()
        while todo:
            self.check()
            _,_,_,s,moves=heapq.heappop(todo)
            if not s[2]:return moves
            reachable,_=self.reach(*s)
            canonical=(s[1],s[2],(reachable&-reachable).bit_length()-1)
            if canonical in seen:continue
            seen.add(canonical);self.phase_attempts+=1;self.cache.clear()
            candidates,reason=self.run_graph(s,phase=True)
            if candidates is None:continue
            for ns,part in candidates:
                joined=moves+part
                heapq.heappush(todo,(ns[2].bit_count(),len(joined)+0.01*self.matching(ns[1],ns[2]),next(serial),ns,joined))
            if self.phase_attempts>=1000:return None
        return None
    def commands(self,state,moves):
        s=state;out=[];b=self.b
        for support,key in moves:
            self.check()
            _,parents=self.reach(*s,paths=True)
            if support not in parents:raise RuntimeError('internal support path mismatch')
            walk=[];cursor=support
            while parents[cursor] is not None:cursor,k=parents[cursor];walk.append(k)
            out.extend(reversed(walk));out.append(key)
            match=next((ns for ns,m in self.successors(*s) if m==(support,key)),None)
            if match is None:raise RuntimeError('internal push mismatch')
            s=match
        return ''.join(out)
    def metrics(self):
        return dict(elapsed_seconds=round(time.monotonic()-self.start,6),expansions=self.expansions,generated_states=self.generated,stored_states=self.states,matching_pruned=self.pruned,phase_attempts=self.phase_attempts,peak_rss_mb=round(rss_mb(),3))

def solve(observation,limits=None,accelerator=True,cancel=None):
    limits=limits or Limits()
    try:limits.validate()
    except (ValueError,TypeError) as e:return {'status':'invalid_state','reason':str(e),'commands':''}
    try:b=parse(observation)
    except InputError as e:return {'status':e.status,'reason':str(e),'commands':''}
    except (TypeError,KeyError,ValueError) as e:return {'status':'invalid_state','reason':str(e),'commands':''}
    engine=None;origin=(b.player,b.boxes,b.goals)
    try:
        engine=Engine(b,limits,cancel)
        proof=None;commands='';used=False
        if b.boxes.bit_count()<b.goals.bit_count():
            status='proven_deadlock';proof={'kind':'boulder_shortage','boulders':b.boxes.bit_count(),'traps':b.goals.bit_count()};reason='each remaining trap consumes a distinct boulder'
        elif engine.matching(b.boxes,b.goals)>=INF:
            status='proven_deadlock';proof={'kind':'relaxed_matching_with_freeze','frozen_boulders':[b.xy(i) for i in indices(engine.frozen(b.boxes))],'explanation':'no injective assignment after excluding proven immobile boxes'};reason='insufficient distinct statically usable boulders'
        else:
            moves=engine.accelerator(origin) if accelerator else None
            used=moves is not None and accelerator
            if moves is None:
                engine.cache.clear();found,reason=engine.run_graph(origin)
                if found is None:
                    status='proven_deadlock';proof={'kind':'push_graph_exhaustion','stored_states':engine.states,'matching_pruned':engine.pruned,'profile':'ordinary_grounded_v1'}
                else:_,moves=found;status='solved'
            else:status='solved';reason='generic consumption phases'
            if status=='solved':
                commands=engine.commands(origin,moves)
                verified=checker.replay(observation,commands,require_complete=True,check=engine.check)
                engine.check()
                if not verified['complete']:raise RuntimeError('independent completion failure')
        result={'status':status,'reason':reason,'commands':commands,'accelerator_used':used,'limits':asdict(limits),'metrics':engine.metrics()}
        if proof:result['proof']=proof
        if status=='solved':result['validation']={k:v for k,v in verified.items() if k!='final'}
        return result
    except Halt as e:
        return {'status':e.status,'reason':e.reason,'commands':'','limits':asdict(limits),'metrics':engine.metrics() if engine else {}}
    except KeyboardInterrupt:
        return {'status':'cancelled','reason':'keyboard interrupt','commands':'','metrics':engine.metrics() if engine else {}}
    except MemoryError:
        return {'status':'search_limit','reason':'allocation failed','commands':'','metrics':engine.metrics() if engine else {}}
    except (checker.IllegalCommand,RuntimeError) as e:
        return {'status':'unknown','reason':'internal witness verification failed: '+str(e),'commands':'','metrics':engine.metrics() if engine else {}}
