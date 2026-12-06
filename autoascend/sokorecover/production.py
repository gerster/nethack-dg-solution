"""Production recovery: optional validated references, then complete forward search."""
from dataclasses import asdict
import heapq,itertools,time
from .model import parse,InputError,indices
from .search import Engine,Limits,Halt,INF
from . import checker
from .references import bind,ReferenceError
from .deadlocks import frozen_blocker_certificate


class RecoveryEngine(Engine):
    def __init__(self,b,limits,cancel,det_mode=False):
        super().__init__(b,limits,cancel)
        self.det_mode=bool(det_mode)
        self.references=[];self.reference_attempts=0;self.reference_rejected=0
        self.reference_used=False;self.reference_checkpoint=None;self.reference_source=None
        self.bridge_expansions=0;self.macro_expansions=0;self.macro_generated=0;self.delivery_attempts=0;self.reference_error=None;self._guide_cache={}
    def tail(self,state,prefix):
        if not state[2]:
            commands=self.commands((self.b.player,self.b.boxes,self.b.goals),prefix)
            return self.accept(commands)
        for ref in self.references:
            for cp in ref.candidates(state[1],state[2]):
                self.check()
                if self.reference_attempts>=2048:return None
                self.reference_attempts+=1
                suffix=ref.simulate(self,state,cp)
                if suffix is None:continue
                commands=self.commands((self.b.player,self.b.boxes,self.b.goals),prefix)+suffix[0]
                accepted=self.accept(commands)
                if accepted is not None:
                    self.reference_used=True;self.reference_checkpoint=cp.index;self.reference_source=ref.source
                    return accepted
        return None
    def tail_skip_missing(self,state,prefix,max_missing=1):
        """Try reference suffix skipping <= max_missing broken boulders, then finish 1-2 residual holes."""
        if not state[2] or state[1].bit_count()<state[2].bit_count():
            return None
        b=self.b
        for ref in self.references:
            for cp in ref.candidates_missing(state[1],state[2],max_missing=max_missing):
                self.check()
                if self.reference_attempts>=2048:return None
                self.reference_attempts+=1
                suffix=ref.simulate_skip_missing(self,state,cp)
                if suffix is None:continue
                ref_keys,rem_state=suffix
                rem_h=rem_state[2].bit_count()
                rem_b=rem_state[1].bit_count()
                if rem_h==0:
                    commands=self.commands((b.player,b.boxes,b.goals),prefix)+ref_keys
                    accepted=self.accept(commands)
                    if accepted is not None:
                        self.reference_used=True;self.reference_checkpoint=cp.index;self.reference_source=ref.source
                        return accepted
                elif rem_h<=max_missing+1 and rem_b>=rem_h:
                    b_list=[[i%b.width,i//b.width] for i in indices(rem_state[1])]
                    h_list=[{'position':[i%b.width,i//b.width],'kind':'hole'} for i in indices(rem_state[2])]
                    sub_obs=dict(b.observation,player=[rem_state[0]%b.width,rem_state[0]//b.width],
                                 boulders=b_list,traps=h_list)
                    if self.det_mode:
                        sub_lim=Limits(seconds=self.limits.seconds,states=200000,expansions=15000,memory_mb=max(512.0,self.limits.memory_mb))
                    else:
                        rem_s=max(0.2,min(2.0,self.limits.seconds-(time.monotonic()-self.start)))
                        sub_lim=Limits(seconds=rem_s,states=200000,expansions=100000,memory_mb=max(512.0,self.limits.memory_mb))
                    sub=solve(sub_obs,sub_lim,references=False,skip_missing=False,det_mode=self.det_mode)
                    if sub.get('status')=='solved' and sub.get('commands'):
                        commands=self.commands((b.player,b.boxes,b.goals),prefix)+ref_keys+sub['commands']
                        accepted=self.accept(commands)
                        if accepted is not None:
                            self.reference_used=True;self.reference_checkpoint=cp.index;self.reference_source=ref.source
                            return accepted
        return None
    def accept(self,commands):
        try:v=checker.replay(self.b.observation,commands,require_complete=True,check=self.check)
        except checker.IllegalCommand:
            self.reference_rejected+=1;return None
        self.check();return commands,v
    def guide(self,state):
        """Waypoint preference only. Never a deadlock certificate or pruning rule."""
        boxes,goals=state[1:];key=(boxes,goals)
        if key in self._guide_cache:return self._guide_cache[key]
        points=[(i%self.b.width,i//self.b.width) for i in indices(boxes)]
        candidates=[];targets=0
        for ref in self.references:
            for cp in ref.checkpoints:
                if cp.goals&~goals:continue
                removed=goals.bit_count()-cp.goals.bit_count()
                if cp.required.bit_count()>len(points)-removed:continue
                missing=cp.required&~boxes
                candidates.append((missing,2*removed));targets|=missing
            self.check()
        # Every target-to-box minimum is shared by all candidate checkpoints.
        # This changes computation cost only; the preference is identical.
        distances={}
        for cell in indices(targets):
            x,y=cell%self.b.width,cell//self.b.width
            distances[cell]=min((abs(x-a)+abs(y-b) for a,b in points),default=INF)
        best=min((base+sum(distances[i] for i in indices(missing)) for missing,base in candidates),default=INF)
        if len(self._guide_cache)<20000:self._guide_cache[key]=best
        return best
    def deliveries(self,origin,seconds,max_expansions=500):
        """Bounded graph of validated one-boulder consuming route candidates."""
        deadline=None if self.det_mode else min(self.start+self.limits.seconds,time.monotonic()+seconds)
        if self.states>=self.limits.states:raise Halt('search_limit','state budget')
        serial=itertools.count();todo=[(origin[2].bit_count(),0,next(serial),origin,[])];seen=set();self.states+=1
        while todo and (deadline is None or time.monotonic()<deadline) and self.macro_expansions<max_expansions:
            self.check();_,_,_,s,moves=heapq.heappop(todo)
            answer=self.tail(s,moves)
            if answer is not None:
                if moves:
                    self.reference_used=True
                    if self.reference_source is None:self.reference_source=self.references[0].source
                return answer
            reached,_=self.reach(*s);statekey=(s[1],s[2],(reached&-reached).bit_length()-1)
            if statekey in seen:continue
            seen.add(statekey)
            if self.expansions>=self.limits.expansions:raise Halt('search_limit','expansion budget')
            self.expansions+=1;self.macro_expansions+=1
            unique=set()
            for ref in self.references:
                for box in indices(s[1]):
                    for route in ref.routes.get(box,()):
                        if deadline is not None and time.monotonic()>=deadline:return None
                        self.delivery_attempts+=1
                        delivery=ref.delivery(self,s,route)
                        if delivery is None:continue
                        ns,part=delivery;self.macro_generated+=1
                        if ns in unique:continue
                        unique.add(ns)
                        h=self.matching(ns[1],ns[2])
                        if h>=INF:self.pruned+=1;continue
                        if self.states>=self.limits.states:raise Halt('search_limit','state budget')
                        self.states+=1
                        heapq.heappush(todo,(ns[2].bit_count(),h+0.1*(len(moves)+len(part)),next(serial),ns,moves+part))
        return None
    def bridge(self,origin,seconds,max_expansions=20000):
        """Bounded search to any verified usable suffix; failure is not a proof."""
        deadline=None if self.det_mode else min(self.start+self.limits.seconds,time.monotonic()+seconds)
        reached,_=self.reach(*origin);key=(origin[1],origin[2],(reached&-reached).bit_length()-1)
        if self.states>=self.limits.states:raise Halt('search_limit','state budget')
        nodes=[(origin,-1,None,0)];seen={key};self.states+=1;serial=itertools.count()
        todo=[(origin[2].bit_count(),self.guide(origin),next(serial),0)];expanded_at_start=self.expansions
        while todo and (deadline is None or time.monotonic()<deadline) and self.expansions-expanded_at_start<max_expansions:
            self.check();_,_,_,nid=heapq.heappop(todo);s,_,_,depth=nodes[nid]
            prefix=[];cursor=nid
            while nodes[cursor][1]!=-1:
                item=nodes[cursor];prefix.append(item[2]);cursor=item[1]
            answer=self.tail(s,list(reversed(prefix)))
            if answer is not None:return answer
            if self.expansions>=self.limits.expansions:raise Halt('search_limit','expansion budget')
            self.expansions+=1;self.bridge_expansions+=1
            reached,_=self.reach(*s)
            for ns,push in self.successors(*s,reached):
                self.generated+=1;nr,_=self.reach(*ns);key=(ns[1],ns[2],(nr&-nr).bit_length()-1)
                if key in seen:continue
                if self.matching(ns[1],ns[2])>=INF:self.pruned+=1;continue
                if self.states>=self.limits.states:raise Halt('search_limit','state budget')
                seen.add(key);self.states+=1;child=len(nodes);nodes.append((ns,nid,push,depth+1))
                heapq.heappush(todo,(ns[2].bit_count(),self.guide(ns)+0.1*(depth+1),next(serial),child))
                if self.generated%64==0:self.check()
        return None
    def metrics(self):
        return dict(super().metrics(),references_matched=len(self.references),reference_attempts=self.reference_attempts,
            reference_rejected=self.reference_rejected,bridge_expansions=self.bridge_expansions,
            macro_expansions=self.macro_expansions,macro_generated=self.macro_generated,delivery_attempts=self.delivery_attempts,
            reference_error=self.reference_error)


def solve(observation,limits=None,accelerator=True,cancel=None,references=True,reference_fraction=0.5,skip_missing=False,include_bothack=False,max_missing=1,det_mode=False):
    """Recover from current JSON. No network, initial-position input or history."""
    limits=limits or Limits()
    try:
        limits.validate()
        if type(references)!=bool or type(reference_fraction) not in (int,float) or not 0<=reference_fraction<=1:
            raise ValueError('references must be boolean; reference_fraction must be in [0,1]')
        b=parse(observation)
    except InputError as error:return {'status':error.status,'reason':str(error),'commands':''}
    except (ValueError,TypeError,KeyError) as error:return {'status':'invalid_state','reason':str(error),'commands':''}
    engine=None;origin=(b.player,b.boxes,b.goals)
    try:
        engine=RecoveryEngine(b,limits,cancel,det_mode=det_mode);commands='';proof=None;verified=None;used=False
        if b.boxes.bit_count()<b.goals.bit_count():
            status='proven_deadlock';reason='each remaining trap consumes a distinct boulder'
            proof={'kind':'boulder_shortage','boulders':b.boxes.bit_count(),'traps':b.goals.bit_count()}
        elif engine.matching(b.boxes,b.goals)>=INF:
            status='proven_deadlock';reason='insufficient distinct statically usable boulders'
            proof={'kind':'relaxed_matching_with_freeze','frozen_boulders':[b.xy(i) for i in indices(engine.frozen(b.boxes))],'explanation':'no injective assignment after excluding proven immobile boxes'}
        elif (proof:=frozen_blocker_certificate(engine)) is not None:
            status='proven_deadlock';reason='permanently occupied frozen squares prevent a distinct boulder assignment'
        else:
            answer=None
            if references and b.goals:
                try:engine.references=bind(b,engine.check,include_bothack=include_bothack)
                except (OSError,ValueError,TypeError,KeyError,IndexError) as error:engine.reference_error=str(error)
                if engine.references:
                    answer=engine.tail(origin,[])
                    if answer is None and skip_missing:
                        eff_missing=min(int(max_missing),max(1,b.boxes.bit_count()-b.goals.bit_count()+1)) if int(max_missing)>1 else 1
                        answer=engine.tail_skip_missing(origin,[],max_missing=eff_missing)
                    if answer is None and reference_fraction:
                        if det_mode:
                            answer=engine.deliveries(origin,limits.seconds,max_expansions=500)
                            if answer is None:
                                bridge_cap=min(20000,max(1,int(limits.expansions*reference_fraction)))
                                answer=engine.bridge(origin,limits.seconds,max_expansions=bridge_cap)
                        else:
                            remaining=max(0,limits.seconds-(time.monotonic()-engine.start))
                            reference_deadline=time.monotonic()+remaining*reference_fraction
                            answer=engine.deliveries(origin,min(1.0,remaining*reference_fraction))
                            if answer is None:answer=engine.bridge(origin,max(0,reference_deadline-time.monotonic()))
                    engine._guide_cache.clear()
            if answer is not None:
                commands,verified=answer;status='solved';reason='validated reference continuation' if engine.reference_used else 'reference-guided completion'
            else:
                # Reference attempts never certify impossibility. Only the
                # complete original forward graph may produce exhaustion.
                moves=engine.accelerator(origin) if accelerator else None;used=moves is not None and accelerator
                if moves is None:
                    engine.cache.clear();found,reason=engine.run_graph(origin)
                    if found is None:
                        status='proven_deadlock';proof={'kind':'push_graph_exhaustion','stored_states':engine.states,'matching_pruned':engine.pruned,'profile':'ordinary_grounded_v1'}
                    else:_,moves=found;status='solved'
                else:status='solved';reason='generic consumption phases'
                if status=='solved':
                    commands=engine.commands(origin,moves);verified=checker.replay(observation,commands,require_complete=True,check=engine.check);engine.check()
        result={'status':status,'reason':reason,'commands':commands,'algorithm':'production_recovery','accelerator_used':used,
            'reference_used':engine.reference_used,'reference_checkpoint':engine.reference_checkpoint,
            'limits':asdict(limits),'metrics':engine.metrics()}
        if engine.reference_source:result['reference_source']=engine.reference_source
        if verified:result['validation']={k:v for k,v in verified.items() if k!='final'}
        if proof:result['proof']=proof
        return result
    except Halt as error:return {'status':error.status,'reason':error.reason,'commands':'','algorithm':'production_recovery','limits':asdict(limits),'metrics':engine.metrics() if engine else {}}
    except KeyboardInterrupt:return {'status':'cancelled','reason':'keyboard interrupt','commands':'','metrics':engine.metrics() if engine else {}}
    except MemoryError:return {'status':'search_limit','reason':'allocation failed','commands':'','metrics':engine.metrics() if engine else {}}
    except (checker.IllegalCommand,RuntimeError) as error:return {'status':'unknown','reason':'internal continuation verification failed: '+str(error),'commands':'','metrics':engine.metrics() if engine else {}}
