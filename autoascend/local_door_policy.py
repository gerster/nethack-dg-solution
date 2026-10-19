"""Opt-in local door scorer; deterministic public admission and native executor.

lock.c:695-739: a closed door may be locked/trapped; never kick or assume success.
Default is inactive. This subtask cannot authorize general combat overrides.
"""
import hashlib,json,math
from pathlib import Path
from .glyph import G,MON,Hunger
from .level import Level
FEATURES=('bias','hunger','hp_fraction','time_10000','xl','door_attempts')

def features(packet):
    h=packet['hero']
    return [1.,float(h['hunger']),float(h['hp'])/max(1.,float(h['hpmax'])),float(h['time'])/10000.,float(h['xl']),float(packet['door_attempts'])]

def choose(packet,model):
    """Learned open-minus-continue score; training-range abstention."""
    if model.get('schema')!=1 or model.get('features')!=list(FEATURES):return None
    try:
        x=features(packet);w=model['weights'];lo=model['min'];hi=model['max']
        if not all(len(v)==len(FEATURES) for v in (x,w,lo,hi)):return None
        if not all(math.isfinite(v) for v in x+w+lo+hi):return None
        if not all(a<=v<=b for a,v,b in zip(lo,x,hi)):return None
        score=sum(a*b for a,b in zip(x,w))
        return 'open_door' if score>1e-9 else 'continue_bot' if score< -1e-9 else None
    except (KeyError,TypeError,ValueError):return None

class LocalDoorPolicy:
    def __init__(self,agent,model):
        self.agent=agent;self.model=model;self.attempted=set()

    def packet(self,owner):
        a=self.agent;b=a.blstats;lv=a.current_level()
        if owner not in ('fight2','feye_blocker'):return None
        if lv.dungeon_number==Level.SOKOBAN or any(a.last_observation['misc']):return None
        if a.character.prop.hallu or a.character.prop.blind or a.character.prop.polymorph:return None
        if b.hunger_state not in (Hunger.HUNGRY,Hunger.WEAK) or b.hitpoints<.75*b.max_hitpoints:return None
        if lv.shop[b.y,b.x] or lv.shop_interior[b.y,b.x]:return None
        mask=a.monster_tracker.monster_mask & ~a.monster_tracker.peaceful_monster_mask
        near=[(int(y),int(x)) for y,x in zip(*mask.nonzero()) if max(abs(y-b.y),abs(x-b.x))<=7]
        if not near:return None
        if any(not MON.is_monster(a.glyphs[y,x]) or MON.permonst(a.glyphs[y,x]).mname!='floating eye' for y,x in near):return None
        doors=[]
        for dy,dx in ((0,-1),(0,1),(-1,0),(1,0)):
            y,x=int(b.y+dy),int(b.x+dx);key=(*lv.key(),y,x)
            if not (0<=y<a.glyphs.shape[0] and 0<=x<a.glyphs.shape[1]):continue
            if a.glyphs[y,x] not in G.DOOR_CLOSED or key in self.attempted:continue
            if lv.door_open_count[y,x] or lv.shop[y,x] or lv.shop_interior[y,x]:continue
            doors.append([y,x])
        # Multi-door choice needs a richer candidate representation.
        if len(doors)!=1:return None
        return dict(snapshot_id=[int(a.step_count),int(b.time),*map(int,lv.key()),int(b.y),int(b.x)],hero=dict(hp=int(b.hitpoints),hpmax=int(b.max_hitpoints),hunger=int(b.hunger_state),time=int(b.time),xl=int(b.experience_level)),door=doors[0],door_attempts=0,owner=owner)

    def try_search(self,owner):
        p=self.packet(owner)
        if p is None:return False
        action=choose(p,self.model)
        if action!='open_door':return False
        # Rebind immediately before command; no cached observation or hidden input.
        if self.packet(owner)!=p:return False
        self.attempted.add((*self.agent.current_level().key(),*p['door']))
        ok=self.agent.open_door(*p['door'])
        self.agent.log('LOCAL door receipt '+json.dumps(dict(packet=p,selected=action,opened=bool(ok),after_step=int(self.agent.step_count),after_t=int(self.agent.blstats.time),message=self.agent.message),sort_keys=True))
        return True  # A failed/locked attempt still consumes this decision, never loops.

def from_config(agent):
    from . import jf_config
    path=jf_config.LOCAL_DOOR_MODEL
    if not path:return None
    raw=Path(path).read_bytes()
    model=json.loads(raw)
    if model.get('schema')!=1 or model.get('features')!=list(FEATURES):raise ValueError('incompatible local door artifact')
    agent.log('LOCAL door model loaded sha256='+hashlib.sha256(raw).hexdigest())
    return LocalDoorPolicy(agent,model)
