"""Validated offline plan data, current-geometry binding and suffix simulation."""
import copy,hashlib,json,pathlib
from functools import lru_cache
from dataclasses import dataclass
from .model import indices

class ReferenceError(ValueError):pass

@lru_cache(maxsize=1)
def _data():
    folder=pathlib.Path(__file__).with_name('data')
    raw=(folder/'references.json').read_bytes()
    expected=json.loads((folder/'references.manifest.json').read_text())['sha256']
    if hashlib.sha256(raw).hexdigest()!=expected:raise ReferenceError('reference library checksum mismatch')
    data=json.loads(raw)
    if data.get('schema')!=1 or not isinstance(data.get('plans'),list):raise ReferenceError('unsupported reference library')
    return data


def geometry(rows):
    cells=[(x,y) for y,row in enumerate(rows) for x,c in enumerate(row) if c!='#']
    if not cells:return (), (0,0)
    x0=min(x for x,y in cells);y0=min(y for x,y in cells);x1=max(x for x,y in cells);y1=max(y for x,y in cells)
    return tuple(row[x0:x1+1] for row in rows[y0:y1+1]),(x0,y0)

@dataclass(frozen=True)
class Checkpoint:
    index:int
    boxes:int
    goals:int
    required:int


class BoundReference:
    def __init__(self,plan,b,offset):
        self.source=copy.deepcopy(plan['source']);self.fixture=plan['fixture'];self.checkpoints=[];self.by_goals={};self.pushes=[]
        x0,y0=offset
        def index(pos):
            x,y=pos[0]+x0,pos[1]+y0
            if not(0<=x<b.width and 0<=y<b.height):raise ReferenceError('reference position outside observation')
            return y*b.width+x
        def mask(positions):
            result=0
            for pos in positions:result|=b.bits[index(pos)]
            return result
        for push in plan['pushes']:
            source=index(push['source']);target=index(push['target']);key=push['key']
            if key not in 'hjkl' or abs(source%b.width-target%b.width)+abs(source//b.width-target//b.width)!=1:
                raise ReferenceError('invalid reference push')
            dx=target%b.width-source%b.width;dy=target//b.width-source//b.width
            if {'h':(-1,0),'j':(0,1),'k':(0,-1),'l':(1,0)}[key]!=(dx,dy):raise ReferenceError('reference direction mismatch')
            sx,sy=source%b.width-dx,source//b.width-dy
            if not (0<=sx<b.width and 0<=sy<b.height):raise ReferenceError('reference support outside observation')
            self.pushes.append((source,target,sy*b.width+sx,key))
        if len(plan['checkpoints'])!=len(self.pushes):raise ReferenceError('reference checkpoint count mismatch')
        self.routes={};actors={}
        for i,push in enumerate(plan['pushes']):
            label=push.get('label')
            if label is None:continue
            actors.setdefault(label,[]).append((self.pushes[i],push.get('consumed',False)))
        for stream in actors.values():
            if not stream[-1][1]:continue
            moves=tuple(p for p,consumed in stream)
            for i,push in enumerate(moves):
                route=moves[i:]
                self.routes.setdefault(push[0],[]).append(route)
        for i,c in enumerate(plan['checkpoints']):
            cp=Checkpoint(i,mask(c['boulders']),mask(t['position'] for t in c['traps']),mask(c['required_boulders']))
            if cp.required&~cp.boxes:raise ReferenceError('required reference box absent from checkpoint')
            self.checkpoints.append(cp);self.by_goals.setdefault(cp.goals,[]).append(cp)

    def candidates(self,boxes,goals):
        # Extra, absent and displaced unused spares are permitted. Their actual
        # blocking effect is established during suffix simulation, never assumed.
        return [c for c in self.by_goals.get(goals,()) if not c.required&~boxes]

    def candidates_missing(self,boxes,goals,max_missing=1):
        # Reference checkpoints with at most max_missing required boulders absent
        # (e.g., after breaking a boulder with pick-axe / wand of striking while a
        # spare boulder remains on the board). Soundness is enforced by replay.
        return [c for c in self.by_goals.get(goals,()) if 1<=(c.required&~boxes).bit_count()<=max_missing]

    def simulate_skip_missing(self,engine,state,checkpoint):
        """Replay reference pushes skipping absent sources (broken or early-consumed boulders)."""
        s=state;out=[];b=engine.b
        for source,target,support,key in self.pushes[checkpoint.index:]:
            engine.check()
            if not s[2]:break
            if not s[1]&b.bits[source]:continue
            if s[1]&b.bits[target]:return None
            if not b.floor&b.bits[target] or not b.floor&b.bits[support]:return None
            reachable,parents=engine.reach(*s,paths=True)
            if support not in parents:return None
            walking=[];cursor=support
            while parents[cursor] is not None:cursor,k=parents[cursor];walking.append(k)
            out.extend(reversed(walking));out.append(key)
            boxes=s[1]^b.bits[source];goals=s[2]
            if goals&b.bits[target]:goals^=b.bits[target]
            else:boxes|=b.bits[target]
            s=(source,boxes,goals)
        return ''.join(out),s

    def simulate(self,engine,state,checkpoint):
        """Plan is a sequence of absolute pushes; every walk is replanned."""
        s=state;out=[];b=engine.b
        for source,target,support,key in self.pushes[checkpoint.index:]:
            engine.check()
            if not s[2]:return None # A reference may not add commands after completion.
            if not s[1]&b.bits[source] or s[1]&b.bits[target]:return None
            if not b.floor&b.bits[target] or not b.floor&b.bits[support]:return None
            reachable,parents=engine.reach(*s,paths=True)
            if support not in parents:return None
            walking=[];cursor=support
            while parents[cursor] is not None:cursor,k=parents[cursor];walking.append(k)
            out.extend(reversed(walking));out.append(key)
            boxes=s[1]^b.bits[source];goals=s[2]
            if goals&b.bits[target]:goals^=b.bits[target]
            else:boxes|=b.bits[target]
            s=(source,boxes,goals)
        return (''.join(out),s) if not s[2] else None


    def delivery(self,engine,state,route):
        s=state;moves=[];b=engine.b
        for source,target,support,key in route:
            engine.check()
            if not s[1]&b.bits[source] or s[1]&b.bits[target]:return None
            if not b.floor&b.bits[target] or not b.floor&b.bits[support]:return None
            reached,_=engine.reach(*s)
            if not reached&b.bits[support]:return None
            boxes=s[1]^b.bits[source];goals=s[2];moves.append((support,key))
            if goals&b.bits[target]:
                goals^=b.bits[target]
                return (source,boxes,goals),moves
            boxes|=b.bits[target];s=(source,boxes,goals)
        return None


def bind(board,check,*,include_bothack=False):
    check();rows,offset=geometry(board.rows);plans=[]
    data=_data();check()
    for plan in data['plans']:
        if not include_bothack and plan.get('source',{}).get('origin')=='bothack':continue
        if tuple(plan['geometry'])==rows:plans.append(BoundReference(plan,board,offset))
        check()
    return plans
