"""Input contract and immutable search representation. No old board data."""
from dataclasses import dataclass

class InputError(ValueError):
    def __init__(self,status,message):self.status=status;super().__init__(message)

@dataclass(frozen=True)
class Board:
    rows:tuple
    width:int
    height:int
    player:int
    boxes:int
    goals:int
    trap_kinds:tuple
    door_states:tuple
    level_id:str
    floor:int
    rock:int
    intact:int
    bits:tuple
    edges:tuple
    orth:tuple
    observation:dict
    def xy(self,i):return [i%self.width,i//self.width]

def parse(obs):
    def invalid(msg):raise InputError('invalid_state',msg)
    def blocked(msg):raise InputError('blocked',msg)
    if not isinstance(obs,dict) or type(obs.get('schema'))!=int or obs.get('schema')!=1:invalid('schema must be 1')
    rows=obs.get('terrain')
    if not isinstance(rows,list) or not rows or not all(isinstance(r,str) for r in rows):invalid('terrain must be rectangular strings')
    w=len(rows[0]);h=len(rows)
    if not w or w>100 or h>100 or any(len(r)!=w for r in rows):invalid('bad dimensions (maximum 100 by 100)')
    if not isinstance(obs.get('level_id'),str) or not obs['level_id']:invalid('level_id required')
    def cell(v):
        if not isinstance(v,list) or len(v)!=2 or any(type(a)!=int for a in v):invalid('positions must be integer [x,y]')
        x,y=v
        if not (0<=x<w and 0<=y<h):invalid('coordinate out of bounds')
        return y*w+x
    if any(c not in '#.<>+?' for r in rows for c in r):blocked('unsupported terrain')
    if any('?' in r for r in rows):blocked('unknown terrain')
    door_map={}
    if not isinstance(obs.get('doors'),list):invalid('doors list required')
    for d in obs['doors']:
        if not isinstance(d,dict) or 'position' not in d:invalid('bad door')
        i=cell(d['position'])
        if i in door_map:invalid('duplicate door')
        if rows[i//w][i%w]!='+':invalid('door state must overlay + terrain')
        if d.get('state') not in ('open','closed','locked','broken','doorless'):blocked('unknown/unsupported door state')
        if d.get('trapped',False):blocked('trapped door')
        door_map[i]=d['state']
    if set(door_map)!={i for i,c in enumerate(''.join(rows)) if c=='+'}:blocked('every doorway requires its current state')
    floor=rock=intact=0;bits=tuple(1<<i for i in range(w*h))
    for i,c in enumerate(''.join(rows)):
        if c=='#':rock|=bits[i]
        elif c!='+' or door_map[i] not in ('closed','locked'):floor|=bits[i]
        if c=='+' and door_map[i] in ('open','closed','locked'):intact|=bits[i]
    if not isinstance(obs.get('boulders'),list) or not isinstance(obs.get('traps'),list):invalid('boulders and traps lists required')
    boxes=goals=0;kinds=[]
    for v in obs['boulders']:
        i=cell(v)
        if boxes&bits[i]:invalid('stacked/duplicate boulders unsupported')
        if not floor&bits[i]:invalid('boulder on impassable terrain')
        boxes|=bits[i]
    for t in obs['traps']:
        if not isinstance(t,dict) or 'position' not in t:invalid('bad trap')
        i=cell(t['position'])
        if t.get('kind') not in ('pit','hole') or t.get('made_by_player',False):blocked('only original pit/hole goals supported')
        if goals&bits[i]:invalid('duplicate trap')
        if not floor&bits[i] or boxes&bits[i]:invalid('trap on impassable terrain or transient boulder/trap overlap')
        if rows[i//w][i%w] in '<>':invalid('pit/hole on staircase furniture')
        goals|=bits[i];kinds.append((i,t['kind']))
    if 'player' not in obs:invalid('player required')
    p=cell(obs['player'])
    if not floor&bits[p]:invalid('player on impassable terrain')
    if (boxes|goals)&bits[p]:blocked('player overlapping a boulder or trapped')
    r=obs.get('runtime',{})
    if not isinstance(r,dict):invalid('runtime must be an object')
    if r.get('profile')!='ordinary_grounded_v1' or r.get('ready') is not True:blocked('supported profile and ready attestation required')
    for key in ('threats','temporary_obstructions'):
        if r.get(key)!=[]:blocked(key+' absent or nonempty')
    if 'prompt' not in r or r['prompt'] is not None:blocked('prompt absent or active')
    if type(r.get('sokoban_rules'))!=bool or (goals and r['sokoban_rules'] is not True):blocked('Sokoban rules must be active with goals')
    edges=[];orth=[]
    dirs=(('h',-1,0),('j',0,1),('k',0,-1),('l',1,0),('y',-1,-1),('u',1,-1),('b',-1,1),('n',1,1))
    for i in range(w*h):
        x,y=i%w,i//w;e=[];o=[]
        for key,dx,dy in dirs:
            tx,ty=x+dx,y+dy
            if not (0<=tx<w and 0<=ty<h):continue
            q=ty*w+tx
            if not floor&bits[q]:continue
            sides=0
            if dx and dy:
                if intact&(bits[i]|bits[q]):continue
                a=y*w+tx;c=ty*w+x
                if rock&bits[a] and rock&bits[c]:continue
                sides=bits[a]|bits[c]
            e.append((q,key,sides))
            if not dx or not dy:o.append((q,key,dx,dy))
        edges.append(tuple(e));orth.append(tuple(o))
    return Board(tuple(rows),w,h,p,boxes,goals,tuple(kinds),tuple(sorted(door_map.items())),obs['level_id'],floor,rock,intact,bits,tuple(edges),tuple(orth),obs)

def indices(mask):
    while mask:
        b=mask&-mask;yield b.bit_length()-1;mask^=b
