"""Independent command-level oracle.

No solver/model imports. Tuple coordinate sets and literal terrain checks are
intentionally different from bitmask search and precomputed movement edges.
"""
import copy

class IllegalCommand(ValueError):pass

VECTORS={'h':(-1,0),'j':(0,1),'k':(0,-1),'l':(1,0),'y':(-1,-1),'u':(1,-1),'b':(-1,1),'n':(1,1)}

def step(observation,command):
    o=copy.deepcopy(observation)
    if command not in VECTORS:raise IllegalCommand('not a single normal movement key')
    rows=o['terrain'];w=len(rows[0]);h=len(rows)
    p=tuple(o['player']);stones={tuple(v) for v in o['boulders']}
    traps={tuple(t['position']):t for t in o['traps']}
    doors={tuple(d['position']):d for d in o['doors']}
    dx,dy=VECTORS[command];q=(p[0]+dx,p[1]+dy)
    def terrain(v):
        x,y=v
        return rows[y][x] if 0<=x<w and 0<=y<h else '#'
    def standable(v):
        c=terrain(v)
        return c in '.<>' or (c=='+' and doors[v]['state'] in ('open','broken','doorless'))
    def intact(v):return terrain(v)=='+' and doors[v]['state'] not in ('broken','doorless')
    if not standable(q):raise IllegalCommand('impassable destination')
    if q in traps:raise IllegalCommand('walking into a remaining trap')
    if dx and dy:
        if intact(p) or intact(q):raise IllegalCommand('diagonal intact doorway entry/exit')
        a=(p[0]+dx,p[1]);b=(p[0],p[1]+dy)
        if (terrain(a)=='#' or a in stones) and (terrain(b)=='#' or b in stones):raise IllegalCommand('Sokoban diagonal squeeze')
    pushed=False;consumed=False
    if q in stones:
        if dx and dy:raise IllegalCommand('diagonal boulder push')
        target=(q[0]+dx,q[1]+dy)
        if not standable(target) or target in stones:raise IllegalCommand('blocked boulder destination')
        stones.remove(q);pushed=True
        if target in traps:del traps[target];consumed=True
        else:stones.add(target)
    o['player']=list(q);o['boulders']=[list(v) for v in sorted(stones)]
    o['traps']=[traps[v] for v in sorted(traps)]
    if consumed and not traps:o['runtime']['sokoban_rules']=False
    return o,{'push':pushed,'consumed':consumed}

def replay(observation,commands,require_complete=True,check=None):
    o=copy.deepcopy(observation);pushes=consumed=0
    for i,c in enumerate(commands):
        if check and i%32==0:check()
        try:o,event=step(o,c)
        except (IllegalCommand,KeyError,IndexError) as exc:raise IllegalCommand(f'command {i}: {exc}') from exc
        pushes+=event['push'];consumed+=event['consumed']
        if not o['traps'] and i+1<len(commands):raise IllegalCommand('commands continue after completion')
    if require_complete and o['traps']:raise IllegalCommand('unfinished goals')
    return {'valid':True,'complete':not o['traps'],'commands':len(commands),'pushes':pushes,'consumed':consumed,'final':o}

def fingerprint(o):
    return (tuple(o['terrain']),tuple(o['player']),tuple(sorted(tuple(v) for v in o['boulders'])),tuple(sorted((tuple(t['position']),t['kind']) for t in o['traps'])),tuple(sorted((tuple(d['position']),d['state'],d.get('trapped',False)) for d in o['doors'])),o['level_id'])

def exhaustive(observation,max_states=100000,seconds=5,expansions=100000,memory_mb=512):
    """Independent BFS over EVERY individual walking/push action for small cases."""
    from collections import deque
    import time,resource,sys
    started=time.monotonic();expanded=0
    start=copy.deepcopy(observation);todo=deque([(start,'')]);seen={fingerprint(start)}
    while todo:
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024)
        if time.monotonic()-started>=seconds or expanded>=expansions or peak>memory_mb:
            return {'status':'search_limit','states':len(seen),'expanded':expanded,'reason':'independent oracle time/expansion/RSS budget'}
        o,path=todo.popleft();expanded+=1
        if not o['traps']:return {'status':'solved','commands':path,'states':len(seen)}
        for key in VECTORS:
            try:n,_=step(o,key)
            except IllegalCommand:continue
            k=fingerprint(n)
            if k in seen:continue
            if len(seen)>=max_states:return {'status':'search_limit','states':len(seen)}
            seen.add(k);todo.append((n,path+key))
    return {'status':'proven_deadlock','states':len(seen),'proof':'independent command-state exhaustion'}
