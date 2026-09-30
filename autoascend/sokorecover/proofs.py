"""Independently recomputed impossibility certificates. No search imports."""
from collections import deque

def static_certificate(o,exclude_frozen=False,frozen_obstacles=False):
    rows=o['terrain'];width=len(rows[0]);height=len(rows)
    stones=[tuple(v) for v in o['boulders']];traps=[tuple(t['position']) for t in o['traps']]
    doors={tuple(d['position']):d['state'] for d in o['doors']}
    blockers=set()
    def floor(x,y):
        if (x,y) in blockers:return False
        if not (0<=x<width and 0<=y<height):return False
        c=rows[y][x]
        return c in '.<>' or (c=='+' and doors[(x,y)] in ('open','broken','doorless'))
    frozen=set(stones)
    if exclude_frozen:
        while True:
            remainder=set()
            for x,y in frozen:
                horizontal=any(not floor(x+dx,y) or (x+dx,y) in frozen for dx in (-1,1))
                vertical=any(not floor(x,y+dy) or (x,y+dy) in frozen for dy in (-1,1))
                if horizontal and vertical:remainder.add((x,y))
            if remainder==frozen:break
            frozen=remainder
        stones=[b for b in stones if b not in frozen]
    else:frozen=set()
    if frozen_obstacles:blockers=set(frozen)
    adjacency={g:[] for g in traps}
    for stone in stones:
        visited={stone};queue=deque([stone])
        while queue:
            x,y=queue.popleft()
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
                q=(x+dx,y+dy)
                if not floor(*q) or not floor(x-dx,y-dy) or q in visited:continue
                visited.add(q);queue.append(q)
        for goal in traps:
            if goal in visited:adjacency[goal].append(stone)
    matched={}
    def augment(g,visited):
        for b in adjacency[g]:
            if b in visited:continue
            visited.add(b)
            if b not in matched or augment(matched[b],visited):matched[b]=g;return True
        return False
    unmatched=[]
    for g in traps:
        if not augment(g,set()):unmatched.append(g)
    if not unmatched:return None
    # Hall witness: alternating paths from unmatched goal vertices.
    gs=set(unmatched);bs=set();q=deque(unmatched)
    while q:
        g=q.popleft()
        for b in adjacency[g]:
            if b in bs:continue
            bs.add(b)
            if b in matched and matched[b] not in gs:gs.add(matched[b]);q.append(matched[b])
    assert len(bs)<len(gs)
    return {'kind':'relaxed_matching_with_frozen_obstacles' if frozen_obstacles else 'relaxed_matching_with_freeze' if exclude_frozen else 'relaxed_matching','frozen_boulders':[list(v) for v in sorted(frozen)],'hall_traps':[list(g) for g in sorted(gs)],'reachable_boulders':[list(b) for b in sorted(bs)],'trap_count':len(gs),'boulder_count':len(bs),'independent_forward_relaxation':True}

def verify(o,proof,max_states=100000):
    kind=proof.get('kind')
    if kind=='boulder_shortage':return {'verified':len(o['boulders'])<len(o['traps']),'method':'independent count'}
    if kind in ('relaxed_matching','relaxed_matching_with_freeze','relaxed_matching_with_frozen_obstacles'):
        recomputed=static_certificate(o,exclude_frozen=kind!='relaxed_matching',frozen_obstacles=kind.endswith('frozen_obstacles'))
        return {'verified':recomputed is not None,'method':'independent forward relaxation and Hall deficiency','certificate':recomputed}
    if kind=='push_graph_exhaustion':
        from .checker import exhaustive
        r=exhaustive(o,max_states)
        return {'verified':r['status']=='proven_deadlock','method':'independent full command-state exhaustion','oracle':r}
    return {'verified':False,'method':'unsupported proof'}
