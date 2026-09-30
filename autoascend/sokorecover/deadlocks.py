"""Root Hall certificate with proven frozen boulders retained as obstacles.

The verifier uses separate coordinate-based forward graphs in proofs.py.
"""
from collections import deque
from .model import indices


def frozen_blocker_certificate(engine):
    b=engine.b;frozen=engine.frozen(b.boxes)
    if not frozen or not b.goals:return None
    floor=b.floor&~frozen;usable=b.boxes&~frozen;adjacency={}
    for goal in indices(b.goals):
        visited=b.bits[goal];todo=deque([goal]);ticks=0
        while todo:
            target=todo.popleft();x,y=target%b.width,target//b.width
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
                px,py=x-dx,y-dy;sx,sy=px-dx,py-dy
                if not(0<=px<b.width and 0<=py<b.height and 0<=sx<b.width and 0<=sy<b.height):continue
                p=py*b.width+px;support=sy*b.width+sx
                if not floor&b.bits[p] or not floor&b.bits[support] or visited&b.bits[p]:continue
                visited|=b.bits[p];todo.append(p)
            ticks+=1
            if ticks%64==0:engine.check()
        adjacency[goal]=list(indices(usable&visited));engine.check()
    matched={}
    def augment(g,seen):
        for box in adjacency[g]:
            if box in seen:continue
            seen.add(box)
            if box not in matched or augment(matched[box],seen):matched[box]=g;return True
        return False
    unmatched=[g for g in adjacency if not augment(g,set())]
    if not unmatched:return None
    goals=set(unmatched);boxes=set();todo=deque(unmatched)
    while todo:
        goal=todo.popleft()
        for box in adjacency[goal]:
            if box in boxes:continue
            boxes.add(box)
            if box in matched and matched[box] not in goals:goals.add(matched[box]);todo.append(matched[box])
    assert len(boxes)<len(goals)
    return {'kind':'relaxed_matching_with_frozen_obstacles','frozen_boulders':[b.xy(i) for i in indices(frozen)],
        'hall_traps':[b.xy(i) for i in sorted(goals)],'reachable_boulders':[b.xy(i) for i in sorted(boxes)],
        'trap_count':len(goals),'boulder_count':len(boxes),
        'explanation':'frozen boxes cannot be the first to move; fewer distinct unfrozen boxes can reach these traps even in a relaxation with frozen squares permanently occupied'}
