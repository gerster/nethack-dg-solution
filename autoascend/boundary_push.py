"""Public ordinary-dungeon boundary push capability, no automatic policy hook.

Port-first: BotHack pathing.clj:518-540. Native push: hack.c moverock.
A candidate is not evidence of food, safety of unknown cells, or prize value.
"""
from collections import deque
import numpy as np
from .glyph import G
from .level import Level
from . import utils

def propose(agent):
    level=agent.current_level()
    if level.dungeon_number==Level.SOKOBAN or any(agent.last_observation['misc']):return None
    if agent.character.prop.blind or agent.character.prop.hallu or agent.character.prop.polymorph:return None
    # No tools or weapon swaps. Only positively identified passive eyes nearby.
    for m in agent.get_visible_monsters():
        if not agent.monster_tracker.peaceful_monster_mask[m[1],m[2]] and m[3].mname!='floating eye':return None
    dis=agent.bfs();origin=(int(agent.blstats.y),int(agent.blstats.x));candidates=[]
    # Deterministic cardinal route: Agent.path/go_to may randomize tie breaks
    # and choose a different shop-crossing route on execution. Proposals must
    # not consume controller RNG, and execute must follow the screened edge.
    allowed=(dis>=0)&utils.isin(level.objects,G.FLOOR,G.DOOR_OPENED,G.STAIR_UP,G.STAIR_DOWN)
    allowed &= ~level.shop & ~level.shop_interior
    if not allowed[origin]:return None
    parent={origin:None};queue=deque([origin])
    while queue:
        y,x=queue.popleft()
        for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
            p=(y+dy,x+dx)
            if 0<=p[0]<dis.shape[0]and 0<=p[1]<dis.shape[1]and allowed[p]and p not in parent:
                parent[p]=(y,x);queue.append(p)
    for by,bx in np.argwhere(utils.isin(agent.glyphs,G.BOULDER)):
        for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
            stand=(int(by-dy),int(bx-dx));dest=(int(by+dy),int(bx+dx));rock=(int(by),int(bx))
            if not all(0<=y<dis.shape[0]and 0<=x<dis.shape[1]for y,x in (stand,dest)):continue
            if stand not in parent or dis[rock]>=0 or level.objects[rock]not in G.FLOOR or level.objects[dest]not in G.FLOOR:continue
            if agent.glyphs[dest]in G.BOULDER or agent.monster_tracker.monster_mask[dest]:continue
            # Reject an already reachable destination: this is a boundary action.
            if dis[dest]>=0:continue
            route=[];p=stand
            while p!=origin:route.append(p);p=parent[p]
            route.reverse()
            if any((level.shop_interior[p] or level.shop[p]) for p in [rock,dest]):continue
            candidates.append(dict(step=int(agent.step_count),level=[int(v)for v in level.key()],origin=list(origin),stand=list(stand),rock=list(rock),dest=list(dest),distance=len(route),approach_next=list(route[0])if route else None))
    return min(candidates,key=lambda p:(p['distance'],p['rock'],p['dest']))if candidates else None

def execute(agent,proposal):
    """Rebind fresh proposal; one native approach step or one orthogonal push."""
    if proposal is None or int(agent.step_count)!=proposal.get('step'):return False
    current=propose(agent)
    if current!=proposal:return False
    if proposal['origin']!=proposal['stand']:
        agent.move(*proposal['approach_next'])
    else:
        agent.move(*proposal['rock'])
    return True
