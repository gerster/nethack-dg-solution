"""Public ordinary-dungeon boundary push capability, no automatic policy hook.

Port-first: BotHack pathing.clj:518-540. Native push: hack.c moverock.
A candidate is not evidence of food, safety of unknown cells, or prize value.
"""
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
    for by,bx in np.argwhere(utils.isin(agent.glyphs,G.BOULDER)):
        for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
            stand=(int(by-dy),int(bx-dx));dest=(int(by+dy),int(bx+dx));rock=(int(by),int(bx))
            if not all(0<=y<dis.shape[0]and 0<=x<dis.shape[1]for y,x in (stand,dest)):continue
            if dis[stand]<0 or dis[rock]>=0 or level.objects[rock]not in G.FLOOR or level.objects[dest]not in G.FLOOR:continue
            if agent.glyphs[dest]in G.BOULDER or agent.monster_tracker.monster_mask[dest]:continue
            # Reject an already reachable destination: this is a boundary action.
            if dis[dest]>=0:continue
            route=list(agent.path(*origin,*stand,dis=dis)) if stand!=origin else []
            if any((level.shop_interior[p] or level.shop[p]) for p in [origin,rock,dest,stand]+route):continue
            candidates.append(dict(step=int(agent.step_count),level=[int(v)for v in level.key()],origin=list(origin),stand=list(stand),rock=list(rock),dest=list(dest),distance=int(dis[stand])))
    return min(candidates,key=lambda p:(p['distance'],p['rock'],p['dest']))if candidates else None

def execute(agent,proposal):
    """Rebind fresh proposal; one native approach step or one orthogonal push."""
    if proposal is None or int(agent.step_count)!=proposal.get('step'):return False
    current=propose(agent)
    if current!=proposal:return False
    if proposal['origin']!=proposal['stand']:
        agent.go_to(*proposal['stand'],max_steps=1)
    else:
        agent.move(*proposal['rock'])
    return True
