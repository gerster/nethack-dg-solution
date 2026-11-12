"""Share positively observed recovery pushes with BotHack's table memory.

BotHack sokoban.clj:395-409 records pushes independently of solver owner.
NetHack3.6.7 hack.c:105-143,300-325 moves a real boulder orthogonally;
uhitm.c:150-178 instead reveals a contacted mimic. No identity from glyph alone.
"""
import numpy as np
from nle import nethack as nh
from .glyph import G
from . import utils


def real_boulders(glyph_b, initial, moved, landed):
    """The existing table classifier, shared with recorded-state controls."""
    return set(glyph_b)&((set(map(tuple,initial))-moved)|landed) if initial else set(glyph_b)


def capture(agent, stance, delta):
    """Bind a normal public push attempt, without any observation refresh."""
    y,x=map(int,stance);dy,dx=map(int,delta)
    if abs(dy)+abs(dx)!=1 or (agent.blstats.y,agent.blstats.x)!=(y,x):return None
    obs=agent.last_observation
    if any(obs['misc']) or int(obs['blstats'][nh.NLE_BL_CONDITION]):return None
    source=(y+dy,x+dx);dest=(y+2*dy,x+2*dx);shape=agent.glyphs.shape
    if not all(0<=p[0]<shape[0] and 0<=p[1]<shape[1] for p in (source,dest)):return None
    b=utils.isin(agent.glyphs,G.BOULDER)
    if not b[source] or b[dest]:return None
    return dict(level=tuple(map(int,agent.current_level().key())),turn=int(agent.blstats.time),step=int(agent.step_count),
                stance=(y,x),source=source,dest=dest,boulders=b.copy())


def confirm(logic, attempt):
    """Publish only an exact observed displacement, never a refused push."""
    if attempt is None:return False
    a=logic.agent;obs=a.last_observation;key=attempt['level']
    if (tuple(map(int,a.current_level().key()))!=key or int(a.blstats.time)<attempt['turn']
            or int(a.step_count)<=attempt['step']
            or (a.blstats.y,a.blstats.x)!=attempt['source'] or any(obs['misc'])
            or int(obs['blstats'][nh.NLE_BL_CONDITION])):return False
    before=attempt['boulders'];after=utils.isin(a.glyphs,G.BOULDER)
    if before.shape!=after.shape:return False
    expected=before.copy();expected[attempt['source']]=False;expected[attempt['dest']]=True
    if not np.array_equal(after,expected):return False
    tty=lambda p:(int(p[1]),int(p[0])+1)
    src,dest=tty(attempt['source']),tty(attempt['dest'])
    logic.__dict__.setdefault('_bh_moved',{}).setdefault(key,set()).add(src)
    landed=logic.__dict__.setdefault('_bh_landed',{}).setdefault(key,set())
    landed.discard(src);landed.add(dest)
    pushed=logic.__dict__.setdefault('_bh_pushed',{}).setdefault(key,{})
    pushed[tty(attempt['stance'])]=attempt['turn'];pushed[src]=attempt['turn']
    logic._bh_just_pushed=True
    a.log(f'SOKO confirmed recovery push {src}->{dest}: shared table memory')
    return True
