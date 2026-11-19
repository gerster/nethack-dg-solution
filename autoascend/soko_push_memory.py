"""Share positively observed recovery pushes with BotHack's table memory.

BotHack sokoban.clj:395-409 records pushes independently of solver owner.
NetHack 3.6.7 hack.c:210-245 and do.c:204-227 consume the boulder when it
fills a trap. Ordinary pushes leave a boulder on the destination square.
"""
import re

import numpy as np
from nle import nethack as nh
from .glyph import G
from . import utils


FILLED_TRAP = re.compile(r'\bboulder (?:fills a pit|(?:falls into and |triggers and )?plugs a (?:hole|trap door))\b')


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
    """Record one boulder landing or one native trap fill from the bound push."""
    if attempt is None:
        return False
    agent = logic.agent
    level = agent.current_level()
    obs = agent.last_observation
    key = attempt['level']
    source, destination = attempt['source'], attempt['dest']
    if (tuple(map(int, level.key())) != key or agent.blstats.time < attempt['turn']
            or agent.step_count <= attempt['step'] or (agent.blstats.y, agent.blstats.x) != source
            or any(obs['misc']) or int(obs['blstats'][nh.NLE_BL_CONDITION])):
        return False

    before = attempt['boulders']
    after = utils.isin(agent.glyphs, G.BOULDER)
    if before.shape != after.shape:
        return False
    landed_boulder = after[destination]
    expected = before.copy()
    expected[source] = False
    expected[destination] = landed_boulder
    if not np.array_equal(after, expected):
        return False
    # The hero hides the source glyph. A disappearance without the engine's
    # fill message could be a squeeze or an apparent boulder revealing a mimic.
    if not landed_boulder and (agent.glyphs[destination] in G.TRAPS
                               or not FILLED_TRAP.search(getattr(agent, 'message', '') or '')):
        return False

    def tty(position):
        y, x = position
        return x, y + 1

    src, dest = tty(source), tty(destination)
    logic.__dict__.setdefault('_bh_moved', {}).setdefault(key, set()).add(src)
    landed = logic.__dict__.setdefault('_bh_landed', {}).setdefault(key, set())
    landed.discard(src)
    if landed_boulder:
        landed.add(dest)
    else:
        landed.discard(dest)
        if hasattr(level, 'soko_holes'):
            level.soko_holes.discard(destination)
        # Use the same ordering as BotHack's last fill, after the push itself.
        logic.__dict__.setdefault('_bh_last_fill', {})[key] = agent.blstats.time + 0.5
    pushed = logic.__dict__.setdefault('_bh_pushed', {}).setdefault(key, {})
    pushed[tty(attempt['stance'])] = attempt['turn']
    pushed[src] = attempt['turn']
    logic._bh_just_pushed = True
    result = 'shared table memory' if landed_boulder else 'shared table memory, trap filled'
    agent.log(f'SOKO confirmed recovery push {src}->{dest}: {result}')
    return True
