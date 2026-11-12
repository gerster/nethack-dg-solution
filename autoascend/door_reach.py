"""Public door access for the solved Sokoban prize approach.

NetHack3.6.7 lock.c:633-669 uses cmd.c:5026-5042 get_adjacent_loc:
explicit OPEN accepts diagonal neighbors, unlike movement into a doorway.
dokick.c:838-846 likewise accepts the chosen adjacent direction.
"""
from nle import nethack as nh
from . import jf_config,utils
from .glyph import G


def diagonal_allowed(agent,level):
    if not jf_config.SOKO_DIAGONAL_DOORS or level.key()!=(4,1):return False
    obs=agent.last_observation
    return (obs is not None and not any(obs['misc'])
            and not int(obs['blstats'][nh.NLE_BL_CONDITION])
            and not utils.any_in(level.objects,G.TRAPS)
            and getattr(agent.env,'native_interface_enabled',False))


def neighbors(agent,level):
    # Preserve the original cardinal ordering and RNG consumption. Additional
    # known door targets are deterministic; never target a diagonal monster.
    y,x=int(agent.blstats.y),int(agent.blstats.x)
    result=list(agent.neighbors(y,x,diagonal=False))
    if diagonal_allowed(agent,level):
        h,w=agent.glyphs.shape
        result.extend((yy,xx)for yy in(y-1,y+1)for xx in(x-1,x+1)
                      if 0<=yy<h and 0<=xx<w and agent.glyphs[yy,xx]in G.DOOR_CLOSED)
    return result
