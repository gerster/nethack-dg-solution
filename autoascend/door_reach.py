"""Public door access for the solved Sokoban prize approach.

NetHack3.6.7 lock.c:633-669 uses cmd.c:5026-5042 get_adjacent_loc:
explicit OPEN accepts diagonal neighbors, unlike movement into a doorway.
dokick.c:838-846 likewise accepts the chosen adjacent direction.
"""
import json
from nle import nethack as nh
from . import jf_config,utils
from .command_protocol import at_command_boundary
from .glyph import G,Hunger


def zoo_entry_state(agent,door):
    """Fresh existing readiness conditions, only entering the known zoo gate.

    sokoban.des:525-529 (soko1-1) and its soko1-2 counterpart define the
    locked entrance separately from the prize closet doors. No restriction
    on opening closets from inside the zoo or leaving through its entrance.
    """
    if not(jf_config.SOKO_DIAGONAL_DOORS and jf_config.SOKO_ZOO_READY):return None
    level=agent.current_level()
    if level.key()!=(4,1) or utils.any_in(level.objects,G.TRAPS):return None
    logic=getattr(agent,'global_logic',None)
    tag=getattr(logic,'_bh_tags',{}).get((4,1))
    entry={'soko-4a':(16,49),'soko-4b':(15,49)}.get(tag)
    if tuple(door)!=entry or int(agent.blstats.x)<=entry[1]:return None
    bl=agent.blstats;waited=int(getattr(logic,'_zoo_wait',0))
    prayer=bool(agent.is_safe_to_pray(1000))
    health=bl.hitpoints>=0.95*bl.max_hitpoints
    exception=int(bl.hunger_state)>=Hunger.WEAK or waited>=1500
    return dict(ready=bool((health and prayer)or exception),turn=int(bl.time),
                hero=[int(bl.y),int(bl.x)],door=list(entry),hp=int(bl.hitpoints),
                hpmax=int(bl.max_hitpoints),prayer_safe=prayer,
                hunger=int(bl.hunger_state),wait_budget_used=waited,
                original_exception=bool(exception))


def zoo_entry_ready(agent,door):
    state=zoo_entry_state(agent,door)
    return state is None or state['ready']


def enforce_zoo_entry(agent,door,command):
    state=zoo_entry_state(agent,door)
    if state is None:return
    agent.log('SOKO ZOO entry_guard '+json.dumps(dict(state,command=command),sort_keys=True))
    if not state['ready']:
        from .exceptions import AgentPanic
        raise AgentPanic('Sokoban zoo entry readiness changed; defer door action')


def freshly_opened_zoo_gate(agent):
    """Return the clear, cardinal entrance for one immediate movement."""
    # lock.c:719-727 reports the successful open. hack.c:820-832
    # excludes diagonal movement through an intact doorway.
    if (agent.message or '').strip() != 'The door opens.':
        return None
    bl = agent.blstats
    gate = (int(bl.y), int(bl.x) - 1)
    state = zoo_entry_state(agent, gate)
    if (state is None or not state['ready'] or bl.prop_mask
            or bl.hunger_state >= Hunger.WEAK or bl.hitpoints * 20 < bl.max_hitpoints * 19
            or not getattr(agent.env, 'native_interface_enabled', False)
            or not at_command_boundary(agent)
            or agent.glyphs[gate] not in G.DOOR_OPENED or agent.monster_tracker.monster_mask[gate]
            or agent._hurt_recently() or agent.hostile_near(1)):
        return None
    return gate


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
                      if 0<=yy<h and 0<=xx<w and agent.glyphs[yy,xx]in G.DOOR_CLOSED
                      and zoo_entry_ready(agent,(yy,xx)))
    return result
