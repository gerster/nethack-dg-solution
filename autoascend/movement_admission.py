"""Read-only existing native movement vetoes, shared with intent admission.

RETREAT_REST is a bot recovery policy, not an engine rule or new threshold.
Only public HP, observed retreat history and known stair destinations are used.
"""
from . import jf_config


def retreat_rest_blocks(agent,direction,y,x):
    return bool(direction=='>' and jf_config.RETREAT_REST and
        agent.blstats.time-getattr(agent,'_last_retreat_t',-10**6)<jf_config.RETREAT_REST and
        agent.blstats.hitpoints<.95*agent.blstats.max_hitpoints and not agent.hostile_near(3) and
        (agent.current_level().stair_destination.get((y,x)) or (None,))[0]==
        getattr(agent,'_last_retreat_lv',None))
