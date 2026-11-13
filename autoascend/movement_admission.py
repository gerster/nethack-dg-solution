"""Read-only existing native movement vetoes, shared with intent admission.

RETREAT_REST is a bot recovery policy, not an engine rule or new threshold.
Only public HP, observed retreat history and known stair destinations are used.
"""
from . import jf_config


def public_pet_refusal(before, after, message, command_boundary):
    """uhitm.c:365-377: refused pet displacement is a normal native outcome.

    Require the observed pet, unchanged origin/level, fresh exact message and
    normal command/condition state. Other move mismatches remain panics.
    """
    import nle.nethack as nh
    return bool(command_boundary and before['condition'] == after['condition'] == 0
                and before['level'] == after['level']
                and before['position'] == after['position']
                and nh.glyph_is_pet(before['target_glyph'])
                and message.startswith('You stop.')
                and message.rstrip().endswith(' is in the way!'))


def retreat_rest_blocks(agent,direction,y,x):
    return bool(direction=='>' and jf_config.RETREAT_REST and
        agent.blstats.time-getattr(agent,'_last_retreat_t',-10**6)<jf_config.RETREAT_REST and
        agent.blstats.hitpoints<.95*agent.blstats.max_hitpoints and not agent.hostile_near(3) and
        (agent.current_level().stair_destination.get((y,x)) or (None,))[0]==
        getattr(agent,'_last_retreat_lv',None))


def public_involuntary_displacement(before, after, command_boundary):
    """allmain.c:240-251: known Teleportation may move after a normal turn.

    Classify only a distant same-level displacement with previously observed
    teleportitis; not proof of the hidden cause. Other mismatches still panic.
    """
    return bool(command_boundary and before.get('teleportitis') is True
                and before['condition'] == after['condition'] == 0
                and before['level'] == after['level']
                and after['t'] > before['t']
                and max(abs(a-b) for a,b in zip(before['position'],after['position'])) > 1)
