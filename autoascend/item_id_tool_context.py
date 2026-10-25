"""Bounded public excavation messages, not inferred bot intent or occupations.

NetHack3.6.7 dig.c:612,645 prints distinct pit/hole observations. A tool
remaining wielded after either does not prove work is still pending.
"""
from copy import deepcopy
from nle import nethack as nh


def observe(agent, observation):
    message = bytes(observation['message']).split(b'\0', 1)[0].decode('latin1')
    if not any(text in message.lower() for text in
               ('digging', 'you dig a pit', 'you dig a hole', 'you fall through')):
        return
    stats = observation['blstats']
    row = {'observed_turn': int(stats[nh.NLE_BL_TIME]),
           'level': [int(stats[nh.NLE_BL_DNUM]), int(stats[nh.NLE_BL_DLEVEL])],
           'position_yx': [int(stats[nh.NLE_BL_Y]), int(stats[nh.NLE_BL_X])],
           'message': message}
    rows = getattr(agent, '_inventory_tool_observations', [])
    if not rows or rows[-1] != row:
        agent._inventory_tool_observations = (rows + [row])[-8:]


def context(agent):
    return deepcopy(getattr(agent, '_inventory_tool_observations', []))
