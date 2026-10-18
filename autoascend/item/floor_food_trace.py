"""Read-only public floor-food command ownership; never a policy input."""
import json
import re
import sys


def public_staple_look_name(message):
    from .hunger import STAPLES
    names = '|'.join(re.escape(n) for n in sorted(STAPLES, key=len, reverse=True))
    pattern = (r'You see here (?:an? |\d+ )?(?:(?:blessed|uncursed|cursed|partly eaten) )*'
               r'(' + names + r')s?(?=\s*(?:\(|\.))')
    match = re.search(pattern, message or '')
    return match[1] if match else None


def record(agent, action):
    message = agent.message or ''
    if 'You see here ' not in message or public_staple_look_name(message) is None:
        return
    b = agent.blstats
    inv = vars(agent.inventory)
    below = inv.get('items_below_me')
    callers = []
    frame = sys._getframe(1)
    for _ in range(16):
        if frame is None:
            break
        callers.append(dict(function=frame.f_code.co_name, line=frame.f_lineno,
                            file=frame.f_code.co_filename.rsplit('/autoascend/', 1)[-1]))
        frame = frame.f_back
    del frame
    row = dict(t=int(b.time), position=[int(b.y), int(b.x)],
               level=[int(b.dungeon_number), int(b.level_number)],
               action=getattr(action, 'name', str(action)), message=message,
               public_hp=[int(b.hitpoints), int(b.max_hitpoints)],
               public_hunger=int(b.hunger_state), public_burden=int(b.carrying_capacity),
               cached_floor=None if below is None else [dict(text=i.text, count=int(i.count),
                   shop_status=int(i.shop_status)) for i in below],
               callers=callers, scope='Existing public message/controller cache only; cache absence is UNKNOWN. No BFS, refresh, RNG or engine truth.')
    signature = (row['t'], tuple(row['position']), row['action'], message,
                 tuple((c['function'], c['line']) for c in callers))
    if signature == vars(agent).get('_floor_food_trace_signature'):
        return
    agent.log('FLOOR FOOD handoff ' + json.dumps(row, sort_keys=True))
    agent._floor_food_trace_signature = signature
