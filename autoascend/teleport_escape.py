"""Bounded controlled escape selection from public map observations only.

teleport.c:519-530: ESC aborts, whereas a valid getpos destination moves us.
No guarantee about unseen monsters/traps; native teleport legality is authoritative.
"""
import numpy as np
from nle.nethack import actions as A
from .glyph import G


def destination(agent):
    from nle import nethack as nh
    condition = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION])
    # Callers already handle blindness/confusion; never plan from hallucinated map.
    if condition & (nh.BL_MASK_HALLU | nh.BL_MASK_BLIND | nh.BL_MASK_CONF | nh.BL_MASK_STUN):
        return None
    level = agent.current_level()
    y0, x0 = int(agent.blstats.y), int(agent.blstats.x)
    monsters = [(int(m[1]), int(m[2])) for m in agent.get_visible_monsters()]
    candidates = []
    for y, x in zip(*np.isin(agent.glyphs, list(G.FLOOR)).nonzero()):
        y, x = int(y), int(x)
        distance = max(abs(y-y0), abs(x-x0))
        if distance < 4 or level.objects[y, x] in G.TRAPS or level.shop[y, x] or level.shop_interior[y, x]:
            continue
        clearance = min((max(abs(y-my), abs(x-mx)) for my, mx in monsters), default=80)
        if clearance < 4:
            continue
        # Prefer separation and a different ray line from currently seen actors.
        ray_lines = sum(y == my or x == mx or abs(y-my) == abs(x-mx) for my, mx in monsters)
        candidates.append(((clearance, -ray_lines, distance, -y, -x), (y, x)))
    return max(candidates)[1] if candidates else None


def resolve(agent, target):
    """Own only this witnessed teleport getpos; queued macro keys cannot enter it."""
    agent._controlled_teleport_after_more = False
    agent._escape_teleport_resolving = True
    try:
        if agent.last_observation['misc'][2]:
            agent.step(A.MiscAction.MORE)
        for _ in range(85):
            y, x = (int(v) for v in agent.cursor_pos)
            if not (0 <= y < 21 and 1 <= x < 80):
                break
            if (y, x) == target:
                agent.direction('.')
                agent.log(f'CONTROLLED ESCAPE selected public destination {target}')
                return
            dy, dx = int(np.sign(target[0]-y)), int(np.sign(target[1]-x))
            agent.direction(agent.calc_direction(y, x, y+dy, x+dx))
        agent.log('CONTROLLED ESCAPE cursor bound failed; canceled')
        agent.step(A.Command.ESC)
    finally:
        agent._escape_teleport_resolving = False
