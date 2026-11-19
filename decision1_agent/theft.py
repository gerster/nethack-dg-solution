"""Keep visible item thieves outside contact range when a safe step exists."""
from autoascend.command_protocol import at_command_boundary
from autoascend.exceptions import RouteUnavailable
from autoascend.glyph import G
from autoascend.strategy import Strategy


# NetHack 3.6.7 monst.c:594-608 (AD_SITM/AD_SEDU), mhitu.c:1336-1377.
NYMPHS = frozenset(('wood nymph', 'water nymph', 'mountain nymph'))


def distance(first, second):
    return max(abs(first[0] - second[0]), abs(first[1] - second[1]))


@Strategy.wrap
def avoid_nymph_contact(agent):
    b = agent.blstats
    if (b.prop_mask or not at_command_boundary(agent) or agent.in_pit()
            or getattr(agent, '_beartrap_at', None) is not None):
        yield False
        return
    here = (b.y, b.x)
    near = [m for m in agent.fight_monsters() if distance(here, m[1:3]) <= 3]
    level = agent.current_level()
    boundary = level.key(), b.time, here
    pending = getattr(agent, '_nymph_withdrawal', None)
    visible_thief = len(near) == 1 and near[0][3].mname in NYMPHS
    if not agent.inventory.items.all_items:
        yield False
        return
    if visible_thief:
        threat = tuple(near[0][1:3])
    elif not near and pending and pending[0] == boundary:
        # Take one more safe step around the corner so ordinary exploration
        # cannot immediately reverse into the square the nymph just reached.
        threat = pending[1]
    else:
        yield False
        return
    reach = agent.walking_bfs()
    choices = [p for p in agent.neighbors(*here, shuffle=False) if reach[p] == 1
               and distance(p, threat) > distance(here, threat)
               and level.objects[p] not in G.TRAPS and not (level.shop[p] or level.shop_interior[p])]
    if not choices:
        yield False
        return
    target = max(choices, key=lambda p: (distance(p, threat), abs(p[0] - threat[0]) + abs(p[1] - threat[1])))
    yield True
    agent._nymph_withdrawal = None
    try:
        agent.go_to(*target, max_steps=1, replan_on_blocker=True)
    except RouteUnavailable:
        return
    if (agent.blstats.y, agent.blstats.x) == target and agent.current_level().key() == level.key():
        if visible_thief:
            agent._nymph_withdrawal = ((level.key(), agent.blstats.time, target), threat)
        agent.log(f'NYMPH contact avoided: {here} -> {target}, last seen at {threat}')
