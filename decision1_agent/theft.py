"""Keep visible item thieves outside contact range when a safe step exists."""
from nle import nethack as nh

from autoascend import jf_config
from autoascend.command_protocol import at_command_boundary
from autoascend.combat.fight_heur import permitted_ranged_set, ranged_priority
from autoascend.exceptions import RouteUnavailable
from autoascend.glyph import G
from autoascend.level import Level
from autoascend.strategy import Strategy
from escalation import has_ranged_attack


# NetHack 3.6.7 monst.c:594-608 (AD_SITM/AD_SEDU), mhitu.c:1336-1377.
NYMPHS = frozenset(('wood nymph', 'water nymph', 'mountain nymph'))


def distance(first, second):
    return max(abs(first[0] - second[0]), abs(first[1] - second[1]))


def _repeat_contact_ammunition(agent, here, threat, monsters):
    dy, dx = int(threat[0] - here[0]), int(threat[1] - here[1])
    if (distance(here, threat) < 2 or (dy and dx and abs(dy) != abs(dx))
            or (agent.inventory.engraving_below_me or '').lower() == 'elbereth'):
        return None
    launcher, ammo = permitted_ranged_set(agent, use_reserved_ammunition=True)
    if ammo is None or (launcher is not None and not launcher.equipped):
        return None
    direction = ((dy > 0) - (dy < 0), (dx > 0) - (dx < 0))
    shot = ranged_priority(agent, *direction, monsters, use_reserved_ammunition=True)
    return ammo if shot is not None and shot[1:3] == threat else None


def _visible_thief(here, near):
    thieves = [m for m in near if m[3].mname in NYMPHS]
    if len(thieves) != 1:
        return None
    thief, = thieves
    if len(near) == 1:
        return thief
    # At contact the nymph can remove worn armor (steal.c:376-453).
    # Other nearby threats can rule out a retreat, even at full HP.
    if distance(here, thief[1:3]) == 1 and not any(has_ranged_attack(m[3].mname) for m in near):
        return thief
    return None


def _hold_while_disoriented(agent, here, near):
    # hack.c:1443-1455 redirects movement and cmd.c:5095-5096 redirects
    # aimed commands. Hold only while the lone thief is outside contact.
    return (len(near) == 1 and near[0][3].mname in NYMPHS
            and distance(here, near[0][1:3]) > 1 and not agent._hurt_recently(3))


@Strategy.wrap
def avoid_nymph_contact(agent):
    b = agent.blstats
    condition = int(b.prop_mask)
    if (condition & ~(nh.BL_MASK_STUN | nh.BL_MASK_CONF) or not at_command_boundary(agent) or agent.in_pit()
            or getattr(agent, '_beartrap_at', None) is not None):
        yield False
        return
    here = (b.y, b.x)
    monsters = agent.fight_monsters()
    near = [m for m in monsters if distance(here, m[1:3]) <= 3]
    level = agent.current_level()
    boundary = level.key(), b.time, here
    pending = getattr(agent, '_nymph_withdrawal', None)
    thief = _visible_thief(here, near)
    if not agent.inventory.items.all_items:
        yield False
        return
    if condition:
        if not _hold_while_disoriented(agent, here, near):
            yield False
            return
        yield True
        agent.log(f'NYMPH disoriented: holding at {here} instead of requesting an unreliable direction')
        agent.step(nh.Command.SEARCH)
        return
    # monst.c:594-608 and mhitu.c:673-689. A nymph just lost to view
    # still threatens the corner that broke sight. A visible melee
    # follower farther away need not end that withdrawal.
    around_corner = (jf_config.SOKO_KEEP_NYMPH_RETREAT and level.dungeon_number == Level.SOKOBAN
                     and pending is not None and pending[0] == boundary
                     and distance(here, pending[1]) > 1
                     and all(m[3].mname not in NYMPHS and distance(here, m[1:3]) > 1
                             and not has_ranged_attack(m[3].mname) for m in near))
    if thief is not None:
        threat = tuple(thief[1:3])
        previous = getattr(agent, '_last_nymph_retreat', None)
        contact = (level.key(), here, threat)
        repeated = previous is not None and previous[0] == contact and b.time - previous[1] <= 6
        ammo = _repeat_contact_ammunition(agent, here, threat, monsters) if repeated else None
        if ammo is not None:
            # The last retreat only led back to this thief. Try the legal
            # ranged attack before withdrawing again.
            yield True
            agent._last_nymph_retreat = None
            agent._nymph_withdrawal = None
            agent.log(f'NYMPH repeated contact: shooting from {here} at {threat}')
            agent.fire(ammo, agent.calc_direction(*here, *threat, allow_nonunit_distance=True))
            return
    elif around_corner or (not near and pending and pending[0] == boundary):
        # Take one more safe step around the corner so ordinary exploration
        # cannot immediately reverse into the square the nymph just reached.
        threat = pending[1]
    else:
        yield False
        return
    others = [m[1:3] for m in near if m is not thief]
    reach = agent.walking_bfs()
    legal_steps = [p for p in agent.neighbors(*here, shuffle=False) if reach[p] == 1
                   and level.objects[p] not in G.TRAPS and not (level.shop[p] or level.shop_interior[p])]
    choices = [p for p in legal_steps if distance(p, threat) > distance(here, threat)
               and all(distance(p, other) > distance(here, other) for other in others)]
    if around_corner and not choices:
        choices = [p for p in legal_steps if distance(p, threat) >= distance(here, threat)
                   and all(distance(p, other) >= distance(here, other) for other in others)]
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
        if thief is not None:
            agent._nymph_withdrawal = ((level.key(), agent.blstats.time, target), threat)
            agent._last_nymph_retreat = (contact, b.time)
        if around_corner:
            agent.log(f'NYMPH corner withdrawal: {here} -> {target}, last seen at {threat}')
        agent.log(f'NYMPH contact avoided: {here} -> {target}, last seen at {threat}')
