"""Bounded combat withdrawals based on observed movement and routes."""

from ..command_protocol import at_command_boundary
from ..door_tools import close_door
from ..exceptions import RouteUnavailable
from ..floor_access import floor_access_blocker
from ..glyph import G, Hunger
from ..level import Level
from .monster_utils import has_active_attack, has_paralyzing_contact, is_monster_faster


def separation(first, second):
    return max(abs(first[0] - second[0]), abs(first[1] - second[1]))


def close_before_paralysis_contact(agent, pursuit_target, door):
    """Use the open door before a pursuit would step beside a paralyzing claw."""
    bl = agent.blstats
    level = agent.current_level()
    if (level.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES)
            or bl.prop_mask or agent.in_atom_operation or not at_command_boundary(agent)):
        return False
    here = bl.y, bl.x
    if agent.glyphs[door] not in G.DOOR_OPENED:
        return False
    walking = agent.walking_bfs()
    exits = [p for p in agent.neighbors(*here, shuffle=False) if walking[p] == 1]
    if exits != [door]:
        return False
    monsters = agent.get_visible_monsters()
    if not any((y, x) == pursuit_target and not has_active_attack(mon) for _, y, x, mon, _ in monsters):
        return False
    threats = [m for m in monsters if separation(here, m[1:3]) <= 2 and has_active_attack(m[3])]
    if len(threats) != 1:
        return False
    _, y, x, monster, _ = threats[0]
    if (y, x) != (2 * door[0] - here[0], 2 * door[1] - here[1]) or not has_paralyzing_contact(monster.mname):
        return False
    attempts = agent.__dict__.setdefault('_combat_door_close_attempts', set())
    binding = level.key(), door
    if binding in attempts:
        return False
    attempts.add(binding)
    # mhitu.c:1178-1192 can paralyze on contact. A monster opening the
    # door on its turn (monmove.c:1349-1366) can leave close_door false
    # even when the close command bought the hero the first swing.
    before = agent.step_count
    closed = close_door(agent, door)
    if agent.step_count != before:
        agent.log(f'COMBAT door close before paralysis contact at {tuple(map(int, door))}: closed_after={closed}')
        return True
    return False


def continue_combat_withdrawal(agent, action):
    """Return one legal step along an already observed upstairs route."""
    from escalation import has_ranged_attack

    previous = getattr(agent, '_combat_withdrawal_move', None)
    agent._combat_withdrawal_move = None
    bl = agent.blstats
    level = agent.current_level()
    here = bl.y, bl.x
    if (action[0] not in ('move', 'melee')
            or level.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES)
            or bl.hitpoints * 2 > bl.max_hitpoints or bl.hunger_state >= Hunger.WEAK
            or bl.prop_mask or bl.carrying_capacity or agent.character.prop.polymorph
            or agent.in_atom_operation or not at_command_boundary(agent) or floor_access_blocker(agent)
            or agent.global_logic.dive.shot_recently()
            or (agent.inventory.engraving_below_me or '').lower() == 'elbereth'):
        return None

    enemies = [m for m in agent.get_visible_monsters()
               if has_active_attack(m[3]) and separation(here, (m[1], m[2])) <= 4]
    if len(enemies) != 1:
        return None
    threat, = enemies
    _, y, x, mon, _ = threat
    enemy = y, x
    if not is_monster_faster(agent, threat) or has_ranged_attack(mon.mname):
        return None
    target = bl.y + action[1], bl.x + action[2]
    walking = agent.walking_bfs()
    gap = separation(here, enemy)

    def known_edge(point):
        return (walking[point] == 1 and level.was_on[point] and level.objects[point] not in G.TRAPS
                and not level.shop[point] and not level.shop_interior[point]
                and not agent.monster_tracker.monster_mask[point])

    # mon.c:639–672 lets a fast monster close the gap in one hero turn.
    # Bind the observed retreat to its next action and known landing.
    if action[0] == 'move':
        if gap > 1 and separation(target, enemy) > gap and known_edge(target):
            agent._combat_withdrawal_move = level.key(), bl.time, here, target, bl.hitpoints, mon.mname
        return None
    if previous is None or gap != 1 or target != enemy:
        return None
    prior_level, turn, origin, landing, hp, species = previous
    if (prior_level, turn + 1, landing, hp, species) != (level.key(), bl.time, here, bl.hitpoints, mon.mname):
        return None

    forward = [p for p in agent.neighbors(*here, shuffle=False)
               if p != origin and known_edge(p) and separation(p, enemy) > gap]
    if len(forward) != 1:
        return None
    stairs = [p for p, visited_link in level.get_stairs(up=True).items()
              if visited_link is not None and walking[p] > 0]
    if not stairs:
        return None
    upstairs = min(stairs, key=lambda p: (walking[p], p))
    step, = forward
    if agent.path(*here, *upstairs, walk_only=True)[1] == step:
        return step
    return None


def disengage_leprechaun(agent, dy, dx):
    level = agent.current_level()
    bl = agent.blstats
    origin = int(bl.y), int(bl.x)
    if (level.dungeon_number != Level.DUNGEONS_OF_DOOM
            or getattr(level, '_leprechaun_disengagement_attempted', False)
            or bl.hitpoints != bl.max_hitpoints):
        return False

    # The existing fight-stall history records positions after attempted
    # actions. Require actual alternation and another move to the same square.
    moves = agent._fight_moves[-6:]
    back = origin[0] + dy, origin[1] + dx
    if (len(moves) != 6 or moves[-1][0] - moves[0][0] > 8
            or [move[1:] for move in moves] != [(level.key(), back), (level.key(), origin)] * 3):
        return False

    start_hp = bl.hitpoints

    def threat_positions():
        b = agent.blstats
        if (agent.current_level() is not level or b.gold or b.prop_mask
                or b.hitpoints < start_hp or b.hunger_state >= Hunger.WEAK
                or b.carrying_capacity or agent.character.prop.polymorph
                or agent.in_atom_operation or not at_command_boundary(agent)
                or agent._hurt_recently(3) or agent.global_logic.dive.shot_recently()):
            return None
        position = int(b.y), int(b.x)
        hostiles = [(mon.mname, (int(y), int(x))) for _, y, x, mon, _ in agent.get_visible_monsters()
                    if has_active_attack(mon)]
        # Goldless leprechaun movement differs in monmove.c:574-579.
        # The damaging theft attack in mhitu.c:1320-1326 still needs space.
        if len(hostiles) > 1 or any(name != 'leprechaun' or separation(position, pos) < 3
                                    for name, pos in hostiles):
            return None
        return [pos for _, pos in hostiles]

    def step_toward(target, threats):
        position = int(agent.blstats.y), int(agent.blstats.x)
        if int(agent.walking_bfs()[target]) <= 0:
            return None
        step = agent.path(*position, *target, walk_only=True)[1]
        if (level.objects[step] in G.TRAPS
                or any(separation(step, pos) <= separation(position, pos) for pos in threats)):
            return None
        return step

    threats = threat_positions()
    if not threats:
        return False
    stairs = level.get_stairs(down=True)
    walking = agent.walking_bfs()
    target = next((pos for pos in sorted(stairs, key=lambda pos: (walking[pos], pos))
                   if walking[pos] > 0 and step_toward(pos, threats) is not None), None)
    if target is None:
        return False

    # Take one short withdrawal per floor. Native combat and strategy
    # reassess afterward instead of repeating this approach at the doorway.
    level._leprechaun_disengagement_attempted = True
    target = tuple(map(int, target))
    start_turn = int(bl.time)
    agent.log(f'LEPRECHAUN disengage start T{start_turn} at {origin} toward {target}')
    try:
        for _ in range(5):
            threats = threat_positions()
            if threats is None or target not in level.get_stairs(down=True):
                break
            step = step_toward(target, threats)
            if step is None:
                break
            agent.go_to(*target, max_steps=1, replan_on_blocker=True)
            if (agent.blstats.y, agent.blstats.x) != step:
                break
    except RouteUnavailable:
        pass
    finally:
        b = agent.blstats
        agent.log(f'LEPRECHAUN disengage end T{int(b.time)} at {(int(b.y), int(b.x))}, HP {int(b.hitpoints)}')
    return int(agent.blstats.time) != start_turn
