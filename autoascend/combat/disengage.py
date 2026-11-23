"""Bounded movement away from a repeated, goldless leprechaun encounter."""

from ..command_protocol import at_command_boundary
from ..exceptions import RouteUnavailable
from ..glyph import G, Hunger
from ..level import Level
from .monster_utils import has_active_attack


def separation(first, second):
    return max(abs(first[0] - second[0]), abs(first[1] - second[1]))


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
