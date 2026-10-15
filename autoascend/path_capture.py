"""Opt-in bounded public-state routing evidence; no commands, BFS or RNG use."""
import json
import os
import math


def capture(agent, target, distance, failure_number):
    if failure_number not in (1, 2, 3, 4, 5, 100, 300, 500, 700, 900):
        return
    before = agent.rng.get_state()
    level = agent.current_level()
    pos = (int(agent.blstats.y), int(agent.blstats.x))
    observation = agent.last_observation
    rows = {
        'level_walkable': level.walkable,
        'bfs_walkable': agent._bfs_walkable,
        'bfs_diagonal': agent._bfs_walkable_diagonally,
        'distance': distance,
        'objects': level.objects,
        'peaceful': agent.monster_tracker.peaceful_monster_mask,
        'forbidden': level.forbidden,
        'forbidden_until': level.forbidden_until,
        'intact_doors': level.intact_doors,
    }
    record = dict(failure_number=failure_number, t=int(agent.blstats.time),
                  step=int(agent.step_count), level=[int(x) for x in level.key()],
                  origin=list(pos), target=[int(x) for x in target],
                  weight=int(agent.inventory.items.total_weight),
                  last_turn=int(agent._last_turn), trap_allow_turn=(int(agent._allow_walking_through_traps_turn)
                      if math.isfinite(agent._allow_walking_through_traps_turn) else str(agent._allow_walking_through_traps_turn)),
                  arrays={key: value.tolist() for key, value in rows.items()},
                  public_chars=observation['chars'].tolist())
    after = agent.rng.get_state()
    assert before[0] == after[0] and before[1].tobytes() == after[1].tobytes() and before[2:] == after[2:]
    record['rng_unchanged'] = True
    path = os.path.join(os.environ['JF_LOG_DIR'], f'path-scenes-{os.getpid()}.jsonl')
    with open(path, 'a') as stream:
        stream.write(json.dumps(record) + '\n')
