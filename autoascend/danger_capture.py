"""Opt-in offline evaluation capture. Public state only; never calls an LLM.

Invoked under Agent.disallow_step_calling after inventory refresh. No native
commands, pathfinding, policy changes, or hidden monster memory are permitted.
"""
import hashlib
import json
import os
import nle.nethack as nh


def capture(agent):
    from .haiku_items import HaikuItems, cached_system
    from .public_snapshot import environment_snapshot
    if agent.in_atom_operation or agent.character.prop.hallu:
        return
    seen = agent.__dict__.setdefault('_danger_capture_seen', set())
    if len(seen) >= 80:
        return
    scene = environment_snapshot(agent)
    threats = [m for m in scene['monsters'] if m['attitude'] == 'hostile_tracker'
               and m['distance_chebyshev'] <= 6
               and m.get('species_knowledge', {}).get('base_level', 0) >= 5]
    if not threats:
        return
    bl = agent.blstats
    signature = (tuple(sorted(m['displayed_species'] for m in threats)),
                 int(4 * bl.hitpoints / max(1, bl.max_hitpoints)), int(bl.time) // 300)
    if signature in seen:
        return
    brain = HaikuItems(agent)
    before = agent.rng.get_state()
    inv = brain._inv()
    menu = brain._candidate_actions()
    after = agent.rng.get_state()
    assert before[0] == after[0] and before[1].tobytes() == after[1].tobytes() and before[2:] == after[2:]
    # Freeze only encounters with actual identified consumable/defense options.
    useful = [a for a in menu if a['action'] in ('quaff', 'read', 'put_on')]
    if not useful:
        return
    prompt = (f'Dlvl {bl.depth} (dungeon {agent.current_level().dungeon_number}), '
              f'XL {bl.experience_level}, HP {bl.hitpoints}/{bl.max_hitpoints}, '
              f'AC {bl.armor_class}, hunger state {bl.hunger_state}, turn {bl.time}.\n'
              f'Condition bitmask {int(agent.last_observation["blstats"][nh.NLE_BL_CONDITION])}.\nInventory:\n'
              + '\n'.join(f'{letter} - {text}' for letter, text in inv)
              + '\nPublic strategic context: ' + json.dumps(brain._strategic_context())
              + '\nGuard-approved candidate actions: ' + json.dumps(menu))
    seen.add(signature)
    record = dict(t=int(bl.time), hp=int(bl.hitpoints), hpmax=int(bl.max_hitpoints),
                  prompt=prompt, environment_snapshot=scene, menu=menu,
                  system_sha256=hashlib.sha256(cached_system().encode()).hexdigest(),
                  rng_unchanged=True, live_haiku=False)
    path = os.path.join(os.environ['JF_LOG_DIR'], f'danger-scenes-{os.getpid()}.jsonl')
    with open(path, 'a') as stream:
        stream.write(json.dumps(record) + '\n')
