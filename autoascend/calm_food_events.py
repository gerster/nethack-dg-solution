"""Public underfoot meal availability; an event requests arbitration, never eating."""
import json


def underfoot_events(agent, available):
    events = set()
    level = tuple(map(int, agent.current_level().key()))
    position = (int(agent.blstats.y), int(agent.blstats.x))
    below = agent.inventory.items_below_me or []
    for name, (description, _) in available.items():
        if not name.startswith('meal_'):
            continue
        try:
            spec = json.loads(description)
        except (TypeError, ValueError):
            continue
        if tuple(spec.get('level', ())) != level:
            continue
        if spec.get('kind') == 'corpse':
            if (spec.get('y'), spec.get('x')) != position:
                continue
            matches = [i for i in below if i.is_corpse()
                       and i.monster_id == spec.get('species') and i.count == 1]
            if matches:
                events.add((level, position, 'corpse', spec['species'],
                            spec['recorded_origin_turn'], matches[0].text))
        elif spec.get('kind') == 'staple':
            index = spec.get('index')
            if isinstance(index, int) and 0 <= index < len(below):
                item = below[index]
                if item.text == spec.get('text') and item.count == spec.get('count'):
                    events.add((level, position, 'staple', item.text, int(item.count)))
    return frozenset(events)
