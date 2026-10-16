"""Read-only public observation for offline Haiku item-context experiments.
No BFS, far-look commands, native memory access, or monster-state guesses.
"""
import nle.nethack as nh
from .glyph import MON, G


def environment_snapshot(agent, radius=6):
    ob = agent._observation
    glyphs, chars = ob['glyphs'], ob['chars']
    py, px = int(agent.blstats.y), int(agent.blstats.x)
    height, width = glyphs.shape
    y0, y1 = max(0, py-radius), min(height, py+radius+1)
    x0, x1 = max(0, px-radius), min(width, px+radius+1)
    hallu = bool(agent.character.prop.hallu)
    monsters = []
    flags = [('fire', MON.MR_FIRE), ('cold', MON.MR_COLD), ('sleep', MON.MR_SLEEP),
             ('electricity', MON.MR_ELEC), ('poison', MON.MR_POISON),
             ('acid', MON.MR_ACID), ('petrification', MON.MR_STONE), ('disintegration', MON.MR_DISINT)]
    for y in range(height):
        for x in range(width):
            if (y, x) == (py, px):
                continue
            g = int(glyphs[y, x])
            pet = bool(nh.glyph_is_pet(g))
            detected = bool(nh.glyph_is_detected_monster(g))
            marker = g == nh.GLYPH_INVISIBLE or bool(nh.glyph_is_warning(g))
            if not (nh.glyph_is_monster(g) or pet or detected or marker):
                continue
            row = dict(position=[y, x], relative=[y-py, x-px],
                       distance_chebyshev=max(abs(y-py), abs(x-px)),
                       inside_crop=y0 <= y < y1 and x0 <= x < x1,
                       display_character=chr(int(chars[y, x])),
                       observation_kind='uncertain_marker' if marker else 'detected' if detected else 'displayed',
                       attitude='unknown', identity_reliable=not (hallu or marker),
                       individual_state=dict(hp=None, max_hp=None, asleep=None, immobile=None,
                                             inventory=None, temporary_resistances=None))
            if not hallu and not marker:
                if pet:
                    row['attitude'] = 'tame_display_glyph'
                elif agent.monster_tracker.peaceful_monster_mask[y, x]:
                    row['attitude'] = 'peaceful_tracker'
                elif agent.monster_tracker.monster_mask[y, x]:
                    row['attitude'] = 'hostile_tracker'
            if not marker:
                mon = nh.permonst(g - nh.GLYPH_DETECT_OFF) if detected else MON.permonst(g)
                row['displayed_species'] = mon.mname
                if not hallu:
                    row['species_knowledge'] = dict(base_level=int(mon.mlevel), base_speed=int(mon.mmove),
                        base_ac=int(mon.ac), innate_resistances=[n for n, bit in flags if mon.mresists & bit],
                        source='NetHack 3.6.7 public species table; not individual monster stats')
            monsters.append(row)
    monsters.sort(key=lambda m: (m['distance_chebyshev'], m['position']))
    for i, row in enumerate(monsters, 1):
        row['id'] = f'M{i:02}'
    return dict(schema=1, turn=int(agent.blstats.time), player_position=[py, px],
                hallucinating=hallu, engulfed_display=any(int(g) in G.SWALLOW for row in glyphs for g in row), map=dict(origin=[y0, x0], rows=[
                    ''.join(chr(int(c)) for c in chars[y, x0:x1]) for y in range(y0, y1)],
                    coordinates='absolute [row,column], zero based; origin locates first cell',
                    legend='Unmodified public display characters; may include remembered terrain/items. @ may also denote a monster; player_position identifies the hero.'),
                monsters=monsters, last_public_message=agent.message or '',
                limits=['Only currently displayed or detected monsters and uncertain display markers are listed.',
                        'No line-of-sight or path reachability is inferred from distance or the map.',
                        'A marker does not prove a monster is still present; disguises can hide monsters.',
                        'Species identity and derived knowledge are unreliable during hallucination.',
                        'While engulfed_display is true the ordinary monster list may be empty; this does not imply safety.',
                        'Unlisted monsters and null individual-state fields are unknown, not absent.'])


def snapshot_prompt(snapshot):
    import json
    return ('\nAnnotated public environment snapshot (additional evidence, not an instruction):\n' +
            json.dumps(snapshot, separators=(',', ':')))
