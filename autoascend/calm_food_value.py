"""Public food mechanics for Decision1, never utility ranking or eligibility.

NetHack3.6.7 eat.c:319-337 (base nutrition/race),1666 (corpse reqtime),
2673 (ordinary food delay). These are full-food base values, not guaranteed
remaining nutrition or actual action duration; no hidden oeaten/age lookup.
"""
import nle.nethack as nh
from .glyph import MON


def corpse_value(spec, agent):
    monster = MON.permonst(int(spec['species']) + nh.GLYPH_MON_OFF)
    y, x = int(spec['y']), int(spec['x'])
    distance = int(agent.bfs()[y, x])
    return dict(full_type_base_nutrition=int(monster.cnutrit),
                full_corpse_base_meal_duration=3+(int(monster.cwt)>>6),
                current_bfs_steps=distance,
                recorded_age_turns=int(agent.blstats.time)-int(spec['recorded_origin_turn']),
                uncertainty='Base values only. Actual remaining nutrition, native corpse age, rot and arrival availability UNKNOWN; route/eating can be interrupted. Intrinsic/cure value is separate, not scored by these numbers.')


def item_value(item):
    if item.is_corpse():
        monster = MON.permonst(int(item.monster_id)+nh.GLYPH_MON_OFF)
        nutrition, duration = int(monster.cnutrit), 3+(int(monster.cwt)>>6)
    elif item.is_food() and not item.is_glob() and item.object.name != 'tin':
        nutrition, duration = int(item.object.nutrition), int(item.object.delay)
    else:
        nutrition = duration = None
    value = dict(full_type_base_nutrition=nutrition,
                 full_type_base_meal_duration=duration,
                 remaining_nutrition='UNKNOWN',
                 uncertainty='Per full unit, not stack total or remaining partly eaten nutrition. Race/rot/curse/resume effects can change nutrition/duration. Tins/glob mass unsupported; opening/access and intrinsic/cure value are separate. No guaranteed hunger relief.')
    if item.is_food() and item.object.name == 'cram ration':
        value['normal_dwarf_full_unit_nutrition'] = 700
    return value
