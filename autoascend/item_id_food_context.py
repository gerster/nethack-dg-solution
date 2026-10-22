"""Current offered-food source facts, not ranking or measured engine state.

NetHack3.6.7 eat.c:316-339; objects.c:777-779. Full-unit base weight is
not a partial item's current weight; nominal nutrition is not actual intake.
"""


def normal_race_name(character):
    """Use the player-visible parsed race only for an unpolymorphed hero."""
    from .character import Character
    if character is None or character.prop.polymorph:
        return None
    return {Character.HUMAN: 'human', Character.DWARF: 'dwarf',
            Character.ELF: 'elf', Character.GNOME: 'gnome',
            Character.ORC: 'orc'}.get(character.race)


def enrich_food(packet, public_normal_race):
    if public_normal_race not in ('human', 'dwarf', 'elf', 'gnome', 'orc'):
        return packet
    from nle import nethack as nh
    from . import objects as O
    from .item.hunger import STAPLES
    items = {i['ref']: i for i in packet['items']}
    for key, action in packet['legal_actions'].items():
        if action['action'] != 'eat':
            continue
        target = items.get(action['letter'], {})
        name = target.get('known_type')
        if name not in STAPLES:
            continue
        row = packet['decision_context']['actions'][key]
        if 'partly eaten' in target.get('text', ''):
            # eat.c:2697-2718: a resumed meal uses its remainder,
            # not the recipe's full nutrition. Public text gives no portion size.
            row.pop('full_unit_food_facts', None)
            row['remaining_portion_facts'] = dict(
                partly_eaten=True, remaining_nutrition_known=False,
                remaining_weight_known=False,
                limits='Remaining portion is unknown. Do not describe it as a full or substantial meal, or promise the full-type nutrition or burden relief. A resumed meal may still be useful; execution can reveal whether further food is needed.')
            continue
        obj = O.from_name(name, nh.FOOD_CLASS)
        base = int(obj.nutrition)
        nominal = base
        if name == 'cram ration' and public_normal_race == 'dwarf':
            nominal += base // 6
        elif name == 'lembas wafer' and public_normal_race == 'elf':
            nominal += base // 4
        elif name == 'lembas wafer' and public_normal_race == 'orc':
            nominal -= base // 4
        packet['decision_context']['actions'][key]['full_unit_food_facts'] = dict(
            source_base_nutrition=base,
            nominal_nutrition_for_current_normal_race=nominal,
            public_normal_race=public_normal_race,
            source_base_weight=int(obj.wt),
            applies_to='one full unit; not the measured remaining quantity of a partly eaten meal',
            limits='Nominal nutrition is not guaranteed intake: rotten food, interruption and extra nutrition drains are not resolved here. Weight is the full-type base, not measured current stack/partial weight or a guaranteed burden-band change.')
    return packet
