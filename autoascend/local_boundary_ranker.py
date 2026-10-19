"""Provisional source-reviewed boundary preference; exact public-context support.
No runtime hook, API, seed/outcome features or fallback-policy replacement.
"""
import math
FACTS=('hp_fraction','hunger','xl','ac','reachable_cells','approach_distance',
       'main_pack_food_units','main_pack_food_known','stored_food_known',
       'cached_corpse_current_presence_known')


def context(facts):
    # Search counts and cached corpse locations are not edible-food evidence.
    for key in ('main_pack_food_known','stored_food_known','cached_corpse_current_presence_known'):
        if type(facts[key]) is not bool:raise ValueError('Unknown public knowledge flag')
    values=[facts[k] for k in FACTS]
    if any(type(v) not in (bool,int,float) or not math.isfinite(float(v)) for v in values):
        raise ValueError('Missing/nonfinite public fact')
    return values


def choose(model,menu):
    try:
        if menu['schema']!=1 or set(menu['legal_actions'])!={'continue_bot','boundary_push'}:
            return None
        if model['schema']!=1 or model['facts']!=list(FACTS):return None
        if context(menu['facts']) not in model['supported_contexts']:return None
        weight=model['push_minus_continue']
        if not math.isfinite(weight) or weight<=model['minimum_margin']:return None
        return 'boundary_push'
    except (KeyError,TypeError,ValueError):return None
