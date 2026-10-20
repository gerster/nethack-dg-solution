"""Versioned public-state sparse features. No outcomes, provenance or fitted vocabulary."""
import math
import re

VERSION = 'public_strategy_features_v1'


def vectorize(inputs):
    """Return named numeric features; missing observations never mean absent facts."""
    out = {}

    def number(name, value):
        valid = isinstance(value, (int, float)) and math.isfinite(value)
        out[name + '.known'] = float(valid)
        if valid:
            out[name] = float(value)

    def category(name, value):
        out[name + '.known'] = float(value is not None)
        if isinstance(value, (str, int)):
            out[name + '=' + str(value)] = 1.0

    def records(name, value):
        known = isinstance(value, list)
        out[name + '.known'] = float(known)
        if known:
            out[name + '.count'] = float(len(value))
        return value if known else []

    obs = inputs.get('observation') or {}
    hero = obs.get('hero') or {}
    for key in ('hp', 'hpmax', 'armor_class', 'gold', 'xl', 'time'):
        number('hero.' + key, hero.get(key))
    category('hero.hunger', hero.get('hunger'))
    hp, maximum = hero.get('hp'), hero.get('hpmax')
    if isinstance(hp, (int, float)) and isinstance(maximum, (int, float)) and maximum > 0:
        number('hero.hp_fraction', hp / maximum)
        number('hero.hp_missing', maximum - hp)
    else:
        number('hero.hp_fraction', None)
        number('hero.hp_missing', None)
    for key in ('depth', 'dungeon_number'):
        number('level.' + key, (obs.get('level') or {}).get(key))
    for key, value in (obs.get('readiness') or {}).items():
        if isinstance(value, bool):
            number('readiness.' + key, int(value))
    inv = records('inventory', obs.get('inventory'))
    for flag, phrase in [('wielded', '(weapon in hand)'), ('worn', '(being worn)'),
                         ('partly_eaten', 'partly eaten'), ('cursed_text', ' cursed '),
                         ('blessed_text', ' blessed ')]:
        out['inventory.' + flag + '_entries'] = float(sum(phrase in (' ' + i.get('text', '') + ' ') for i in inv))
    for kind in ('wand', 'potion', 'scroll', 'ring', 'amulet', 'corpse'):
        out['inventory.' + kind + '_entries'] = float(sum(bool(re.search(r'\b' + kind + r's?\b', i.get('text', ''))) for i in inv))
    ctx = obs.get('controller_public_context') or {}
    category('objective', ctx.get('current_bot_objective'))
    for key in ('confirmed_passive_intrinsics', 'confirmed_message_tracked_properties', 'known_worn_gear_properties'):
        # Sparse positive indicators only: omitted properties remain UNKNOWN.
        for value in records(key, ctx.get(key)):
            if isinstance(value, str):
                out[key + '.observed=' + value] = 1.0
    hunger = ctx.get('hunger_planning') or {}
    for key in ('prayer_gap', 'public_burden_category'):
        number('hunger.' + key, hunger.get(key))
    for key in ('bot_is_diving', 'last_prayer_failed', 'cooldown_observed_zero_since_last_prayer'):
        number('hunger.' + key, int(hunger[key]) if isinstance(hunger.get(key), bool) else None)
    foods = records('food', hunger.get('food'))
    # Object counts/base nutrition are not remaining nutrition or proof of edibility.
    for key in ('food_accessible', 'food_in_checked_bags', 'unchecked_or_locked_bags', 'charge_knowledge'):
        records(key, ctx.get(key))
    out['food.partly_eaten_entries'] = float(sum(f.get('partly_eaten') is True for f in foods))
    boundary = inputs.get('item_consultation_boundary') or {}
    for key in ('items', 'blocked_actions', 'preparation_opportunities'):
        rows = records('boundary.' + key, boundary.get(key))
        if key == 'items':
            for field in ('type', 'buc', 'charges', 'enchantment'):
                out['knowledge.missing_' + field + '_entries'] = float(sum(field in (r.get('missing') or []) for r in rows))
    actions = inputs.get('recorded_guard_approved_item_actions')
    for action in records('legacy_candidates', actions):
        verb = action.get('action')
        if isinstance(verb, str):
            name = 'legal_action.count=' + verb
            out[name] = out.get(name, 0.0) + 1
    offered = inputs.get('offered_actions')
    out['abstract_menu.count'] = float(len(offered)) if isinstance(offered, (dict, list)) else 0.0
    armors = records('armor_comparisons', ctx.get('public_armor_comparisons'))
    # Modern schema only. Old ac_delta_if_worn is sometimes absolute contribution.
    gains = [a['ac_delta_if_worn'] for a in armors if 'ac_contribution' in a
             and a.get('replacement_unknown') is False and a.get('ac_estimate_assumes_plus_zero') is False
             and isinstance(a.get('ac_delta_if_worn'), (int, float)) and a.get('worn') is False]
    number('armor.best_recorded_exact_delta', min(gains) if gains else None)
    for key in ('map', 'monsters', 'targets', 'summary'):
        out['coverage.' + key + '_recorded'] = float(obs.get(key) is not None and obs.get(key) != {})
    return out
