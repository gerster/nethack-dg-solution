"""Item-bound public action encoder. Letter IDs are joins, never model features."""
import re
from .strategy_features import vectorize
VERSION = 'public_strategy_action_features_v1'


def candidates(inputs):
    menu = inputs.get('offered_actions') or {}
    for key, action in menu.items():
        yield key, action
    for index, action in enumerate(inputs.get('recorded_guard_approved_item_actions') or []):
        yield 'legacy_' + str(index), {'action': 'item', 'item_action': action}


def action_vector(inputs, action):
    obs = inputs.get('observation') or {}
    ctx = obs.get('controller_public_context') or {}
    boundary = inputs.get('item_consultation_boundary') or {}
    item_action = action.get('item_action') if action.get('action') == 'item' else None
    item_action = item_action or {}
    ref = item_action.get('letter')
    out = {'action=' + str(action.get('action')): 1.0}
    if item_action:
        out['item_action=' + str(item_action.get('action'))] = 1.0
    inventory = {i['ref']: i for i in obs.get('inventory') or []}
    item = inventory.get(ref)
    out['item.binding_known'] = float(item is not None)
    if item is None:
        return out
    text = item.get('text', '')
    for name, phrase in [('wielded', '(weapon in hand)'), ('worn', '(being worn)'), ('partly_eaten', 'partly eaten')]:
        out['item.' + name] = float(phrase in text)
    known = next((i for i in boundary.get('items') or [] if i.get('ref') == ref), {})
    for name in ('known_type', 'public_buc'):
        value = known.get(name)
        out['item.' + name + '.known'] = float(value is not None)
        if isinstance(value, str):
            out['item.' + name + '=' + value] = 1.0
    for name in ('type', 'buc', 'charges', 'enchantment'):
        out['item.recorded_missing=' + name] = float(name in (known.get('missing') or []))
    # Public text markers, not an inference of undiscovered type or damage.
    for kind in ('wand', 'potion', 'scroll', 'ring', 'amulet', 'corpse', 'sword', 'shield', 'pick-axe'):
        out['item.text_kind=' + kind] = float(bool(re.search(r'\b' + re.escape(kind) + r's?\b', text)))
    props = [p.get('property') for p in ctx.get('known_worn_gear_properties') or [] if isinstance(p, dict) and p.get('ref') == ref]
    for prop in props:
        if isinstance(prop, str):
            out['item.observed_worn_property=' + prop] = 1.0
    armor = next((a for a in ctx.get('public_armor_comparisons') or [] if a.get('ref') == ref), {})
    modern = 'ac_contribution' in armor
    out['item.armor_modern_schema'] = float(modern)
    for key in ('enchantment', 'armor_mc'):
        value = armor.get(key)
        out['item.armor.' + key + '.known'] = float(isinstance(value, (int, float)))
        if isinstance(value, (int, float)):
            out['item.armor.' + key] = float(value)
    exact = modern and armor.get('replacement_unknown') is False and armor.get('ac_estimate_assumes_plus_zero') is False
    for key in ('ac_contribution', 'ac_delta_if_worn'):
        value = armor.get(key)
        valid = exact and isinstance(value, (int, float))
        out['item.armor.' + key + '.known'] = float(valid)
        if valid:
            out['item.armor.' + key] = float(value)
    food = next((f for f in (ctx.get('hunger_planning') or {}).get('food') or [] if f.get('ref') == ref), {})
    out['item.food_recorded'] = float(bool(food))
    out['item.food_refusal_recorded'] = float(bool(food.get('meal_refusal')))
    # A nutrition value here is explicitly base-per-unit, never remaining nutrition.
    nutrition = food.get('base_nutrition_per_full_unit')
    if isinstance(nutrition, (int, float)):
        out['item.food_base_nutrition'] = float(nutrition)
    return out


def decision_vectors(inputs):
    return {'state': vectorize(inputs), 'actions': {key: action_vector(inputs, action) for key, action in candidates(inputs)}}
