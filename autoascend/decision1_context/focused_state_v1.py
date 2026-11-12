"""Offline context-ordering candidate. No fields removed; not wired into live play."""
import json
from .action_or_expert_v1 import build_request as original_request


def _ordered(value, first):
    return {k: value[k] for k in (*first, *value) if k in value}


def build_request(packet):
    body, mapping = original_request(packet)
    prefix, encoded = body['input'][0]['text'].rsplit('\n', 1)
    original = json.loads(encoded)
    state = _ordered(original, ('scope', 'snapshot_id', 'safety', 'needs',
                                'legal_actions', 'decision_context', 'items',
                                'environment'))
    environment = _ordered(state.get('environment', {}),
                           ('inventory_preparation', 'inventory_planning',
                            'native_inventory', 'inventory_execution'))
    preparation = environment.get('inventory_preparation')
    if isinstance(preparation, dict):
        environment['inventory_preparation'] = _ordered(preparation, (
            'current_bot_objective', 'public_hero_status', 'hunger_planning',
            'food_accessible', 'food_in_checked_bags', 'unchecked_or_locked_bags',
            'inventory_situation_assessment', 'public_armor_comparisons'))
    state['environment'] = environment
    # Preserve the baseline JSON spacing so this isolates ordering, not compression.
    rendered = json.dumps(state)
    if json.loads(rendered) != original:
        raise ValueError('Focused context changed public evidence')
    body['input'][0]['text'] = prefix + '\n' + rendered
    return body, mapping
