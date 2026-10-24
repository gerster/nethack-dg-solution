"""Broker-owned request binding; model text never establishes current state.

The synchronous caller owns the immutable request. Actual execution still checks
its snapshot against current public observations and recomputes capabilities.
Legacy exact echoes remain accepted for recorded replays, never corrected.
"""
import json


def parse_response(raw,packet, *, planning):
    decision=json.loads(raw)
    if not isinstance(decision,dict):raise ValueError('Response is not an object')
    required={'choice','reason'}
    optional={'snapshot_id'} | ({'inventory_plan'} if planning else set())
    if not required<=decision.keys() or decision.keys()-required-optional:
        raise ValueError('Unexpected response fields')
    if 'snapshot_id'in decision and decision['snapshot_id']!=packet['snapshot_id']:
        raise ValueError('Mismatched legacy snapshot echo')
    if not isinstance(decision['reason'],str):raise ValueError('Invalid reason')
    if not isinstance(decision['choice'],str)or decision['choice']not in packet['legal_actions']:
        raise ValueError('Unoffered action')
    if 'inventory_plan'in decision:
        from .item_id_planning import validate_plan
        validate_plan(decision['inventory_plan'],{i['ref']:i for i in packet['items']})
    return dict(decision,snapshot_id=packet['snapshot_id'])
