"""Broker-owned request binding; model text never establishes current state.

The synchronous caller owns the immutable request. Actual execution still checks
its snapshot against current public observations and recomputes capabilities.
Legacy exact echoes remain accepted for recorded replays, never corrected.
"""
import json


def parse_response(raw,packet, *, planning):
    decision=json.loads(raw)
    if not isinstance(decision,dict):raise ValueError('Response is not an object')
    explicit = planning and packet.get('plan_ack_contract') == 'retain_revise_clear_v1'
    required={'choice','reason'} | ({'plan_ack'} if explicit else set())
    optional={'snapshot_id'} | ({'inventory_plan'} if planning else set())
    if not required<=decision.keys():
        raise ValueError('Missing required response fields: '+','.join(sorted(required-decision.keys())))
    if decision.keys()-required-optional:
        raise ValueError('Unexpected response fields')
    if 'snapshot_id'in decision and decision['snapshot_id']!=packet['snapshot_id']:
        raise ValueError('Mismatched legacy snapshot echo')
    if not isinstance(decision['reason'],str):raise ValueError('Invalid reason')
    if not isinstance(decision['choice'],str)or decision['choice']not in packet['legal_actions']:
        raise ValueError('Unoffered action')
    if explicit:
        ack = decision['plan_ack']
        if ack not in ('retain', 'revise', 'clear'):
            raise ValueError('Invalid plan acknowledgement')
        previous = packet.get('environment', {}).get('inventory_planning', {}).get('plan')
        if ack == 'retain' and (previous is None or 'inventory_plan' in decision):
            raise ValueError('Retain requires an existing plan and no replacement')
        if ack == 'revise' and not isinstance(decision.get('inventory_plan'), dict):
            raise ValueError('Revise requires a bound replacement plan')
        if ack == 'clear' and ('inventory_plan' not in decision or decision['inventory_plan'] is not None):
            raise ValueError('Clear requires explicit null plan')
    if 'inventory_plan'in decision:
        from .item_id_planning import validate_plan
        validate_plan(decision['inventory_plan'],{i['ref']:i for i in packet['items']},packet=packet)
    return dict(decision,snapshot_id=packet['snapshot_id'])
