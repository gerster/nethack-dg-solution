"""Disabled, transport-injected Decision 1 action adapter.

No production factory references this class. It cannot acknowledge/create plans
or serve native identify menus. Reject those contracts before any transport call;
never silently clear a pending objective. Broker/native execution checks remain
owned by ItemIDAdvisor. Callers must supply a separately qualified request builder
and transport; this module reads no credentials and performs no native commands.
"""
import copy
import json
from types import SimpleNamespace


class UnsupportedDecisionContract(ValueError):
    pass


class Decision1ActionAdapter:
    def __init__(self, *, build_request, transport):
        self.build_request = build_request
        self.transport = transport

    def create(self, *, system, messages):
        if (not isinstance(system, str) or len(messages) != 1
                or messages[0].get('role') != 'user'):
            raise ValueError('Unsupported message envelope')
        packet = json.loads(messages[0]['content'])
        if not isinstance(packet, dict):
            raise ValueError('Invalid public packet')
        if (packet.get('scope') != 'inventory_preparation_v1'
                or packet.get('decision_boundary') is not None):
            raise UnsupportedDecisionContract('Action-only preparation boundary required')
        planning = packet.get('environment', {}).get('inventory_planning') or {}
        if (packet.get('plan_ack_contract') is not None
                or packet.get('plan_text_contract') is not None
                or planning.get('plan') is not None):
            raise UnsupportedDecisionContract('Persistent plans require a qualified planning interface')
        if (not isinstance(packet.get('snapshot_id'), str) or not packet['snapshot_id']
                or packet.get('safety', {}).get('calm') is not True
                or packet.get('safety', {}).get('normal_input') is not True):
            raise ValueError('Missing safe bound preparation state')
        return self._action_response(packet)

    def _action_response(self, packet):
        """Internal action selection; hybrid caller owns its plan acknowledgement."""
        actions = packet.get('legal_actions')
        if not isinstance(actions, dict) or not 2 <= len(actions) <= 255:
            raise ValueError('Invalid bounded action menu')
        original = copy.deepcopy(packet)
        body, mapping = self.build_request(packet)
        if packet != original:
            raise ValueError('Request builder mutated public packet')
        if (not isinstance(mapping, dict) or len(mapping) != len(actions)
                or set(mapping.values()) != set(actions)
                or body.get('model') != 'gemini-decision-1'
                or set(body.get('questions', {})) != {'action'}
                or body['questions']['action'].get('type') != 'choice'
                or set(body['questions']['action'].get('criteria', {})) != set(mapping)):
            raise ValueError('Request builder changed bounded menu')
        response = self.transport(copy.deepcopy(body))
        if packet != original:
            raise ValueError('Public packet changed during transport')
        answers = response.get('answers', {})
        if not isinstance(answers, dict) or set(answers) != {'action'}:
            raise ValueError('Unexpected Decision 1 answer envelope')
        selected = answers['action'].get('choice')
        if not isinstance(selected, str) or selected not in mapping:
            raise ValueError('Unoffered Decision 1 option')
        # This describes the interface, not an invented model rationale.
        raw = json.dumps({'choice': mapping[selected],
                          'reason': 'Bounded Decision 1 selection; no model rationale supplied.'})
        usage = response.get('usage', {})
        tokens = usage.get('total_input_tokens')
        metadata = {'transport': 'disabled_decision1_action_adapter',
                    'model': 'gemini-decision-1',
                    'reply_binding': 'python_request_snapshot_v2',
                    'request_snapshot_id': original['snapshot_id'],
                    'model_rationale_available': False,
                    'actual_cost': None}
        if type(tokens) is int and tokens >= 0:
            metadata['input_tokens'] = tokens
        return SimpleNamespace(content=[SimpleNamespace(type='text', text=raw)],
                               metadata=metadata)
