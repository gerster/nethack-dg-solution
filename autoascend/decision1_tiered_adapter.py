"""Default-disabled joint selector; existing objectives belong to the full expert.

Expert is a non-executable meta choice. Original legal actions remain intact.
No confidence threshold, Python item ranking or automatic service-error fallback.
"""
import copy
import json
from types import SimpleNamespace
from .decision1_hybrid_adapter import Decision1HybridAdapter
from .decision1_action_adapter import UnsupportedDecisionContract
from .item_id_response import parse_response


class Decision1TieredAdapter(Decision1HybridAdapter):
    def __init__(self, *, build_empty_request, context_profile='action_or_expert_v1', native_selector=None, **kwargs):
        super().__init__(**kwargs)
        if context_profile not in ('action_or_expert_v1', 'focused_state_v1'):
            raise ValueError('Unqualified Decision1 context profile')
        self.native_selector = native_selector
        self.context_profile = context_profile
        self.build_empty_request = build_empty_request

    def create(self, *, system, messages):
        if (not isinstance(system, str) or len(messages) != 1
                or messages[0].get('role') != 'user'):
            raise ValueError('Unsupported message envelope')
        packet = json.loads(messages[0]['content'])
        if not isinstance(packet, dict):
            raise ValueError('Invalid public packet')
        if packet.get('decision_boundary') == 'native_identify_menu' and self.native_selector is not None:
            return self.native_selector.create(system=system, messages=messages)
        if packet.get('decision_boundary') is not None:
            return super().create(system=system, messages=messages)
        if packet.get('scope') != 'inventory_preparation_v1':
            raise UnsupportedDecisionContract('Unsupported tiered preparation boundary')
        if (not isinstance(packet.get('snapshot_id'), str) or not packet['snapshot_id']
                or packet.get('safety', {}).get('calm') is not True
                or packet.get('safety', {}).get('normal_input') is not True):
            raise ValueError('Missing safe bound preparation state')
        if (packet.get('plan_ack_contract') not in (None, 'retain_revise_clear_v1')
                or packet.get('plan_text_contract') not in (None, 'bounded_plan_text_v2')):
            raise UnsupportedDecisionContract('Unsupported planning contract')
        actions = packet.get('legal_actions')
        if not isinstance(actions, dict) or not actions:
            raise ValueError('Invalid bounded action menu')
        if packet.get('environment', {}).get('inventory_planning', {}).get('plan') is not None:
            # Free-text objective interpretation is expert work; do not let an
            # independent cheap completion classifier discard unfinished intent.
            return self._refer(system, messages, packet, 'existing_inventory_objective')
        from . import jf_config
        if jf_config.GEMINI_NEON_EXPERT:
            from .gemini_neon_expert import rare_expert_reason
            rare_reason = rare_expert_reason(packet)
            if rare_reason is not None:
                return self._refer(system, messages, packet, rare_reason)
        # Structural API capacity only; never filter or rank item actions.
        if not 2 <= len(actions) < 255:
            return self._refer(system, messages, packet, 'choice_api_capacity')
        original = copy.deepcopy(packet)
        body, mapping = self.build_empty_request(packet)
        if (packet != original or not isinstance(mapping, dict)
                or len(mapping) != len(actions)+1
                or sum(v is None for v in mapping.values()) != 1
                or {v for v in mapping.values() if v is not None} != set(actions)
                or body.get('model') != 'gemini-decision-1'
                or set(body.get('questions', {})) != {'action'}
                or body['questions']['action'].get('type') != 'choice'
                or set(body['questions']['action'].get('criteria', {})) != set(mapping)):
            raise ValueError('Changed or unbound joint request')
        value = self.transport(copy.deepcopy(body))
        if packet != original:
            raise ValueError('Packet changed during joint selection')
        answers = value.get('answers', {})
        if not isinstance(answers, dict) or set(answers) != {'action'}:
            raise ValueError('Unexpected joint answer envelope')
        selected = answers['action'].get('choice')
        if not isinstance(selected, str) or selected not in mapping:
            raise ValueError('Unoffered joint selection')
        from .decision1_observation import choice_observation
        observation = choice_observation(answers['action'], mapping)
        choice = mapping[selected]
        if choice is None:
            result = self._refer(system, messages, packet, 'expert_advice')
            result.metadata['decision1_route_input_tokens'] = value.get('usage', {}).get('total_input_tokens')
            result.metadata['decision1_choice_observation'] = observation
            result.metadata['decision1_joint'] = True
            result.metadata['decision1_context_profile'] = self.context_profile
            return result
        decision = {'choice': choice, 'reason': 'Bounded Decision 1 joint action selection; no free-text rationale supplied.',
                    'inventory_plan': None}
        if packet.get('plan_ack_contract') == 'retain_revise_clear_v1':
            decision['plan_ack'] = 'clear'
        parse_response(json.dumps(decision), packet, planning=True)
        return SimpleNamespace(content=[SimpleNamespace(type='text', text=json.dumps(decision))],
            metadata={'transport': 'google_decision1_joint_action_or_expert', 'model': 'gemini-decision-1',
                'input_tokens': value.get('usage', {}).get('total_input_tokens'),
                'request_snapshot_id': packet['snapshot_id'], 'reply_binding': 'python_request_snapshot_v2',
                'decision1_route': 'direct_joint_choice', 'decision1_joint': True,
                'decision1_action_selected': True, 'decision1_context_profile': self.context_profile,
                'decision1_choice_observation': observation,
                'model_rationale_available': False, 'actual_cost': None})
