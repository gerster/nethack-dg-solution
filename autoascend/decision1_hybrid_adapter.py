"""Disabled bounded selector with explicit full-planner referral.

No production factory wiring. New/revised/uncertain plans and native identify
menus remain full-planner work. A referral occurs BEFORE selecting an action;
there is no discarded model action to execute or reuse. Neither errors nor
unbound replies trigger a fallback. Execution authority remains with the broker.
"""
import copy
import json
from types import SimpleNamespace
from .decision1_action_adapter import Decision1ActionAdapter, UnsupportedDecisionContract
from .item_id_response import parse_response


class Decision1HybridAdapter(Decision1ActionAdapter):
    def __init__(self, *, build_request, build_route, transport, full_planner):
        super().__init__(build_request=build_request, transport=transport)
        self.build_route = build_route
        self.full_planner = full_planner

    def _refer(self, system, messages, packet, reason):
        before = copy.deepcopy(packet)
        result = self.full_planner.create(system=system, messages=copy.deepcopy(messages))
        if packet != before:
            raise ValueError('Packet changed during full-planner referral')
        raw = ''.join(b.text for b in result.content if getattr(b, 'type', 'text') == 'text')
        parse_response(raw, packet, planning=packet.get('scope') == 'inventory_preparation_v1')
        metadata = dict(getattr(result, 'metadata', {}))
        metadata.update(decision1_route=reason, decision1_action_selected=False)
        return SimpleNamespace(content=result.content, metadata=metadata)

    def create(self, *, system, messages):
        if (not isinstance(system, str) or len(messages) != 1
                or messages[0].get('role') != 'user'):
            raise ValueError('Unsupported message envelope')
        packet = json.loads(messages[0]['content'])
        if not isinstance(packet, dict):
            raise ValueError('Invalid public packet')
        if packet.get('decision_boundary') == 'native_identify_menu':
            return self._refer(system, messages, packet, 'native_identify_menu')
        if (packet.get('scope') != 'inventory_preparation_v1'
                or packet.get('decision_boundary') is not None):
            raise UnsupportedDecisionContract('Unsupported hybrid preparation boundary')
        if (not isinstance(packet.get('snapshot_id'), str) or not packet['snapshot_id']
                or packet.get('safety', {}).get('calm') is not True
                or packet.get('safety', {}).get('normal_input') is not True):
            raise ValueError('Missing safe bound preparation state')
        if packet.get('plan_ack_contract') not in (None, 'retain_revise_clear_v1'):
            raise UnsupportedDecisionContract('Unsupported planning acknowledgement contract')
        if packet.get('plan_text_contract') not in (None, 'bounded_plan_text_v2'):
            raise UnsupportedDecisionContract('Unsupported planning text contract')
        original = copy.deepcopy(packet)
        body = self.build_route(packet)
        previous = packet.get('environment', {}).get('inventory_planning', {}).get('plan')
        allowed = ({'retain_existing', 'clear_completed', 'clear_abandoned', 'planner_revision_required'}
                   if previous is not None else {'no_objective', 'planner_revision_required'})
        if (packet != original or body.get('model') != 'gemini-decision-1'
                or set(body.get('questions', {})) != {'plan_route'}
                or body['questions']['plan_route'].get('type') != 'choice'
                or set(body['questions']['plan_route'].get('criteria', {})) != allowed):
            raise ValueError('Changed or unbound lifecycle request')
        response = self.transport(copy.deepcopy(body))
        if packet != original:
            raise ValueError('Packet changed during lifecycle selection')
        answers = response.get('answers', {})
        if not isinstance(answers, dict) or set(answers) != {'plan_route'}:
            raise ValueError('Unexpected lifecycle answer envelope')
        route = answers['plan_route'].get('choice')
        if not isinstance(route, str) or route not in allowed:
            raise ValueError('Unoffered lifecycle disposition')
        if route == 'planner_revision_required':
            result = self._refer(system, messages, packet, route)
        else:
            result = self._action_response(packet)
            decision = json.loads(result.content[0].text)
            explicit = packet.get('plan_ack_contract') == 'retain_revise_clear_v1'
            if route == 'retain_existing':
                if explicit:
                    decision['plan_ack'] = 'retain'
                decision['reason'] = 'Decision 1 selected retention of the unfinished objective; no free-text rationale supplied.'
            else:
                if explicit:
                    decision['plan_ack'] = 'clear'
                decision['inventory_plan'] = None
                descriptions = {'clear_completed': 'observed completion',
                                'clear_abandoned': 'abandonment',
                                'no_objective': 'no current or newly needed objective'}
                decision['reason'] = 'Decision 1 selected '+descriptions[route]+'; no free-text rationale supplied.'
            parse_response(json.dumps(decision), packet, planning=True)
            result.content[0].text = json.dumps(decision)
            result.metadata.update(decision1_route=route, decision1_action_selected=True)
        result.metadata['decision1_route_input_tokens'] = response.get('usage', {}).get('total_input_tokens')
        return result
