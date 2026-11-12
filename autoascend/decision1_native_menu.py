"""Offline opt-in native identification selector; no factory wiring or execution.

Child replies cannot acknowledge, clear or revise parent inventory objectives.
A model-chosen expert referral is separate from transport/protocol failure.
"""
import copy,json,pathlib
from types import SimpleNamespace
from .decision1_context.selected_candidate_v2 import build_request as public_request
from .item_id_response import parse_response
EXPERT='expert_advice'


def build_request(packet):
    env=packet.get('environment',{});actions=packet.get('legal_actions')
    if (packet.get('scope')!='item_identification_only_v1'
            or packet.get('decision_boundary')!='native_identify_menu'
            or env.get('identify_effect_already_active') is not True
            or packet.get('safety',{}).get('normal_input') is not False
            or not isinstance(packet.get('snapshot_id'),str) or not packet['snapshot_id']
            or not isinstance(env.get('public_menu_pages'),list) or not env['public_menu_pages']):
        raise ValueError('Native active-identify boundary required')
    if not isinstance(actions,dict) or not 2<=len(actions)<255:
        raise ValueError('Native menu capacity outside bounded selector')
    items={i['ref']:i for i in packet['items']}
    for action in actions.values():
        if action.get('action') not in ('continue','select_identify_target'):
            raise ValueError('Non-identification action in native menu')
        if action['action']=='select_identify_target' and action.get('letter') not in items:
            raise ValueError('Unbound native identification subject')
    body,mapping=public_request(packet)
    profile=pathlib.Path(__file__).with_name('item_id_native_strategy_profile.txt').read_text()
    profile=profile.replace('Return ONLY choice, reason.','Select one offered option; no free-text response is requested.')
    criteria={}
    for wire,key in mapping.items():
        action=actions[key]
        if action['action']=='continue':
            criteria[wire]='Delegate selection to the existing native-menu fallback. This does not refund or save the already-active identify effect.'
        else:
            item=items[action['letter']]
            criteria[wire]='Identify '+item['text']+' [current inventory '+item['ref']+']. Publicly missing knowledge: '+json.dumps(item.get('missing',[]))+'. Exact offered selection: '+json.dumps(action)
    criteria[EXPERT]='Request stronger inventory-expert review of this same already-open identify menu when a consequential target-value tradeoff exceeds supplied public facts. Unidentified items alone do not require referral. This performs no menu input.'
    body['questions']={'target':{'type':'choice','instructions':profile+' Choose a supplied eligible target, delegate with continue, or request expert_advice. Do not infer another question answer or modify any parent plan.','criteria':criteria}}
    mapping[EXPERT]=None
    return body,mapping


class Decision1NativeMenu:
    def __init__(self,*,transport,full_planner):
        self.transport=transport;self.full_planner=full_planner

    def create(self,*,system,messages):
        if not isinstance(system,str) or len(messages)!=1 or messages[0].get('role')!='user':
            raise ValueError('Unsupported native-menu envelope')
        packet=json.loads(messages[0]['content']);before=copy.deepcopy(packet)
        from .item_id_advisor import SYSTEM
        from .item_id_prompt_profiles import select_system
        from .item_id_contract import validate_messages
        expected,_=select_system(SYSTEM,packet)
        validate_messages([{'role':'system','content':system},*messages],expected)
        body,mapping=build_request(packet)
        value=self.transport(copy.deepcopy(body))
        if packet!=before:raise ValueError('Native packet mutated')
        answers=value.get('answers')
        if not isinstance(answers,dict) or set(answers)!={'target'}:
            raise ValueError('Invalid native target answer envelope')
        if not isinstance(answers['target'],dict):
            raise ValueError('Invalid native target answer')
        selected=answers['target'].get('choice')
        if not isinstance(selected,str) or selected not in mapping:
            raise ValueError('Unoffered native identification choice')
        from .decision1_observation import choice_observation
        observation=choice_observation(answers['target'],mapping)
        choice=mapping[selected]
        if choice is None:
            result=self.full_planner.create(system=system,messages=copy.deepcopy(messages))
            raw=''.join(x.text for x in result.content if getattr(x,'type','text')=='text')
            parse_response(raw,packet,planning=False)
            result.metadata=dict(result.metadata,decision1_route_input_tokens=value.get('usage',{}).get('total_input_tokens'),decision1_native_route='expert_referral',decision1_choice_observation=observation)
            return result
        decision=parse_response(json.dumps({'choice':choice,'reason':'Bounded Decision1 native-menu selection; no free-text model rationale supplied.'}),packet,planning=False)
        return SimpleNamespace(content=[SimpleNamespace(type='text',text=json.dumps(decision))],metadata={
            'model':'gemini-decision-1','transport':'decision1_native_identify_v1',
            'input_tokens':value.get('usage',{}).get('total_input_tokens'),
            'request_snapshot_id':packet['snapshot_id'],'reply_binding':'python_request_snapshot_v2',
            'decision1_native_route':'direct','decision1_choice_observation':observation,'model_rationale_available':False,'actual_cost':None})
