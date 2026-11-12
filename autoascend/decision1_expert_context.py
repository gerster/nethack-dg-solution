"""Compact expert requests, ported exactly from the frozen six-case comparison."""
import json
from pathlib import Path
from .decision1_context.selected_candidate_v2 import build_request as selected
from .item_id_planning import LEGACY_INTERFACE, COMMON_PROFILE, ACK_PROFILE
EXPERT_PREFIX = 'You are a calm inventory-planning expert for NetHack3.6.7. Use only supplied public observations; no hidden engine knowledge, tactical controller or future action authority. Return a JSON object with choice (exact current option identifier), reason (string), plan_ack (retain/revise/clear), and inventory_plan only as required by the acknowledgement contract. Do not echo snapshot hashes. A plan is intention, not evidence of completion. Every proposed resource spend needs an actual supported mechanical benefit.\n'
EXPERT_SYSTEM = EXPERT_PREFIX+LEGACY_INTERFACE+COMMON_PROFILE+ACK_PROFILE

def build_expert_payload(packet, model='anthropic/claude-opus-5.5'):
    if model not in ('anthropic/claude-opus-5.5', 'deepseek/deepseek-v4.1-flash-1017'):
        raise ValueError('Unqualified expert model')
    if 2 <= len(packet['legal_actions']) <= 255:
        body, mapping = selected(packet)
    else:
        # Full-text expert has no Decision1 choice-count limit; retain every
        # offered action rather than filtering a large bounded menu.
        from .decision1_context.public_effects import enrich
        from .decision1_context.action_descriptions import describe
        root = Path(__file__).with_name('decision1_context')/'candidate'
        public = enrich(packet)
        items = {i['ref']: i for i in public['items']}
        mapping = {k: k for k in public['legal_actions']}
        body = {'input':[{'text':(root/'mechanics_context.txt').read_text()+'\n'+json.dumps(public)}],
                'questions':{'action':{'type':'choice',
                    'instructions':(root/'question_instruction.txt').read_text(),
                    'criteria':{k:describe(a,items)for k,a in public['legal_actions'].items()}}}}
    native = packet.get('decision_boundary') == 'native_identify_menu'
    if native:
        system = ('You are a bounded expert at an already-open NetHack3.6.7 identify menu. '
                  'Return a JSON object with only choice and reason. No snapshot echo, plan fields, '
                  'new action or future command authority.\n'+
                  Path(__file__).with_name('item_id_native_strategy_profile.txt').read_text())
        suffix = '\nReturn only the native-menu choice/reason JSON.'
    else:
        system = EXPERT_SYSTEM
        suffix = '\nReturn the full expert acknowledgement JSON, not just the option choice.'
    user = body['input'][0]['text']+'\nCURRENT CHOICE QUESTION AND OPTIONS:\n'+json.dumps(body['questions']['action'])+suffix
    providers = ['Anthropic'] if model.startswith('anthropic/') else ['inference-net/fp8','deepinfra/fp8','Relace']
    payload = {'model':model,'reasoning':{'effort':'high'},'max_tokens':16384,
               'messages':[{'role':'system','content':system},{'role':'user','content':user}],
               'response_format':{'type':'json_object'},'provider':{'only':providers,
               'allow_fallbacks':False,'require_parameters':True,'data_collection':'deny'}}
    return payload, mapping
