"""Opt-in expert plan proposals; no execution, lifecycle mutation or retries."""
import copy,json,urllib.error,urllib.request
from .decision1_expert_client import CompactInventoryExpert
from .deepseek_advisor import DeepSeekError,_ENDPOINT
from .expert_response_framing import decode_json_object
from .decision1_context.selected_candidate_v2 import build_request as public_request
from .decision1_context.plan_proposals_v1 import validate_proposal
from .item_id_planning import plan_text_limits

SYSTEM = '''You propose bounded calm inventory objectives for NetHack3.6.7, using only supplied public facts and sourced mechanics. No combat, Sokoban puzzle planning, hidden knowledge or future command authority. Return JSON with exactly {"proposals": [...]} and zero to eight proposals. An empty list is correct when no specific worthwhile multi-step/deferred inventory benefit is supported. Do not invent tasks for unidentified possessions alone. Consider supported whole-sequence benefits even when the first step spends a resource. Reject unsupported blessing/charging/identification benefits. A direct single-step improvement does not itself need a persistent proposal. Every proposal has exactly objective (string), first_choice (an exact offered option), watch_refs (nonempty list of current item references), next_steps (nonempty list of bounded conditional intentions), benefit_claim (string explaining concrete mechanical benefit and costs), uncertainties (list of missing facts and conditional prerequisites). Future actions must remain conditional on fresh public receipts and offered menus. State observable completion conditions in next_steps; do not declare success before observations. Do not echo snapshot hashes, generate commands or claim native effects. Proposals are intentions for independent evaluation, not executable instructions.'''


def build_payload(packet,model='anthropic/claude-opus-5.5'):
    if model != 'anthropic/claude-opus-5.5':
        raise ValueError('Unqualified proposal expert')
    if (packet.get('scope')!='inventory_preparation_v1'
            or packet.get('decision_boundary') is not None
            or packet.get('environment',{}).get('inventory_planning',{}).get('plan') is not None
            or packet.get('safety',{}).get('calm') is not True
            or packet.get('safety',{}).get('normal_input') is not True):
        raise ValueError('Unsupported proposal boundary')
    body,mapping=public_request(packet)
    payload={'model':model,'reasoning':{'effort':'high'},'max_tokens':16384,
             'messages':[{'role':'system','content':SYSTEM},
                         {'role':'user','content':body['input'][0]['text']+'\nCURRENT OFFERED OPTIONS:\n'+json.dumps(body['questions']['action']['criteria'])}],
             'response_format':{'type':'json_object'},
             'provider':{'only':['Anthropic'],'allow_fallbacks':False,
                         'require_parameters':True,'data_collection':'deny'}}
    objective_max,step_max=plan_text_limits(packet)
    payload['messages'][1]['content']+='\nCURRENT PERSISTENT-PLAN CONTRACT: '+json.dumps({'objective_max_characters':objective_max,'next_steps_max':6,'each_step_max_characters':step_max,'watch_refs_max':8})
    return payload,mapping


def bind_proposals(value,packet,mapping):
    if not isinstance(value,dict) or set(value)!={'proposals'}:
        raise ValueError('Invalid proposal envelope')
    raw=value['proposals']
    if not isinstance(raw,list) or len(raw)>8:
        raise ValueError('Unbounded proposal list')
    items={i['ref']:i['text'] for i in packet['items']};bound=[]
    fields={'objective','first_choice','watch_refs','next_steps','benefit_claim','uncertainties'}
    for index,p in enumerate(raw):
        if not isinstance(p,dict) or set(p)!=fields or p['first_choice'] not in mapping:
            raise ValueError('Invalid proposed first step or fields')
        refs=p['watch_refs']
        if (not isinstance(refs,list) or not refs or any(not isinstance(r,str) or r not in items for r in refs)
                or len(set(refs))!=len(refs)):
            raise ValueError('Unbound watched reference')
        candidate={k:copy.deepcopy(p[k]) for k in fields-{'watch_refs','first_choice'}}
        candidate.update(proposal_id=f'expert_proposal_{index}',snapshot_id=packet['snapshot_id'],
                         first_choice=mapping[p['first_choice']],watch_items={r:items[r] for r in refs})
        bound.append(validate_proposal(candidate,packet))
    return bound


class InventoryProposalExpert(CompactInventoryExpert):
    build_payload = staticmethod(build_payload)

    def propose(self,packet):
        self.last_response = None
        before=copy.deepcopy(packet);payload,mapping=self.build_payload(packet,self.model)
        request=urllib.request.Request(_ENDPOINT,data=json.dumps(payload).encode(),
                  headers={'Authorization':'Bearer '+self.key_loader(),'Content-Type':'application/json'})
        try:
            with self.opener(request,timeout=self.timeout) as response:data=json.load(response)
        except urllib.error.HTTPError as error:
            status=error.code;error.close()
            raise DeepSeekError('transport',{'http_status':status}) from None
        except (TimeoutError,urllib.error.URLError):
            raise DeepSeekError('transport') from None
        except (ValueError,UnicodeError):
            raise DeepSeekError('malformed') from None
        self.last_response=copy.deepcopy(data)
        result=self._decode(data)
        if result.model!=self.model:raise DeepSeekError('model_mismatch')
        try:
            value,framing=decode_json_object(result.content[0].text)
            proposals=bind_proposals(value,packet,mapping)
        except (ValueError,TypeError,KeyError) as error:
            metadata = dict(result.metadata, status='malformed', stage='proposal_validation',
                            validation_error=type(error).__name__+': '+str(error)[:200],
                            raw_unaccepted_reply=result.content[0].text)
            raise DeepSeekError('malformed',metadata) from None
        if packet!=before:raise DeepSeekError('request_mutation')
        return {'proposals':proposals,'metadata':dict(result.metadata,
                response_framing=framing,request_snapshot_id=packet['snapshot_id'],
                execution_authorized=False,transport='inventory_proposal_expert')}
