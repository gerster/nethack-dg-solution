"""Strict-output proposal transport; Python still validates semantic/state bounds.

OpenRouter chat-completions json_schema, strict=true; Anthropic supported subset
omits maxLength/maxItems/uniqueItems, which remain enforced locally.
"""
from .decision1_proposal_expert import InventoryProposalExpert,build_payload as previous
from .item_id_planning import plan_text_limits


def build_payload(packet,model='anthropic/claude-opus-5.5'):
    payload,mapping=previous(packet,model)
    objective_max,step_max=plan_text_limits(packet)
    text={'type':'string'}
    fields={
        'objective':dict(text,description=f'Specific worthwhile remaining multi-step objective, maximum{objective_max}characters.'),
        'first_choice':{'type':'string','enum':list(mapping),'description':'Exact offered current option; only first step, no execution authority.'},
        'watch_refs':{'type':'array','items':{'type':'string','enum':[i['ref'] for i in packet['items']]},'minItems':1,'description':'Unique current item references; Python verifies identity text and rejects duplicates.'},
        'next_steps':{'type':'array','items':dict(text),'minItems':1,'description':f'One to six bounded conditional intentions, each at most{step_max}characters; include observable completion.'},
        'benefit_claim':dict(text,description='Concrete source-supported benefit, costs and prerequisites; at most2400characters. Claim is unverified.'),
        'uncertainties':{'type':'array','items':dict(text),'description':'At most eight public uncertainties/conditions, each at most1200characters; empty allowed.'},
    }
    proposal={'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}
    schema={'type':'object','properties':{'proposals':{'type':'array','items':proposal,'description':'Zero to eight supported proposals. Empty list is valid.'}},'required':['proposals'],'additionalProperties':False}
    payload['response_format']={'type':'json_schema','json_schema':{'name':'inventory_proposals_v1','strict':True,'schema':schema}}
    return payload,mapping


class StrictInventoryProposalExpert(InventoryProposalExpert):
    build_payload=staticmethod(build_payload)
