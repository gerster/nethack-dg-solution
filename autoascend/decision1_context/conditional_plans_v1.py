"""Bind declarative public-mechanics plans; no strategy ranking or execution."""
import json,pathlib
from .plan_proposals_v1 import validate_proposal
LIBRARY=pathlib.Path(__file__).with_suffix('.json')
UNKNOWN='UNKNOWN'


def _path(value,path):
    for key in path.split('.'):
        if not isinstance(value,dict):return None
        value=value.get(key)
    return value


def proposals(packet):
    library=json.loads(LIBRARY.read_text());items={i['ref']:i for i in packet['items']}
    native={i['ref']:i for i in packet.get('environment',{}).get('native_inventory',{}).get('items',[])}
    views=packet.get('decision_context',{}).get('actions',{});result=[]
    for key,action in packet['legal_actions'].items():
        for recipe in library['recipes']:
            if action.get('action')!=recipe['first_action']:continue
            branches=_path(views.get(key,{}),recipe['branches']) if 'branches' in recipe else [{}]
            if not isinstance(branches,list):continue
            for branch in branches:
                roles={}
                for name,binding in recipe['roles'].items():
                    ref=action.get(binding['action_ref']) if 'action_ref' in binding else branch.get(binding['branch_ref'])
                    if ref not in items:break
                    roles[name]=items[ref]
                if len(roles)!=len(recipe['roles']):continue
                def matches(c):
                    value=roles[c['role']].get(c['field']) if 'role' in c else branch.get(c['branch_field'])
                    return value==c['equals']
                if not all(matches(c) for c in recipe['conditions']):continue
                def number(expr):
                    if type(expr) is int:return expr
                    if 'quantity' in expr:
                        i=roles[expr['quantity']];row=native.get(i['ref'],{});q=row.get('quantity')
                        return q if type(q) is int and q>0 and row.get('display')==i['text'] else UNKNOWN
                    if 'subtract' in expr:
                        a,b=map(number,expr['subtract']);return a-b if type(a) is int and type(b) is int else UNKNOWN
                    raise ValueError('Unsupported public fact expression')
                fields={}
                for name,item in roles.items():fields.update({name+'_ref':item['ref'],name+'_text':item['text']})
                fields.update({name:number(expr) for name,expr in recipe.get('facts',{}).items()})
                proposal={'proposal_id':recipe['id']+'_'+str(len(result)), 'snapshot_id':packet['snapshot_id'],
                          'objective':recipe['objective'].format(**fields),'first_choice':key,
                          'watch_items':{i['ref']:i['text'] for i in roles.values()},
                          'next_steps':[s.format(**fields) for s in recipe['steps']],
                          'benefit_claim':recipe['benefit'].format(**fields),
                          'uncertainties':list(recipe['uncertainties'])}
                result.append(validate_proposal(proposal,packet))
    return result
