"""Offline proposal selection to existing broker contract; never executes commands."""
import copy,json,math
from .decision1_context.plan_proposals_v1 import build_request,validate_proposal
from .item_id_response import parse_response


def decision_candidate(packet,proposals,request,action_mapping,proposal_mapping,response):
    expected,actions,plans=build_request(packet,proposals)
    if request!=expected or action_mapping!=actions or proposal_mapping!=plans:
        raise ValueError('Unbound proposal evaluation request')
    answers=response.get('answers')
    if not isinstance(answers,dict) or set(answers)!=set(request['questions']):
        raise ValueError('Unexpected proposal evaluation answers')
    selected={};probabilities={}
    for key,question in request['questions'].items():
        a=answers[key]
        if not isinstance(a,dict) or a.get('type','choice')!='choice':
            raise ValueError('Invalid proposal choice answer')
        choice=a.get('choice');dist=a.get('probabilities')
        if not isinstance(choice,str) or choice not in question['criteria']:
            raise ValueError('Unoffered proposal evaluation selection')
        if not isinstance(dist,dict) or set(dist)!=set(question['criteria']):
            raise ValueError('Incomplete proposal probability distribution')
        if any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in dist.values()):
            raise ValueError('Invalid proposal probability')
        if not math.isclose(sum(dist.values()),1.,abs_tol=1e-4):
            raise ValueError('Unnormalized proposal probability distribution')
        selected[key]=choice;probabilities[key]=dict(dist)
    action=actions[selected['action']];plan_id=plans[selected['proposal']]
    result={'probabilities':probabilities,'execution_authorized':False,'decision':None}
    if action is None or plan_id=='EXPERT_REVIEW':
        return dict(result,route='expert_review',reason='model_requested_review')
    plan=None
    if plan_id is not None:
        matches=[p for p in proposals if p['proposal_id']==plan_id]
        if len(matches)!=1:raise ValueError('Unbound selected proposal')
        proposed=validate_proposal(matches[0],packet)
        if proposed['first_choice']!=action:
            return dict(result,route='expert_review',reason='proposal_first_action_disagrees')
        plan={'objective':proposed['objective'],'watch_refs':list(proposed['watch_items']),
              'next_steps':copy.deepcopy(proposed['next_steps'])}
    decision={'choice':action,'reason':'Bounded Decision1 selection over supplied expert proposals; no free-text model rationale supplied.',
              'inventory_plan':plan}
    if packet.get('plan_ack_contract')=='retain_revise_clear_v1':
        decision['plan_ack']='revise' if plan is not None else 'clear'
    bound=parse_response(json.dumps(decision),packet,planning=True)
    return dict(result,route='proposed_plan' if plan is not None else 'direct',
                decision=bound,selected_proposal_id=plan_id)
