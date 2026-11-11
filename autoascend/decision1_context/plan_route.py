"""Versioned bounded plan-lifecycle routing, not generated plan text or commands."""
import copy
from .selected_candidate_v2 import build_request as action_request
PROFILE='''Persistent inventory objectives are intentions, not commands or evidence. Current public inventory and observed effects outrank historical intention. A successful or interrupted step does not prove the objective complete. Changed/missing refs can mean replacement, relabeling, consumption or knowledge gain; retaining never rebinds them. Retain a supported unfinished objective, clear an observed completed or abandoned objective, or refer to the full inventory planner when an objective needs creating/revising or the distinction is uncertain. Never invent future command authority. Source: existing item_id_planning.py and item_id_response.py retain_revise_clear_v1 contracts. This question concerns the existing objective before any newly selected action executes. No proposed action has yet succeeded. Referring requests a separate fresh full planner decision, not permission to execute a stale action.'''
DESCRIPTIONS={
 'retain_existing':'Retain existing supported unfinished objective with original adoption observations unchanged. No new or revised plan text. Do not use if the observed end condition is already complete or subject is obsolete without a useful supported deferred need.',
 'clear_completed':'Clear the existing objective because its end condition is already established by current public observations; distinguish completed objective from a merely successful/interrupted prerequisite step.',
 'clear_abandoned':'Explicitly abandon the existing objective because its subject/benefit/prerequisites are obsolete or unsupported; this does not claim observed completion.',
 'no_objective':'No existing objective and no useful new persistent objective is needed. This cannot clear an existing objective.',
 'planner_revision_required':'Refer to the full inventory planner for a new or revised objective, or uncertain reconciliation. Do not invent or silently discard plan text. The full planner will choose its own fresh bound action and acknowledgement.'}
def build_route(packet):
 body,_=action_request(packet)
 body=copy.deepcopy(body);body['input'][0]['text']=PROFILE+'\n'+body['input'][0]['text']
 previous=packet.get('environment',{}).get('inventory_planning',{}).get('plan')
 options=['retain_existing','clear_completed','clear_abandoned','planner_revision_required']if previous is not None else['no_objective','planner_revision_required']
 body['questions']={'plan_route':{'type':'choice','instructions':'Choose the supported lifecycle disposition for the existing objective using current public observations, or refer for new/revised/uncertain planning. No action in this request has executed.','criteria':{k:DESCRIPTIONS[k]for k in options}}}
 return body
