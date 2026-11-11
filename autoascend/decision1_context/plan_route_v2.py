"""Port existing reconciler knowledge; mixed plans require full-planner revision."""
import pathlib,hashlib
from .plan_route import build_route as previous
PROFILE=pathlib.Path(__file__).with_name('reconciliation_profile.txt')
PROFILE_SHA=hashlib.sha256(PROFILE.read_bytes()).hexdigest()
def build_route(packet):
 body=previous(packet)
 if hashlib.sha256(PROFILE.read_bytes()).hexdigest()!=PROFILE_SHA:raise ValueError('Reconciliation profile drift')
 body['input'][0]['text']=PROFILE.read_text()+'\nA retain acknowledgement preserves the ENTIRE existing plan verbatim. It cannot delete unsupported remaining substeps or rebind replaced subjects. If a useful unresolved objective remains but its plan contains unsupported/obsolete future substeps, select planner_revision_required so the full planner can revise it. Do not abandon a supported unresolved objective merely to avoid revising its defective substeps.\n'+body['input'][0]['text']
 q=body['questions']['plan_route']['criteria']
 if'retain_existing'in q:q['retain_existing']+=' The entire remaining plan must be supported; mixed useful and unsupported substeps require planner revision, not verbatim retention.'
 q['planner_revision_required']+=' Includes an otherwise useful objective whose unsupported or obsolete substeps need editing.'
 return body
