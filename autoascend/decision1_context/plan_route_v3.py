"""Clarify progress vs defective-plan revision; no action or plan ranking code."""
from .plan_route_v2 import build_route as previous
def build_route(packet):
 body=previous(packet)
 clarification='''An unfinished supported objective can be retained through ordinary execution progress or interruption. A next step saying "reassess after one application" is a repeatable observation boundary, not proof the whole restoration objective ended. A deferred identification goal does not require a currently offered identification action to remain useful. Refer for an actual unsupported/obsolete future spend or changed objective, not merely because future availability or execution success is uncertain. Retention never claims the objective complete and never queues a command. Current public end condition, not step wording or generic uncertainty, distinguishes retained unfinished goals from completed goals.'''
 body['input'][0]['text']=clarification+'\n'+body['input'][0]['text']
 return body
