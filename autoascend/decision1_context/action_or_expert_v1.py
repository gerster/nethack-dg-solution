"""One bounded choice: original legal action or a non-executable expert referral."""
from .selected_candidate_v2 import build_request as selected
EXPERT='expert_advice'
PROFILE='''No persistent objective exists. Choose one currently offered inventory action, including continue when conservation is appropriate, OR request expert help. Routine single-step action selection/conservation does not require inventing a plan. Unidentified items and unavailable future actions alone do not require expert help. Use the expert when a concrete worthwhile new multi-stage/deferred objective requires planning, or a consequential unresolved item/resource tradeoff genuinely exceeds the supplied mechanics/facts. Expert referral executes no inventory command; a separate expert must return its own fresh bound decision and any plan. Do not invent actions or assume any proposed step already succeeded.'''
def build_request(packet):
 if packet.get('environment',{}).get('inventory_planning',{}).get('plan')is not None:raise ValueError('Existing objectives use the tested lifecycle bridge')
 body,mapping=selected(packet)
 if len(mapping)>=255:raise ValueError('No room for meta referral; full planner required without filtering actions')
 body['input'][0]['text']=PROFILE+'\n'+body['input'][0]['text']
 body['questions']['action']['instructions']+=' Select an offered item action or expert_advice. Expert_advice is a request for analysis, never an inventory command. Prefer a sufficient supported direct decision over unnecessary expert referral.'
 body['questions']['action']['criteria'][EXPERT]='Request a stronger inventory expert for a concrete valuable multi-stage/deferred objective needing a new plan, or a consequential unresolved choice beyond supplied facts/mechanics. This executes no command. Ordinary uncertain future availability, unidentified possessions, or a sensible continue decision are not themselves reasons to escalate.'
 mapping[EXPERT]=None
 return body,mapping
