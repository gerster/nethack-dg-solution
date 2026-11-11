"""Reuse existing pure public-state effect calculators without live config imports."""
import importlib,sys,types,pathlib,copy,hashlib
ROOT=pathlib.Path(__file__).parent/'_effects'
NAMES=['item_id_healing_context', 'item_id_remove_curse_context', 'item_id_energy_context', 'item_id_conditional_context', 'item_id_weapon_state']
MODULES={name:importlib.import_module(__package__+'._effects.'+name)for name in NAMES}
def enrich(original):
 p=copy.deepcopy(original);dc=p.setdefault('decision_context',{'source':'supplied_player_public_fields_only','actions':{}});rows=dc.setdefault('actions',{})
 for key,a in p['legal_actions'].items():rows.setdefault(key,{'choice_key':key,'action':a['action']})
 MODULES['item_id_healing_context'].add_healing_effects(p)
 MODULES['item_id_remove_curse_context'].add_remove_curse_effects(p)
 MODULES['item_id_energy_context'].enrich_energy(p)
 MODULES['item_id_conditional_context'].enrich(p)
 MODULES['item_id_weapon_state'].enrich(p)
 assert p['legal_actions']==original['legal_actions']
 assert {k:v for k,v in p.items()if k!='decision_context'}=={k:v for k,v in original.items()if k!='decision_context'}
 return p
SOURCES={n+'.py':hashlib.sha256((ROOT/(n+'.py')).read_bytes()).hexdigest()for n in NAMES}
