"""Scope cached applicability knowledge to crafting capabilities, never rank actions."""
import json
from .selected_candidate import build_request as selected_request
import pathlib
CONDITIONS=json.loads(pathlib.Path(__file__).with_name('option_conditions_v2.json').read_text())
import json

def build_request(packet):
 body,mapping=selected_request(packet)
 observation=json.loads(body['input'][0]['text'].split('\n')[-1]);items={i['ref']:i for i in observation['items']};changed=[]
 for key,a in observation['legal_actions'].items():
  family=a['action'];profile=None
  if family in ('write','charge'):profile=family
  elif family=='read'and items.get(a.get('identify_target'),{}).get('known_type')=='magic marker':profile='read_identify'
  if profile:
   body['questions']['action']['criteria'][key]+=' APPLIES WHEN: '+CONDITIONS[profile];changed.append({'option':key,'profile':profile})
 return body,mapping,changed
