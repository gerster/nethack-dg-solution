"""Versioned offline candidate; reuses locked base request and scoped static knowledge."""
import pathlib,json,hashlib
from .crafting_conditions_v2 import build_request as scoped_request
ROOT=pathlib.Path(__file__).parent

def build_request(packet):
 m=json.loads((ROOT/'candidate_v2/manifest.json').read_text())
 for name,key in [('candidate/manifest.json','base_manifest_sha256'),('option_conditions_v2.json','conditions_sha256'),('crafting_conditions_v2.py','scope_source_sha256')]:
  assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==m[key],name+' drift'
 body,mapping,profiles=scoped_request(packet)
 return body,mapping
