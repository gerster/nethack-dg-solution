"""Reproducible offline Decision1 request assembly; never reads credentials or engine.

Live bot integration and native command/postcondition qualification remain untested.
"""
import copy,hashlib,json,pathlib
from .public_effects import enrich,SOURCES
from .action_descriptions import describe
ROOT=pathlib.Path(__file__).parent;PROFILE=ROOT/'candidate'
def build_request(public_packet):
 manifest=json.loads((PROFILE/'manifest.json').read_text());context=(PROFILE/'mechanics_context.txt').read_text();instruction=(PROFILE/'question_instruction.txt').read_text()
 assert hashlib.sha256(context.encode()).hexdigest()==manifest['context_sha256']
 assert hashlib.sha256(instruction.encode()).hexdigest()==manifest['instruction_sha256']
 assert SOURCES==manifest['public_effect_source_sha256'],'Public effect source drift'
 assert hashlib.sha256((ROOT/'action_descriptions.py').read_bytes()).hexdigest()==manifest['renderer_sha256'],'Description source drift'
 p=copy.deepcopy(public_packet);actions=p['legal_actions'];assert 2<=len(actions)<=255
 mapping={f'option_{i}':old for i,old in enumerate(actions)};reverse={v:k for k,v in mapping.items()};p['legal_actions']={k:actions[v]for k,v in mapping.items()}
 dc=p.get('decision_context',{}).get('actions',{})
 if dc:p['decision_context']['actions']={reverse[k]:dict(v,choice_key=reverse[k])for k,v in dc.items()if k in reverse}
 p=enrich(p);items={i['ref']:i for i in p['items']}
 body={'model':manifest['model'],'input':[{'type':'text','text':context+'\n'+json.dumps(p)}],'questions':{'action':{'type':'choice','instructions':instruction,'criteria':{k:describe(a,items)for k,a in p['legal_actions'].items()}}}}
 return body,mapping
