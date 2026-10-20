"""Default-off diagnostic replay of sealed PUBLIC item-ID decisions only.

Never a gameplay policy or efficacy arm. A mismatch refuses rather than querying
another model or silently choosing a different prefix. Normal execution still
binds and revalidates the selected legal action.
"""
import hashlib,json
from pathlib import Path
from types import SimpleNamespace as S
from .deepseek_advisor import DeepSeekError

_FIELDS=('snapshot_id','environment','items','needs','safety','legal_actions')

class RecordedPrefixClient:
    def __init__(self, client, spec):
        if not isinstance(spec,dict)or set(spec)!={'path','sha256'}:
            raise ValueError('Invalid recorded prefix specification')
        path=Path(spec['path'])
        if not path.is_absolute()or path.stat().st_size>1000000:
            raise ValueError('Invalid recorded prefix path/size')
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=spec['sha256']:
            raise ValueError('Recorded prefix hash mismatch')
        data=json.loads(raw)
        if data.get('scope')!='diagnostic_public_item_id_prefix_v1' or not 1<=len(data['entries'])<=200:
            raise ValueError('Invalid recorded prefix scope/length')
        self.client=client;self.entries=data['entries'];self.index=0;self.failed=False
        self.sha256=spec['sha256'];self.source=data['source'];self.seed=data['seed']
    def create(self,*,system,messages):
        if self.failed:
            raise DeepSeekError('recorded_prefix_mismatch')
        if self.index==len(self.entries):
            return self.client.create(system=system,messages=messages)
        self.client._wire([{'role':'system','content':system},*messages])
        packet=json.loads(messages[0]['content']);entry=self.entries[self.index]
        if {k:packet.get(k)for k in _FIELDS}!=entry['expected_public']:
            self.failed=True
            raise DeepSeekError('recorded_prefix_mismatch',{'prefix_sha256':self.sha256,'prefix_index':self.index})
        decision=entry['decision']
        if (set(decision)!={'snapshot_id','choice','reason'}or decision['snapshot_id']!=packet['snapshot_id']
                or decision['choice']not in packet['legal_actions']):
            self.failed=True
            raise DeepSeekError('recorded_prefix_invalid_decision')
        index=self.index;self.index+=1
        return S(content=[S(type='text',text=json.dumps(decision))],metadata={
            'status':'recorded_prefix','provider':'recorded_public_decision',
            'model':self.client.model,'prefix_sha256':self.sha256,'prefix_index':index,
            'source':self.source,'source_seed':self.seed,'actual_api_call':False,
            'raw_usage':{'cost':0,'cache_read_tokens':0}})
