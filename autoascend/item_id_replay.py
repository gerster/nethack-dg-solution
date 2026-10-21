"""Default-off diagnostic replay of sealed PUBLIC item-ID decisions only.

Never a gameplay policy or efficacy arm. A mismatch refuses rather than querying
another model or silently choosing a different prefix. Normal execution still
binds and revalidates the selected legal action.
"""
import hashlib,json,copy
from pathlib import Path
from types import SimpleNamespace as S
from .deepseek_advisor import DeepSeekError

_FIELDS=('snapshot_id','environment','items','needs','safety','legal_actions')

def public_fixture_fields(packet):
    """Match public state for scripted choices, never recorded model responses.

    Only opaque native session and derived snapshot digest vary. Sequence,
    gameplay fields and legality must match; fresh execution stays bound.
    """
    result=copy.deepcopy({k:packet.get(k)for k in _FIELDS if k!='snapshot_id'})
    native=result.get('environment',{}).get('native_inventory')
    if isinstance(native,dict):native.pop('session',None)
    return result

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
        if data.get('scope')not in ('diagnostic_public_item_id_prefix_v1','diagnostic_public_choice_fixture_v1',
                                   'diagnostic_public_choice_then_live_v1') or not 1<=len(data['entries'])<=200:
            raise ValueError('Invalid recorded prefix scope/length')
        self.live_after_fixture=data['scope']=='diagnostic_public_choice_then_live_v1'
        self.fixture=data['scope'] in ('diagnostic_public_choice_fixture_v1','diagnostic_public_choice_then_live_v1')
        if self.fixture and any(set(e)!={'expected_public','fixture_choice'}or not isinstance(e['fixture_choice'],str)for e in data['entries']):
            raise ValueError('Invalid scripted public fixture entry')
        self.client=client;self.entries=data['entries'];self.index=0;self.failed=False
        self.sha256=spec['sha256'];self.source=data['source'];self.seed=data['seed']
    @property
    def live_after_prefix_ready(self):
        return self.live_after_fixture and not self.failed and self.index==len(self.entries)
    def create(self,*,system,messages):
        if self.failed:
            raise DeepSeekError('recorded_prefix_mismatch')
        if self.index==len(self.entries):
            if self.fixture and not self.live_after_fixture:
                raise DeepSeekError('scripted_fixture_exhausted')
            response=self.client.create(system=system,messages=messages)
            if not self.live_after_fixture:
                return response
            metadata=dict(getattr(response,'metadata',{}))
            metadata.setdefault('actual_api_call',True)
            metadata.update(diagnostic_fixture_sha256=self.sha256,
                            scripted_entries_completed=self.index)
            return S(content=response.content,metadata=metadata)
        self.client._wire([{'role':'system','content':system},*messages])
        packet=json.loads(messages[0]['content']);entry=self.entries[self.index]
        current=public_fixture_fields(packet)if self.fixture else {k:packet.get(k)for k in _FIELDS}
        if current!=entry['expected_public']:
            self.failed=True
            raise DeepSeekError('recorded_prefix_mismatch',{'prefix_sha256':self.sha256,'prefix_index':self.index})
        decision=({'snapshot_id':packet['snapshot_id'],'choice':entry['fixture_choice'],
                   'reason':'Scripted public-state diagnostic choice; not a model response or advice-quality result.'}
                  if self.fixture else entry['decision'])
        if (set(decision)!={'snapshot_id','choice','reason'}or decision['snapshot_id']!=packet['snapshot_id']
                or decision['choice']not in packet['legal_actions']):
            self.failed=True
            raise DeepSeekError('recorded_prefix_invalid_decision')
        index=self.index;self.index+=1
        return S(content=[S(type='text',text=json.dumps(decision))],metadata={
            'status':'scripted_public_fixture'if self.fixture else'recorded_prefix',
            'provider':'scripted_public_choice'if self.fixture else'recorded_public_decision',
            'model':self.client.model,'prefix_sha256':self.sha256,'prefix_index':index,
            'source':self.source,'source_seed':self.seed,'actual_api_call':False,
            'raw_usage':{'cost':0,'cache_read_tokens':0}})
