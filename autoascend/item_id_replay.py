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

def bound_public_fields(packet):
    """Complete public request equality across independently created sessions."""
    def canonical(value):
        if isinstance(value,dict):
            # History receipts also retain opaque broker snapshot digests.
            # Do not strip target refs, item hashes, native sequence/revision,
            # game times, plan contents or any other public gameplay evidence.
            return {k:canonical(v)for k,v in value.items()
                    if k not in ('snapshot_id','request_snapshot')}
        if isinstance(value,list):return [canonical(v)for v in value]
        return copy.deepcopy(value)
    result=canonical(packet)
    native=result.get('environment',{}).get('native_inventory')
    if isinstance(native,dict):native.pop('session',None)
    return result


def bound_public_digest(packet):
    return hashlib.sha256(json.dumps(bound_public_fields(packet),sort_keys=True,
                                    separators=(',',':')).encode()).hexdigest()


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
                                   'diagnostic_public_choice_then_live_v1','diagnostic_public_decisions_then_opportunity_v1') or not 1<=len(data['entries'])<=200:
            raise ValueError('Invalid recorded prefix scope/length')
        self.bound_opportunity=data['scope']=='diagnostic_public_decisions_then_opportunity_v1'
        self.opportunity_released=False
        self.opportunity=data.get('opportunity')
        if self.bound_opportunity:
            if (not isinstance(self.opportunity,dict)
                    or set(self.opportunity)not in ({'required_action'},{'required_preparation'})
                    or not isinstance(next(iter(self.opportunity.values())),dict)):
                raise ValueError('Invalid recorded opportunity binding')
            if 'required_preparation'in self.opportunity and self.opportunity['required_preparation']!={
                    'objective':'replenish_blocker_ammunition',
                    'outcome':'ammunition_ready_returned_to_solver'}:
                raise ValueError('Invalid recorded preparation binding')
            for entry in data['entries']:
                if (set(entry)!={'expected_public_sha256','decision'}
                        or not isinstance(entry['expected_public_sha256'],str)
                        or len(entry['expected_public_sha256'])!=64
                        or not isinstance(entry['decision'],dict) or 'snapshot_id'in entry['decision']):
                    raise ValueError('Invalid recorded bound decision')
        self.live_after_fixture=data['scope']=='diagnostic_public_choice_then_live_v1'
        self.fixture=data['scope'] in ('diagnostic_public_choice_fixture_v1','diagnostic_public_choice_then_live_v1')
        if self.fixture and any(set(e)!={'expected_public','fixture_choice'}or not isinstance(e['fixture_choice'],str)for e in data['entries']):
            raise ValueError('Invalid scripted public fixture entry')
        self.client=client;self.entries=data['entries'];self.index=0;self.failed=False
        self.sha256=spec['sha256'];self.source=data['source'];self.seed=data['seed']
    @property
    def live_after_prefix_ready(self):
        if self.bound_opportunity:return self.opportunity_released and not self.failed
        return self.live_after_fixture and not self.failed and self.index==len(self.entries)
    def create(self,*,system,messages):
        if self.failed:
            raise DeepSeekError('recorded_prefix_mismatch')
        if self.bound_opportunity:
            return self._create_bound_opportunity(system=system,messages=messages)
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

    def _create_bound_opportunity(self, *, system, messages):
        # Complete public equality first; only broker session/snapshot are opaque.
        # Never fall through to paid advice on a mismatching recorded prefix.
        self.client._wire([{'role':'system','content':system},*messages])
        packet=json.loads(messages[0]['content'])
        if self.index<len(self.entries):
            entry=self.entries[self.index]
            if bound_public_digest(packet)!=entry['expected_public_sha256']:
                self.failed=True
                raise DeepSeekError('recorded_prefix_mismatch',
                                    {'prefix_sha256':self.sha256,'prefix_index':self.index})
            from .item_id_response import parse_response
            try:
                decision=parse_response(json.dumps(entry['decision']),packet,
                                        planning=packet.get('scope')=='inventory_preparation_v1')
            except (ValueError,KeyError,TypeError):
                self.failed=True
                raise DeepSeekError('recorded_prefix_invalid_decision') from None
            index=self.index;self.index+=1
            return S(content=[S(type='text',text=json.dumps(decision))],metadata={
                'status':'recorded_bound_public_decision','provider':'recorded_public_decision',
                'model':self.client.model,'prefix_sha256':self.sha256,'prefix_index':index,
                'source':self.source,'source_seed':self.seed,'actual_api_call':False,
                'raw_usage':{'cost':0,'cache_read_tokens':0}})
        if not self.opportunity_released:
            if 'required_action'in self.opportunity:
                matched=self.opportunity['required_action']in packet.get('legal_actions',{}).values()
            else:
                preparation=packet
                for key in ('environment','inventory_preparation','inventory_situation_assessment',
                            'unfinished_work','blocked_task_preparation'):
                    preparation=preparation.get(key,{})if isinstance(preparation,dict)else {}
                preparation=preparation if isinstance(preparation,dict)else {}
                last=preparation.get('last')or {}
                last=last if isinstance(last,dict)else {}
                matched=(preparation.get('schema')=='blocked_task_preparation_v1'
                         and preparation.get('active')is None
                         and preparation.get('executing_step',False)is False
                         and all(last.get(k)==v for k,v in self.opportunity['required_preparation'].items())
                         and type(last.get('acquired_count'))is int and 1<=last['acquired_count']<=12)
            if (not matched
                    or packet.get('safety',{}).get('calm')is not True
                    or packet.get('safety',{}).get('normal_input')is not True):
                self.failed=True
                raise DeepSeekError('recorded_opportunity_mismatch',
                                    {'prefix_sha256':self.sha256,'prefix_index':self.index})
            self.opportunity_released=True
        response=self.client.create(system=system,messages=messages)
        metadata=dict(getattr(response,'metadata',{}))
        metadata.setdefault('actual_api_call',True)
        metadata.update(diagnostic_bound_prefix_sha256=self.sha256,
                        recorded_entries_completed=self.index,
                        opportunity_handoff_released=True)
        return S(content=response.content,metadata=metadata)
