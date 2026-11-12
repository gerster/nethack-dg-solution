"""Diagnostic public replay ending at an exact native or calm inventory boundary.

Never an efficacy arm. Any state mismatch permanently refuses without a paid
call; opaque sessions/digests alone are normalized by the existing replay code.
"""
import copy,hashlib,json
from pathlib import Path
from types import SimpleNamespace
from .item_id_replay import bound_public_digest
from .item_id_response import parse_response


class Decision1DiagnosticPrefix:
    def __init__(self, client, spec):
        if not isinstance(spec,dict) or set(spec)!={'path','sha256'}:
            raise ValueError('Invalid diagnostic prefix specification')
        path=Path(spec['path'])
        if not path.is_absolute() or path.stat().st_size>1000000:
            raise ValueError('Invalid diagnostic prefix path/size')
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=spec['sha256']:
            raise ValueError('Diagnostic prefix hash mismatch')
        data=json.loads(raw)
        boundaries = {
            'diagnostic_public_decisions_then_native_identify_v1': 'native_identify_menu',
            'diagnostic_public_decisions_then_calm_inventory_v1': 'calm_inventory_preparation',
            'diagnostic_public_decisions_closed_v1': None,
        }
        if data.get('scope') not in boundaries:
            raise ValueError('Unsupported diagnostic Decision1 prefix')
        entries=data.get('entries');opportunity=data.get('opportunity')
        if not isinstance(entries,list) or not 1<=len(entries)<=1000:
            raise ValueError('Invalid diagnostic prefix length')
        for e in entries:
            if (not isinstance(e,dict) or set(e)!={'expected_public_sha256','decision'}
                    or not isinstance(e['expected_public_sha256'],str) or len(e['expected_public_sha256'])!=64
                    or not isinstance(e['decision'],dict) or 'snapshot_id' in e['decision']):
                raise ValueError('Invalid diagnostic prefix entry')
        self.closed=boundaries[data['scope']] is None
        if self.closed and opportunity is not None:
            raise ValueError('Closed diagnostic must not have a live boundary')
        if not self.closed and (not isinstance(opportunity,dict) or set(opportunity)!={'expected_public_sha256','boundary'}
                or opportunity['boundary']!=boundaries[data['scope']]
                or not isinstance(opportunity['expected_public_sha256'],str)
                or len(opportunity['expected_public_sha256'])!=64):
            raise ValueError('Invalid diagnostic boundary')
        self.client=client;self.entries=entries;self.opportunity=opportunity
        self.index=0;self.failed=False;self.released=False;self.sha256=spec['sha256']
        self.source=data['source'];self.seed=data['seed']

    @property
    def live_after_prefix_ready(self):
        return self.released and not self.failed

    def create(self, *, system, messages):
        if self.failed:raise ValueError('Diagnostic prefix already refused')
        try:
            from .item_id_advisor import SYSTEM
            from .item_id_prompt_profiles import select_system
            from .item_id_contract import validate_messages
            if len(messages)!=1 or messages[0].get('role')!='user':
                raise ValueError('Invalid diagnostic envelope')
            packet=json.loads(messages[0]['content']);expected,_=select_system(SYSTEM,packet)
            validate_messages([{'role':'system','content':system},*messages],expected)
            if self.index<len(self.entries):
                entry=self.entries[self.index]
                if bound_public_digest(packet)!=entry['expected_public_sha256']:
                    raise ValueError('Diagnostic prefix public state mismatch')
                decision=parse_response(json.dumps(entry['decision']),packet,
                                        planning=packet.get('scope')=='inventory_preparation_v1')
                index=self.index;self.index+=1
                return SimpleNamespace(content=[SimpleNamespace(type='text',text=json.dumps(decision))],metadata={
                    'status':'recorded_bound_public_decision','provider':'recorded_public_decision',
                    'model':'diagnostic_recorded_public_decision','actual_api_call':False,
                    'raw_usage':{'cost':0},'prefix_sha256':self.sha256,'prefix_index':index,
                    'source':self.source,'source_seed':self.seed})
            if self.closed:
                raise ValueError('Closed diagnostic prefix exhausted; no live model call')
            if not self.released:
                if bound_public_digest(packet)!=self.opportunity['expected_public_sha256']:
                    raise ValueError('Diagnostic boundary public state mismatch')
                if self.opportunity['boundary']=='native_identify_menu':
                    from .decision1_native_menu import build_request
                    build_request(packet)  # Active effect, refs and offered choices.
                elif (packet.get('scope')!='inventory_preparation_v1'
                        or packet.get('decision_boundary') is not None
                        or packet.get('safety',{}).get('calm') is not True
                        or packet.get('safety',{}).get('normal_input') is not True
                        or packet.get('environment',{}).get('identify_effect_already_active')):
                    raise ValueError('Diagnostic boundary is not calm inventory preparation')
                self.released=True
        except Exception:
            self.failed=True
            raise
        result=self.client.create(system=system,messages=copy.deepcopy(messages))
        return SimpleNamespace(content=result.content,metadata=dict(getattr(result,'metadata',{}),
            diagnostic_bound_prefix_sha256=self.sha256,recorded_entries_completed=self.index,
            opportunity_handoff_released=True))
