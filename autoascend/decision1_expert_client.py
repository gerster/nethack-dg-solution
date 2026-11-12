"""Explicit compact expert transport. No native commands, retries or model fallback."""
import copy
import hashlib
import json
import urllib.error
import urllib.request
from .deepseek_advisor import DeepSeekClient, DeepSeekError, _keychain_key, _ENDPOINT
from .decision1_expert_context import build_expert_payload
from .expert_response_framing import decode_json_object
from .item_id_response import parse_response


class CompactInventoryExpert(DeepSeekClient):
    def __init__(self, *, model='anthropic/claude-opus-5.5', opener=urllib.request.urlopen,
                 key_loader=_keychain_key):
        if model not in ('anthropic/claude-opus-5.5','deepseek/deepseek-v4.1-flash-1017'):
            raise ValueError('Unqualified expert model')
        self.model = model
        self.reasoning = 'high'
        self.timeout = self.attempt_timeout = 180.
        self.max_tokens = 16384
        self.request_info = {}
        self.last_response = None
        self.opener = opener
        self.key_loader = key_loader

    def create(self, *, system, messages):
        self.request_info = {}
        self.last_response = None
        if len(messages) != 1 or messages[0].get('role') != 'user':
            raise DeepSeekError('config')
        from .item_id_advisor import SYSTEM
        from .item_id_prompt_profiles import select_system
        from .item_id_contract import validate_messages
        packet = json.loads(messages[0]['content'])
        expected, profile = select_system(SYSTEM, packet)
        validate_messages([{'role':'system','content':system},*messages], expected)
        original = copy.deepcopy(packet)
        payload, mapping = build_expert_payload(packet, self.model)
        if packet != original:
            raise DeepSeekError('request_mutation')
        body = json.dumps(payload).encode()
        self.request_info = {'transport':'compact_inventory_expert','prompt_profile':profile,
            'request_snapshot_id':packet['snapshot_id'],'reply_binding':'python_request_snapshot_v2',
            'request_sha256':hashlib.sha256(body).hexdigest(),'request_bytes':len(body),
            'system_sha256':hashlib.sha256(payload['messages'][0]['content'].encode()).hexdigest(),
            'actor_system_sha256':hashlib.sha256(system.encode()).hexdigest()}
        request = urllib.request.Request(_ENDPOINT, data=body,
            headers={'Authorization':'Bearer '+self.key_loader(),'Content-Type':'application/json'})
        try:
            with self.opener(request, timeout=180) as response:
                data = json.load(response)
        except urllib.error.HTTPError as error:
            meta = self._meta('transport_failure'); meta['http_status'] = error.code
            error.close()
            raise DeepSeekError('transport',meta) from None
        except (TimeoutError, urllib.error.URLError):
            raise DeepSeekError('transport',self._meta('transport_failure')) from None
        except (ValueError, UnicodeError):
            raise DeepSeekError('malformed',self._meta('malformed')) from None
        self.last_response = copy.deepcopy(data)
        result = super()._decode(data)
        if result.model != self.model:
            raise DeepSeekError('model_mismatch',result.metadata)
        try:
            decision, framing = decode_json_object(result.content[0].text)
            if decision.get('choice') not in mapping:
                raise ValueError('Unoffered expert choice')
            decision['choice'] = mapping[decision['choice']]
            bound = parse_response(json.dumps(decision),packet,
                planning=packet.get('scope')=='inventory_preparation_v1')
        except ValueError:
            meta = dict(result.metadata,stage='expert_response_validation',status='malformed',
                        raw_unaccepted_reply=result.content[0].text)
            raise DeepSeekError('malformed',meta) from None
        result.content[0].text = json.dumps(bound)
        result.metadata['response_framing'] = framing
        result.metadata['expert_model'] = self.model
        return result
