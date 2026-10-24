"""Explicit item-ID-only DeepSeek transport; no broad strategic controller."""
import time
import json
import hashlib
import urllib.error
from . import jf_config
from .item_id_limits import DEEPSEEK_REQUEST_TIMEOUT, DEEPSEEK_MAX_COMPLETION_TOKENS
from .deepseek_advisor import DeepSeekClient, DeepSeekError
from .gemini_item_id import GeminiItemIDClient

class DeepSeekItemIDClient(DeepSeekClient):
    def __init__(self):
        if not jf_config.GEMINI_ITEM_ID or jf_config.ITEM_ID_PROVIDER != 'deepseek':
            raise DeepSeekError('config')
        self.model = jf_config.ITEM_ID_MODEL
        if self.model != 'deepseek/deepseek-v4.1-flash-1017':
            raise DeepSeekError('config')
        self.reasoning = 'high'
        self.max_tokens = DEEPSEEK_MAX_COMPLETION_TOKENS
        self.timeout = self.attempt_timeout = DEEPSEEK_REQUEST_TIMEOUT
        self.history_bytes = 100000
        self.request_info = {}

    def _wire(self, messages):
        # Reuse the exact public packet and identification-only menu validation.
        from .item_id_advisor import SYSTEM
        from .item_id_prompt_profiles import from_messages
        from .item_id_contract import validate_messages
        expected,profile=from_messages(SYSTEM,messages)
        if profile=='base':
            GeminiItemIDClient._wire(self, messages)
        else:
            validate_messages(messages,expected)
            self.request_info.update(core_sha256=hashlib.sha256(expected.encode()).hexdigest(),prompt_profile=profile)
        route = jf_config.ITEM_ID_DEEPSEEK_ROUTE
        if route not in ('Relace', 'deepinfra/fp8', 'deepseek', 'inference-net/fp8', 'auto'):
            raise DeepSeekError('config')
        self.request_info.update(transport='deepseek_item_id_chat', requested_provider=route, max_completion_tokens=self.max_tokens)
        endpoint, payload = DeepSeekClient._wire(self, messages)
        # JSON syntax is a transport constraint; public snapshot/action/plan
        # validation remains authoritative in ItemIDAdvisor.consult.
        # Binding belongs to this synchronous Python request, not a hash the
        # language model must copy. Validate the full internal packet first,
        # then withhold only the top-level broker snapshot from the wire.
        packet=json.loads(messages[1]['content'])
        self.request_info.update(reply_binding='python_request_snapshot_v2',
                                 request_snapshot_id=packet['snapshot_id'])
        visible={k:v for k,v in packet.items()if k!='snapshot_id'}
        payload['messages']=[dict(m)for m in payload['messages']]
        payload['messages'][1]['content']=json.dumps(visible,sort_keys=True)
        payload['response_format'] = {'type': 'json_object'}
        if route == 'auto':
            # Same model, verified routes, existing privacy/parameter constraints.
            payload['provider']['only'] = ['inference-net/fp8', 'deepinfra/fp8', 'Relace']
            payload['provider']['allow_fallbacks'] = True
        else:
            payload['provider']['only'] = [route]
        return endpoint, payload

    def _attempt(self, request, timeout):
        deadline = time.monotonic() + timeout
        for attempt in range(3):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('DeepSeek item-ID rate retry deadline')
            try:
                return super()._attempt(request, remaining)
            except urllib.error.HTTPError as error:
                if error.code != 429:
                    raise
                try:
                    delay = max(1., float(error.headers.get('Retry-After', 2 ** attempt)))
                except (ValueError, TypeError, AttributeError):
                    delay = float(2 ** attempt)
                remaining = deadline - time.monotonic()
                retry = attempt < 2 and delay < remaining
                self.request_info.setdefault('rate_events', []).append(
                    dict(status=429, attempt=attempt + 1, retry_after_seconds=delay,
                         retried=retry))
                if not retry:
                    raise
                error.close()
                time.sleep(delay)

    def _decode(self, data):
        result = super()._decode(data)
        if result.model != self.model:
            raise DeepSeekError('model_mismatch')
        return result
