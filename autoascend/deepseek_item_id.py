"""Explicit item-ID-only DeepSeek transport; no broad strategic controller."""
from . import jf_config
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
        self.max_tokens = 8192
        self.timeout = self.attempt_timeout = 90.
        self.history_bytes = 100000
        self.request_info = {}

    def _wire(self, messages):
        # Reuse the exact public packet and identification-only menu validation.
        GeminiItemIDClient._wire(self, messages)
        route = jf_config.ITEM_ID_DEEPSEEK_ROUTE
        if route not in ('Relace', 'deepinfra/fp8', 'deepseek', 'inference-net/fp8'):
            raise DeepSeekError('config')
        self.request_info.update(transport='deepseek_item_id_chat', requested_provider=route)
        endpoint, payload = DeepSeekClient._wire(self, messages)
        payload['provider']['only'] = [route]
        return endpoint, payload

    def _decode(self, data):
        result = super()._decode(data)
        if result.model != self.model:
            raise DeepSeekError('model_mismatch')
        return result
