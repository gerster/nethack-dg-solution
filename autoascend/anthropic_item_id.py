"""Approved Haiku transport for the existing bounded identification-only planner."""
import hashlib
import time
from types import SimpleNamespace
from . import jf_config
from .item_id_contract import validate_messages


class AnthropicItemIDClient:
    def __init__(self, client=None):
        if (not jf_config.GEMINI_ITEM_ID or jf_config.ITEM_ID_PROVIDER != 'anthropic'
                or jf_config.ITEM_ID_MODEL != 'claude-haiku-5-5'):
            raise ValueError('Unapproved identification-only model configuration')
        self.model = jf_config.ITEM_ID_MODEL
        self.client = client

    def create(self, *, system, messages):
        from .item_id_advisor import SYSTEM
        if system != SYSTEM:
            raise ValueError('Unexpected identification-only system context')
        validate_messages([{'role': 'system', 'content': system}, *messages], SYSTEM)
        from .haiku_items import HaikuItems
        options = HaikuItems._request_options(2048)
        if options['model'] != self.model or jf_config.ITEM_ADVISOR_PROVIDER != 'anthropic':
            raise ValueError('Conflicting Haiku request configuration')
        if self.client is None:
            import anthropic
            from .haiku_items import _key
            self.client = anthropic.Anthropic(api_key=_key(), timeout=30.0, max_retries=2)
        started = time.monotonic()
        response = self.client.messages.create(
            **options,
            system=[{'type': 'text', 'text': system,
                     'cache_control': {'type': 'ephemeral'}}],
            messages=messages)
        usage = response.usage
        return SimpleNamespace(content=response.content, metadata={
            'transport': 'anthropic_item_id_messages',
            'requested_model': self.model,
            'response_model': getattr(response, 'model', None),
            'stop_reason': getattr(response, 'stop_reason', None),
            'stop_sequence': getattr(response, 'stop_sequence', None),
            'system_sha256': hashlib.sha256(system.encode()).hexdigest(),
            'usage': usage.model_dump() if hasattr(usage, 'model_dump') else dict(usage),
            'latency_seconds': time.monotonic() - started})
