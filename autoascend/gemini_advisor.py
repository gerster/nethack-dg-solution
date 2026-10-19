"""Explicit Gemini-only transport; reuses legality/state binding and deadline guards.

The legacy provider flag 'deepseek' selects OpenRouter/executor infrastructure;
GEMINI_CACHED_CORE and the exact model select this route. No Anthropic fallback.
"""
import hashlib
import json
from pathlib import Path
from . import jf_config
from .deepseek_advisor import DeepSeekClient, DeepSeekError


def core_system():
    return Path(__file__).with_name('gemini_core.txt').read_text()


class GeminiClient(DeepSeekClient):
    def __init__(self):
        super().__init__()
        if (not getattr(jf_config, 'GEMINI_CACHED_CORE', False)
                or not getattr(jf_config, 'DEEPSEEK_STRATEGIC', False)
                or self.model != 'google/gemini-3.8-flash'
                or self.reasoning != 'low' or self.max_tokens != 8192):
            raise DeepSeekError('config', {'status': 'config_refused'})

    def _wire(self, messages):
        prefix = core_system()
        if (len(messages) != 2 or messages[0] != {'role': 'system', 'content': prefix}
                or messages[1]['role'] != 'user'):
            raise DeepSeekError('config', {'status': 'config_refused', 'detail': 'Gemini requires cached core and one current-state message'})
        try:
            state = json.loads(messages[1]['content'])
            assert isinstance(state['legal_actions'], dict) and state['legal_actions']
            assert isinstance(state['snapshot_id'], str)
            assert isinstance(state['decision_facts']['checks'], dict)
        except (ValueError, KeyError, AssertionError, TypeError):
            raise DeepSeekError('config', {'status': 'config_refused', 'detail': 'Gemini requires bound current public menu'}) from None
        self.request_info.update(transport='gemini_responses', core_sha256=hashlib.sha256(prefix.encode()).hexdigest(), requested_provider='google-vertex/global')
        return 'https://openrouter.ai/api/v1/responses', {
            'model': self.model,
            'input': [{'role': 'system', 'content': [{'type': 'input_text', 'text': prefix,
                       'prompt_cache_breakpoint': {'mode': 'explicit'}}]},
                      {'role': 'user', 'content': [{'type': 'input_text', 'text': messages[1]['content']}]}],
            'reasoning': {'effort': self.reasoning}, 'max_output_tokens': self.max_tokens,
            'provider': {'only': ['google-vertex/global'], 'allow_fallbacks': False,
                         'require_parameters': True, 'data_collection': 'deny'},
            'session_id': 'nethack-gemini-core-v1',
        }

    def _decode(self, data):
        if not isinstance(data, dict):
            raise DeepSeekError('malformed', self._meta('malformed'))
        usage = data.get('usage') or {}
        if not isinstance(usage, dict):
            raise DeepSeekError('malformed', self._meta('malformed'))
        text = ''.join(c.get('text', '') for o in data.get('output', [])
                       if o.get('type') == 'message' for c in o.get('content', [])
                       if c.get('type') == 'output_text')
        finish = 'stop' if data.get('status') == 'completed' else 'length' if data.get('status') == 'incomplete' else 'error'
        normalized = dict(id=data.get('id'), model=data.get('model'), provider=data.get('provider'),
                          choices=[{'finish_reason': finish, 'message': {'content': text}}],
                          usage=dict(prompt_tokens=usage.get('input_tokens'),
                                     completion_tokens=usage.get('output_tokens'),
                                     total_tokens=usage.get('total_tokens'), cost=usage.get('cost'),
                                     prompt_tokens_details=usage.get('input_tokens_details'),
                                     completion_tokens_details=usage.get('output_tokens_details')))
        result = super()._decode(normalized)
        result.metadata['raw_provider_usage'] = usage
        return result
