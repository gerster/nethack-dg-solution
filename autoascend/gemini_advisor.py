"""Explicit Gemini-only transport; reuses legality/state binding and deadline guards.

The legacy provider flag 'deepseek' selects OpenRouter/executor infrastructure;
GEMINI_CACHED_CORE and the exact model select this route. No Anthropic fallback.
"""
import hashlib
import fcntl
import os
import time
import urllib.error
import json
from pathlib import Path
from . import jf_config
from .deepseek_advisor import DeepSeekClient, DeepSeekError, _transport_attempt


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

    def _rate_slot(self, cooldown=None):
        # One batch-scoped reservation ledger across workers. This limits bursts,
        # never consultations or spend. No credentials or game state are stored.
        directory = os.environ.get('JF_LOG_DIR')
        if not directory:
            raise DeepSeekError('config', {'status': 'config_refused', 'detail': 'Gemini gameplay pacing needs batch log directory'})
        path = Path(directory) / 'gemini-rate.json'
        with path.open('a+') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.seek(0)
            try:
                state = json.load(stream)
            except ValueError:
                state = {}
            now = time.time()
            interval = max(6., min(30., float(state.get('interval', 6.))))
            if cooldown is not None:
                state.update(interval=min(30., interval * 2), next_start=max(float(state.get('next_start', 0)), now + cooldown))
                wait = 0.
            else:
                start = max(now, float(state.get('next_start', 0)))
                wait = start - now
                state.update(interval=interval, next_start=start + interval)
            stream.seek(0);stream.truncate();json.dump(state, stream);stream.flush()
            return wait

    def _attempt(self, request, timeout):
        deadline = time.monotonic() + timeout
        rate_events = self.request_info.setdefault('rate_events', [])
        while True:
            wait = self._rate_slot()
            remaining = deadline - time.monotonic()
            if wait >= remaining:
                time.sleep(max(0., remaining))
                raise TimeoutError('Gemini pacing deadline')
            if wait:
                time.sleep(wait)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Gemini pacing deadline')
            try:
                return _transport_attempt(request, remaining)
            except urllib.error.HTTPError as error:
                if error.code != 429:
                    raise
                try:
                    cooldown = max(1., float(error.headers.get('Retry-After', 30)))
                except (ValueError, TypeError, AttributeError):
                    cooldown = 30.
                self._rate_slot(cooldown=cooldown)
                rate_events.append({'status': 429, 'retry_after_seconds': cooldown})
                error.close()
                if deadline - time.monotonic() <= cooldown:
                    time.sleep(max(0., deadline - time.monotonic()))
                    raise TimeoutError('Gemini rate-limit deadline') from None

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
