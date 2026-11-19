"""Opt-in OpenRouter DeepSeek transport for calm item consultation.

Transport only: no native-state inspection, command execution, unbounded retries, or
fallback to Anthropic. Reasoning text is never used as executable output.
"""
import getpass
import hashlib
import json
import math
import queue
import socket
import threading
import time
import subprocess
import urllib.error
import urllib.request
from types import SimpleNamespace

from . import jf_config

_ENDPOINT = 'https://openrouter.ai/api/v1/chat/completions'
_EFFORTS = {'none', 'low', 'medium', 'high', 'xhigh', 'max'}


class DeepSeekError(Exception):
    def __init__(self, kind, metadata=None):
        self.kind = kind
        self.metadata = dict(metadata or {})
        self.metadata.setdefault('status', kind)
        super().__init__(kind)


def _text(value):
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return ''
    return '\n'.join(block.get('text', '') for block in value
                     if isinstance(block, dict) and block.get('type') == 'text'
                     and isinstance(block.get('text'), str))


def _int(value, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(name)
    return value


def _number(value, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(name)
    return value


def _keychain_key():
    try:
        account = getpass.getuser()
        result = subprocess.run(
            ['security', 'find-generic-password', '-s', 'openrouter-api-key',
             '-a', account, '-w'],
            capture_output=True, text=True, timeout=10, check=False)
    except Exception:  # noqa: BLE001
        raise DeepSeekError('transport', {'status': 'transport_failure', 'stage': 'keychain'}) from None
    if result.returncode != 0:
        raise DeepSeekError('transport', {'status': 'transport_failure', 'stage': 'keychain'}) from None
    key = (result.stdout or '').strip()
    if not key:
        raise DeepSeekError('transport', {'status': 'transport_failure', 'stage': 'keychain'}) from None
    return key


def _transport_attempt(request, timeout):
    # A wall-clock bound also covers slow/trickling response bodies. A late
    # response is discarded; the game never consumes advice from that attempt.
    result = queue.Queue(maxsize=1)
    def fetch():
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                value = (response.read(), getattr(response, 'status', 200))
            result.put((True, value))
        except Exception as error:
            result.put((False, error))
    threading.Thread(target=fetch, daemon=True).start()
    try:
        ok, value = result.get(timeout=timeout)
    except queue.Empty:
        raise TimeoutError('DeepSeek attempt deadline') from None
    if not ok: raise value
    return value


class _Messages:
    def __init__(self, client):
        self._client = client

    def create(self, **options):
        return self._client.create(**options)


class DeepSeekClient:
    def __init__(self):
        if getattr(jf_config, 'ITEM_ADVISOR_PROVIDER', 'anthropic') != 'deepseek':
            raise DeepSeekError('config', {'status': 'config_refused'})
        self.model = getattr(jf_config, 'DEEPSEEK_MODEL', None)
        self.reasoning = getattr(jf_config, 'DEEPSEEK_REASONING', None)
        self.max_tokens = getattr(jf_config, 'DEEPSEEK_MAX_TOKENS', None)
        self.timeout = getattr(jf_config, 'DEEPSEEK_TIMEOUT', None)
        self.history_bytes = getattr(jf_config, 'DEEPSEEK_HISTORY_BYTES', 2000000)
        if not isinstance(self.model, str) or not self.model:
            raise DeepSeekError('config', {'status': 'config_refused'})
        if self.reasoning not in _EFFORTS:
            raise DeepSeekError('config', {'status': 'config_refused'})
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens <= 0:
            raise DeepSeekError('config', {'status': 'config_refused'})
        if isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float)) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise DeepSeekError('config', {'status': 'config_refused'})
        if isinstance(self.history_bytes, bool) or not isinstance(self.history_bytes, int) or self.history_bytes <= 0:
            raise DeepSeekError('config', {'status': 'config_refused'})
        self.timeout = min(float(self.timeout), 120.0)
        self.attempt_timeout = min(60.0, self.timeout)
        self.messages = _Messages(self)
        self.request_info = {}

    def _meta(self, status):
        return {'status': status, 'provider': 'UNKNOWN', 'model': 'UNKNOWN',
                'id': 'UNKNOWN', 'stop_reason': 'UNKNOWN', 'raw_usage': {},
                'effort': self.reasoning, 'timeout': self.timeout, **self.request_info}

    def _wire(self, messages):
        payload = {
            'model': self.model,
            'messages': messages,
            'max_tokens': self.max_tokens,
            'reasoning': {'effort': self.reasoning},
            'provider': {'only': ['Relace'], 'allow_fallbacks': False,
                         'require_parameters': True, 'data_collection': 'deny'},
        }
        return _ENDPOINT, payload

    def _attempt(self, request, timeout):
        return _transport_attempt(request, timeout)

    def create(self, **options):
        self.request_info = {}
        system = _text(options.get('system'))
        supplied = options.get('messages')
        if not isinstance(supplied, list):
            raise DeepSeekError('malformed', self._meta('malformed'))
        messages = []
        if system.strip():
            messages.append({'role': 'system', 'content': system})
        for message in supplied:
            if not isinstance(message, dict) or message.get('role') not in ('user', 'assistant'):
                raise DeepSeekError('malformed', self._meta('malformed'))
            content = _text(message.get('content'))
            if not content.strip():
                raise DeepSeekError('malformed', self._meta('malformed'))
            messages.append({'role': message['role'], 'content': content})
        if not any(row['role'] == 'user' for row in messages):
            raise DeepSeekError('malformed', self._meta('malformed'))
        endpoint, payload = self._wire(messages)
        body = json.dumps(payload).encode('utf-8')
        self.request_info.update(request_sha256=hashlib.sha256(body).hexdigest(),
                                 request_bytes=len(body), message_count=len(messages),
                                 system_sha256=hashlib.sha256(system.encode()).hexdigest())
        credential = _keychain_key()
        credential_digest = hashlib.sha256(credential.encode()).digest()
        if credential_digest == getattr(self, '_rejected_credential_digest', None):
            # OpenRouter rejected this key earlier in this client. Re-read
            # Keychain so a legitimately replaced key can take effect.
            metadata = self._meta('transport_failure')
            metadata.update(stage='credential_previously_rejected', http_status=401, attempts=[])
            raise DeepSeekError('transport', metadata)
        request = urllib.request.Request(
            endpoint, data=body,
            headers={'Authorization': 'Bearer ' + credential,
                     'Content-Type': 'application/json'},
            method='POST')
        deadline = time.monotonic() + self.timeout
        attempts = []
        for attempt in range(2):
            remaining = deadline - time.monotonic()
            if remaining <= 0: break
            try:
                raw, http_status = self._attempt(request, min(self.attempt_timeout, remaining))
                attempts.append({'status': 'success'})
                self.request_info['attempts'] = attempts
                break
            except urllib.error.HTTPError as error:
                # Payment/auth/provider errors are not slow-call retries.
                if error.code == 401:
                    self._rejected_credential_digest = credential_digest
                attempts.append({'status': 'http_error', 'http_status': error.code})
                self.request_info['attempts'] = attempts
                meta = self._meta('transport_failure')
                meta['http_status'] = error.code
                raise DeepSeekError('transport', meta) from None
            except Exception as error:
                reason = error.reason if isinstance(error, urllib.error.URLError) else error
                timed_out = isinstance(reason, (TimeoutError, socket.timeout))
                attempts.append({'status': 'timeout' if timed_out else 'transport_failure'})
                self.request_info['attempts'] = attempts
                if not timed_out:
                    raise DeepSeekError('transport', self._meta('transport_failure')) from None
        else:
            raise DeepSeekError('transport', self._meta('transport_failure')) from None
        if not attempts or attempts[-1]['status'] != 'success':
            raise DeepSeekError('transport', self._meta('transport_failure')) from None
        try:
            data = json.loads(raw.decode('utf-8'))
        except Exception:  # noqa: BLE001
            meta = self._meta('malformed')
            meta['http_status'] = http_status
            raise DeepSeekError('malformed', meta) from None
        return self._decode(data)

    def _decode(self, data):
        meta = self._meta('malformed')
        if not isinstance(data, dict):
            raise DeepSeekError('malformed', meta)
        meta['provider'] = data.get('provider') or data.get('provider_name') or 'UNKNOWN'
        meta['model'] = data.get('model') or 'UNKNOWN'
        meta['id'] = data.get('id') or 'UNKNOWN'
        choices = data.get('choices')
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise DeepSeekError('malformed', meta)
        choice = choices[0]
        finish = choice.get('finish_reason')
        meta['stop_reason'] = finish if isinstance(finish, str) else 'UNKNOWN'
        usage = data.get('usage')
        if not isinstance(usage, dict):
            raise DeepSeekError('malformed', meta)
        try:
            prompt_tokens = _int(usage.get('prompt_tokens'), 'prompt_tokens')
            completion_tokens = _int(usage.get('completion_tokens'), 'completion_tokens')
            if prompt_tokens is None or completion_tokens is None:
                raise ValueError('required_token_counts')
            total_tokens = _int(usage.get('total_tokens'), 'total_tokens')
            details = usage.get('completion_tokens_details') or {}
            prompt_details = usage.get('prompt_tokens_details') or {}
            if not isinstance(details, dict) or not isinstance(prompt_details, dict):
                raise ValueError('token_details')
            reasoning_tokens = _int(details.get('reasoning_tokens'), 'reasoning_tokens')
            cache_read = _int(prompt_details.get('cached_tokens', usage.get('cache_read_input_tokens')),
                              'cached_tokens')
            cache_write = _int(prompt_details.get('cache_write_tokens', usage.get('cache_creation_input_tokens')),
                               'cache_write_tokens')
            cost = _number(usage.get('cost'), 'cost')
        except ValueError as error:
            meta['detail'] = str(error)
            raise DeepSeekError('malformed', meta) from None
        raw_usage = {'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens,
                     'total_tokens': total_tokens, 'reasoning_tokens': reasoning_tokens,
                     'cache_read_tokens': cache_read, 'cache_write_tokens': cache_write,
                     'cost': cost}
        meta['raw_usage'] = raw_usage
        if finish != 'stop':
            meta['status'] = 'truncated' if finish == 'length' else 'rejected'
            raise DeepSeekError(meta['status'], meta)
        message = choice.get('message')
        content = message.get('content') if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            meta['status'] = 'empty'
            raise DeepSeekError('empty', meta)
        usage_object = SimpleNamespace(
            input_tokens=prompt_tokens, output_tokens=completion_tokens,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_write)
        meta['status'] = 'success'
        return SimpleNamespace(
            content=[SimpleNamespace(type='text', text=content)],
            usage=usage_object, stop_reason=finish, provider=meta['provider'],
            model=meta['model'], id=meta['id'], response_id=meta['id'],
            raw_usage=raw_usage, effort=self.reasoning, timeout=self.timeout,
            metadata=meta)
