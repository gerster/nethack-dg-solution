"""Direct Decision 1 transport, instantiated only by explicit callers.

No model fallback. Explicit callers may retry HTTP503 at most twice. Preserve final failures for broker
backoff; credentials never enter metadata. Rolling pacing is per process, so
multi-game qualification must separately size aggregate API concurrency.
"""
from collections import deque
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request


class Decision1TransportError(RuntimeError):
    def __init__(self, status, *, http_status=None):
        super().__init__('Decision 1 '+status)
        self.metadata = {'transport': 'google_decision1_direct', 'status': status,
                         'model': 'gemini-decision-1', 'actual_cost': None}
        if http_status is not None:
            self.metadata['http_status'] = http_status


def _keychain_key():
    try:
        result = subprocess.run(['security', 'find-generic-password', '-s',
                                 'gemini api key', '-w'], capture_output=True,
                                check=True, timeout=10)
        key = result.stdout.decode().strip()
    except Exception:
        raise Decision1TransportError('credential_unavailable') from None
    if not key:
        raise Decision1TransportError('credential_unavailable')
    return key


class Decision1Transport:
    ENDPOINT = 'https://generativelanguage.googleapis.com/v1beta/decisions'

    def __init__(self, *, key_loader=_keychain_key, opener=urllib.request.urlopen,
                 clock=time.monotonic, sleeper=time.sleep, max_service_attempts=1):
        if type(max_service_attempts) is not int or not 1 <= max_service_attempts <= 3:
            raise ValueError("Service attempts must be between one and three")
        self.max_service_attempts = max_service_attempts
        self.last_attempts = 0
        self.key_loader = key_loader
        self.opener = opener
        self.clock = clock
        self.sleeper = sleeper
        self.history = deque()
        self.key = None
        self.lock = threading.Lock()

    def __call__(self, body):
        if (not isinstance(body, dict) or body.get('model') != 'gemini-decision-1'
                or not isinstance(body.get('questions'), dict)
                or not body['questions']
                or any(q.get('type') != 'choice' for q in body['questions'].values())):
            raise Decision1TransportError('invalid_request')
        data = json.dumps(body).encode()
        with self.lock:
            # Reserve observed largest input plus headroom, at least40k. Unknown
            # new sizes can still get429; report that first refusal, never retry.
            reserve = max(40000, max((n for _, n in self.history), default=0))
            while True:
                now = self.clock()
                while self.history and self.history[0][0] <= now - 60:
                    self.history.popleft()
                if not self.history or sum(n for _, n in self.history) + reserve <= 750000:
                    break
                self.sleeper(max(.01, min(60., self.history[0][0]+60-now)))
            if self.key is None:
                self.key = self.key_loader()
                if not isinstance(self.key, str) or not self.key:
                    raise Decision1TransportError('credential_unavailable')
            request = urllib.request.Request(self.ENDPOINT, data=data,
                        headers={'x-goog-api-key': self.key, 'Content-Type': 'application/json'})
            self.last_attempts = 0
            for attempt in range(1, self.max_service_attempts + 1):
                self.last_attempts = attempt
                try:
                    with self.opener(request, timeout=25) as response:
                        value = json.load(response)
                    break
                except urllib.error.HTTPError as error:
                    status = error.code
                    retry_after = error.headers.get('Retry-After') if error.headers else None
                    error.close()
                    delay = float(2 ** (attempt - 1))
                    allowed = status == 503 and attempt < self.max_service_attempts
                    if retry_after is not None:
                        # Unknown/date/long advice fails closed, never retry sooner.
                        if retry_after.strip().isdigit() and int(retry_after) <= 15:
                            delay = max(delay, int(retry_after))
                        else:
                            allowed = False
                    if allowed:
                        self.sleeper(delay)
                        continue
                    failure = Decision1TransportError('http_error', http_status=status)
                    failure.metadata['http_attempts'] = attempt
                    raise failure from None
                except (TimeoutError, urllib.error.URLError):
                    raise Decision1TransportError('transport_failure') from None
                except (ValueError, UnicodeError):
                    raise Decision1TransportError('invalid_response') from None
            if not isinstance(value, dict):
                raise Decision1TransportError('invalid_response')
            usage = value.get('usage')
            tokens = usage.get('total_input_tokens') if isinstance(usage, dict) else None
            if type(tokens) is not int or tokens < 0:
                raise Decision1TransportError('invalid_usage')
            self.history.append((self.clock(), tokens))
            return value
