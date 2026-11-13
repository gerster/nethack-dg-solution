"""Direct Decision 1 transport, instantiated only by explicit callers.

No model fallback. Explicit live callers preserve pending decisions across
transient outages with backoff and watchdog heartbeats. Offline callers retain
bounded fail-fast controls. Preserve permanent failures for broker
backoff; credentials never enter metadata. Rolling pacing is per process, so
multi-game qualification must separately size aggregate API concurrency.
"""
from collections import deque
import json
import math
import os
from pathlib import Path
from email.utils import parsedate_to_datetime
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
                 clock=time.monotonic, sleeper=time.sleep, max_service_attempts=1,
                 recover_transient=False, agent=None):
        if type(max_service_attempts) is not int or not 1 <= max_service_attempts <= 3:
            raise ValueError("Service attempts must be between one and three")
        self.recover_transient = recover_transient
        self.agent = agent
        self._service_waiting = False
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
        if not self.recover_transient:
            return self._call_once(body)
        # No game command is issued while this same decision is pending.
        # Each request remains bounded; successive outage bursts back off rather
        # than latching the policy off or throwing the live game away.
        total = failures = 0
        agent = self.agent
        started = self.clock()
        previous_deadline = getattr(agent, '_advisor_request_deadline', None)
        try:
            while True:
                self._heartbeat(90.)
                try:
                    value = self._call_once(body)
                    total += self.last_attempts
                    if failures and agent is not None:
                        agent.log('DECISION1 service_recovered '+json.dumps(dict(http_attempts=total)))
                    return value
                except Decision1TransportError as error:
                    total += self.last_attempts
                    status = error.metadata.get('http_status')
                    transient = (status in (429,500,502,503,504)
                                 or error.metadata.get('status') == 'transport_failure')
                    if not transient:
                        raise
                    failures += 1
                    self._service_waiting = True
                    delay = min(300., 30. * 2 ** min(failures-1,4))
                    delay = max(delay,error.metadata.get('retry_after_seconds',0.))
                    if agent is not None:
                        agent.log('DECISION1 service_wait '+json.dumps(dict(
                            http_status=status, retry_after_seconds=delay,
                            failed_bursts=failures, http_attempts=total,
                            game_inputs=0)))
                    until = self.clock()+delay
                    while self.clock() < until:
                        chunk = min(30.,until-self.clock())
                        self._heartbeat(chunk+30.)
                        self.sleeper(chunk)
        finally:
            self.last_attempts = total
            if agent is not None:
                self._service_waiting = False
                self._publish_service_lease(None)
                agent._decision1_service_deadline = None
                agent._decision1_service_finished = self.clock()
                agent._advisor_request_deadline = previous_deadline
                agent._advisor_request_finished = self.clock()
                if previous_deadline is None:
                    agent._decision1_wait_accounted = True
                    agent._advisor_wait_seconds = float(getattr(agent,'_advisor_wait_seconds',0.)) + max(0.,self.clock()-started)

    def _heartbeat(self, seconds):
        if self.agent is not None:
            self.agent._decision1_service_deadline = self.clock()+seconds
            if self._service_waiting:
                self._publish_service_lease(self.agent._decision1_service_deadline)

    def _publish_service_lease(self, deadline):
        directory = os.environ.get('JF_LOG_DIR')
        if not directory:
            return
        path = Path(directory)/f'decision1-service-{os.getpid()}.json'
        if deadline is None:
            path.unlink(missing_ok=True)
            return
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(pid=os.getpid(),deadline=deadline)))
        temporary.replace(path)

    def _call_once(self, body):
        self.last_attempts = 0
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
                self._heartbeat(90.)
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
                    self._heartbeat(30.)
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
                        self._heartbeat(delay+30.)
                        self.sleeper(delay)
                        continue
                    failure = Decision1TransportError('http_error', http_status=status)
                    failure.metadata['http_attempts'] = attempt
                    if retry_after is not None:
                        try:
                            retry_seconds = (float(int(retry_after)) if retry_after.strip().isdigit()
                                else parsedate_to_datetime(retry_after).timestamp()-time.time())
                            if math.isfinite(retry_seconds):
                                failure.metadata['retry_after_seconds'] = max(0.,retry_seconds)
                        except (ValueError,TypeError,OverflowError):
                            pass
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
