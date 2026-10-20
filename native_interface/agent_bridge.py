"""Opt-in in-process public native bridge; preserves AutoAscend's step path."""
import json
import uuid
from contextlib import nullcontext


class AgentBridge:
    def __init__(self, step, getter):
        self._step, self._getter = step, getter
        self.native_interface_enabled = True
        self._expected = None
        self.bound_inputs = 0
        self._session = uuid.uuid4().hex

    def native_request(self):
        raw = self._getter()
        if not raw:
            raise ValueError('Native public interface unavailable')
        request = json.loads(raw)
        request['session'] = self._session
        return request

    def bind_native_input(self, expected, action):
        if self._expected is not None or expected != self.native_request():
            raise ValueError('Stale or overlapping native input binding')
        self._expected = (json.loads(json.dumps(expected)), int(action))

    def step(self, action):
        if self._expected is not None:
            binding, self._expected = self._expected, None
            expected, expected_action = binding
            if expected != self.native_request() or int(action) != expected_action:
                raise ValueError('Native request changed before Agent.step')
            self.bound_inputs += 1
        result = self._step(int(action))
        return (result[0], result[1], result[2] or result[3], result[4]) if len(result) == 5 else result

    def debug_tiles(self, *args, **kwargs):
        return nullcontext()

    def debug_log(self, *args, **kwargs):
        return nullcontext()
