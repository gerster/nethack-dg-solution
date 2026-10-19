"""Opt-in native input binding. No strategy, prompt interpretation or bot hook."""
import json
import uuid


class BoundInput:
    def __init__(self, getter, step):
        self._getter = getter
        self._step = step
        self._session = uuid.uuid4().hex
        self._consumed = set()

    def request(self):
        raw = self._getter()
        if not raw:
            raise ValueError('No instrumented native input request')
        return {'session': self._session, 'request': json.loads(raw)}

    def _validate(self, expected, key):
        # Exact request rebinding; malformed/stale/cross-session inputs consume no key.
        if expected != self.request():
            raise ValueError('Stale or foreign native input request')
        request = expected['request']
        sequence = request['sequence']
        if sequence in self._consumed:
            raise ValueError('Native request already consumed')
        if type(key) is not int or not 0 <= key <= 255:
            raise ValueError('Expected one byte input')
        return sequence

    def _send(self, expected, key):
        sequence = self._validate(expected, key)
        self._consumed.add(sequence)  # Never retry an uncertain execution exception.
        return self._step(key)

    def acknowledge_more(self, expected):
        if expected['request']['kind'] != 'more':
            raise ValueError('Not a native More request')
        return self._send(expected, 32)

    def begin_wield(self, expected):
        if expected['request']['kind'] != 'command':
            raise ValueError('Wield requires a native command boundary')
        result = self._send(expected, ord('w'))
        self._wield_question = self.request()
        return result

    def open_wield_menu(self, expected):
        if expected != getattr(self, '_wield_question', None):
            raise ValueError('Not this task-owned wield request')
        request = expected['request']
        if request['kind'] != 'question' or not request['prompt'].startswith('What do you want to wield?'):
            raise ValueError('Unexpected native wield continuation')
        result = self._send(expected, ord('*'))
        self._wield_question = None
        return result

    def respond(self, expected, key):
        self._validate(expected, key)
        request = expected['request']
        # This first consumer supports cancellation and unique menu item selection.
        # Generic key/question/text authorization is deliberately not implemented.
        if key != 27:
            rows = request.get('menu_rows', [])
            matches = [r for r in rows if r['selector'] == key and key != 0]
            if request['kind'] != 'menu' or len(matches) != 1:
                raise ValueError('Not an unambiguous native menu selection')
        return self._send(expected, key)
