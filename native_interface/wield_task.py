"""Bounded carried-weapon transaction; all identity/receipts are public text."""
import re


def identity(text):
    return re.sub(r' \((?:weapon in hand|wielded|alternate weapon; not wielded)\)', '', text)


def inventory(observation):
    texts, letters = observation[6], observation[7]
    return {int(letter): bytes(text).split(b'\0')[0].decode('latin1')
            for letter, text in zip(letters, texts) if int(letter)}


class WieldTask:
    def __init__(self, letter, text):
        self.letter, self.text = letter, identity(text)
        self.status = 'pending'
        self.reason = None

    def run(self, bound, observation):
        if self.status != 'pending':
            raise ValueError('Task cannot be restarted')
        if identity(inventory(observation).get(self.letter, '')) != self.text:
            self.status, self.reason = 'blocked', 'target missing or changed'
            return observation
        self.status = 'executing'
        try:
            observation, done = bound.begin_wield(bound.request())
            if done:
                raise ValueError('Game ended during wield')
            observation, done = bound.open_wield_menu(bound.request())
            if done:
                raise ValueError('Game ended during selection')
            request = bound.request()
            rows = request['request'].get('menu_rows', [])
            # Match public slot AND displayed identity; never use native object IDs.
            matches = [r for r in rows if r['selector'] == self.letter
                and identity(r['text'][4:]) == self.text]
            if len(matches) != 1:
                raise ValueError('Target not uniquely offered on current page')
            observation, done = bound.respond(request, self.letter)
            for _ in range(4):
                if done or bound.request()['request']['kind'] != 'more':
                    break
                observation, done = bound.acknowledge_more(bound.request())
            text = inventory(observation).get(self.letter, '')
            if done or bound.request()['request']['kind'] != 'command':
                raise ValueError('Wield did not return to command input')
            if identity(text) != self.text or '(weapon in hand)' not in text:
                raise ValueError('Expected weapon-in-hand receipt absent')
            self.status = 'completed'
        except (ValueError, RuntimeError) as error:
            self.status, self.reason = 'unresolved', str(error)
        return observation
