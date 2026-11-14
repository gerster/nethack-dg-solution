"""Bounded history of existing public calm packets, not another policy.

No engine memory, commands, legality changes, or inferred remaining nutrition.
Sampling at calm boundaries can miss intervening level changes and events.
"""
from collections import deque

RULES = '''public_progress summarizes sampled calm-boundary observations on the
same observed floor. Compare actual elapsed turns with map/experience gains,
carried-food estimates and offered strategic alternatives. Caller-attributed
turns are approximate accounting, not proof that an action was wasteful. A
carried-nutrition estimate delta can reflect pickup, dropping or identification;
it is not food consumed or exact nutrition remaining. Sparse samples can miss
intervening events. History is evidence for your choice, not a command to leave
or stay, a safety guarantee, or a fixed grinding/time threshold.'''


class PublicProgress:
    def __init__(self):
        self.key = None
        self.anchor = None
        self.samples = deque(maxlen=256)

    @staticmethod
    def _delta(before, after):
        out = dict(sample_span_turns=after['turn'] - before['turn'])
        for key in ('known_walkable_tiles', 'visited_known_tiles', 'xl',
                    'carried_nutrition_estimate'):
            a, b = before.get(key), after.get(key)
            out[key + '_delta'] = b-a if a is not None and b is not None else None
        a, b = before.get('turn_owners'), after.get('turn_owners')
        out['approximate_turn_owner_deltas'] = (
            dict(sorted(((key, b.get(key, 0)-a.get(key, 0)) for key in set(a) | set(b)),
                        key=lambda kv: (-kv[1], kv[0]))[:8])
            if a is not None and b is not None else None)
        return out

    def observe(self, packet, turn_owners=None):
        # Freshness rebuilding calls this repeatedly: identical observations
        # must produce identical wire context without consuming history.
        nav = packet.get('navigation', {})
        key = (tuple(packet['level']), packet.get('milestone'))
        sample = dict(turn=int(packet['turn']), xl=int(packet['hero']['xl']),
                      turn_owners=(dict(turn_owners) if turn_owners is not None else None))
        for name in ('known_walkable_tiles', 'visited_known_tiles', 'carried_nutrition_estimate'):
            value = nav.get(name)
            sample[name] = int(value) if value is not None else None
        if self.key != key or (self.samples and sample['turn'] < self.samples[-1]['turn']):
            self.key, self.anchor = key, sample
            self.samples.clear()
        if self.anchor is None:
            self.anchor = sample
        if self.samples and sample['turn'] == self.samples[-1]['turn']:
            self.samples[-1] = sample
        else:
            self.samples.append(sample)
        # Retain the last sample before the nominal window if available;
        # report its actual span rather than claiming exactly 250 turns.
        cutoff = sample['turn'] - 250
        while len(self.samples) > 1 and self.samples[1]['turn'] <= cutoff:
            self.samples.popleft()
        return dict(since_first_sample_on_observed_floor=self._delta(self.anchor, sample),
                    recent_sample_window=self._delta(self.samples[0], sample),
                    scope='Sampled public calm packets; same observed floor/milestone only. Intervening events may be missed. Missing history/counters UNKNOWN; no remaining-nutrition or prayer-timeout inference.')
