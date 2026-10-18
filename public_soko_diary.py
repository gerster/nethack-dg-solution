"""Read-only snapshots of existing public controller plans; never policy input."""
import hashlib
import json
from numbers import Integral
from pathlib import Path


def plain(value):
    if value is None or isinstance(value, (str, bool, float)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, dict):
        return [[plain(k), plain(v)] for k, v in value.items()]
    if isinstance(value, (set, frozenset)):
        return sorted((plain(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True))
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    raise TypeError('Unsupported public controller value: ' + type(value).__name__)


class PublicSokoDiary:
    def __init__(self, directory, pid, game):
        self.path = Path(directory) / f'soko-controller-{pid}-{game}.jsonl'
        self.cached = {}
        self.previous = None
        self.last_checkpoint = -50
        self.generation = 0

    def observe(self, agent, obs, action, steps):
        b = obs['blstats']
        if int(b[23]) != 4 or agent is None:
            return
        # No Agent/current_level/BFS/plan.get calls: these can mutate state/RNG.
        controller = vars(agent)
        gl = controller.get('global_logic')
        if gl is None:
            return
        data = vars(gl)
        level = (int(b[23]), int(b[24]))
        t = int(b[20])
        definitions, active = [], []
        plans = data.get('_endgame_plan', {})
        for key, plan in list(plans.items()):
            if key[0] != level:
                continue
            label = json.dumps(plain(key))
            if isinstance(plan, dict):
                entries = [[plain(k), plain(v)] for k, v in list(plan.items())]
                encoded = json.dumps(entries, sort_keys=True)
                signature = hashlib.sha256(encoded.encode()).hexdigest()
                same = label in self.cached and self.cached[label]['signature'] == signature
                kind, index = 'legacy_board_map', None
            else:
                stored = vars(plan)
                sequence, index = stored.get('steps'), stored.get('index')
                if not isinstance(sequence, list) or not isinstance(index, Integral):
                    raise TypeError('Unknown public push plan representation')
                # Production PushSequence.steps is immutable after construction;
                # only index changes. Retain references only for current cache keys.
                old = self.cached.get(label)
                same = old is not None and old['object'] is plan and old['sequence'] is sequence and old['length'] == len(sequence)
                kind = 'ordered_push_sequence'
                if not same:
                    entries = plain(sequence)
                    signature = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
            if not same:
                self.generation += 1
                identity = f'public-plan-{self.generation}'
                definitions.append(dict(plan_id=identity, cache_key=plain(key), kind=kind,
                                        entries=entries, sha256=signature))
                self.cached[label] = dict(plan_id=identity, signature=signature, object=plan,
                                          sequence=None if isinstance(plan, dict) else sequence,
                                          length=len(plan) if isinstance(plan, dict) else len(sequence))
            active.append(dict(cache_key=plain(key), plan_id=self.cached[label]['plan_id'],
                               index=None if index is None else int(index)))
        current_labels = {json.dumps(a['cache_key']) for a in active}
        self.cached = {k: v for k, v in self.cached.items() if k in current_labels}
        routes = [[plain(k), plain(v)] for k, v in list(data.get('_endgame_unreach', {}).items()) if k[0] == level]
        levels = controller.get('levels', {})
        lv = levels.get(level)
        blocked = plain(vars(lv).get('soko_blocks', set())) if lv is not None else None
        bl = controller.get('blstats')
        state = dict(level=list(level), player=[int(b[1]), int(b[0])], plans=active,
                     route_unreach=routes, blocked_squares=blocked)
        checkpoint = t >= self.last_checkpoint + 50
        if definitions or state != self.previous or checkpoint:
            record = dict(schema=1, scope='Existing public controller memory only; not native oracle truth or policy input. All plan/board coordinates are public (y,x). Definitions are change-only; ordered index is observed without advancing lookup.',
                          steps=int(steps), t=t, controller_turn=int(bl.time) if bl is not None else None, next_action_index=int(action), state=state,
                          plan_definitions=definitions, checkpoint=checkpoint)
            with self.path.open('a') as f:
                f.write(json.dumps(record) + '\n')
            self.previous = state
            if checkpoint:
                self.last_checkpoint = t
