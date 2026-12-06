"""(ours) SOKO_RECOVER (2026-09-29, David): whole-board Sokoban recovery with the vendored sokorecover 0.2 package
(standard library only; bundled official solutions + bounded search, ~250 MB peak). Smoke 2026-09-29 on the 8 official
boards with the real doors: 8/8 initial, 68/72 random one-push deviations, 5/7 old 20 s timeouts; every plan passed an
independent hack.c replay. Called when BotHack's table is off; it replaces the 30000-state exact search.

The board goes in as a cropped (x, y) grid built from our floor map; the answer (single vi keys) is replayed here on our
own model and retained as an ordered push sequence for _soko_endgame_push.
The bot's own go_to walks between pushes, so a monster or a surprise only means the next (boulders, holes) key misses
and the board is solved again from the new position."""
import json
import copy
import os
import time

from .glyph import SS
from . import sokorecover
from . import jf_config
from .exceptions import AgentPanic, AgentChangeStrategy, AgentFinished

KEY = {'h': (0, -1), 'l': (0, 1), 'k': (-1, 0), 'j': (1, 0), 'y': (-1, -1), 'u': (-1, 1), 'b': (1, -1), 'n': (1, 1)}
PITS = frozenset({SS.S_pit, SS.S_spiked_pit})


def observation(floor, objects, doors, closed, B0, holes0, P0, stairs_up, stairs_down, level_id, *, static_floor=None, temporary_obstructions=()):
    """floor/doors/closed: HxW bool arrays (y, x); B0/holes0: sets of (y, x). Returns (obs, (y0, x0)) or None."""
    # (bug fix 2026-09-29) a boulder and a hole on one square can't both be real (hack.c: the boulder fills it): a stale
    # hole memory under a boulder, or a mimic 'boulder' on a hole. Keep the boulder -- a mimic shows itself when pushed
    # and the board is solved again (dev29throw s22644: 'invalid_state: ... boulder/trap overlap', top level dropped)
    if static_floor is not None:
        floor = static_floor
    holes0 = set(holes0) - set(B0)
    ys, xs = floor.nonzero()
    if not len(ys):
        return None
    H, W = floor.shape
    y0, y1 = max(0, int(ys.min()) - 1), min(H, int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 1), min(W, int(xs.max()) + 2)
    rows, door_recs = [], []
    for y in range(y0, y1):
        r = []
        for x in range(x0, x1):
            c = '.' if floor[y, x] else '#'
            if (y, x) in stairs_down:
                c = '>'
            elif (y, x) in stairs_up:
                c = '<'
            elif (floor[y, x] or closed[y, x]) and (doors[y, x] or closed[y, x]):
                c = '+'
                door_recs.append({'position': [x - x0, y - y0], 'state': 'closed' if closed[y, x] else 'open'})
            r.append(c)
        rows.append(''.join(r))
    obs = {'schema': 1, 'level_id': str(level_id), 'terrain': rows,
           'player': [P0[1] - x0, P0[0] - y0],
           'boulders': [[x - x0, y - y0] for (y, x) in sorted(B0)],
           'traps': [{'position': [x - x0, y - y0], 'kind': 'pit' if objects[y, x] in PITS else 'hole'}
                     for (y, x) in sorted(holes0)],
           'doors': door_recs,
           'runtime': {'profile': 'ordinary_grounded_v1', 'ready': True, 'sokoban_rules': bool(holes0),
                       'threats': [], 'prompt': None, 'temporary_obstructions': []}}
    obs['runtime']['temporary_obstructions'] = [[int(x-x0), int(y-y0)] for y,x in sorted(temporary_obstructions)]
    if temporary_obstructions:
        obs['runtime']['ready'] = False
    return obs, (y0, x0)


def planning_view(observed):
    """Hypothetical static geometry only; never an execution-ready observation.

    Native stance/push/blocker handlers remain authoritative in the controller.
    The generic executor explicitly refuses this view.
    """
    view = copy.deepcopy(observed)
    if observed['runtime']['temporary_obstructions']:
        view['planning_only'] = True
        view['execution_constraints'] = copy.deepcopy(observed['runtime'])
        view['runtime']['temporary_obstructions'] = []
        view['runtime']['ready'] = True
    return view


class PushSequence:
    """Ordered push states; boulders/holes alone omit the player's side.

    A legal solution can restore the same boulders after moving the hero to the
    other side. A dict overwrote the earlier push with that later instruction.
    Advance only when the next native board is observed. Repeated lookups while
    walking to a stance retain the same instruction; off-plan boards miss.
    """
    def __init__(self, steps):
        self.steps = steps
        self.index = 0

    def __len__(self):
        return max(0, len(self.steps) - self.index)

    def __contains__(self, key):
        return bool(self) and self.steps[self.index][0] == key

    def get(self, key, default=None):
        if key in self:
            return self.steps[self.index][1]
        nxt = self.index + 1
        if nxt < len(self.steps) and self.steps[nxt][0] == key:
            self.index = nxt
            return self.steps[nxt][1]
        return default

    def pop(self, key, default=None):
        # Callers invalidate a refused cached push and re-plan. Do not expose a
        # later occurrence of the same board after that refusal.
        self.index = len(self.steps)
        return default


def plan_map(keys, B0, holes0, P0, forbid=()):
    """Replay the keys on (y, x) sets; returns ({(B, Hs): ((py, px), (dy, dx))}, pushes, holes left, a `forbid` square
    a boulder still stands on at the END of the plan, or None -- crossing one on the way is fine (David)."""
    B, Hs, pos, steps, bad = set(B0), set(holes0), P0, [], None
    for k in keys:
        dy, dx = KEY[k]
        n = (pos[0] + dy, pos[1] + dx)
        if n in B:
            steps.append(((frozenset(B), frozenset(Hs)), (pos, (dy, dx))))
            t = (n[0] + dy, n[1] + dx)
            B.discard(n)
            if t in Hs:
                Hs.discard(t)
            else:
                B.add(t)
        pos = n
    bad = next(iter(sorted(B & set(forbid))), None)
    return PushSequence(steps), len(steps), len(Hs), bad



def legal_on_obs(obs, keys):
    """(2026-09-30) Replay the keys on the observation under hack.c's Sokoban movement rules (test_move: no diagonal
    squeeze between two wall-or-boulder squares, cant_squeeze_thru() is 3 in Sokoban; no diagonal into or out of an
    intact doorway; no walking into a hole; pushes orthogonal onto floor or a hole). Returns None when legal, else the
    index and reason of the first illegal key. dev39/replay s10295: a plan's stand square was reachable only by a
    diagonal squeeze past a boulder, and go_to never got there."""
    T = obs['terrain']
    H, W = len(T), len(T[0])
    doors = {tuple(d['position']): d['state'] for d in obs['doors']}
    B = {tuple(b) for b in obs['boulders']}
    Hs = {tuple(t['position']) for t in obs['traps']}
    x, y = obs['player']

    def floor(qx, qy):
        if not (0 <= qx < W and 0 <= qy < H):
            return False
        c = T[qy][qx]
        return c in '.<>' or (c == '+' and doors.get((qx, qy)) not in ('closed', 'locked'))

    intact = lambda qx, qy: T[qy][qx] == '+' and doors.get((qx, qy)) in ('open', 'closed', 'locked')
    solid = lambda qx, qy: not floor(qx, qy) or (qx, qy) in B
    D = {'h': (-1, 0), 'l': (1, 0), 'k': (0, -1), 'j': (0, 1), 'y': (-1, -1), 'u': (1, -1), 'b': (-1, 1), 'n': (1, 1)}
    for i, k in enumerate(keys):
        dx, dy = D[k]
        nx, ny = x + dx, y + dy
        if not floor(nx, ny):
            return i, f'{k} into rock at {(nx, ny)}'
        if dx and dy:
            if (nx, ny) in B:
                return i, f'{k} diagonal push at {(nx, ny)}'
            if intact(x, y) or intact(nx, ny):
                return i, f'{k} diagonal through a doorway at {(x, y)}->{(nx, ny)}'
            if solid(x + dx, y) and solid(x, y + dy):
                return i, f'{k} squeeze between {(x + dx, y)} and {(x, y + dy)}'
        if (nx, ny) in Hs:
            return i, f'{k} walks into the hole at {(nx, ny)}'
        if (nx, ny) in B:
            tx, ty = nx + dx, ny + dy
            if not floor(tx, ty) or (tx, ty) in B:
                return i, f'{k} push blocked at {(tx, ty)}'
            B.discard((nx, ny))
            if (tx, ty) in Hs:
                Hs.discard((tx, ty))
            else:
                B.add((tx, ty))
        x, y = nx, ny
    return None

_LONG_PENDING = set()   # boards whose long search runs on the next call, alone in its step
_LONG_DONE = set()
_TIMED_OUT = {}   # (level_id, boulders, holes) -> number of search_limit results


class _DetDone(Exception):
    pass


def solve(floor, objects, doors, closed, B0, holes0, P0, stairs_up, stairs_down, level_id, seconds, log,
          allow_retry=False, *, static_floor=None, temporary_obstructions=(), max_expansions_override=None,
          max_missing=1):
    key_ = (level_id, frozenset(B0), frozenset(holes0))
    was_pending = (key_ in _LONG_PENDING) and (max_expansions_override is None)
    if was_pending:
        _LONG_PENDING.discard(key_)
        _LONG_DONE.add(key_)
        seconds = min(3 * seconds, max(5, float(os.environ.get('JF_HANG_TIMEOUT', 70)) - 15))
        log(f'SOKO RECOVER long search now: {seconds:.0f}s')
    """Returns the plan map, or None (unsolved / refused input; the reason is logged)."""
    tk = (level_id, frozenset(B0), frozenset(holes0))
    if max_expansions_override is None and _TIMED_OUT.get(tk, 0) >= 2:
        # this board ran out of time twice already (any blocked set): don't spend another 55 s of the step on it
        if _TIMED_OUT[tk] == 2:
            _TIMED_OUT[tk] = 3
            log(f'SOKO RECOVER board timed out twice ({len(B0)} boulders, {len(holes0)} holes): not searching it again')
        return None
    holes0 = frozenset(holes0) - frozenset(B0)     # as in observation(): the boulder wins
    built = observation(floor, objects, doors, closed, B0, holes0, P0, stairs_up, stairs_down, level_id,
                        static_floor=static_floor, temporary_obstructions=temporary_obstructions)
    if built is None:
        return None
    observed, _ = built
    obs = planning_view(observed)
    if obs.get('planning_only'):
        log('SOKO RECOVER static planning only; native clearance still required: ' + str(observed['runtime']['temporary_obstructions']))
    t = time.time()
    max_miss = int(max_missing)
    if jf_config.DET_SOKO or max_expansions_override is not None:
        # (2026-10-09) deterministic budgets: the same config run twice gave 35/132 different games, diverging when
        # Sokoban began -- wall-clock budgets depend on machine load. Expansions bind (~4300/s idle, measured), the
        # seconds stay only as a hang-watchdog safety net. A first search that runs out is always deferred to the next
        # step and retried once with the long budget.
        long_ = was_pending
        long_exp = jf_config.DET_SOKO_EXP_LONG
        if long_ and jf_config.SOKO_COMBAT_AND_RESCUE_V2 and level_id == (4, 1):
            long_exp = max(long_exp, 250_000)
        exp_cap = int(max_expansions_override) if max_expansions_override is not None else (long_exp if long_ else jf_config.DET_SOKO_EXP)
        det_recover = bool(jf_config.P30_DET_SOKORECOVER_V1)
        safety_s = float(jf_config.DET_SOKO_SAFETY_S)
        if det_recover:
            hang_env = os.environ.get('JF_HANG_TIMEOUT')
            if hang_env:
                safety_s = max(safety_s, max(20.0, float(hang_env) - 15.0))
            else:
                safety_s = max(180.0, safety_s)
        lim = sokorecover.Limits(seconds=safety_s,
                                 states=6_000_000 if long_ else 2_000_000,
                                 expansions=exp_cap,
                                 memory_mb=1536 if long_ else 1024)
        try:
            r = sokorecover.solve(obs, lim, skip_missing=bool(jf_config.SOKO_SOLVE_RECOVERY_V2),
                                  include_bothack=bool(jf_config.SOKO_BOTHACK_REFS),
                                  max_missing=max_miss,
                                  det_mode=det_recover)
        except (AgentPanic, AgentChangeStrategy, AgentFinished):
            # arena_adapter.AgentHang is an AgentPanic: preserve scheduler recovery,
            # not a solver "no plan" verdict (agent.py handle_exception).
            raise
        except Exception as e:      # never let the solver take the game down
            log(f'SOKO RECOVER error {type(e).__name__}: {e}')
            return None
        if r.get('status') == 'search_limit' and max_expansions_override is None and not long_ and allow_retry and key_ not in _LONG_DONE:
            _LONG_PENDING.add(key_)
            log(f'SOKO RECOVER search_limit at {lim.expansions} expansions: long search deferred to the next step')
            return 'RETRY'
    try:
        if jf_config.DET_SOKO or max_expansions_override is not None:
            raise _DetDone
        r = sokorecover.solve(obs, sokorecover.Limits(seconds=seconds, states=2_000_000, expansions=1_000_000,
                                                      memory_mb=1024),
                              skip_missing=bool(jf_config.SOKO_SOLVE_RECOVERY_V2),
                              include_bothack=bool(jf_config.SOKO_BOTHACK_REFS),
                              max_missing=max_miss)
        if r.get('status') == 'search_limit':
            # (2026-09-30) a timeout is 'unknown', not 'unsolvable' -- one longer try before the caller gives the board
            # up (dev33 s10300: a 20 s timeout on the top level dropped it)
            # (2026-09-30) stay inside the hang watchdog (JF_HANG_TIMEOUT, 70 s): 20 + 60 s tripped it, the agent was
            # restarted mid-Sokoban and lost its plan/level memory -> 'sokomap unsolvable', level dropped (dev93 s8336)
            budget = float(os.environ.get('JF_HANG_TIMEOUT', 70)) - (time.time() - t) - 15
            retry = min(3 * seconds, budget)
            key = (level_id, frozenset(B0), frozenset(holes0))
            if allow_retry and retry < 3 * seconds and key not in _LONG_DONE:
                # not enough watchdog time left in this step: ask the caller to take a turn, then run the long search
                # on its own (the watchdog restarts with every game action)
                _LONG_PENDING.add(key)
                log(f'SOKO RECOVER search_limit at {seconds}s: long search deferred to the next step')
                return 'RETRY'
            if retry < 5:
                log(f'SOKO RECOVER search_limit at {seconds}s: no time left for a retry (hang watchdog)')
            else:
                log(f'SOKO RECOVER search_limit at {seconds}s: retrying with {retry:.0f}s')
                r = sokorecover.solve(obs, sokorecover.Limits(seconds=retry, states=6_000_000, expansions=3_000_000,
                                                              memory_mb=1536),
                                      skip_missing=bool(jf_config.SOKO_SOLVE_RECOVERY_V2),
                                      include_bothack=bool(jf_config.SOKO_BOTHACK_REFS),
                                      max_missing=max_miss)
    except _DetDone:
        pass
    except (AgentPanic, AgentChangeStrategy, AgentFinished):
        raise
    except Exception as e:      # never let the solver take the game down
        log(f'SOKO RECOVER error {type(e).__name__}: {e}')
        return None
    dt = time.time() - t
    if r.get('status') == 'search_limit' and max_expansions_override is None:
        # (2026-09-30) remember a timeout per board (boulders + holes, whatever the blocked squares): the caller skips
        # this board's search for a while -- dev154 s? re-ran a 55 s search EVERY turn while a pinned monster toggled
        # the blocked set (one game turn per minute)
        k_ = (level_id, frozenset(B0), frozenset(holes0))
        _TIMED_OUT[k_] = _TIMED_OUT.get(k_, 0) + 1
    if r.get('status') != 'solved':
        log(f'SOKO RECOVER {r.get("status")}: {r.get("reason")} ({len(B0)} boulders, {len(holes0)} holes, {dt:.1f}s)')
        # the exact board it refused, one line, for offline replay (failures are cached: once per board)
        log('SOKO RECOVER obs ' + json.dumps(observed, separators=(',', ':')))
        return None
    ill = legal_on_obs(obs, r['commands'])
    if ill is not None:
        log(f'SOKO RECOVER plan rejected: key {ill[0]} of {len(r["commands"])} is illegal on our board ({ill[1]})')
        return None
    plan, n, left, bad = plan_map(r['commands'], B0, holes0, P0, forbid=set(stairs_up) - {tuple(P0)})
    if left or not n:
        log(f'SOKO RECOVER plan rejected on our model: {n} pushes, {left} holes left')
        return None
    if bad is not None:
        # (2026-09-29) a boulder LEFT on the up stairs seals the way to the next level (dev30 s10308): never follow
        # such a plan (crossing the stairs is fine); the caller falls back to its own search
        log(f'SOKO RECOVER plan rejected: it leaves a boulder on the up stairs at {bad} ({n} pushes)')
        return None
    log(f'SOKO RECOVER solved: {n} pushes, {len(B0)} boulders, {len(holes0)} holes, {dt:.1f}s, '
        f'reference={r.get("reference_used")}')
    plan.execution_constraints = observed['runtime']['temporary_obstructions']
    return plan
