"""(ours) SOKO_RECOVER (2026-09-29, David): whole-board Sokoban recovery with the vendored sokorecover 0.2 package
(standard library only; bundled official solutions + bounded search, ~250 MB peak). Smoke 2026-09-29 on the 8 official
boards with the real doors: 8/8 initial, 68/72 random one-push deviations, 5/7 old 20 s timeouts; every plan passed an
independent hack.c replay. Called when BotHack's table is off; it replaces the 30000-state exact search.

The board goes in as a cropped (x, y) grid built from our floor map; the answer (single vi keys) is replayed here on our
own model and turned into the cached push-plan map of _soko_endgame_push: {(boulders, holes): (stand square, push dir)}.
The bot's own go_to walks between pushes, so a monster or a surprise only means the next (boulders, holes) key misses
and the board is solved again from the new position."""
import json
import time

from .glyph import SS
from . import sokorecover

KEY = {'h': (0, -1), 'l': (0, 1), 'k': (-1, 0), 'j': (1, 0), 'y': (-1, -1), 'u': (-1, 1), 'b': (1, -1), 'n': (1, 1)}
PITS = frozenset({SS.S_pit, SS.S_spiked_pit})


def observation(floor, objects, doors, closed, B0, holes0, P0, stairs_up, stairs_down, level_id):
    """floor/doors/closed: HxW bool arrays (y, x); B0/holes0: sets of (y, x). Returns (obs, (y0, x0)) or None."""
    # (bug fix 2026-09-29) a boulder and a hole on one square can't both be real (hack.c: the boulder fills it): a stale
    # hole memory under a boulder, or a mimic 'boulder' on a hole. Keep the boulder -- a mimic shows itself when pushed
    # and the board is solved again (dev29throw s22644: 'invalid_state: ... boulder/trap overlap', top level dropped)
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
    return obs, (y0, x0)


def plan_map(keys, B0, holes0, P0, forbid=()):
    """Replay the keys on (y, x) sets; returns ({(B, Hs): ((py, px), (dy, dx))}, pushes, holes left, a `forbid` square
    a boulder still stands on at the END of the plan, or None -- crossing one on the way is fine (David)."""
    B, Hs, pos, plan, bad = set(B0), set(holes0), P0, {}, None
    for k in keys:
        dy, dx = KEY[k]
        n = (pos[0] + dy, pos[1] + dx)
        if n in B:
            plan[(frozenset(B), frozenset(Hs))] = (pos, (dy, dx))
            t = (n[0] + dy, n[1] + dx)
            B.discard(n)
            if t in Hs:
                Hs.discard(t)
            else:
                B.add(t)
        pos = n
    bad = next(iter(sorted(B & set(forbid))), None)
    return plan, len(plan), len(Hs), bad


def solve(floor, objects, doors, closed, B0, holes0, P0, stairs_up, stairs_down, level_id, seconds, log):
    """Returns the plan map, or None (unsolved / refused input; the reason is logged)."""
    holes0 = frozenset(holes0) - frozenset(B0)     # as in observation(): the boulder wins
    built = observation(floor, objects, doors, closed, B0, holes0, P0, stairs_up, stairs_down, level_id)
    if built is None:
        return None
    obs, _ = built
    t = time.time()
    try:
        r = sokorecover.solve(obs, sokorecover.Limits(seconds=seconds, states=2_000_000, expansions=1_000_000,
                                                      memory_mb=1024))
        if r.get('status') == 'search_limit':
            # (2026-09-30) a timeout is 'unknown', not 'unsolvable' -- one longer try before the caller gives the board
            # up (dev33 s10300: a 20 s timeout on the top level dropped it)
            log(f'SOKO RECOVER search_limit at {seconds}s: retrying with {3 * seconds}s')
            r = sokorecover.solve(obs, sokorecover.Limits(seconds=3 * seconds, states=6_000_000, expansions=3_000_000,
                                                          memory_mb=1536))
    except Exception as e:      # never let the solver take the game down
        log(f'SOKO RECOVER error {type(e).__name__}: {e}')
        return None
    dt = time.time() - t
    if r.get('status') != 'solved':
        log(f'SOKO RECOVER {r.get("status")}: {r.get("reason")} ({len(B0)} boulders, {len(holes0)} holes, {dt:.1f}s)')
        # the exact board it refused, one line, for offline replay (failures are cached: once per board)
        log('SOKO RECOVER obs ' + json.dumps(obs, separators=(',', ':')))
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
    return plan
