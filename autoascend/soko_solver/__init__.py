import numpy as np

from .maps import maps
from .. import utils

IGNORE = 0
EMPTY = 1
WALL = 2
BOULDER = 3
TARGET = 4


class SokoMap:
    def __init__(self, pos, sokomap):
        self.sokomap = sokomap
        self.pos = pos

    def bfs(self):
        return utils.bfs(*self.pos, walkable=self.sokomap == EMPTY,
                         walkable_diagonally=np.zeros_like(self.sokomap, dtype=bool),
                         can_squeeze=False)

    def move(self, boulder_y, boulder_x, dy, dx):
        assert self.sokomap[boulder_y, boulder_x] == BOULDER
        assert self.sokomap[boulder_y - dy, boulder_x - dx] == EMPTY
        assert self.bfs()[boulder_y - dy, boulder_x - dx] != -1
        assert self.sokomap[boulder_y + dy, boulder_x + dx] in [EMPTY, TARGET]

        self.pos = boulder_y, boulder_x
        self.sokomap[boulder_y, boulder_x] = EMPTY
        if self.sokomap[boulder_y + dy, boulder_x + dx] == EMPTY:
            self.sokomap[boulder_y + dy, boulder_x + dx] = BOULDER
        elif self.sokomap[boulder_y + dy, boulder_x + dx] == TARGET:
            pass
        else:
            assert 0

    def print(self, pos=None):
        mapping = {IGNORE: ' ', EMPTY: '.', WALL: '#', BOULDER: '0', TARGET: '^'}
        for y in range(self.sokomap.shape[0]):
            for x in range(self.sokomap.shape[1]):
                print((mapping[self.sokomap[y, x]] if (y, x) != (pos or self.pos) else '@'), end='')
            print()
        print()


def convert_map(text):
    START = -1
    mapping = {'<': EMPTY, '>': START, '.': EMPTY, '?': EMPTY, '+': EMPTY,
               '0': BOULDER, '-': WALL, '|': WALL, ' ': IGNORE, '^': TARGET}
    ret = []
    for line in text.splitlines():
        if not line:
            continue
        ret.append([mapping[l] for l in line])
    ret = np.array(ret)
    assert len(list(zip(*(ret == TARGET).nonzero()))) == 1
    start = list(zip(*(ret == START).nonzero()))
    assert len(start) == 1
    start = start[0]
    ret[ret == START] = EMPTY
    return SokoMap(start, np.array(ret))


def real_plan(text, answer, holes, upstair):
    """(ours) JF_SOKO_STRICT: check a stored plan against the real level. The stored plans push every boulder to
    one TARGET square past the holes; in the game a boulder drops into the first open hole and a boulder beyond
    the last hole stays where it stops (more boulders than holes). Replays with boulder identities, the real
    holes (never walked over while open) and orthogonal walking; drops the pushes of boulders that never fill a
    hole ('spares') and re-checks. Returns (plan, info): plan = list of (boulder yx, dir) valid in the real game
    and ending with the '<' reachable, or None."""
    sm = convert_map(text)
    grid = sm.sokomap
    h, w = grid.shape
    floor = np.isin(grid, [EMPTY, BOULDER, TARGET])
    D = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def reach(p, B, H):
        seen, todo = {p}, [p]
        while todo:
            y, x = todo.pop()
            for dy, dx in D:
                n = (y + dy, x + dx)
                if 0 <= n[0] < h and 0 <= n[1] < w and floor[n] and n not in B and n not in H and n not in seen:
                    seen.add(n)
                    todo.append(n)
        return seen

    def replay(steps):
        B = {(int(y), int(x)): k for k, (y, x) in enumerate(zip(*(grid == BOULDER).nonzero()))}
        H = set(holes)
        P = tuple(int(v) for v in sm.pos)
        pushed_ids, filled_ids = [], set()
        for (y, x), (dy, dx) in steps:
            if (y, x) not in B:
                return None, f'no boulder at {(y, x)}'
            if (y - dy, x - dx) not in reach(P, B, H):
                return None, f'cannot reach {(y - dy, x - dx)} to push {(y, x)}'
            t = (y + dy, x + dx)
            if not (0 <= t[0] < h and 0 <= t[1] < w) or not floor[t] or t in B:
                return None, f'cannot push {(y, x)} onto {t}'
            bid = B.pop((y, x))
            pushed_ids.append(bid)
            if t in H:
                H.discard(t)
                filled_ids.add(bid)
            else:
                B[t] = bid
            P = (y, x)
        return (B, H, P, pushed_ids, filled_ids), None

    # the stored plan in model terms: phantom pushes (a boulder already in its hole) removed
    B = {(int(y), int(x)) for y, x in zip(*(grid == BOULDER).nonzero())}
    H = set(holes)
    tgt = tuple(int(v) for v in list(zip(*(grid == TARGET).nonzero()))[0])
    steps = []
    for (y, x), (dy, dx) in answer:
        if (y, x) not in B:
            continue
        B.remove((y, x))
        t = (y + dy, x + dx)
        if t in H:
            H.discard(t)
        elif t != tgt:
            B.add(t)
        steps.append(((y, x), (dy, dx)))
    res, err = replay(steps)
    ok_end = lambda r: r is not None and not r[1] and (upstair is None or upstair in reach(r[2], r[0], r[1]))
    if ok_end(res):
        return steps, 'stored plan valid'
    # identify spares from a model replay with identities, then drop their pushes
    Bm = {(int(y), int(x)): k for k, (y, x) in enumerate(zip(*(grid == BOULDER).nonzero()))}
    Hm, filled, owner = set(holes), set(), []
    for (y, x), (dy, dx) in steps:
        bid = Bm.pop((y, x))
        owner.append(bid)
        t = (y + dy, x + dx)
        if t in Hm:
            Hm.discard(t)
            filled.add(bid)
        elif t != tgt:
            Bm[t] = bid
    # spares: boulders beyond the hole count. Try each boulder as the spare, stopping it after its c-th push
    # (latest stop first), and keep the first plan that is legal, fills every hole and leaves the '<' reachable
    n_spare = len(owner and set(owner)) - len(holes)
    if n_spare != 1:
        return None, f'stored: {err or "ends blocked"}; {n_spare} spares (only 1 handled)'
    for bid in sorted(set(owner)):
        idx = [j for j, o in enumerate(owner) if o == bid]
        for c in range(len(idx), -1, -1):
            drop = set(idx[c:])
            cand = [st for j, st in enumerate(steps) if j not in drop]
            res2, _ = replay(cand)
            if ok_end(res2):
                return cand, f'boulder {bid} kept as the spare after {c} of its {len(idx)} pushes'
    return None, f'stored: {err or "ends blocked"}; no single-spare repair found'
