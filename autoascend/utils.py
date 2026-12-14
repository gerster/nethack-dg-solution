import functools
from functools import partial, wraps
from itertools import chain

import cv2
import numba as nb
import numpy as np
import toolz

from .strategy import Strategy

try:
    from . import _fastgrid as _FG
except ImportError:
    _FG = None


@nb.njit(cache=True)
def _bfs_numba(y, x, *, walkable, walkable_diagonally, can_squeeze):
    dis = np.zeros(walkable.shape, dtype=np.int32)
    dis[:] = -1
    dis[y, x] = 0

    buf = np.zeros((walkable.shape[0] * walkable.shape[1], 2), dtype=np.uint32)
    index = 0
    buf[index] = (y, x)
    size = 1
    while index < size:
        y, x = buf[index]
        index += 1

        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                py, px = y + dy, x + dx
                if 0 <= py < walkable.shape[0] and 0 <= px < walkable.shape[1] and (dy != 0 or dx != 0):
                    if (walkable[py, px] and
                            (abs(dy) + abs(dx) <= 1 or
                             (walkable_diagonally[py, px] and walkable_diagonally[y, x] and
                              (can_squeeze or walkable[py, x] or walkable[y, px])))):
                        if dis[py, px] == -1:
                            dis[py, px] = dis[y, x] + 1
                            buf[size] = (py, px)
                            size += 1

    return dis


def bfs(y, x, *, walkable, walkable_diagonally, can_squeeze):
    if (_FG is not None and walkable.flags.c_contiguous and walkable_diagonally.flags.c_contiguous
            and walkable.dtype == np.bool_ and walkable_diagonally.dtype == np.bool_
            and walkable.size <= 4096):
        return _FG.bfs(int(y), int(x), walkable, walkable_diagonally, bool(can_squeeze))
    return _bfs_numba(y, x, walkable=walkable, walkable_diagonally=walkable_diagonally, can_squeeze=can_squeeze)


def translate(array, y_offset, x_offset, out=None):
    if out is None:
        out = np.zeros_like(array)
    else:
        out.fill(0)

    if y_offset > 0:
        array = array[:-y_offset]
    elif y_offset < 0:
        array = array[-y_offset:]
    if x_offset > 0:
        array = array[:, :-x_offset]
    elif x_offset < 0:
        array = array[:, -x_offset:]

    sy, sx = max(y_offset, 0), max(x_offset, 0)
    out[sy: sy + array.shape[0], sx: sx + array.shape[1]] = array
    return out


@nb.njit(cache=True)
def bfs_grids_equal(g1, g2, w1, w2, o1, o2, f1, f2, fu1, fu2, pu1, pu2, d1, d2, pm1, pm2):
    H, W = g1.shape
    for y in range(H):
        for x in range(W):
            if (g1[y, x] != g2[y, x]
                    or w1[y, x] != w2[y, x]
                    or o1[y, x] != o2[y, x]
                    or f1[y, x] != f2[y, x]
                    or fu1[y, x] != fu2[y, x]
                    or pu1[y, x] != pu2[y, x]
                    or d1[y, x] != d2[y, x]
                    or pm1[y, x] != pm2[y, x]):
                return False
    return True


def to_search_prio_kernel(search_count, is_door, is_stone, is_wall, walkable, dis):
    if (_FG is not None and search_count.flags.c_contiguous and is_door.flags.c_contiguous
            and is_stone.flags.c_contiguous and is_wall.flags.c_contiguous
            and walkable.flags.c_contiguous and dis.flags.c_contiguous):
        return _FG.to_search_prio(search_count, is_door, is_stone, is_wall, walkable, dis)
    return _to_search_prio_numba(search_count, is_door, is_stone, is_wall, walkable, dis)


@nb.njit(cache=True)
def _to_search_prio_numba(search_count, is_door, is_stone, is_wall, walkable, dis):
    H, W = search_count.shape
    prio = np.empty((H, W), dtype=np.float32)
    neg_inf = np.float32(-np.inf)
    for y in range(H):
        for x in range(W):
            if not walkable[y, x] or dis[y, x] == -1:
                prio[y, x] = neg_inf
                continue
            stones = 0
            walls = 0
            for dy in (-1, 0, 1):
                ny = y - dy
                if ny < 0 or ny >= H:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = x - dx
                    if nx < 0 or nx >= W:
                        continue
                    if is_stone[ny, nx]:
                        stones += 1
                    if is_wall[ny, nx]:
                        walls += 1
            if stones == 0 and walls == 0:
                prio[y, x] = neg_inf
                continue
            sc = np.float32(search_count[y, x])
            p = np.float32(-1.0) - sc * sc * np.float32(2.0)
            if is_door[y, x] and stones > 3:
                p += np.float32(250.0)
            w4 = 0
            if y > 0 and walkable[y - 1, x]:
                w4 += 1
            if y + 1 < H and walkable[y + 1, x]:
                w4 += 1
            if x > 0 and walkable[y, x - 1]:
                w4 += 1
            if x + 1 < W and walkable[y, x + 1]:
                w4 += 1
            if w4 <= 1:
                p += np.float32(250.0)
            prio[y, x] = p
    return prio


@nb.njit('b1[:,:](i2[:,:],i2,i2,b1[:])', cache=True)
def _isin_kernel(array, mi, ma, mask):
    ret = np.zeros(array.shape, dtype=nb.b1)
    for y in range(array.shape[0]):
        for x in range(array.shape[1]):
            if array[y, x] < mi or array[y, x] > ma:
                continue
            ret[y, x] = mask[array[y, x] - mi]
    return ret


@functools.lru_cache(1024)
def _isin_mask(elems):
    elems = np.array(list(chain(*elems)), np.int16)
    return _isin_mask_kernel(elems)


@nb.njit('Tuple((i2,i2,b1[:]))(i2[:])', cache=True)
def _isin_mask_kernel(elems):
    mi: i2 = 32767
    ma: i2 = -32768
    for i in range(elems.shape[0]):
        if mi > elems[i]:
            mi = elems[i]
        if ma < elems[i]:
            ma = elems[i]
    ret = np.zeros(ma - mi + 1, dtype=nb.b1)
    for i in range(elems.shape[0]):
        ret[elems[i] - mi] = True
    return mi, ma, ret


_ISIN_SINGLE_CACHE = {}
_ISIN_ID_CACHE = {}
_ISIN_ID_REFS = []


def _resolve_isin_mask(elems):
    n = len(elems)
    if n == 1:
        e0 = elems[0]
        eid = id(e0)
        cached = _ISIN_SINGLE_CACHE.get(eid)
        if cached is not None:
            return cached
        if type(e0) in (frozenset, tuple) and len(_ISIN_SINGLE_CACHE) < 1024:
            mi, ma, mask = _isin_mask((e0,))
            res = (int(mi), int(ma), mask)
            _ISIN_SINGLE_CACHE[eid] = res
            _ISIN_ID_REFS.append(e0)
            return res
    elif n == 2:
        e0, e1 = elems
        k = (id(e0), id(e1))
        cached = _ISIN_ID_CACHE.get(k)
        if cached is not None:
            return cached
        if type(e0) in (frozenset, tuple) and type(e1) in (frozenset, tuple) and len(_ISIN_ID_CACHE) < 1024:
            mi, ma, mask = _isin_mask((e0, e1))
            res = (int(mi), int(ma), mask)
            _ISIN_ID_CACHE[k] = res
            _ISIN_ID_REFS.append((e0, e1))
            return res
    elif n > 2 and all(type(e) in (frozenset, tuple) for e in elems):
        k = tuple(id(e) for e in elems)
        cached = _ISIN_ID_CACHE.get(k)
        if cached is not None:
            return cached
        if len(_ISIN_ID_CACHE) < 1024:
            mi, ma, mask = _isin_mask(elems)
            res = (int(mi), int(ma), mask)
            _ISIN_ID_CACHE[k] = res
            _ISIN_ID_REFS.append(elems)
            return res

    norm = tuple((
        e if isinstance(e, tuple) else
        e if isinstance(e, frozenset) else
        tuple(e) if isinstance(e, list) else
        frozenset(e) if isinstance(e, set) else
        e
        for e in elems))
    mi, ma, mask = _isin_mask(norm)
    return int(mi), int(ma), mask


def isin(array, *elems):
    assert array.dtype == np.int16
    mi, ma, mask = _resolve_isin_mask(elems)
    if _FG is not None and array.flags.c_contiguous and array.ndim == 2:
        return _FG.isin(array, mi, ma, mask)
    return _isin_kernel(array, mi, ma, mask)


def any_in(array, *elems):
    assert array.dtype == np.int16
    mi, ma, mask = _resolve_isin_mask(elems)
    if _FG is not None and array.flags.c_contiguous and array.ndim == 2:
        return _FG.any_in(array, mi, ma, mask)
    return bool(_isin_kernel(array, mi, ma, mask).any())


@toolz.curry
def debug_log(txt, fun, color=(255, 255, 255)):
    @wraps(fun)
    def wrapper(self, *args, **kwargs):
        # TODO: make it cleaner
        if type(self).__name__ != 'Agent':
            env = self.agent.env
        else:
            env = self.env

        if getattr(env, '_noop_debug', False):
            return fun(self, *args, **kwargs)

        with env.debug_log(txt=txt, color=color):
            ret = fun(self, *args, **kwargs)
            if isinstance(ret, Strategy):
                def f(strategy=ret.strategy, *a, **k):
                    it = strategy(*a, **k)
                    yield next(it)
                    with env.debug_log(txt=txt, color=color):
                        try:
                            next(it)
                            assert 0
                        except StopIteration as e:
                            return e.value

                ret.strategy = partial(f, ret.strategy)
            return ret

    return wrapper


def adjacent(p1, p2):
    return max(abs(p1[0] - p2[0]), abs(p1[1] - p2[1])) == 1


def calc_dps(to_hit, damage):
    return damage * min(20, max(0, (to_hit - 1))) / 20


@Strategy.wrap
def assert_strategy(error=None):
    yield True
    assert 0, error


def copy_result(func):
    @wraps(func)
    def f(*args, **kwargs):
        ret = func(*args, **kwargs)
        if isinstance(ret, list):
            return ret.copy()
        if isinstance(ret, tuple):
            return tuple((x.copy() if isinstance(x, list) else x for x in ret))
        return ret.copy()

    return f


def dilate(mask, radius=1, with_diagonal=True):
    d = radius * 2 + 1
    if with_diagonal:
        kernel = np.ones((d, d), dtype=np.uint8)
    else:
        kernel = np.zeros((d, d), dtype=np.uint8)
        kernel[radius: radius + 1, :] = 1
        kernel[:, radius: radius + 1] = 1
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def slice_with_padding(array, a1, a2, b1, b2, pad_value=0):
    ret = np.zeros_like(array, shape=(a2 - a1, b2 - b1)) + pad_value
    off_a1 = -a1 if a1 < 0 else 0
    off_b1 = -b1 if b1 < 0 else 0
    off_a2 = array.shape[0] - a2 if a2 > array.shape[0] else ret.shape[0]
    off_b2 = array.shape[1] - b2 if b2 > array.shape[1] else ret.shape[1]
    ret[off_a1: off_a2, off_b1: off_b2] = array[max(0, a1): a2, max(0, b1): b2]
    return ret


def slice_square_with_padding(array, center_y, center_x, radius, pad_value=0):
    return slice_with_padding(array, center_y - radius, center_y + radius + 1,
                              center_x - radius, center_x + radius + 1, pad_value=pad_value)



# (port 2026-09-29) engrave.c rubouts[] / wipeout_text(): a worn engraving keeps every character's position; each one
# stays, becomes a look-alike (possibly worn again), '?' (no look-alike), or a space (from '?', punctuation or a space)
_RUBOUTS = {'A': '^', 'B': 'Pb[', 'C': '(', 'D': '|)[', 'E': '|FL[_', 'F': '|-', 'G': 'C(', 'H': '|-', 'I': '|',
            'K': '|<', 'L': '|_', 'M': '|', 'N': '|\\', 'O': 'C(', 'P': 'F', 'Q': 'C(', 'R': 'PF', 'T': '|', 'U': 'J',
            'V': '/\\', 'W': 'V/\\', 'Z': '/', 'b': '|', 'd': 'c|', 'e': 'c', 'g': 'c', 'h': 'n', 'j': 'i', 'k': '|',
            'l': '|', 'm': 'nr', 'n': 'r', 'o': 'c', 'q': 'c', 'w': 'v', 'y': 'v', ':': '.', ';': ',:', ',': '.', '=': '-',
            '+': '-|', '*': '+', '@': '0', '0': 'C(', '1': '|', '6': 'o'}


def _wear_closure(ch):
    out, todo = {ch, '?', ' '}, [ch]
    while todo:
        c = todo.pop()
        for n in _RUBOUTS.get(c, ''):
            if n not in out:
                out.add(n)
                todo.append(n)
    return out


def engraving_could_be(seen, original, min_kept=3):
    """True if `seen` can be a worn copy of `original` (same positions; trailing spaces may be cut)."""
    seen = seen.rstrip()
    if not seen or len(seen) > len(original):
        return False
    kept = 0
    for e, t in zip(seen, original):
        if e not in _wear_closure(t):
            return False
        kept += e not in '? '
    return kept >= min_kept
