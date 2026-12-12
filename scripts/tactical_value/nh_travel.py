"""Python port of NetHack 3.6 travel pathfinding (hack.c: findtravelpath() + test_move(TEST_TRAV/TEST_TRAP)).

Differences from the C original, forced by what the hero can observe:
  * terrain comes from the displayed/remembered glyph map (plus an optional 'known walkable' mask, e.g. the
    agent's map, used for squares that render as blank stone) instead of levl[x][y].typ;
  * 'seenv || couldsee' is approximated by "terrain is known";
  * cant_squeeze_thru() is assumed to pass (normal-sized hero, < 600 wt);
  * optional avoid_monsters: treat non-pet monster squares as blocked (C travel ignores monsters and lets
    domove attack/displace -- call with avoid_monsters=False for the faithful behaviour).
Coordinates are (x, y) = (column, row) as in blstats; glyph arrays are indexed [y][x].
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

# 3.6 defsyms indices
_ROCK = set(range(1, 12)) | {17, 18, 37, 38}          # walls, bars, tree, raised drawbridge
_DOORLESS = {12}                                     # S_ndoor: no door / broken door -> diagonal OK
_OPEN_DOOR = {13, 14}
_CLOSED_DOOR = {15, 16}
_WATER = {32, 34, 41}                                # pool, lava, water
_TRAP = set(range(42, 65))
# xdir/ydir from hack.c and the 'ordered' expansion (orthogonals first)
_XDIR = (-1, -1, 0, 1, 1, 1, 0, -1)
_YDIR = (0, -1, -1, -1, 0, 1, 1, 1)
_ORDERED = (0, 2, 4, 6, 1, 3, 5, 7)

UNKNOWN, FLOOR, ROCK, DOORLESS, DOOR, CLOSED, WATER, TRAP = range(8)


_BOULDER = []


def _boulder_idx() -> int:
    if not _BOULDER:
        import nle.nethack as nh
        _BOULDER.append(next((i for i in range(nh.NUM_OBJECTS)
                              if nh.OBJ_NAME(nh.objclass(i)) == 'boulder'), -1))
    return _BOULDER[0]


def terrain_from_glyphs(glyphs: np.ndarray, known_walkable: Optional[np.ndarray] = None,
                        avoid_monsters: bool = False):
    """Returns (terrain[y][x] codes, boulder[y][x] bool, monster[y][x] bool)."""
    import nle.nethack as nh
    H, W = glyphs.shape
    ter = np.full((H, W), UNKNOWN, np.int8)
    boulder = np.zeros((H, W), bool)
    mon = np.zeros((H, W), bool)
    for y in range(H):
        for x in range(W):
            g = int(glyphs[y, x])
            if nh.glyph_is_cmap(g):
                c = g - nh.GLYPH_CMAP_OFF
                if c == 0:
                    t = UNKNOWN
                elif c in _ROCK:
                    t = ROCK
                elif c in _DOORLESS:
                    t = DOORLESS
                elif c in _OPEN_DOOR:
                    t = DOOR
                elif c in _CLOSED_DOOR:
                    t = CLOSED
                elif c in _WATER:
                    t = WATER
                elif c in _TRAP:
                    t = TRAP
                else:
                    t = FLOOR
                ter[y, x] = t
            elif nh.glyph_is_object(g):
                ter[y, x] = FLOOR
                if nh.glyph_to_obj(g) == _boulder_idx():
                    boulder[y, x] = True
            elif nh.glyph_is_monster(g) or nh.glyph_is_invisible(g):
                ter[y, x] = FLOOR
                if avoid_monsters and not nh.glyph_is_pet(g):
                    mon[y, x] = True
            if ter[y, x] == UNKNOWN and known_walkable is not None and bool(known_walkable[y, x]):
                ter[y, x] = FLOOR
    return ter, boulder, mon


def _ok(x, y, W, H):
    return 1 <= x < W and 0 <= y < H


def test_move(ter, boulder, mon, ux, uy, dx, dy, mode, hero, sokoban=False) -> bool:
    """mode: 'trav' or 'trap' (TEST_TRAV / TEST_TRAP)."""
    H, W = ter.shape
    x, y = ux + dx, uy + dy
    t = ter[y, x]
    if t == ROCK or t == UNKNOWN or mon[y, x]:
        return False
    if t in (DOOR, CLOSED) and dx and dy:
        return False                       # diagonal into an intact doorway (closed doors: goto testdiag)
    # (diagonal squeeze between two rocks: assumed possible)
    if (x, y) != hero and (t == TRAP or t == WATER):
        return mode == 'trap'              # do not plan through seen traps / water
    if mode == 'trap':
        return False
    if dx and dy and ter[uy, ux] in (DOOR, CLOSED):
        return False                       # diagonal out of an intact doorway
    if boulder[y, x]:
        if sokoban:
            return False
        if boulder[uy, ux]:
            return False                   # don't pick two boulders in a row
    return True


def findtravelpath(ter, boulder, mon, hero: Tuple[int, int], target: Tuple[int, int],
                   guess: bool = True, sokoban: bool = False) -> Optional[Tuple[int, int]]:
    """First step (dx, dy) of NetHack's travel path from hero to target; None if no move.
    guess=True mirrors TRAVP_TRAVEL falling back to TRAVP_GUESS (closest reachable square)."""
    H, W = ter.shape
    ux0, uy0 = hero
    if hero == target:
        return None

    def search(tx, ty, ux, uy, restrict=None):
        """Wavefront from (tx,ty) toward (ux,uy); returns (step or None, travel matrix)."""
        travel = np.zeros((H, W), np.int32)
        cur = [(tx, ty)]
        radius = 1
        while cur:
            nxt = []
            for (x, y) in cur:
                repeated = False
                for d in _ORDERED:
                    nx, ny = x + _XDIR[d], y + _YDIR[d]
                    if not _ok(nx, ny, W, H) or (restrict is not None and not restrict[ny, nx]):
                        continue
                    if (ter[y, x] == CLOSED or boulder[y, x]
                            or test_move(ter, boulder, mon, x, y, nx - x, ny - y, 'trap', hero, sokoban)):
                        # closed doors / boulders cause delay: prefer another path
                        if travel[y, x] > radius - 3:
                            if not repeated:
                                nxt.append((x, y))
                                repeated = True
                            continue
                    if test_move(ter, boulder, mon, x, y, nx - x, ny - y, 'trav', hero, sokoban):
                        if (nx, ny) == (ux, uy):
                            return (x - ux, y - uy), travel
                        if not travel[ny, nx]:
                            travel[ny, nx] = radius
                            nxt.append((nx, ny))
            cur = nxt
            radius += 1
        return None, travel

    step, _ = search(target[0], target[1], ux0, uy0)
    if step is not None or not guess:
        return step
    # TRAVP_GUESS: flood from the hero, go to the reachable square closest to the target
    _, travel = search(ux0, uy0, target[0], target[1])
    tx, ty = target
    best, dist, d2 = None, max(abs(ux0 - tx), abs(uy0 - ty)), (ux0 - tx) ** 2 + (uy0 - ty) ** 2
    ys, xs = np.nonzero(travel)
    for x, y in zip(xs.tolist(), ys.tolist()):
        nd = max(abs(x - tx), abs(y - ty))
        nd2 = (x - tx) ** 2 + (y - ty) ** 2
        if nd < dist or (nd == dist and nd2 < d2):
            best, dist, d2 = (x, y), nd, nd2
    if best is None:
        return None
    step, _ = search(best[0], best[1], ux0, uy0)
    return step
