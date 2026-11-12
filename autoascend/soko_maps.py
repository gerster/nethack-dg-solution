"""(ours) The eight official Sokoban maps (NetHack 3.6.7 dat/sokoban.des MAP blocks), for the floor model of the
Sokoban exact search and the SOKO_OPUS prompt: the bot's own walkable map misses floor it hasn't stepped near
(dev23opus: Opus pointed out (1,6) of soko4-1 drawn as a wall), which made boards look unsolvable.
Floor characters: . + < > {  -- anything else in a map row is wall or rock."""
MAPS = {
 "soko4-1": [
  "------  ----- ",
  "|....|  |...| ",
  "|....----...| ",
  "|...........| ",
  "|..|-|.|-|..| ",
  "---------|.---",
  "|......|.....|",
  "|..----|.....|",
  "--.|   |.....|",
  " |.|---|.....|",
  " |...........|",
  " |..|---------",
  " ----         "
 ],
 "soko4-2": [
  "-------- ------",
  "|.|....|-|....|",
  "|.|-..........|",
  "|.||....|.....|",
  "|.||....|.....|",
  "|.|-----|.-----",
  "|.|    |......|",
  "|.-----|......|",
  "|.............|",
  "|..|---|......|",
  "----   --------"
 ],
 "soko3-1": [
  "-----------       -----------",
  "|....|....|--     |.........|",
  "|....|......|     |.........|",
  "|.........|--     |.........|",
  "|....|....|       |.........|",
  "|-.---------      |.........|",
  "|....|.....|      |.........|",
  "|....|.....|      |.........|",
  "|..........|      |.........|",
  "|....|.....|---------------+|",
  "|....|......................|",
  "-----------------------------"
 ],
 "soko3-2": [
  " ----          -----------",
  "-|..|-------   |.........|",
  "|..........|   |.........|",
  "|..-----.-.|   |.........|",
  "|..|...|...|   |.........|",
  "|.........-|   |.........|",
  "|.......|..|   |.........|",
  "|.----..--.|   |.........|",
  "|........|.--  |.........|",
  "|.---.-.....------------+|",
  "|...|...-................|",
  "|.........----------------",
  "----|..|..|               ",
  "    -------               "
 ],
 "soko2-1": [
  "--------------------",
  "|........|...|.....|",
  "|.....-..|.-.|.....|",
  "|..|.....|...|.....|",
  "|-.|..-..|.-.|.....|",
  "|...--.......|.....|",
  "|...|...-...-|.....|",
  "|...|..|...--|.....|",
  "|-..|..|----------+|",
  "|..................|",
  "|...|..|------------",
  "--------            "
 ],
 "soko2-2": [
  "  --------          ",
  "--|.|....|          ",
  "|........|----------",
  "|.-...-..|.|.......|",
  "|...-......|.......|",
  "|.-....|...|.......|",
  "|....-.--.-|.......|",
  "|..........|.......|",
  "|.--...|...|.......|",
  "|....-.|---|.......|",
  "--|....|----------+|",
  "  |................|",
  "  ------------------"
 ],
 "soko1-1": [
  "--------------------------",
  "|........................|",
  "|.......|---------------.|",
  "-------.------         |.|",
  " |...........|         |.|",
  " |...........|         |.|",
  "--------.-----         |.|",
  "|............|         |.|",
  "|............|         |.|",
  "-----.--------   ------|.|",
  " |..........|  --|.....|.|",
  " |..........|  |.+.....|.|",
  " |.........|-  |-|.....|.|",
  "-------.----   |.+.....+.|",
  "|........|     |-|.....|--",
  "|........|     |.+.....|  ",
  "|...|-----     --|.....|  ",
  "-----            -------  "
 ],
 "soko1-2": [
  "  ------------------------",
  "  |......................|",
  "  |..-------------------.|",
  "----.|    -----        |.|",
  "|..|.--  --...|        |.|",
  "|.....|--|....|        |.|",
  "|.....|..|....|        |.|",
  "--....|......--        |.|",
  " |.......|...|   ------|.|",
  " |....|..|...| --|.....|.|",
  " |....|--|...| |.+.....|.|",
  " |.......|..-- |-|.....|.|",
  " ----....|.--  |.+.....+.|",
  "    ---.--.|   |-|.....|--",
  "     |.....|   |.+.....|  ",
  "     |..|..|   --|.....|  ",
  "     -------     -------  "
 ]
}

# HOLES (2026-09-29): the official hole/pit squares, (x, y) in MAP coordinates (sokoban.des TRAP lines) -- a remembered
# trap that is not one of these is a phantom (DIVE fall memory wrote one on the square BEFORE the hole: dev27rec)
HOLES = {
 "soko4-1": [(2, 8), (2, 9), (3, 6), (4, 6), (4, 10), (5, 6), (5, 10), (6, 10), (7, 10)],
 "soko4-2": [(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (3, 8), (4, 8), (5, 8), (6, 8)],
 "soko3-1": [(12, 10), (13, 10), (14, 10), (15, 10), (16, 10), (17, 10), (18, 10), (19, 10), (20, 10), (21, 10), (22, 10), (23, 10), (24, 10), (25, 10), (26, 10)],
 "soko3-2": [(12, 10), (13, 10), (14, 10), (15, 10), (16, 10), (17, 10), (18, 10), (19, 10), (20, 10), (21, 10), (22, 10), (23, 10)],
 "soko2-1": [(8, 9), (9, 9), (10, 9), (11, 9), (12, 9), (13, 9), (14, 9), (15, 9), (16, 9), (17, 9)],
 "soko2-2": [(7, 11), (8, 11), (9, 11), (10, 11), (11, 11), (12, 11), (13, 11), (14, 11), (15, 11), (16, 11), (17, 11)],
 "soko1-1": [(8, 1), (9, 1), (10, 1), (11, 1), (12, 1), (13, 1), (14, 1), (15, 1), (16, 1), (17, 1), (18, 1), (19, 1), (20, 1), (21, 1), (22, 1), (23, 1)],
 "soko1-2": [(5, 1), (6, 1), (7, 1), (8, 1), (9, 1), (10, 1), (11, 1), (12, 1), (13, 1), (14, 1), (15, 1), (16, 1), (17, 1), (18, 1), (19, 1), (20, 1), (21, 1), (22, 1)],
}

# PRIZE_PLACES (2026-09-29): the prize closets of the top levels, (x, y) MAP coordinates (sokoban.des $place). The prize
# lies on $place[0] with a CURSED scroll of scare monster and a burned Elbereth: a scroll seen on one of these squares
# names this game's scare monster label (SOKO_SCARE)
PRIZE_PLACES = {'soko1-1': [(16, 11), (16, 13), (16, 15)], 'soko1-2': [(16, 10), (16, 12), (16, 14)]}

# BOULDERS (2026-09-30): official boulder count per level (sokoban.des). Every filled hole consumes one boulder, so
# holes left = holes - boulders + boulders now + boulders destroyed: the bot's hole memory can be checked against it
BOULDERS = {'soko4-1': 10, 'soko4-2': 12, 'soko3-1': 20, 'soko3-2': 16, 'soko2-1': 13, 'soko2-2': 16, 'soko1-1': 18, 'soko1-2': 20}

FLOOR_CHARS = set('.+<>{')


def official_floor(walkable, walls):
    """Place the official map that best matches what we have seen. walkable / walls: bool arrays (H, W) of squares
    seen as floor / as wall. Returns (name, floor_mask or None, score): None unless the match is unambiguous."""
    import numpy as np
    H, W = walkable.shape
    best = (None, None, -10 ** 9, 0)
    for name, rows in MAPS.items():
        h, w = len(rows), max(len(r) for r in rows)
        f = np.zeros((h, w), bool)
        wl = np.zeros((h, w), bool)
        for y, r in enumerate(rows):
            for x, c in enumerate(r):
                if c in FLOOR_CHARS:
                    f[y, x] = True
                elif c != ' ':
                    wl[y, x] = True
        for y0 in range(0, H - h + 1):
            for x0 in range(0, W - w + 1):
                ow, of = walls[y0:y0 + h, x0:x0 + w], walkable[y0:y0 + h, x0:x0 + w]
                good = int((ow & wl).sum() + (of & f).sum())
                bad = int((of & wl).sum() + (ow & f).sum())
                score = good - 5 * bad
                if score > best[2]:
                    best = (name, (f, y0, x0), score, bad)
    name, placed, score, bad = best
    if placed is None or bad > 2 or score < 60:
        return name, None, score
    f, y0, x0 = placed
    out = np.zeros((H, W), bool)
    out[y0:y0 + f.shape[0], x0:x0 + f.shape[1]] = f
    official_floor.holes = frozenset((y0 + y, x0 + x) for x, y in HOLES[name])   # (y, x) game squares of the last match
    official_floor.name = name
    official_floor.region = np.zeros((H, W), bool)
    rg = puzzle_region(name)
    official_floor.region[y0:y0 + rg.shape[0], x0:x0 + rg.shape[1]] = rg
    official_floor.places = frozenset((y0 + y, x0 + x) for x, y in PRIZE_PLACES.get(name, ()))
    return name, out, score


def puzzle_region(name):
    """(2026-09-30) The part of an official map a boulder can ever be in: floor reachable from the holes without
    passing a door ('+': the stair / zoo / closet rooms lie behind doors). (H, W) bool in MAP coordinates."""
    import numpy as np
    rows = MAPS[name]
    h, w = len(rows), max(len(r) for r in rows)
    cell = lambda y, x: rows[y][x] if 0 <= y < h and x < len(rows[y]) else ' '
    start = (HOLES[name][0][1], HOLES[name][0][0])   # holes lie in the puzzle area (the rows don't mark stairs)
    seen, todo = {start}, [start]
    while todo:
        y, x = todo.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                q = (y + dy, x + dx)
                if q not in seen and cell(*q) in FLOOR_CHARS and cell(*q) != '+':
                    seen.add(q)
                    todo.append(q)
    out = np.zeros((h, w), bool)
    for y, x in seen:
        out[y, x] = True
    return out


# Source layout IDs and BotHack solution tags are different namespaces.
# Verified using dat/sokoban.des initial boulder declarations versus the
# BotHack solution's initial stage (explicit starting lists on the top floor).
BOTHACK_LAYOUT_TAGS = {
    'soko4-1': 'soko-1a', 'soko4-2': 'soko-1b',
    'soko3-1': 'soko-2b', 'soko3-2': 'soko-2a',
    'soko2-1': 'soko-3b', 'soko2-2': 'soko-3a',
    'soko1-1': 'soko-4a', 'soko1-2': 'soko-4b',
}


def exact_wall_layout(walls, dlevel):
    """Recognize a resumed Sokoban level by its complete public wall mask.

    Dynamic boulders, monsters, objects and filled traps never select a layout.
    Match exact whole-mask translations among this public branch floor's two
    source maps; partial, extra, wrong-floor or ambiguous masks refuse.
    NetHack3.6.7 dat/sokoban.des MAP blocks and LEVEL declarations.
    """
    import numpy as np
    if type(dlevel) is not int or dlevel not in (1,2,3,4):return None
    walls=np.asarray(walls,dtype=bool)
    if walls.ndim!=2 or not walls.any():return None
    ys,xs=np.nonzero(walls);y0,x0=int(ys.min()),int(xs.min())
    observed=walls[y0:int(ys.max())+1,x0:int(xs.max())+1];matches=[]
    for name,rows in MAPS.items():
        if not name.startswith(f'soko{dlevel}-'):continue
        template=np.zeros((len(rows),max(map(len,rows))),bool)
        for y,row in enumerate(rows):
            for x,c in enumerate(row):template[y,x]=c in '-|'
        yy,xx=np.nonzero(template);template=template[int(yy.min()):int(yy.max())+1,int(xx.min()):int(xx.max())+1]
        if observed.shape==template.shape and np.array_equal(observed,template):matches.append(name)
    return matches[0] if len(matches)==1 else None
