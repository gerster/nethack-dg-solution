"""(ours) SOKO_OPUS: when the Sokoban script fails (BotHack's table is off and the exact search finds nothing), ask
Claude Opus for a push plan through the headless Claude Code CLI (`claude -p`, the user's own login -- no API key).

The call runs in a background process; the bot waits a turn at a time meanwhile, so no single action blocks longer
than the driver's hang timeout (arena_adapter: JF_HANG_TIMEOUT, the arena's 120 s action guard). Every plan is replayed
on the same floor/reach model the exact search uses before a single push is made; an invalid plan goes back to Opus
with the reason, up to MAX_TRIES. A valid plan becomes the endgame executor's cached plan map, so it runs push by push
and stops (and re-asks) the moment the board differs from the plan. Coordinates: the bot uses (y, x); the prompt uses
(x, y) of a cropped map with a ruler, converted back here.
"""
import json
import os
import re
import shutil
import subprocess
import time

MAX_TRIES = 3
CALL_SECONDS = 150        # one Opus call; the bot waits (searching) meanwhile
MAX_CALLS_PER_GAME = 12
D = {'h': (0, -1), 'l': (0, 1), 'k': (-1, 0), 'j': (1, 0)}   # (dy, dx)

PROMPT = """You are planning boulder pushes for a NetHack Sokoban level that a scripted solver could not finish.
Map legend: '#' wall or blocked square, '.' floor, '0' boulder, '^' hole (or pit), '@' you, '>' '<' stairs.
Coordinates are (x, y): x is the column number from the ruler above the map, y the row number at the left.
Rules: you walk in all 8 directions, but you cannot squeeze diagonally between two squares that are each a wall or
a boulder, and you cannot walk onto boulders or holes. You push a boulder orthogonally only (never diagonally),
by stepping into it from the opposite side: it moves one square that way and needs an empty floor or hole square
beyond it (not a wall or another boulder). Pushing a boulder onto a staircase is legal, but don't: '>' is our way
out of this level, and one on the stairs blocks it. A boulder pushed into a hole fills it: both are gone and the square
becomes floor. Between pushes you may walk anywhere reachable. There may be more boulders than holes.
Directions: h = left (x-1), l = right (x+1), k = up (y-1), j = down (y+1).
Goal: fill every hole. Answer with ONLY a JSON list of pushes [[boulder_x, boulder_y, "dir"], ...] in order,
(boulder_x, boulder_y) being the boulder's position just before that push. No prose.

{map}
{feedback}"""


def _claude_bin():
    return shutil.which('claude') or os.path.expanduser('~/.local/bin/claude')


def render(floor, B, Hs, P, stairs):
    """Cropped map text with a column ruler and row numbers; returns (text, y0, x0)."""
    H, W = floor.shape
    cells = [(y, x) for y in range(H) for x in range(W) if floor[y, x]] + list(B) + list(Hs) + [P]
    y0, y1 = min(c[0] for c in cells) - 1, max(c[0] for c in cells) + 1
    x0, x1 = min(c[1] for c in cells) - 1, max(c[1] for c in cells) + 1
    tens = '    ' + ''.join(str((x - x0) // 10 % 10) for x in range(x0, x1 + 1))
    ones = '    ' + ''.join(str((x - x0) % 10) for x in range(x0, x1 + 1))
    lines = [tens, ones]
    for y in range(y0, y1 + 1):
        row = []
        for x in range(x0, x1 + 1):
            c = (y, x)
            inside = 0 <= y < H and 0 <= x < W
            row.append('@' if c == P else '0' if c in B else '^' if c in Hs else
                       '>' if c in stairs else '.' if inside and floor[c] else '#')
        lines.append(f'{y - y0:3d} ' + ''.join(row))
    return '\n'.join(lines), y0, x0


def validate(pushes, floor, B, Hs, P, stairs, reach):
    """Replay pushes given in bot coordinates [((by, bx), (dy, dx)), ...]. Returns (plan_map, None) or (None, why).
    plan_map: {(B, Hs): ((stand_y, stand_x), (dy, dx))} -- the endgame executor's cached-plan format."""
    H, W = floor.shape
    B, Hs, P = frozenset(B), frozenset(Hs), P
    plan = {}
    for i, ((by, bx), (dy, dx)) in enumerate(pushes):
        if (by, bx) not in B:
            return None, f'push {i + 1}: there is no boulder at that square then'
        stand, t = (by - dy, bx - dx), (by + dy, bx + dx)
        if stand not in reach(P, B, Hs):
            return None, f'push {i + 1}: you cannot reach the square behind that boulder'
        if not (0 <= t[0] < H and 0 <= t[1] < W) or not floor[t] or t in B or t in stairs:
            return None, f'push {i + 1}: the square beyond that boulder is blocked'
        plan[(B, Hs)] = (stand, (dy, dx))
        B = B - {(by, bx)}
        if t in Hs:
            Hs = Hs - {t}
        else:
            B = B | {t}
        P = (by, bx)
    if Hs:
        return None, f'after all {len(pushes)} pushes {len(Hs)} hole(s) are still open'
    return plan, None


class OpusSoko:
    """One pending request per board; `step` is called each time the exact search fails on that board."""

    def __init__(self, log):
        self.log = log
        self.req = None           # dict: key, proc, t0, tries, feedback, y0, x0
        self.calls = 0
        self.gave_up = set()

    def step(self, key, floor, B, Hs, P, stairs, reach):
        """'wait' (a request is running: spend a turn), a plan_map (execute it), or None (give up this board)."""
        if key in self.gave_up or self.calls >= MAX_CALLS_PER_GAME and self.req is None:
            return None
        r = self.req
        if r is not None and r['key'] != key:          # the board changed under a pending request: start over
            self._kill()
            r = None
        if r is None:
            self._ask(key, floor, B, Hs, P, stairs, tries=0, feedback='')
            return 'wait'
        if r['proc'].poll() is None:
            if time.time() - r['t0'] > CALL_SECONDS:
                self.log(f'SOKO OPUS try {r["tries"] + 1}: no answer within {CALL_SECONDS}s')
                try:
                    r['proc'].kill()
                except OSError:
                    pass
                return self._retry(key, floor, B, Hs, P, stairs, 'Your last answer took too long; answer faster.')
            return 'wait'
        out = r['proc'].stdout.read() if r['proc'].stdout else ''
        dt = time.time() - r['t0']
        m = re.search(r'\[\s*\[.*\]\s*\]', out, re.S)
        try:
            raw = json.loads(m.group(0)) if m else None
        except ValueError:
            raw = None
        if not raw:
            self.log(f'SOKO OPUS try {r["tries"] + 1}: {dt:.0f}s, no plan in the answer: {out[-160:]!r}')
            return self._retry(key, floor, B, Hs, P, stairs, 'Your last answer had no JSON list of pushes.')
        try:
            pushes = [((int(py) + r['y0'], int(px) + r['x0']), D[str(d)]) for px, py, d in raw]
        except (KeyError, ValueError, TypeError):
            return self._retry(key, floor, B, Hs, P, stairs, 'Use exactly [[x, y, "h|j|k|l"], ...].')
        plan, why = validate(pushes, floor, B, Hs, P, stairs, reach)
        if plan is None:
            self.log(f'SOKO OPUS try {r["tries"] + 1}: {dt:.0f}s, {len(pushes)} pushes rejected: {why}')
            return self._retry(key, floor, B, Hs, P, stairs,
                               f'Your previous plan failed at {why}. Give a corrected full plan from the map above.')
        self.log(f'SOKO OPUS plan accepted: {len(pushes)} pushes for {len(Hs)} holes, try {r["tries"] + 1}, {dt:.0f}s')
        self.req = None
        return plan

    def _retry(self, key, floor, B, Hs, P, stairs, feedback):
        tries = self.req['tries'] + 1 if self.req else 1
        self.req = None
        if tries >= MAX_TRIES or self.calls >= MAX_CALLS_PER_GAME:
            self.gave_up.add(key)
            self.log(f'SOKO OPUS gave up on this board after {tries} tries')
            return None
        self._ask(key, floor, B, Hs, P, stairs, tries=tries, feedback=feedback)
        return 'wait'

    def _ask(self, key, floor, B, Hs, P, stairs, tries, feedback):
        text, y0, x0 = render(floor, B, Hs, P, stairs)
        prompt = PROMPT.format(map=text, feedback=feedback)
        try:
            proc = subprocess.Popen([_claude_bin(), '-p', '--model', 'opus'], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd='/tmp')
            proc.stdin.write(prompt)
            proc.stdin.close()
        except OSError as e:
            self.log(f'SOKO OPUS could not start claude: {e}')
            self.gave_up.add(key)
            self.req = None
            return
        self.calls += 1
        self.req = dict(key=key, proc=proc, t0=time.time(), tries=tries, y0=y0, x0=x0)
        self.log(f'SOKO OPUS asked (try {tries + 1}, call {self.calls}): {len(B)} boulders, {len(Hs)} holes')
        if tries == 0:
            self.log('SOKO OPUS board\n' + text)

    def _kill(self):
        if self.req is not None:
            try:
                self.req['proc'].kill()
            except OSError:
                pass
        self.req = None
