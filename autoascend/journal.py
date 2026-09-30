"""(ours, 2026-09-30, David) Per-game journal: the decision-relevant history of THIS game as markdown, for the Gemini
consultant's context (gemini_consult.py) and for autopsies (written to JF_LOG_DIR/journal-<pid>.md at each consult).
Events come from the bot's own log lines (agent.log -> note()); identity/level sections are rendered live."""
import os
import re

import nle.nethack as nh

# (section, pattern on the log message); first match wins
_RULES = [
    ('Prayer and Luck', re.compile(r'^PRAY |^NUT prayer|Luck -1|sokoban_guilt|luck penalty', re.I)),
    ('Intrinsics and skills', re.compile(r'^INTRINSIC|^SKILL enhanced')),
    ('Identification', re.compile(r'^WAND engrave text|engrave-test|^QUAFF result|^SELL_PRICE|identified', re.I)),
    ('Sokoban', re.compile(r'^SOKO (ENTERED|DROP|solved|PIT_WALK|BREAKTHROUGH|budget|picking up the prize|pinned|'
                           r'strike-break result|dig-break result|BOTHACK .*(breaking|zapping|throwing .*\(1\)))')),
    ('Close calls', re.compile(r'^RETREAT upstairs|^WAND danger|^ELBERETH engraved|^FAINT guard|^EARLY_ESCAPE|'
                               r'^PANIC.*(hunger|starv)|^GEMINI')),
    ('Travel', re.compile(r'^DIVE level|^STAIRS ')),
]
_CAP = {'Prayer and Luck': 25, 'Intrinsics and skills': 20, 'Identification': 40, 'Sokoban': 40, 'Close calls': 30,
        'Travel': 30}


def note(agent, msg, turn):
    maybe_dump(agent, turn)
    for sec, rx in _RULES:
        if rx.search(msg):
            j = agent.__dict__.setdefault('_journal', {})
            lst = j.setdefault(sec, [])
            if lst and lst[-1].endswith(msg[:200]):
                return      # the same line repeated
            lst.append(f'T{turn}: {msg[:200]}')
            # keep the first entries (how the game began) and the latest ones
            cap = _CAP.get(sec, 30)
            if len(lst) > cap:
                del lst[cap // 3]
            return


def level_map(agent, lv, you=None):
    """The bot's own memory of a level as ASCII (what it BELIEVES, not the screen): background from lv.objects,
    '0' boulders it believes in (Sokoban), '*' squares with remembered items, ',' walkable but background unknown,
    '@' us. Legend: # wall, . floor, + closed door, | open door, < > stairs, ^ trap/hole, _ altar, { fountain, } water."""
    from .glyph import G
    from . import utils
    import numpy as np
    H, W = lv.objects.shape
    out = np.full((H, W), ' ', dtype='<U1')
    o = lv.objects
    for grp, ch in ((G.WALL, '#'), (G.FLOOR, '.'), (G.DOOR_CLOSED, '+'), (G.DOOR_OPENED, '|'), (G.STAIR_UP, '<'),
                    (G.STAIR_DOWN, '>'), (G.TRAPS, '^'), (G.ALTAR, '_'), (G.FOUNTAIN, '{'),
                    (getattr(agent, '_wet_glyphs', frozenset()), '}')):
        out[utils.isin(o, grp)] = ch
    out[(o == -1) & lv.walkable] = ','
    try:
        out[(lv.item_count > 0) & (out != '^')] = '*'
    except Exception:  # noqa: BLE001
        pass
    for q in getattr(lv, 'soko_holes', ()) or ():
        out[q] = '^'
    gl = getattr(agent, 'global_logic', None)
    known = getattr(gl, '_soko_known_b', {}).get(lv.key()) if gl is not None else None
    if known is not None and known.shape == out.shape:
        out[known] = '0'
    if lv.key() == agent.current_level().key():
        out[utils.isin(agent.glyphs, G.BOULDER)] = '0'
    for q in getattr(lv, 'soko_blocks', ()) or ():
        out[q] = 'X'
    if you is not None:
        out[you] = '@'
    rows = [''.join(r).rstrip() for r in out]
    while rows and not rows[-1]:
        rows.pop()
    while rows and not rows[0]:
        rows.pop(0)
    return '\n'.join(rows)


def maps(agent, only_current=False):
    cur = agent.current_level()
    parts = []
    for key, lv in sorted(agent.levels.items(), key=lambda kv: tuple(int(v) for v in kv[0])):
        if only_current and lv is not cur:
            continue
        you = (int(agent.blstats.y), int(agent.blstats.x)) if lv is cur else None
        dn, ln = (int(v) for v in key)
        parts.append(f'### Level {dn}:{ln}{" (current)" if lv is cur else ""}\n```\n{level_map(agent, lv, you)}\n```')
    return '## The bot\'s map memory (X = square it treats as blocked; 0 = boulder it believes in)\n' + '\n'.join(parts)


def render(agent):
    j = getattr(agent, '_journal', {})
    out = ['# Journal of this game (bot-written; facts it observed)']
    try:
        ids, unk = [], []
        for i in agent.inventory.items:
            if i.category in (nh.WAND_CLASS, nh.POTION_CLASS, nh.SCROLL_CLASS, nh.RING_CLASS, nh.AMULET_CLASS):
                if i.is_unambiguous():
                    ids.append(i.text + (' [known empty]' if agent.inventory.is_known_empty(i) else ''))
                elif i.objs:
                    unk.append(f'{i.text}: {len(i.objs)} possibilities' +
                               (f' ({"/".join(o.name for o in i.objs)})' if len(i.objs) <= 6 else ''))
        out.append('## Magic items carried\nIdentified: ' + ('; '.join(ids) or 'none') +
                   '\nUnidentified: ' + ('; '.join(unk) or 'none'))
    except Exception:  # noqa: BLE001
        pass
    try:
        lv_lines = []
        for key, lv in sorted(agent.levels.items(), key=lambda kv: tuple(int(v) for v in kv[0])):
            feats = []
            if getattr(lv, 'altars', None):
                feats.append(f'altar(s) {list(lv.altars.values())}')
            if lv.shop.any():
                feats.append('shop')
            dn, ln = (int(v) for v in key)
            lv_lines.append(f'- level {dn}:{ln}' + (f': {", ".join(feats)}' if feats else ''))
        out.append('## Levels visited (dungeon:level; 0 = Dungeons of Doom, 2 = Mines, 4 = Sokoban)\n' +
                   '\n'.join(lv_lines[-30:]))
    except Exception:  # noqa: BLE001
        pass
    for sec, _ in _RULES:
        if j.get(sec):
            out.append(f'## {sec}\n' + '\n'.join(j[sec]))
    try:
        out.append(maps(agent, only_current=True))
    except Exception as e:  # noqa: BLE001
        out.append(f'(map render failed: {e})')
    return '\n\n'.join(out)


def dump(agent):
    d = os.environ.get('JF_LOG_DIR')
    if not d:
        return
    try:
        with open(os.path.join(d, f'journal-{os.getpid()}.md'), 'w') as f:
            f.write(render(agent) + '\n\n' + maps(agent))
    except Exception:  # noqa: BLE001
        pass


def maybe_dump(agent, turn):
    """(2026-09-30, David) the level layouts in the bot's memory, written to JF_LOG_DIR/journal-<pid>.md every 200
    turns (read-only: never changes play)."""
    if os.environ.get('JF_JOURNAL') == '0' or turn - getattr(agent, '_journal_dump_t', -999) < 200:
        return
    agent._journal_dump_t = turn
    dump(agent)
