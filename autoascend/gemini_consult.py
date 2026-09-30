"""(ours, 2026-09-30, David) JF_GEMINI_STUCK: Gemini as a consultant for the rare situations the scripted bot has no
good rule for (a monster pinned behind a Sokoban boulder, ...). The prompt is the game state + playbooks/*.md
(source-checked NetHack 3.6.7 facts) + a menu of actions this code can execute; Gemini picks one. None on any
failure -- the caller then does what it did before."""
import json
import os
import urllib.request
from pathlib import Path

import nle.nethack as nh

from . import journal

_PLAYBOOKS = Path(__file__).parent / 'playbooks'
_cache = {}


def playbook(name):
    if name not in _cache:
        try:
            _cache[name] = (_PLAYBOOKS / f'{name}.md').read_text()
        except OSError:
            _cache[name] = ''
    return _cache[name]


def state_text(agent):
    try:
        agent.inventory.items.update(force=True)     # a fresh inventory for every Gemini prompt
    except Exception:  # noqa: BLE001
        pass
    bl = agent.blstats
    inv = []
    for i in agent.inventory.items:
        try:
            letter = agent.inventory.items.get_letter(i)
        except Exception:  # noqa: BLE001
            letter = '?'
        tags = []
        if i.equipped:
            tags.append('in use')
        if i.category == nh.WAND_CLASS and agent.inventory.is_known_empty(i):
            tags.append('KNOWN EMPTY')
        if not i.is_unambiguous() and i.objs and len(i.objs) <= 6:
            tags.append('could be: ' + '/'.join(o.name for o in i.objs))
        inv.append(f'{letter} - {i.text}' + (f' [{"; ".join(tags)}]' if tags else ''))
    ch = agent.character
    return (f"Hero: lawful dwarven Valkyrie, XL {bl.experience_level}, HP {bl.hitpoints}/{bl.max_hitpoints}, "
            f"AC {bl.armor_class}, Dlvl {bl.depth}, turn {bl.time}, hunger state {bl.hunger_state} (0 = not hungry). "
            f"Telepathic: {bool(getattr(ch, 'telepathic', False))}. Blind: {bool(ch.prop.blind)}. "
            f"Last prayer turn: {getattr(agent, 'last_prayer_turn', None)}. "
            f"Luck penalty (no prayer) until turn: {getattr(agent, '_luck_penalty_until', None)}.\n"
            f"Last message: {(agent.message or '')[:160]!r}\nInventory:\n" + '\n'.join(inv))


def ref(name):
    return playbook(f'ref/{name}') if name.endswith('.md') else _read(_PLAYBOOKS / 'ref' / name)


def _read(path):
    k = str(path)
    if k not in _cache:
        try:
            _cache[k] = path.read_text()
        except OSError:
            _cache[k] = ''
    return _cache[k]


def des_level(name):
    """The official level definition (sokoban.des MAZE block) of `name`, e.g. 'soko3-2'."""
    txt = _read(_PLAYBOOKS / 'ref' / 'sokoban.des')
    i = txt.find(f'MAZE:"{name}"')
    if i < 0:
        return ''
    j = txt.find('MAZE:"', i + 5)
    return txt[i:j if j > 0 else None]


def screen_text(agent):
    try:
        rows = [bytes(r).decode('latin1').rstrip() for r in agent.last_observation['tty_chars']]
    except Exception:  # noqa: BLE001
        return ''
    return '\n'.join(rows)


def context(agent, playbooks, refs=(), extra=''):
    """The shared context block: playbooks, wiki refs, extra, journal + map, screen, recent log, state."""
    return ('\n\n'.join(playbook(p) for p in playbooks) +
            ''.join(f'\n\n## Reference: {r} (NetHack wiki snapshot; the 3.6.7 facts above win on conflict)\n{ref(r)}'
                    for r in refs) +
            (f'\n\n## Extra\n{extra}' if extra else '') +
            f'\n\n{journal.render(agent)}' +
            f'\n\n## Current screen (tty, row 0 = messages, bottom 2 = status)\n{screen_text(agent)}' +
            '\n\n## Recent bot log (oldest first)\n' + '\n'.join(getattr(agent, '_recent_log', [])[-60:]) +
            f'\n\n## State\n{state_text(agent)}')


def call(agent, prompt, schema, tag, thinking=1024, timeout=30):
    """One Gemini call with a JSON response schema. Returns the parsed dict or None (logged)."""
    n = getattr(agent, '_gemini_calls', 0)
    if n >= int(os.environ.get('JF_GEMINI_MAX_CALLS', 200)):   # runaway-bug cap only
        return None
    agent._gemini_calls = n + 1
    try:
        key = open(os.path.expanduser('~/.config/gemini/key')).read().strip()
        body = {'contents': [{'parts': [{'text': prompt}]}],
                'generationConfig': {'responseMimeType': 'application/json',
                                     'thinkingConfig': {'thinkingBudget': thinking}, 'responseSchema': schema}}
        model = os.environ.get('JF_ADVISOR_MODEL', 'gemini-flash-latest')
        req = urllib.request.Request(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',
                                     data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json', 'x-goog-api-key': key})
        import time as _t
        import urllib.error
        for attempt in range(4):
            try:
                d = json.load(urllib.request.urlopen(req, timeout=timeout))
                break
            except urllib.error.HTTPError as he:
                # (2026-09-30) 429 Too Many Requests: back off and retry (dev72b: 351 plans lost to the rate limit);
                # 402 Payment Required is not retried (credit gone)
                if he.code != 429 or attempt == 3:
                    raise
                _t.sleep(2 * 2 ** attempt)
        ans = json.loads(''.join(q.get('text', '') for q in d['candidates'][0]['content']['parts'] if not q.get('thought')))
    except Exception as e:  # noqa: BLE001
        agent.log(f'GEMINI {tag} failed ({type(e).__name__}: {str(e)[:80]})')
        return None
    journal.dump(agent)
    return ans


def consult(agent, situation, playbooks, options, tag='stuck', refs=(), extra=''):
    """Ask Gemini to pick one of `options` (list of strings). Returns (option, reason) or (None, why)."""
    if not options:     # callers are gated by their own flags (JF_GEMINI_STUCK / _ITEMS / _DANGER)
        return None, 'off'
    n = getattr(agent, '_gemini_calls', 0)
    if n >= int(os.environ.get('JF_GEMINI_MAX_CALLS', 60)):   # runaway-bug cap only
        return None, 'cap'
    agent._gemini_calls = n + 1
    prompt = ('You advise a NetHack 3.6.7 bot in a situation its code handles badly. Use the facts below '
              '(checked in the game source) and the exact inventory. Pick the single action most likely to get '
              'the bot out of this situation without losing the game; prefer actions with a concrete, known effect.\n\n'
              + '\n\n'.join(playbook(p) for p in playbooks) +
              ''.join(f'\n\n## Reference: {r} (NetHack wiki snapshot; the 3.6.7 facts above win on conflict)\n{ref(r)}'
                      for r in refs) +
              (f'\n\n## Extra\n{extra}' if extra else '') +
              f'\n\n{journal.render(agent)}' +
              f'\n\n## Current screen (tty, row 0 = messages, bottom 2 = status)\n{screen_text(agent)}' +
              '\n\n## Recent bot log (oldest first)\n' + '\n'.join(getattr(agent, '_recent_log', [])[-60:]) +
              f'\n\n## Situation\n{situation}\n\n## State\n{state_text(agent)}\n\n## Options\n' +
              '\n'.join(f'- {o}' for o in options))
    try:
        key = open(os.path.expanduser('~/.config/gemini/key')).read().strip()
        body = {'contents': [{'parts': [{'text': prompt}]}],
                'generationConfig': {'responseMimeType': 'application/json', 'thinkingConfig': {'thinkingBudget': 1024},
                                     'responseSchema': {'type': 'OBJECT', 'properties': {
                                         'action': {'type': 'STRING', 'enum': list(options)},
                                         'reason': {'type': 'STRING'}}, 'required': ['action', 'reason']}}}
        model = os.environ.get('JF_ADVISOR_MODEL', 'gemini-flash-latest')
        req = urllib.request.Request(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',
                                     data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json', 'x-goog-api-key': key})
        d = json.load(urllib.request.urlopen(req, timeout=20))
        ans = json.loads(''.join(q.get('text', '') for q in d['candidates'][0]['content']['parts'] if not q.get('thought')))
    except Exception as e:  # noqa: BLE001
        agent.log(f'GEMINI {tag} failed ({type(e).__name__}: {str(e)[:80]})')
        return None, 'error'
    journal.dump(agent)
    choice = ans.get('action')
    reason = (ans.get('reason') or '')[:200]
    agent.log(f'GEMINI {tag}: {choice!r} -- {reason} (prompt {len(prompt)} chars)')
    return (choice, reason) if choice in options else (None, 'bad answer')
