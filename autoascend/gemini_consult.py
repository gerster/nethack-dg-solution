"""(ours, 2026-09-30, David) JF_GEMINI_STUCK: Gemini as a consultant for the rare situations the scripted bot has no
good rule for (a monster pinned behind a Sokoban boulder, ...). The prompt is the game state + playbooks/*.md
(source-checked NetHack 3.6.7 facts) + a menu of actions this code can execute; Gemini picks one. None on any
failure -- the caller then does what it did before."""
import json
import os
import urllib.request
import urllib.error
from pathlib import Path

import nle.nethack as nh

from . import journal

_PLAYBOOKS = Path(__file__).parent / 'playbooks'
SPLIT = '\n<<<DYNAMIC>>>\n'   # static (cacheable) context above, per-call context below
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


PRE = '\n<<<PREAMBLE>>>\n'   # caller's own instructions above, its static context below
_ALL_PLAYBOOKS = ('strategy', 'items', 'danger', 'sokoban')
_ALL_REFS = ('Identification.txt', 'Prayer.txt', 'Sokoban.txt', 'Valkyrie.txt')


def canonical_static():
    """(2026-10-08, David: 'optimize for cache') ONE static prefix for every Claude call -- all playbooks and refs
    in a fixed order -- so every call site, every game and every parallel worker shares one cache entry. Before,
    each call site sent its own subset and order behind its own preamble: five prefixes, mostly cold."""
    return ('You advise a NetHack 3.6.7 bot. The facts below were checked in the game source; the request after '
            'them says what is needed now.\n\n' + '\n\n'.join(playbook(p) for p in _ALL_PLAYBOOKS) +
            ''.join(f'\n\n## Reference: {r} (NetHack wiki snapshot; the 3.6.7 facts above win on conflict)\n{ref(r)}'
                    for r in _ALL_REFS))


def context(agent, playbooks, refs=(), extra=''):
    """The shared context block: playbooks, wiki refs, extra, journal + map, screen, recent log, state."""
    return (PRE + '\n\n'.join(playbook(p) for p in playbooks) +
            ''.join(f'\n\n## Reference: {r} (NetHack wiki snapshot; the 3.6.7 facts above win on conflict)\n{ref(r)}'
                    for r in refs) +
            SPLIT +
            (f'\n\n## Extra\n{extra}' if extra else '') +
            f'\n\n{journal.render(agent)}' +
            f'\n\n## Current screen (tty, row 0 = messages, bottom 2 = status)\n{screen_text(agent)}' +
            '\n\n## Recent bot log (oldest first)\n' + '\n'.join(getattr(agent, '_recent_log', [])[-60:]) +
            f'\n\n## State\n{state_text(agent)}')


def _json_schema(g, enums=None, path=''):
    """Gemini-style schema (OBJECT/STRING, no additionalProperties) -> JSON Schema for Claude structured outputs.
    With `enums` (a dict) the enum lists are left out of the schema and collected there instead: the schema sits
    ahead of the system prompt in Claude's cache prefix, so per-call enums (inventory options) broke the cache
    (2026-10-08, dev171: 9 of 10 calls wrote 11.7k tokens, 1 hit)."""
    t = g.get('type', '').lower()
    out = {'type': {'object': 'object', 'string': 'string', 'integer': 'integer', 'array': 'array',
                    'boolean': 'boolean', 'number': 'number'}.get(t, t)}
    if 'enum' in g:
        if enums is None:
            out['enum'] = g['enum']
        else:
            enums[path or 'value'] = g['enum']
    if t == 'object':
        out['properties'] = {k: _json_schema(v, enums, f'{path}.{k}' if path else k)
                             for k, v in g.get('properties', {}).items()}
        out['required'] = g.get('required', list(out['properties']))
        out['additionalProperties'] = False
    if t == 'array':
        out['items'] = _json_schema(g['items'], enums, f'{path}[]')
    return out


_client = None


def _llm(tag):
    """(2026-10-09, David: tactics on Sonnet) JF_LLM_<TAG> (e.g. JF_LLM_TACTICS=sonnet) overrides JF_LLM per agent."""
    return os.environ.get(f'JF_LLM_{tag.upper()}') or os.environ.get('JF_LLM')


def _claude(agent, prompt, schema, tag, timeout):
    """(2026-09-30, David) JF_LLM=haiku|sonnet: Claude with structured JSON output; the static part of the prompt
    (playbooks, wiki) is the cached system block, the per-call context the user message."""
    global _client
    import anthropic
    if _client is None:
        key = os.environ.get('ANTHROPIC_API_KEY')
        if not key:
            try:
                key = open(os.path.expanduser('~/.config/anthropic/key')).read().strip()
            except OSError:
                key = None
        if not key:   # (2026-10-08, David) personal-org key in the macOS Keychain
            import subprocess
            try:
                key = subprocess.run(['security', 'find-generic-password', '-s', 'anthropic-personal', '-w'],
                                     capture_output=True, text=True, timeout=10).stdout.strip() or None
            except Exception:  # noqa: BLE001
                key = None
        _client = anthropic.Anthropic(api_key=key, timeout=timeout, max_retries=3)
    preamble, _, rest = prompt.rpartition(PRE)
    static, _, dynamic = rest.partition(SPLIT)
    if not dynamic:
        dynamic = rest
    # the caller's own static subset is dropped: canonical_static() holds all of it
    dynamic = (preamble.strip() + '\n\n' + dynamic.lstrip()) if preamble.strip() else dynamic
    static = canonical_static()
    llm = _llm(tag)
    enums = {}
    fmt = {'type': 'json_schema', 'schema': _json_schema(schema, enums)}
    if enums:
        dynamic += ''.join(f'\n\nThe "{k}" field must be exactly one of these strings, copied verbatim:\n' +
                           '\n'.join(f'- {v}' for v in vals) for k, vals in enums.items())
    model = os.environ.get('JF_LLM_MODEL', f'claude-{llm if llm in ("sonnet", "opus") else "haiku"}-5-5')
    kw = {'output_config': {'format': fmt}}
    if llm in ('sonnet', 'opus') or os.environ.get('JF_LLM_EFFORT'):
        kw['output_config']['effort'] = os.environ.get('JF_LLM_EFFORT', 'medium')
    system = [{'type': 'text', 'text': static or 'You advise a NetHack 3.6.7 bot.', 'cache_control': {'type': 'ephemeral'}}]
    import time
    t0 = time.time()
    r = _client.messages.create(model=model, max_tokens=4000, system=system,
                                messages=[{'role': 'user', 'content': dynamic}], **kw)
    u = r.usage
    st = agent.__dict__.setdefault('_llm_usage', {'in': 0, 'cached': 0, 'cache_write': 0, 'out': 0, 'calls': 0})
    st['in'] += u.input_tokens
    st['cached'] += getattr(u, 'cache_read_input_tokens', 0) or 0
    st['cache_write'] += getattr(u, 'cache_creation_input_tokens', 0) or 0
    st['out'] += u.output_tokens
    st['calls'] += 1
    # $/MTok (input, output); cache read 0.1x (Opus 5.5: 0.05x), 5-minute cache write 1.25x
    p_in, p_out = {'opus': (4.0, 20.0), 'sonnet': (2.0, 10.0)}.get(model.split('-')[1], (0.10, 0.50))
    rd = getattr(u, 'cache_read_input_tokens', 0) or 0
    wr = getattr(u, 'cache_creation_input_tokens', 0) or 0
    usd = (u.input_tokens * p_in + rd * p_in * (0.05 if 'opus' in model else 0.1) + wr * p_in * 1.25 +
           u.output_tokens * p_out) / 1e6
    st['usd'] = st.get('usd', 0.0) + usd
    agent.log(f'LLM {model} {tag}: in={u.input_tokens} cached={rd} write={wr} out={u.output_tokens} '
              f'stop={r.stop_reason} {(time.time() - t0):.1f}s ${usd:.4f} (game ${st["usd"]:.3f})')
    if r.stop_reason == 'refusal':
        return None
    text = next(b.text for b in r.content if b.type == 'text')
    return json.loads(text)


def _claude_cli(agent, prompt, schema, tag, timeout=180):
    """(2026-09-30, David) JF_LLM=cli: the Claude Code CLI in headless mode (`claude -p`, the user's subscription, no
    API key). Static context = the system prompt (replacing Claude Code's own), tools off, JSON schema output."""
    import subprocess
    static, _, dynamic = prompt.partition(SPLIT)
    if not dynamic:
        static, dynamic = '', prompt
    model = os.environ.get('JF_LLM_MODEL', 'haiku')
    cmd = [os.environ.get('JF_CLAUDE_BIN', os.path.expanduser('~/.local/bin/claude')), '-p', '--model', model,
           '--no-session-persistence', '--output-format', 'json', '--tools', '',
           '--system-prompt', (static or 'You advise a NetHack 3.6.7 bot.') +
           '\n\nAnswer only through the structured output.',
           '--json-schema', json.dumps(_json_schema(schema))]
    if os.environ.get('JF_LLM_EFFORT'):
        cmd += ['--effort', os.environ['JF_LLM_EFFORT']]
    r = subprocess.run(cmd, input=dynamic, capture_output=True, text=True, timeout=timeout, cwd='/tmp')
    d = json.loads(r.stdout)
    u = d.get('usage', {})
    st = agent.__dict__.setdefault('_llm_usage', {'in': 0, 'cached': 0, 'cache_write': 0, 'out': 0, 'calls': 0, 'usd': 0.0})
    st['in'] += u.get('input_tokens', 0); st['cached'] += u.get('cache_read_input_tokens', 0)
    st['cache_write'] += u.get('cache_creation_input_tokens', 0); st['out'] += u.get('output_tokens', 0)
    st['calls'] += 1; st['usd'] = st.get('usd', 0.0) + float(d.get('total_cost_usd') or 0)
    agent.log(f'LLM cli {model} {tag}: in={u.get("input_tokens")} cached={u.get("cache_read_input_tokens")} '
              f'write={u.get("cache_creation_input_tokens")} out={u.get("output_tokens")} {d.get("duration_ms")}ms '
              f'list ${float(d.get("total_cost_usd") or 0):.4f} (game ${st["usd"]:.3f})')
    if d.get('is_error') or d.get('structured_output') is None:
        agent.log(f'LLM cli error: {str(d.get("result"))[:120]}')
        return None
    return d['structured_output']


def _ollama(agent, prompt, schema, tag, timeout=600):
    """(2026-09-30, David: cheaper) JF_LLM=ollama: a local model (JF_LLM_MODEL, default qwen3.8:27b) on this Mac's GPU,
    JSON-schema output; JF_LLM_THINK=0 turns its reasoning off (faster, weaker)."""
    import time as _t
    static, _, dynamic = prompt.partition(SPLIT)
    body = {'model': os.environ.get('JF_LLM_MODEL', 'qwen3.8:27b'), 'stream': False, 'format': _json_schema(schema),
            'think': os.environ.get('JF_LLM_THINK', '1') != '0',
            'options': {'num_ctx': int(os.environ.get('JF_LLM_CTX', 32768))},
            'messages': [{'role': 'system', 'content': (static or 'You advise a NetHack 3.6.7 bot.') +
                          '\n\nReply with JSON matching the schema.'},
                         {'role': 'user', 'content': dynamic or prompt}]}
    t0 = _t.time()
    req = urllib.request.Request('http://localhost:11434/api/chat', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    d = json.load(urllib.request.urlopen(req, timeout=timeout))
    st = agent.__dict__.setdefault('_llm_usage', {'in': 0, 'out': 0, 'calls': 0, 'secs': 0.0})
    st['in'] = st.get('in', 0) + d.get('prompt_eval_count', 0); st['out'] = st.get('out', 0) + d.get('eval_count', 0)
    st['calls'] = st.get('calls', 0) + 1; st['secs'] = st.get('secs', 0.0) + (_t.time() - t0)
    agent.log(f'LLM ollama {body["model"]} {tag}: in={d.get("prompt_eval_count")} out={d.get("eval_count")} '
              f'{_t.time() - t0:.1f}s')
    return json.loads(d['message']['content'])


def _openai(agent, prompt, schema, tag, timeout=120):
    """(2026-09-30) JF_LLM=openai: OpenAI Responses API (JF_LLM_MODEL, default gpt-5.6-luna -- 18/20 on the NetHack
    quiz), JSON-schema output; the static context goes first so OpenAI's automatic prefix caching applies."""
    key = open(os.path.expanduser('~/.config/openai/key')).read().strip()
    static, _, dynamic = prompt.partition(SPLIT)
    body = {'model': os.environ.get('JF_LLM_MODEL', 'gpt-5.6-luna'),
            'instructions': (static or 'You advise a NetHack 3.6.7 bot.'), 'input': dynamic or prompt,
            'text': {'format': {'type': 'json_schema', 'name': 'plan', 'schema': _json_schema(schema), 'strict': True}}}
    if os.environ.get('JF_LLM_EFFORT'):
        body['reasoning'] = {'effort': os.environ['JF_LLM_EFFORT']}
    req = urllib.request.Request('https://api.openai.com/v1/responses', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'})
    d = json.load(urllib.request.urlopen(req, timeout=timeout))
    u = d.get('usage') or {}
    cached = (u.get('input_tokens_details') or {}).get('cached_tokens', 0)
    st = agent.__dict__.setdefault('_llm_usage', {'in': 0, 'cached': 0, 'out': 0, 'calls': 0})
    st['in'] = st.get('in', 0) + u.get('input_tokens', 0); st['cached'] = st.get('cached', 0) + cached
    st['out'] = st.get('out', 0) + u.get('output_tokens', 0); st['calls'] = st.get('calls', 0) + 1
    agent.log(f'LLM openai {body["model"]} {tag}: in={u.get("input_tokens")} cached={cached} out={u.get("output_tokens")}')
    txt = ''.join(c.get('text', '') for o in d.get('output', []) if o.get('type') == 'message' for c in o.get('content', []))
    return json.loads(txt)


def call(agent, prompt, schema, tag, thinking=1024, timeout=30):
    """One LLM call with a JSON response schema (Gemini by default; JF_LLM=haiku|sonnet for Claude). Returns the
    parsed dict or None (logged)."""
    if _llm(tag) not in ('haiku', 'sonnet', 'opus'):
        prompt = prompt.replace(PRE, '')    # only the Claude API path splits on the preamble marker
    n = getattr(agent, '_gemini_calls', 0)
    if os.environ.get('JF_LLM_DUMP') and n < int(os.environ.get('JF_LLM_DUMP')) and os.environ.get('JF_LOG_DIR'):
        # (2026-09-30, David: 'what context are we using') the full prompt as sent, for reading
        try:
            with open(os.path.join(os.environ['JF_LOG_DIR'], f'prompt-{os.getpid()}-{n + 1}-{tag}.md'), 'w') as f:
                f.write(prompt.replace(PRE, '\n\n').replace(SPLIT, '\n\n---------- (above: static, cacheable | below: per call) ----------\n\n')
                        + '\n\n## Response schema\n' + json.dumps(schema, indent=1))
        except OSError:
            pass
    if n >= int(os.environ.get('JF_GEMINI_MAX_CALLS', 30)):   # per-game cap (cost)
        return None
    agent._gemini_calls = n + 1
    if _llm(tag) in ('haiku', 'sonnet', 'opus', 'cli', 'ollama', 'openai'):
        try:
            llm = _llm(tag)
            ans = (_claude_cli(agent, prompt, schema, tag) if llm == 'cli' else
                   _ollama(agent, prompt, schema, tag) if llm == 'ollama' else
                   _openai(agent, prompt, schema, tag) if llm == 'openai' else
                   _claude(agent, prompt, schema, tag, timeout=120))
        except Exception as e:  # noqa: BLE001
            agent.log(f'LLM {tag} failed ({type(e).__name__}: {str(e)[:100]})')
            return None
        journal.dump(agent)
        return ans
    prompt = prompt.replace(SPLIT, '\n\n')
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
    """Ask the LLM to pick one of `options` (list of strings). Returns (option, reason) or (None, why)."""
    if not options:     # callers are gated by their own flags (JF_GEMINI_STUCK / _ITEMS / _DANGER)
        return None, 'off'
    prompt = ('You advise a NetHack 3.6.7 bot in a situation its code handles badly. Use the facts below '
              '(checked in the game source) and the exact inventory. Pick the single action most likely to get '
              'the bot out of this situation without losing the game; prefer actions with a concrete, known effect.\n\n'
              + context(agent, playbooks, refs, extra) +
              f'\n\n## Situation\n{situation}\n\n## Options\n' + '\n'.join(f'- {o}' for o in options))
    schema = {'type': 'OBJECT', 'properties': {'action': {'type': 'STRING', 'enum': list(options)},
                                               'reason': {'type': 'STRING'}}, 'required': ['action', 'reason']}
    ans = call(agent, prompt, schema, tag)
    if not ans:
        return None, 'error'
    choice = ans.get('action')
    reason = (ans.get('reason') or '')[:200]
    agent.log(f'GEMINI {tag}: {choice!r} -- {reason} (prompt {len(prompt)} chars)')
    if choice not in options:   # dev176: Sonnet answered 'elbereth' for 'elbereth: engrave Elbereth here ...'
        hits = [o for o in options if isinstance(choice, str) and choice and
                (o.startswith(choice + ':') or o.startswith(choice + ' ('))]
        choice = hits[0] if len(hits) == 1 else choice
    return (choice, reason) if choice in options else (None, 'bad answer')
