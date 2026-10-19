"""Current public state + bounded relevant summary, never conversation replay."""
import json

SYSTEM = '''Advise a normal lawful dwarven female Valkyrie in NetHack 3.6.7.
Goal: survive and progress toward Sokoban prize; no tactical combat or Sokoban puzzle control.
Choose exactly one offered legal action, or continue_bot. Legal does not mean useful.
Use current public state as authority. Missing facts are UNKNOWN: never invent nutrition,
prayer cooldown/success, unidentified effects, corpse safety or unseen resources.
Retain useful armor and escape/cure resources; do not remove gear or consume food without benefit.
Food income, training and progression compete; avoid repeating failed moves. Travel does not
acquire food. Cached targets may be stale; no reachability or success is guaranteed.
Hunger codes0=satiated,1=normal,2=hungry,3=weak,4=fainting. Exact nutrition is unknown.
When fed and safe, prefer continue_bot over pointless item use. When Hungry/Weak with an
eligible meal, compare eating now against waiting for an uncertain rescue. Guards remain authoritative.
Output only {"snapshot_id":"copy current ID","choice":"one menu ID"}.
Include "fact_checks" copying decision_facts.checks exactly. These typed facts are authoritative; do not contradict them in your reason. Optional "reason" is at most one short sentence. No other fields, explanations or markdown.'''


def system():
    from . import jf_config
    if getattr(jf_config, 'GEMINI_CACHED_CORE', False):
        from .gemini_advisor import core_system
        return core_system()
    # Preserve already-reviewed item/mechanics knowledge, not historical game turns.
    from .haiku_items import cached_system
    return (cached_system() + '\nStrategic choice schema replaces all item JSON schemas above.\n' + SYSTEM)


def focused_system(packet):
    """Select existing reviewed knowledge by offered capabilities, never case ID."""
    from . import haiku_items as h
    actions = {a.get('action') for a in packet.get('candidates', {}).get('item_actions', [])}
    simple = {'eat', 'take_off', 'wear', 'remove', 'put_on', 'wield', 'inspect_buc', 'drop', 'put_in'}
    if actions - simple:
        return system()  # Complex scroll/writing/dipping capabilities keep full doctrine.
    rules = [h.RING_FOOD_RULES]
    if 'inspect_buc' in actions:
        rules.append(h.INFORMATION_VALUE_RULES)
    if 'eat' in actions:
        rules.append(h.HUNGER_RULES)
    return '\n'.join(rules) + '\n' + SYSTEM


def summary(history, now):
    """Small factual event summary. No previous maps, inventory dumps or replies."""
    events = history.get('events', []) if isinstance(history, dict) else []
    result = {'coverage': history.get('coverage', {}) if isinstance(history, dict) else {},
              'recent_events': [], 'limits': 'Selected public events only; omitted history unknown.'}
    selected = []
    for event in reversed(events):
        t = event.get('t')
        if not isinstance(t, (int, float)) or t > now or now-t > 500:
            continue
        kind = event.get('kind')
        row = {'t': t, 'kind': kind}
        if kind == 'consultant_action_result':
            r = event.get('result', {})
            row.update(action=r.get('decision', {}).get('action'), status=r.get('status'),
                       stop_reason=r.get('stop_reason'), verified=r.get('verified'))
        elif kind == 'public_message' and any(tag in ('food_or_hunger_text','prayer_text') for tag in event.get('tags', [])):
            row['text'] = str(event.get('text', ''))[:180]
        elif kind == 'status_change':
            changes = {k:v for k,v in event.get('changes', {}).items() if k in ('hunger','xl','level_key')}
            if not changes:continue
            row['changes'] = changes
        else:
            continue
        selected.append(row)
        if len(selected) >= 6:break
    result['recent_events'] = list(reversed(selected))
    return result


def request(packet):
    """Pure builder. Keep current strategic facts, one map and exact legal tuples."""
    choices = {}
    for action in packet.get('candidates', {}).get('strategic_actions', []):
        choices['a'+str(len(choices))] = dict(action)
    for action in packet.get('candidates', {}).get('item_actions', []):
        choices['a'+str(len(choices))] = {'action':'item','item_action':dict(action)}
    env = packet.get('environment_snapshot', {})
    current = packet.get('current', {})
    public = {
        'snapshot_id':packet['snapshot_id'], 'hero':packet.get('hero'),
        'level':packet.get('current_level'), 'inventory':current.get('inventory', []),
        'readiness':packet.get('public_readiness'), 'map':packet.get('public_map'),
        'monsters':env.get('monsters', []),'last_message':env.get('last_public_message'),
        'targets':packet.get('targets', {}), 'controller':packet.get('public_controller'),
        'summary':summary(packet.get('public_history', {}), packet.get('hero', {}).get('time', 0)),
        'legal_actions':choices,
    }
    from .specialist_facts import decision_facts
    public['decision_facts'] = decision_facts(public)
    public['decision_facts']['prayer'] = packet.get('prayer_support', public['decision_facts']['prayer'])
    public['response_contract'] = {'snapshot_id': public['snapshot_id'], 'choice': 'one offered menu ID', 'fact_checks': public['decision_facts']['checks'], 'reason': 'optional short factual sentence'}
    from . import jf_config
    if getattr(jf_config, 'GEMINI_CACHED_CORE', False):
        public['response_contract'] = dict(snapshot_id=public['snapshot_id'], choice='one offered menu ID', reason='short factual sentence', needs_capability=None, fact_checks=public['decision_facts']['checks'])
    return json.dumps(public,separators=(',', ':')), choices


def decode(text, packet, choices):
    from .deepseek_strategy import decode_response
    response = decode_response(text)
    if response == {'actions': []}:
        # An empty legacy item reply requests no command. Keep ordinary control.
        response = {'snapshot_id': packet['snapshot_id'], 'choice': next(
            k for k, action in choices.items() if action == {'action': 'continue_bot'}),
            'reason': 'Legacy empty item reply; no action requested.'}
    if 'choice' not in response:
        from .specialist_facts import validate_fact_checks, validate_reason
        public = json.loads(request(packet)[0])
        if not isinstance(response.get('decision'), dict):
            return response  # Full strategic validator rejects missing decision.
        if response['decision'].get('action') != 'continue_bot':
            ok, why = validate_fact_checks(public, response.get('fact_checks'))
            if not ok: raise ValueError(why)
        ok, why = validate_reason(public, response.get('decision', {}).get('food_training_hypothesis'))
        if not ok: raise ValueError(why)
        return response  # Remaining full-schema/state legality checks still apply.
    from . import jf_config
    gemini = getattr(jf_config, 'GEMINI_CACHED_CORE', False)
    if gemini and (set(response) != {'snapshot_id','choice','reason','fact_checks','needs_capability'} or response.get('needs_capability') not in (None,'pray','zap','identify')):
        raise ValueError('invalid Gemini response contract')
    if set(response)-({'snapshot_id','choice','reason','fact_checks','needs_capability'} if gemini else {'snapshot_id','choice','reason','fact_checks'}):
        raise ValueError('extra compact response fields')
    from .specialist_facts import validate_fact_checks, validate_reason
    public = json.loads(request(packet)[0])
    ok, why = validate_fact_checks(public, response.get('fact_checks'))
    if not ok and (gemini or response.get('fact_checks') is not None or choices.get(response.get('choice'), {}).get('action') != 'continue_bot'):
        raise ValueError(why)
    if response.get('snapshot_id') != packet['snapshot_id']:
        raise ValueError('stale compact response')
    choice = response.get('choice')
    if not isinstance(choice,str) or choice not in choices:
        raise ValueError('unlisted compact choice')
    reason = response.get('reason')
    if reason is not None and not isinstance(reason,str):
        raise ValueError('invalid compact reason')
    ok, why = validate_reason(public, reason)
    if not ok: raise ValueError(why)
    # Commentary never authorizes commands. Keep its size bounded without
    # rejecting an otherwise valid, fresh legal selection; raw reply is logged.
    if reason is not None:
        reason = reason[:240]
    decision = dict(choices[choice])
    decision.update(food_training_hypothesis=reason or 'Menu selection; model explanation not requested.',
                    contingent_plan='Observe bounded result and return to ordinary controller.', needs_capability=None)
    return {'snapshot_id':response['snapshot_id'],'decision':decision}
