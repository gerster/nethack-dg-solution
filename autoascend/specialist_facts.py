"""Pure public-fact contracts; no RNG, native memory, or game commands.
NetHack3.6.7: youprop.h139–142 (intrinsic/extrinsic telepathy),
do_wear.c2113–2127 (AC), pray.c201–202,1220–1225,1840–1895 (prayer).
"""
def prayer_contract(public):
    hero = public.get('hero') or {}
    ready = public.get('readiness') or {}
    context = (public.get('controller') or {}).get('public_context') or {}
    hunger = context.get('hunger_planning') or {}
    level = public.get('level') or {}
    menu = public.get('legal_actions') or {}
    reason = None
    key = level.get('key')
    branch = key[0] if isinstance(key, (list, tuple)) and len(key) == 2 else None
    if branch in (1, 4): reason = 'Gehennom/Sokoban excluded'
    elif branch is None: reason = 'branch unknown'
    elif ready.get('calm') is not True or ready.get('normal_input') is not True: reason = 'ordinary calm input required'
    elif ready.get('polymorph') or ready.get('blind') or ready.get('hallucinating') or ready.get('held_or_engulfed'): reason = 'unsupported public condition'
    elif hero.get('hunger') not in (3, 4): reason = 'awake Weak/Fainting hunger required'
    elif hero.get('hp') != hero.get('hpmax') or not hero.get('hpmax'): reason = 'hunger-only full-HP scope'
    elif hunger.get('last_prayer_failed') is not False: reason = 'failed/unknown prayer history'
    elif any(v.get('item_action', {}).get('action') == 'eat' for v in menu.values()): reason = 'eligible meal precedes hunger prayer'
    elif not (hunger.get('cooldown_observed_zero_since_last_prayer') is True or
              isinstance(hunger.get('prayer_gap'), (int, float)) and hunger['prayer_gap'] > 1500 or
              hunger.get('last_prayer_turn') is None and hero.get('time', 0) > 1500): reason = 'public cooldown evidence/1500-turn conservative gap required'
    return {'eligible': reason is None, 'reason': reason, 'success_guaranteed': False,
            'limits': 'Eligibility is permission to attempt under public policy, not proof of cooldown/Luck/alignment or success.'}


def decision_facts(public):
    context = (public.get('controller') or {}).get('public_context') or {}
    menu = public.get('legal_actions') or {}
    wear = {v.get('item_action', {}).get('letter') for v in menu.values()
            if v.get('item_action', {}).get('action') == 'wear'}
    facts = {'intrinsic_telepathy_alone_grants_sighted_sensing': False,
             'inspect_buc_establishes_genuinely_unknown_buc': False,
             'prayer_success_guaranteed': False}
    for row in context.get('public_armor_comparisons') or []:
        if row.get('ref') not in wear: continue
        delta = row.get('ac_delta_if_worn')
        facts['armor_' + str(row['ref']) + '_ac_effect'] = (
            'unknown' if delta is None else 'improves' if delta < 0 else 'worsens' if delta > 0 else 'unchanged')
    return {'checks': facts, 'prayer': prayer_contract(public),
            'limits': 'AC direction is a reported estimate, not a guarantee of enchantment/BUC or overall desirability. Extrinsic ESP can add sighted sensing even with intrinsic telepathy. inspect_buc only recovers already-known public BUC.'}


def validate_fact_checks(public, checks):
    expected = decision_facts(public)['checks']
    if not isinstance(checks, dict) or checks != expected:
        return False, 'missing or contradictory typed factual checks'
    # dict equality would otherwise accept1asTrue and0asFalse.
    if any(type(checks[k]) is not type(v) for k, v in expected.items()):
        return False, 'incorrect factual value type'
    return True, 'public factual checks match'


def validate_reason(public, reason):
    """Veto explicit AC-direction or hunger-urgency contradictions, not strategy rankings.

    Checks only identified candidate armor mentioned as the subject of an AC
    claim. It does not rank items, infer BUC or force an armor swap.
    """
    import re
    if not isinstance(reason, str): return True, 'no factual prose claim'
    if (public.get('hero') or {}).get('hunger') in (3, 4):
        if re.search(r"\b(?:no (?:current )?emergency|no (?:current )?danger|without current danger|no death risk|only hungry)\b", reason, re.I):
            return False, 'Weak/Fainting hunger contradicts denial of a hunger emergency'
    context = (public.get('controller') or {}).get('public_context') or {}
    for row in context.get('public_armor_comparisons') or []:
        name, delta = row.get('type'), row.get('ac_delta_if_worn')
        if not name or delta is None or delta == 0: continue
        wrong = r'(?:worsen\w*|worse)' if delta < 0 else r'(?:improv\w*|better)'
        subject = re.escape(name)
        patterns = [subject + r'[^.;]{0,45}\b' + wrong + r'[^.;]{0,20}\bAC\b',
                    subject + r'[^.;]{0,25}\bAC\b[^.;]{0,20}\b' + wrong]
        for pattern in patterns:
            match = re.search(pattern, reason, re.I)
            if match and not re.search(r"\b(?:not|never|cannot|can't|don't|doesn't)\b[^.;]{0,16}\b" + wrong, match.group(), re.I):
                return False, 'armor AC direction contradicts public delta for ' + str(row.get('ref'))
    return True, 'no detected explicit factual contradiction'
