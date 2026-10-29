"""Player-public identify menu consumer; invent.c:2292-2312, PICK_ANY.

Every byte is rebound by ArenaEnvAdapter; no object IDs or native memory.
"""
import re
import json
from nle import nethack as nh

TITLE = re.compile(r'What would you like to identify (first|next)\?')


def _record_planning_progress(agent, state, terminal=False):
    from . import jf_config
    if not state or jf_config.ITEM_ID_PERSISTENT_PLANS is not True:
        return
    advisor = agent.global_logic.__dict__.get('_item_id_advisor')
    if advisor is None:
        return
    observed = {chr(int(k)):bytes(v).split(b'\0')[0].decode('latin1')
                for k,v in zip(agent._observation['inv_letters'],
                               agent._observation['inv_strs']) if k}
    for selection in state.get('planning_selections', state.get('advised_selections', [])):
        if not selection.get('confirmed') or selection.get('planning_observation_recorded'):
            continue
        after = observed.get(selection['ref'])
        if terminal or (after is not None and after != selection['before_text']):
            advisor.planning_memory.observed_identification(selection, after)
            selection['planning_observation_recorded'] = True
            selection['planning_public_text_changed'] = (
                after is not None and after != selection['before_text'])
    if (terminal and not state.get('planning_replan_requested')
            and any(s.get('planning_public_text_changed') for s in
                    state.get('planning_selections', state.get('advised_selections', [])))):
        advisor.handoff.request_decision()
        state['planning_replan_requested'] = True



def _fallback_rows(agent, request, state):
    """Collect the whole public menu before applying the existing fallback rank.

    wintty.c:2092-2100: next-page at the last page is noncommitting.
    No inventory action or additional game turn is authorized by traversal.
    """
    page = request['menu_page']
    pages = state.setdefault('fallback_pages', {})
    if not pages and page:
        return None, ord('^')
    if not state.get('fallback_complete'):
        if page not in pages:
            if len(pages) >= 8 or page != len(pages):
                agent.log('NATIVE identify fallback page limit or discontinuity; cancel')
                return None, 27
            pages[page] = request['menu_rows']
            return None, ord('>')
        if page != max(pages):
            raise ValueError('Native identify fallback repeated a nonfinal page')
        state['fallback_complete'] = True
    rows = [row for p in sorted(pages) for row in pages[p]]
    selectors = [r['selector'] for r in rows if r['selector']]
    if len(selectors) != len(set(selectors)):
        raise ValueError('Native identify fallback has duplicate selectors')
    return rows, None


def next_key(agent, request):
    state = getattr(agent, '_native_identify', None)
    _record_planning_progress(agent, state, terminal=request['kind'] == 'command')
    if request['kind'] == 'command':
        if state:
            observed = {chr(int(k)):bytes(v).split(b'\0')[0].decode('latin1')
                        for k,v in zip(agent._observation['inv_letters'],agent._observation['inv_strs']) if k}
            advisor=agent.global_logic.__dict__.get('_item_id_advisor')
            if advisor is not None:
                for decision in state.get('advisor_decisions',[]):
                    if decision['reported']:continue
                    action=decision['action'];ref=action.get('letter')
                    selection=next((s for s in state.get('advised_selections',[])
                                    if s['snapshot_id']==decision['snapshot_id']),None)
                    changed=bool(selection and observed.get(ref) is not None
                                 and observed[ref]!=selection['before_text'])
                    if action['action']=='continue':status='continued'
                    elif selection and selection.get('confirmed'):
                        status='backend_verified' if changed else 'unverified_effect'
                    elif changed:status='unverified_effect'
                    else:status='rejected_unconfirmed_selection'
                    after=dict(inventory=[dict(ref=k,text=v)for k,v in observed.items()],
                               state=dict(time=int(agent.blstats.time),hp=int(agent.blstats.hitpoints),
                                          hpmax=int(agent.blstats.max_hitpoints)))
                    receipt=advisor.handoff.external_completion(decision['snapshot_id'],action,
                        decision['before'],after,status=status,input_after=request['kind'],
                        reconsider=status=='backend_verified')
                    agent.log('ITEM_ID transaction '+json.dumps(receipt,sort_keys=True))
                    decision['reported']=True
            for selection in state.get('advised_selections', []):
                after = observed.get(selection['ref'])
                agent.log('ITEM_ID native_menu_receipt '+json.dumps(
                    {**selection,'after_text':after,'public_text_changed':
                     after is not None and after != selection['before_text']},sort_keys=True))
        agent._native_identify = None
        return None
    if request['kind'] == 'more':
        return 32
    rows = request['menu_rows']
    title = next((r['text'] for r in rows if TITLE.search(r['text'])), None)
    if request['kind'] != 'menu':
        if state:
            raise ValueError('Native identify left menu without command/More boundary')
        return None
    if not state:
        if not title:
            return None
        state = dict(session=request['session'], pending=None, visited=set(), picks=0)
        agent._native_identify = state
    if state['session'] != request['session']:
        raise ValueError('Native identify session changed')
    if request['menu_page'] < 0:
        raise ValueError('Native identify has no displayed page')
    pending = state['pending']
    if pending:
        selector, page, target = pending
        matches = [r for r in rows if r['selector'] == selector]
        if request['menu_page'] != page or len(matches) != 1 or not matches[0]['selected']:
            raise ValueError('Native identify selection not acknowledged')
        for selection in state.get('advised_selections', []):
            if selection['ref'] == chr(selector):
                selection['confirmed'] = True
        from . import jf_config
        if jf_config.ITEM_ID_PERSISTENT_PLANS is True:
            advised = next((s for s in state.get('advised_selections', [])
                            if s['ref'] == chr(selector)), None)
            before = next((bytes(v).split(b'\0')[0].decode('latin1')
                           for k,v in zip(agent._observation['inv_letters'],
                                          agent._observation['inv_strs'])
                           if int(k) == selector), None)
            state.setdefault('planning_selections', []).append(dict(
                ref=chr(selector), before_text=before, confirmed=True,
                snapshot_id=advised['snapshot_id'] if advised else None,
                source='native_menu_advisor' if advised else 'prepared_or_fallback_native_selection'))
        state['pending'] = None
        state['visited'].clear()
        state['advice_done'] = False
        state.pop('advice_pages', None)
        state.pop('fallback_pages', None)
        state.pop('fallback_complete', None)
        state['picks'] += 1
        if target:
            agent._haiku_identify_target = None
        agent.log('NATIVE identify confirm selected public row')
        return 13
    if state['picks'] >= 8:
        return 27
    from .native_identify_advice import collect_and_choose
    advice_key = collect_and_choose(agent, request, state)
    if advice_key is not None:
        return advice_key
    page = request['menu_page']
    preference = getattr(agent, '_haiku_identify_target', None)
    if preference:
        if page in state['visited']:
            agent.log('NATIVE identify target absent; cancel')
            return 27
        state['visited'].add(page)
        eligible_rows = rows
    else:
        eligible_rows, navigation = _fallback_rows(agent, request, state)
        if navigation is not None:
            return navigation
    rank = {nh.RING_CLASS: 0, nh.WAND_CLASS: 1, nh.AMULET_CLASS: 2,
            nh.POTION_CLASS: 3, nh.SCROLL_CLASS: 4}
    candidates = []
    for item in agent.inventory.items:
        letter = agent.inventory.items.get_letter(item)
        matches = [r for r in eligible_rows if r['selector'] == ord(letter)]
        if len(matches) != 1:
            continue
        if preference:
            from .haiku_items import HaikuItems
            if letter != preference[0]:
                continue
            if HaikuItems._reference_text(item) != preference[1]:
                agent.log('NATIVE identify public target changed; cancel')
                return 27
        candidates.append(((rank.get(item.category, 5), -len(item.objs or ())), ord(letter)))
    if not candidates and not preference:
        agent.log('NATIVE identify fallback has no eligible public target; cancel')
        return 27
    if not candidates:
        # wintty.c:2092-2100: > advances but never commits at the last page.
        # A repeated page therefore detects the end without screen parsing.
        return ord('>')
    selector = min(candidates)[1]
    if not preference:
        target_page = next(p for p, rs in state['fallback_pages'].items()
                           if any(r['selector'] == selector for r in rs))
        if page != target_page:
            return ord('^') if page > target_page else ord('>')
        observed = next(r for r in eligible_rows if r['selector'] == selector)
        current = next((r for r in rows if r['selector'] == selector), None)
        if current is None or current['text'] != observed['text']:
            raise ValueError('Native identify fallback target changed during traversal')
    row = next(r for r in rows if r['selector'] == selector)
    if row['selected']:
        raise ValueError('Native identify unexpectedly preselected row')
    state['pending'] = (selector, page, bool(preference))
    agent.log(f'NATIVE identify select {chr(selector)!r}')
    return selector
