"""Player-public identify menu consumer; invent.c:2292-2312, PICK_ANY.

Every byte is rebound by ArenaEnvAdapter; no object IDs or native memory.
"""
import re
from nle import nethack as nh

TITLE = re.compile(r'What would you like to identify (first|next)\?')


def next_key(agent, request):
    state = getattr(agent, '_native_identify', None)
    if request['kind'] == 'command':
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
        state['pending'] = None
        state['visited'].clear()
        state['picks'] += 1
        if target:
            agent._haiku_identify_target = None
        agent.log('NATIVE identify confirm selected public row')
        return 13
    if state['picks'] >= 8:
        return 27
    page = request['menu_page']
    if page in state['visited']:
        agent.log('NATIVE identify target absent; cancel')
        return 27
    state['visited'].add(page)
    rank = {nh.RING_CLASS: 0, nh.WAND_CLASS: 1, nh.AMULET_CLASS: 2,
            nh.POTION_CLASS: 3, nh.SCROLL_CLASS: 4}
    preference = getattr(agent, '_haiku_identify_target', None)
    candidates = []
    for item in agent.inventory.items:
        letter = agent.inventory.items.get_letter(item)
        matches = [r for r in rows if r['selector'] == ord(letter)]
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
    if not candidates:
        # wintty.c:2092-2100: > advances but never commits at the last page.
        # A repeated page therefore detects the end without screen parsing.
        return ord('>')
    selector = min(candidates)[1]
    row = next(r for r in rows if r['selector'] == selector)
    if row['selected']:
        raise ValueError('Native identify unexpectedly preselected row')
    state['pending'] = (selector, page, bool(preference))
    agent.log(f'NATIVE identify select {chr(selector)!r}')
    return selector
