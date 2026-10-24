"""Bounded advice at actual identify menus; no independent game executor."""
from copy import deepcopy
from nle import nethack as nh
from . import jf_config
from .item.consultation import facts


def collect_and_choose(agent, request, state):
    """Return a traversal key or None; installs a freshly bound target contract."""
    if (not jf_config.ITEM_ID_NATIVE_MENU or not jf_config.GEMINI_ITEM_ID
            or getattr(agent, '_haiku_identify_target', None)
            or state.get('advice_done')):
        return None
    # Observe each displayed page. '>' is non-committing at the final page
    # (wintty.c:2092-2100); a repeated page terminates collection.
    pages = state.setdefault('advice_pages', {})
    page = request['menu_page']
    if page not in pages:
        if len(pages) >= 8:
            state['advice_done'] = True
            return None
        pages[page] = request['menu_rows']
        return ord('>')
    state['advice_done'] = True  # Refusals never cause an API retry on this slot.
    rows = [r for rs in pages.values() for r in rs if r['selector']]
    selectors = [r['selector'] for r in rows]
    if len(selectors) != len(set(selectors)):
        return None
    letters = {chr(k) for k in selectors}
    # Existing parsed facts and native rows are both public. Never parse memory.
    items = [f for f in facts(agent) if f['ref'] in letters]
    classes = {nh.POTION_CLASS:'potion',nh.WAND_CLASS:'wand',nh.RING_CLASS:'ring',
               nh.AMULET_CLASS:'amulet',nh.SCROLL_CLASS:'scroll',nh.ARMOR_CLASS:'armor',
               nh.WEAPON_CLASS:'weapon',nh.TOOL_CLASS:'tool'}
    by_ref = {agent.inventory.items.get_letter(i):i for i in agent.inventory.items}
    for f in items:
        f['class'] = classes.get(by_ref[f['ref']].category,'other')
    if not items:
        return None
    from .item_id_advisor import ItemIDAdvisor, digest
    advisor = agent.global_logic.__dict__.get('_item_id_advisor')
    if advisor is None:
        advisor = agent.global_logic._item_id_advisor = ItemIDAdvisor(agent)
    all_facts = facts(agent)
    public_inventory = [{'ref':chr(int(k)),
                         'text':bytes(v).split(b'\0')[0].decode('latin1')}
                        for k,v in zip(agent._observation['inv_letters'],
                                       agent._observation['inv_strs']) if k]
    packet = dict(scope='item_identification_only_v1',decision_boundary='native_identify_menu',
        snapshot_id=digest({'request':request,'pages':pages,'items':items}),items=items,
        environment={'level':list(map(int,agent.current_level().key())),
                     'public_menu_pages':list(pages.values()),
                     'public_inventory':public_inventory,
                     'identify_effect_already_active':True},
        needs={'known_healing_potion_carried':any(f['known_type']in ('healing','extra healing','full healing')for f in all_facts),
               'known_escape_scroll_or_wand_carried':any(f['known_type']in ('teleportation','digging')and not f['known_empty']for f in all_facts)},
        safety={'hp':int(agent.blstats.hitpoints),'hpmax':int(agent.blstats.max_hitpoints),
                'hunger':int(agent.blstats.hunger_state),'calm':True,'normal_input':False},
        legal_actions={'continue':{'action':'continue'},**{f'id{n}':{'action':'select_identify_target','letter':f['ref']}for n,f in enumerate(items)}},
        capability_limits=['Choose an actual eligible identify target only; no new scroll read, item use, movement or combat.'])
    from .native_inventory_context import context as native_inventory_context
    try:
        native_inventory = native_inventory_context(agent)
    except ValueError as error:
        agent.log('ITEM_ID refused native inventory: '+str(error))
        return None
    if native_inventory is not None:
        packet['environment']['native_inventory'] = native_inventory
        packet['snapshot_id'] = digest({'request':request,'pages':pages,'items':items,
                                        'native_inventory':native_inventory})
    from .item_id_decision_context import enrich
    enrich(packet)
    from .native_identify_context import enrich as planning_context
    try:
        planning_context(packet, advisor, all_facts, request, pages)
    except (ValueError, TypeError) as error:
        agent.log('ITEM_ID refused native strategy context: '+type(error).__name__)
        return None
    result = advisor.consult_native_menu(packet, request)
    if result:
        # Retain every accepted menu decision through final command input,
        # including continue and a selection later canceled before confirmation.
        decision=result['decision']
        state.setdefault('advisor_decisions',[]).append(dict(
            snapshot_id=packet['snapshot_id'],action=packet['legal_actions'][decision['choice']],
            before=dict(inventory=deepcopy(public_inventory),state=dict(time=int(agent.blstats.time),
                hp=int(agent.blstats.hitpoints),hpmax=int(agent.blstats.max_hitpoints))),
            reported=False))
    if not result or result['decision']['choice']=='continue':
        state['visited'].clear()
        return ord('^') if page else None
    plan = packet['legal_actions'][result['decision']['choice']]
    target = by_ref.get(plan['letter'])
    if target is None or agent.env.native_request()!=request:
        return None
    from .haiku_items import HaikuItems
    agent._haiku_identify_target = (plan['letter'],HaikuItems._reference_text(target))
    state.setdefault('advised_selections', []).append(
        {'ref':plan['letter'],'before_text':target.text,'snapshot_id':packet['snapshot_id'],
         'confirmed':False})
    state['visited'].clear()
    agent.log(f"ITEM_ID native_menu_target {plan['letter']!r}")
    return ord('^') if page else None
