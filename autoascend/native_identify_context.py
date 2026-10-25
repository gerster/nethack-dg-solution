"""Share existing public planning observations with an already-open ID menu.

No commands, candidates, hidden state, or change to target-selection authority.
"""
from copy import deepcopy
from . import jf_config


def enrich(packet, advisor, all_facts, request, pages):
    if not (jf_config.ITEM_ID_PERSISTENT_PLANS is True
            and jf_config.ITEM_ID_PREPARATION is True):
        return False
    environment = packet['environment']
    environment['inventory_execution'] = advisor.handoff.context()
    environment['inventory_strategy_context'] = deepcopy(advisor.executor._strategic_context())
    public_inventory = environment.get('public_inventory')
    if not isinstance(public_inventory, list):
        raise ValueError('Native identify public inventory unavailable')
    cached = {fact['ref']: fact for fact in all_facts}
    native = {row['ref']: row for row in
              (environment.get('native_inventory') or {}).get('items', [])}
    current = []
    for row in public_inventory:
        ref, text = row['ref'], row['text']
        fact = cached.get(ref)
        if fact is not None and fact['text'] == text:
            current.append(fact)
        else:
            # The identify read can consume its scroll or change item displays
            # before normal parsed inventory refresh. Never rebind old facts.
            observed = dict(ref=ref, text=text,
                            cached_fact_binding='unavailable_or_changed_display')
            if ref in native and native[ref]['display'] == text:
                observed['native_public_fields'] = deepcopy(native[ref])
            current.append(observed)
    environment['inventory_planning'] = advisor.planning_memory.context(current)
    environment['recent_bot_item_receipts'] = deepcopy(
        list(getattr(advisor.agent, '_bot_item_receipts', ()))[-4:])
    environment['strategy_context_limits'] = (
        'Existing player-public cached preparation observations and prior model intent. '
        'They do not authorize item use or establish a future action is available. '
        'Strategy summaries use cached parsed items. Watched references use the current '
        'public inventory; stale parsed fields are not rebound after display changes. Fresh menu rows, '
        'public_inventory, native_inventory and confirmed observation events take precedence '
        'if identification changes knowledge before the normal inventory refresh. '
        'Reassess current observations. Prior objectives can be stale; '
        'missing references and omitted properties remain unknown. The identify effect '
        'is already active; only an offered current target can be selected.')
    from .item_id_knowledge_version import improved
    if improved():
        from .item_id_mechanics import enrich as enrich_mechanics
        packet['decision_context'] = {'source': 'supplied_player_public_fields_only',
            'actions': {key: {'choice_key': key, 'action': action['action']}
                        for key, action in packet['legal_actions'].items()}}
        enrich_mechanics(packet)
    # Bind all added observations, not only the native inventory/menu rows.
    from .item_id_advisor import digest
    packet['snapshot_id'] = digest(dict(request=request, pages=pages,
        packet={key: value for key, value in packet.items() if key != 'snapshot_id'}))
    return True
