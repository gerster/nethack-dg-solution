"""Public capability sources, rather than equivalence of property names.

NetHack3.6.7 include/youprop.h:139-142; include/display.h:29-40;
src/eat.c:2821-2830. No diagnostic engine state or new action authority.
"""
from . import objects as O
from nle import nethack as nh


def telepathy_transition(agent, candidate, freeing=()):
    """Compare known intrinsic/equipment capabilities for a known ESP item.

    Missing sources are unconfirmed, never proof of absence. This assessment
    does not decide legality, food affordability or which neck/head item wins.
    """
    if not candidate.is_unambiguous() or getattr(candidate.object, 'power', 0) != O.TELEPAT:
        return None
    inventory = agent.inventory.items
    sources = [i for i in inventory if i is not candidate
               and not any(i is removed for removed in freeing)
               and i.equipped and i.is_unambiguous()
               and getattr(i.object, 'power', 0) == O.TELEPAT]
    blind = 'blind_nonmindless_monster_sensing'
    sighted = 'sighted_nearby_nonmindless_monster_sensing'
    intrinsic = bool(getattr(agent.character, 'telepathic', False))
    before = ({blind} if intrinsic else set()) | ({blind, sighted} if sources else set())
    supplied = {blind, sighted}
    return dict(
        schema='public_telepathy_capability_transition_v1',
        candidate_ref=inventory.get_letter(candidate),
        confirmed_intrinsic_blind_telepathy=intrinsic,
        confirmed_equipment_sources=[dict(ref=inventory.get_letter(i), text=i.text) for i in sources],
        capabilities_from_confirmed_other_sources=sorted(before),
        candidate_supplies=sorted(supplied),
        capabilities_not_supplied_by_confirmed_other_sources=sorted(supplied - before),
        all_candidate_capabilities_already_confirmed=supplied <= before,
        candidate_already_equipped=bool(candidate.equipped),
        amulet_upkeep_nutrition_per_20_turns=1 if candidate.category == nh.AMULET_CLASS else None,
        limits='Intrinsic telepathy supports blind sensing; it does not supply sighted ESP. '
               'Sighted sensing is range-limited and excludes mindless monsters. '
               'Unconfirmed sources remain unknown; no claim of globally absent capabilities. '
               'Compare slot alternatives, nutrition and current need; this is not permission to equip.')


def enrich_packet(agent, packet):
    items = {agent.inventory.items.get_letter(i): i for i in agent.inventory.items}
    rows = packet.get('decision_context', {}).get('actions', {})
    for key, action in packet.get('legal_actions', {}).items():
        if action.get('action') not in ('put_on', 'wear') or key not in rows:
            continue
        item = items.get(action.get('letter'))
        if item is not None:
            transition = telepathy_transition(agent, item)
            if transition is not None:
                rows[key]['capability_transition'] = transition
