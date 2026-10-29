"""Bounded calm horn restoration; 3.6.7 apply.c:1910-2085.

Displayed historical highs are not hidden ABASE/AMAX or proof of restorability.
"""
from copy import deepcopy
from nle import nethack as nh
from nle.nethack import actions as A
from . import jf_config
from .item import Item
from .item.consultation import public_buc
from .item.references import ItemReference
from .item_id_hero_context import context as hero_context

ATTRIBUTES = ('strength_3_to_125', 'dexterity', 'constitution', 'intelligence', 'wisdom', 'charisma')


def attributes(a):
    return {k: v for k, v in hero_context(a).items() if k in ATTRIBUTES}


def state_key(a):
    return tuple(sorted(attributes(a).items()))


def context(a):
    current = attributes(a)
    highs = getattr(a, '_item_normal_attribute_highs', {})
    below = {k: {'current': v, 'highest_observed': highs[k]}
             for k, v in current.items() if k in highs and v < highs[k]}
    return dict(current_below_observed=below,
                attempts_at_current_attributes=getattr(a, '_horn_restoration_attempts', {}).get(state_key(a), 0),
                limits='Normal-form displayed historical highs only, not hidden base/max or guaranteed deficits. '
                       'Equipment changes, exercise, hunger and other effects can change displayed attributes. '
                       'No change can mean random failure or no restorable deficit. At most three applications '
                       'at one unchanged displayed-attribute state; no-op never earns immediate reconsideration.')


def attempt_history(a):
    """Literal public executed outcomes only; never changes the scheduling signature."""
    return deepcopy(getattr(a, '_item_horn_attempt_history', []))


def _restoration_ready(a, e):
    """Shared admission before resolving the horn's individual BUC.

    apply.c:1987-2008: observed highs support a possible restoration, never
    hidden ABASE/AMAX knowledge. Information may resolve BUC, not these guards.
    """
    if not (jf_config.ITEM_ID_PREPARATION is True and jf_config.ITEM_ID_NATIVE_INVENTORY is True
            and jf_config.ITEM_ID_PROVIDER == 'deepseek' and getattr(a.env, 'native_interface_enabled', False)):
        return False
    if (a.in_atom_operation or not e._calm() or any(a.last_observation['misc'])
            or a.character.prop.polymorph or int(a.blstats.hunger_state) >= 2
            or int(a.last_observation['blstats'][nh.NLE_BL_CONDITION]) != 0):
        return False
    request = a.env.native_request()
    if not request or request['kind'] != 'command':return False
    state = context(a)
    if not state['current_below_observed'] or state['attempts_at_current_attributes'] >= 3:return False
    if any(i.equipped and i.is_unambiguous() and i.object.name == 'sustain ability' for i in a.inventory.items):
        return False  # apply.c:1994-1999: horn cannot override Fixed_abil.
    return True


def _owned_horns(a):
    for item in a.inventory.items:
        ref = a.inventory.items.get_letter(item)
        if (ref and len(ref) == 1 and item.shop_status == Item.NOT_SHOP
                and item.is_unambiguous() and item.object.name == 'unicorn horn'):
            yield ref, item


def known_noncursed_owned_horns(a):
    """Shared cure-tool admission; parsed default status is not public BUC.

    apply.c:1919-1957 makes cursed use harmful; BotHack player.clj:285
    likewise requires noncursed knowledge. No hidden engine flags are read.
    """
    for ref, item in _owned_horns(a):
        if public_buc(a, ref, item) in ('uncursed', 'blessed'):
            yield ref, item


def identification_targets(a, e):
    """Public BUC is the remaining blocker for an existing supported use.

    read.c:1482-1511/invent.c:2292-2312: actual identification learns BUC.
    No application is authorized until a fresh noncursed result and admission.
    """
    if not _restoration_ready(a, e):
        return set()
    return {ref for ref, item in _owned_horns(a) if public_buc(a, ref, item) is None}


def candidates(a, e):
    if not _restoration_ready(a, e):
        return []
    result = []
    for ref, item in known_noncursed_owned_horns(a):
        result.append(dict(action='apply_unicorn_horn', letter=ref))
    return result


def execute(a, e, plan):
    # Caller binds full public state, then this backend independently rechecks
    # current ref/type/public BUC/ownership, calmness and real command input.
    if plan not in candidates(a, e):return None
    lookup=lambda ref:next((i for i in a.inventory.items if a.inventory.items.get_letter(i)==ref),None)
    binding=ItemReference.capture(plan['letter'],lookup(plan['letter']))
    before = attributes(a);key = state_key(a);turn_before = int(a.blstats.time)
    attempts = a.__dict__.setdefault('_horn_restoration_attempts', {})
    # Bound history size without ever letting unrelated inventory-letter changes
    # bypass the three-attempt limit for this same attribute state.
    if key not in attempts and len(attempts) >= 64:attempts.pop(next(iter(attempts)))
    attempts[key] = attempts.get(key, 0) + 1
    def send(request,key):
        a.env.bind_native_input(request,key);a.step(key)
    with a.atom_operation():
        request=a.env.native_request()
        if not request or request['kind']!='command' or binding.resolve(lookup)is None:return None
        send(request,A.Command.APPLY)
        request=a.env.native_request()
        if (not request or request['kind']not in ('question','key')
                or not request['prompt'].startswith('What do you want to use or apply?')
                or binding.resolve(lookup)is None):
            if request and request['kind']in ('question','key','menu','line'):send(request,A.Command.ESC)
            return None
        send(request,ord(plan['letter']))
    message = a.message
    a.inventory.items.update(force=True)
    after = attributes(a)
    from .item_id_prerequisites import enabled as prerequisite_context_enabled
    if prerequisite_context_enabled():
        row = dict(observed_turn_before=turn_before, observed_turn_after=int(a.blstats.time),
                   public_attributes_before=deepcopy(before), public_attributes_after=deepcopy(after),
                   verified_attribute_change=before != after, timing_source='public_status_at_execution')
        a._item_horn_attempt_history = (getattr(a, '_item_horn_attempt_history', []) + [row])[-12:]
    return dict(action='apply_unicorn_horn', item_ref=plan['letter'], message=message,
                public_attributes_before=before, public_attributes_after=after,
                verified_attribute_change=before != after,
                verified_inventory_result=None,
                limits='Observed attribute change is not proof every deficit is restored; no hidden attributes read.')
