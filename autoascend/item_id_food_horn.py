"""Bounded public horn probing/food generation; no hidden identity or charges.

3.6.7 apply.c:3725-3736; music.c:702-704,843-845;
mkobj.c:2196-2263. Musical horns are cancelled, never played.
"""
from nle import nethack as nh
from nle.nethack import actions as A
from . import jf_config
from .item import Item
from .item.consultation import known_empty
from .item.references import ItemReference
from .native_inventory_context import context as native_context

HORN_TYPES = frozenset(('tooled horn', 'fire horn', 'frost horn', 'horn of plenty'))


def _gate(a, e):
    if not (jf_config.ITEM_ID_FOOD_HORN is True and jf_config.ITEM_ID_PREPARATION is True
            and jf_config.ITEM_ID_PROVIDER == 'deepseek' and jf_config.ITEM_ID_NATIVE_INVENTORY is True
            and getattr(a.env, 'native_interface_enabled', False)):
        return False
    if (a.in_atom_operation or not e._calm() or any(a.last_observation['misc'])
            or any(getattr(a.character.prop, k) for k in ('blind', 'hallu', 'confusion', 'stun', 'polymorph'))
            or int(a.blstats.hunger_state) >= 3 or a.hands_welded()):
        return False
    request = a.env.native_request()
    return bool(request and request['kind'] == 'command')


def appearance(item):
    return tuple(sorted(map(int, item.glyphs)))


def candidates(a, e):
    if not _gate(a, e):
        return []
    public = native_context(a)
    if public is None:
        return []
    rows = {r['ref']: r for r in public['items']}
    tested = getattr(a, '_food_horn_probed', set())
    exhausted = getattr(a, '_food_horn_exhausted', set())
    result = []
    for item in a.inventory.items:
        ref = a.inventory.items.get_letter(item)
        row = rows.get(ref)
        if (not row or row['display'] != item.text or item.category != nh.TOOL_CLASS
                or item.shop_status != Item.NOT_SHOP or row['buc'] not in ('uncursed', 'blessed')
                or len(item.glyphs) != 1 or not item.objs or known_empty(a, item)):
            continue
        names = {o.name for o in item.objs}
        key = appearance(item)
        if not names <= HORN_TYPES or 'horn of plenty' not in names or key in exhausted:
            continue
        if item.is_unambiguous():
            # One discretionary generation while hungry; the advisor still
            # decides allocation. Never auto-eat or bypass food legality.
            if int(a.blstats.hunger_state) >= 2:
                result.append(dict(action='use_food_horn', letter=ref))
        elif key not in tested:
            result.append(dict(action='probe_food_horn', letter=ref))
    return result


def context(a, e):
    return dict(available_actions=candidates(a, e),
                limits='Probe one owned noncursed ambiguous horn; cancel Improvise with q, never play or aim. A charged horn of plenty creates food or a nonmagical potion, not guaranteed edible food. Generated items use existing identification/meal legality. Nothing happens gives no type identity and suppresses retries for that appearance. Musical cancellation does not distinguish tooled/fire/frost. Tool charges remain unknown unless publicly displayed. Known hungry horn use is one action, never a loop; empty appearances conservatively remain suppressed even after replacement/recharge until a separately verified invalidation capability exists.')


def execute(a, e, plan):
    if set(plan) != {'action', 'letter'} or plan not in candidates(a, e):
        return None
    lookup = lambda ref: next((i for i in a.inventory.items if a.inventory.items.get_letter(i) == ref), None)
    item = lookup(plan['letter'])
    binding = ItemReference.capture(plan['letter'], item)
    key = appearance(item)
    before_stock = sum(int(i.count) for i in a.inventory.items if i.category in (nh.FOOD_CLASS, nh.POTION_CLASS))
    outcome = dict(action=plan['action'], letter=plan['letter'], stage='not_started', verified_inventory_result=False)
    def send(request, value):
        a.env.bind_native_input(request, value)
        a.step(value)
    with a.atom_operation():
        request = a.env.native_request()
        if request['kind'] != 'command' or binding.resolve(lookup) is None:
            return None
        send(request, A.Command.APPLY)
        request = a.env.native_request()
        if not (request and request['kind'] in ('question', 'key')
                and request['prompt'].startswith('What do you want to use or apply?')):
            outcome['stage'] = 'unexpected_apply_prompt'
        else:
            # Record before dispatch: preemption cannot enable a duplicate probe.
            a._food_horn_probed = set(getattr(a, '_food_horn_probed', set())) | {key}
            send(request, ord(plan['letter']))
            message = a.message or ''
            request = a.env.native_request()
            if request and request['kind'] in ('question', 'key') and request['prompt'] == 'Improvise?':
                send(request, ord('q'))
                outcome['stage'] = 'musical_cancelled'
            elif request and request['kind'] == 'command':
                outcome['message'] = message
                if 'Nothing happens.' in message:
                    a._food_horn_exhausted = set(getattr(a, '_food_horn_exhausted', set())) | {key}
                    outcome['stage'] = 'no_effect_retry_suppressed'
                elif 'spills out.' in message or 'spill out.' in message:
                    outcome['stage'] = 'resource_observed'
                else:
                    outcome['stage'] = 'unverified_public_effect'
            else:
                outcome['stage'] = 'unexpected_horn_prompt'
        request = a.env.native_request()
        if request and request['kind'] in ('question', 'key', 'menu', 'text'):
            send(request, A.Command.ESC)
    request = a.env.native_request()
    outcome['normal_input'] = bool(request and request['kind'] == 'command')
    if outcome['normal_input']:
        a.inventory.items.update(force=True)
        after_stock = sum(int(i.count) for i in a.inventory.items if i.category in (nh.FOOD_CLASS, nh.POTION_CLASS))
        outcome['verified_inventory_result'] = outcome['stage'] == 'resource_observed' and after_stock > before_stock
        outcome['public_resource_count_delta'] = after_stock - before_stock
        if outcome['verified_inventory_result']:
            a._food_horn_generation = getattr(a, '_food_horn_generation', 0) + 1
    return outcome
