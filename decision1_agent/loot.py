"""Concrete public floor observations and bounded physical acquisition skills.

This module does not rank items or choose a preparation policy. Cached piles
remain observations even when a pickup is unsupported. Inspection, approach and
pickup are separate operations; arrival is never reported as acquisition.

NetHack3.6.7 pickup.c:258-275,1510-1525: some corpses, artifacts and
scare-monster scrolls have effects beyond ordinary lifting. Only the native
lichen/lizard reserve species use this executor. artilist.h:210 is the
artifact helmet.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import re

from autoascend.command_protocol import at_command_boundary
from autoascend.exceptions import RouteUnavailable
from autoascend.floor_access import floor_access_blocker
from autoascend.item.references import ItemReference
from autoascend.item.item import Item
from nle import nethack as nh
import numpy as np
from .artifact_names import ARTIFACT_NAMES

_ARTIFACT_NAME = re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(n.removeprefix('The ')) for n in ARTIFACT_NAMES) + r')(?!\w)', re.I)


def scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), default=scalar).encode()).hexdigest()


def here(agent):
    return list(map(int, (*agent.current_level().key(), agent.blstats.y, agent.blstats.x)))


def boundary(agent):
    return dict(step=int(agent.step_count), turn=int(agent.blstats.time), here=here(agent))


def item_facts(item):
    return dict(text=item.text, count=int(item.count), category=int(item.category),
                status=int(item.status), modifier=None if item.modifier is None else int(item.modifier),
                ownership=int(item.shop_status), price=int(item.price or 0),
                possible_types=sorted(o.name for o in item.objs),
                unit_weight_upper_bound=int(item.unit_weight()),
                equipped=bool(item.equipped))


def public_binding(agent):
    """Opaque binding only, derived from public observations, not native memory."""
    h = hashlib.sha256(json.dumps(boundary(agent), sort_keys=True).encode())
    for key, value in sorted(agent.last_observation.items()):
        if not key.startswith('public_native_'):
            meta = json.dumps([key, str(value.dtype), list(value.shape)]).encode()
            h.update(len(meta).to_bytes(4, 'little') + meta + value.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Operation:
    id: str
    kind: str
    location: tuple
    item_index: int | None
    target: ItemReference | None
    count: int
    binding: str

    def public(self):
        return asdict(self)


class LootAdapter:
    def __init__(self, agent, journal):
        self.agent, self.journal = agent, journal
        self.inspected = None
        self.no_input = set()

    def ready(self):
        return not getattr(self.agent, '_haiku_item_transaction', False) and self.physical_ready()

    def command_ready(self):
        a = self.agent
        return (not a.in_atom_operation and a.last_observation is not None
                and not any(a.last_observation['misc']) and at_command_boundary(a))

    def oriented(self):
        a = self.agent
        benign = nh.BL_MASK_LEV | nh.BL_MASK_FLY
        return (not a.character.prop.blind and not a.character.prop.hallu
                and not a.character.prop.polymorph and not (int(a.blstats.prop_mask) & ~benign))

    def physical_ready(self):
        a = self.agent
        return (self.command_ready() and self.oriented() and a.inventory.items._inventory_valid
                and a.blstats.hunger_state < 3
                and not self.near_threat())

    def near_threat(self):
        a = self.agent
        return any(max(abs(m[1]-a.blstats.y), abs(m[2]-a.blstats.x)) <= 6
                   and m[3].mname != 'floating eye' for m in a.get_visible_monsters())

    def _inspection_key(self):
        return tuple(here(self.agent)), public_binding(self.agent)

    def _pickup_block(self, item, location, floor_block):
        a = self.agent
        level = a.current_level()
        y, x = location[-2:]
        if item.shop_status != Item.NOT_SHOP or level.shop[y, x] or level.shop_interior[y, x]:
            return 'shop acquisition needs the purchase executor'
        if item.naming or ' named ' in (item.text or '') or _ARTIFACT_NAME.search(item.text or ''):
            return 'named object needs artifact-aware executor'
        # Initial ordinary pickup coverage is explicit, not a claim that other
        # observed classes have no value. Never hide unsupported loot.
        names = {o.name for o in item.objs}
        ordinary = item.category in (nh.POTION_CLASS, nh.WAND_CLASS, nh.RING_CLASS, nh.WEAPON_CLASS)
        ordinary |= item.category == nh.TOOL_CLASS and not item.is_possible_container()
        ordinary |= bool(item.is_armor() and 'helm of brilliance' not in names)
        ordinary |= bool(item.is_food() and not item.is_corpse() and not any(n.startswith('glob of ') for n in names))
        ordinary |= bool(item.is_corpse() and item.is_unambiguous()
                         and item.monster_id in a.RESERVE_CORPSE_IDS)
        ordinary |= item.category == nh.SCROLL_CLASS and item.is_unambiguous() and 'scare monster' not in names
        if not ordinary:
            return 'specialized pickup not implemented for this observed class'
        if floor_block:
            return floor_block
        if a.inventory.unreachable_items_until.get(tuple(location), -1) > a.blstats.time:
            return 'native floor-reach failure still active'
        if a.inventory.items.free_slots() <= 0:
            return 'no free inventory slot (conservative even if a merge may fit)'
        if a.inventory.items.total_weight + item.unit_weight() > a.character.carrying_capacity:
            return 'one-unit public weight upper bound exceeds unburdened capacity'
        return None

    def observe(self):
        """All cached floor piles on this floor; no commands and no utility sort."""
        a = self.agent
        level = a.current_level()
        distance = a.walking_bfs()
        binding = public_binding(a)
        operations, piles = {}, []
        inspected = self.inspected == self._inspection_key()
        coords = set(zip(*((level.item_count > 0).nonzero())))
        if a.inventory.items_below_me:
            coords.add((int(a.blstats.y), int(a.blstats.x)))
        ready = self.ready()
        floor_block = floor_access_blocker(a)
        for y, x in sorted(coords):
            y, x = int(y), int(x)
            location = tuple(map(int, (*level.key(), y, x)))
            underfoot = location == tuple(here(a))
            items = (a.inventory.items_below_me if underfoot and a.inventory.items_below_me is not None
                     else level.items[y, x]) or []
            pile = dict(location=list(location), observed_count=int(level.item_count[y, x]),
                        distance=None if distance[y, x] < 0 else int(distance[y, x]),
                        evidence='inspected_underfoot' if underfoot and inspected else 'public_cache_needs_arrival_inspection',
                        items=[], operations=[])
            for index, item in enumerate(items):
                ref = ItemReference.capture(str(index), item)
                blocked = self._pickup_block(item, location, floor_block)
                pile['items'].append(dict(index=index, **item_facts(item), pickup_unavailable=blocked,
                                          binding=asdict(ref)))
                if item.is_armor():
                    from autoascend.item_id_armor_context import transition
                    incumbent = next((i for i in a.inventory.items if i.is_armor() and i.equipped
                                      and i.objs[0].sub == item.objs[0].sub), None)
                    pile['items'][-1]['equip_effect_if_acquired'] = transition(a, item, incumbent)
                if ready and underfoot and inspected and blocked is None:
                    oid = f'pickup:{y}:{x}:{index}'
                    operations[oid] = Operation(oid, 'pickup_one', location, index, ref, 1, binding)
                    pile['operations'].append(oid)
            if ready and not floor_block and distance[y, x] >= 0:
                kind = 'inspect' if underfoot else 'approach'
                if not (underfoot and inspected):
                    oid = f'{kind}:{y}:{x}'
                    operations[oid] = Operation(oid, kind, location, None, None, 0, binding)
                    pile['operations'].append(oid)
            piles.append(pile)
        operations = {k:v for k,v in operations.items() if (binding, k) not in self.no_input}
        for pile in piles:
            pile['operations'] = [o for o in pile['operations'] if o in operations]
        return dict(binding=binding, piles=piles,
                    limits='Cached items can disappear. Unknown piles have no invented identity. '
                           'One-unit pickup is not equip/use; unsupported items remain visible.'), operations

    def execute(self, operation):
        """Revalidate exact selection before native input and journal even errors."""
        a = self.agent
        _, current = self.observe()
        if current.get(operation.id) != operation:
            self.journal(dict(event='loot_rejected_stale', operation=operation.public(), boundary=boundary(a)))
            return dict(status='stale', native_inputs=0, acquired=False)
        before = boundary(a)
        acquired_before = (sum(i.count for i in a.inventory.items if operation.target.same_stack_kind(i))
                           if operation.target else None)
        prior_addresses = ({a.inventory.items.get_letter(i) for i in a.inventory.items
                            if operation.target.same_stack_kind(i)} if operation.target else set())
        receipt = dict(event='loot_returned', operation=operation.public(), before=before,
                       acquired=False, status='interrupted')
        old = getattr(a, '_haiku_item_transaction', False)
        a._haiku_item_transaction = True
        try:
            if operation.kind == 'approach':
                a.go_to(*operation.location[-2:], max_steps=1, replan_on_blocker=True)
            elif operation.kind == 'inspect':
                a.inventory.get_items_below_me()
                if a.step_count > before['step'] and tuple(here(a)) == operation.location:
                    self.inspected = self._inspection_key()
            elif operation.kind == 'pickup_one':
                item = a.inventory.items_below_me[operation.item_index]
                a.inventory.pickup([item], [1])
                a.inventory.items.update(force=True)
                after_count = sum(i.count for i in a.inventory.items if operation.target.same_stack_kind(i))
                receipt.update(carried_count_before=int(acquired_before), carried_count_after=int(after_count),
                               acquired=after_count == acquired_before + 1,
                               new_public_stacks=[asdict(ItemReference.capture(a.inventory.items.get_letter(i), i))
                                   for i in a.inventory.items if operation.target.same_stack_kind(i)
                                   and a.inventory.items.get_letter(i) not in prior_addresses])
            else:
                raise ValueError('unknown loot operation')
            receipt['status'] = 'returned'
        except RouteUnavailable:
            receipt['status'] = 'blocked'
        except BaseException as error:
            receipt['error_type'] = type(error).__name__
            raise
        finally:
            a._haiku_item_transaction = old
            receipt['after'] = boundary(a)
            receipt['native_inputs'] = receipt['after']['step'] - before['step']
            if receipt['native_inputs'] == 0:
                self.no_input.add((operation.binding, operation.id))
            self.journal(receipt)
        return receipt
