"""Concrete public floor observations and bounded physical acquisition skills.

This module does not rank pickups. Cached piles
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

from autoascend import jf_config, objects as O
from autoascend.command_protocol import at_command_boundary
from autoascend.combat.monster_utils import has_active_attack
from autoascend.exceptions import RouteUnavailable
from autoascend.floor_access import floor_access_blocker
from autoascend.item.hunger import STAPLES
from autoascend.item.references import ItemReference
from autoascend.item.item import Item
from autoascend.level import Level
from autoascend.strategy import Strategy
from nle import nethack as nh
import numpy as np
from .artifact_names import ARTIFACT_NAMES

_ARTIFACT_NAME = re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(n.removeprefix('The ')) for n in ARTIFACT_NAMES) + r')(?!\w)', re.I)
# objects.c:111-130, 155-181, 776-781. Limit full-pack attempts to ordinary stacks.
_STACKABLE = frozenset(('dagger', 'elven dagger', 'orcish dagger', 'silver dagger',
    'knife', 'dart', 'shuriken', 'food ration', 'cram ration', 'lembas wafer', 'pancake', 'K-ration', 'C-ration'))
_BODY_ARMOR_GLYPHS = [nh.GLYPH_OBJ_OFF + index for index, obj in enumerate(O.objects)
                      if isinstance(obj, O.Armor) and obj.sub == O.ARM_SUIT]
_RATION_GLYPHS = {nh.GLYPH_OBJ_OFF + index: obj for index, obj in enumerate(O.objects)
                  if obj is not None and obj.name in STAPLES and obj.nutrition >= 600}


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
        self.refused_merges = set()
        self.discarded_empty_wands = set()
        self.refused_wand_drop = None
        self.refused_projectile_pickups = set()

    def ready(self, *, allow_stationary_passive=False):
        return (not getattr(self.agent, '_haiku_item_transaction', False)
                and self.physical_ready(allow_stationary_passive=allow_stationary_passive))

    def command_ready(self):
        a = self.agent
        return (not a.in_atom_operation and a.last_observation is not None
                and not any(a.last_observation['misc']) and at_command_boundary(a))

    def oriented(self):
        a = self.agent
        benign = nh.BL_MASK_LEV | nh.BL_MASK_FLY
        return (not a.character.prop.blind and not a.character.prop.hallu
                and not a.character.prop.polymorph and not (int(a.blstats.prop_mask) & ~benign))

    def physical_ready(self, *, allow_stationary_passive=False):
        a = self.agent
        return (self.command_ready() and self.oriented() and a.inventory.items._inventory_valid
                and a.blstats.hunger_state < 3
                and not self.near_threat(allow_stationary_passive=allow_stationary_passive))

    def near_threat(self, *, allow_stationary_passive=False):
        a = self.agent
        return any(max(abs(y - a.blstats.y), abs(x - a.blstats.x)) <= 6
                   and mon.mname != 'floating eye'
                   and not (allow_stationary_passive and mon.mmove == 0 and not has_active_attack(mon))
                   for _, y, x, mon, _ in a.get_visible_monsters())

    def _inspection_key(self):
        a = self.agent
        items = a.inventory.items_below_me
        # Menu and terrain queries can change the input binding without
        # changing the inspected pile. Keep exact bindings on operations.
        evidence = None if items is None else tuple(
            (ItemReference.capture('', item), item.count, item.price) for item in items)
        return tuple(here(a)), int(a.blstats.time), evidence

    def acquire_underfoot(self, location, target):
        """Finish a nominated pickup using the current native command boundary."""
        a = self.agent
        if tuple(here(a)) != location or not self.ready():
            return None
        if not any(ItemReference.capture(str(index), item) == target
                   for index, item in enumerate(a.inventory.items_below_me or ())):
            return None

        y, x = location[-2:]
        _, operations = self.observe()
        inspect = operations.get(f'inspect:{y}:{x}')
        if inspect is not None:
            turn = int(a.blstats.time)
            # invent.c:3572-3584. A sighted LOOK refreshes this pile
            # without using a turn. Native preemptions still run between
            # inspection and pickup.
            receipt = self.execute(inspect)
            if (not receipt.get('inspected') or tuple(here(a)) != location
                    or a.blstats.time != turn or not self.ready()):
                return None
            _, operations = self.observe()

        pickup = operations.get(f'pickup:{y}:{x}:{target.address}')
        if pickup is None or pickup.target != target:
            return None
        return self.execute(pickup)

    @Strategy.wrap
    def first_spare_projectile(self, *, route_owner=None):
        a = self.agent
        inventory = a.inventory
        from autoascend.global_logic import Milestone

        route_probe = route_owner is not None and route_owner()
        ready = self.physical_ready() if route_probe else self.ready()
        if (a.current_level().dungeon_number == Level.SOKOBAN
                or a.global_logic.milestone > Milestone.SOLVE_SOKOBAN
                or not inventory.items_below_me or a.blstats.carrying_capacity or not ready
                or inventory.items.main_hand is None or inventory.get_ranged_combinations()):
            yield False

        location = tuple(here(a))
        floor_block = floor_access_blocker(a)
        # dothrow.c:1062-1069: a dagger or dart needs no launcher. Preserve
        # the ordinary combat reserve and do not treat a melee upgrade as spare.
        for index, item in enumerate(inventory.items_below_me or ()):
            if (not item.is_thrown_projectile() or item.status == Item.CURSED
                    or inventory.dropped_here(item) or self._pickup_block(item, location, floor_block)
                    or inventory.get_best_melee_weapon([*inventory.items, item]) is item):
                continue
            ref = ItemReference.capture(str(index), item)
            attempt = (location, ref, inventory.items.total_weight)
            if attempt in self.refused_projectile_pickups:
                continue
            y, x = location[-2:]
            _, operations = self.observe(route_probe=route_probe)
            operation = operations.get(f'pickup:{y}:{x}:{index}') or operations.get(f'inspect:{y}:{x}')
            if operation is not None:
                # Admission may interrupt a route. Bind the actual pickup
                # only after the route releases its transaction.
                yield True
                receipt = self.acquire_underfoot(location, ref)
                if receipt is not None and not receipt['acquired']:
                    self.refused_projectile_pickups.add(attempt)
                return
        yield False

    @Strategy.wrap
    def shed_empty_wand(self):
        """Recover the first burden tier using one already exhausted combat wand."""
        a = self.agent
        level = a.current_level()
        y, x = a.blstats.y, a.blstats.x
        if (a.blstats.carrying_capacity != 1 or not self.ready() or floor_access_blocker(a)
                or level.shop[y, x] or level.shop_interior[y, x]):
            yield False
            return
        # hack.c:3023-3113 sets the unburdened threshold. zap.c:2134-2142
        # grants an empty wand only a rare wrest, with no reliable normal use.
        excess = a.inventory.items.total_weight - a.character.carrying_capacity
        items = a.inventory.items
        location = tuple(here(a))
        eligible = []
        for item in items:
            if (item.category != nh.WAND_CLASS or not item.is_unambiguous()
                    or item.object.name not in ('cold', 'fire', 'magic missile', 'lightning', 'striking')
                    or item.equipped or item.shop_status != Item.NOT_SHOP or not a.inventory._droppable(item)
                    or not 0 < excess <= item.weight() or not a.inventory.is_known_empty(item)):
                continue
            ref = ItemReference.capture(items.get_letter(item), item)
            if (location, ref, excess) != self.refused_wand_drop and not any(
                    ref.same_stack_kind(floor_item) for floor_item in (a.inventory.items_below_me or ())):
                eligible.append((item, ref))
        if not eligible:
            yield False
            return
        yield True
        item, ref = min(eligible, key=lambda pair: (pair[0].weight(), pair[1].address))
        old = getattr(a, '_haiku_item_transaction', False)
        a._haiku_item_transaction = True
        try:
            a.inventory.drop(item, smart=False)
        finally:
            a._haiku_item_transaction = old
        dropped = not any(ref.matches(carried) for carried in items)
        if not dropped:
            self.refused_wand_drop = location, ref, excess
        elif location == tuple(here(a)):
            for floor_item in a.inventory.items_below_me or ():
                if ref.same_stack_kind(floor_item):
                    self.discarded_empty_wands.add((location, ItemReference.capture('', floor_item)))
        self.journal(dict(event='empty_combat_wand_drop', item=ref.text,
                          dropped=dropped, burden_after=int(a.blstats.carrying_capacity), boundary=boundary(a)))

    def _merge_key(self, item, location):
        # pickup.c:1419-1441 and invent.c:3635-3677. Equal public fields
        # justify one attempt; the engine still decides whether a stack merges.
        if not item.is_unambiguous() or not (item.object.name in _STACKABLE or item.is_fired_projectile()):
            return None
        target = ItemReference.capture('', item)
        items = self.agent.inventory.items
        compatible = tuple(ItemReference.capture(items.get_letter(i), i) for i in items
                           if i.is_unambiguous() and i.object == item.object and target.same_stack_kind(i))
        if compatible:
            return location, target, compatible
        return None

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
        if (location, ItemReference.capture('', item)) in self.discarded_empty_wands:
            return 'known-empty wand discarded here'
        if a.inventory.unreachable_items_until.get(tuple(location), -1) > a.blstats.time:
            return 'native floor-reach failure still active'
        if a.inventory.items.free_slots() <= 0:
            merge = self._merge_key(item, location)
            if merge is None:
                return 'no free inventory slot or compatible public stack'
            if merge in self.refused_merges:
                return 'native full-pack merge already refused for these stacks'
        if a.inventory.items.total_weight + item.unit_weight() > a.character.carrying_capacity:
            return 'one-unit public weight upper bound exceeds unburdened capacity'
        return None

    def _body_armor_appearances(self, distance):
        a = self.agent
        level = a.current_level()
        inventory = a.inventory.items
        if (not jf_config.DECISION1_BODY_ARMOR_APPROACH or inventory.suit is not None or inventory.free_slots() <= 0
                or level.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES)):
            return {}
        # NetHack 3.6.7 mapglyph.c:146–164 displays an object appearance.
        # The native underfoot inspection still supplies the actual item.
        glyphs = a.glyphs
        candidates = (np.isin(glyphs, _BODY_ARMOR_GLYPHS) & (distance > 0)
                      & (level.item_count == 0) & ~level.shop & ~level.shop_interior)
        appearances = {}
        for y, x in zip(*candidates.nonzero()):
            possible = O.possibilities_from_glyph(int(glyphs[y, x]))
            if (len(possible) == 1 and isinstance(possible[0], O.Armor) and possible[0].sub == O.ARM_SUIT
                    and inventory.total_weight + possible[0].wt <= a.character.carrying_capacity):
                appearances[int(y), int(x)] = possible[0].name
        return appearances

    def _ration_appearances(self, distance):
        a = self.agent
        level = a.current_level()
        inventory = a.inventory.items
        if (not jf_config.DECISION1_RATION_APPROACH or inventory.free_slots() <= 0
                or level.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES)):
            return {}
        # mapglyph.c:146–165 and objects.c:777–779. The map shows the top
        # object's appearance. Arrival and inspection confirm the floor pile.
        glyphs = a.glyphs
        nearby = (np.isin(glyphs, tuple(_RATION_GLYPHS)) & (distance > 0) & (distance <= 5)
                  & (level.item_count == 0) & ~level.shop & ~level.shop_interior)
        headroom = a.character.carrying_capacity - inventory.total_weight
        return {(int(y), int(x)): _RATION_GLYPHS[int(glyphs[y, x])].name
                for y, x in zip(*nearby.nonzero())
                if _RATION_GLYPHS[int(glyphs[y, x])].wt <= headroom}

    def observe(self, *, route_probe=False):
        """Public floor piles on this floor; no commands and no utility sort."""
        a = self.agent
        level = a.current_level()
        distance = a.walking_bfs()
        binding = public_binding(a)
        operations, piles = {}, []
        inspected = self.inspected == self._inspection_key()
        appearances = self._body_armor_appearances(distance)
        appearances.update(self._ration_appearances(distance))
        coords = set(zip(*((level.item_count > 0).nonzero())))
        coords.update(appearances)
        if a.inventory.items_below_me:
            coords.add((int(a.blstats.y), int(a.blstats.x)))
        # Stationary contact defenses (monst.c:1325-1331) leave floor work
        # available. The walking graph still excludes occupied tiles.
        readiness = self.physical_ready if route_probe else self.ready
        ready = readiness(allow_stationary_passive=True)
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
            appearance = appearances.get((y, x))
            if appearance is not None:
                pile.update(observed_count=None, appearance=appearance, evidence='map_appearance_needs_inspection')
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
                # invent.c:3572-3584 reports the pile on LOOK without taking
                # a turn while sighted. Record the parsed observation before
                # the atom's exit lets the solver or combat preempt us.
                with a.atom_operation():
                    a.inventory.get_items_below_me()
                    if (a.step_count > before['step'] and tuple(here(a)) == operation.location
                            and at_command_boundary(a)):
                        self.inspected = self._inspection_key()
                        receipt['inspected'] = True
            elif operation.kind == 'pickup_one':
                item = a.inventory.items_below_me[operation.item_index]
                merge = self._merge_key(item, operation.location) if a.inventory.items.free_slots() <= 0 else None
                a.inventory.pickup([item], [1])
                a.inventory.items.update(force=True)
                after_count = sum(i.count for i in a.inventory.items if operation.target.same_stack_kind(i))
                receipt.update(carried_count_before=int(acquired_before), carried_count_after=int(after_count),
                               acquired=after_count == acquired_before + 1,
                               new_public_stacks=[asdict(ItemReference.capture(a.inventory.items.get_letter(i), i))
                                   for i in a.inventory.items if operation.target.same_stack_kind(i)
                                   and a.inventory.items.get_letter(i) not in prior_addresses])
                if merge is not None and not receipt['acquired']:
                    self.refused_merges.add(merge)
                    receipt['status'] = 'blocked'
            else:
                raise ValueError('unknown loot operation')
            if receipt['status'] == 'interrupted':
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
