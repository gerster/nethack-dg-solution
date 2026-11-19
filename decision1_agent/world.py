"""Bind concrete public opportunities to native operations and completion evidence."""
from dataclasses import asdict
from itertools import zip_longest
from nle import nethack as nh
from autoascend import calm_food, calm_food_acquisition, calm_fountain
from autoascend.calm_policy import CalmPolicy
from autoascend.item import Item, flatten_items
from autoascend.glyph import Hunger
from autoascend.item.references import ItemReference
from autoascend.level import Level
from .equipment import EquipmentAdapter
from .loot import LootAdapter, boundary, digest, here, item_facts, public_binding
from .navigation import NavigationAdapter
from .purpose import Phase, Purpose


def item_reference(value):
    def freeze(v):
        return tuple(freeze(x) for x in v) if isinstance(v, (tuple, list)) else v
    return ItemReference(value['address'], value['text'], freeze(value['public_state']),
                         None if value.get('known_type') is None else freeze(value['known_type']))


class PurposeWorld:
    def __init__(self, agent, journal):
        self.agent, self.journal = agent, journal
        self.loot = LootAdapter(agent, journal)
        self.equipment = EquipmentAdapter(agent, self.loot, journal)
        self.navigation = NavigationAdapter(agent, self.loot, journal)
        self.expert_completed = set()
        self.acquisitions = {}
        self.equipped_evidence = {}
        if '_calm_policy' not in agent.global_logic.__dict__:
            agent.global_logic._calm_policy = CalmPolicy(agent.global_logic)

    def owned_food_count(self):
        return sum(int(i.count) for i in flatten_items(self.agent.inventory.items)
                   if i.is_food() and not i.is_corpse() and i.shop_status == Item.NOT_SHOP)

    def observe(self, book):
        a = self.agent
        floor, loot_ops = self.loot.observe()
        gear, gear_ops = self.equipment.observe()
        routes, route_ops = self.navigation.observe()
        food = []
        for spec in calm_food.options(a.global_logic, walk_only=True):
            if spec['kind'] == 'corpse':
                # A kill/age record is not proof that a corpse still exists.
                pile = a.current_level().items[spec['y'], spec['x']] or []
                if not any(i.is_corpse() and i.monster_id == spec['species'] for i in pile):
                    continue
            food.append(spec)
        b = a.blstats
        food_acquisition = [spec for spec in calm_food_acquisition.options(a.global_logic)
                            if spec['stage'] != 'collect'] if self.loot.ready() else []
        fountains = calm_fountain.options(a.global_logic) if self.loot.ready() else []
        owned_recovery = a.inventory.floor_recovery.public_pending()
        packet = dict(binding=public_binding(a), here=here(a), turn=int(b.time),
            last_public_message=a.message or '',
            hero=dict(hp=int(b.hitpoints), hpmax=int(b.max_hitpoints), xl=int(b.experience_level),
                      ac=int(b.armor_class), hunger=int(b.hunger_state), burden=int(b.carrying_capacity),
                      gold=int(b.gold), condition=int(b.prop_mask), alignment=int(b.alignment)),
            visible_threats=[dict(species=m[3].mname, position=[int(m[1]),int(m[2])], distance=int(m[0]))
                             for m in a.get_visible_monsters()],
            public_properties=dict(levitating=bool(int(b.prop_mask) & nh.BL_MASK_LEV),
                                   flying=bool(int(b.prop_mask) & nh.BL_MASK_FLY)),
            inventory=[dict(ref=a.inventory.items.get_letter(i), **item_facts(i)) for i in a.inventory.items],
            carried_nutrition_estimate=int(a.inventory.carried_nutrition()),
            last_observed_prayer_turn=None if a.last_prayer_turn is None else int(a.last_prayer_turn),
            public_prayer_failed=bool(a.prayer_failed),
            known_oracle_level=None if a.global_logic.oracle_level is None else list(map(int,a.global_logic.oracle_level)),
            branch_legend={str(k):v for k,v in Level.dungeon_names.items()},
            floor_loot=floor, equipment=gear, routes=routes, meals=food,
            food_acquisition=food_acquisition, fountain_preparation=fountains, owned_recovery=owned_recovery,
            recent_outcomes=book.public()['recent_outcomes'])
        purposes = {}
        active = book.public()
        seek = Purpose('seek:sokoban', 'seek_sokoban', dict(destination_branch='Sokoban'),
                       dict(observed_branch='Sokoban'))
        purposes[seek.id] = seek
        for pile in floor['piles']:
            if pile['operations']:
                pid = 'inspect:' + ':'.join(map(str, pile['location']))
                purposes[pid] = Purpose(pid, 'inspect', dict(location=pile['location']),
                                        dict(inspected_location=pile['location']))
            for row in pile['items']:
                if row['pickup_unavailable'] is not None:
                    continue
                ref = item_reference(row['binding'])
                is_armor = 'equip_effect_if_acquired' in row
                pid = ('prepare:' if is_armor else 'acquire:') + digest([pile['location'], row['binding']])[:20]
                target = dict(location=pile['location'], item=row['binding'], facts=row,
                              initial_carried_count=int(sum(i.count for i in a.inventory.items if ref.same_stack_kind(i))))
                kind = 'equip' if is_armor else 'acquire'
                completion = {('worn_item' if is_armor else 'carried_one_more'):row['binding']}
                purposes[pid] = Purpose(pid, kind, target, completion)
        for operation in gear_ops.values():
            active_value = active['purpose']
            if active_value is not None and active['phase'] != Phase.COMPLETED.value and active_value['kind'] == 'equip':
                active_target = active_value['target']
                bound = (self.acquisitions.get(active_value['id'], {}).get('new_public_stacks', [])
                         if 'location' in active_target else [active_target['item']])
                if len(bound) == 1 and operation.target == item_reference(bound[0]):
                    continue  # One purpose, not an alias that invites a fake revision.
            pid = 'equip:' + digest(asdict(operation.target))[:20]
            row = next(r for r in gear['armor'] if r.get('operation') == operation.id)
            purposes[pid] = Purpose(pid, 'equip', dict(item=asdict(operation.target), facts=row),
                                    dict(worn_item=asdict(operation.target)))
        if food and b.hunger_state >= Hunger.HUNGRY:
            purposes['relieve:hunger'] = Purpose('relieve:hunger', 'relieve_hunger',
                dict(public_hunger_below=Hunger.HUNGRY), dict(public_hunger_below=Hunger.HUNGRY))
        if food_acquisition:
            baseline = self.owned_food_count()
            purposes['acquire:food-reserve'] = Purpose('acquire:food-reserve', 'food_reserve',
                dict(initial_owned_food_count=baseline, effect='Concrete quote, purchase and tool-stash stages; no assumed food income.'),
                dict(owned_food_count_above=baseline))
        for spec in fountains:
            level = spec['destination'] if spec['kind'] == 'seek' else spec['level']
            square = spec.get('target')
            pid = 'prepare:fountain:' + digest([level,square])[:20]
            purposes[pid] = Purpose(pid, 'fountain', dict(level=level, square=square,
                effect='Staged approach then one freshly selected exact dip per review; global Excalibur availability UNKNOWN.'),
                dict(public_excalibur_in_inventory=True))
        for job in owned_recovery:
            pid = 'recover:owned:' + str(job['id'])
            purposes[pid] = Purpose(pid, 'recover_owned', dict(job=job),
                                    dict(owned_recovery_resolved=job['id']))
        # The existing advisor retains its preparation scope, scheduling,
        # public binding, expert route, accounting and executor. Consultation
        # never substitutes for a concrete floor acquisition operation.
        advisor = a.global_logic._shared_item_advisor()
        expert = advisor.prepare() if self.loot.ready() else None
        if expert is not None:
            pid = 'expert:' + expert['signature']
            packet['inventory_expert'] = dict(available=True, snapshot=expert['packet']['snapshot_id'],
                legal_actions=expert['packet']['legal_actions'],
                limits='Existing stronger inventory expert; response/execution is recorded, not guaranteed useful.')
            if pid not in self.expert_completed:
                purposes[pid] = Purpose(pid, 'expert', dict(signature=expert['signature']),
                                        dict(expert_response=expert['signature']))
        else:
            packet['inventory_expert'] = dict(available=False)
        if active['purpose'] is not None and active['phase'] != Phase.COMPLETED.value:
            value = active['purpose']
            purposes[value['id']] = Purpose(**value)
        state = dict(packet=packet, purposes=purposes, loot_ops=loot_ops, gear_ops=gear_ops,
                     route_ops=route_ops, meals=food, expert=expert,
                     food_acquisition=food_acquisition, fountains=fountains)
        return state

    def choices(self, state):
        choices = {}
        for purpose in state['purposes'].values():
            for oid, task in self.operations(purpose, state).items():
                # An approach/inspection is one physical operation for the
                # whole pile. Item-specific intent is bound when picking up.
                key = (task['kind'], oid)
                choices.setdefault(key, (purpose, task))
        return choices

    def decision_menu(self, choices, max_choices):
        if len(choices) <= max_choices:
            return choices
        # Provider capacity. Round-robin across operation kinds, starting with
        # nearby targets in each kind. Log the omitted count with the request.
        a = self.agent
        distances = a.bfs()
        groups = {}
        for key, (purpose, task) in choices.items():
            facts = task['facts']
            square = facts.get('location') or purpose.target.get('location')
            distance = int(distances[tuple(square[-2:])]) if square is not None else facts.get('distance')
            groups.setdefault(key[0], []).append((distance or 0, key))
        menu = {}
        for row in zip_longest(*(sorted(group) for group in groups.values())):
            for result in row:
                if result is not None:
                    _, key = result
                    menu[key] = choices[key]
                    if len(menu) == max_choices:
                        return menu
        return menu

    def operations(self, purpose, state):
        """Map exact legal operations to this purpose, never choose their value."""
        a = self.agent
        kind, target = purpose.kind, purpose.target
        def routes():
            out = {}
            pending = self.navigation.pending_stair
            branch = state['packet']['routes']['sokoban_plan']
            for oid,op in state['route_ops'].items():
                facts = op.public()
                if branch and branch['operation'] == oid:
                    facts['sokoban_plan'] = branch
                if pending is not None:
                    continuing = op.kind == 'stair' and list(op.target) == pending['target'] and op.direction == pending['direction']
                    facts['route_action'] = 'CONTINUE_SELECTED_STAIR' if continuing else 'EXPLICIT_REVISION_OR_PAUSE_OF_SELECTED_STAIR'
                out[oid] = dict(kind='route', facts=facts, value=op)
            return out
        if kind == 'seek_sokoban':
            return routes()
        if kind in ('equip', 'acquire'):
            ref = item_reference(target['item'])
            carried = [i for i in a.inventory.items if ref.same_stack_kind(i)]
            acquired_floor_target = 'location' not in target or purpose.id in self.acquisitions
            if kind == 'equip' and carried and acquired_floor_target:
                exact = (self.acquisitions[purpose.id].get('new_public_stacks', [])
                         if 'location' in target else [target['item']])
                if len(exact) != 1:
                    return {}  # No invented identity among indistinguishable stacks.
                selected = item_reference(exact[0])
                return {oid:dict(kind='gear', facts=op.public(), value=op)
                        for oid,op in state['gear_ops'].items()
                        if op.target == selected}
            if target.get('location', here(a))[:2] != here(a)[:2]:
                return {}
            return {oid:dict(kind='loot', facts=op.public(), value=op)
                    for oid,op in state['loot_ops'].items()
                    if list(op.location) == target.get('location') and op.target is not None
                    and op.target == ref}
        if kind == 'inspect':
            if target['location'][:2] != here(a)[:2]:
                return {}
            return {oid:dict(kind='loot', facts=op.public(), value=op)
                    for oid,op in state['loot_ops'].items()
                    if list(op.location) == target['location'] and op.kind in ('inspect', 'approach')}
        if kind == 'relieve_hunger':
            return {f'meal:{index}':dict(kind='meal', facts=spec, value=spec)
                    for index,spec in enumerate(state['meals'])}
        if kind == 'food_reserve':
            return {f'food-acquisition:{index}':dict(kind='food_acquisition', facts=spec, value=spec)
                    for index,spec in enumerate(state['food_acquisition'])}
        if kind == 'fountain':
            if target['level'] != here(a)[:2]:
                return {}
            return {f'fountain:{index}':dict(kind='fountain', facts=spec, value=spec)
                    for index,spec in enumerate(state['fountains']) if spec['kind'] != 'seek'
                    and (target['square'] is None or spec.get('target') == target['square'])}
        if kind == 'recover_owned':
            job = target['job']
            if job['level'] != here(a)[:2]:
                return {}
            skill = a.inventory.floor_recovery.strategy(job_id=job['id'])
            return ({f"recover-owned-pile:{job['id']}":dict(kind='recover_owned', facts=job, value=job['id'])}
                    if skill.check_condition() else {})
        if kind == 'expert' and state['expert'] is not None and state['expert']['signature'] == target['signature']:
            return {'consult_inventory_expert':dict(kind='expert', facts=state['packet']['inventory_expert'], value=state['expert'])}
        return {}

    def completion(self, purpose):
        a = self.agent
        if purpose.kind == 'seek_sokoban' and a.current_level().dungeon_number == Level.SOKOBAN:
            return dict(observed_level=list(map(int, a.current_level().key())))
        if purpose.kind in ('equip', 'acquire'):
            ref = item_reference(purpose.target['item'])
            if purpose.kind == 'equip':
                if purpose.id in self.equipped_evidence:
                    ref = item_reference(self.equipped_evidence[purpose.id])
                elif 'location' in purpose.target:
                    receipt = self.acquisitions.get(purpose.id)
                    if receipt is None or len(receipt.get('new_public_stacks', [])) != 1:
                        return None
                    ref = item_reference(receipt['new_public_stacks'][0])
                found = [dict(ref=a.inventory.items.get_letter(i), text=i.text) for i in a.inventory.items
                         if i.equipped and ref.matches_after_wear(i)]
                return dict(observed_worn=found) if found else None
            count = sum(i.count for i in a.inventory.items if ref.same_stack_kind(i))
            if purpose.id in self.acquisitions and count >= purpose.target['initial_carried_count'] + 1:
                return dict(carried_count=int(count), initial_carried_count=purpose.target['initial_carried_count'])
        if purpose.kind == 'inspect' and self.loot.inspected == self.loot._inspection_key() and here(a) == purpose.target['location']:
            return dict(inspected_location=here(a), items=[item_facts(i) for i in a.inventory.items_below_me])
        if purpose.kind == 'relieve_hunger' and a.blstats.hunger_state < Hunger.HUNGRY:
            return dict(observed_hunger=int(a.blstats.hunger_state), mechanism='See native emergency/meal receipts; not necessarily food.')
        if purpose.kind == 'food_reserve' and self.owned_food_count() > purpose.target['initial_owned_food_count']:
            return dict(observed_owned_food_count=self.owned_food_count(), nutrition_and_benefit='UNKNOWN')
        if purpose.kind == 'fountain' and any(i.is_weapon() and i.is_unambiguous()
                and i.object.name == 'long sword' and 'Excalibur' in (i.text or '') for i in a.inventory.items):
            return dict(public_excalibur=[i.text for i in a.inventory.items if 'Excalibur' in (i.text or '')])
        if purpose.kind == 'recover_owned':
            job = next((j for j in a.inventory.floor_recovery.jobs if j['id'] == purpose.target['job']['id']), None)
            if job is not None and not a.inventory.floor_recovery.pending(job):
                return dict(observed_native_recovery_phase=job['phase'], limits='Public obligation resolution, not private object identity.')
        if purpose.kind == 'expert' and purpose.id in self.expert_completed:
            return dict(expert_response_recorded=purpose.target['signature'], benefit='UNKNOWN')
        return None

    def execute(self, purpose, task):
        a = self.agent
        kind, value = task['kind'], task['value']
        if kind == 'loot':
            receipt = self.loot.execute(value)
            if receipt.get('acquired'):
                self.acquisitions[purpose.id] = receipt
            return receipt
        if kind == 'gear':
            receipt = self.equipment.execute(value)
            if receipt.get('equipped') and receipt.get('observed_worn_reference'):
                self.equipped_evidence[purpose.id] = receipt['observed_worn_reference']
            return receipt
        if kind == 'route':
            return self.navigation.execute(value)
        receipt = dict(event=kind+'_returned', before=boundary(a), status='interrupted')
        try:
            if kind == 'meal':
                if value not in calm_food.options(a.global_logic, walk_only=True):
                    receipt['status'] = 'stale'
                    return receipt
                calm_food.execute(a.global_logic, value, walk_only=True).run()
                receipt['observed_hunger'] = int(a.blstats.hunger_state)
            elif kind in ('food_acquisition', 'fountain'):
                provider = calm_food_acquisition if kind == 'food_acquisition' else calm_fountain
                if value not in provider.options(a.global_logic):
                    receipt['status'] = 'stale'
                    return receipt
                start, origin = a.step_count, tuple(a.current_level().key())
                stop = lambda: a.step_count-start >= 12 or tuple(a.current_level().key()) != origin or self.loot.near_threat()
                provider.execute(a.global_logic, value).until(a, stop).run()
                a.inventory.items.update(force=True)
            elif kind == 'recover_owned':
                a.inventory.floor_recovery.strategy(job_id=value).run()
            elif kind == 'expert':
                advisor = a.global_logic._shared_item_advisor()
                if advisor.prepare() != value:
                    receipt['status'] = 'stale'
                    return receipt
                response = advisor.consult_shared_expert(value)
                receipt['response_available'] = response is not None
                if response is not None:
                    self.expert_completed.add(purpose.id)
                    receipt['native_executions'] = advisor.execute(response)
            else:
                raise ValueError('unknown native task')
            receipt['status'] = 'returned'
        except BaseException as error:
            receipt['error_type'] = type(error).__name__
            raise
        finally:
            receipt['after'] = boundary(a)
            receipt['public_message'] = a.message or ''
            receipt['native_inputs'] = receipt['after']['step'] - receipt['before']['step']
            self.journal(receipt)
        return receipt
