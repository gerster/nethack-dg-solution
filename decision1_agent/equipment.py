"""Model-selected exact armor transitions, with native layer restoration.

No armor ranking or minimum AC/XP policy. Physical dependencies come from the
existing native wear executor and NetHack3.6.7 do_wear.c:1719-1724,2371-2384.
The model sees conditional public AC/MC/property effects and curse uncertainty.
"""
from dataclasses import asdict, dataclass

from autoascend import objects as O
from autoascend.item import Item
from autoascend.item.references import ItemReference
from autoascend.item_id_armor_context import transition
from autoascend.known_item_actions import references, reserve_restoration, restoration_context
from autoascend.power import LEV_BOOTS
from .loot import boundary, item_facts, public_binding


@dataclass(frozen=True)
class EquipOperation:
    id: str
    target: ItemReference
    remove: tuple
    binding: str
    possible_types: tuple = ()
    count: int = 1

    def public(self):
        return asdict(self)


class EquipmentAdapter:
    def __init__(self, agent, loot, journal):
        self.agent, self.loot, self.journal = agent, loot, journal
        self.no_input = set()
        self.restore_token = None
        self.restore_attempted = set()

    def _plan(self, item):
        a, inventory = self.agent, self.agent.inventory.items
        slot = item.objs[0].sub
        incumbent = next((i for i in inventory if i.is_armor() and i.equipped and i.objs[0].sub == slot), None)
        layers = []
        if slot in (O.ARM_SUIT, O.ARM_SHIRT) and inventory.cloak is not None:
            layers.append(inventory.cloak)
        if slot == O.ARM_SHIRT and inventory.suit is not None:
            layers.append(inventory.suit)
        if incumbent is not None:
            layers.append(incumbent)
        main = inventory.main_hand
        blocked = None
        if item.equipped:
            blocked = 'already equipped'
        elif LEV_BOOTS in item.objs:
            # mkobj.c:992-999 and do.c:954-1001. The purpose controller
            # has no bound removal action for a boot that prevents descent.
            blocked = 'possible levitation boots can block descent without reliable removal'
        elif any(i.status == Item.CURSED for i in layers):
            blocked = 'a required removal is publicly cursed'
        elif slot == O.ARM_SHIELD and main is not None and getattr(main.objs[0], 'bi', False):
            blocked = 'two-handed weapon blocks shield'
        elif slot == O.ARM_GLOVES and main is not None and (main.status == Item.CURSED or main.is_corpse()):
            blocked = 'welded weapon or corpse contact blocks this glove transition'
        elif slot in (O.ARM_SUIT, O.ARM_SHIRT) and main is not None and main.status == Item.CURSED and getattr(main.objs[0], 'bi', False):
            blocked = 'welded two-handed weapon blocks body armor'
        return incumbent, layers, blocked

    def observe(self):
        a = self.agent
        binding = public_binding(a)
        rows, operations = [], {}
        ready = self.loot.ready()
        for ref, item in references(a).items():
            if not item.is_armor():
                continue
            incumbent, layers, blocked = self._plan(item)
            if '.' in ref:
                blocked = 'container extraction is a separate operation, not implemented here'
            row = dict(ref=ref, **item_facts(item), transition=transition(a, item, incumbent, ref=ref),
                       remove_layers=[i.text for i in layers], unavailable=blocked)
            if ready and blocked is None:
                oid = 'equip:' + ref
                operation = EquipOperation(oid, ItemReference.capture(ref, item),
                    tuple(ItemReference.capture(a.inventory.items.get_letter(i), i) for i in layers), binding,
                    tuple(sorted(o.name for o in item.objs)), int(item.count))
                if (binding, oid) not in self.no_input:
                    operations[oid] = operation
                    row['operation'] = oid
            rows.append(row)
        return dict(binding=binding, armor=rows), operations

    def restoration_candidates(self):
        a = self.agent
        if not self.loot.physical_ready():
            return []
        restoration_context(a.global_logic)
        token = (tuple(boundary(a)['here']), int(a.blstats.prop_mask),
                 tuple((a.inventory.items.get_letter(i), i.text, int(i.count), bool(i.equipped)) for i in a.inventory.items))
        if token != self.restore_token:
            self.restore_token, self.restore_attempted = token, set()
        priority = {O.ARM_SHIRT:0, O.ARM_SUIT:1, O.ARM_CLOAK:2}
        out = []
        for bound,slot in sorted(getattr(a.global_logic, '_known_armor_restore', []), key=lambda job:priority.get(job[1],0)):
            item = bound.resolve(references(a).get)
            if item is None or item.equipped or bound in self.restore_attempted:
                continue
            _, layers, blocked = self._plan(item)
            if blocked is None and not layers:
                out.append(bound)
        return out

    def restore_pending(self):
        """Finish prior exact layer promises under this adapter's admission."""
        a = self.agent
        old = getattr(a, '_haiku_item_transaction', False)
        a._haiku_item_transaction = True
        restored = []
        try:
            for _ in range(7):  # Physical armor slots, not a utility/call cap.
                candidates = self.restoration_candidates()
                if not candidates:
                    break
                bound = candidates[0]
                self.restore_attempted.add(bound)
                item = bound.resolve(references(a).get)
                if item is None:
                    break
                a.inventory.wear(item, smart=False)
                a.inventory.items.update(force=True)
                if any(i.equipped and bound.matches_after_wear(i) for i in a.inventory.items):
                    restored.append(asdict(bound))
            context = restoration_context(a.global_logic)
            self.journal(dict(event='owned_layers_restoration_returned', restored=restored,
                              context=context, boundary=boundary(a)))
            return context
        finally:
            a._haiku_item_transaction = old

    def execute(self, operation):
        a = self.agent
        _, offered = self.observe()
        if offered.get(operation.id) != operation:
            self.journal(dict(event='equipment_rejected_stale', operation=operation.public(), boundary=boundary(a)))
            return dict(status='stale', native_inputs=0, equipped=False)
        before = boundary(a)
        receipt = dict(event='equipment_returned', operation=operation.public(), before=before,
                       ac_before=int(a.blstats.armor_class), status='interrupted', equipped=False)
        old = getattr(a, '_haiku_item_transaction', False)
        a._haiku_item_transaction = True
        try:
            for bound in operation.remove:
                item = bound.resolve(references(a).get)
                if item is None:
                    receipt['status'] = 'layer_changed'
                    return receipt
                reserve_restoration(a.global_logic, item)
                self.journal(dict(event='native_gear_layer_reserved', reference=asdict(bound), boundary=boundary(a)))
                if not a.inventory.takeoff(item):
                    a.inventory.items.update(force=True)
                    receipt['restoration'] = self.restore_pending()
                    receipt['status'] = 'removal_refused'
                    return receipt
                a.inventory.items.update(force=True)
                self.journal(dict(event='native_gear_layer_removed', reference=asdict(bound), boundary=boundary(a)))
            item = operation.target.resolve(references(a).get)
            if item is None:
                receipt['restoration'] = self.restore_pending()
                receipt['status'] = 'target_changed'
                return receipt
            accepted = a.inventory.wear(item, smart=False)
            a.inventory.items.update(force=True)
            current = references(a).get(operation.target.address)
            # An immediately accepted, exactly bound WEAR can reveal type,
            # enchantment or BUC. Preserve a new public reference rather than
            # pretending the old appearance remains unchanged (do_wear.c197-215).
            receipt['equipped'] = bool(accepted and current is not None and current.equipped
                and current.is_armor() and int(current.count) == operation.count
                and current.category == operation.target.public_state[0]
                and set(o.name for o in current.objs).issubset(operation.possible_types))
            if receipt['equipped']:
                receipt['observed_worn_reference'] = asdict(ItemReference.capture(operation.target.address, current))
            receipt['restoration'] = self.restore_pending()
            receipt['status'] = 'returned'
        except BaseException as error:
            receipt['error_type'] = type(error).__name__
            raise
        finally:
            a._haiku_item_transaction = old
            receipt.update(after=boundary(a), ac_after=int(a.blstats.armor_class))
            receipt['native_inputs'] = receipt['after']['step'] - before['step']
            if receipt['native_inputs'] == 0:
                self.no_input.add((operation.binding, operation.id))
            self.journal(receipt)
        return receipt
