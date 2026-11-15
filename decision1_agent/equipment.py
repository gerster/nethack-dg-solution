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
from autoascend.known_item_actions import references, reserve_restoration
from .loot import boundary, item_facts, public_binding


@dataclass(frozen=True)
class EquipOperation:
    id: str
    target: ItemReference
    remove: tuple
    binding: str

    def public(self):
        return asdict(self)


class EquipmentAdapter:
    def __init__(self, agent, loot, journal):
        self.agent, self.loot, self.journal = agent, loot, journal
        self.no_input = set()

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
                    tuple(ItemReference.capture(a.inventory.items.get_letter(i), i) for i in layers), binding)
                if (binding, oid) not in self.no_input:
                    operations[oid] = operation
                    row['operation'] = oid
            rows.append(row)
        return dict(binding=binding, armor=rows), operations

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
                if not a.inventory.takeoff(item):
                    receipt['status'] = 'removal_refused'
                    return receipt
                a.inventory.items.update(force=True)
            item = operation.target.resolve(references(a).get)
            if item is None:
                receipt['status'] = 'target_changed'
                return receipt
            a.inventory.wear(item, smart=False)
            a.inventory.items.update(force=True)
            receipt['equipped'] = any(i.equipped and operation.target.matches_after_wear(i)
                                      for i in a.inventory.items)
            receipt['status'] = 'returned'
            # Other layers are restored by the existing mandatory recovery
            # executor after this transaction releases ownership. A replaced
            # incumbent is superseded, not automatically put back on.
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
