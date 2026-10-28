"""Durable public restoration after temporarily using a two-handed tool.

Reuse MealEquipment's obligation model and the existing bound wield/wear
executors. dig.c:960-971 wields tools; wield.c:154-157 rejects a shield.
"""
import contextlib
from functools import wraps
from .strategy import Strategy
from .item.references import ItemReference
from .item.item import Item


def temporary_equipment(method):
    @wraps(method)
    def wrapped(self, tool, *args, **kwargs):
        with self.agent.inventory.tool_equipment.operation(tool):
            return method(self, tool, *args, **kwargs)
    return wrapped


class ToolEquipment:
    def __init__(self, agent):
        self.agent = agent
        self.active = False
        self.pending = False
        self.weapon = self.shield = None
        self.tool_name = None
        self.site = None
        self.phase = 'idle'
        self.reason = None
        self.last_attempt = None

    def resolve(self, reference):
        if reference is None or not self.agent.inventory.items._inventory_valid:
            return None
        matches = [i for i in self.agent.inventory.items
                   if reference.matches(i) or reference.matches_after_wear(i)]
        return matches[0] if len(matches) == 1 else None

    @contextlib.contextmanager
    def operation(self, tool):
        a, inv = self.agent, self.agent.inventory
        from . import jf_config
        shield = inv.items.off_hand
        if (not self.pending and not self.active and jf_config.MATTOCK_KEEP_SHIELD
                and getattr(tool.objs[0], 'bi', False) and shield is not None
                and shield.status != Item.CURSED):
            self.shield = ItemReference.capture(inv.items.get_letter(shield), shield)
            weapon = inv.items.main_hand
            self.weapon = ItemReference.capture(inv.items.get_letter(weapon), weapon) if weapon else None
            self.tool_name = tool.object.name
            self.site = (a.current_level().key(), (int(a.blstats.y), int(a.blstats.x)))
            self.pending = True
            self.last_attempt = None
        if not self.pending:
            yield
            return
        previous = self.active
        self.active = True
        self.phase = 'tool_operation'
        try:
            # Routine automation cannot undo preparation mid-command. Existing
            # emergency preemption remains enabled and unwinds this finally.
            with a.inventory_transaction():
                yield
        finally:
            self.active = previous
            if not previous:
                shield = self.resolve(self.shield)
                weapon = self.resolve(self.weapon)
                if inv.items._inventory_valid and shield is not None and shield is inv.items.off_hand and (self.weapon is None or weapon is inv.items.main_hand):
                    self.pending = False
                    self.phase = 'unchanged_or_restored'
                else:
                    self.phase = 'pending'
                    if self.awaiting_pit_continuation():
                        self.phase = 'awaiting_dig_continuation'
                a.log(f'TOOL equipment handoff phase={self.phase} pending={self.pending}')

    def protects(self, item):
        return bool((self.active or self.pending) and any(
            r and (r.matches(item) or r.matches_after_wear(item)) for r in (self.weapon, self.shield)))

    def public_pending(self):
        if not self.pending:
            return None
        return dict(operation='temporary_digging_equipment', phase=self.phase,
                    weapon=self.weapon.text if self.weapon else None,
                    shield=self.shield.text if self.shield else None, reason=self.reason)

    def awaiting_pit_continuation(self):
        a = self.agent
        main = a.inventory.items.main_hand
        return (self.site == (a.current_level().key(), (int(a.blstats.y), int(a.blstats.x)))
                and getattr(a.global_logic.dive, '_pit_at', None) == self.site
                and main is not None and main.is_unambiguous() and main.object.name == self.tool_name)

    def signature(self):
        a = self.agent
        if not a.inventory.items._inventory_valid:
            return None
        return (tuple(map(int,a.current_level().key())), int(a.blstats.y), int(a.blstats.x),
                tuple((a.inventory.items.get_letter(i), i.text) for i in a.inventory.items),
                int(a.blstats.prop_mask))

    def eligible(self):
        a = self.agent
        from .command_protocol import at_command_boundary
        return (self.pending and not self.active and not self.awaiting_pit_continuation()
                and not a.in_atom_operation
                and not getattr(a, '_haiku_item_transaction', False)
                and a.inventory.items._inventory_valid and at_command_boundary(a)
                and not any(a.last_observation['misc'])
                and not (a.character.prop.polymorph or a.character.prop.blind or a.character.prop.hallu)
                and not a._mobile_hostile_adjacent(radius=2)
                and self.last_attempt != self.signature())

    @Strategy.wrap
    def strategy(self):
        if not self.eligible():
            yield False
        yield True
        if not self.eligible():
            return
        a, inv = self.agent, self.agent.inventory
        before = self.signature()
        self.active = True
        try:
            with a.inventory_transaction():
                inv.items.update(force=True)
                main = inv.items.main_hand
                from .item.inventory import haiku_key
                if (main is not None and haiku_key(main) == getattr(a, '_haiku_weapon', None)
                        and not (self.weapon and self.weapon.matches(main))):
                    self.pending = False
                    self.phase = 'superseded_by_advisor_weapon'
                    return
                # A deliberate different two-handed combat weapon supersedes
                # the old shield setup. Do not fight a fresh equipment choice.
                if main and main.is_unambiguous() and main.object.name != self.tool_name:
                    if getattr(main.objs[0], 'bi', False):
                        self.pending = False
                        self.phase = 'superseded_by_two_handed_weapon'
                        return
                else:
                    weapon = self.resolve(self.weapon)
                    if self.weapon is not None and weapon is None:
                        self.reason = 'Original weapon binding is missing or changed.'
                        return
                    if (main is not None or weapon is not None) and not inv.wield(weapon):
                        self.reason = 'Weapon restoration refused by existing executor.'
                        return
                shield = self.resolve(self.shield)
                if shield is None:
                    self.reason = 'Original shield binding is missing or changed.'
                    return
                if inv.items.off_hand is not None and inv.items.off_hand is not shield:
                    self.pending = False
                    self.phase = 'superseded_by_new_shield'
                    return
                if inv.items.off_hand is None:
                    from .equipment_policy import assess
                    decision = assess(a, shield)
                    if decision['refusal'] or decision['requires_strategy_choice']:
                        self.reason = decision['refusal'] or 'Shield requires a new strategy choice.'
                        return
                    inv.wear(shield)
                restored = self.resolve(self.shield)
                if restored is not None and restored is inv.items.off_hand:
                    self.pending = False
                    self.phase = 'restored'
                    self.reason = None
                    a.log('TOOL equipment recovery: restored weapon/shield setup')
        finally:
            self.active = False
            if self.pending:
                self.phase = 'pending'
                self.last_attempt = self.signature() if self.signature() == before else None
