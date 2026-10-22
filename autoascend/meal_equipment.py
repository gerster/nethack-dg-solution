"""Public-observation meal equipment obligation; survives strategy unwinding."""
import re
from autoascend.strategy import Strategy
from autoascend.glyph import MON
from autoascend.exceptions import AgentPanic


def identity(item):
    # objnam.c:1203-1220: stacked objects use "wielded"; aklys and
    # warning artifacts decorate the same public primary-hand annotation.
    return re.sub(r' \((?:(?:tethered )?weapon in hands?(?:, [^)]*)?|wielded|alternate weapon; not wielded)\)', '', item.text)


class MealEquipment:
    def __init__(self, agent):
        self.agent = agent
        self.active = False
        self.expected = None
        self.drop = None
        self.safe_after = 0
        self.pending = False
        self.outcome = None
        self.failure = None
        self._last_slip = None

    def begin(self):
        # Do not overwrite an unresolved obligation with a subsequent meal.
        if self.pending or self.active:
            return False
        weapon = self.agent.inventory.items.main_hand
        self.expected = identity(weapon) if weapon is not None else None
        self.active = self.expected is not None
        self.drop = None
        self.safe_after = 0
        self.outcome = None
        self.failure = None
        return self.active

    def observe(self):
        if not (self.active or self.pending):
            return
        a = self.agent
        message = a.message.lower()
        token = (int(a.blstats.time), message)
        # eat.c:1378-1383 gives 5..15 turns of Glib; allmain.c:179-180
        # invokes glibr each turn, do_wear.c:2205-2237 drops unwelded gear.
        # Neither hidden Glib nor native inventory pointers are observations.
        if 'slippery' in message and 'eating' in message and token != self._last_slip:
            self._last_slip = token
            self.safe_after = int(a.blstats.time) + 16
            # A later emergency meal may make fingers slippery again after
            # a retreat. It must not relocate the original dropped weapon.
            if self.drop is None:
                self.drop = (a.current_level().key(), (int(a.blstats.y), int(a.blstats.x)))

    def finish(self):
        self.observe()
        self.active = False
        current = self.agent.inventory.items.main_hand
        self.pending = (self.drop is not None and self.expected is not None and
                        (current is None or identity(current) != self.expected))
        self.agent.log(f'MEAL equipment handoff pending={self.pending} drop={self.drop} expected={self.expected!r}')
        if not self.pending:
            self.outcome = 'no_greasy_loss_observed'

    def protects(self, item):
        """The restoration task owns this item until native wield or explicit failure."""
        return bool((self.active or self.pending) and self.expected is not None and
                    item is not None and identity(item)==self.expected)

    def resolve(self):
        matches = [i for i in self.agent.inventory.items if identity(i) == self.expected]
        return matches[0] if len(matches) == 1 else None

    def end(self, outcome):
        self.outcome = outcome
        self.pending = False
        self.agent.log('MEAL equipment recovery: ' + outcome)

    def fail(self, reason):
        # Do not confuse failed original recovery with successful restoration.
        # A bounded carried-weapon fallback runs through the same native checks.
        self.failure = reason
        self.agent.log('MEAL original weapon unresolved: ' + reason)

    def fallback(self):
        a = self.agent
        inv = a.inventory
        if inv.items.main_hand is not None:
            self.end('degraded_held_weapon:' + self.failure)
            return
        weapon = inv.get_best_melee_weapon()
        # Existing selector excludes unknown/cursed weapons; do not add a new
        # risky identification/welding policy to an execution repair.
        if weapon is None:
            self.end('unresolved_unarmed:' + self.failure)
            return
        if int(a.blstats.time) < self.safe_after:
            a.step(ord('.'))
            return
        expected = identity(weapon)
        inv.wield(weapon, smart=False)
        inv.items.update(force=True)
        held = inv.items.main_hand
        self.end(('degraded_wielded:' if held is not None and identity(held) == expected
                  else 'unresolved_unarmed:') + self.failure)

    def eligible(self):
        a = self.agent
        b = a.blstats
        mask = a.monster_tracker.monster_mask & ~a.monster_tracker.peaceful_monster_mask
        nearby = mask[max(0, b.y-5):b.y+6, max(0, b.x-5):b.x+6].any()
        passive_only_here = False
        glyphs = getattr(a, 'glyphs', None)
        if nearby and self.pending and glyphs is not None and not getattr(a.character.prop, 'hallu', False) and \
                a.current_level().key() == self.drop[0] and (b.y,b.x) == self.drop[1]:
            region=mask[max(0,b.y-5):b.y+6,max(0,b.x-5):b.x+6]
            passive_only_here=True
            for yy,xx in zip(*region.nonzero()):
                glyph=glyphs[max(0,b.y-5)+yy,max(0,b.x-5)+xx]
                if not MON.is_monster(glyph) or MON.permonst(glyph).mname != 'floating eye':
                    passive_only_here=False;break
        # Source monst.c:308-313/uhitm.c:2876: eye paralysis is passive on
        # attack. Stationary pickup/wait/wield does not attack or approach it.
        eligible = (self.pending and not self.active and
                    a.current_level().key() == self.drop[0] and
                    not a.character.prop.polymorph and not a.character.prop.blind and
                    not any(a._observation['misc']) and (not nearby or passive_only_here))
        if self.pending:
            # Diagnostic deduplication only; never a decision input or native action.
            why=(bool(self.active),a.current_level().key()==self.drop[0],bool(a.character.prop.polymorph),bool(a.character.prop.blind),bool(any(a._observation['misc'])),bool(nearby))
            if getattr(self,'_diagnostic_defer',None)!=why:
                self._diagnostic_defer=why
                a.log(f'MEAL equipment eligibility={bool(eligible)} active,same_level,poly,blind,prompt,nearby_hostile={why}')
        return eligible

    @Strategy.wrap
    def strategy(self):
        a = self.agent
        yield self.eligible()
        inv = a.inventory
        if self.failure is not None:
            self.fallback()
            return
        # Secure the item first; do not wield into a still-active Glib timeout.
        weapon = self.resolve()
        if weapon is None:
            y, x = self.drop[1]
            if (a.blstats.y, a.blstats.x) != (y, x):
                before = (int(a.blstats.y), int(a.blstats.x))
                if a.bfs()[y, x] == -1:
                    self.fail('route_not_verified')
                    return
                try:
                    a.go_to(y, x)
                except AgentPanic as error:
                    # Route invalidation is an original-recovery failure;
                    # preserve the interrupt and let the bounded fallback run
                    # on the next eligible invocation. Other interruptions may
                    # be transient and must retain the original obligation.
                    if str(error) in ('end point is no longer accessible',
                                      'go_to: path blocked at its first step'):
                        self.fail('route_not_verified')
                    raise
                if (int(a.blstats.y), int(a.blstats.x)) == before:
                    self.fail('route_not_verified')
                return
            inv._previous_blstats = None
            inv.items_below_me = inv.letters_below_me = inv.engraving_below_me = None
            inv.get_items_below_me()
            matches = [i for i in inv.items_below_me if identity(i) == self.expected]
            if len(matches) != 1:
                self.fail('unresolved_floor_identity')
                return
            inv.pickup(matches[0])
            inv.items.update(force=True)
            if self.resolve() is None:
                self.fail('pickup_not_verified')
            return
        if int(a.blstats.time) < self.safe_after:
            a.step(ord('.'))
            return
        if inv.items.main_hand is weapon:
            self.end('verified_wielded')
            return
        inv.wield(weapon, smart=False)
        inv.items.update(force=True)
        current = inv.items.main_hand
        if current is not None and identity(current) == self.expected:
            self.end('verified_wielded')
        else:
            self.fail('wield_not_verified')
