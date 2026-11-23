"""Recheck a recently contested ward before resuming ordinary travel."""

from nle.nethack import actions as A

from .command_protocol import at_command_boundary
from .glyph import Hunger
from .level import Level
from .strategy import Strategy


OBSERVATION_TURNS = 20
RECHECK_ACTIONS = 4


def cure_lycanthropy_on_ward(agent):
    """Use the usual cure during a verified combat hold, before a form change."""
    from escalation import has_ranged_attack

    b = agent.blstats
    dive = agent.global_logic.dive
    if (b.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES)
            or b.hunger_state >= Hunger.HUNGRY or b.prop_mask or agent.character.prop.polymorph
            or not agent.character.is_lycanthrope or agent.last_prayer_turn is not None
            or b.hitpoints <= 5 or b.hitpoints * 7 <= b.max_hitpoints
            or agent.in_atom_operation or not at_command_boundary(agent)
            or agent._hurt_recently(3) or dive.shot_recently()
            or (agent.inventory.engraving_below_me or '').lower() != 'elbereth'):
        return False
    # pray.c:201-208,466-468. Give health and hunger trouble priority.
    # onscary() only protects this square against monsters it can scare
    # (monmove.c:164-181), and a human werecreature can fight through it.
    if any(dive._ignores_elbereth(m[3]) or has_ranged_attack(m[3].mname)
           for m in dive._near_hostiles(radius=4)):
        return False
    if agent.cure_disease().run(return_condition=True):
        agent.log(f'WARD lycanthropy cure offered at T{b.time} while holding Elbereth')
        return True
    return False


class WardRecheck:
    def __init__(self, agent):
        self.agent = agent
        self.last_threat = None
        self.checked_site = None
        self.pending = None

    def _site(self):
        b = self.agent.blstats
        return self.agent.current_level().key(), int(b.y), int(b.x)

    def note_combat_wait(self):
        a = self.agent
        dive = a.global_logic.dive
        site = self._site()
        level, _, _ = site
        if level[0] != Level.DUNGEONS_OF_DOOM or level[1] > 7 or a._hurt_recently(1):
            return
        # monst.c:114-118 and mon.c:639-672. A fast monster can return
        # before the next hero input after moving out of sight.
        if any(mon.mmove > 12 and not dive._ignores_elbereth(mon)
               for _, _, _, mon, _ in dive._near_hostiles(radius=3)):
            self.last_threat = site, int(a.blstats.time)

    def before_route_step(self):
        a = self.agent
        b = a.blstats
        dive = a.global_logic.dive
        site = self._site()
        if (not getattr(a, '_haiku_item_transaction', False) or self.pending is not None
                or site == self.checked_site or self.last_threat is None
                or self.last_threat[0] != site or b.time - self.last_threat[1] > OBSERVATION_TURNS
                or not a._critically_low_hp() or a.in_atom_operation or a.character.prop.polymorph
                or a._hurt_recently(3) or dive._near_hostiles(radius=3)):
            return False
        if not self._can_wait(site, b.hitpoints):
            return False
        self.checked_site = site
        self.pending = site, int(b.hitpoints), RECHECK_ACTIONS
        a.log(f'WARD recheck before route departure at {site[1:]} with {b.hitpoints} HP')
        self.strategy().run()
        return True

    def _can_wait(self, site, minimum_hp):
        a = self.agent
        b = a.blstats
        dive = a.global_logic.dive
        # monmove.c:164-181 requires the hero to occupy the verified ward.
        return (self._site() == site and b.hitpoints >= minimum_hp
                and b.hunger_state < Hunger.WEAK and not b.prop_mask
                and at_command_boundary(a) and not dive.shot_recently()
                and (a.inventory.engraving_below_me or '').lower() == 'elbereth'
                and not any(dive._ignores_elbereth(m[3]) for m in dive._near_hostiles(radius=3)))

    @Strategy.wrap
    def strategy(self):
        if self.pending is None:
            yield False
        site, minimum_hp, remaining = self.pending
        if not remaining or not self._can_wait(site, minimum_hp):
            self.pending = None
            yield False
        yield True
        while self.pending is not None:
            site, minimum_hp, remaining = self.pending
            if not remaining or not self._can_wait(site, minimum_hp):
                self.pending = None
                break
            # A higher priority callback can interrupt this input. Keep the
            # remaining budget with the ward so combat sees the same hold.
            self.pending = site, minimum_hp, remaining - 1
            self.agent.step(A.MiscDirection.WAIT)
