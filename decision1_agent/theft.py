"""Avoid item thieves and recover the shield after a confirmed theft."""
from dataclasses import dataclass
import re

from nle import nethack as nh

from autoascend import jf_config
from autoascend.command_protocol import at_command_boundary
from autoascend.combat.fight_heur import permitted_ranged_set, ranged_priority
from autoascend.exceptions import RouteUnavailable
from autoascend.floor_access import floor_access_blocker
from autoascend.glyph import G, Hunger, MON, SS
from autoascend.item import Item
from autoascend.item.references import ItemReference
from autoascend.level import Level
from autoascend.strategy import Strategy
from escalation import has_ranged_attack


# NetHack 3.6.7 monst.c:594-608 (AD_SITM/AD_SEDU), mhitu.c:1336-1377.
NYMPHS = frozenset(('wood nymph', 'water nymph', 'mountain nymph'))
_SHIELD_CHARM = re.compile(r'The ((?:wood|water|mountain) nymph) charms you\.  You gladly hand over your shield\.')
_THEFT = re.compile(r'(?:She|The (?:wood|water|mountain) nymph) stole ([^.]+)\.')
_MONKEY_THEFT = re.compile(r'The monkey stole ([^.]+)\.')
_THIEF_KILL = re.compile(r'You kill the ((?:wood|water|mountain) nymph|monkey)!')


@dataclass
class ShieldTheft:
    level: tuple
    species: str
    turn: int
    shield: ItemReference
    stolen: bool = False
    pile: tuple | None = None


class StolenShieldRecovery:
    def __init__(self, agent, journal):
        self.agent = agent
        self.journal = journal
        self.job = None
        self.recent_worn = None

    def observe(self, observation):
        b = observation['blstats']
        level = int(b[nh.NLE_BL_DNUM]), int(b[nh.NLE_BL_DLEVEL])
        sokoban = level[0] == Level.SOKOBAN and jf_config.SOKO_RECOVER_STOLEN_SHIELD
        early_level = (level[0] in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES)
                       and int(b[nh.NLE_BL_DEPTH]) <= 5)
        early_monkey = early_level and jf_config.DECISION1_EARLY_SHIELD_RECOVERY
        early_nymph = early_level and jf_config.DECISION1_EARLY_NYMPH_SHIELD_RECOVERY
        early = early_monkey or early_nymph
        if not (sokoban or early):
            self.recent_worn = None
            return
        a = self.agent
        turn = int(b[nh.NLE_BL_TIME])
        message = bytes(observation['message']).split(b'\0', 1)[0].decode(errors='replace')
        charm = _SHIELD_CHARM.search(message) if sokoban or early_nymph else None
        monkey = (_MONKEY_THEFT.search(message)
                  if early_monkey or (sokoban and jf_config.SOKO_RECOVER_MONKEY_SHIELD) else None)
        shield = a.inventory.items.off_hand
        ref = None
        if (early or charm or monkey) and shield is not None and shield.status in (Item.UNCURSED, Item.BLESSED):
            address = a.inventory.items.get_letter(shield)
            ref = ItemReference.capture(address, shield)
        if early:
            site = (*level, int(b[nh.NLE_BL_Y]), int(b[nh.NLE_BL_X]))
            # steal.c:382-401 removes the armor before the theft receipt can
            # arrive on the next More page. Use the last public worn state.
            if ref is not None and any(bytes(line).split(b'\0', 1)[0].decode(errors='replace')
                                       == f'{ref.text} (being worn)' for line in observation['inv_strs'] if line[0]):
                self.recent_worn = site, turn, ref
            if self.recent_worn is not None:
                worn_site, worn_turn, worn_ref = self.recent_worn
                # A nymph can charm on the same native turn as a hero
                # step. Bind the worn state across that one-step change.
                moved_into_charm = (early_nymph and charm and worn_site[:2] == level
                                    and distance(worn_site[2:], site[2:]) == 1)
                if (worn_site != site and not moved_into_charm) or not 0 <= turn - worn_turn <= 1:
                    self.recent_worn = None
                elif (early_nymph and charm) or (monkey and monkey[1] == worn_ref.text):
                    ref = worn_ref
                    self.recent_worn = None
        if ref is not None:
            if charm:
                self.job = ShieldTheft(level, charm[1], turn, ref)
            elif monkey and monkey[1] == ref.text:
                # steal.c:382-401. A monkey may remove worn armor directly,
                # so it has no intermediate charm message to bind.
                self.job = ShieldTheft(level, 'monkey', turn, ref, stolen=True)
        job = self.job
        if job is None or job.level != level:
            return
        theft = _THEFT.search(message)
        if not job.stolen and theft and turn - job.turn <= 3 and theft[1] == job.shield.text:
            job.stolen = True
        kill = _THIEF_KILL.search(message)
        attack = getattr(a, '_attack_ctx', None)
        if not (job.stolen and job.pile is None and kill and kill[1] == job.species
                and attack is not None and 0 <= turn - attack[0] <= 2 and attack[1] is not None):
            return
        # mon.c:1822-1838 and steal.c:732-752. The kill locates a
        # candidate pile. Only a fresh inspection can bind the shield.
        target = tuple(map(int, attack[1]))
        if attack[4][target] == MON.from_name(job.species):
            job.pile = target
            self.journal(dict(event='native_stolen_shield_pile_bound', turn=turn, pile=target, thief=job.species))

    @Strategy.wrap
    def strategy(self):
        job = self.job
        a = self.agent
        b, level, inv = a.blstats, a.current_level(), a.inventory
        if (job is None or job.pile is None or job.level != level.key() or b.prop_mask
                or a.character.prop.polymorph or a.in_atom_operation
                or getattr(a, '_haiku_item_transaction', False) or not at_command_boundary(a)
                or a.hostile_near(2) or floor_access_blocker(a)):
            yield False
        if inv.items.off_hand is not None:
            self.job = None
            yield False
        main = inv.items.main_hand
        if main is not None and any(getattr(obj, 'bi', False) for obj in main.objs):
            yield False
        carried = next((item for item in inv.items.all_items if job.shield.matches(item)), None)
        if carried is not None:
            yield True
            with a.inventory_transaction():
                inv.wear(carried, smart=False)
            self.job = None
            self.journal(dict(event='native_stolen_shield_wear', turn=int(a.blstats.time),
                              worn=job.shield.matches(inv.items.off_hand), ac=int(a.blstats.armor_class),
                              thief=job.species))
            return
        pos = int(b.y), int(b.x)
        if pos != job.pile:
            if not 0 < a.walking_bfs()[job.pile] <= 4:
                yield False
            yield True
            try:
                a.go_to(*job.pile, max_steps=1, replan_on_blocker=True)
            except RouteUnavailable:
                self.job = None
            return
        yield True
        with a.inventory_transaction():
            pile = inv.get_items_below_me()
            shield = next((item for item in pile if job.shield.matches(item)), None)
            if shield is None:
                self.job = None
                return
            if a.hostile_near(2):
                return
            inv.pickup(shield)
        if any(job.shield.matches(item) for item in inv.items.all_items):
            self.journal(dict(event='native_stolen_shield_recovered', turn=int(a.blstats.time),
                              pile=job.pile, item=job.shield.text, thief=job.species))
        else:
            self.job = None


def distance(first, second):
    return max(abs(first[0] - second[0]), abs(first[1] - second[1]))


def _repeat_contact_ammunition(agent, here, threat, monsters):
    dy, dx = int(threat[0] - here[0]), int(threat[1] - here[1])
    if (distance(here, threat) < 2 or (dy and dx and abs(dy) != abs(dx))
            or (agent.inventory.engraving_below_me or '').lower() == 'elbereth'):
        return None
    launcher, ammo = permitted_ranged_set(agent, use_reserved_ammunition=True)
    if ammo is None or (launcher is not None and not launcher.equipped):
        return None
    direction = ((dy > 0) - (dy < 0), (dx > 0) - (dx < 0))
    shot = ranged_priority(agent, *direction, monsters, use_reserved_ammunition=True)
    return ammo if shot is not None and shot[1:3] == threat else None


def _visible_thief(here, near):
    thieves = [m for m in near if m[3].mname in NYMPHS]
    if len(thieves) != 1:
        return None
    thief, = thieves
    if len(near) == 1:
        return thief
    # At contact the nymph can remove worn armor (steal.c:376-453).
    # Other nearby threats can rule out a retreat, even at full HP.
    if distance(here, thief[1:3]) == 1 and not any(has_ranged_attack(m[3].mname) for m in near):
        return thief
    return None


def _hold_while_disoriented(agent, here, near):
    # hack.c:1443-1455 redirects movement and cmd.c:5095-5096 redirects
    # aimed commands. Hold only while the lone thief is outside contact.
    return (len(near) == 1 and near[0][3].mname in NYMPHS
            and distance(here, near[0][1:3]) > 1 and not agent._hurt_recently(3))


def _doorway_ward_safe(agent, here, monsters):
    b = agent.blstats
    # monmove.c:164-181. The ward requires occupancy and cannot block ranged
    # attacks. Give an exposed or damaged hero back to ordinary avoidance.
    return (not b.prop_mask and not agent.character.prop.polymorph and b.hunger_state < Hunger.WEAK
            and at_command_boundary(agent) and not floor_access_blocker(agent) and not agent._hurt_recently(1)
            and agent.inventory.items.main_hand is not None
            and not any(distance(here, m[1:3]) <= 6 and has_ranged_attack(m[3].mname) for m in monsters)
            and not any(distance(here, m[1:3]) <= 3 and agent.global_logic.dive._ignores_elbereth(m[3])
                        for m in monsters))


@Strategy.wrap
def _nymph_doorway_ward(agent, level, here, monsters, near):
    b = agent.blstats
    floor = level.key()
    previous = getattr(agent, '_last_nymph_retreat', None)
    if (level.dungeon_number != Level.DUNGEONS_OF_DOOM or agent.in_atom_operation
            or not previous or previous[0][0] != floor
            or not 0 < b.time - previous[1] <= 2 or len(near) != 1
            or near[0][3].mname not in NYMPHS or distance(here, near[0][1:3]) <= 1
            or (level.objects[here] != SS.S_ndoor and level.objects[here] not in G.DOOR_OPENED)
            or floor in getattr(agent, '_nymph_ward_attempted_floors', ())
            or level.shop[here] or level.shop_interior[here]
            or (agent.inventory.engraving_below_me or '').lower() == 'elbereth'
            or not agent.can_engrave() or agent.elbereth_blocked()
            or not _doorway_ward_safe(agent, here, monsters)):
        yield False
        return
    if permitted_ranged_set(agent, use_reserved_ammunition=True)[1] is not None:
        yield False
        return
    yield True
    agent.__dict__.setdefault('_nymph_ward_attempted_floors', set()).add(floor)
    agent.log(f'NYMPH doorway ward at {here} on {floor}')
    # engrave.c:1055-1056. Verify the native text before spending a turn
    # on it, and make only one attempt while the thief is approaching.
    with agent.atom_operation(allow_update=True):
        agent.engrave('Elbereth', retry=False)
        for _ in range(4):
            current = agent.blstats
            if (agent.current_level().key() != floor or (current.y, current.x) != here
                    or current.hitpoints < b.hitpoints
                    or (agent.inventory.engraving_below_me or '').lower() != 'elbereth'
                    or not _doorway_ward_safe(agent, here, agent.fight_monsters())):
                break
            agent.step(nh.Command.SEARCH)


@Strategy.wrap
def avoid_nymph_contact(agent):
    b = agent.blstats
    condition = int(b.prop_mask)
    if (condition & ~(nh.BL_MASK_STUN | nh.BL_MASK_CONF) or not at_command_boundary(agent) or agent.in_pit()
            or getattr(agent, '_beartrap_at', None) is not None):
        yield False
        return
    here = (b.y, b.x)
    monsters = agent.fight_monsters()
    near = [m for m in monsters if distance(here, m[1:3]) <= 3]
    level = agent.current_level()
    boundary = level.key(), b.time, here
    pending = getattr(agent, '_nymph_withdrawal', None)
    thief = _visible_thief(here, near)
    if not agent.inventory.items.all_items:
        yield False
        return
    if jf_config.DECISION1_NYMPH_DOORWAY_WARD:
        refuge = _nymph_doorway_ward(agent, level, here, monsters, near).strategy()
        if next(refuge):
            yield True
            next(refuge, None)
            return
    if condition:
        if not _hold_while_disoriented(agent, here, near):
            yield False
            return
        yield True
        agent.log(f'NYMPH disoriented: holding at {here} instead of requesting an unreliable direction')
        agent.step(nh.Command.SEARCH)
        return
    # monst.c:594-608 and mhitu.c:673-689. A nymph just lost to view
    # still threatens the corner that broke sight. A visible melee
    # follower farther away need not end that withdrawal.
    around_corner = (jf_config.SOKO_KEEP_NYMPH_RETREAT and level.dungeon_number == Level.SOKOBAN
                     and pending is not None and pending[0] == boundary
                     and distance(here, pending[1]) > 1
                     and all(m[3].mname not in NYMPHS and distance(here, m[1:3]) > 1
                             and not has_ranged_attack(m[3].mname) for m in near))
    withdrawal = None
    if thief is not None:
        threat = tuple(thief[1:3])
        previous = getattr(agent, '_last_nymph_retreat', None)
        contact = (level.key(), here, threat)
        try_shot = previous is not None and previous[0] == contact and b.time - previous[1] <= 6
    elif around_corner or (not near and pending and pending[0] == boundary):
        # Take one more safe step around the corner so ordinary exploration
        # cannot immediately reverse into the square the nymph just reached.
        threat = pending[1]
        try_shot = False
        if (jf_config.DECISION1_NYMPH_WITHDRAWAL_SHOT and level.dungeon_number == Level.DUNGEONS_OF_DOOM
                and b.hitpoints * 5 >= b.max_hitpoints * 4 and b.hunger_state < Hunger.WEAK
                and not agent._hurt_recently(3) and len(monsters) == 1
                and tuple(monsters[0][1:3]) == threat and monsters[0][3].mname in NYMPHS):
            # A fresh separating move can expose a shot beyond the near-threat
            # radius (monst.c:594-608, mhitu.c:673-689, dothrow.c:1289-1295).
            # Require repeated completed withdrawals before spending ammunition.
            contact = level.key(), here, threat
            previous = getattr(agent, '_nymph_firing_stance', None)
            count = previous[2] if previous and previous[0] == contact and b.time - previous[1] <= 6 else 0
            withdrawal = contact, b.time, count + 1
            try_shot = count >= 3
    else:
        yield False
        return
    ammo = _repeat_contact_ammunition(agent, here, threat, monsters) if try_shot else None
    if ammo is not None:
        yield True
        agent._last_nymph_retreat = None
        agent._nymph_withdrawal = None
        agent._nymph_firing_stance = None
        agent.log(f'NYMPH repeated contact: shooting from {here} at {threat}')
        agent.fire(ammo, agent.calc_direction(*here, *threat, allow_nonunit_distance=True))
        return
    others = [m[1:3] for m in near if m is not thief]
    reach = agent.walking_bfs()
    legal_steps = [p for p in agent.neighbors(*here, shuffle=False) if reach[p] == 1
                   and level.objects[p] not in G.TRAPS and not (level.shop[p] or level.shop_interior[p])]
    choices = [p for p in legal_steps if distance(p, threat) > distance(here, threat)
               and all(distance(p, other) > distance(here, other) for other in others)]
    if around_corner and not choices:
        choices = [p for p in legal_steps if distance(p, threat) >= distance(here, threat)
                   and all(distance(p, other) >= distance(here, other) for other in others)]
    if not choices:
        yield False
        return
    target = max(choices, key=lambda p: (distance(p, threat), abs(p[0] - threat[0]) + abs(p[1] - threat[1])))
    yield True
    agent._nymph_withdrawal = None
    try:
        agent.go_to(*target, max_steps=1, replan_on_blocker=True)
    except RouteUnavailable:
        return
    if (agent.blstats.y, agent.blstats.x) == target and agent.current_level().key() == level.key():
        if thief is not None:
            agent._nymph_withdrawal = ((level.key(), agent.blstats.time, target), threat)
            agent._last_nymph_retreat = (contact, b.time)
        if withdrawal is not None:
            agent._nymph_firing_stance = withdrawal
        if around_corner:
            agent.log(f'NYMPH corner withdrawal: {here} -> {target}, last seen at {threat}')
        agent.log(f'NYMPH contact avoided: {here} -> {target}, last seen at {threat}')
