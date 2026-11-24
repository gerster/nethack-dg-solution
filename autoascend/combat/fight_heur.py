from collections import defaultdict
from itertools import product

import numpy as np
from scipy import signal

from ..glyph import G, MON, Hunger
from .. import jf_config, utils
from ..item import Item
from ..level import Level
from ..utils import adjacent
from .monster_utils import is_monster_faster, is_dangerous_monster, poison_contact_damage, \
    ONLY_RANGED_SLOW_MONSTERS, EXPLODING_MONSTERS, WEAK_MONSTERS, consider_melee_only_ranged_if_hp_full, has_active_attack
from .monster_utils import has_engulf_or_contact_blast
from .movement_priority import draw_monster_priority_positive, draw_monster_priority_negative
from .utils import wielding_ranged_weapon, line_dis_from, inside


def spore_self_blast_unsafe(agent, y, x):
    """Public worst-case bound; no hidden HP/charges or assumed damage reduction.

    NetHack3.6.7 src/monst.c:302-304: AT_BOOM physical 4d6.
    src/mon.c:2089-2095,2119-2121 rolls it and calls explode on death.
    Strictly more than 24 HP survives the unmitigated maximum.
    """
    return (jf_config.SPORE_SELF_BLAST_GUARD
            and agent.blstats.hitpoints <= 24
            and adjacent((y, x), (agent.blstats.y, agent.blstats.x)))


def spore_blast_hits_friend(agent, y, x):
    """A gas spore killed at (y, x) explodes over its 3x3 square: a pet or peaceful there gets hurt and
    the hero gets the blame (a shopkeeper next to a spore turned hostile and killed an XL8 Valkyrie)."""
    sl = np.s_[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2]
    if agent.monster_tracker.peaceful_monster_mask[sl].any() or utils.any_in(agent.glyphs[sl], G.PETS):
        return True
    if jf_config.SPORE_SAFE and _spore_blast_hits_people(agent, y, x):
        return True
    # a pet seen here lately but out of view now may be right behind the spore: a thrown dagger's blast
    # killed an unseen kitten ('You kill it!', 'rumble of distant thunder': -15 alignment on a Valkyrie's
    # record that starts at 0, so the first grind prayer failed at T1364)
    seen = agent.global_logic.dive.pet_seen.get(agent.current_level().key())
    return seen is not None and agent.blstats.time - seen < 100 and not utils.any_in(agent.glyphs, G.PETS)


def _spore_blast_hits_people(agent, y, x):
    """SPORE_SAFE: the blast also counts as our attack on whoever we don't know to be peaceful yet: any @ in
    the 3x3 (killing a watchman/shopkeeper/priest angered by it is murder even when he is hostile: Luck -2,
    telepathy lost), and anything at all on the Minetown level (base3-public s13: 'You kill the gas spore!  The
    watch captain is caught in the gas spore's explosion! ... You murderer!', prayers held 1200 turns)."""
    y0, x0 = agent.blstats.y, agent.blstats.x
    gl = agent.global_logic
    minetown = gl.minetown_level is not None and agent.current_level().key() == gl.minetown_level
    for yy in range(max(y - 1, 0), min(y + 2, agent.glyphs.shape[0])):
        for xx in range(max(x - 1, 0), min(x + 2, agent.glyphs.shape[1])):
            if (yy, xx) in ((y, x), (y0, x0)):
                continue
            g = agent.glyphs[yy, xx]
            if not MON.is_monster(g):
                continue
            if minetown:
                return True
            mlet = MON.permonst(g).mlet
            if (ord(mlet) if isinstance(mlet, str) else mlet) == MON.S_HUMAN:
                return True
    return False


def _jc_unicorn():
    from .. import jf_config
    return jf_config.SPARE_COALIGNED_UNICORN


def _spare_coaligned_unicorn(agent, mon):
    # NetHack 3.6.7 mon.c:2475-2478: a co-aligned unicorn kill costs
    # five Luck, including hostile unicorns and projectile kills.
    if not _jc_unicorn() or mon.mname not in ('white unicorn', 'gray unicorn', 'black unicorn'):
        return False
    from ..character import Character
    names = {Character.LAWFUL: 'white unicorn', Character.NEUTRAL: 'gray unicorn',
             Character.CHAOTIC: 'black unicorn'}
    return mon.mname == names.get(agent.character.alignment)


def _note_spared_projectile(agent, mon, y, x, role):
    # At most six receipts per game; diagnostic only, never an action gate.
    seen = agent.__dict__.setdefault('_spared_projectile_notes', set())
    key = (mon.mname, role)
    if key not in seen:
        seen.add(key)
        agent.log(f'FIGHT protected projectile {role}: {mon.mname} at {(int(y), int(x))}')


def _threat_order_bonus(agent, mon):
    """(bundle 6, borrow audit: BotHack mainbot.clj target order) MELEE_THREAT_ORDER: among adjacent hostiles hit the one
    that hurts most per turn it takes to kill first -- min(4, their_dpt / time-to-kill), the fight_outlook model. Every
    ordinary adjacent monster used to score the same 16, and max() took the first in the list."""
    from .. import jf_config
    if not jf_config.MELEE_THREAT_ORDER:
        return 0
    try:
        import escalation
        from .. import utils as _u
        d = escalation.their_dpt(mon.mname, agent.blstats.armor_class)
        if d <= 0:
            return 0
        try:
            roll, dmg = agent.character.get_melee_bonus(agent.inventory.items.main_hand)
        except AssertionError:
            roll, dmg = agent.character.get_melee_bonus(None)
            dmg = max(dmg, 5)
        ours = _u.calc_dps(roll + getattr(mon, 'ac', 5), max(dmg, 1))
        ttk = max(2.5, getattr(mon, 'mlevel', 1) * 4.5) / max(ours, 0.1)
        return min(4.0, d / max(ttk, 1.0))
    except Exception:  # noqa: BLE001
        return 0


def melee_monster_priority(agent, monsters, monster):
    _, y, x, mon, _ = monster
    ret = 1
    if agent.blstats.hitpoints > 8 or is_monster_faster(agent, monster):
        ret += 15
    if wielding_ranged_weapon(agent) and not is_monster_faster(agent, monster):
        ret -= 6
    if mon.mname in EXPLODING_MONSTERS:
        ret -= 17
    if 'were' in mon.mname:
        ret += 1
    ret += _threat_order_bonus(agent, mon)
    # (2026-10-09, docs/item_goals.md #2) never kill a co-aligned unicorn: mon.c xkilled -5 Luck (prayers fail while
    # Luck < 0) -- disc102/103 did it in 8 runs
    if _spare_coaligned_unicorn(agent, mon):
        return ret - 300
    # (2026-10-09, doctrine audit gap 4) kill the pyrolisk first: its gaze burns every turn from anywhere in view and
    # ignores Elbereth, and it has no melee attack and speed 6
    from .. import jf_config as _jc
    if _jc.GAZE_OUTLOOK and mon.mname == 'pyrolisk':
        ret += 12
    # if not wielding_melee_weapon(agent):
    #     ret -= 5
    if mon.mname in ONLY_RANGED_SLOW_MONSTERS:
        if not consider_melee_only_ranged_if_hp_full(agent, monster):
            ret -= 100
            if mon.mname == 'floating eye':
                ret -= 10
            if mon.mname == 'gas spore':
                ret -= 5

    if mon.mname == 'gas spore':
        if spore_blast_hits_friend(agent, y, x):
            return ret - 200
        # (bug fix 2026-09-30) SPORE_MELEE_HP: its blast is 4d6 (explode.c, max 24): with HP to spare just kill it.
        # dbg113 s10317: a spore beside the only way to the '>' -- 500 N/S steps away from it and back, 7000 turns
        # starving on Dlvl 1 (the 'trapped' case below needs it to be the only monster in view)
        from .. import jf_config
        bl = agent.blstats
        if jf_config.SPORE_MELEE_HP and bl.hitpoints >= jf_config.SPORE_MELEE_HP and \
                bl.hitpoints >= 0.7 * bl.max_hitpoints:
            agent.stats_logger.log_event('melee_gas_spore')
            return 1
        # handle a specific case when you are trapped by a gas spore
        if len(agent.get_visible_monsters()) == 1 \
                and agent.blstats.hitpoints / agent.blstats.max_hitpoints:
            dis = agent.bfs()
            for y2, x2 in zip(*np.nonzero(dis != -1)):
                if not adjacent((y, x), (y2, x2)):
                    return ret
            agent.stats_logger.log_event('melee_gas_spore')
            return 1  # a priority higher than random moving around

    return ret


WATCH_GLYPHS = frozenset(MON.from_name(n) for n in ('watchman', 'watch captain'))


def missiles_risk_the_watch(agent):
    """Minetown: a stray missile (a miss, or the rest of a volley past a dying target) that hits a peaceful
    out of sight angers the Watch (a volley killed a Mordor orc and its 2nd dagger hit a hobbit behind it;
    the watchmen killed the XL8). Melee only there."""
    gl = agent.global_logic
    if gl.minetown_level is not None and agent.current_level().key() == gl.minetown_level:
        return True
    return utils.any_in(agent.glyphs, WATCH_GLYPHS)


def permitted_ranged_set(agent, *, use_reserved_ammunition=False):
    """Current equipment/policy permission, not a clear shot or future command.

    Movement and combat admission must not pursue a shot that this same
    selector refuses. In particular, reserving missiles does not make them
    spendable just because get_ranged_combinations lists them.
    """
    if missiles_risk_the_watch(agent):
        return None, None
    if agent.character.prop.hallu:
        return None, None
    launcher, ammo = agent.inventory.get_best_ranged_set()
    if ammo is None:
        return None, None
    if jf_config.SOKO_AMMO_RESERVE and not use_reserved_ammunition and launcher is None and _soko_reserve_holds(agent):
        return None, None
    return launcher, ammo


def ranged_planning_available(agent):
    """Shared readiness bridge, with an explicit legacy evaluation control."""
    value = jf_config.RANGED_PLANNING_PERMISSION
    if type(value) is not bool:
        raise ValueError('Invalid ranged planning permission flag')
    nominal = agent.inventory.get_ranged_combinations()
    permitted = permitted_ranged_set(agent)[1] is not None
    if nominal and not permitted:
        # Public diagnostic only: this is not a clear-shot test or turn-savings
        # claim. Bound repeated receipts without affecting the readiness answer.
        b = agent.blstats
        level = tuple(map(int, agent.current_level().key()))
        signature = (level, int(b.time) // 100, value, len(nominal))
        if getattr(agent, '_last_ranged_readiness_note', None) != signature:
            import json
            agent.log('FIGHT ranged_readiness ' + json.dumps(dict(
                schema='public_ranged_planning_readiness_v1',
                turn=int(b.time), level=level, hp=int(b.hitpoints),
                hpmax=int(b.max_hitpoints), hunger=int(b.hunger_state),
                nominal_combinations=len(nominal), execution_permitted=False,
                planning_bridge=value, planning_available=not value,
                scope='Equipment/policy permission only; not clear shot or useful progress.'),
                sort_keys=True))
            agent._last_ranged_readiness_note = signature
    return permitted if value else bool(nominal)


def ranged_priority(agent, dy, dx, monsters, *, use_reserved_ammunition=False):
    launcher, ammo = permitted_ranged_set(agent, use_reserved_ammunition=use_reserved_ammunition)
    if ammo is None:
        return None
    ret = 11

    closest_mon_dis = float('inf')
    for monster in monsters:
        _, my, mx, mon, _ = monster
        assert my != agent.blstats.y or mx != agent.blstats.x
        if mon.mname not in WEAK_MONSTERS + ONLY_RANGED_SLOW_MONSTERS:
            closest_mon_dis = min(closest_mon_dis, line_dis_from(agent, my, mx))

    if closest_mon_dis == 1:
        ret -= 11

    if launcher is not None and not launcher.equipped:
        ret -= 5

    y, x = agent.blstats.y, agent.blstats.x
    while True:
        y += dy
        x += dx
        if not 0 <= y < agent.glyphs.shape[0] or not 0 <= x < agent.glyphs.shape[1]:
            return None

        if agent.glyphs[y, x] in G.PETS or not agent.current_level().walkable[y, x]:
            return None

        if agent.glyphs[y, x] in G.MONS:
            monster = [m for m in monsters if m[1] == y and m[2] == x]
            if not monster:
                # there is a monster that shouldn't be attacked
                return None
            assert len(monster) == 1
            _, _, _, mon, _ = monster[0]
            dis = line_dis_from(agent, y, x)
            if dis > agent.character.get_range(launcher, ammo):
                return None
            if _spare_coaligned_unicorn(agent, mon):
                _note_spared_projectile(agent, mon, y, x, 'target')
                return None
            if dis in (1, 2):
                ret -= 5
            if dis == 1:
                ret -= 6
                if mon.mname == 'gas spore':  # only gas spore ?
                    ret -= 100
            # hypothesis: a gas spore's explosion (radius 1) that kills the pet costs -15 alignment
            # ("rumble of distant thunder"), after which every prayer fails and the character
            # starves (DT6A seed 1). Astra: kill spores from range only, away from pets.
            if mon.mname == 'gas spore' and (spore_blast_hits_friend(agent, y, x)
                                             or spore_self_blast_unsafe(agent, y, x)):
                return None
            # a miss, or the rest of a multishot volley, flies on past the target: never with a pet or a
            # peaceful behind it (two unseen games hit Minetown gnomes that way: the Watch killed them)
            by, bx = y, x
            # A conservative target bound must not shorten the protected
            # bystander check; shots can travel farther than a guaranteed reach.
            reach = agent.character.get_range_bounds(launcher, ammo)[1]
            for _ in range(max(reach - dis, 0)):
                by += dy
                bx += dx
                if not 0 <= by < agent.glyphs.shape[0] or not 0 <= bx < agent.glyphs.shape[1] or \
                        not agent.current_level().walkable[by, bx]:
                    break
                if agent.glyphs[by, bx] in G.PETS or \
                        (agent.glyphs[by, bx] in G.MONS and not any(m[1] == by and m[2] == bx for m in monsters)):
                    return None
                # Misses and remaining volley shots can pass the target.
                for m in monsters:
                    if m[1] == by and m[2] == bx and _spare_coaligned_unicorn(agent, m[3]):
                        _note_spared_projectile(agent, m[3], by, bx, 'bystander')
                        return None
                # (bug fix 2026-09-29) nor into a known shop: its shopkeeper may stand there unseen (dark shop, behind
                # the door) -- rep1 s90255 and rep2 s90876 angered and then killed their Dlvl-2 shopkeepers
                # (MURDER: Luck -2) right after ranged fights
                if agent.current_level().shop[by, bx]:
                    return None
            return ret, y, x, monster[0]


def get_next_states(agent, wand, y, x, dy, dx):
    if not inside(agent, y, x) or not agent.current_level().walkable[y, x]:
        can_bounce = wand.is_ray_wand()
        if not can_bounce:
            return []
        if dy == 0 or dx == 0:
            return [(y - dy, x - dx, -dy, -dx, 1.0, 1)]
        # zap.c:4265-4290: a side corridor permits a diagonal deflection
        # only when the square beyond it is beam-passable. Merely seeing
        # one open side invented a path around a closed corner, hiding the
        # actual reverse bounce into the hero. Retain reverse probability
        # even when one or both side deflections are possible.
        from ..glyph import SS
        from ..level import Level
        side1 = (y, x - dx)
        side2 = (y - dy, x)
        level = agent.current_level()
        room = ({SS.S_room, SS.S_darkroom, SS.S_grave, SS.S_throne,
                 SS.S_ice, SS.S_vodbridge, SS.S_hodbridge, SS.S_air, SS.S_cloud} |
                G.STAIR_UP | G.STAIR_DOWN |
                G.ALTAR | G.FOUNTAIN | G.SINK)
        def open_side(side, beyond):
            return (inside(agent, *side) and level.walkable[side] and
                    (level.objects[side] in room or
                     inside(agent, *beyond) and level.walkable[beyond]))
        directions = []
        if open_side(side1, (y + dy, x - dx)):
            directions.append((dy, -dx))
        if open_side(side2, (y - dy, x + dx)):
            directions.append((-dy, dx))
        if not directions:
            return [(y - dy, x - dx, -dy, -dx, 1.0, 1)]
        terrain = level.objects[y, x] if inside(agent, y, x) else -1
        bchance = (10 if terrain < 0 or terrain in G.STONE else
                   20 if level.dungeon_number == Level.GNOMISH_MINES and terrain in G.WALL else 75)
        reverse = 1 / bchance
        return ([(y - dy, x - dx, -dy, -dx, reverse, 1)] +
                [(y + ddy, x + ddx, ddy, ddx, (1 - reverse) / len(directions), 1)
                 for ddy, ddx in directions])
    return [(y + dy, x + dx, dy, dx, 1.0, 0)]


def _simulate_wand_path(agent, wand, monsters, y, x, dy, dx, range_left, hit_targets, probability):
    if range_left < 0:
        return

    for y, x, dy, dx, next_prob, range_penalty in get_next_states(agent, wand, y, x, dy, dx):
        branch_range = range_left - range_penalty
        monster = [m for m in monsters if m[1] == y and m[2] == x]
        if monster:
            assert len(monster) == 1
            monster = monster[0]
            # Immediate bhit bolts lose three additional range on a monster;
            # rays use the existing two-point estimate (zap.c:3406).
            branch_range -= 2 if wand.is_ray_wand() else 3
        elif inside(agent, y, x) and agent.glyphs[y, x] in G.PETS:
            monster = 'pet'
            # For each monster hit, range decreases by 2.
            branch_range -= 2
        elif inside(agent, y, x) and agent.glyphs[y, x] in G.MONS and (y, x) != (agent.blstats.y, agent.blstats.x):
            # a monster that isn't a known hostile: a peaceful (a lightning bolt at a wraith hit a watch
            # captain and the Watch killed the XL10)
            monster = 'peaceful'
            branch_range -= 2
        elif agent.blstats.y == y and agent.blstats.x == x:
            monster = 'self'
            branch_range -= 2
        else:
            monster = None

        hit_targets[(y, x, monster)] += probability * next_prob

        _simulate_wand_path(agent, wand, monsters, y, x, dy, dx, branch_range - 1,
                            hit_targets, probability * next_prob)


def simulate_wand_path(agent, wand, monsters, dy, dx):
    """ Returns list of tuples (y, x, hit_object, expected_hit_count).
    """
    y, x = agent.blstats.y, agent.blstats.x

    # TODO: random range left from 6 or 7 to 13
    hit_targets = defaultdict(int)
    # Striking's native random reach is 6..13. Score only its minimum reach;
    # the Sokoban safety guard separately checks the entire maximum path.
    reach = 13 if wand.is_ray_wand() else 5
    _simulate_wand_path(agent, wand, monsters, y, x, dy, dx, reach, hit_targets, 1.0)
    for (y, x, hit_object), expected_hit_count in hit_targets.items():
        yield y, x, hit_object, expected_hit_count


def get_potential_wand_usages(agent, monsters, dy, dx):
    ret = []
    if missiles_risk_the_watch(agent):
        return ret
    player_hp_ratio = agent.blstats.hitpoints / agent.blstats.max_hitpoints
    # TODO: also get items recursively from bags
    for item in agent.inventory.items:
        targeted_monsters = set()
        unsafe_spore_blast = False
        # Striking is immediate, not a bouncing ray. Previously absent from
        # ordinary combat and blanket-banned by the Sokoban emergency path.
        from ..level import Level
        from .wand_safety import safe_striking_path, striking_affects_species, elemental_ray_affects_species
        soko_striking = (agent.current_level().dungeon_number == Level.SOKOBAN and
                         item.is_unambiguous() and item.object.name == 'striking' and
                         safe_striking_path(agent, dy, dx))
        if not (item.is_offensive_usable_wand() or soko_striking) or agent.inventory.is_known_empty(item):
            continue
        priority = 0
        # print('--------------', dy, dx)
        for y, x, monster, p in simulate_wand_path(agent, item, monsters, dy, dx):
            # print(y, x, monster, p)
            if monster == 'pet':
                priority -= p * 20
            elif monster == 'peaceful':
                priority -= p * 200
            elif monster == 'self':
                priority -= p * 30
            elif monster is not None:
                _, y, x, mon, _ = monster
                if soko_striking and not striking_affects_species(mon):
                    continue
                if getattr(mon, 'mresists', None) is None:
                    seen = agent.__dict__.setdefault('_wand_unknown_species_logged', set())
                    key = agent.current_level().key()
                    if key not in seen:
                        seen.add(key)
                        agent.log('WAND unknown species: resistance unknown; retaining damage estimate')
                if not elemental_ray_affects_species(item, mon):
                    seen = agent.__dict__.setdefault('_wand_resist_logged', set())
                    key = (agent.current_level().key(), item.object.name, mon.mname)
                    if key not in seen:
                        seen.add(key)
                        agent.log(f'WAND damage reward excluded: {item.object.name} vs {mon.mname} (known immunity)')
                    continue
                if mon.mname == 'gas spore' and spore_self_blast_unsafe(agent, y, x) and p > 0:
                    unsafe_spore_blast = True
                if mon.mname in WEAK_MONSTERS:
                    priority += min(p, 1) * 1
                elif is_dangerous_monster(monster):
                    priority += p * 25
                else:
                    priority += min(p, 1) * 10
                targeted_monsters.add((y, x, monster))
        if targeted_monsters and not unsafe_spore_blast:
            # priority = priority * (1 - player_hp_ratio) - 10
            priority = priority - 15
            if jf_config.AT_ELBERETH_FIX:
                # a zap wipes nothing (zap.c has no u_wipe_engr); only hitting a monster the engraving scares
                # erases it (mon.c setmangry: 'You feel like a hypocrite')
                priority += min((elbereth_attack_penalty(agent, monsters, m) for _, _, m in targeted_monsters),
                                default=0)
            elif on_scaring_elbereth(agent, monsters):
                priority -= 100
            ret.append((priority, ('zap', dy, dx, item, targeted_monsters)))
    return ret


def at_ignorer_adjacent(agent, monsters):
    """AT_ELBERETH_FIX: a monster that melees through Elbereth stands next to us (@ humans and elves, minotaurs;
    an unseen attacker that hurt us on an intact Elbereth). Then waiting on the engraving only hands it free hits:
    base4-jf16 s4 stood 5 turns in its dig pit on Elbereth while two Green-elves took it from 65 to 12 HP -- the
    Elbereth penalty on every attack (-100) left 'wait' as fight2's best action. Attacking it doesn't cost the
    engraving's protection against it (it has none), and kills it."""
    if not jf_config.AT_ELBERETH_FIX:
        return False
    dive = agent.global_logic.dive
    y0, x0 = agent.blstats.y, agent.blstats.x
    return any(adjacent((m[1], m[2]), (y0, x0)) and dive._melee_ignores_elbereth(m[3]) for m in monsters)


def on_scaring_elbereth(agent, monsters):
    """Standing on an Elbereth that actually protects us (see at_ignorer_adjacent)."""
    return agent.inventory.engraving_below_me.lower() == 'elbereth' and not at_ignorer_adjacent(agent, monsters)


def elbereth_attack_penalty(agent, monsters, target):
    """The -100 fight2 puts on attacking from an Elbereth square. Every attack wipes letters off the engraving
    (uhitm.c attack -> u_wipe_engr(3); dothrow.c u_wipe_engr(2)), so it is right against the monsters the
    engraving holds off, but not against one it doesn't (AT_ELBERETH_FIX): that one gets hit, and the Elbereth
    is written again once it is dead (DIG_ESCAPE, fight2's elbereth action)."""
    if agent.inventory.engraving_below_me.lower() != 'elbereth':
        return 0
    if jf_config.AT_ELBERETH_FIX and target is not None and \
            agent.global_logic.dive._melee_ignores_elbereth(target[3]):
        return 0
    return -100


def focus_ignorer(agent, mon):
    """AT_ELBERETH_FIX + AT_FOCUS: hit the monster that ignores Elbereth first while an Elbereth could hold off the
    rest (on one already, or able to write one; not in Gehennom, not blind). The first swing at it smudges the
    engraving, and fight2 then turned on the crowd: harness Big Room seeds 16 and 37 hit a yeti, a jaguar, a hill
    orc and a red naga with the Woodland-/Green-elf still alive, which kept the dig out off (an adjacent ignorer
    stops it) until the XL7 was down to 3-11 HP. With the ignorer dead the dig out writes Elbereth and digs on."""
    if not jf_config.AT_ELBERETH_FIX or not jf_config.AT_FOCUS or in_gehennom(agent) or agent.character.prop.blind:
        return False
    if not agent.global_logic.dive._melee_ignores_elbereth(mon):
        return False
    return agent.inventory.engraving_below_me.lower() == 'elbereth' or agent.can_engrave()


def in_gehennom(agent):
    """monmove.c onscary(): Elbereth scares nothing in Gehennom (Inhell); engraving it there only hands out a
    free hit, and waiting on it is standing still under attack."""
    return jf_config.GEHENNOM_DIVE and agent.current_level().dungeon_number == 1


def _sleep_bite_ward(agent, monsters):
    from ..command_protocol import at_command_boundary
    from escalation import has_ranged_attack

    bl = agent.blstats
    level = agent.current_level()
    if (level.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES)
            or bl.prop_mask or agent.character.prop.polymorph or bl.hunger_state >= Hunger.FAINTING
            or agent.character.observed_passive_intrinsics.get('sleep resistance')
            or agent.in_atom_operation or not at_command_boundary(agent) or agent.elbereth_blocked()
            or bl.time - getattr(agent, '_sleep_bite_ward_turns', {}).get(level.key(), -999) < 12):
        return False

    threats = [(max(abs(y - bl.y), abs(x - bl.x)), mon) for _, y, x, mon, _ in monsters]
    nearby = [mon for distance, mon in threats if distance <= 2 and has_active_attack(mon)]
    # monst.c:475–480 and mhitu.c:1104–1113. Losing the next actions to a
    # sleep bite can expose even a healthy hero to the other attacker.
    if len(nearby) < 2 or not any(mon.mname == 'homunculus' for mon in nearby):
        return False
    dive = agent.global_logic.dive
    return (not dive.shot_recently() and not any(dive._ignores_elbereth(mon) for mon in nearby)
            and not any(distance <= 6 and has_ranged_attack(mon.mname) for distance, mon in threats))


def should_ward_before_poison_melee(agent, target):
    """Reconsider a selected melee swing after taking damage in mixed combat."""
    from ..command_protocol import at_command_boundary
    from escalation import has_ranged_attack

    bl = agent.blstats
    level = agent.current_level()
    if (level.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES)
            or bl.prop_mask or bl.hunger_state >= Hunger.FAINTING
            or not agent._hurt_recently(1) or agent.character.observed_passive_intrinsics.get('poison resistance')
            or bl.time - getattr(agent, '_poison_contact_ward_turn', -999) < 12
            or agent.in_atom_operation or not at_command_boundary(agent)
            or agent.inventory.engraving_below_me.lower() == 'elbereth'
            or agent.elbereth_blocked() or _engrave_step_needed(agent) or not agent.can_engrave()):
        return False
    monsters = agent.get_visible_monsters()
    if not any((y, x) == target and bl.hitpoints <= 2 * poison_contact_damage(mon.mname)
               for _, y, x, mon, _ in monsters):
        return False
    threats = [(max(abs(y - bl.y), abs(x - bl.x)), mon)
               for _, y, x, mon, _ in monsters if has_active_attack(mon)]
    nearby = [mon for distance, mon in threats if distance <= 3]
    dive = agent.global_logic.dive
    return (len(nearby) >= 2 and not dive.shot_recently()
            and not any(dive._ignores_elbereth(mon) for mon in nearby)
            and not any(distance <= 6 and has_ranged_attack(mon.mname) for distance, mon in threats))


def should_ward_at_fast_contact(agent, action):
    """Prepare a ward before the first melee swing when a fast threat closes."""
    from ..command_protocol import at_command_boundary
    from ..dive_logic import ELBERETH_REST_BELOW
    from escalation import has_ranged_attack

    previous = getattr(agent, '_fast_contact_move', None)
    agent._fast_contact_move = None
    bl = agent.blstats
    level = agent.current_level().key()
    dive = agent.global_logic.dive
    if (action[0] not in ('move', 'melee') or level[0] not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES)
            or bl.hitpoints >= ELBERETH_REST_BELOW * bl.max_hitpoints or bl.hunger_state >= Hunger.WEAK
            or bl.prop_mask or agent.in_atom_operation or not at_command_boundary(agent) or dive.shot_recently()):
        return False
    enemies = dive._near_hostiles(radius=4)
    if len(enemies) != 1:
        return False
    enemy, = enemies
    _, y, x, mon, _ = enemy
    if (not has_active_attack(mon) or not is_monster_faster(agent, enemy)
            or has_ranged_attack(mon.mname) or dive._ignores_elbereth(mon)):
        return False
    distance = max(abs(y - bl.y), abs(x - bl.x))
    target = (bl.y + action[1], bl.x + action[2])
    # mon.c:639–672: a fast monster can close and still have an attack.
    # Remember the selected step only until the next combat action.
    if action[0] == 'move' and distance > 1:
        agent._fast_contact_move = (level, bl.time, target, bl.hitpoints, mon.mname)
        return False
    if action[0] != 'melee' or distance != 1 or target != (y, x) or previous is None:
        return False
    prior_level, turn, landing, hp, species = previous
    return (level == prior_level and bl.time == turn + 1 and (bl.y, bl.x) == landing
            and hp <= bl.hitpoints and species == mon.mname and agent.inventory.engraving_below_me == ''
            and not agent.elbereth_blocked() and agent.can_engrave())


def use_sokoban_marker_contact_ward(agent, action):
    """Break fast contact once, then keep the verified ward through the fight's next moves."""
    from escalation import has_ranged_attack
    from ..command_protocol import at_command_boundary

    bl = agent.blstats
    level = agent.current_level().key()
    pos = (bl.y, bl.x)
    dive = agent.global_logic.dive
    ward = getattr(agent, '_sokoban_marker_contact_ward', None)
    if level != (Level.SOKOBAN, 1) or ward is False:
        return False
    safe = (not bl.prop_mask and bl.hunger_state < Hunger.WEAK and not agent.in_atom_operation
            and at_command_boundary(agent) and not dive.shot_recently())
    threats = []
    if safe:
        threats = [(max(abs(y - bl.y), abs(x - bl.x)), y, x, mon)
                   for _, y, x, mon, _ in agent.get_visible_monsters() if has_active_attack(mon)]
        safe = not any((distance <= 3 and dive._ignores_elbereth(mon))
                       or (distance <= 6 and has_ranged_attack(mon.mname))
                       for distance, _, _, mon in threats)
    engraving = (agent.inventory.engraving_below_me or '').lower()
    if ward is not None:
        site, until, hp, remaining = ward
        agent._sokoban_marker_contact_ward = False
        if (safe and pos == site and bl.time < until and bl.hitpoints >= hp
                and engraving == 'elbereth' and remaining):
            agent._sokoban_marker_contact_ward = (site, until, hp, remaining - 1)
            agent.log(f'SOKO marker contact ward holding at T{bl.time}')
            agent.search()
            return True
        return False

    if not safe or action[0] != 'melee' or engraving or agent.elbereth_blocked():
        return False
    target = (bl.y + action[1], bl.x + action[2])
    # mhitu.c:711–724 requires contact for explosions and engulfing attacks.
    if not any(distance == 1 and (y, x) == target and mon.mmove > 12
               and has_engulf_or_contact_blast(mon.mname) for distance, y, x, mon in threats):
        return False
    if not agent.can_engrave() or agent._elbereth_wand() is not None or agent._elbereth_marker() is None:
        return False
    agent._sokoban_marker_contact_ward = False
    agent.log(f'SOKO marker contact ward writing at T{bl.time}')
    agent.engrave('Elbereth', retry=False)
    if (agent.inventory.engraving_below_me or '').lower() == 'elbereth':
        agent._sokoban_marker_contact_ward = (pos, bl.time + 7, bl.hitpoints, 6)
    return True


def elbereth_action(agent, monsters):
    if agent.avoids_elbereth_writing():
        return []
    if jf_config.DECISION1_FAILED_WARD_HANDOFF or jf_config.DECISION1_WARD_CAP_PRAYER_HANDOFF:
        b = agent.blstats
        site = agent.current_level().key(), b.y, b.x
        if getattr(agent, '_failed_fight_ward', None) == (site, b.time):
            return []
    if agent.inventory.engraving_below_me.lower() == 'elbereth':
        return []
    if in_gehennom(agent):
        return []
    step = _engrave_step_needed(agent)
    if not agent.can_engrave() and not step:
        return []
    if jf_config.DECISION1_SLEEP_BITE_WARD and not step and _sleep_bite_ward(agent, monsters):
        return [(100, ('elbereth', 'sleep_bite'))]
    adj_monsters_count = 0
    dive = agent.global_logic.dive
    for monster in monsters:
        _, my, mx, mon, _ = monster
        if mon.mname in ONLY_RANGED_SLOW_MONSTERS:
            continue
        if not adjacent((my, mx), (agent.blstats.y, agent.blstats.x)):
            continue
        if jf_config.AT_ELBERETH_FIX and dive._melee_ignores_elbereth(mon):
            continue   # the engraving doesn't hold it off: writing it only hands it a free hit
        multiplier = np.clip(20 / agent.blstats.hitpoints, 1.0, 1.5)
        if is_monster_faster(agent, monster):
            multiplier *= 2
        if mon in WEAK_MONSTERS:
            adj_monsters_count += 0.1 * multiplier
            continue
        adj_monsters_count += 1 * multiplier
        if is_dangerous_monster(monster):
            adj_monsters_count += 2 * multiplier

    player_hp_ratio = (agent.blstats.hitpoints / agent.blstats.max_hitpoints) ** 0.5
    if agent.blstats.hitpoints < 30 and adj_monsters_count > 0:
        pri = -15 + 20 * adj_monsters_count * (1 - player_hp_ratio)
        if step:
            sq = _engravable_neighbour(agent, monsters)
            if sq:
                agent.log(f'ELBSTEP cannot engrave at {(agent.blstats.y, agent.blstats.x)}: stepping to {sq}')
            return [(pri - 5, ('move', sq[0] - agent.blstats.y, sq[1] - agent.blstats.x))] if sq else []
        return [(pri, ('elbereth',))]
    return []


_NO_ENGRAVE = frozenset.union(G.STAIR_UP, G.STAIR_DOWN, G.ALTAR, G.FOUNTAIN, G.SINK)


def _engrave_step_needed(agent):
    """(bundle 6, borrow audit: BotHack mainbot.clj:1094-1105) ELB_STEP_ENGRAVE: this square can't take an engraving
    (the game refused here, or stairs/altar/fountain/sink) -- the Elbereth rule returned nothing and the bot fought on."""
    if not jf_config.ELB_STEP_ENGRAVE or agent.character.prop.polymorph or agent.hands_welded():
        return False
    bl = agent.blstats
    if (bl.y, bl.x) == agent._forbidden_engrave_position:
        return True
    try:
        return bool(utils.isin(agent.current_level().objects[bl.y:bl.y + 1, bl.x:bl.x + 1], _NO_ENGRAVE).any())
    except Exception:  # noqa: BLE001
        return False


def _engravable_neighbour(agent, monsters):
    """a free floor/corridor neighbour (no door, feature, trap or monster) touching fewer Elbereth-respecting hostiles"""
    bl, level = agent.blstats, agent.current_level()
    dive = agent.global_logic.dive
    hostile = [(m[1], m[2]) for m in monsters if m[3].mname not in ONLY_RANGED_SLOW_MONSTERS and
               not dive._melee_ignores_elbereth(m[3])]
    here = sum(adjacent(h, (bl.y, bl.x)) for h in hostile)
    best = None
    for dy, dx in product([-1, 0, 1], [-1, 0, 1]):
        y, x = bl.y + dy, bl.x + dx
        if (dy, dx) == (0, 0) or not (0 <= y < level.walkable.shape[0] and 0 <= x < level.walkable.shape[1]):
            continue
        if not level.walkable[y, x] or agent.monster_tracker.monster_mask[y, x] or \
                (y, x) == agent._forbidden_engrave_position:
            continue
        cell = level.objects[y:y + 1, x:x + 1]
        if utils.isin(cell, _NO_ENGRAVE).any() or utils.isin(cell, G.DOORS).any() or \
                utils.isin(cell, G.TRAPS).any():
            continue
        if dy and dx and utils.isin(level.objects[bl.y:bl.y + 1, bl.x:bl.x + 1], G.DOORS).any():
            continue
        n = sum(adjacent(h, (y, x)) for h in hostile)
        if n < here and (best is None or n < best[0]):
            best = (n, y, x)
    return best[1:] if best else None


def wait_action(agent, monsters):
    # RANGED_ON_ELB: no waiting on Elbereth while something shoots at us (it only stops melee)
    if agent.global_logic.dive.shot_recently():
        return []
    if on_scaring_elbereth(agent, monsters) and not in_gehennom(agent):
        player_hp_ratio = agent.blstats.hitpoints / agent.blstats.max_hitpoints
        priority = 30 - player_hp_ratio * 40
        return [(priority, ('wait',))]
    return []


def should_ward_before_soko_pickup(agent, monsters):
    """Spend the optional pickup turn on cover when fast melee is closing."""
    import escalation

    bl, prop = agent.blstats, agent.character.prop
    if (agent.current_level().dungeon_number != Level.SOKOBAN or 2 * bl.hitpoints >= bl.max_hitpoints
            or bl.carrying_capacity or bl.hunger_state >= Hunger.WEAK or prop.blind or prop.hallu
            or prop.confusion or prop.stun or prop.polymorph or not agent._hurt_recently(8)):
        return False
    dive = agent.global_logic.dive
    if dive.shot_recently():
        return False
    threats = [(max(abs(bl.y - y), abs(bl.x - x)), mon) for _, y, x, mon, _ in monsters
               if has_active_attack(mon)]
    threats = [(distance, mon) for distance, mon in threats if distance <= 7]
    if any(dive._ignores_elbereth(mon) or escalation.has_ranged_attack(mon.mname) for _, mon in threats):
        return False
    # allmain.c:115-144, mon.c:774-779: a fast monster can move twice
    # between hero actions. onscary (monmove.c:164-184) can repel it.
    if not any(distance <= 2 and mon.mmove > 12 for distance, mon in threats):
        return False
    return ((agent.inventory.engraving_below_me or '').lower() != 'elbereth'
            and all(distance > 1 for distance, _ in threats) and agent.can_engrave()
            and not agent.elbereth_blocked())


def get_available_actions(agent, monsters):
    actions = []

    # melee attack actions
    for monster in monsters:
        _, y, x, mon, _ = monster
        if adjacent((y, x), (agent.blstats.y, agent.blstats.x)):
            if mon.mname == 'gas spore' and spore_self_blast_unsafe(agent, y, x):
                signature = (int(agent.blstats.time) // 25, int(y), int(x))
                if getattr(agent, '_spore_self_veto_note', None) != signature:
                    agent._spore_self_veto_note = signature
                    agent.log(f'SPORE_SELF_BLAST veto at {(int(y), int(x))} hp={int(agent.blstats.hitpoints)}')
                continue  # A score penalty can still win when cornered or forced to attack.
            priority = melee_monster_priority(agent, monsters, monster)
            priority += elbereth_attack_penalty(agent, monsters, monster)
            if focus_ignorer(agent, mon):
                priority += jf_config.AT_FOCUS
            dy = y - agent.blstats.y
            dx = x - agent.blstats.x
            # hypothesis: refusing all bare contact with cockatrices prevents
            # instant petrification, while leaving ranged attacks and retreat
            # available to both armed and unarmed characters.
            bare_handed = agent.inventory.items.main_hand is None
            bare_hands = agent.inventory.items.gloves is None
            bare_feet = agent.inventory.items.boots is None
            if ord(mon.mlet) == MON.S_COCKATRICE and bare_handed and bare_hands:
                if not bare_feet:
                    actions.append((priority, ('kick', dy, dx)))
            else:
                actions.append((priority, ('melee', dy, dx)))

    # ranged attack actions
    for dy, dx in product([-1, 0, 1], [-1, 0, 1]):
        if dy != 0 or dx != 0:
            ranged_pr = ranged_priority(agent, dy, dx, monsters)
            if ranged_pr is not None:
                pri, y, x, monster = ranged_pr
                pri += elbereth_attack_penalty(agent, monsters, monster)
                if all(monster[3].mname in ONLY_RANGED_SLOW_MONSTERS for monster in monsters):
                    pri += 10
                actions.append((pri, ('ranged', dy, dx)))

            actions.extend(get_potential_wand_usages(agent, monsters, dy, dx))

    # hack.c:2659-2675, pickup.c:685-711: an attempted pickup can spend the action.
    # Keep that action available for defense after damage at critical HP.
    critical_contact = (jf_config.SOKO_WARD_BEFORE_PICKUP and agent.current_level().dungeon_number == Level.SOKOBAN
                        and agent._critically_low_hp() and agent._hurt_recently(2))
    to_pickup = [] if critical_contact else decide_what_to_pickup(agent)
    if to_pickup:
        actions.append((15, ('pickup', to_pickup)))

    actions.extend(elbereth_action(agent, monsters))
    actions.extend(wait_action(agent, monsters))
    actions.extend(bait_action(agent, monsters))

    return actions


def bait_action(agent, monsters):
    """(bundle 6, borrow audit: BotHack mainbot.clj bait) BAIT_WAIT: no hostile adjacent and one at distance 2 that walks
    up to melee -> wait for it (it closes, we get the first hit) instead of stepping in and giving it the first swing.
    Every square within 2 of a monster scored the same, so the bot stepped adjacent on list order. Not vs breath/spit/
    gaze/spell users, not with a launcher, not while being shot at; at most 3 waits per monster square; skipped 1 turn
    in 10 (BotHack) so a monster that holds still can't stall us."""
    if not jf_config.BAIT_WAIT:
        return []
    bl = agent.blstats
    if bl.time % 10 == 0 or wielding_ranged_weapon(agent) or agent.global_logic.dive.shot_recently():
        return []
    if any(adjacent((m[1], m[2]), (bl.y, bl.x)) for m in monsters):
        return []
    for _, y, x, mon, _ in monsters:
        if max(abs(y - bl.y), abs(x - bl.x)) != 2 or getattr(mon, 'mmove', 0) <= 0:
            continue
        if mon.mname in ONLY_RANGED_SLOW_MONSTERS or mon.mname in EXPLODING_MONSTERS:
            continue
        import escalation
        if escalation.has_ranged_attack(mon.mname):
            continue
        key = (bl.y, bl.x, y, x)
        last = getattr(agent, '_bait_last', None)
        n = last[1] + 1 if last and last[0] == key else 1
        if n > 3:
            continue
        agent._bait_last = (key, n)
        if n == 1:
            agent.log(f'BAIT wait for {mon.mname} at distance 2')
        return [(0.5, ('bait',))]
    return []


def decide_what_to_pickup(agent):
    # Do not undo food-access unloading by collecting the dropped ammunition.
    # Strained (3) is the last eating-capable band; Overtaxed (4) blocks eating
    # (eat.c:2458, hack.c:3131-3140). At this boundary, use carried food before
    # acquiring more combat loot. Resume normal pickup once the load eases.
    if agent.blstats.carrying_capacity >= 3 and agent.blstats.hunger_state >= Hunger.HUNGRY and \
            agent.edible_carried_food():
        if not getattr(agent, '_food_pickup_paused', False):
            agent.log('FOOD combat pickup deferred: carried meal and native load at eating boundary')
        agent._food_pickup_paused = True
        return []
    agent._food_pickup_paused = False
    # never a shop's goods: an unseen game picked up a for-sale dagger (Grimtooth), threw it, owed 2204
    # zorkmids and was killed by the shopkeeper
    projectiles_below_me = [i for i in agent.inventory.items_below_me
                            if (i.is_thrown_projectile() or i.is_fired_projectile()) and
                            i.shop_status == Item.NOT_SHOP]
    my_launcher, ammo = agent.inventory.get_best_ranged_set(additional_ammo=[i for i in projectiles_below_me])
    to_pickup = []
    for item in agent.inventory.items_below_me:
        if item.shop_status != Item.NOT_SHOP:
            continue
        if item.is_thrown_projectile() or (my_launcher is not None and item.is_fired_projectile(launcher=my_launcher)):
            to_pickup.append(item)
    return to_pickup


def goto_action(agent, priority, monsters):
    if not monsters:
        return []  # no pursuit target after a fight ends; normal strategy resumes
    values = []
    walkable = agent.current_level().walkable
    for dy, dx in [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]:
        y, x = agent.blstats.y - dy, agent.blstats.x - dx
        if not 0 <= y < walkable.shape[0] or not 0 <= x < walkable.shape[1]:
            continue
        if not np.isnan(priority[y, x]):
            values.append(priority[y, x])
    if len(set(values)) > 1:
        return []

    for monster in monsters:
        _, my, mx, mon, _ = monster
        if not adjacent((agent.blstats.y, agent.blstats.x), (my, mx)):
            # and not mon.mname in ONLY_RANGED_SLOW_MONSTERS:
            return [(1, ('go_to', my, mx))]
    # every monster adjacent and nothing to do (e.g. no weapon known): fight2 falls back to moving/waiting
    return []


def get_corridors_priority_map(walkable):
    k = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
    wall_count = signal.convolve2d((~walkable).astype(int), k, boundary='symm', mode='same')
    corridor_mask = (wall_count == 6).astype(int)
    corridor_mask[~walkable] = 0
    corridor_dilated = signal.convolve2d(corridor_mask.astype(int), k, boundary='symm', mode='same')
    return corridor_mask + corridor_dilated >= 1


def get_priorities(agent, monsters=None):
    """ Returns a pair (move priority heatmap, other actions (with priorities) list) """
    walkable = agent.current_level().walkable
    priority = np.zeros(walkable.shape, dtype=float)
    # without the monsters a stalled fight let go of (jf_config.FIGHT_STALL_TURNS)
    if monsters is None:
        monsters = agent.fight_monsters()
    # Share one current filtered threat snapshot with fight2. A second query
    # must not silently disagree with the caller's decision to retain combat.
    # (2026-10-09, priority redesign step 2) OUTLOOK_POSITION: when the group within 3 would beat us (agent.fight_outlook
    # on all of them at once), don't walk up to it and prefer corridor squares, so they come one at a time
    losing_group = False
    if jf_config.OUTLOOK_POSITION and jf_config.FIGHT_OUTLOOK_BELOW is not None:
        near = [m for m in monsters if max(abs(m[1] - agent.blstats.y), abs(m[2] - agent.blstats.x)) <= 3]
        if len(near) >= 2:
            o = agent.fight_outlook(near)
            losing_group = o is not None and o < jf_config.FIGHT_OUTLOOK_BELOW
            if losing_group and getattr(agent, '_outlook_pos_logged', None) != agent.blstats.time // 20:
                agent._outlook_pos_logged = agent.blstats.time // 20
                agent.log(f'OUTLOOK_POSITION group of {len(near)} predicted end HP {o:.2f}: holding, corridors preferred')
    for m in monsters:
        if not losing_group:
            draw_monster_priority_positive(agent, m, priority, walkable)
    for m in monsters:
        draw_monster_priority_negative(agent, m, priority, walkable)
    priority[~walkable] = float('nan')
    if losing_group:
        priority += 3.0 * get_corridors_priority_map(walkable)

    # TODO: figure out how to use corridors priority so that it improves the score
    # if len([m for m in monsters if m[3].mname not in chain(ONLY_RANGED_SLOW_MONSTERS, WEAK_MONSTERS)]) >= 4:
    #     priority += get_corridors_priority_map(walkable)
    # for _, _, _, mon, _ in monsters:
    #     if ord(mon.mlet) == MON.S_ANT:
    #         priority += 3.0 * get_corridors_priority_map(walkable)
    #         break

    # use relative priority to te current position
    priority -= priority[agent.blstats.y, agent.blstats.x]

    actions = get_available_actions(agent, monsters)
    if not any(a[1][0] in ('melee', 'kick', 'ranged') for a in actions):
        actions.extend(goto_action(agent, priority, monsters))
    return priority, actions


def get_move_actions(agent, dis, move_priority_heatmap):
    """ Returns list of tuples (priority, ('move', dy, dx)) """
    ret = []
    for dy, dx in [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]:
        y, x = agent.blstats.y + dy, agent.blstats.x + dx
        if not 0 <= y < dis.shape[0] or not 0 <= x < dis.shape[1]:
            continue
        if not dis[y, x] == 1:
            continue
        # a monster left out of the fight (the Valley's graveyard sleepers, VALLEY_GRAVE_FILTER) still occupies its
        # square: moving there panics ('Monster on a next tile') in a loop
        if in_gehennom(agent) and agent.monster_tracker.monster_mask[y, x]:
            continue

        if not np.isnan(move_priority_heatmap[y, x]):
            ret.append((move_priority_heatmap[y, x], ('move', dy, dx)))
    return ret


def fast_melee_spacing(agent, monsters, actions, approach):
    """Choose a separating step and indicate when to end the current fight."""
    from escalation import has_ranged_attack
    from ..command_protocol import at_command_boundary

    bl = agent.blstats
    if (bl.dungeon_number != Level.DUNGEONS_OF_DOOM or bl.depth > 8
            or bl.hitpoints >= bl.max_hitpoints or bl.experience_level >= 7
            or bl.prop_mask or bl.carrying_capacity or agent.in_atom_operation
            or 'intrinsic speed (Fast)' in agent.character.known_passive_intrinsics()
            or not at_command_boundary(agent) or agent.global_logic.dive.shot_recently()
            or any(action[0] != 'move' for _, action in actions)):
        return None

    hero = (bl.y, bl.x)

    def gap(point, threat):
        return max(abs(point[0] - threat[1]), abs(point[1] - threat[2]))

    threats = [m for m in monsters if gap(hero, m) <= 6 and m[3].mmove > 0
               and has_active_attack(m[3]) and not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
    if any(has_ranged_attack(m[3].mname) for m in threats):
        return None
    destination = (bl.y + approach[1], bl.x + approach[2])
    if len(threats) == 1:
        # mon.c:639–672,774–779. A speed-24 pursuer can spend two
        # actions per normal hero turn. Avoid stepping straight into contact.
        enemy, = threats
        if (enemy[3].mmove < 24 or gap(hero, enemy) != 2 or gap(destination, enemy) != 1
                or (agent.inventory.engraving_below_me or '').lower() == 'elbereth'):
            return None
        closing = [enemy]
    else:
        closing = [m for m in threats if m[3].mmove > 12 and is_dangerous_monster(m)
                   and 3 <= gap(hero, m) <= 5 and gap(destination, m) < gap(hero, m)]
    if not closing:
        return None

    # allmain.c:93-119 and mon.c:774-779 spend and replenish movement points.
    # Use species speed and geometric distance as a relative estimate only.
    def time_to_contact(point):
        return min((gap(point, m) - 1) / m[3].mmove for m in threats)

    level = agent.current_level()
    walking = agent.walking_bfs()
    best_time = time_to_contact(destination)
    alternatives = []
    for priority, action in actions:
        target = (bl.y + action[1], bl.x + action[2])
        if (walking[target] != 1 or not level.was_on[target] or level.objects[target] in G.TRAPS
                or level.shop[target] or level.shop_interior[target] or agent.monster_tracker.monster_mask[target]
                or any(gap(target, m) < 3 for m in threats)
                or any(gap(target, m) <= gap(hero, m) for m in closing)):
            continue
        delay = time_to_contact(target)
        if delay > best_time:
            alternatives.append((delay, priority, action))
    if not alternatives or jf_config.FIGHT_OUTLOOK_BELOW is None:
        return None
    outlook = agent.fight_outlook(monsters=threats)
    if outlook is None or outlook >= jf_config.FIGHT_OUTLOOK_BELOW:
        return None
    _, priority, action = max(alternatives, key=lambda candidate: candidate[:2])
    agent.log(f'FIGHT spacing from fast melee: {approach[1:]} -> {action[1:]} at outlook {outlook:.3f}')
    return priority, action, len(threats) == 1


def _soko_reserve_holds(agent):
    """(2026-09-30) SOKO_AMMO_RESERVE: until Sokoban is done, keep the last few thrown missiles for it -- a monster pinned
    behind a boulder can only be reached by a throw (zap.c bhit: objects pass boulders), and dev48 lost 7 of 15
    Sokoban levels to pinned monsters with nothing left to throw. Spend this reserve on Sokoban's top;
    on lower floors and outside the branch, below half HP we throw anyway."""
    gl = agent.global_logic
    from ..global_logic import Milestone
    from ..level import Level
    # Preserve ammunition for lower-floor blockers, then spend it in the top
    # floor's prize fight. Keeping it until the prize suppressed those shots
    # until HP fell below half. Best/wielded melee exclusions remain intact.
    if jf_config.SOKO_TOP_AMMO_USE and agent.current_level().key() == (Level.SOKOBAN, 1):
        return False
    if gl.milestone > Milestone.SOLVE_SOKOBAN or getattr(agent, '_soko_prize_logged', False):
        return False
    bl = agent.blstats
    if bl.hitpoints < 0.5 * bl.max_hitpoints:
        return False
    n = sum(i.count for i in agent.inventory.items if i.is_thrown_projectile())
    return n <= jf_config.SOKO_AMMO_RESERVE


def preserve_critical_elbereth(agent, *, losing=False):
    """Reuse the emergency hold policy before a separate item-use owner attacks.

    mon.c:2895-2913 removes Elbereth on hostile attacks, including missed zaps.
    Retain the hold while the existing fight outlook still reports losing, even
    after crossing the prayer critical-HP threshold. No claim of protection
    from unknown/unobserved attackers or recent damage.
    """
    from ..level import Level
    if (not jf_config.ITEM_USE_CRITICAL_ELBERETH or not jf_config.LR_TRUST_ELBERETH
            or agent.current_level().dungeon_number not in (Level.DUNGEONS_OF_DOOM,Level.SOKOBAN)
            or agent.character.prop.blind or agent.character.prop.hallu
            or not (agent._critically_low_hp() or losing)
            or (agent.inventory.engraving_below_me or '').lower()!='elbereth'):
        return False
    dive=agent.global_logic.dive
    recent=[(t,hp) for t,hp in dive._hp_history if t>=agent.blstats.time-2]
    if len({t for t,_ in recent})<2 or agent._hurt_recently(2):
        return False
    close=dive._near_hostiles(radius=3)
    return bool(close) and not any(dive._ignores_elbereth(m[3]) for m in close)
