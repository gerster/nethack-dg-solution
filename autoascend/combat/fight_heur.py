from collections import defaultdict
from itertools import product

import nle.nethack as nh
import numpy as np
from scipy import signal

from ..glyph import G, MON, Hunger
from .. import jf_config, utils
from ..item import Item
from ..level import Level
from ..utils import adjacent
from .monster_utils import is_monster_faster, is_dangerous_monster, \
    ONLY_RANGED_SLOW_MONSTERS, EXPLODING_MONSTERS, WEAK_MONSTERS, PASSIVE_MELEE_WORST, \
    consider_melee_only_ranged_if_hp_full
from .movement_priority import draw_monster_priority_positive, draw_monster_priority_negative
from .utils import wielding_ranged_weapon, line_dis_from, inside
from .wand_safety import safe_striking_path, striking_affects_species, elemental_ray_affects_species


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


def _is_cockatrice_corpse_wielder(agent, mon):
    """True when public messages observed this monster species wielding a cockatrice/chickatrice
    corpse on the current Sokoban floor (mhitu.c:2180 instant petrification on melee hit)."""
    if not jf_config.SOKO_GEAR_AND_COCKATRICE_V1:
        return False
    cw = getattr(agent, '_c_corpse_wielder', None)
    if cw is None:
        return False
    lv_key, mname, until_t = cw
    if agent.current_level().key() != lv_key or int(agent.blstats.time) > until_t:
        return False
    return getattr(mon, 'mname', '') == mname


def melee_monster_priority(agent, monsters, monster):
    _, y, x, mon, _ = monster
    ret = 1
    if agent.blstats.hitpoints > 8 or is_monster_faster(agent, monster):
        ret += 15
    if _is_cockatrice_corpse_wielder(agent, mon):
        return ret - 150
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
    lv_key = agent.current_level().key()
    mt_lv = getattr(gl, 'minetown_level', None)
    if mt_lv is not None and lv_key == mt_lv:
        return True
    step = getattr(agent, 'step_count', None)
    if step is not None:
        key = (step, id(agent.glyphs), lv_key, mt_lv)
        cache = getattr(agent, '_watch_risk_cache', None)
        if cache is not None and cache[0] == key:
            return cache[1]
        res = bool(utils.any_in(agent.glyphs, WATCH_GLYPHS))
        agent._watch_risk_cache = (key, res)
        return res
    glyphs = getattr(agent, 'glyphs', None)
    if glyphs is None:
        return False
    return utils.any_in(glyphs, WATCH_GLYPHS)


def permitted_ranged_set(agent):
    """Current equipment/policy permission, not a clear shot or future command.

    Movement and combat admission must not pursue a shot that this same
    selector refuses. In particular, reserving missiles does not make them
    spendable just because get_ranged_combinations lists them.
    """
    in_cycle = getattr(agent, '_in_update_cycle', False)
    cid = getattr(agent, '_update_cycle_id', 0) if in_cycle else 0
    if cid and getattr(agent, '_perm_ranged_cid', -1) == cid:
        return agent._perm_ranged_val
    if missiles_risk_the_watch(agent):
        res = (None, None)
    elif agent.character.prop.hallu:
        res = (None, None)
    else:
        launcher, ammo = agent.inventory.get_best_ranged_set()
        if ammo is None:
            res = (None, None)
        elif jf_config.SOKO_AMMO_RESERVE and launcher is None and _soko_reserve_holds(agent):
            res = (None, None)
        else:
            res = (launcher, ammo)
    if cid:
        agent._perm_ranged_cid = cid
        agent._perm_ranged_val = res
    return res


def ranged_planning_available(agent):
    """Shared readiness bridge, with an explicit legacy evaluation control."""
    value = jf_config.RANGED_PLANNING_PERMISSION
    if type(value) is not bool:
        raise ValueError('Invalid ranged planning permission flag')
    permitted = permitted_ranged_set(agent)[1] is not None
    if value and permitted:
        return True
    if value and not permitted and getattr(agent, '_env_fast_train', False):
        return False
    nominal = agent.inventory.get_ranged_combinations()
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


def ranged_priority(agent, dy, dx, monsters, _ranged_set=None):
    launcher, ammo = permitted_ranged_set(agent) if _ranged_set is None else _ranged_set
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
            if _is_cockatrice_corpse_wielder(agent, mon) and dis >= 2:
                ret += 12
            _v23 = bool(jf_config.COMBAT_WAND_BOOST_V2 or jf_config.COMBAT_WAND_BOOST_V3)
            _v3_ranged = (
                jf_config.COMBAT_WAND_BOOST_V3 and (
                    getattr(mon, 'mlevel', 0) >= 4
                    or any(w in mon.mname for w in (
                        'leocrotta', 'ant', 'cockatrice', 'chickatrice', 'troll', 'owlbear',
                        'gargoyle', 'centaur', 'elemental', 'vampire', 'wight', 'giant',
                        'ettin', 'yeti', 'warhorse', 'demon', 'ape', 'tiger', 'panther',
                    ))
                )
            )
            if dis in (1, 2):
                if not (_v23 and dis == 2 and (
                    'were' in mon.mname or 'elf' in mon.mname or _v3_ranged
                    or mon.mname in ('soldier', 'sergeant', 'lieutenant', 'rothe', 'mumak', 'zruty', 'flesh golem', 'ogre')
                    or (getattr(mon, 'mmove', 12) <= 10 and getattr(mon, 'mlevel', 0) >= 3)
                )):
                    ret -= 5
            if _v23 and dis >= 2 and 'were' in mon.mname:
                ret += 5
            elif jf_config.COMBAT_WAND_BOOST_V3 and dis >= 2 and any(
                w in mon.mname for w in ('cockatrice', 'chickatrice', 'leocrotta', 'soldier ant', 'fire ant', 'owlbear')
            ):
                ret += 6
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
            if (jf_config.ITEMUSE_ELBERETH_DEFER_AND_TIN_FIX_V1
                    and dis >= 2 and mon.mname in _POISON_INSTAKILL_MONSTERS
                    and _unresisted_poison_scope(agent)):
                ret += 10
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


def simulate_wand_path(agent, wand, monsters, dy, dx, reach=None):
    """ Returns list of tuples (y, x, hit_object, expected_hit_count).
    """
    y, x = agent.blstats.y, agent.blstats.x

    # TODO: random range left from 6 or 7 to 13
    hit_targets = defaultdict(int)
    # Striking's native random reach is 6..13. Score only its minimum reach;
    # the Sokoban safety guard separately checks the entire maximum path.
    if reach is None:
        reach = 13 if wand.is_ray_wand() else 5
    _simulate_wand_path(agent, wand, monsters, y, x, dy, dx, reach, hit_targets, 1.0)
    for (y, x, hit_object), expected_hit_count in hit_targets.items():
        yield y, x, hit_object, expected_hit_count


_WAND_CONSERVE_RAYS = frozenset({
    'fire', 'lightning', 'cold', 'magic missile', 'sleep', 'death',
})
_WAND_TRASH_MLEVEL6 = frozenset({
    'large dog', 'large cat', 'warhorse', 'horse', 'pony', 'floating eye',
})
_DEATH_WAND_THREATS = frozenset({
    'minotaur', 'elf-lord', 'rock troll', 'troll', 'ice troll', 'mumak', 'leocrotta',
    'owlbear', 'mind flayer', 'master mind flayer', 'ettin', 'titan', 'captain',
    'lieutenant', 'sergeant', 'hill giant', 'stone giant', 'ogre lord', 'winged gargoyle',
    'pyrolisk', 'cockatrice', 'chickatrice',
})
_WAND_WORTHY_THREATS = frozenset({
    'pyrolisk', 'fire elemental', 'air elemental', 'water elemental', 'floating eye',
    'cockatrice', 'chickatrice', 'mountain nymph', 'wood nymph', 'water nymph',
    'soldier ant', 'leocrotta', 'winged gargoyle', 'mumak', 'troll', 'rock troll',
    'ice troll', 'minotaur', 'owlbear', 'gelatinous cube', 'quantum mechanic',
    'wraith', 'vampire', 'vampire lord', 'mind flayer', 'master mind flayer',
    'hill giant', 'stone giant', 'ettin', 'ogre lord', 'captain', 'lieutenant', 'sergeant',
})


def get_potential_wand_usages(agent, monsters, dy, dx, _watch_risk=None, _conserve_rays=None, _cand_wands=None):
    ret = []
    if (_watch_risk if _watch_risk is not None else missiles_risk_the_watch(agent)):
        return ret
    player_hp_ratio = agent.blstats.hitpoints / max(1, agent.blstats.max_hitpoints)
    if _conserve_rays is None:
        conserve_rays = (
            jf_config.SOKO_WAND_CONSERVE_V1
            and not getattr(agent, '_soko_prize_logged', False)
            and player_hp_ratio >= 0.70
            and not agent.losing_fight()
        )
    else:
        conserve_rays = _conserve_rays
    # TODO: also get items recursively from bags
    items_iter = agent.inventory.items if _cand_wands is None else _cand_wands
    in_soko = agent.current_level().dungeon_number == Level.SOKOBAN
    in_soko41 = in_soko and agent.current_level().key() == (Level.SOKOBAN, 1)
    soko41_unlock = bool(jf_config.P32_SOKO41_WAND_UNLOCK_V1 and in_soko41)
    h_resists_w = None
    if soko41_unlock:
        from .combat_physics import hero_resistances
        h_resists_w = hero_resistances(agent)
    _CANCEL_TARGETS_41 = (
        'pyrolisk', 'cockatrice', 'chickatrice', 'floating eye', 'black pudding',
        'brown pudding', 'gelatinous cube', 'fire elemental', 'vampire', 'vampire lord',
        'wraith', 'shocking sphere', 'flaming sphere', 'freezing sphere',
        'mountain nymph', 'wood nymph', 'water nymph',
    )
    _SLOW_TARGETS_41 = (
        'leocrotta', 'mumak', 'minotaur', 'master mind flayer', 'mind flayer',
        'troll', 'rock troll', 'ice troll', 'water troll', 'elf-lord', 'Elvenking',
        'winged gargoyle',
    )
    for item in items_iter:
        targeted_monsters = set()
        unsafe_spore_blast = False
        has_worthy_target = False
        has_death_worthy_target = False
        _v23 = bool(jf_config.COMBAT_WAND_BOOST_V2 or jf_config.COMBAT_WAND_BOOST_V3)
        # Striking is immediate, not a bouncing ray. Previously absent from
        # ordinary combat and blanket-banned by the Sokoban emergency path.
        soko_striking = ((in_soko or _v23) and
                         item.is_unambiguous() and item.object.name == 'striking' and
                         ((not in_soko) or safe_striking_path(agent, dy, dx)))
        p35_wand = bool(jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_EMERGENCY_WAND_STAIR_V1)
        p35_sleep = (p35_wand and item.is_unambiguous()
                     and item.object.name == 'sleep'
                     and not item.has_known_empty_charges()
                     and (player_hp_ratio <= 0.35 or agent.losing_fight()))
        soko41_safe_surv = bool(jf_config.SOKO_41_SAFE_SURVIVAL_V2 and in_soko41)
        soko41_sleep_safe = (
            soko41_safe_surv and item.is_unambiguous() and item.object.name == 'sleep'
            and not item.has_known_empty_charges()
            and (player_hp_ratio <= 0.65 or agent.losing_fight())
        )
        soko41_tp_safe = (
            soko41_safe_surv and item.is_unambiguous() and item.object.name == 'teleportation'
            and not item.has_known_empty_charges()
            and (player_hp_ratio <= 0.55 or agent.losing_fight())
        )
        soko41_sleep_death = (
            soko41_safe_surv and not item.is_unambiguous() and item.is_wand()
            and bool(item.objs) and {o.name for o in item.objs} == {'sleep', 'death'}
            and not item.has_known_empty_charges()
            and (player_hp_ratio <= 0.60 or agent.losing_fight())
        )
        v3_sleep = ((jf_config.COMBAT_WAND_BOOST_V3 and item.is_unambiguous()
                     and item.object.name == 'sleep'
                     and not item.has_known_empty_charges()
                     and (player_hp_ratio < 0.85 or agent.losing_fight()))
                    or p35_sleep or soko41_sleep_safe)
        soko41_tact_wand = (
            soko41_unlock and item.is_unambiguous()
            and item.object.name in ('cancellation', 'slow monster')
            and not item.has_known_empty_charges()
            and (player_hp_ratio < 0.80 or agent.losing_fight())
        )
        if not (item.is_offensive_usable_wand() or soko_striking or v3_sleep or soko41_tact_wand or soko41_tp_safe or soko41_sleep_death) or agent.inventory.is_known_empty(item):
            continue
        wand_name = item.object.name if item.is_unambiguous() else None
        cold_immune_self = (_v23 and wand_name == 'cold'
                            and agent.character.role == agent.character.VALKYRIE)
        elem_immune_self = cold_immune_self or (
            soko41_unlock and h_resists_w is not None and (
                'reflect' in h_resists_w
                or (wand_name == 'fire' and 'fire' in h_resists_w)
                or (wand_name == 'cold' and 'cold' in h_resists_w)
                or (wand_name == 'lightning' and 'elec' in h_resists_w)
            )
        )
        sleep_immune_self = bool(soko41_unlock and h_resists_w is not None and ('sleep' in h_resists_w or 'reflect' in h_resists_w))
        unsafe_self_sleep = False
        has_apex_v3 = False
        has_tact_target_41 = False
        priority = 0
        # print('--------------', dy, dx)
        for y, x, monster, p in simulate_wand_path(agent, item, monsters, dy, dx):
            # print(y, x, monster, p)
            if monster == 'pet':
                priority -= p * 20
            elif monster == 'peaceful':
                priority -= p * 200
            elif monster == 'self':
                if (wand_name == 'sleep' or soko41_sleep_death) and p > 0 and not sleep_immune_self:
                    unsafe_self_sleep = True
                if not elem_immune_self:
                    priority -= p * 30
            elif monster is not None:
                _, y, x, mon, _ = monster
                if soko_striking and not striking_affects_species(mon):
                    continue
                if soko41_tp_safe:
                    # NetHack 3.6.7 zap.c:1995: teleportation wand in Sokoban has 0% MR & 0 Luck penalty!
                    _tp_apex_41 = (
                        'leocrotta', 'troll', 'rock troll', 'ice troll', 'water troll', 'olog-hai',
                        'giant mummy', 'mumak', 'black unicorn', 'gray unicorn', 'white unicorn',
                        'winged gargoyle', 'owlbear', 'minotaur', 'ogre lord', 'pyrolisk',
                        'cockatrice', 'chickatrice', 'master lich', 'demilich', 'arch-lich',
                        'mind flayer', 'master mind flayer', 'ettin mummy',
                    )
                    if (mon.mname in _tp_apex_41 or getattr(mon, 'mlevel', 0) >= 7) and max(abs(y - agent.blstats.y), abs(x - agent.blstats.x)) <= 4:
                        priority += p * 32
                        targeted_monsters.add((y, x, monster))
                    continue
                if soko41_tact_wand:
                    if wand_name == 'cancellation' and mon.mname in _CANCEL_TARGETS_41:
                        has_tact_target_41 = True
                        priority += p * 24
                        targeted_monsters.add((y, x, monster))
                    elif wand_name == 'slow monster' and mon.mname in _SLOW_TARGETS_41:
                        has_tact_target_41 = True
                        priority += p * 22
                        targeted_monsters.add((y, x, monster))
                    continue
                if v3_sleep:
                    from .wand_safety import wand_affects_species
                    if not wand_affects_species('sleep', mon):
                        continue
                if soko41_sleep_death:
                    from .wand_safety import wand_affects_species as _wa_sd
                    if not (_wa_sd('sleep', mon) or _wa_sd('death', mon)):
                        continue
                if getattr(mon, 'mresists', None) is None:
                    seen = agent.__dict__.setdefault('_wand_unknown_species_logged', set())
                    key = agent.current_level().key()
                    if key not in seen:
                        seen.add(key)
                        agent.log('WAND unknown species: resistance unknown; retaining damage estimate')
                if not v3_sleep and not soko41_sleep_death and not elemental_ray_affects_species(item, mon):
                    seen = agent.__dict__.setdefault('_wand_resist_logged', set())
                    key = (agent.current_level().key(), item.object.name, mon.mname)
                    if key not in seen:
                        seen.add(key)
                        agent.log(f'WAND damage reward excluded: {item.object.name} vs {mon.mname} (known immunity)')
                    continue
                if jf_config.P35_WAVE_A_V1 and wand_name == 'death':
                    from .wand_safety import wand_affects_species as _wa_death
                    if not _wa_death('death', mon):
                        continue
                if mon.mname == 'gas spore' and spore_self_blast_unsafe(agent, y, x) and p > 0:
                    unsafe_spore_blast = True
                boosted_threat = (
                    _v23 and (
                        getattr(mon, 'mlevel', 0) >= (4 if jf_config.COMBAT_WAND_BOOST_V3 else 5)
                        or mon.mname in _WAND_WORTHY_THREATS
                        or 'were' in mon.mname or 'elf' in mon.mname
                        or mon.mname in ('soldier', 'sergeant', 'lieutenant', 'zruty', 'flesh golem', 'rothe', 'ogre')
                        or (jf_config.COMBAT_WAND_BOOST_V3 and any(w in mon.mname for w in (
                            'leocrotta', 'ant', 'cockatrice', 'chickatrice', 'troll', 'owlbear',
                            'gargoyle', 'centaur', 'elemental', 'vampire', 'wight', 'giant', 'yeti', 'demon',
                        )))
                    )
                )
                if jf_config.COMBAT_WAND_BOOST_V3 and (
                    getattr(mon, 'mlevel', 0) >= 6 or 'elf' in mon.mname
                    or _is_cockatrice_corpse_wielder(agent, mon)
                    or any(w in mon.mname for w in ('leocrotta', 'mumak', 'cockatrice', 'chickatrice', 'troll', 'owlbear', 'gargoyle', 'elemental', 'soldier ant', 'fire ant', 'ogre', 'giant', 'demon'))
                ):
                    has_apex_v3 = True
                if (is_dangerous_monster(monster) or getattr(mon, 'mlevel', 0) >= 6
                        or _is_cockatrice_corpse_wielder(agent, mon)
                        or mon.mname in _WAND_WORTHY_THREATS or boosted_threat):
                    has_worthy_target = True
                if jf_config.SOKO_COMBAT_WAND_V1 and (
                        getattr(mon, 'mlevel', 0) >= 8 or mon.mname in _DEATH_WAND_THREATS):
                    has_death_worthy_target = True
                if mon.mname in WEAK_MONSTERS:
                    priority += min(p, 1) * 1
                elif is_dangerous_monster(monster) or boosted_threat:
                    priority += p * 25
                else:
                    priority += min(p, 1) * 10
                targeted_monsters.add((y, x, monster))
        if unsafe_self_sleep:
            continue
        if (soko41_sleep_safe or soko41_sleep_death) and callable(getattr(agent, 'wand_ray_self_safe', None)):
            if not agent.wand_ray_self_safe(item, 'sleep', dy, dx, monsters):
                continue
        if ((jf_config.P35_WAVE_A_V1 or (jf_config.SOKO_RAY_COVER_ALL_FLOORS_V1 and in_soko))
                and (wand_name in ('death', 'sleep')
                     or (wand_name in ('fire', 'lightning', 'magic missile')
                         and agent.blstats.hitpoints <= (35 if jf_config.SOKO_RAY_COVER_ALL_FLOORS_V1 else 30)))
                and not elem_immune_self
                and callable(getattr(agent, 'wand_ray_self_safe', None))
                and not agent.wand_ray_self_safe(item, wand_name, dy, dx, monsters)):
            continue
        if soko41_tact_wand and not has_tact_target_41:
            continue
        if v3_sleep and not soko41_sleep_safe and not has_apex_v3 and not (p35_sleep and player_hp_ratio <= 0.35):
            continue
        if conserve_rays and wand_name in _WAND_CONSERVE_RAYS and not has_worthy_target:
            continue
        if (jf_config.TRACK_A_SAFETY_V1 and not in_soko):
            from .wand_safety import wand_ray_endangers_shop
            if wand_ray_endangers_shop(agent, wand_name, dy, dx, item=item, monsters=monsters):
                continue
        if (jf_config.SOKO_COMBAT_WAND_V1 and wand_name == 'death'
                and player_hp_ratio >= 0.50 and not agent.losing_fight()
                and not has_death_worthy_target):
            continue
        if (jf_config.SOKO_COMBAT_WAND_V1 and wand_name in _WAND_CONSERVE_RAYS
                and targeted_monsters and not agent.losing_fight()
                and all(getattr(m[3], 'mmove', 12) == 0 for _, _, m in targeted_monsters)):
            continue
        if targeted_monsters and not unsafe_spore_blast:
            # priority = priority * (1 - player_hp_ratio) - 10
            priority = priority - 15
            if p35_wand and player_hp_ratio <= 0.35 and priority > -15:
                priority += 20  # At death's door (<=35% HP), safe offensive/sleep wand decisively beats melee (+16) and junk throws (s059, s018)
            if jf_config.COMBAT_WAND_BOOST_V3 and has_apex_v3 and (
                    player_hp_ratio < 0.70 or agent.losing_fight()):
                priority += 10  # Beat plain melee (16) vs apex killers when hurt or losing
            if jf_config.SOKO_41_KILLER_WAND_V1 and in_soko and priority > 0:
                _soko_killers = (
                    'pyrolisk', 'cockatrice', 'chickatrice', 'leocrotta', 'mumak',
                    'minotaur', 'troll', 'rock troll', 'ice troll', 'water troll', 'olog-hai',
                    'master lich', 'demilich', 'arch-lich', 'mind flayer', 'master mind flayer',
                )
                _extra_41 = (
                    'sergeant', 'lieutenant', 'captain', 'Elvenking', 'elf-lord',
                ) if (jf_config.COMBAT_SURVIVAL_V1 and in_soko41) else ()
                _obs_zp_name = None
                if jf_config.COMBAT_SURVIVAL_V1 and in_soko41:
                    try:
                        from ..ranged_knowledge import recent as _recent_zp_fh
                        _zp_fh = _recent_zp_fh(agent)
                        if _zp_fh is not None and (int(agent.blstats.time) - int(_zp_fh[2])) <= 15:
                            _obs_zp_name = _zp_fh[0]
                    except Exception:  # noqa: BLE001
                        _obs_zp_name = None
                if any(
                    m_[3].mname in _soko_killers
                    or m_[3].mname in _extra_41
                    or (_obs_zp_name is not None and m_[3].mname == _obs_zp_name)
                    or 'dragon' in m_[3].mname
                    for _, _, m_ in targeted_monsters
                ):
                    priority += 12  # Beat plain melee (16) vs top Sokoban killers & observed wand-zappers when ray is safe
            if soko41_safe_surv and priority > 0 and (player_hp_ratio <= 0.60 or agent.losing_fight()):
                # Strictly zero-self-bounce wands ONLY (never fire/lightning/magic missile!)
                if wand_name in ('death', 'cold', 'sleep', 'striking', 'teleportation') or soko41_sleep_death:
                    _apex_41_safe = (
                        'leocrotta', 'troll', 'rock troll', 'ice troll', 'water troll', 'olog-hai',
                        'giant mummy', 'mumak', 'black unicorn', 'gray unicorn', 'white unicorn',
                        'winged gargoyle', 'owlbear', 'minotaur', 'ogre lord', 'pyrolisk',
                        'cockatrice', 'chickatrice', 'soldier ant', 'fire ant', 'ettin mummy',
                        'mountain centaur', 'forest centaur', 'plains centaur',
                        'master lich', 'demilich', 'arch-lich', 'mind flayer', 'master mind flayer',
                    )
                    if any(m_[3].mname in _apex_41_safe or getattr(m_[3], 'mlevel', 0) >= 7 for _, _, m_ in targeted_monsters):
                        priority += 14
            if (jf_config.PRESOKO_KILLER_WAND_AND_EARLY_V1 and not in_soko and priority > 0
                    and (player_hp_ratio < 0.70 or agent.losing_fight())
                    and any(
                        m_[3].mname in (
                            'soldier ant', 'queen bee', 'killer bee', 'water moccasin', 'pit viper',
                            'owlbear', 'leocrotta', 'rothe', 'mumak', 'yeti', 'troll', 'rock troll',
                            'Uruk-hai', 'water demon', 'black unicorn', 'stone golem', 'minotaur',
                        ) or 'dragon' in m_[3].mname
                        for _, _, m_ in targeted_monsters
                    )):
                priority += 12  # Beat plain melee vs lethal Pre-Sokoban killers when hurt or losing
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


def elbereth_action(agent, monsters):
    if agent.inventory.engraving_below_me.lower() == 'elbereth':
        return []
    if in_gehennom(agent) or (agent.elbereth_blocked() and not jf_config.ELB_STEP_BLOCKED_V1):
        return []
    step = _engrave_step_needed(agent)
    if (agent.elbereth_blocked() or not agent.can_engrave()) and not step:
        return []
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
        if (mon.mname in WEAK_MONSTERS if jf_config.P35_WAVE_A_V1 else mon in WEAK_MONSTERS):
            adj_monsters_count += 0.1 * multiplier
            continue
        adj_monsters_count += 1 * multiplier
        if is_dangerous_monster(monster):
            adj_monsters_count += 2 * multiplier

    if (jf_config.SOKO_GEAR_AND_COCKATRICE_V1
            and any(adjacent((m[1], m[2]), (agent.blstats.y, agent.blstats.x))
                    and _is_cockatrice_corpse_wielder(agent, m[3])
                    and not dive._melee_ignores_elbereth(m[3])
                    for m in monsters)
            and not at_ignorer_adjacent(agent, monsters)
            and not agent.character.prop.blind and not agent.character.prop.hallu
            and not (int(getattr(agent.blstats, 'prop_mask', 0)) & (nh.BL_MASK_HALLU | nh.BL_MASK_CONF | nh.BL_MASK_STUN))):
        pri = 45.0
        if step:
            sq = _engravable_neighbour(agent, monsters)
            return [(pri - 5, ('move', sq[0] - agent.blstats.y, sq[1] - agent.blstats.x))] if sq else []
        return [(pri, ('elbereth',))]
    player_hp_ratio = (agent.blstats.hitpoints / agent.blstats.max_hitpoints) ** 0.5
    if (jf_config.COMBAT_ELBERETH_LOSING_V1
            and (agent.current_level().dungeon_number == Level.SOKOBAN or int(agent.blstats.experience_level) >= 5)
            and adj_monsters_count > 0
            and not at_ignorer_adjacent(agent, monsters)
            and not agent.character.prop.blind
            and not agent.character.prop.hallu
            and not (int(getattr(agent.blstats, 'prop_mask', 0)) & (nh.BL_MASK_HALLU | nh.BL_MASK_CONF | nh.BL_MASK_STUN))
            and not dive.shot_recently()
            and not dive.pyrolisk_gaze_exposed()
            and agent.blstats.hitpoints < 0.45 * agent.blstats.max_hitpoints
            and agent.losing_fight()):
        pri = 35.0
        if step:
            sq = _engravable_neighbour(agent, monsters)
            if sq:
                agent.log(f'ELBSTEP cannot engrave at {(agent.blstats.y, agent.blstats.x)}: stepping to {sq}')
            return [(pri - 5, ('move', sq[0] - agent.blstats.y, sq[1] - agent.blstats.x))] if sq else []
        return [(pri, ('elbereth',))]
    if agent.blstats.hitpoints < 30 and adj_monsters_count > 0:
        if jf_config.EARLY_MECH_FIXES_V1 and agent.current_level().dungeon_number != Level.SOKOBAN:
            pmask = int(getattr(agent.blstats, 'prop_mask', 0))
            recent_m = (agent.message or '').lower()
            grabbed = (
                'cannot escape from' in recent_m
                or 'being crushed' in recent_m
                or 'holds you' in recent_m
            )
            if (agent.character.prop.blind
                    or agent.character.prop.hallu
                    or (pmask & (nh.BL_MASK_BLIND | nh.BL_MASK_HALLU | nh.BL_MASK_CONF | nh.BL_MASK_STUN))
                    or grabbed):
                return []
        if jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_ELB_IMPAIRED_V1:
            pmask = int(getattr(agent.blstats, 'prop_mask', 0))
            recent_m = (agent.message or '').lower()
            grabbed = (
                'cannot escape from' in recent_m
                or 'being crushed' in recent_m
                or 'holds you' in recent_m
            )
            if (agent.character.prop.blind
                    or agent.character.prop.hallu
                    or (pmask & (nh.BL_MASK_BLIND | nh.BL_MASK_HALLU | nh.BL_MASK_CONF | nh.BL_MASK_STUN))
                    or at_ignorer_adjacent(agent, monsters)
                    or dive.shot_recently()
                    or dive.pyrolisk_gaze_exposed()
                    or grabbed):
                return []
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
    if not (jf_config.ELB_STEP_ENGRAVE or jf_config.ELB_STEP_BLOCKED_V1) or agent.character.prop.polymorph or agent.hands_welded():
        return False
    if jf_config.ELB_STEP_BLOCKED_V1 and agent.elbereth_blocked():
        return True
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
        ok_n = (n < here or (jf_config.ELB_STEP_BLOCKED_V1 and here == 0 and n == 0))
        if ok_n and (best is None or n < best[0]):
            best = (n, y, x)
    return best[1:] if best else None


def wait_action(agent, monsters):
    # RANGED_ON_ELB: no waiting on Elbereth while something shoots at us (it only stops melee)
    dive = agent.global_logic.dive
    if dive.shot_recently() or dive.pyrolisk_gaze_exposed():
        return []
    if on_scaring_elbereth(agent, monsters) and not in_gehennom(agent):
        player_hp_ratio = agent.blstats.hitpoints / agent.blstats.max_hitpoints
        priority = 30 - player_hp_ratio * 40
        return [(priority, ('wait',))]
    return []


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
            if jf_config.EARLY_MECH_FIXES_V1:
                # uhitm.c passive(): acid blob 1d8, red mold 4d4, green mold 2d4, yellow mold stun.
                # Hard-veto strictly lethal passive splash so TE2 cannot override a -100 score (s979000150).
                _pw = PASSIVE_MELEE_WORST.get(mon.mname)
                if _pw is not None and agent.blstats.hitpoints <= _pw:
                    continue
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

    # ranged attack actions (hoist direction-invariant inventory & watch checks out of 8-dir loop)
    ranged_set = permitted_ranged_set(agent)
    has_ranged = ranged_set[1] is not None
    watch_risk = missiles_risk_the_watch(agent)
    cand_wands = []
    conserve_rays = False
    p35_wand = bool(jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_EMERGENCY_WAND_STAIR_V1)
    player_hp_ratio = agent.blstats.hitpoints / max(1, agent.blstats.max_hitpoints)
    if not watch_risk:
        in_soko = agent.current_level().dungeon_number == Level.SOKOBAN
        p35_sleep_cand = p35_wand and (player_hp_ratio <= 0.35 or agent.losing_fight())
        for it in agent.inventory.items:
            if (it.is_offensive_usable_wand()
                    or ((in_soko or jf_config.COMBAT_WAND_BOOST_V2 or jf_config.COMBAT_WAND_BOOST_V3)
                        and it.is_unambiguous() and it.object.name == 'striking')
                    or ((jf_config.COMBAT_WAND_BOOST_V3 or p35_sleep_cand) and it.is_unambiguous()
                        and it.object.name == 'sleep' and not it.has_known_empty_charges())) and \
                    not agent.inventory.is_known_empty(it):
                cand_wands.append(it)
        if cand_wands:
            conserve_rays = (
                jf_config.SOKO_WAND_CONSERVE_V1
                and not getattr(agent, '_soko_prize_logged', False)
                and player_hp_ratio >= 0.70
                and not agent.losing_fight()
            )
    if has_ranged or cand_wands:
        for dy, dx in product([-1, 0, 1], [-1, 0, 1]):
            if dy != 0 or dx != 0:
                if has_ranged:
                    ranged_pr = ranged_priority(agent, dy, dx, monsters, _ranged_set=ranged_set)
                    if ranged_pr is not None:
                        pri, y, x, monster = ranged_pr
                        pri += elbereth_attack_penalty(agent, monsters, monster)
                        if all(monster[3].mname in ONLY_RANGED_SLOW_MONSTERS for monster in monsters):
                            pri += 10
                        if (p35_wand and player_hp_ratio <= 0.35 and cand_wands
                                and ranged_set[1] is not None and ranged_set[1].is_unambiguous()
                                and ranged_set[1].object.name == 'worm tooth'):
                            pri -= 25
                        actions.append((pri, ('ranged', dy, dx)))

                if cand_wands:
                    actions.extend(get_potential_wand_usages(
                        agent, monsters, dy, dx,
                        _watch_risk=False, _conserve_rays=conserve_rays, _cand_wands=cand_wands,
                    ))

    to_pickup = decide_what_to_pickup(agent)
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
    if jf_config.EARLY_MECH_FIXES_V1:
        unreach = getattr(agent.inventory, 'unreachable_items_until', None)
        here_fn = getattr(agent.inventory, '_here', None)
        if unreach and callable(here_fn) and unreach.get(here_fn(), -1) > agent.blstats.time:
            return []
        bl = agent.blstats
        if int(getattr(bl, 'carrying_capacity', 0)) >= 3 or bl.time < getattr(agent, '_combat_unload_until', -1):
            return []
        adj_fn = getattr(agent, '_mobile_hostile_adjacent', None)
        if callable(adj_fn) and adj_fn(radius=1):
            losing_fn = getattr(agent, 'losing_fight', None)
            if (bl.hitpoints <= max(12, int(0.20 * max(1, bl.max_hitpoints)))
                    or (callable(losing_fn) and losing_fn())):
                return []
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

    # PYROLISK_GAZE_COVER_V1 (mhitu.c:2286-2309, vision.c:156-184):
    # When a pyrolisk is visible and cannot be meleed right now (low HP, losing group,
    # or blocked by an adjacent floating eye), penalize 3x3 tiles in its couldsee() LOS
    # so fight2 steps 1 tile around a corner/boulder out of fiery gaze instead of roasting.
    _has_fire_res_pg = (
        ('fire resistance' in agent.character.known_passive_intrinsics())
        if (jf_config.P35_WAVE_A_V1 and callable(getattr(agent.character, 'known_passive_intrinsics', None)))
        else bool(getattr(agent.character.prop, 'observed_passive_intrinsics', {}).get('fire resistance'))
    )
    if jf_config.PYROLISK_GAZE_COVER_V1 and not agent.character.prop.blind and not agent.character.prop.hallu \
            and not _has_fire_res_pg:
        pyros = [m for m in monsters if m[3].mname == 'pyrolisk']
        if pyros:
            bl = agent.blstats
            y0, x0 = int(bl.y), int(bl.x)
            pyro_adj = any(adjacent((int(m[1]), int(m[2])), (y0, x0)) for m in pyros)
            feye_adj = any(
                m[3].mname == 'floating eye' and adjacent((int(m[1]), int(m[2])), (y0, x0))
                for m in monsters
            )
            non_pyro_adj = any(
                m[3].mname != 'pyrolisk' and adjacent((int(m[1]), int(m[2])), (y0, x0))
                for m in monsters
            )
            pyro_v2 = bool(
                jf_config.PYROLISK_GAZE_COVER_V2
                or (jf_config.SOKO_ZOO_PLANNER_V2 and agent._soko_top_solved() and int(bl.armor_class) >= 2)
            )
            pyro_hp_thr = 0.85 if pyro_v2 else 0.65
            if not pyro_adj and (bl.hitpoints < pyro_hp_thr * bl.max_hitpoints or losing_group or feye_adj or (pyro_v2 and non_pyro_adj)):
                from .public_threat import couldsee_clear_path
                lv = agent.current_level()
                objs = np.asarray(lv.objects, dtype=np.int16)
                glyphs = np.asarray(agent.glyphs, dtype=np.int16)
                opaque = (
                    (~walkable & ~utils.isin(objs, G.FLOOR | G.STAIR_UP | G.STAIR_DOWN | G.TRAPS))
                    | utils.isin(objs, G.DOOR_CLOSED)
                    | utils.isin(glyphs, G.BOULDER)
                )
                h, w = walkable.shape
                pyro_pen = 22.0 if (pyro_v2 and any(couldsee_clear_path(opaque, (y0, x0), (int(pm[1]), int(pm[2]))) for pm in pyros)) else 6.0
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = y0 + dy, x0 + dx
                        if 0 <= ny < h and 0 <= nx < w and not np.isnan(priority[ny, nx]):
                            if any(couldsee_clear_path(opaque, (ny, nx), (int(pm[1]), int(pm[2]))) for pm in pyros):
                                priority[ny, nx] -= pyro_pen

    zoo_choke_hold = False
    if jf_config.SOKO_ZOO_CHOKE_HOLD_V1 and agent.current_level().key() == (Level.SOKOBAN, 1):
        gl = getattr(agent, 'global_logic', None)
        tag = gl.__dict__.get('_bh_tags', {}).get((Level.SOKOBAN, 1)) if gl is not None else None
        gate = {'soko-4a': (16, 49), 'soko-4b': (15, 49)}.get(tag)
        if gate is not None and not utils.any_in(agent.current_level().objects, G.TRAPS):
            gy, gx = gate
            hy, hx = int(agent.blstats.y), int(agent.blstats.x)
            zoo_mobs = [m for m in monsters if int(m[2]) <= 48 and getattr(m[3], 'mmove', 12) > 3]
            if zoo_mobs and hx in (49, 50) and gy - 1 <= hy <= gy + 1:
                now_t = int(agent.blstats.time)
                min_d = min(max(abs(int(m[1]) - hy), abs(int(m[2]) - hx)) for m in zoo_mobs)
                st = agent.__dict__.get('_zoo_choke_state')
                last_kill = int(getattr(agent, '_last_kill_t', -999))
                if st is None or now_t - st[0] > 30 or min_d <= 1 or now_t - last_kill <= 5 or min_d < st[2]:
                    agent._zoo_choke_state = (now_t, now_t, min_d)
                else:
                    agent._zoo_choke_state = (now_t, st[1], min(st[2], min_d))
                if now_t - agent._zoo_choke_state[1] < 15:
                    zoo_choke_hold = True
                    priority[:, :49] -= 25.0
                    if hx == 50:
                        priority[:, 49] -= 20.0
                        sanct = getattr(agent, '_zoo_sanctuary_pos', None) if jf_config.SOKO_ZOO_PERM_ELB_BEHIND_V1 else None
                        want_sanct = (
                            sanct is not None
                            and walkable[sanct[0], sanct[1]]
                            and not agent.monster_tracker.monster_mask[sanct[0], sanct[1]]
                            and (agent.blstats.hitpoints < 0.55 * agent.blstats.max_hitpoints
                                 or losing_group
                                 or agent.global_logic.dive.pyrolisk_gaze_exposed()
                                 or agent.global_logic.dive.shot_recently())
                        )
                        if want_sanct:
                            priority[sanct[0], sanct[1]] += 18.0
                        elif walkable[gy, 50]:
                            priority[gy, 50] += 3.0
                    elif hx == 49 and len(zoo_mobs) >= 2 and walkable[gy, 50] and not agent.monster_tracker.monster_mask[gy, 50]:
                        priority[gy, 50] += 10.0

    # use relative priority to te current position
    priority -= priority[agent.blstats.y, agent.blstats.x]

    actions = get_available_actions(agent, monsters)
    if not any(a[1][0] in ('melee', 'kick', 'ranged') for a in actions):
        if not zoo_choke_hold:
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


_POISON_INSTAKILL_MONSTERS = frozenset({
    'soldier ant', 'killer bee', 'queen bee', 'water moccasin', 'pit viper',
    'snake', 'giant spider', 'scorpion', 'centipede', 'rabid rat',
})


def _has_public_poison_res(agent):
    ch = getattr(agent, 'character', None)
    obs = getattr(ch, 'observed_passive_intrinsics', None)
    if isinstance(obs, dict) and obs.get('poison resistance'):
        return True
    if ch is not None and callable(getattr(ch, 'known_passive_intrinsics', None)):
        if 'poison resistance' in ch.known_passive_intrinsics():
            return True
    if 'poison resistance' in getattr(agent, '_intrinsics_logged', ()):
        return True
    inv = getattr(agent, 'inventory', None)
    items = getattr(inv, 'items', None)
    if items is not None:
        for it in items:
            if getattr(it, 'equipped', False) and callable(getattr(it, 'is_unambiguous', None)) and it.is_unambiguous():
                if it.object.name in ('poison resistance', 'amulet versus poison'):
                    return True
    return False


def _unresisted_poison_scope(agent):
    from ..level import Level
    if _has_public_poison_res(agent):
        return False
    lv = agent.current_level()
    return lv.dungeon_number == Level.SOKOBAN or int(agent.blstats.depth) >= 5


_SOKO_RESERVE_MODS = None


def _soko_reserve_holds(agent):
    """(2026-09-30) SOKO_AMMO_RESERVE: until Sokoban is done, keep the last few thrown missiles for it -- a monster pinned
    behind a boulder can only be reached by a throw (zap.c bhit: objects pass boulders), and dev48 lost 7 of 15
    Sokoban levels to pinned monsters with nothing left to throw. Spend this reserve on Sokoban's top;
    on lower floors and outside the branch, below half HP we throw anyway."""
    global _SOKO_RESERVE_MODS
    if _SOKO_RESERVE_MODS is None:
        from ..global_logic import Milestone
        from ..level import Level
        _SOKO_RESERVE_MODS = (Milestone, Level)
    Milestone, Level = _SOKO_RESERVE_MODS
    gl = agent.global_logic
    # Keep the existing top-floor release unless the puzzle must be solved
    # first. Use the solver's cached official hole positions and public
    # terrain. A missing match or an unobserved square cannot prove a fill.
    # NetHack 3.6.7 src/hack.c:224-240 removes the trap on a successful push.
    level = agent.current_level()
    if jf_config.SOKO_TOP_AMMO_USE and level.key() == (Level.SOKOBAN, 1):
        if not jf_config.SOKO_TOP_AMMO_AFTER_FILL:
            return False
        board = getattr(gl, '_soko_official', {}).get(level.key())
        holes = board[3] if board else None
        if holes and all(level.objects[square] in G.FLOOR for square in holes):
            return False
    if gl.milestone > Milestone.SOLVE_SOKOBAN or getattr(agent, '_soko_prize_logged', False):
        return False
    bl = agent.blstats
    if bl.hitpoints < 0.5 * bl.max_hitpoints:
        return False
    n = sum(i.count for i in agent.inventory.items if i.is_thrown_projectile())
    if jf_config.ITEMUSE_ELBERETH_DEFER_AND_TIN_FIX_V1 and n > 4 and _unresisted_poison_scope(agent):
        y0, x0 = int(bl.y), int(bl.x)
        if any(
            m[3].mname in _POISON_INSTAKILL_MONSTERS
            and max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 6
            and not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]
            for m in agent.get_visible_monsters()
        ):
            return False
    reserve = max(jf_config.SOKO_AMMO_RESERVE, 12) if jf_config.SOKO_AMMO_HOARD_V2 else jf_config.SOKO_AMMO_RESERVE
    return n <= reserve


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
    fresh_unhurt = False
    if jf_config.FRESH_ELBERETH_HOLD_AND_SOKO_FEYE_V1:
        engr_t = getattr(agent, '_elbereth_engraved_t', -999)
        engr_hp = getattr(agent, '_elbereth_engraved_hp', None)
        if 0 <= int(agent.blstats.time) - int(engr_t) <= 2 and engr_hp is not None:
            post_hurt = int(agent.blstats.hitpoints) < int(engr_hp) or any(
                t > engr_t and hp < int(engr_hp) for t, hp in recent
            )
            fresh_unhurt = not post_hurt
    if not fresh_unhurt and (len({t for t,_ in recent})<2 or agent._hurt_recently(2)):
        return False
    close=dive._near_hostiles(radius=3)
    return bool(close) and not any(dive._ignores_elbereth(m[3]) for m in close)
