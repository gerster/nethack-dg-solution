# heuristic monster types lists
from .. import jf_config
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=1)
def _public_species_attacks():
    try:
        records = json.loads((Path(__file__).resolve().parents[2] / 'kb/monsters.json').read_text())
        return {record['name']: record['attacks'] for record in records}
    except (OSError, ValueError, TypeError, KeyError):
        return {}


@lru_cache(maxsize=1)
def _public_active_attacks():
    """Fixed species mechanics, never native monster state.

    BotHack montype.clj:6-7 distinguishes all-passive species by attacks.
    NetHack3.6.7 monattk.h:12,24: AT_NONE is passive, AT_BOOM is
    on death. monst.c:522-528 gives ochre jelly an active engulf too.
    Unknown/missing profiles conservatively retain combat ownership.
    """
    try:
        return {name: any(attack['type'] not in ('none', 'boom') for attack in attacks)
                for name, attacks in _public_species_attacks().items()}
    except (TypeError, KeyError):
        return {}


def has_active_attack(monster):
    name = monster if isinstance(monster, str) else monster.mname
    return _public_active_attacks().get(name, True)


def has_only_physical_weapon_attacks(name):
    attacks = _public_species_attacks().get(name, ())
    return bool(attacks) and all(a['type'] == 'weap' and a['damage'] == 'phys' for a in attacks)


def has_paralyzing_contact(name):
    return any(attack['type'] in ('claw', 'bite', 'stng', 'tuch') and attack['damage'] == 'plys'
               for attack in _public_species_attacks().get(name, ()))


@lru_cache(maxsize=None)
def has_engulf_or_contact_blast(name):
    # mhitu.c:711–723 requires contact for both AT_EXPL and AT_ENGL.
    return any(attack['type'] in ('engl', 'expl')
               for attack in _public_species_attacks().get(name, ()))


@lru_cache(maxsize=None)
def poison_contact_damage(name):
    """Sum the listed attack dice and the HP-loss outcome of melee poison."""
    attacks = _public_species_attacks().get(name, ())
    if not any(attack['type'] in ('bite', 'stng', 'claw', 'tuch')
               and attack['damage'] in ('drco', 'drdx', 'drst') for attack in attacks):
        return 0
    # mhitu.c:1126–1141 applies poison separately, and attrib.c:311–329
    # gives a 6–15 HP loss on its damage outcome.
    return 15 + sum(attack['n'] * attack['d'] for attack in attacks
                    if attack['type'] not in ('none', 'boom'))


def close_active_slow_threat(agent, monster):
    _, y, x, mon, _ = monster
    return (mon.mname in ONLY_RANGED_SLOW_MONSTERS
            and max(abs(int(y) - int(agent.blstats.y)), abs(int(x) - int(agent.blstats.x))) <= 3
            and has_active_attack(mon))

# the Oracle: passive magic missiles on every melee hit (a hallucinating XL9 angered, hit and died to her)
ONLY_RANGED_SLOW_MONSTERS = ['floating eye', 'blue jelly', 'brown mold', 'gas spore', 'acid blob', 'Oracle']
if jf_config.HAZARD_FIXES:
    # passive acid / paralysis on touch (astra: no melee); a spotted jelly killed an XL9 elite game
    ONLY_RANGED_SLOW_MONSTERS += ['spotted jelly', 'ochre jelly', 'gelatinous cube']
if jf_config.LATE_FIXES:
    # passive stun / acid / fire molds: common from Dlvl 1, so this one reshuffles early games
    ONLY_RANGED_SLOW_MONSTERS += ['yellow mold', 'green mold', 'red mold']
if jf_config.PUDDING_AVOID:
    # (2026-09-30) uhitm.c: an iron weapon splits a pudding (Excalibur is iron) -- dev135/143/148 s10347 died on the
    # Sokoban top level to 'It divides as you hit it!'. Speed 3: just walk away
    ONLY_RANGED_SLOW_MONSTERS += ['black pudding', 'brown pudding']
EXPLODING_MONSTERS = ['yellow light', 'gas spore', 'flaming sphere', 'freezing sphere', 'shocking sphere']
INSECTS = ['giant ant', 'killer bee', 'soldier ant', 'fire ant', 'giant beetle', 'queen bee']
WEAK_MONSTERS = ['lichen', 'newt', 'shrieker', 'grid bug']
# (2026-10-09) the audit's nymph-name 'fix' (C6) switched this special case on for real nymphs and cost ~4.5k turns a game on
# 16 seeds (aud bisect) -- the movement code behind it isn't fit for nymphs; left matching nothing until it is redone
WEIRD_MONSTERS = ['leprechaun', 'nymph']


def is_monster_faster(agent, monster):
    _, y, x, mon, _ = monster
    # (bundle 6, borrow audit: BotHack monster.clj speed) SPEED_FASTER: compare monst.c speed (mmove) with ours -- 12, or
    # ~15 with intrinsic Fast (Valkyries get it at XL 7, attrib.c); the name list called a fox (10) faster and missed
    # soldier ants (18), jaguars (12+), wargs (12) and every horse/dog not named so
    if jf_config.SPEED_FASTER and getattr(mon, 'mmove', None) is not None:
        ours = 15 if agent.blstats.experience_level >= 7 else 12
        return mon.mmove > ours
    return 'bat' in mon.mname or 'dog' in mon.mname or 'cat' in mon.mname \
           or 'kitten' in mon.mname or 'pony' in mon.mname or 'horse' in mon.mname \
           or 'bee' in mon.mname or 'fox' in mon.mname


def imminent_death_on_melee(agent, monster):
    if is_dangerous_monster(monster):
        return agent.blstats.hitpoints <= 16
    # hypothesis: retreating from ordinary monsters below 10 HP avoids the
    # common two-hit deaths while retaining normal aggression at full health.
    return agent.blstats.hitpoints <= 10


def is_dangerous_monster(monster):
    _, y, x, mon, _ = monster
    is_pet = 'dog' in mon.mname or 'cat' in mon.mname or 'kitten' in mon.mname or 'pony' in mon.mname \
             or 'horse' in mon.mname
    # 'mumak' in mon.mname or 'orc' in mon.mname or 'rothe' in mon.mname \
    # or 'were' in mon.mname or 'unicorn' in mon.mname or 'elf' in mon.mname or 'leocrotta' in mon.mname \
    # or 'mimic' in mon.mname
    return is_pet or mon.mname in INSECTS


def _adjacent_turns(agent, monster):
    """Turns this monster has stayed adjacent to us (a gap of more than 3 turns resets it)."""
    _, y, x, mon, _ = monster
    bl = agent.blstats
    rec = agent.__dict__.setdefault('_adjacent_since', {})
    key = mon.mname
    if max(abs(int(y) - bl.y), abs(int(x) - bl.x)) > 1:
        return 0
    first, last = rec.get(key, (bl.time, bl.time))
    if bl.time - last > 3:
        first = bl.time
    rec[key] = (first, bl.time)
    return bl.time - first


def consider_melee_only_ranged_if_hp_full(agent, monster):
    name = monster[3].mname
    bl = agent.blstats
    # cornered by a gelatinous cube (a tiny Minetown shop, no throwing near the Watch): stepping away
    # failed, and standing still let its paralysing touches kill an XL9 from 90 HP -- hit it instead
    if name == 'gelatinous cube':
        return _adjacent_turns(agent, monster) >= 6 and bl.hitpoints >= 0.4 * bl.max_hitpoints
    # their passive cold does nothing to a cold-resistant Valkyrie
    if name in ('brown mold', 'blue jelly') and \
            (bl.hitpoints == bl.max_hitpoints or agent.character.role == agent.character.VALKYRIE):
        return True
    # (2026-10-09) PASSIVE_MELEE: uhitm.c passive() -- acid blob d(1,8) acid on half the hits, red mold d(4,4) fire
    # on 2/3, green mold d(2,4) acid, yellow mold stun; each dies in 1-3 hits. Ranged-only made fight2 dance beside
    # them with nothing to throw: dbg183 s10372 danced N/S beside an acid blob, 73 stalls, 11,000 turns at XL 4 on
    # Dlvl 1, starved. With HP for 3 worst-case splashes and no mobile hostile adjacent (stun), hit them.
    worst = PASSIVE_MELEE_WORST.get(name) if jf_config.PASSIVE_MELEE else None
    if worst is not None and bl.hitpoints >= max(0.7 * bl.max_hitpoints, 3 * worst) and \
            not agent._mobile_hostile_adjacent():
        return True
    return False


PASSIVE_MELEE_WORST = {'acid blob': 8, 'red mold': 16, 'green mold': 8, 'yellow mold': 8}
