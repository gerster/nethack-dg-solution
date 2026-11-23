"""Remember publicly observed attack-wand use independently of response thresholds.
NetHack3.6.7 muse.c:167-189 exposes visible zap messages, not hidden charges.
"""
import re
import nle.nethack as nh
from . import objects as O
from . import jf_config

ZAP=re.compile(r'\bThe ([^.!?]+?) zaps an? (?:wand|[a-z ]+wand) of (striking|magic missile|fire|cold|lightning|sleep|death)\b')
_ELEMENTAL_HIT = re.compile(
    r'\bThe ([\w -]+?) zaps an? (?:[\w -]+ )?wand(?: of [\w -]+)?[!.]\s+'
    r'The bolt of (?:fire|cold|lightning) hits you[!.]'
)

def observe(agent, observation):
    bl=observation['blstats']
    if int(bl[nh.NLE_BL_CONDITION]) & nh.BL_MASK_HALLU:
        return
    message=bytes(observation['message']).decode('latin1').rstrip('\x00')
    previous = getattr(agent, 'blstats', None)
    if jf_config.DECISION1_RAY_REPLY_BEFORE_PRAYER and previous is not None:
        hit = _ELEMENTAL_HIT.search(message)
        if hit:
            level = int(bl[nh.NLE_BL_DNUM]), int(bl[nh.NLE_BL_DLEVEL])
            damage = int(previous.hitpoints) - int(bl[nh.NLE_BL_HP])
            # muse.c:1425-1431 can report the wand appearance before identifying it.
            # Keep the hit across a More page by binding the raw site and turn.
            if damage > 0 and level == (previous.dungeon_number, previous.level_number):
                site = int(bl[nh.NLE_BL_Y]), int(bl[nh.NLE_BL_X])
                agent._incoming_elemental_ray = (hit[1], level, site, int(bl[nh.NLE_BL_TIME]), damage)
    if not jf_config.ESCAPE_ZAPPERS:
        return
    for match in ZAP.finditer(message):
        row=(match[1],match[2],int(bl[nh.NLE_BL_TIME]))
        level=(int(bl[nh.NLE_BL_DNUM]),int(bl[nh.NLE_BL_DLEVEL]))
        changed=(getattr(agent,'_zapper',None)!=row or getattr(agent,'_zapper_level',None)!=level)
        agent._zapper=row
        agent._zapper_level=level
        if changed and getattr(agent,'blstats',None) is not None:
            agent.log(f'ZAPPER observed public: {row[0]} / {row[1]} at {level} native turn {row[2]}')


def recent(agent):
    row=getattr(agent,'_zapper',None)
    if row is None or not 0<=int(agent.blstats.time)-row[2]<=15:
        return None
    if getattr(agent,'_zapper_level',None)!=agent.current_level().key():
        return None
    if agent.character.prop.hallu:
        return None
    return row


def known_death_ray_protection(agent):
    # Public equipped type facts only; unknown gear does not establish protection.
    # zap.c:3836-3857,4216-4230: antimagic or reflection protects from this ray.
    return any(i.equipped and i.is_unambiguous() and
               getattr(i.object,'power',None) in (O.ANTIMAGIC,O.REFLECTING)
               for i in agent.inventory.items)


def lethal_ray_warning(agent):
    row=recent(agent)
    return bool(row and row[1]=='death' and not known_death_ray_protection(agent))


def ready_reply_to_ray(agent):
    """Return an immediately available shot at the attacker during HP-only rescue."""
    from .combat.fight_heur import permitted_ranged_set, ranged_priority
    from .command_protocol import at_command_boundary
    from .glyph import G
    from .level import Level

    hit = getattr(agent, '_incoming_elemental_ray', None)
    b = agent.blstats
    if (hit is None or b.dungeon_number != Level.DUNGEONS_OF_DOOM or b.depth > 8
            or b.prop_mask or b.carrying_capacity or agent.character.prop.polymorph
            or agent.in_atom_operation or not at_command_boundary(agent)
            or agent.last_prayer_turn is None or agent.is_safe_to_pray(1000)):
        return None
    name, level, origin, turn, damage = hit
    here = b.y, b.x
    if (level != agent.current_level().key() or origin != here or not 0 <= b.time - turn <= 1
            or b.hitpoints > damage or agent._instant_escape_ok()):
        return None

    def on_shooting_line(source, target):
        dy, dx = abs(source[0] - target[0]), abs(source[1] - target[1])
        return dy == 0 or dx == 0 or dy == dx

    monsters = agent.get_visible_monsters()
    shooters = [(y, x) for _, y, x, mon, _ in monsters if mon.mname == name]
    if len(shooters) != 1 or not on_shooting_line(here, shooters[0]):
        return None
    shooter, = shooters
    current = agent.current_level()
    walking = agent.walking_bfs()
    if any(walking[p] == 1 and current.was_on[p] and current.objects[p] not in G.TRAPS
           and not on_shooting_line(shooter, p) and max(abs(p[0] - shooter[0]), abs(p[1] - shooter[1])) > 1
           for p in agent.neighbors(*here, shuffle=False)):
        return None

    launcher, ammo = permitted_ranged_set(agent, use_reserved_ammunition=True)
    if (ammo is None or ammo not in agent.inventory.items.all_items or ammo is agent.inventory.items.main_hand
            or (launcher is not None and not launcher.equipped)):
        return None
    dy = int(shooter[0] > here[0]) - int(shooter[0] < here[0])
    dx = int(shooter[1] > here[1]) - int(shooter[1] < here[1])
    shot = ranged_priority(agent, dy, dx, monsters, use_reserved_ammunition=True)
    if shot is None or shot[1:3] != shooter:
        return None
    return ammo, agent.calc_direction(*here, *shooter, allow_nonunit_distance=True)
