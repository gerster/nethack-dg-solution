"""Remember publicly observed attack-wand use independently of response thresholds.
NetHack3.6.7 muse.c:167-189 exposes visible zap messages, not hidden charges.
"""
import re
import nle.nethack as nh
from . import objects as O

ZAP=re.compile(r'\bThe ([^.!?]+?) zaps an? (?:wand|[a-z ]+wand) of (striking|magic missile|fire|cold|lightning|sleep|death)\b')

def observe(agent, observation):
    bl=observation['blstats']
    if int(bl[nh.NLE_BL_CONDITION]) & nh.BL_MASK_HALLU:
        return
    message=bytes(observation['message']).decode('latin1').rstrip('\x00')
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
