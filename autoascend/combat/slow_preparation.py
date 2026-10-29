"""Opt-in bounded slow-monster preparation before a dangerous approach.

Public legality is separate from urgency selection. Immediate bolt/path and
resistance mechanics: NetHack3.6.7 zap.c:180-193,3047,3428-3453;
visible slowing receipt/speed transition: worn.c:244-315. No sleep rays.
"""
import copy,json
from nle import nethack as nh
from .. import jf_config
from ..command_protocol import at_command_boundary
from ..glyph import G
from ..item import Item
from .monster_utils import is_dangerous_monster,is_monster_faster,imminent_death_on_melee


def safe_path(a,dy,dx,target):
    lv=a.current_level();y,x=int(a.blstats.y),int(a.blstats.x);reached=False
    for _ in range(13):
        y+=dy;x+=dx
        if not(0<=y<a.glyphs.shape[0]and 0<=x<a.glyphs.shape[1]):return False
        remembered,shown=lv.objects[y,x],a.glyphs[y,x]
        # bhit processes an occupant before the terrain stop (including a
        # wall-phasing peaceful). Check friend/ownership evidence first.
        if (shown in G.PETS or a.monster_tracker.peaceful_monster_mask[y,x]
                or lv.shop[y,x]or lv.shop_interior[y,x]):return False
        # Slow cannot open/break doors. They and walls stop this immediate
        # bolt; unlike a ray it cannot bounce back into the hero.
        if remembered in G.WALL or shown in G.WALL|G.DOOR_CLOSED or remembered in G.DOOR_CLOSED:return reached
        if (remembered<0 or remembered in G.STONE|G.BARS|G.BOULDER|G.STATUES
                or shown in G.INVISIBLE_MON or not lv.walkable[y,x]):return False
        if (y,x)==target:reached=True
    return reached


class SlowPreparation:
    def __init__(self,agent):
        self.agent=agent;self.attempted=set();self.last=None

    def bind(self,monster):
        """Pure mechanical admission; selecting when it is worthwhile is choose()."""
        a=self.agent;b=a.blstats
        if (not jf_config.SLOW_MONSTER_PREPARATION or not at_command_boundary(a)
                or a.in_atom_operation or getattr(a,'_haiku_item_transaction',False)or any(a.last_observation['misc'])
                or not a.inventory.items._inventory_valid or b.carrying_capacity
                or a.character.prop.blind or a.character.prop.hallu or a.character.prop.polymorph
                or int(a.last_observation['blstats'][nh.NLE_BL_CONDITION])&(nh.BL_MASK_CONF|nh.BL_MASK_STUN|nh.BL_MASK_HALLU)):return None
        _,y,x,mon,glyph=monster;y,x=int(y),int(x)
        if not(0<=y<a.glyphs.shape[0]and 0<=x<a.glyphs.shape[1]):return None
        if a.monster_tracker.peaceful_monster_mask[y,x]or int(a.glyphs[y,x])!=glyph or glyph not in G.MONS:return None
        dy,dx=y-int(b.y),x-int(b.x);distance=max(abs(dy),abs(dx))
        if not 2<=distance<=4 or (dy and dx and abs(dy)!=abs(dx))or mon.mmove<=0:return None
        key=(a.current_level().key(),int(glyph))
        if key in self.attempted:return None
        wand=next((i for i in a.inventory.items if i.is_wand()and i.is_unambiguous()
                   and i.object.name=='slow monster'and i.status!=Item.CURSED
                   and i.shop_status==Item.NOT_SHOP and not a.inventory.is_known_empty(i)),None)
        dy,dx=(dy>0)-(dy<0),(dx>0)-(dx<0)
        if wand is None or not safe_path(a,dy,dx,(y,x)):return None
        return dict(level=list(map(int,a.current_level().key())),step=int(a.step_count),
                    hero=[int(b.y),int(b.x)],target=[y,x],glyph=int(glyph),species=mon.mname,
                    wand_ref=a.inventory.items.get_letter(wand),wand_text=wand.text,direction=[dy,dx])

    def choose(self,monsters):
        # Existing dangerous-melee threshold; never spend control merely
        # because a wand is available or a healthy monster is visible.
        for m in monsters:
            if is_dangerous_monster(m)and is_monster_faster(self.agent,m)and imminent_death_on_melee(self.agent,m):
                proposal=self.bind(m)
                if proposal is not None:return proposal
        return None

    def execute(self,proposal,monsters):
        a=self.agent
        matching=next((m for m in monsters if [int(m[1]),int(m[2])]==proposal['target']and int(m[4])==proposal['glyph']),None)
        if matching is None or self.bind(matching)!=proposal:return False
        wand=next(i for i in a.inventory.items if a.inventory.items.get_letter(i)==proposal['wand_ref'])
        # One attempt per public species/level, including interrupted or
        # resisted attempts. This conservative prototype must not empty a wand
        # by repeatedly treating the same unverified effect as new work.
        self.attempted.add((a.current_level().key(),proposal['glyph']))
        self.last=dict(**copy.deepcopy(proposal),outcome='attempted_effect_unverified')
        try:
            with a.inventory_transaction():a.zap(wand,a.calc_direction(*proposal['hero'],*proposal['target'],allow_nonunit_distance=True))
        finally:
            self.last['message']=a.message
            if 'moving' in a.message and 'slower' in a.message:self.last['outcome']='public_slowing_observed'
            a.log('SLOW_PREPARATION '+json.dumps(self.last,sort_keys=True))
        return True
