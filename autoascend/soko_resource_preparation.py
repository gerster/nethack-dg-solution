"""Public resource prerequisites for an already blocked solver task.

No puzzle search or model consultation. Only an immutable orthogonal wall
corner certifies an expendable boulder; transient box freezes do not.
Mechanics: NetHack 3.6.7 zap.c:1950-1960,4720-4755; objects.c:1118;
trap.c:5443-5453. Counted pickup ports existing Inventory.pickup.
"""
from collections import deque
import copy
import json

from nle import nethack as nh
from . import jf_config, utils
from .command_protocol import at_command_boundary
from .exceptions import AgentPanic
from .glyph import G, Hunger
from .item import Item
from .level import Level


def path_to(passable, start, goal, solid):
    """Known dry walking only, including Sokoban's diagonal squeeze rule."""
    h,w=passable.shape;prev={start:None};queue=deque([start])
    solid=solid|~passable
    while queue:
        y,x=queue.popleft()
        if (y,x)==goal:
            path=[];q=goal
            while q is not None:path.append(q);q=prev[q]
            return list(reversed(path))
        for dy,dx in ((-1,0),(0,-1),(0,1),(1,0),(-1,-1),(-1,1),(1,-1),(1,1)):
            q=(y+dy,x+dx)
            if not(0<=q[0]<h and 0<=q[1]<w)or q in prev or not passable[q]:continue
            if dy and dx and solid[y+dy,x] and solid[y,x+dx]:continue
            prev[q]=(y,x);queue.append(q)
    return None


def corner_candidates(walls,passable,boulders,holes,start,front):
    """Certify by immutable walls, never by other boulders/unknown squares."""
    h,w=walls.shape;solid=walls|boulders;rows=[]
    for y,x in zip(*boulders.nonzero()):
        y,x=int(y),int(x)
        if not(0<y<h-1 and 0<x<w-1)or (y,x)==front or holes[y,x]:continue
        if not((walls[y-1,x]or walls[y+1,x])and(walls[y,x-1]or walls[y,x+1])):continue
        for dy,dx in ((-1,0),(0,-1),(0,1),(1,0)):
            stance=(y+dy,x+dx)
            if not passable[stance]:continue
            path=path_to(passable,start,stance,solid)
            if path is not None and len(path)<=21:
                rows.append(dict(corner=[y,x],stance=list(stance),path=[list(p)for p in path],certificate='immutable_orthogonal_wall_corner'))
    return sorted(rows,key=lambda r:(len(r['path']),r['corner'],r['stance']))


def _maps(a):
    lv=a.current_level();g=a.glyphs
    walls=utils.isin(lv.objects,G.WALL)|utils.isin(g,G.WALL)
    boxes=a.global_logic.soko_boulders().copy()
    holes=utils.isin(lv.objects,G.TRAPS)
    blocked=(walls|boxes|holes|utils.isin(lv.objects,G.DOORS)|utils.isin(g,G.DOORS)
             |a.monster_tracker.monster_mask|utils.isin(g,G.INVISIBLE_MON))
    dry=lv.walkable|utils.isin(lv.objects,G.FLOOR|G.STAIR_UP|G.STAIR_DOWN)
    return walls,dry&~blocked,boxes,holes


def headroom(a):
    b=a.blstats
    # Public nominal capacity (hack.c weight_cap). Unobserved wounded legs can
    # reduce it: pickup must verify burden and undo this job's new rocks before
    # returning control. Known tighter capacity observations remain binding.
    cap=max(0,min(1000,(int(b.strength_percentage)+int(b.constitution))*25+50))
    bound=getattr(a,'_cap_bound',None)
    if bound is not None and b.time<bound[1]:cap=min(cap,int(bound[0]))
    if b.time<getattr(a,'_squeeze_cap_until',-1):cap=min(cap,550)
    return max(0,cap-int(a.inventory.items.total_weight))


def safe(a,own_luck_lock=None):
    b=a.blstats;inv=a.inventory
    if (a.current_level().key()!=(Level.SOKOBAN,1)or not at_command_boundary(a)
        or a.in_atom_operation or getattr(a,'_haiku_item_transaction',False)or any(a.last_observation['misc'])
        or not getattr(inv.items,'_inventory_valid',False)
        or b.hitpoints*4<b.max_hitpoints*3 or b.hunger_state>=Hunger.HUNGRY
        or b.carrying_capacity or int(a.last_observation['blstats'][nh.NLE_BL_CONDITION])
        or a.character.prop.polymorph or a.hostile_near(3)
        or (b.time<getattr(a,'_luck_penalty_until',-1)and getattr(a,'_luck_penalty_until',-1)!=own_luck_lock)
        or inv.carried_nutrition()<600):return False
    # Unidentified gray stones could prevent negative Luck from timing out.
    if any(i.category==nh.GEM_CLASS and any(o.name in ('luckstone','loadstone','touchstone','flint')for o in i.objs)
           and not(i.is_unambiguous()and i.object.name in ('touchstone','flint'))for i in inv.items):return False
    return True


def owns_discretionary_inventory(a):
    owner=getattr(a.global_logic,'_resource_preparation',None)
    j=owner.job if owner is not None else None
    return bool(jf_config.SOKO_CORNER_AMMO and j and tuple(j['level'])==a.current_level().key()
                and a.blstats.time-j['started']<=100 and j['ticks']<=80
                and safe(a,own_luck_lock=j.get('own_luck_lock')))


class ResourcePreparation:
    """One bounded preparation owner, resumed before the solver selects a stage."""
    def __init__(self,logic):
        self.logic=logic;self.job=None;self.last=None;self.assessment=None;self.attempted=set();self.retired={}

    def public(self):
        return copy.deepcopy(dict(schema='blocked_task_preparation_v1',active=self.job,last=self.last,assessment=self.assessment))

    def stage_count_offset(self,key,physical=None):
        # Only BotHack's script index, never the physical board or recovery mask.
        return len(self.retired.get(key,set())-(set()if physical is None else set(physical)))

    def propose(self,stance,front,waited,remaining_throws):
        a=self.logic.agent
        def decline(reason):
            self.assessment=dict(objective='replenish_blocker_ammunition',available=False,missing_public_prerequisite=reason)
            return None
        if not jf_config.SOKO_CORNER_AMMO:return decline('feature_not_qualified')
        if self.job:return decline('preparation_already_owned')
        if waited<60:return decline('persistent_blocker_evidence')
        if remaining_throws<12:return decline('bounded_clearance_attempt_budget')
        if not safe(a):return decline('calm_fed_public_state_and_prayer_reserve')
        key=a.current_level().key();binding=(key,tuple(stance),tuple(front))
        if binding in self.attempted:return decline('already_attempted_for_this_blocker')
        if headroom(a)<120 or a.inventory.items.free_slots()<1:return decline('public_pack_headroom')
        if a._feye_junk()is not None or a.inventory.get_best_ranged_set()[1]is not None:return decline('use_existing_ammunition_first')
        wand=next((i for i in a.inventory.items if i.is_wand()and i.is_unambiguous()and i.object.name=='striking'
                   and i.status!=Item.CURSED and i.shop_status==Item.NOT_SHOP and not a.inventory.is_known_empty(i)),None)
        if wand is None:return decline('owned_known_striking_not_known_empty')
        walls,walk,boxes,holes=_maps(a);here=(int(a.blstats.y),int(a.blstats.x))
        dy,dx=front[0]-stance[0],front[1]-stance[1]
        if abs(dy)+abs(dx)!=1:return decline('bound_cardinal_push')
        target=(front[0]+dy,front[1]+dx)
        if (here!=tuple(stance)or not(0<=front[0]<boxes.shape[0]and 0<=front[1]<boxes.shape[1])or not boxes[tuple(front)]
            or not(0<=target[0]<boxes.shape[0]and 0<=target[1]<boxes.shape[1])
            or a.monster_tracker.peaceful_monster_mask[target]):return decline('unchanged_nonpeaceful_blocked_task')
        c=corner_candidates(walls,walk,boxes,holes,here,tuple(front))
        if not c:return decline('reachable_immutable_wall_corner_spare')
        confirmed=self.logic.__dict__.get('_bh_prev_b',{}).get(key)
        if confirmed is None:return decline('solver_stage_boulder_accounting')
        c=[row for row in c if (row['corner'][1],row['corner'][0]+1)in confirmed]
        if not c:return decline('spare_counted_by_current_solver_stage')
        self.assessment=dict(objective='replenish_blocker_ammunition',available=True,missing_public_prerequisite=None)
        return dict(schema='blocked_task_preparation_v1',objective='replenish_blocker_ammunition',
                    level=list(map(int,key)),return_stance=list(map(int,stance)),essential_front=list(map(int,front)),
                    blocked_target=list(target),blocked_target_glyph=int(a.glyphs[target]),
                    corner=c[0]['corner'],stance=c[0]['stance'],certificate=c[0]['certificate'],
                    wand_ref=a.inventory.items.get_letter(wand),wand_text=wand.text,
                    count=12,phase='approach',started=int(a.blstats.time),ticks=0,
                    observed_step=int(a.step_count),waited=int(waited),remaining_throws=int(remaining_throws),
                    completion='Observed bounded rock pickup and return; original solver owns clearance/push.',
                    costs='One striking charge and -1 Luck; prayer unavailable until normal Luck recovery.')

    def start(self,proposal):
        if self.job is not None:return False
        fresh=self.propose(tuple(proposal['return_stance']),tuple(proposal['essential_front']),
                           proposal['waited'],proposal['remaining_throws'])
        if fresh!=proposal:return False
        self.job=copy.deepcopy(proposal)
        self.attempted.add((tuple(proposal['level']),tuple(proposal['return_stance']),tuple(proposal['essential_front'])))
        self.logic.agent.log('RESOURCE_PREPARATION '+json.dumps(self.public(),sort_keys=True))
        return True

    def _finish(self,outcome):
        self.last=dict(**self.job,outcome=outcome);self.job=None
        self.logic.agent.log('RESOURCE_PREPARATION '+json.dumps(self.public(),sort_keys=True))

    def advance(self):
        """Return True when this owner acted/yielded; False releases the solver."""
        try:return self._advance()
        except (AgentPanic,AssertionError) as error:
            if self.job is not None:
                self.job['executor_error']=str(error)
                self._finish('executor_interrupted')
            return True

    def _advance(self):
        j=self.job
        if j is None:return False
        a=self.logic.agent;key=a.current_level().key();j['ticks']+=1
        # Emergencies remain higher-priority. Keep an explicit interrupted result.
        if (not jf_config.SOKO_CORNER_AMMO or tuple(j['level'])!=key or j['ticks']>80
            or a.blstats.time-j['started']>100):self._finish('aborted_changed_or_expired');return False
        if not at_command_boundary(a)or a.in_atom_operation:return True
        # A completed fracture incurs our own Luck lock; do not reject that lock.
        calm=safe(a,own_luck_lock=j.get('own_luck_lock'))
        if not calm:self._finish('interrupted_unsafe');return False
        walls,walk,boxes,holes=_maps(a);here=(int(a.blstats.y),int(a.blstats.x));corner=tuple(j['corner'])
        if (not boxes[tuple(j['essential_front'])]
            or a.monster_tracker.peaceful_monster_mask[tuple(j['blocked_target'])]):self._finish('aborted_blocked_task_changed');return False
        target_glyph=int(a.glyphs[tuple(j['blocked_target'])])
        if (target_glyph!=j['blocked_target_glyph']and target_glyph not in G.INVISIBLE_MON
            and not nh.glyph_is_monster(target_glyph)):
            self._finish('aborted_blocker_observation_changed');return False
        if j['phase']=='approach':
            options=corner_candidates(walls,walk,boxes,holes,here,tuple(j['essential_front']))
            if not any(tuple(c['corner'])==corner and c['stance']==j['stance']for c in options):self._finish('aborted_corner_or_route_changed');return False
            goal=tuple(j['stance'])
        elif j['phase']=='collect':goal=corner
        else:goal=tuple(j['return_stance'])
        if here!=goal:
            path=path_to(walk,here,goal,walls|boxes)
            if path is None:self._finish('aborted_route_unavailable');return False
            a.move(*path[1]);return True
        if j['phase']=='approach':
            wand=next((i for i in a.inventory.items if a.inventory.items.get_letter(i)==j['wand_ref']and i.text==j['wand_text']),None)
            if wand is None or a.inventory.is_known_empty(wand)or wand.status==Item.CURSED:self._finish('aborted_wand_changed');return False
            fractured=False
            try:a.zap(wand,a.calc_direction(*here,*corner))
            finally:
                fractured='falls apart' in a.message or 'crumbling sound' in a.message
                if fractured:
                    # Preserve physical/script accounting even if UI parsing
                    # raises after the engine already fractured the boulder.
                    self.retired.setdefault(key,set()).add(corner)
                    lv=a.current_level()
                    if getattr(a,'_boulder_msg_t',None)!=a.blstats.time:
                        a._boulder_msg_t=a.blstats.time;lv.soko_broken=getattr(lv,'soko_broken',0)+1
                    a._luck_penalty_until=int((a.blstats.time//600+1)*600+2)
                    j['own_luck_lock']=a._luck_penalty_until
            if not fractured:self._finish('no_public_fracture');return True
            j['phase']='collect';return True
        if j['phase']=='collect':
            a.inventory.get_items_below_me()
            rock=next((i for i in a.inventory.items_below_me or []if i.is_unambiguous()and i.object.name=='rock'and i.shop_status==Item.NOT_SHOP),None)
            requested=min(j['count'],int(rock.count),headroom(a)//10)if rock is not None else 0
            if requested<1:self._finish('aborted_pickup_changed');return False
            before=sum(i.count for i in a.inventory.items if i.is_unambiguous()and i.object.name=='rock')
            a.inventory.pickup(rock,requested);a.inventory.items.update(force=True)
            after=sum(i.count for i in a.inventory.items if i.is_unambiguous()and i.object.name=='rock')
            if after-before!=requested or a.blstats.carrying_capacity:
                # Only undo rocks added by this pickup, never the older pack.
                added=after-before
                if added>0:
                    fresh=next(i for i in a.inventory.items if i.is_unambiguous()and i.object.name=='rock')
                    a.inventory.drop(fresh,added,smart=False)
                self._finish('pickup_refused_or_rolled_back');return True
            j['acquired_count']=int(after-before)
            j['phase']='return';return True
        self._finish('ammunition_ready_returned_to_solver');return False
