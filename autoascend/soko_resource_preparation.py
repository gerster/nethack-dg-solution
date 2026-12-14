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


def corner_candidates(walls,passable,boulders,holes,start,front,max_route=21):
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
            if path is not None and len(path)<=max_route:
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


def headroom(a, burden_limit=0):
    b=a.blstats
    # Public nominal capacity (hack.c weight_cap). Unobserved wounded legs can
    # reduce it: pickup must verify burden and undo this job's new rocks before
    # returning control. Known tighter capacity observations remain binding.
    cap=max(0,min(1000,(int(b.strength_percentage)+int(b.constitution))*25+50))
    bound=getattr(a,'_cap_bound',None)
    if bound is not None and b.time<bound[1]:cap=min(cap,int(bound[0]))
    if b.time<getattr(a,'_squeeze_cap_until',-1):cap=min(cap,550)
    # hack.c:3103-3113: tier1 ends before excess weight reaches cap/2.
    if burden_limit == 1:cap += (cap-1)//2
    elif burden_limit != 0:raise ValueError('Unsupported burden bound')
    return max(0,cap-int(a.inventory.items.total_weight))


def safe(a,own_luck_lock=None,allow_rollback_burden=False,*,observed_supply=False,burden_limit=0,ignore_target=None,last_resort=False):
    b=a.blstats;inv=a.inventory
    scavenge_v1 = bool(observed_supply and (jf_config.SOKO_PINNED_SCAVENGE_V1 or last_resort))
    if ignore_target is not None and scavenge_v1:
        ty, tx = ignore_target
        harmless_sessile = frozenset({'acid blob', 'yellow mold', 'green mold', 'red mold', 'brown mold',
                                      'blue jelly', 'spotted jelly', 'lichen', 'brown pudding'})
        hp_ok75 = b.hitpoints * 4 >= b.max_hitpoints * 3
        drop_cleanup = bool(jf_config.SOKO_DROP_CLEANUP_V1 and observed_supply and last_resort)
        near_hostile = any(
            max(abs(int(m[1]) - int(b.y)), abs(int(m[2]) - int(b.x))) <= 3
            and (int(m[1]), int(m[2])) != (int(ty), int(tx))
            and not a.monster_tracker.peaceful_monster_mask[m[1], m[2]]
            and (
                not drop_cleanup
                or getattr(m[3], 'mmove', 12) > 3
                or (
                    max(abs(int(m[1]) - int(b.y)), abs(int(m[2]) - int(b.x))) <= 1
                    and not (hp_ok75 and m[3].mname in harmless_sessile)
                )
            )
            for m in a.get_visible_monsters()
        )
    else:
        near_hostile = a.hostile_near(3)
    if ((a.current_level().key()[0]!=Level.SOKOBAN if observed_supply else a.current_level().key()!=(Level.SOKOBAN,1))or not at_command_boundary(a)
        or a.in_atom_operation or getattr(a,'_haiku_item_transaction',False)or any(a.last_observation['misc'])
        or not getattr(inv.items,'_inventory_valid',False)
        or (b.hitpoints*2<b.max_hitpoints if (observed_supply and last_resort) else b.hitpoints*4<b.max_hitpoints*3)
        or (b.hunger_state>=Hunger.WEAK if (observed_supply and jf_config.SOKO_AMMO_HOARD_V2) else b.hunger_state>=Hunger.HUNGRY)
        or b.carrying_capacity > burden_limit + int(allow_rollback_burden)
        or int(a.last_observation['blstats'][nh.NLE_BL_CONDITION])
        or a.character.prop.polymorph or near_hostile
        # Fracture preparation adds Sokoban guilt. Observed-stock jobs walk a
        # dry, non-squeezing route and pick up typed projectiles, not boulders
        # (pickup.c:1487-1557; hack.c:344-375; trap.c:5435-5442).
        or (not observed_supply and b.time<getattr(a,'_luck_penalty_until',-1)
            and getattr(a,'_luck_penalty_until',-1)!=own_luck_lock)
        or (not (observed_supply and jf_config.SOKO_AMMO_HOARD_V2) and inv.carried_nutrition()<600)):return False
    # Unidentified gray stones could prevent negative Luck from timing out.
    # Observed floor pickup incurs zero Luck cost, so do not block it under SOKO_PINNED_SCAVENGE_V1.
    if (not scavenge_v1) and any(i.category==nh.GEM_CLASS and any(o.name in ('luckstone','loadstone','touchstone','flint')for o in i.objs)
           and not(i.is_unambiguous()and i.object.name in ('touchstone','flint'))for i in inv.items):return False
    return True


def owns_discretionary_inventory(a, *, include_earth=True):
    if include_earth:
        from .soko_earth_preparation import pending_here
        if pending_here(a):return True
    owner=getattr(a.global_logic,'_resource_preparation',None)
    j=owner.job if owner is not None else None
    mr = j.get('max_route', 21) if j else 21
    max_t = 240 if mr > 45 else (160 if mr > 21 else 100)
    max_ticks = 220 if mr > 45 else (140 if mr > 21 else 80)
    return bool(owner is not None and owner.enabled() and j and tuple(j['level'])==a.current_level().key()
                and a.blstats.time-j['started']<=max_t and j['ticks']<=max_ticks
                and owner.job_safe(j,allow_rollback=j['phase']=='rollback'))


class ResourcePreparation:
    """One bounded preparation owner, resumed before the solver selects a stage."""
    def __init__(self,logic):
        self.logic=logic;self.job=None;self.last=None;self.assessment=None;self.attempted=set();self.retired={};self.active=False;self.supplies={}

    def enabled(self):
        return jf_config.SOKO_CORNER_AMMO

    def burden_limit(self,j):
        return 0

    def job_safe(self,j,allow_rollback=False):
        return safe(self.logic.agent,own_luck_lock=j.get('own_luck_lock'),allow_rollback_burden=allow_rollback)

    def wait_for_supply(self,goal):
        return False

    def public(self):
        return copy.deepcopy(dict(schema='blocked_task_preparation_v1',active=self.job,last=self.last,assessment=self.assessment,executing_step=self.active,observed_supplies=list(self.supplies.values())))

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
        key=a.current_level().key();binding=(key,tuple(stance),tuple(front))
        # Permit an existing preparation's lock only for observed, cost-free
        # supplies. Revalidate inventory and all survival guards before reads.
        if not safe(a) and not any(tuple(q['level'])==key and q['count']>0
                                   and safe(a,own_luck_lock=q.get('own_luck_lock'))
                                   for q in self.supplies.values()):
            return decline('calm_fed_public_state_and_prayer_reserve')
        if binding in self.attempted:return decline('already_attempted_for_this_blocker')
        if headroom(a)<120 or a.inventory.items.free_slots()<1:return decline('public_pack_headroom')
        if a._feye_junk()is not None or a.inventory.get_best_ranged_set()[1]is not None:return decline('use_existing_ammunition_first')
        walls,walk,boxes,holes=_maps(a);here=(int(a.blstats.y),int(a.blstats.x))
        reusable=[]
        for supply in self.supplies.values():
            if tuple(supply['level'])!=key or supply['count']<1:continue
            if not safe(a,own_luck_lock=supply.get('own_luck_lock')):continue
            route=path_to(walk,here,tuple(supply['position']),walls|boxes)
            if route is not None and len(route)<=21:reusable.append((len(route),supply))
        supply=min(reusable,key=lambda row:(row[0],row[1]['position']))[1]if reusable else None
        if supply is None and not safe(a):return decline('calm_fed_public_state_and_prayer_reserve')
        wand=next((i for i in a.inventory.items if i.is_wand()and i.is_unambiguous()and i.object.name=='striking'
                   and i.status!=Item.CURSED and i.shop_status==Item.NOT_SHOP and not a.inventory.is_known_empty(i)),None)
        if supply is None and wand is None:return decline('owned_known_striking_not_known_empty')
        dy,dx=front[0]-stance[0],front[1]-stance[1]
        if abs(dy)+abs(dx)!=1:return decline('bound_cardinal_push')
        target=(front[0]+dy,front[1]+dx)
        if (here!=tuple(stance)or not(0<=front[0]<boxes.shape[0]and 0<=front[1]<boxes.shape[1])or not boxes[tuple(front)]
            or not(0<=target[0]<boxes.shape[0]and 0<=target[1]<boxes.shape[1])
            or a.monster_tracker.peaceful_monster_mask[target]):return decline('unchanged_nonpeaceful_blocked_task')
        if supply is not None:
            self.assessment=dict(objective='replenish_blocker_ammunition',available=True,missing_public_prerequisite=None)
            return dict(schema='blocked_task_preparation_v1',objective='replenish_blocker_ammunition',
                        level=list(map(int,key)),return_stance=list(map(int,stance)),essential_front=list(map(int,front)),
                        blocked_target=list(target),blocked_target_glyph=int(a.glyphs[target]),
                        corner=list(supply['position']),stance=list(supply['position']),certificate='previous_public_counted_rock_pile',
                        count=min(12,supply['count']),phase='collect',started=int(a.blstats.time),ticks=0,
                        observed_step=int(a.step_count),waited=int(waited),remaining_throws=int(remaining_throws),
                        own_luck_lock=supply.get('own_luck_lock'),source='observed_supply',
                        completion='Fresh counted pickup, safe return and original solver handback.',
                        costs='Walking and pickup only; no new fracture or Luck cost.')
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
        kw = {'last_resort': True} if proposal.get('last_resort') else {}
        fresh=self.propose(tuple(proposal['return_stance']),tuple(proposal['essential_front']),
                           proposal['waited'],proposal['remaining_throws'],**kw)
        if fresh!=proposal:return False
        self.job=copy.deepcopy(proposal)
        self.attempted.add((tuple(proposal['level']),tuple(proposal['return_stance']),tuple(proposal['essential_front'])))
        self.logic.agent.log('RESOURCE_PREPARATION '+json.dumps(self.public(),sort_keys=True))
        return True

    def _finish(self,outcome):
        self.last=dict(**self.job,outcome=outcome);self.job=None
        self.logic.agent.log('RESOURCE_PREPARATION '+json.dumps(self.public(),sort_keys=True))

    def _match_supply_item(self, item, supply_name):
        if supply_name == '__weapon__':
            max_w = 60
            if (jf_config.P35_WAVE_A_V1 and jf_config.SOKO_COMBAT_AND_RESCUE_V2
                    and isinstance(self.job, dict) and self.job.get('last_resort')
                    and tuple(self.job.get('level', ())) == (4, 1)):
                max_w = 150
            return (item.category == nh.WEAPON_CLASS and not item.equipped and item.objs
                    and all(o.name not in ('pick-axe', 'dwarvish mattock') for o in item.objs)
                    and 'Mjollnir' not in (item.text or '')
                    and item.unit_weight(with_content=False) <= max_w)
        if supply_name == '__gem__':
            if item.category != nh.GEM_CLASS or item.equipped or not item.objs:
                return False
            # Never pick up unidentified gray stones (luckstone/loadstone/touchstone).
            if any(o.name in ('luckstone', 'loadstone', 'touchstone') for o in item.objs):
                return False
            return item.unit_weight(with_content=False) <= 15
        if supply_name == '__wand__':
            if item.category != nh.WAND_CLASS or item.equipped or not item.objs:
                return False
            inv = self.logic.agent.inventory
            if inv.is_known_empty(item) or item.comment == 'EMPT':
                return False
            if callable(getattr(item, 'has_known_empty_charges', None)) and item.has_known_empty_charges():
                return False
            ok_rays = ('cold', 'fire', 'lightning', 'magic missile')
            return any(o.name in ok_rays for o in item.objs)
        return item.is_unambiguous() and item.object.name == supply_name

    def _record_pickup(self,j):
        """Pure postcondition commit, also run while urgent preemption unwinds."""
        inv=self.logic.agent.inventory
        if not inv.items._inventory_valid:
            j['phase']='reconcile_pickup';return
        sname = j.get('supply_name', 'rock')
        rocks={inv.items.get_letter(i):i for i in inv.items if self._match_supply_item(i, sname)}
        old=j['pickup_before_rocks'];added=sum(i.count for i in rocks.values())-sum(old.values())
        changed=[ref for ref,i in rocks.items()if i.count>old.get(ref,0)]
        if added<0 or added>j['pickup_requested_count']or (added>0 and len(changed)!=1):
            j['phase']='reconcile_pickup';return
        j['pickup_observed_count']=int(added)
        if 'pickup_source_count' in j:
            # Observed count minus verified own pickup is a remembered offer,
            # never a guarantee: revisit must freshly parse the floor pile.
            key=(tuple(j['level']),tuple(j['corner']))
            self.supplies[key]=dict(level=list(j['level']),position=list(j['corner']),
                                    count=max(0,j['pickup_source_count']-int(added)),
                                    observed_step=j['pickup_source_step'],own_luck_lock=j.get('own_luck_lock'))
        if added==j['pickup_requested_count']and self.logic.agent.blstats.carrying_capacity<=self.burden_limit(j):
            j['acquired_count']=int(added);j['phase']='return'
        else:
            j['rollback_count']=int(added);j['rollback_ref']=changed[0]if changed else None;j['phase']='rollback'

    def _rollback(self,j):
        a=self.logic.agent;inv=a.inventory
        if not self.job_safe(j,allow_rollback=True):return False
        # An emergency may have already used/dropped some rocks. Never remove
        # more than this pickup added or reduce the older public pack total.
        # Legacy pickup_before_rocks is bound to this job's supply_name.
        sname = j.get('supply_name', 'rock')
        rocks={inv.items.get_letter(i):i for i in inv.items if self._match_supply_item(i, sname)}
        excess=max(0,sum(i.count for i in rocks.values())-sum(j['pickup_before_rocks'].values()))
        rock=rocks.get(j['rollback_ref'])
        if excess and rock is None:
            self._finish('unverified_rollback_binding');return False
        count=min(j['rollback_count'],excess,rock.count)if rock is not None else 0
        if count:
            with a.inventory_transaction():inv.drop(rock,count,smart=False)
        self._finish('pickup_refused_or_rolled_back');return True

    def advance(self):
        """Return True when this owner acted/yielded; False releases the solver."""
        if self.active:return True
        self.active=True
        try:return self._advance()
        except (AgentPanic,AssertionError) as error:
            if self.job is not None:
                self.job['executor_error']=str(error)
                self._finish('executor_interrupted')
            return True
        finally:self.active=False

    def _advance(self):
        j=self.job
        if j is None:return False
        a=self.logic.agent;key=a.current_level().key();j['ticks']+=1
        # Emergencies remain higher-priority. Keep an explicit interrupted result.
        mr = j.get('max_route', 21)
        max_t = 240 if mr > 45 else (160 if mr > 21 else 100)
        max_ticks = 220 if mr > 45 else (140 if mr > 21 else 80)
        if (not self.enabled() or tuple(j['level'])!=key or j['ticks']>max_ticks
            or a.blstats.time-j['started']>max_t):self._finish('aborted_changed_or_expired');return False
        if not at_command_boundary(a)or a.in_atom_operation:return True
        if j['phase']=='reconcile_pickup':
            with a.inventory_transaction():a.inventory.items.update()
            self._record_pickup(j)
            if j['phase']=='reconcile_pickup':self._finish('unverified_pickup');return False
        if j['phase']=='rollback':return self._rollback(j)
        # A completed fracture incurs our own Luck lock; do not reject that lock.
        calm=self.job_safe(j)
        if not calm:
            # Retain the bound obligation while the existing outer survival and
            # combat strategies own the next action; expiry still bounds it.
            j['suspended_reason']='unsafe_public_state'
            return True
        j.pop('suspended_reason',None)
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
            if path is None:
                if j['phase']=='collect' and self.wait_for_supply(goal):return True
                self._finish('aborted_route_unavailable');return False
            # atom_operation invokes update callbacks before its caller resumes.
            # Port tool_equipment.active/inventory_transaction: routine work
            # cannot preempt this same owner before its postcondition commits.
            # Emergency preemption is still allowed and unwinds the context.
            with a.inventory_transaction():a.move(*path[1])
            return True
        if j['phase']=='approach':
            wand=next((i for i in a.inventory.items if a.inventory.items.get_letter(i)==j['wand_ref']and i.text==j['wand_text']),None)
            if wand is None or a.inventory.is_known_empty(wand)or wand.status==Item.CURSED:self._finish('aborted_wand_changed');return False
            fractured=False
            with a.inventory_transaction():
                try:a.zap(wand,a.calc_direction(*here,*corner))
                finally:
                    fractured='falls apart' in a.message or 'crumbling sound' in a.message
                    if fractured:
                        # Commit even if an emergency unwinds after the effect.
                        self.retired.setdefault(key,set()).add(corner)
                        lv=a.current_level()
                        if getattr(a,'_boulder_msg_t',None)!=a.blstats.time:
                            a._boulder_msg_t=a.blstats.time;lv.soko_broken=getattr(lv,'soko_broken',0)+1
                        a._luck_penalty_until=int((a.blstats.time//600+1)*600+2)
                        j['own_luck_lock']=a._luck_penalty_until
                        j['phase']='collect'
            if not fractured:self._finish('no_public_fracture');return True
            return True
        if j['phase']=='collect':
            with a.inventory_transaction():
                a.inventory.get_items_below_me()
                sname = j.get('supply_name', 'rock')
                rock=next((i for i in a.inventory.items_below_me or []if self._match_supply_item(i, sname)and i.shop_status==Item.NOT_SHOP),None)
                requested=min(j['count'],int(rock.count),headroom(a,self.burden_limit(j))//max(1,int(rock.unit_weight(with_content=False))))if rock is not None else 0
                if requested<1:
                    self.supplies.pop((key,corner),None)
                    self._finish('aborted_pickup_changed');return False
                j['pickup_source_count']=int(rock.count)
                j['pickup_source_step']=int(a.step_count)
                j['pickup_before_rocks']={a.inventory.items.get_letter(i):int(i.count)for i in a.inventory.items if self._match_supply_item(i, sname)}
                j['pickup_requested_count']=int(requested)
                try:a.inventory.pickup(rock,requested)
                finally:self._record_pickup(j)
                if (jf_config.SOKO_DROP_CLEANUP_V1 and j.get('last_resort')
                        and j['phase'] == 'return' and j.get('batch_picked', 0) < 6
                        and a.inventory.items.free_slots() >= 1):
                    a.inventory.get_items_below_me()
                    rem_h = headroom(a, self.burden_limit(j))
                    more = any(
                        self._match_supply_item(it, sname) and it.shop_status == Item.NOT_SHOP
                        and rem_h >= max(1, int(it.unit_weight(with_content=False)))
                        for it in (a.inventory.items_below_me or ())
                    )
                    if more:
                        j['batch_picked'] = j.get('batch_picked', 0) + 1
                        j['phase'] = 'collect'
            if j['phase']=='rollback':return self._rollback(j)
            return True
        self._finish('ammunition_ready_returned_to_solver');return False
