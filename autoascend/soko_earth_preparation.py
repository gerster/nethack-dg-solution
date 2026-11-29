"""Bounded static certificate for a solver-owned earth-scroll repair.

This is hypothetical geometry, never permission to read or execute a puzzle.
The live owner must separately bind a known owned scroll, current board and
normal input, exclude conditions/polymorph/creatures, and reconcile native
outcomes before selecting a branch. No model receives a tactical action menu.

NetHack3.6.7 read.c:1651-1685 (BUC geometry/guilt),1730-1771 (self hit);
do.c:153-232 (unoccupied pit fill). BotHack sokoban.clj:271-275 supplies
fixed-item knowledge only; no solved repair policy is ported from that table.
"""
import copy
import hashlib
import json

from . import sokorecover
from .sokorecover.checker import IllegalCommand, replay, step


def board_digest(observation):
    return hashlib.sha256(json.dumps(observation, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _certify_geometry_local(observation):
    """Prove deadlock and one complete repair for EACH possible BUC outcome.

    Fixed total work: baseline plus at most twelve one-second solves, with
    100k states/75k expansions/128MB each. No stance search, retry or larger
    deadline. UNKNOWN/time limits refuse the certificate. The independent
    checker validates every accepted branch; final upstairs may not be boxed.
    """
    def refuse(reason):
        return dict(status='refused', reason=reason, executable=False)
    o=copy.deepcopy(observation)
    runtime=o.get('runtime',{})
    if (not runtime.get('ready') or runtime.get('threats') or runtime.get('temporary_obstructions')
            or runtime.get('prompt') or o.get('planning_only')):
        return refuse('not_current_unobstructed_public_geometry')
    terrain=o.get('terrain',[])
    if not terrain or any(len(row)!=len(terrain[0]) for row in terrain):
        return refuse('invalid_terrain')
    x0,y0=o['player'];height,width=len(terrain),len(terrain[0])
    B={tuple(p) for p in o['boulders']};H={tuple(t['position']) for t in o['traps']}
    if not H:return refuse('no_remaining_goals')
    if not (0<x0<width-1 and 0<y0<height-1) or terrain[y0][x0]!='.' or (x0,y0) in B|H:
        return refuse('read_stance_not_clear_floor')
    if B&H or any(t.get('kind') not in ('pit','hole') for t in o['traps']):
        return refuse('unsupported_trap_or_overlap')
    # Refuse unknown/air/lava/water/door/stair geometry in the drop area.
    if any(terrain[y][x] not in '.#' for y in range(y0-1,y0+2) for x in range(x0-1,x0+2)):
        return refuse('unsupported_drop_terrain')
    if any((x,y) in B for y in range(y0-1,y0+2) for x in range(x0-1,x0+2)):
        return refuse('drop_would_stack_boulders')
    limits=sokorecover.Limits(seconds=1,states=100000,expansions=75000,memory_mb=1024)
    baseline=sokorecover.solve(o,limits)
    if baseline.get('status')!='proven_deadlock':
        answer=refuse('baseline_not_proven_deadlock:'+str(baseline.get('status')))
        answer['baseline_details']=baseline
        return answer
    branches=[]
    upstairs={(x,y) for y,row in enumerate(terrain) for x,c in enumerate(row) if c=='<'}
    for buc in ('blessed','uncursed','cursed'):
        after=copy.deepcopy(o);boxes=set(B);holes={tuple(t['position']):t for t in o['traps']};drops=[]
        for y in range(y0-1,y0+2):
            for x in range(x0-1,x0+2):
                own=(x,y)==(x0,y0)
                if (own and buc=='blessed') or (not own and buc=='cursed') or terrain[y][x]=='#':continue
                drops.append([x,y])
                if (x,y) in holes:del holes[(x,y)]
                else:boxes.add((x,y))
        after['boulders']=[list(p) for p in sorted(boxes)]
        after['traps']=[holes[p] for p in sorted(holes)]
        candidates=[('',after)] if (x0,y0) not in boxes else []
        if not candidates:
            for key in 'hjkl':
                try:moved,_=step(after,key)
                except IllegalCommand:continue
                if tuple(moved['player']) not in {tuple(p) for p in moved['boulders']}:
                    candidates.append((key,moved))
        accepted=None
        for prelude,state in candidates:
            solved=sokorecover.solve(state,limits)
            if solved.get('status')!='solved':continue
            commands=solved['commands'];checked=replay(state,commands)
            if not checked['valid'] or not checked['complete']:continue
            # Use the independent checker to bind the self-boulder exit too.
            whole=replay(after,prelude+commands)
            if not whole['valid'] or not whole['complete']:continue
            if upstairs & {tuple(p) for p in whole['final']['boulders']}:continue
            accepted=dict(buc=buc,drop_cells=drops,post_drop=after,prelude=prelude,
                          post_prelude=state,commands=commands,independent_check=whole)
            break
        if accepted is None:return refuse('unproven_repair_branch:'+buc)
        branches.append(accepted)
    return dict(status='certified_hypothetical_repair',executable=False,
                source_board_digest=board_digest(o),baseline_status=baseline['status'],
                branches=branches,relative_luck_cost=-1,max_self_boulder_damage=20,
                limits='Static certificate only; all BUC branches, no creatures or stacking. Live admission/rebinding and native handback required.')


def admit_public(agent, observation, offset, certificate, *, observe_current):
    """Bind a static proof to a live public read opportunity; no input issued.

    A caller cannot use this receipt after any input: re-admit immediately
    before READ, then bind both native requests individually. This gate never
    clears blockers or weakens the raw radius-three creature exclusion.
    """
    from nle import nethack as nh
    from .command_protocol import at_command_boundary
    from .glyph import G, Hunger
    from .item import Item
    from .level import Level
    def refuse(reason):
        return dict(status='refused',reason=reason,executable=False)
    if (certificate.get('status')!='certified_hypothetical_repair'
            or certificate.get('executable') is not False
            or certificate.get('source_board_digest')!=board_digest(observation)):
        return refuse('unbound_geometry_certificate')
    before_step=int(agent.step_count)
    current,current_offset=observe_current()
    if (int(agent.step_count)!=before_step or tuple(current_offset)!=tuple(offset)
            or board_digest(current)!=board_digest(observation)):
        return refuse('current_public_board_changed')
    if agent.current_level().key()[0]!=Level.SOKOBAN:
        return refuse('not_sokoban')
    b=agent.blstats
    if (not getattr(agent.env,'native_interface_enabled',False)
            or not at_command_boundary(agent) or agent.in_atom_operation
            or getattr(agent,'_haiku_item_transaction',False)
            or any(agent.last_observation['misc'])):
        return refuse('not_normal_public_input')
    if (int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION])
            or agent.character.prop.polymorph or b.hitpoints<60
            or b.hitpoints*4<b.max_hitpoints*3 or b.hunger_state>=Hunger.HUNGRY
            or b.carrying_capacity>1):
        return refuse('unsafe_public_hero_state')
    if (not getattr(agent.inventory.items,'_inventory_valid',False)
            or agent.inventory.carried_nutrition()<600):
        return refuse('inventory_or_sustenance_unavailable')
    # Unknown gray stones may preserve negative Luck indefinitely.
    if any(i.category==nh.GEM_CLASS and any(o.name in ('luckstone','loadstone','touchstone','flint') for o in i.objs)
           and not(i.is_unambiguous() and i.object.name in ('touchstone','flint')) for i in agent.inventory.items):
        return refuse('unknown_luck_affecting_gray_stone')
    if b.time<getattr(agent,'_luck_penalty_until',-1):
        return refuse('outstanding_public_luck_cost')
    y,x=int(b.y),int(b.x);oy,ox=map(int,offset)
    if observation['player']!=[x-ox,y-oy]:
        return refuse('player_binding_changed')
    glyphs=agent.glyphs;h,w=glyphs.shape
    if not(3<=y<h-3 and 3<=x<w-3):
        return refuse('clipped_hazard_view')
    for yy in range(y-3,y+4):
        for xx in range(x-3,x+4):
            if (yy,xx)==(y,x):continue
            g=int(glyphs[yy,xx])
            if nh.glyph_is_monster(g) or g in G.INVISIBLE_MON:
                return refuse('raw_nearby_creature_or_collateral')
    scrolls=[i for i in agent.inventory.items if i.category==nh.SCROLL_CLASS
             and i.is_unambiguous() and i.object.name=='earth'
             and i.shop_status==Item.NOT_SHOP and i.count>0]
    if not scrolls:return refuse('no_owned_known_earth_scroll')
    scroll=min(scrolls,key=lambda i:agent.inventory.items.get_letter(i))
    ref=agent.inventory.items.get_letter(scroll)
    # All branches remain required even when public BUC happens to be known.
    if {c.get('buc') for c in certificate.get('branches',[])}!={'blessed','uncursed','cursed'}:
        return refuse('incomplete_buc_certificate')
    binding=dict(level=list(map(int,agent.current_level().key())),turn=int(b.time),
                 observation_step=int(agent.step_count),player=[y,x],offset=[oy,ox],
                 board_digest=board_digest(observation),scroll=dict(ref=ref,count=int(scroll.count),
                 glyphs=list(map(int,scroll.glyphs)),text=scroll.text),
                 request=copy.deepcopy(agent.env.native_request()))
    return dict(status='admitted_public_read',executable=False,binding=binding,
                certificate=copy.deepcopy(certificate),limits='Admission only. Rebind immediately before input; no read, clearance, hidden-state access or native effect claimed.')


def observe_public_board(agent):
    """Read-only geometry from complete public walls and a current terrain view.

    Caller refreshes #terrain before admission; this function issues no input.
    The full wall translation must match one branch-floor source layout, not a
    partial best-score map. Public trap and boulder observations stay binding.
    """
    import numpy as np
    from . import utils, soko_recover
    from .glyph import G
    from .level import Level
    from .soko_maps import MAPS, exact_wall_layout
    lv=agent.current_level()
    if lv.key()[0]!=Level.SOKOBAN or getattr(lv,'_terrain_holes_t',None)!=int(agent.blstats.time):
        raise ValueError('Current public terrain view required')
    walls=utils.isin(lv.objects,G.WALL)
    name=exact_wall_layout(walls,int(lv.key()[1]))
    if name is None:raise ValueError('Complete exact public wall layout required')
    rows=MAPS[name];ys,xs=walls.nonzero();ty,tx=min(y for y,row in enumerate(rows) for c in row if c in '-|'),min(x for row in rows for x,c in enumerate(row) if c in '-|')
    dy,dx=int(ys.min())-ty,int(xs.min())-tx
    floor=np.zeros_like(walls)
    for y,row in enumerate(rows):
        for x,c in enumerate(row):
            if c in '.+<>{':floor[dy+y,dx+x]=True
    cells=lambda mask:{(int(y),int(x)) for y,x in zip(*mask.nonzero())}
    B=cells(agent.global_logic.soko_boulders())
    H=cells(utils.isin(lv.objects,G.TRAPS))|set(getattr(lv,'soko_holes',()))
    H-=B
    doors=utils.isin(lv.objects,G.DOORS);closed=utils.isin(lv.objects,G.DOOR_CLOSED)
    result=soko_recover.observation(floor,lv.objects,doors,closed,B,H,
        (int(agent.blstats.y),int(agent.blstats.x)),cells(utils.isin(lv.objects,G.STAIR_UP)),
        cells(utils.isin(lv.objects,G.STAIR_DOWN)),lv.key())
    if result is None:raise ValueError('Public board unavailable')
    return result


def certify_geometry(observation):
    """Keep the fixed search RSS budget independent of the live NLE process.

    Only JSON public geometry crosses a fresh interpreter boundary. The worker
    retains the original per-solve budgets; no native object/credential/session
    or policy history is passed. Failure/timeout remains a refusal.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    try:
        run=subprocess.run([sys.executable,'-m','autoascend.soko_earth_preparation'],
            input=json.dumps(observation),text=True,capture_output=True,timeout=18,
            cwd=str(root),env={'PATH':os.defpath,'PYTHONPATH':str(root)})
        if run.returncode:return dict(status='refused',reason='geometry_worker_failed',executable=False)
        result=json.loads(run.stdout)
        if (not isinstance(result,dict) or result.get('executable') is not False
                or result.get('status') not in ('refused','certified_hypothetical_repair')):
            raise ValueError('Invalid worker output')
        if (result['status']=='certified_hypothetical_repair'
                and result.get('source_board_digest')!=board_digest(observation)):
            raise ValueError('Unbound worker output')
        return result
    except (subprocess.TimeoutExpired,OSError,ValueError):
        return dict(status='refused',reason='geometry_worker_unavailable_or_limited',executable=False)


def pending_here(agent):
    owner=getattr(getattr(agent,'global_logic',None),'_earth_repair',None)
    return bool(owner is not None and owner.job is not None
                and tuple(owner.job['admission']['binding']['level'])==tuple(agent.current_level().key()))


class EarthRepair:
    """One public-bound read obligation, retained until native reconciliation.

    Unwired: a production caller must own the original solver task and service
    this object before issuing another push. A refusal never authorizes a read.
    Read submission is not retried after an interrupted or ambiguous effect.
    """
    def __init__(self, agent):
        self.agent=agent
        self.job=None
        self.last=None
        self.attempted=set()

    def prepare(self, observation, offset, certificate):
        if self.job is not None:return dict(status='deferred',reason='unfinished_earth_obligation')
        admission=admit_public(self.agent,observation,offset,certificate,
                              observe_current=lambda:observe_public_board(self.agent))
        if admission['status']!='admitted_public_read':return admission
        identity=(tuple(admission['binding']['level']),admission['binding']['board_digest'],
                  tuple(admission['binding']['scroll']['glyphs']))
        if identity in self.attempted:return dict(status='refused',reason='read_already_attempted',executable=False)
        self.job=dict(phase='prepared',admission=admission,observation=copy.deepcopy(observation),
                      identity=identity,luck_recorded=False,read_receipt=None)
        return dict(status='prepared',executable=False,binding=copy.deepcopy(admission['binding']))

    def _result(self, status, reason):
        return dict(status=status,reason=reason,phase=self.job['phase'] if self.job else None)

    @staticmethod
    def _board_key(o):
        return (tuple(o['player']),frozenset(map(tuple,o['boulders'])),
                frozenset((tuple(t['position']),t['kind']) for t in o['traps']),
                tuple(o['terrain']),json.dumps(o['doors'],sort_keys=True))

    def _tail_reachable(self, observed, target, offset):
        """Public dry walking connection only; never move or push a box."""
        import numpy as np
        from nle import nethack as nh
        from .glyph import G
        from .soko_resource_preparation import path_to
        floor=np.array([[c in '.<>' for c in row] for row in observed['terrain']],dtype=bool)
        for x,y in observed['boulders']:floor[y,x]=False
        for trap in observed['traps']:
            x,y=trap['position'];floor[y,x]=False
        oy,ox=offset;a=self.agent;player=tuple(reversed(observed['player']))
        for y in range(floor.shape[0]):
            for x in range(floor.shape[1]):
                if (y,x)==player:continue
                g=int(a.glyphs[y+oy,x+ox])
                if nh.glyph_is_monster(g) or g in G.INVISIBLE_MON:floor[y,x]=False
        goal=tuple(reversed(target))
        return bool(floor[player] and floor[goal] and path_to(floor,player,goal,~floor))

    def advance(self):
        from nle.nethack import actions as A
        from .command_protocol import at_command_boundary
        a=self.agent;j=self.job
        if j is None:return dict(status='idle')
        binding=j['admission']['binding'];cert=j['admission']['certificate'];offset=tuple(binding['offset'])
        if tuple(map(int,a.current_level().key()))!=tuple(binding['level']):
            return self._result('deferred','original_level_required')
        if j['phase']=='prepared':
            current=admit_public(a,j['observation'],offset,cert,observe_current=lambda:observe_public_board(a))
            if current['status']!='admitted_public_read' or current['binding']!=binding:
                self.last=dict(outcome='stale_before_input',binding=binding);self.job=None
                return dict(status='refused',reason='read_binding_changed',executable=False)
            glyphs=binding['scroll']['glyphs']
            j['appearance_count_before']=sum(int(i.count) for i in a.inventory.items if list(i.glyphs)==glyphs)
            # Mark before input. An exception cannot cause a duplicate READ.
            j['phase']='read_submitted';self.attempted.add(j['identity'])
            with a.inventory_transaction(),a.atom_operation():
                a.env.bind_native_input(a.env.native_request(),A.Command.READ);a.step(A.Command.READ)
                request=a.env.native_request()
                if request['kind'] not in ('key','question') or not request['prompt'].startswith('What do you want to read?'):
                    return self._result('needs_reconciliation','unexpected_read_boundary')
                a.env.bind_native_input(request,ord(binding['scroll']['ref']))
                j['phase']='effect_submitted'
                # Disable boulder-count completion inference before any native
                # callback can inspect a potentially changed earth board.
                a.current_level().soko_earth=True
                a.step(ord(binding['scroll']['ref']))
                j['read_receipt']=a.message
                return self._reconcile()
        if not at_command_boundary(a):return self._result('needs_reconciliation','normal_input_required')
        with a.inventory_transaction(),a.atom_operation():
            return self._reconcile()

    def _reconcile(self):
        from nle import nethack as nh
        from . import utils, soko_recover
        from .glyph import G
        from .command_protocol import at_command_boundary
        a=self.agent;j=self.job;binding=j['admission']['binding'];cert=j['admission']['certificate']
        if not at_command_boundary(a):return self._result('needs_reconciliation','read_not_at_command')
        if j['phase']=='read_submitted':
            return self._result('needs_reconciliation','scroll_selection_not_verified_no_retry')
        # If input unwound before the caller captured text, retain uncertainty.
        if not j.get('read_receipt') or 'rumbles' not in j['read_receipt']:
            return self._result('needs_reconciliation','earth_effect_receipt_missing_no_retry')
        lv=a.current_level();lv.soko_earth=True
        if not j['luck_recorded']:
            a.add_bad_luck(1,'owned Sokoban earth repair')
            j['luck_recorded']=True
        a.inventory.items.update(force=True)
        after_count=sum(int(i.count) for i in a.inventory.items if list(i.glyphs)==binding['scroll']['glyphs'])
        if j['appearance_count_before']-after_count!=1:
            return self._result('needs_reconciliation','one_scroll_consumption_not_verified')
        if int(a.last_observation['blstats'][nh.NLE_BL_CONDITION]) or a.character.prop.polymorph:
            return self._result('needs_reconciliation','public_condition_changed')
        # soko_boulders clears the hero tile: detect and restore this one public
        # underfoot boulder in the observation before choosing an exit branch.
        a.inventory.get_items_below_me()
        own=any(i.is_unambiguous() and i.object.name=='boulder' for i in (a.inventory.items_below_me or []))
        a._soko_terrain_refresh(lv,push_boundary=True)
        observed,offset=observe_public_board(a)
        if tuple(offset)!=tuple(binding['offset']):return self._result('needs_reconciliation','map_offset_changed')
        if own:
            here=list(observed['player'])
            if here not in observed['boulders']:observed['boulders'].append(here)
        phase=j['phase']
        expected_field='post_prelude' if phase=='exit_submitted' else 'post_drop'
        matches=[c for c in cert['branches'] if self._board_key(c[expected_field])==self._board_key(observed)]
        if phase=='exit_submitted':matches=[c for c in matches if c['buc']==j['selected_buc']]
        tail_ready=False
        if len(matches)!=1 and not own:
            # Survival may move the hero while preserving native B/H. Reuse a
            # checked tail only if current dry walking reaches its original
            # start; never replay the old commands from a different position.
            matches=[c for c in cert['branches']
                     if self._board_key(c['post_prelude'])[1:]==self._board_key(observed)[1:]
                     and (phase!='exit_submitted' or c['buc']==j['selected_buc'])
                     and self._tail_reachable(observed,c['post_prelude']['player'],offset)]
            tail_ready=len(matches)==1
        if len(matches)!=1:return self._result('needs_reconciliation','native_board_does_not_match_unique_branch')
        branch=matches[0]
        if phase!='exit_submitted' and branch['prelude'] and not tail_ready:
            y,x=int(a.blstats.y),int(a.blstats.x)
            # Reading wakes monsters. Do not force an exit through a new
            # creature/collateral threat; retain the obligation for arbitration.
            h,w=a.glyphs.shape
            if any((yy,xx)!=(y,x) and (nh.glyph_is_monster(int(a.glyphs[yy,xx])) or int(a.glyphs[yy,xx]) in G.INVISIBLE_MON)
                   for yy in range(max(0,y-3),min(h,y+4)) for xx in range(max(0,x-3),min(w,x+4))):
                return self._result('deferred','new_creature_before_self_boulder_exit')
            dy,dx=soko_recover.KEY[branch['prelude']]
            j['selected_buc']=branch['buc'];j['phase']='exit_submitted'
            a.direction(a.calc_direction(y,x,y+dy,x+dx))
            return self._reconcile()
        # A native board match, not assumed BUC, selects the prechecked tail.
        oy,ox=offset
        B={(y+oy,x+ox) for x,y in observed['boulders']}
        H={(t['position'][1]+oy,t['position'][0]+ox) for t in observed['traps']}
        P=(branch['post_prelude']['player'][1]+oy,branch['post_prelude']['player'][0]+ox)
        stairs={(y+oy,x+ox) for y,row in enumerate(observed['terrain']) for x,c in enumerate(row) if c=='<'}
        plan,n,left,bad=soko_recover.plan_map(branch['commands'],B,H,P,forbid=stairs)
        if left or bad is not None or (H and not n):
            return self._result('needs_reconciliation','verified_tail_not_installable')
        gl=a.global_logic;gl.__dict__.setdefault('_endgame_plan',{})[(lv.key(),False)]=plan
        gl.__dict__.setdefault('_soko_recover_mode',set()).add(lv.key())
        self.last=dict(outcome='native_repair_handed_back',binding=binding,observed_buc_geometry=branch['buc'],
                       consumed_count=1,luck_recorded=j['luck_recorded'],remaining_holes=len(H),pushes=n,
                       turn=int(a.blstats.time),normal_command=True,relocated_public_hero=tail_ready)
        self.job=None;a.log('SOKO EARTH '+json.dumps(self.last,sort_keys=True))
        return dict(status='completed',receipt=copy.deepcopy(self.last))


if __name__=='__main__':
    import sys
    payload=sys.stdin.read(1048577)
    if len(payload)>1048576:raise ValueError('Public board too large')
    print(json.dumps(_certify_geometry_local(json.loads(payload))))
