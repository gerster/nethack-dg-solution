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
    limits=sokorecover.Limits(seconds=1,states=100000,expansions=75000,memory_mb=128)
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


if __name__=='__main__':
    import sys
    payload=sys.stdin.read(1048577)
    if len(payload)>1048576:raise ValueError('Public board too large')
    print(json.dumps(_certify_geometry_local(json.loads(payload))))
