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


def certify_geometry(observation):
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
        return refuse('baseline_not_proven_deadlock:'+str(baseline.get('status')))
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
