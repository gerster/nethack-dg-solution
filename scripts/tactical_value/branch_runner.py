#!/usr/bin/env python3
"""Fork-based branching rollouts for measuring outcome noise structure (research harness only).

For each seed, the main (Pkg34 or configured) game runs normally.  At configured trigger points
the process snapshots the NLE scratch dir and fork()s K children sequentially:
  * child k=0 : no perturbation -> must reproduce the parent's outcome exactly (fidelity check)
  * child k>=1: injects k extra 'search' turns at the trigger (natural RNG-consumption re-roll,
                the same mechanism by which ANY policy change re-rolls the rest of the game)
Each child plays to the end and writes  <out>/branches/<trigger>_k<k>/prize-game-<seed>.json.
No seeds are changed (NetHackChallenge forbids it); state cloning is plain os.fork().

Triggers (main lineage only, each fires at most once):
  early  : first top-level step with adapter.steps >= --early-step
  soko44 : first step after arriving in Sokoban (dnum == 4)
  a41    : first settled step on Sokoban 4:1 (same rule as the 4:1 checkpoint recorder)
  dlvlN  : first step on Dungeons depth N (e.g. dlvl3), before Sokoban
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fast_soko_runner as fsr  # noqa: E402

_STATE: Dict[str, Any] = {
    'task': None, 'is_child': False, 'fired': set(), 'triggers': [], 'K': 4,
    'early_step': 200, 'arena_env': None,
}


def _vardir(adapter) -> Optional[str]:
    nh = getattr(adapter._env, 'nethack', None)
    return getattr(nh, '_vardir', None)


def _snapshot(vardir: str, snap: str) -> None:
    if os.path.exists(snap):
        shutil.rmtree(snap)
    shutil.copytree(vardir, snap, symlinks=True)


def _restore(vardir: str, snap: str) -> None:
    if os.path.exists(vardir):
        for name in os.listdir(vardir):
            p = os.path.join(vardir, name)
            if os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p)
            else:
                os.unlink(p)
    else:
        os.makedirs(vardir)
    for name in os.listdir(snap):
        s = os.path.join(snap, name)
        d = os.path.join(vardir, name)
        if os.path.islink(s):
            os.symlink(os.readlink(s), d)
        elif os.path.isdir(s):
            shutil.copytree(s, d, symlinks=True)
        else:
            shutil.copy2(s, d)


def _at_top_level(adapter) -> bool:
    obs = adapter.last_obs
    try:
        tty = obs['tty_chars']
        txt = b''.join(bytes(r) for r in tty)
        if b'--More--' in txt or b'(end)' in txt or b'[yn' in txt or b'What do you want' in txt:
            return False
        msg = bytes(obs['message']).split(b'\x00', 1)[0]
        if msg.endswith(b'?') or b'--More--' in msg:
            return False
    except Exception:
        return False
    ag = adapter.agent_ref
    if ag is not None and bool(getattr(ag, 'in_atom_operation', False)):
        return False
    return True


def _trigger_due(adapter) -> Optional[str]:
    bl = adapter.last_obs['blstats']
    dnum, dlev, depth = int(bl[23]), int(bl[24]), int(bl[12])
    for trig in _STATE['triggers']:
        if trig in _STATE['fired']:
            continue
        if trig == 'early' and adapter.steps >= _STATE['early_step']:
            return trig
        if trig == 'soko44' and dnum == 4:
            return trig
        if trig == 'a41' and dnum == 4 and dlev == 1 and adapter._saved_41_like:
            return trig
        if trig.startswith('dlvl') and dnum == 0 and depth >= int(trig[4:]):
            return trig
    return None


# ----------------------------------------------------------------------------------------------
# Raw-key macro executors (used by the 'danger' option children).  They drive the env directly,
# behind the agent's back -- the same mechanism as the k-search re-roll -- then clear any prompt
# so the agent's pending action lands on a top-level screen.
# ----------------------------------------------------------------------------------------------
def _raw(adapter, key: int) -> bool:
    idx = adapter._action_to_idx.get(int(key))
    if idx is None or adapter.terminated or adapter.truncated:
        return False
    obs, _r, term, trunc, info = adapter._env.step(idx)
    adapter.last_obs, adapter.last_info = obs, info
    if term or trunc:
        adapter.terminated, adapter.truncated = bool(term), bool(trunc)
        return False
    return True


def _screen(adapter) -> bytes:
    obs = adapter.last_obs
    msg = bytes(obs['message']).split(b'\x00', 1)[0]
    return msg + b'\n' + b'\n'.join(bytes(r) for r in obs['tty_chars'])


def _clear(adapter, n: int = 10) -> None:
    for _ in range(n):
        if adapter.terminated or adapter.truncated or _at_top_level(adapter):
            return
        s = _screen(adapter)
        _raw(adapter, 13 if b'--More--' in s else 27)


def _bl(adapter):
    return adapter.last_obs['blstats']


def _searches(adapter, k: int) -> None:
    for _ in range(k):  # k extra search turns -> RNG re-roll
        if not _raw(adapter, ord('s')):
            break
        _clear(adapter)


def _opt_pray(adapter) -> Dict[str, Any]:
    info: Dict[str, Any] = {'sent': _raw(adapter, 0x80 | ord('p'))}
    msgs = []
    for _ in range(12):
        s = _screen(adapter)
        msgs.append(bytes(adapter.last_obs['message']).split(b'\x00', 1)[0].decode('latin1'))
        if b'Are you sure you want to pray' in s:
            _raw(adapter, ord('y'))
        elif b'--More--' in s:
            _raw(adapter, 13)
        else:
            break
    _clear(adapter)
    info['msgs'] = [m for m in msgs if m][:8]
    return info


def _opt_elbereth(adapter, rest_max: int = 20, hp_frac: float = 0.7) -> Dict[str, Any]:
    info: Dict[str, Any] = {'engraved': False, 'rested': 0}
    if not _raw(adapter, ord('E')):
        return info
    if b'write with' not in _screen(adapter):
        info['fail'] = 'no_prompt'
        _clear(adapter)
        return info
    _raw(adapter, ord('-'))
    for _ in range(8):
        s = _screen(adapter)
        if b'add to the current engraving' in s:
            _raw(adapter, ord('n'))
        elif b'want to write' in s and b'here?' in s:
            for ch in b'Elbereth':
                _raw(adapter, ch)
            _raw(adapter, 13)
            info['engraved'] = True
            break
        elif b'--More--' in s:
            _raw(adapter, 13)
        else:
            info['fail'] = bytes(adapter.last_obs['message']).split(b'\x00', 1)[0].decode('latin1')[:80]
            break
    _clear(adapter)
    if not info['engraved']:
        return info
    hp_prev = int(_bl(adapter)[10])
    for _ in range(rest_max):  # rest on the square while Elbereth holds
        bl = _bl(adapter)
        hp, mhp = int(bl[10]), int(bl[11])
        if hp >= hp_frac * mhp or hp < hp_prev:
            break
        hp_prev = hp
        if not _raw(adapter, ord('s')):
            break
        info['rested'] += 1
        _clear(adapter)
    return info


def _find_glyph(adapter, glyph: int):
    import numpy as np
    ys, xs = np.nonzero(adapter.last_obs['glyphs'] == glyph)
    if len(xs) == 0:
        return None
    bl = _bl(adapter)
    px, py = int(bl[0]), int(bl[1])
    i = int(np.argmin(np.abs(xs - px) + np.abs(ys - py)))
    return int(xs[i]), int(ys[i])


_WALK_CMAP = {12, 13, 14, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 33, 35, 36}
_NODIAG_CMAP = {13, 14}  # open doors
_DIRS = {(-1, -1): 'y', (0, -1): 'k', (1, -1): 'u', (-1, 0): 'h', (1, 0): 'l', (-1, 1): 'b', (0, 1): 'j', (1, 1): 'n'}


def _bfs_step(adapter, tgt, through_monsters: bool = False):
    """First move (dx,dy) of a shortest 8-dir path over known walkable squares (glyphs + agent map)."""
    import nle.nethack as nh
    from collections import deque
    g = adapter.last_obs['glyphs']
    H, W = g.shape
    bl = _bl(adapter)
    start = (int(bl[0]), int(bl[1]))
    walk = None
    try:
        walk = adapter.agent_ref.current_level().walkable
    except Exception:
        pass

    def kind(x, y):
        gl = int(g[y][x])
        if (x, y) == tgt:
            return 'ok'
        if nh.glyph_is_cmap(gl):
            c = gl - nh.GLYPH_CMAP_OFF
            return 'door' if c in _NODIAG_CMAP else ('ok' if c in _WALK_CMAP else None)
        if nh.glyph_is_object(gl):
            return 'ok'
        if nh.glyph_is_monster(gl):
            return 'ok' if through_monsters else None
        if walk is not None and bool(walk[y][x]):
            return 'ok'
        return None  # unexplored, walls, traps

    prev = {start: None}
    q = deque([start])
    while q:
        cx, cy = q.popleft()
        if (cx, cy) == tgt:
            break
        here_door = (cx, cy) != start and kind(cx, cy) == 'door'
        for (dx, dy) in _DIRS:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < W and 0 <= ny < H) or (nx, ny) in prev:
                continue
            k = kind(nx, ny)
            if k is None or (dx and dy and (k == 'door' or here_door)):
                continue
            prev[(nx, ny)] = (cx, cy)
            q.append((nx, ny))
    if tgt not in prev:
        return None
    node = tgt
    while prev[node] != start:
        node = prev[node]
    return node[0] - start[0], node[1] - start[1]


def _nh_step(adapter, tgt):
    """First step of NetHack's own travel algorithm (ported in nh_travel.py): around monsters if possible,
    else straight through them (as C travel does), with the TRAVP_GUESS fallback."""
    import nh_travel
    walk = None
    try:
        walk = adapter.agent_ref.current_level().walkable
    except Exception:
        pass
    bl = _bl(adapter)
    hero = (int(bl[0]), int(bl[1]))
    for avoid in (True, False):
        ter, bould, mon = nh_travel.terrain_from_glyphs(adapter.last_obs['glyphs'], walk, avoid_monsters=avoid)
        d = nh_travel.findtravelpath(ter, bould, mon, hero, tgt, guess=not avoid)
        if d is not None:
            return d
    return None


def _opt_upstairs(adapter, max_steps: int = 80) -> Dict[str, Any]:
    import nle.nethack as nh
    depth0 = int(_bl(adapter)[12])
    info: Dict[str, Any] = {'ok': False, 'steps': 0}
    tgt = _find_glyph(adapter, nh.GLYPH_CMAP_OFF + 23)  # S_upstair
    stuck = 0
    while tgt is not None and info['steps'] < max_steps:
        bl = _bl(adapter)
        pos = (int(bl[0]), int(bl[1]))
        if pos == tgt:
            break
        d = _nh_step(adapter, tgt)
        if d is None:
            info['fail'] = 'no_path'
            break
        if not _raw(adapter, ord(_DIRS[d])):
            break
        _clear(adapter)
        info['steps'] += 1
        bl = _bl(adapter)
        stuck = stuck + 1 if (int(bl[0]), int(bl[1])) == pos else 0
        if stuck >= 4:
            info['fail'] = 'stuck'
            break
    if tgt is None:
        info['fail'] = 'no_stairs_seen'
    if not (adapter.terminated or adapter.truncated):
        _raw(adapter, ord('<'))  # also covers standing on unseen-under-@ stairs
        _clear(adapter)
    info['ok'] = int(_bl(adapter)[12]) < depth0
    return info


_OPTS = {'pray': _opt_pray, 'elbereth': _opt_elbereth, 'upstairs': _opt_upstairs}


def _danger_now(adapter) -> Optional[Dict[str, Any]]:
    """Pre-Sokoban danger: HP < frac*max with a non-pet monster adjacent."""
    import nle.nethack as nh
    bl = _bl(adapter)
    if int(bl[23]) == 4:
        _STATE['soko_seen'] = True
    if _STATE.get('soko_seen') or _STATE['danger_n'] >= _STATE['danger_max']:
        return None
    hp, mhp = int(bl[10]), int(bl[11])
    if mhp <= 0:
        return None
    if not _STATE['danger_armed']:
        if hp >= _STATE['danger_rearm'] * mhp:
            _STATE['danger_armed'] = True
        return None
    if hp >= _STATE['danger_hp'] * mhp:
        return None
    x, y = int(bl[0]), int(bl[1])
    g = adapter.last_obs['glyphs']
    mons = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if (dx or dy) and 0 <= y + dy < g.shape[0] and 0 <= x + dx < g.shape[1]:
                gl = int(g[y + dy][x + dx])
                if nh.glyph_is_monster(gl) and not nh.glyph_is_pet(gl):
                    try:
                        mons.append(nh.permonst(nh.glyph_to_mon(gl)).mname)
                    except Exception:
                        mons.append(str(gl))
    if not mons:
        return None
    return dict(turn=int(bl[20]), depth=int(bl[12]), dnum=int(bl[23]), dlev=int(bl[24]), hp=hp, mhp=mhp,
                xl=int(bl[18]), ac=int(bl[16]), mons=mons, steps=int(adapter.steps))


def _danger_specs(adapter, i: int, meta: Dict[str, Any]):
    R = _STATE['danger_R']
    specs = []
    for opt in _STATE['danger_opts']:
        if opt == 'upstairs' and meta['depth'] <= 1 and meta['dnum'] == 0:
            continue  # would leave the dungeon
        for r in range(R):
            if opt == 'default' and r == 0:
                continue  # == the parent lineage itself
            def fn(a, opt=opt, r=r):
                info = {} if opt == 'default' else _OPTS[opt](a)
                _searches(a, r)
                return info
            specs.append((f'danger{i}_{opt}_r{r}', fn))
    return specs


def _run_children(adapter, trig: str, specs=None) -> None:
    task = _STATE['task']
    if specs is None:
        specs = [(f'{trig}_k{k}', (lambda a, k=k: _searches(a, k))) for k in range(_STATE['K'])]
    vardir = _vardir(adapter)
    snap = f"/tmp/nle_branch_snap_{os.getpid()}"
    _snapshot(vardir, snap)
    remaining_alarm = signal.alarm(0)  # parent must not be interrupted while waiting
    t_wait = time.monotonic()
    for name, fn in specs:
        pid = os.fork()
        if pid == 0:
            _STATE['is_child'] = True
            _STATE['fired'] = set(_STATE['triggers'])  # children never branch again
            out = Path(task['out_dir']) / 'branches' / name
            out.mkdir(parents=True, exist_ok=True)
            task['out_dir'] = str(out)
            task['record_checkpoints_dir'] = None
            adapter._record_ckpt_dir = None
            adapter._t0 = time.monotonic()
            signal.alarm(max(30, int(adapter._wall_budget) + 20))
            try:
                info = fn(adapter)
            except Exception as e:  # macro failure -> still play on, but record it
                info = {'macro_error': repr(e)[:200]}
            if info is not None:
                bl = _bl(adapter)
                info.update(hp_after=int(bl[10]), mhp=int(bl[11]), depth_after=int(bl[12]),
                            dead=bool(adapter.terminated or adapter.truncated))
                (out / f"macro-{task['seed']}.json").write_text(json.dumps(info))
            if os.environ.get('BRANCH_PROFILE'):
                import cProfile
                _STATE['prof'] = cProfile.Profile(); _STATE['prof'].enable()
            return  # continue playing in the child
        os.waitpid(pid, 0)
        _restore(vardir, snap)
    shutil.rmtree(snap, ignore_errors=True)
    if os.environ.get('BRANCH_PROFILE'):
        import cProfile
        _STATE['prof'] = cProfile.Profile(); _STATE['prof'].enable()
    waited = time.monotonic() - t_wait
    adapter._t0 += waited
    signal.alarm(max(30, int(remaining_alarm)) if remaining_alarm else max(30, int(adapter._wall_budget) + 20))


_orig_step = fsr.DirectNLEAdapter.step
_orig_maybe = fsr.DirectNLEAdapter._maybe_record_ckpt


def _patched_maybe(self, obs):
    _orig_maybe(self, obs)
    bl = obs['blstats']
    if int(bl[23]) == 4 and int(bl[24]) == 1:
        t_now = int(bl[20])
        if getattr(self, '_br41_turn', None) is None:
            self._br41_turn = t_now
        ag = self.agent_ref
        in_atom = bool(getattr(ag, 'in_atom_operation', False)) if ag is not None else False
        if t_now > self._br41_turn and not in_atom:
            self._saved_41_like = True


def _patched_step(self, action):
    if not hasattr(self, '_saved_41_like'):
        self._saved_41_like = False
    if not _STATE['is_child'] and not (self.terminated or self.truncated or self.finish_sokoban):
        trig = _trigger_due(self)
        if trig is not None and _at_top_level(self):
            _STATE['fired'].add(trig)
            _run_children(self, trig)
        elif 'danger' in _STATE['triggers'] and _at_top_level(self):
            meta = _danger_now(self)
            if meta is not None:
                i = _STATE['danger_n']
                _STATE['danger_n'] += 1
                _STATE['danger_armed'] = False
                specs = _danger_specs(self, i, meta)
                meta.update(seed=_STATE['task']['seed'], i=i, children=[n for n, _ in specs])
                md = Path(_STATE['task']['out_dir']) / 'danger_meta'
                md.mkdir(parents=True, exist_ok=True)
                (md / f"{_STATE['task']['seed']}_{i}.json").write_text(json.dumps(meta))
                _run_children(self, 'danger', specs)
        if _STATE['is_child'] and (self.terminated or self.truncated):
            from autoascend.agent import AgentFinished
            raise AgentFinished()
    return _orig_step(self, action)


def branch_seed_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    _STATE['task'] = task
    _STATE['triggers'] = list(task['triggers'])
    _STATE['K'] = int(task['K'])
    _STATE['early_step'] = int(task['early_step'])
    _STATE.update(danger_n=0, danger_armed=True, soko_seen=False,
                  danger_max=int(task.get('danger_max', 1)), danger_R=int(task.get('danger_R', 2)),
                  danger_hp=float(task.get('danger_hp', 0.5)), danger_rearm=float(task.get('danger_rearm', 0.8)),
                  danger_opts=list(task.get('danger_opts', ['default', 'pray', 'elbereth', 'upstairs'])))
    fsr.DirectNLEAdapter.step = _patched_step
    fsr.DirectNLEAdapter._maybe_record_ckpt = _patched_maybe
    if os.environ.get('BRANCH_PROFILE_ALL'):
        import cProfile
        _STATE['prof'] = cProfile.Profile(); _STATE['prof'].enable()
    try:
        r = fsr._run_one_worker(task)
    except BaseException:
        if _STATE['is_child']:
            os._exit(3)
        raise
    if _STATE.get('prof') is not None:
        _STATE['prof'].disable()
        tagp = 'child' if _STATE['is_child'] else 'parent'
        _STATE['prof'].dump_stats(f"/tmp/branch_prof_{task['seed']}_{tagp}.pstats")
    if _STATE['is_child']:
        sys.stdout.flush()
        os._exit(0)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--seeds-file', default='')
    ap.add_argument('--first-seed', type=int, default=978000001)
    ap.add_argument('--count', type=int, default=10)
    ap.add_argument('--parallel', type=int, default=10)
    ap.add_argument('--K', type=int, default=4)
    ap.add_argument('--triggers', default='early,soko44,a41')
    ap.add_argument('--early-step', type=int, default=200)
    ap.add_argument('--max-steps', type=int, default=200000)
    ap.add_argument('--wall-budget', type=float, default=300.0)
    ap.add_argument('--early-stop-soko-drop', action='store_true')
    ap.add_argument('--cfg-extra', default='{}')
    ap.add_argument('--stop-at-44', action='store_true', help='end every lineage on Sokoban arrival')
    ap.add_argument('--danger-max', type=int, default=1, help='max danger firings per game')
    ap.add_argument('--danger-R', type=int, default=2, help='re-rolls per option (r extra searches after it)')
    ap.add_argument('--danger-hp', type=float, default=0.5)
    ap.add_argument('--danger-rearm', type=float, default=0.8)
    ap.add_argument('--danger-opts', default='default,pray,elbereth,upstairs')
    args = ap.parse_args()

    out_dir = fsr.NETHACK_ROOT / 'bench' / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.seeds_file:
        seeds = [int(x) for x in Path(args.seeds_file).read_text().split()][: args.count]
    else:
        seeds = [args.first_seed + i for i in range(args.count)]
    tasks = [dict(
        seed=s, checkpoint_path=None, solution_dir=str(fsr.REPO_ROOT), out_dir=str(out_dir),
        max_steps=args.max_steps, wall_budget=args.wall_budget,
        early_stop_soko_drop=args.early_stop_soko_drop, stop_at_44=args.stop_at_44,
        danger_max=args.danger_max, danger_R=args.danger_R, danger_hp=args.danger_hp,
        danger_rearm=args.danger_rearm, danger_opts=[o for o in args.danger_opts.split(',') if o],
        cfg_extra=json.loads(args.cfg_extra), extra_env={}, record_checkpoints_dir=None,
        log_soko41_bc_dir=None, triggers=[t for t in args.triggers.split(',') if t],
        K=args.K, early_step=args.early_step,
    ) for s in seeds]

    # NOTE: ProcessPoolExecutor(max_tasks_per_child=1) exactly like fast_soko_runner. Launching via
    # harvest_router_and_bc.run_pool_resilient (raw mp.Process) made games ~6x slower (cause not yet found).
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool
    t0 = time.monotonic()
    done = {'n': 0, 'err': 0}
    todo = list(tasks)
    restarts = 0
    while todo:
        retry = []
        with ProcessPoolExecutor(max_workers=max(1, args.parallel), max_tasks_per_child=1) as pool:
            futs = {pool.submit(branch_seed_worker, t): t for t in todo}
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    r = fut.result()
                    if r.get('error'):
                        done['err'] += 1
                except BrokenProcessPool:
                    retry.append(t)
                    continue
                except Exception as e:
                    done['err'] += 1
                    print(f"  seed {t['seed']} failed: {str(e)[:200]}", flush=True)
                done['n'] += 1
                if done['n'] % 10 == 0 or done['n'] == len(tasks):
                    print(f"  [{done['n']}/{len(tasks)}] err={done['err']} elapsed={time.monotonic()-t0:.0f}s", flush=True)
        if retry and restarts < 2:
            restarts += 1
            print(f'  [POOL] broken pool, resubmitting {len(retry)} seeds', flush=True)
            todo = retry
        else:
            todo = []
    stats = {'pool_restarts': restarts}
    print('[BRANCH DONE]', json.dumps({'n': len(tasks), 'wall_s': round(time.monotonic() - t0, 1), **stats}), flush=True)


if __name__ == '__main__':
    if os.environ.get('PYTHONHASHSEED') != '0':  # same determinism contract as fast_soko_runner
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, 'PYTHONHASHSEED': '0'})
    main()
