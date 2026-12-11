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


def _run_children(adapter, trig: str) -> None:
    import nle.nethack as nh
    task = _STATE['task']
    vardir = _vardir(adapter)
    snap = f"/tmp/nle_branch_snap_{os.getpid()}"
    _snapshot(vardir, snap)
    remaining_alarm = signal.alarm(0)  # parent must not be interrupted while waiting
    t_wait = time.monotonic()
    search_idx = adapter._action_to_idx[int(nh.Command.SEARCH)]
    for k in range(_STATE['K']):
        pid = os.fork()
        if pid == 0:
            _STATE['is_child'] = True
            _STATE['fired'] = set(_STATE['triggers'])  # children never branch again
            out = Path(task['out_dir']) / 'branches' / f'{trig}_k{k}'
            out.mkdir(parents=True, exist_ok=True)
            task['out_dir'] = str(out)
            task['record_checkpoints_dir'] = None
            adapter._record_ckpt_dir = None
            adapter._t0 = time.monotonic()
            signal.alarm(max(30, int(adapter._wall_budget) + 20))
            for _ in range(k):  # k extra search turns -> RNG re-roll
                obs, _r, term, trunc, info = adapter._env.step(search_idx)
                adapter.last_obs, adapter.last_info = obs, info
                if term or trunc:
                    adapter.terminated, adapter.truncated = bool(term), bool(trunc)
                    break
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
            if _STATE['is_child'] and (self.terminated or self.truncated):
                from autoascend.agent import AgentFinished
                raise AgentFinished()
    return _orig_step(self, action)


def branch_seed_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    _STATE['task'] = task
    _STATE['triggers'] = list(task['triggers'])
    _STATE['K'] = int(task['K'])
    _STATE['early_step'] = int(task['early_step'])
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
        early_stop_soko_drop=args.early_stop_soko_drop, stop_at_44=False,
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
