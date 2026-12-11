#!/usr/bin/env python3
"""Parallel 88-core Harvester & Fitter for Track A (Entry Router) and Track B (RL v4 BC Shards).

Modes:
  --mode harvest-router : Extract (s_entry, s_first_combat) 104-dim features and/or replay r2/Pkg34 outcomes.
  --mode fit-router     : 5-fold CV fit & threshold selection on train (9,779) + val_4_1 (457) -> pure-NumPy router.npz.
  --mode harvest-v4-bc  : Replay winning Pkg34 + r2 checkpoints in v4 (31ch) format and pack into bc_shard_*.npz.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import signal
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# CRITICAL: Pin single-threaded BLAS/OpenMP BEFORE importing numpy or spawning workers!
# Otherwise 88 spawned workers x 88 OpenBLAS threads = 7,744 thrashing threads!
for _blas_var in (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
    'NUMEXPR_NUM_THREADS',
):
    os.environ[_blas_var] = '1'
os.environ['OMP_WAIT_POLICY'] = 'PASSIVE'
os.environ['GOMP_SPINCOUNT'] = '0'
os.environ['KMP_BLOCKTIME'] = '0'

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
NETHACK_ROOT = Path(os.environ.get('NETHACK_ROOT', str(REPO_ROOT.parent)))
if str(NETHACK_ROOT) not in sys.path:
    sys.path.insert(0, str(NETHACK_ROOT))

_SCRIPTS_TV = str(REPO_ROOT / 'scripts' / 'tactical_value')
if _SCRIPTS_TV not in sys.path:
    sys.path.insert(0, _SCRIPTS_TV)


def _pin_single_thread_blas() -> None:
    for var in (
        'OMP_NUM_THREADS',
        'OPENBLAS_NUM_THREADS',
        'MKL_NUM_THREADS',
        'VECLIB_MAXIMUM_THREADS',
        'NUMEXPR_NUM_THREADS',
    ):
        os.environ[var] = '1'
    os.environ['OMP_WAIT_POLICY'] = 'PASSIVE'
    os.environ['GOMP_SPINCOUNT'] = '0'
    os.environ['KMP_BLOCKTIME'] = '0'


_POOL_BROKEN_MARKERS = (
    'process in the process pool was terminated abruptly',
    'BrokenProcessPool',
)


def is_pool_broken_error(err: Any) -> bool:
    """True if an error string/exception is a cascaded pool crash (not a real episode outcome)."""
    s = str(err or '')
    return any(m in s for m in _POOL_BROKEN_MARKERS) or type(err).__name__ == 'BrokenProcessPool'


def _resilient_child(worker_fn, idx: int, task: Dict[str, Any], q) -> None:
    try:
        r = worker_fn(task)
        q.put((idx, True, r))
    except BaseException as exc:  # noqa: BLE001 - report every in-worker failure as a task error
        q.put((idx, False, f'{type(exc).__name__}: {exc}'))


def run_pool_resilient(
    worker_fn,
    tasks: List[Dict[str, Any]],
    n_workers: int,
    on_result,
    on_error,
    max_attempts: int = 2,
    mp_context=None,
    task_timeout: Optional[float] = None,
) -> Dict[str, int]:
    """Process-per-task scheduler whose failures are attributable to exactly one task.

    With ProcessPoolExecutor, one NLE worker dying (segfault / OOM / os._exit) raises
    BrokenProcessPool for EVERY pending future; the overnight Mac track_a_train run cached those
    cascaded failures as 2,155/2,805 fake episode errors.  Here each task runs in its own fresh
    spawn process (same isolation as max_tasks_per_child=1, no NLE handle leaks), so a crash only
    affects the task that crashed; it is retried up to `max_attempts` times, then reported.
    `task_timeout` (seconds) hard-kills a hung task (counted as a crash attempt).
    Calls `on_result(task, result)` on success and `on_error(task, err_str)` on failure.
    """
    import queue as _queue
    from collections import deque

    ctx = mp_context or mp.get_context('spawn')
    q = ctx.Queue()
    pending = deque(range(len(tasks)))
    running: Dict[int, Tuple[Any, float]] = {}
    attempts = {i: 0 for i in range(len(tasks))}
    results: Dict[int, Tuple[bool, Any]] = {}
    stats = {'crashes': 0, 'timeouts': 0, 'gave_up': 0}
    n_workers = max(1, int(n_workers))

    def _drain(block_s: float) -> None:
        deadline = time.monotonic() + block_s
        while True:
            left = deadline - time.monotonic()
            try:
                idx, ok, payload = q.get(timeout=max(0.0, left)) if left > 0 else q.get_nowait()
            except _queue.Empty:
                return
            results[idx] = (ok, payload)

    def _finish(idx: int, crash_msg: Optional[str]) -> None:
        if idx in results:
            ok, payload = results.pop(idx)
            if ok:
                on_result(tasks[idx], payload)
            else:
                on_error(tasks[idx], payload)
            return
        attempts[idx] += 1
        stats['crashes'] += 1
        if attempts[idx] < max_attempts:
            print(f'  [POOL] task {idx} {crash_msg}; retry {attempts[idx]}/{max_attempts - 1}', flush=True)
            pending.append(idx)
        else:
            stats['gave_up'] += 1
            on_error(tasks[idx], f'worker_crash: {crash_msg} (after {attempts[idx]} attempts)')

    try:
        while pending or running:
            while pending and len(running) < n_workers:
                idx = pending.popleft()
                proc = ctx.Process(target=_resilient_child, args=(worker_fn, idx, tasks[idx], q), daemon=False)
                proc.start()
                running[idx] = (proc, time.monotonic())
            _drain(0.25)
            now = time.monotonic()
            for idx in list(running):
                proc, t_start = running[idx]
                if idx in results:
                    proc.join(timeout=5.0)
                    if proc.is_alive():
                        proc.kill()
                        proc.join()
                    del running[idx]
                    _finish(idx, None)
                elif not proc.is_alive():
                    proc.join()
                    _drain(1.0)  # result may still be in flight in the pipe
                    del running[idx]
                    _finish(idx, f'exited with code {proc.exitcode} and no result')
                elif task_timeout is not None and now - t_start > float(task_timeout):
                    proc.kill()
                    proc.join()
                    stats['timeouts'] += 1
                    _drain(0.5)
                    del running[idx]
                    _finish(idx, f'timed out after {task_timeout:.0f}s')
    finally:
        for proc, _ in running.values():
            if proc.is_alive():
                proc.kill()
                proc.join()
        q.close()
    return stats


def _open_oracle_safe(arena_env):
    from probe_prize.oracle import PrizeOracle
    try:
        return PrizeOracle(arena_env)
    except Exception:
        import ctypes, _ctypes
        _nh_obj = getattr(arena_env, 'nethack', None) or arena_env._env.nethack
        _path = getattr(_nh_obj, 'dlpath', None) or getattr(_nh_obj, '_dlpath', None)
        _dll = ctypes.CDLL(_path)
        _handle = _dll._handle
        _ctypes.dlclose(_handle)
        _layout = Path(NETHACK_ROOT) / 'probe_prize/build/layout_linux.so'
        return PrizeOracle(
            arena_env,
            layout=str(_layout) if _layout.exists() else None,
            allow_unvalidated=True,
            engine_handle=_handle,
        )


def _configure_worker_pkg34_env(solution_dir: str, enable_rl: bool) -> None:
    _pin_single_thread_blas()
    if solution_dir not in sys.path:
        sys.path.insert(0, solution_dir)
    if str(NETHACK_ROOT) not in sys.path:
        sys.path.insert(0, str(NETHACK_ROOT))
    stv = str(Path(solution_dir) / 'scripts' / 'tactical_value')
    if stv not in sys.path:
        sys.path.insert(0, stv)
    from fast_soko_runner import DEFAULT_CFG, DEFAULT_GAME_ENV
    for k, v in DEFAULT_GAME_ENV.items():
        os.environ.setdefault(k, v)
    cfg = dict(DEFAULT_CFG)
    cfg['SOKO41_RL_COMBAT_V1'] = bool(enable_rl)
    os.environ['JF_CFG'] = json.dumps(cfg)
    cache_root = Path(tempfile.gettempdir()) / 'nethack_arena_submission_cache'
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('NUMBA_CACHE_DIR', str(cache_root / 'numba'))
    if 'autoascend.jf_config' in sys.modules:
        jfc = sys.modules['autoascend.jf_config']
        for k, v in cfg.items():
            if hasattr(jfc, k):
                setattr(jfc, k, v)
        jfc.DITCH_PET = os.environ.get('JF_DITCH_PET') == '1'


# ==============================================================================
# 1. Track A: Router Feature & Outcome Harvester
# ==============================================================================

def _router_harvest_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Fast-forward one 4:1 checkpoint, extract s_entry & s_first_combat 104-dim features,
    and optionally run primary RL policy (or Pkg34) to completion."""
    ckpt_path = str(task['ckpt_path'])
    mode = str(task['run_mode'])  # 'run_r2' | 'extract_only' | 'run_pkg'
    solution_dir = str(task['solution_dir'])
    primary_w_path = str(task['primary_weights'])
    aux_w_path = str(task.get('aux_weights') or '')
    wall_budget = float(task.get('wall_budget', 180.0))
    max_steps = int(task.get('max_steps', 45000))

    # Always enable the Soko41RLController hook so all 3 modes probe at the EXACT same Strategy tick
    # as production Soko41EntryRouter (zero train-serving skew; returning False runs bit-identical Pkg34).
    _configure_worker_pkg34_env(solution_dir, enable_rl=True)

    from nethackers.arena.environment import NLEEnvironment
    from nethackers.arena.seeds import trajectory_spec
    from nethackers.contracts.models import DEFAULT_NO_PROGRESS_TIMEOUT
    from autoascend.agent import Agent, AgentFinished
    from autoascend.level import Level
    from autoascend.soko_rl.actions import compute_action_mask
    from autoascend.soko_rl.controller import (
        Soko41RLController,
        hydrate_agent_meta,
    )
    from autoascend.soko_rl.entry_router import ROUTER_FEAT_DIM, extract_router_features
    from autoascend.soko_rl.features import compute_bfs_to_stairs, extract_features, find_target_stairs
    from autoascend.soko_rl.numpy_policy import load_soko41_policy_npz
    from fast_soko_runner import DirectNLEAdapter

    t0 = time.monotonic()
    ck = np.load(ckpt_path, allow_pickle=False)
    seed = int(ck['seed'])
    acts = ck['actions']
    meta_json = ck['agent_meta_json'] if 'agent_meta_json' in ck.files else None

    primary_pol = load_soko41_policy_npz(primary_w_path, use_cache=True)
    aux_pol = load_soko41_policy_npz(aux_w_path, use_cache=True) if aux_w_path else None

    arena_env = NLEEnvironment(
        max_steps=int(len(acts)) + max_steps + 2000,
        no_progress_timeout=DEFAULT_NO_PROGRESS_TIMEOUT,
        character='val-dwa-law-fem',
    )
    spec = trajectory_spec('public', 'local', seed)
    env = arena_env._env
    env._reward_fn = lambda *a, **kw: 0.0

    feat_entry = np.zeros((ROUTER_FEAT_DIM,), dtype=np.float32)
    feat_fc = np.zeros((ROUTER_FEAT_DIM,), dtype=np.float32)
    has_fc = False
    fc_turn_delta = -1
    error_str = None

    def _probe_now(ag) -> np.ndarray:
        syx = find_target_stairs(ag)
        sdist = compute_bfs_to_stairs(ag, syx)
        msk = compute_action_mask(ag, stair_yx=syx, stair_dist=sdist)
        g, v = extract_features(ag, action_mask=msk, stair_dist=sdist, stair_yx=syx)
        return extract_router_features(g, v, msk, primary_pol, aux_pol, agent=ag)

    try:
        obs = arena_env.reset(spec)
        oracle = _open_oracle_safe(arena_env)
        for a in acts:
            obs, _, term, trunc, _ = env.step(int(a))
            if term or trunc:
                return {
                    'seed': seed, 'ckpt_path': ckpt_path, 'error': 'premature_replay_end',
                    'win': False, 'died': False, 'drop': False, 'rl_turns': 0,
                    'feat_entry': feat_entry, 'feat_fc': feat_fc, 'has_fc': False,
                    'fc_turn_delta': -1, 'wall_s': round(time.monotonic() - t0, 3),
                }

        adapter = DirectNLEAdapter(
            env, obs, oracle,
            seed=seed,
            max_steps=max_steps,
            wall_budget=wall_budget,
            early_stop_soko_drop=True,
        )
        adapter._maybe_record_ckpt(obs)
        agent = Agent(adapter, panic_on_errors=True)
        agent.resumed_game = True
        adapter.agent_ref = agent
        hydrate_agent_meta(agent, meta_json)

        entry_turn = int(obs['blstats'][20])
        entry_captured = {'done': False}

        class _UnifiedCapturingController(Soko41RLController):
            def should_control(self, ag_in=None) -> bool:
                nonlocal feat_entry, feat_fc, has_fc, fc_turn_delta
                ag = self.agent if ag_in is None else ag_in
                if not entry_captured['done'] and getattr(ag, 'blstats', None) is not None:
                    if ag.current_level().key() == (Level.SOKOBAN, 1) and not getattr(ag, 'in_atom_operation', False):
                        entry_captured['done'] = True
                        try:
                            feat_entry = _probe_now(ag)
                        except Exception:
                            pass
                if mode == 'run_r2':
                    res = super().should_control(ag)
                    if res and not has_fc:
                        try:
                            feat_fc = _probe_now(ag)
                            has_fc = True
                            fc_turn_delta = int(ag.blstats.time) - entry_turn
                        except Exception:
                            pass
                    return res
                # extract_only or run_pkg: probe at exact first_combat tick, NEVER execute RL actions
                if not has_fc:
                    want = super().should_control(ag)
                    if want:
                        try:
                            feat_fc = _probe_now(ag)
                            has_fc = True
                            fc_turn_delta = int(ag.blstats.time) - entry_turn
                        except Exception:
                            pass
                        if mode == 'extract_only':
                            raise AgentFinished()
                return False

        ctrl = _UnifiedCapturingController(
            agent,
            policy=primary_pol,
            deterministic=True,
            record_rollout=False,
        )
        agent._soko41_rl_controller = ctrl

        def _on_alarm(_signum, _frame):
            adapter.wall_stopped = True
            adapter.truncated = True
            raise AgentFinished()

        prev_alarm = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(max(25, int(wall_budget) + 15))
        try:
            agent.main()
        except AgentFinished:
            pass
        except Exception:
            error_str = traceback.format_exc(limit=8)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, prev_alarm)

        if not has_fc and entry_captured['done']:
            feat_fc = feat_entry.copy()

        won = bool(adapter.finish_sokoban)
        dropped = bool(adapter.early_stopped_drop or adapter.truncated or adapter.wall_stopped)
        died = bool(not won and not dropped and error_str is None)
        rl_turns = int(ctrl.reward_tracker.rl_turns_ep) if ctrl is not None else 0
        return {
            'seed': seed,
            'ckpt_path': ckpt_path,
            'error': error_str,
            'win': won,
            'died': died,
            'drop': dropped,
            'rl_turns': rl_turns,
            'feat_entry': feat_entry,
            'feat_fc': feat_fc,
            'has_fc': bool(has_fc),
            'fc_turn_delta': int(fc_turn_delta),
            'wall_s': round(time.monotonic() - t0, 3),
        }
    finally:
        arena_env.close()


def run_harvest_router(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_cache_dir = out_dir / 'ep_cache'
    ep_cache_dir.mkdir(parents=True, exist_ok=True)

    # Collect checkpoints (optionally filtered by --seeds-file)
    ckpts: List[str] = []
    for part in str(args.ckpt_dirs).split(','):
        part = part.strip()
        if not part:
            continue
        ckpts.extend(sorted(str(p) for p in Path(part).expanduser().glob('ckpt_4_1_s*.npz')))
    if args.seeds_file:
        raw_s = Path(args.seeds_file).read_text().strip()
        wanted = set(int(x) for x in (json.loads(raw_s) if raw_s.startswith('[') else [l.strip() for l in raw_s.splitlines() if l.strip()]))
        ckpts = [c for c in ckpts if int(Path(c).stem.split('_s')[-1]) in wanted]
    if args.limit > 0:
        ckpts = ckpts[:args.limit]

    # Resume support: skip seeds already saved in ep_cache
    todo: List[Dict[str, Any]] = []
    skipped = 0
    for cp in ckpts:
        seed = int(Path(cp).stem.split('_s')[-1])
        cache_f = ep_cache_dir / f'rh_s{seed}.npz'
        if cache_f.exists() and not args.overwrite:
            # Re-run seeds whose cached "result" is a cascaded pool crash, not a real outcome.
            stale = False
            try:
                with np.load(cache_f, allow_pickle=False) as d_c:
                    stale = 'error_str' in d_c.files and is_pool_broken_error(str(d_c['error_str']))
            except Exception:
                stale = True
            if not stale:
                skipped += 1
                continue
        todo.append({
            'ckpt_path': cp,
            'run_mode': args.run_mode,
            'solution_dir': str(REPO_ROOT),
            'primary_weights': str(Path(args.primary_weights).resolve()),
            'aux_weights': str(Path(args.aux_weights).resolve()) if args.aux_weights else '',
            'wall_budget': float(args.wall_budget),
            'max_steps': int(args.max_steps),
        })

    print(
        f'[HARVEST-ROUTER] mode={args.run_mode} total={len(ckpts)} skipped={skipped} todo={len(todo)} '
        f'workers={args.workers}',
        flush=True,
    )

    t0 = time.monotonic()
    cnt = {'done': 0, 'wins': 0, 'deaths': 0, 'drops': 0, 'errs': 0}

    def _save_and_count(r: Dict[str, Any]) -> None:
        np.savez_compressed(
            ep_cache_dir / f"rh_s{r['seed']}.npz",
            seed=np.int64(r['seed']),
            win=np.bool_(r['win']),
            died=np.bool_(r['died']),
            drop=np.bool_(r['drop']),
            has_error=np.bool_(r['error'] is not None),
            error_str=np.array(str(r['error'] or '')),
            rl_turns=np.int32(r['rl_turns']),
            has_fc=np.bool_(r['has_fc']),
            fc_turn_delta=np.int32(r['fc_turn_delta']),
            feat_entry=r['feat_entry'].astype(np.float32),
            feat_fc=r['feat_fc'].astype(np.float32),
        )
        cnt['done'] += 1
        if r['win']:
            cnt['wins'] += 1
        elif r['died']:
            cnt['deaths'] += 1
        elif r['drop']:
            cnt['drops'] += 1
        if r['error'] is not None:
            cnt['errs'] += 1
        done = cnt['done']
        if done % 100 == 0 or done == len(todo):
            el = time.monotonic() - t0
            rate = 3600.0 * done / max(1.0, el)
            print(
                f"  [{done}/{len(todo)}] w={cnt['wins']} ({100.0*cnt['wins']/max(1,done):.1f}%) "
                f"d={cnt['deaths']} dr={cnt['drops']} err={cnt['errs']} rate={rate:.0f}/hr elapsed={el:.1f}s",
                flush=True,
            )

    def _on_error(t_in: Dict[str, Any], exc: Any) -> None:
        from autoascend.soko_rl.entry_router import ROUTER_FEAT_DIM
        seed_in = int(Path(t_in['ckpt_path']).stem.split('_s')[-1])
        _save_and_count({
            'seed': seed_in, 'ckpt_path': t_in['ckpt_path'], 'error': str(exc) or 'worker_error',
            'win': False, 'died': False, 'drop': True, 'rl_turns': 0,
            'feat_entry': np.zeros((ROUTER_FEAT_DIM,), dtype=np.float32),
            'feat_fc': np.zeros((ROUTER_FEAT_DIM,), dtype=np.float32),
            'has_fc': False, 'fc_turn_delta': -1, 'wall_s': 0.0,
        })

    if todo:
        pstats = run_pool_resilient(
            _router_harvest_worker, todo, int(args.workers),
            on_result=lambda _t, r: _save_and_count(r),
            on_error=_on_error,
            task_timeout=float(args.wall_budget) + 180.0,
        )
        print(f'  [POOL STATS] {pstats}', flush=True)

    # Merge all cached episodes matching ckpts into a single router_harvest.npz
    seeds_l, wins_l, died_l, drop_l, err_l, rlt_l, hfc_l, fct_l, fe_l, ffc_l = [], [], [], [], [], [], [], [], [], []
    for cp in ckpts:
        seed = int(Path(cp).stem.split('_s')[-1])
        cf = ep_cache_dir / f'rh_s{seed}.npz'
        if not cf.exists():
            continue
        with np.load(cf, allow_pickle=False) as d:
            seeds_l.append(int(d['seed']))
            wins_l.append(bool(d['win']))
            died_l.append(bool(d['died']))
            drop_l.append(bool(d['drop']))
            err_l.append(bool(d['has_error']))
            rlt_l.append(int(d['rl_turns']))
            hfc_l.append(bool(d['has_fc']))
            fct_l.append(int(d['fc_turn_delta']))
            fe_l.append(d['feat_entry'].astype(np.float32))
            ffc_l.append(d['feat_fc'].astype(np.float32))

    out_npz = out_dir / f'router_harvest_{args.run_mode}.npz'
    np.savez_compressed(
        out_npz,
        seeds=np.asarray(seeds_l, dtype=np.int64),
        win=np.asarray(wins_l, dtype=bool),
        died=np.asarray(died_l, dtype=bool),
        drop=np.asarray(drop_l, dtype=bool),
        has_error=np.asarray(err_l, dtype=bool),
        rl_turns=np.asarray(rlt_l, dtype=np.int32),
        has_fc=np.asarray(hfc_l, dtype=bool),
        fc_turn_delta=np.asarray(fct_l, dtype=np.int32),
        feat_entry=np.stack(fe_l, axis=0) if fe_l else np.zeros((0, 104), dtype=np.float32),
        feat_fc=np.stack(ffc_l, axis=0) if ffc_l else np.zeros((0, 104), dtype=np.float32),
    )
    summary = {
        'out_npz': str(out_npz),
        'n': len(seeds_l),
        'wins': int(sum(wins_l)),
        'win_pct': round(100.0 * sum(wins_l) / max(1, len(seeds_l)), 2),
        'deaths': int(sum(died_l)),
        'drops': int(sum(drop_l)),
        'errors': int(sum(err_l)),
        'has_fc_pct': round(100.0 * sum(hfc_l) / max(1, len(seeds_l)), 2),
    }
    print('[HARVEST-ROUTER DONE]', json.dumps(summary, indent=2), flush=True)


# ==============================================================================
# 2. Track A: 5-Fold CV Router Fitting & Threshold Selection
# ==============================================================================

def _eval_routing_scores(
    scores: np.ndarray,
    y_pkg: np.ndarray,
    y_rl: np.ndarray,
    threshold: float = 0.0,
) -> Dict[str, Any]:
    use_rl = scores >= float(threshold)
    routed_win = np.where(use_rl, y_rl, y_pkg)
    n = len(y_pkg)
    return {
        'n': int(n),
        'pkg_wins': int(y_pkg.sum()),
        'rl_wins': int(y_rl.sum()),
        'oracle_wins': int(np.maximum(y_pkg, y_rl).sum()),
        'routed_wins': int(routed_win.sum()),
        'routed_pct': round(100.0 * float(routed_win.mean()), 3),
        'lift_vs_pkg': int(routed_win.sum() - y_pkg.sum()),
        'lift_vs_rl': int(routed_win.sum() - y_rl.sum()),
        'rl_frac_pct': round(100.0 * float(use_rl.mean()), 2),
        'threshold': round(float(threshold), 5),
    }


def run_fit_router(args: argparse.Namespace) -> None:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    from autoascend.soko_rl.entry_router import ROUTER_FEAT_DIM, ROUTER_SCHEMA_VERSION, Soko41EntryRouter

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr = np.load(args.train_dataset, allow_pickle=False)
    va = np.load(args.val_dataset, allow_pickle=False)

    # Filter out any errored rows cleanly
    tr_ok = (~tr['pkg_err']) & (~tr['rl_err']) if ('pkg_err' in tr.files and 'rl_err' in tr.files) else np.ones(len(tr['seeds']), dtype=bool)
    va_ok = (~va['pkg_err']) & (~va['rl_err']) if ('pkg_err' in va.files and 'rl_err' in va.files) else np.ones(len(va['seeds']), dtype=bool)

    y_pkg_tr = tr['pkg_win'][tr_ok].astype(np.int32)
    y_rl_tr = tr['rl_win'][tr_ok].astype(np.int32)
    y_pkg_va = va['pkg_win'][va_ok].astype(np.int32)
    y_rl_va = va['rl_win'][va_ok].astype(np.int32)

    # 4-class stratification label: 0=(0,0), 1=(0,1 RL rescue), 2=(1,0 Pkg only), 3=(1,1)
    cls_tr = y_pkg_tr * 2 + y_rl_tr
    y_diff_tr = (y_rl_tr - y_pkg_tr).astype(np.float32)

    print(
        f"[FIT-ROUTER] Train n={len(y_pkg_tr)}: Pkg34={y_pkg_tr.sum()} ({100*y_pkg_tr.mean():.2f}%), "
        f"RL={y_rl_tr.sum()} ({100*y_rl_tr.mean():.2f}%), Oracle={np.maximum(y_pkg_tr, y_rl_tr).sum()} "
        f"({100*np.maximum(y_pkg_tr, y_rl_tr).mean():.2f}%), "
        f"RL_only={int((cls_tr == 1).sum())}, Pkg_only={int((cls_tr == 2).sum())}",
        flush=True,
    )
    print(
        f"[FIT-ROUTER] Val41 n={len(y_pkg_va)}: Pkg34={y_pkg_va.sum()} ({100*y_pkg_va.mean():.2f}%), "
        f"RL={y_rl_va.sum()} ({100*y_rl_va.mean():.2f}%), Oracle={np.maximum(y_pkg_va, y_rl_va).sum()} "
        f"({100*np.maximum(y_pkg_va, y_rl_va).mean():.2f}%), "
        f"RL_only={int(((y_pkg_va == 0) & (y_rl_va == 1)).sum())}, Pkg_only={int(((y_pkg_va == 1) & (y_rl_va == 0)).sum())}",
        flush=True,
    )

    # Feature subsets to benchmark strictly via 5-fold CV on train
    idx_vec_critics = np.array(list(range(76)) + [76, 77, 78], dtype=np.int64)
    idx_r2_only = np.array([i for i in range(ROUTER_FEAT_DIM) if i not in (77, 78, 80, 82, 83, 91)], dtype=np.int64)
    idx_all_104 = np.arange(ROUTER_FEAT_DIM, dtype=np.int64)

    feat_configs = [
        ('entry_41', 'vec76_V23', tr['feat_entry'][tr_ok], va['feat_entry'][va_ok], idx_vec_critics, True),
        ('entry_41', 'r2_only_98', tr['feat_entry'][tr_ok], va['feat_entry'][va_ok], idx_r2_only, False),
        ('entry_41', 'all_104', tr['feat_entry'][tr_ok], va['feat_entry'][va_ok], idx_all_104, True),
        ('first_combat', 'vec76_V23', tr['feat_fc'][tr_ok], va['feat_fc'][va_ok], idx_vec_critics, True),
        ('first_combat', 'r2_only_98', tr['feat_fc'][tr_ok], va['feat_fc'][va_ok], idx_r2_only, False),
        ('first_combat', 'all_104', tr['feat_fc'][tr_ok], va['feat_fc'][va_ok], idx_all_104, True),
    ]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates: List[Dict[str, Any]] = []

    def _fit_predict_one(model_name: str, reg: float, X_tr: np.ndarray, yp_tr: np.ndarray, yr_tr: np.ndarray, X_ev: np.ndarray):
        mu = X_tr.mean(axis=0).astype(np.float32)
        sd = np.maximum(X_tr.std(axis=0), 1e-4).astype(np.float32)
        Z_tr = np.clip((X_tr - mu) / sd, -8.0, 8.0)
        Z_ev = np.clip((X_ev - mu) / sd, -8.0, 8.0)
        yd_tr = (yr_tr - yp_tr).astype(np.float32)

        if model_name == 'linear_delta':
            m = Ridge(alpha=float(reg), random_state=42)
            m.fit(Z_tr, yd_tr)
            preds = m.predict(Z_ev).astype(np.float32)
            w = {'w_delta': m.coef_.astype(np.float32), 'b_delta': np.array([m.intercept_], dtype=np.float32)}
            return preds, mu, sd, w

        if model_name == 'two_head_logistic':
            m_rl = LogisticRegression(C=float(reg), max_iter=1000, random_state=42)
            m_pk = LogisticRegression(C=float(reg), max_iter=1000, random_state=42)
            m_rl.fit(Z_tr, yr_tr)
            m_pk.fit(Z_tr, yp_tr)
            preds = (m_rl.predict_proba(Z_ev)[:, 1] - m_pk.predict_proba(Z_ev)[:, 1]).astype(np.float32)
            w = {
                'w_rl': m_rl.coef_[0].astype(np.float32), 'b_rl': m_rl.intercept_.astype(np.float32),
                'w_pkg': m_pk.coef_[0].astype(np.float32), 'b_pkg': m_pk.intercept_.astype(np.float32),
            }
            return preds, mu, sd, w

        if model_name == 'discordant_logit':
            disc = (yr_tr != yp_tr)
            m = LogisticRegression(C=float(reg), max_iter=1000, random_state=42)
            m.fit(Z_tr[disc], (yr_tr[disc] > yp_tr[disc]).astype(np.int32))
            preds = (2.0 * m.predict_proba(Z_ev)[:, 1] - 1.0).astype(np.float32)
            w = {'w_disc': m.coef_[0].astype(np.float32), 'b_disc': m.intercept_.astype(np.float32)}
            return preds, mu, sd, w

        if model_name == 'four_class_softmax':
            c4 = np.where((yp_tr == 0) & (yr_tr == 0), 0,
                 np.where((yp_tr == 0) & (yr_tr == 1), 1,
                 np.where((yp_tr == 1) & (yr_tr == 0), 2, 3)))
            m = LogisticRegression(C=float(reg), max_iter=1000, random_state=42)
            m.fit(Z_tr, c4)
            probs = m.predict_proba(Z_ev)
            preds = (probs[:, 1] - probs[:, 2]).astype(np.float32)
            w = {'w_cls': m.coef_.astype(np.float32), 'b_cls': m.intercept_.astype(np.float32)}
            return preds, mu, sd, w

        if model_name == 'mlp_delta':
            m = MLPRegressor(
                hidden_layer_sizes=(32,), activation='tanh', alpha=float(reg),
                max_iter=200, early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=12, random_state=42,
            )
            m.fit(Z_tr, yd_tr)
            preds = m.predict(Z_ev).astype(np.float32)
            w = {
                'w_h1': m.coefs_[0].T.astype(np.float32),
                'b_h1': m.intercepts_[0].astype(np.float32),
                'w_out': m.coefs_[1].reshape(-1).astype(np.float32),
                'b_out': m.intercepts_[1].astype(np.float32),
            }
            return preds, mu, sd, w

        raise ValueError(model_name)

    model_grid = [
        ('linear_delta', [10.0, 50.0, 200.0, 800.0, 3000.0]),
        ('two_head_logistic', [0.005, 0.02, 0.1, 0.5]),
        ('discordant_logit', [0.005, 0.02, 0.1, 0.5]),
        ('four_class_softmax', [0.005, 0.02, 0.1, 0.5]),
        ('mlp_delta', [0.3, 1.0, 3.0, 10.0]),
    ]

    best_cv_entry = None
    for trig_mode, fset_name, X_tr_full, X_va_full, f_idx, needs_aux in feat_configs:
        X_tr = X_tr_full[:, f_idx]
        X_va = X_va_full[:, f_idx]
        for m_name, regs in model_grid:
            for reg in regs:
                oof = np.zeros((len(y_pkg_tr),), dtype=np.float32)
                for tr_i, te_i in skf.split(X_tr, cls_tr):
                    oof[te_i], _, _, _ = _fit_predict_one(
                        m_name, reg, X_tr[tr_i], y_pkg_tr[tr_i], y_rl_tr[tr_i], X_tr[te_i]
                    )
                disc_mask = (y_rl_tr != y_pkg_tr)
                disc_auc = float(roc_auc_score((y_rl_tr[disc_mask] > y_pkg_tr[disc_mask]).astype(np.int32), oof[disc_mask]))
                # Evaluate OOF at threshold=0.0 AND best CV-tuned threshold
                cv0 = _eval_routing_scores(oof, y_pkg_tr, y_rl_tr, threshold=0.0)
                best_cv_thr = 0.0
                best_cv_wins = cv0['routed_wins']
                for thr in np.linspace(-0.20, 0.20, 81):
                    r_t = _eval_routing_scores(oof, y_pkg_tr, y_rl_tr, threshold=float(thr))
                    if r_t['routed_wins'] > best_cv_wins:
                        best_cv_wins = r_t['routed_wins']
                        best_cv_thr = float(thr)
                cv_best = _eval_routing_scores(oof, y_pkg_tr, y_rl_tr, threshold=best_cv_thr)

                # Refit on all 9,779 train and evaluate on val_4_1
                va_preds, mu, sd, w_dict = _fit_predict_one(m_name, reg, X_tr, y_pkg_tr, y_rl_tr, X_va)
                va_at_cvthr = _eval_routing_scores(va_preds, y_pkg_va, y_rl_va, threshold=best_cv_thr)
                va_at_0 = _eval_routing_scores(va_preds, y_pkg_va, y_rl_va, threshold=0.0)
                # Sweep threshold on val_4_1 (only for diagnostics / selection)
                best_va_thr = best_cv_thr
                best_va_wins = va_at_cvthr['routed_wins']
                for thr in np.linspace(-0.20, 0.20, 81):
                    r_v = _eval_routing_scores(va_preds, y_pkg_va, y_rl_va, threshold=float(thr))
                    if r_v['routed_wins'] > best_va_wins:
                        best_va_wins = r_v['routed_wins']
                        best_va_thr = float(thr)
                va_best = _eval_routing_scores(va_preds, y_pkg_va, y_rl_va, threshold=best_va_thr)

                rec = {
                    'trigger_mode': trig_mode,
                    'feat_set': fset_name,
                    'needs_aux': needs_aux,
                    'model_type': m_name,
                    'reg': reg,
                    'disc_auc_cv': round(disc_auc, 4),
                    'cv_at_0': cv0,
                    'cv_best': cv_best,
                    'val_at_0': va_at_0,
                    'val_at_cvthr': va_at_cvthr,
                    'val_best': va_best,
                    'feat_indices': f_idx,
                    'mean': mu,
                    'std': sd,
                    'weights': w_dict,
                }
                candidates.append(rec)
                if best_cv_entry is None or (cv_best['routed_wins'], disc_auc) > (best_cv_entry['cv_best']['routed_wins'], best_cv_entry['disc_auc_cv']):
                    best_cv_entry = rec

    candidates.sort(key=lambda r: (r['cv_best']['routed_wins'], r['disc_auc_cv']), reverse=True)
    print('\n=== TOP 12 ROUTER MODELS BY 5-FOLD TRAIN CV ===', flush=True)
    for i, c in enumerate(candidates[:12], 1):
        print(
            f"  #{i:2d} {c['trigger_mode']:12s} {c['feat_set']:10s} {c['model_type']:18s} reg={c['reg']:<6g} "
            f"AUC={c['disc_auc_cv']:.4f} | CV={c['cv_best']['routed_pct']:.2f}% (thr={c['cv_best']['threshold']:+.3f} rl={c['cv_best']['rl_frac_pct']:.1f}%) "
            f"| val@cvthr={c['val_at_cvthr']['routed_wins']}/{c['val_at_cvthr']['n']} ({c['val_at_cvthr']['routed_pct']:.2f}%) "
            f"| val@best={c['val_best']['routed_wins']}/{c['val_best']['n']} (thr={c['val_best']['threshold']:+.3f} rl={c['val_best']['rl_frac_pct']:.1f}%)",
            flush=True,
        )

    # Save top CV winner (at CV threshold AND at val_4_1-selected threshold) + verify pure-NumPy parity!
    assert best_cv_entry is not None
    for tag, thr_use in (
        ('router_best_cvthr.npz', best_cv_entry['cv_best']['threshold']),
        ('router_best_valthr.npz', best_cv_entry['val_best']['threshold']),
    ):
        payload: Dict[str, Any] = {
            'schema_version': np.array(ROUTER_SCHEMA_VERSION),
            'model_type': np.array(best_cv_entry['model_type']),
            'trigger_mode': np.array(best_cv_entry['trigger_mode']),
            'feat_indices': best_cv_entry['feat_indices'],
            'mean': best_cv_entry['mean'],
            'std': best_cv_entry['std'],
            'threshold': np.array(thr_use, dtype=np.float32),
            'needs_aux': np.int32(1 if best_cv_entry['needs_aux'] else 0),
        }
        payload.update(best_cv_entry['weights'])
        out_p = out_dir / tag
        np.savez_compressed(out_p, **payload)
        # Verify pure-NumPy parity against sklearn predictions
        rt = Soko41EntryRouter.from_npz(out_p, use_cache=False)
        X_va_chk = (va['feat_fc'] if best_cv_entry['trigger_mode'] == 'first_combat' else va['feat_entry'])[va_ok]
        np_scores = np.array([rt.predict_delta(row) for row in X_va_chk], dtype=np.float32)
        ev_chk = _eval_routing_scores(np_scores, y_pkg_va, y_rl_va, threshold=thr_use)
        print(f'[EXPORTED] {out_p} -> pure-NumPy val_4_1 check: {json.dumps(ev_chk)}', flush=True)

    # Also save JSON report (without numpy weight arrays)
    rep = [
        {k: v for k, v in c.items() if k not in ('feat_indices', 'mean', 'std', 'weights')}
        for c in candidates[:25]
    ]
    (out_dir / 'router_cv_report.json').write_text(json.dumps(rep, indent=2))


# ==============================================================================
# 3. Track B: RL v4 BC Shard Harvester (Pkg34 Wins + r2 Rescues -> 31ch Packed Shards)
# ==============================================================================

def _v4_bc_harvest_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Replay one known-winning checkpoint (either Pkg34 or r2) and save a v4 31ch bc_s{seed}.npz."""
    ckpt_path = str(task['ckpt_path'])
    source = str(task['source'])  # 'pkg34' | 'r2'
    r2_weights_path = str(task.get('r2_weights') or '')
    out_ep_dir = Path(task['out_ep_dir'])
    solution_dir = str(task['solution_dir'])
    wall_budget = float(task.get('wall_budget', 180.0))
    max_steps = int(task.get('max_steps', 45000))

    enable_rl = (source == 'r2')
    _configure_worker_pkg34_env(solution_dir, enable_rl=enable_rl)

    from nethackers.arena.environment import NLEEnvironment
    from nethackers.arena.seeds import trajectory_spec
    from nethackers.contracts.models import DEFAULT_NO_PROGRESS_TIMEOUT
    from autoascend.agent import Agent, AgentFinished
    from autoascend.soko_rl.actions import NUM_ACTIONS
    from autoascend.soko_rl.controller import (
        Soko41BCCollector,
        Soko41RLController,
        hydrate_agent_meta,
    )
    from autoascend.soko_rl.features import GRID_CHANNELS, GRID_SIZE, SCHEMA_SHA256, VEC_DIM
    from autoascend.soko_rl.numpy_policy import load_soko41_policy_npz
    from fast_soko_runner import DirectNLEAdapter

    t0 = time.monotonic()
    ck = np.load(ckpt_path, allow_pickle=False)
    seed = int(ck['seed'])
    acts = ck['actions']
    meta_json = ck['agent_meta_json'] if 'agent_meta_json' in ck.files else None

    arena_env = NLEEnvironment(
        max_steps=int(len(acts)) + max_steps + 2000,
        no_progress_timeout=DEFAULT_NO_PROGRESS_TIMEOUT,
        character='val-dwa-law-fem',
    )
    spec = trajectory_spec('public', 'local', seed)
    env = arena_env._env
    env._reward_fn = lambda *a, **kw: 0.0
    error_str = None

    try:
        obs = arena_env.reset(spec)
        oracle = _open_oracle_safe(arena_env)
        for a in acts:
            obs, _, term, trunc, _ = env.step(int(a))
            if term or trunc:
                return {'seed': seed, 'source': source, 'win': False, 'steps': 0, 'error': 'premature_replay_end', 'wall_s': round(time.monotonic() - t0, 3)}

        adapter = DirectNLEAdapter(
            env, obs, oracle,
            seed=seed,
            max_steps=max_steps,
            wall_budget=wall_budget,
            early_stop_soko_drop=True,
        )
        adapter._maybe_record_ckpt(obs)
        agent = Agent(adapter, panic_on_errors=True)
        agent.resumed_game = True
        adapter.agent_ref = agent
        hydrate_agent_meta(agent, meta_json)

        bc_col = None
        ctrl = None
        if source == 'pkg34':
            bc_col = Soko41BCCollector()
            agent._soko41_bc_observer = bc_col
        else:
            r2_pol = load_soko41_policy_npz(r2_weights_path, use_cache=True)
            ctrl = Soko41RLController(
                agent,
                policy=r2_pol,
                deterministic=True,
                record_rollout=True,
                max_rl_steps_ep=4000,
            )
            agent._soko41_rl_controller = ctrl

        def _on_alarm(_signum, _frame):
            adapter.wall_stopped = True
            adapter.truncated = True
            raise AgentFinished()

        prev_alarm = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(max(25, int(wall_budget) + 15))
        try:
            agent.main()
        except AgentFinished:
            pass
        except Exception:
            error_str = traceback.format_exc(limit=8)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, prev_alarm)

        won = bool(adapter.finish_sokoban)
        n_steps = 0
        out_p = out_ep_dir / f'bc_s{seed}.npz'
        if won and error_str is None:
            if source == 'pkg34' and bc_col is not None and len(bc_col.actions) > 0:
                bc_col.save_episode(out_ep_dir, seed, True)
                n_steps = len(bc_col.actions)
            elif source == 'r2' and ctrl is not None:
                trs = ctrl.finalize_episode(finish_sokoban=True, died=False, dropped_or_timeout=False)
                n_steps = len(trs)
                if n_steps > 0:
                    grids = np.stack([tr['grid'] for tr in trs], axis=0).astype(np.float16)
                    vecs = np.stack([tr['vec'] for tr in trs], axis=0).astype(np.float32)
                    masks = np.stack([tr['mask'] for tr in trs], axis=0).astype(bool)
                    actions = np.asarray([tr['action'] for tr in trs], dtype=np.int16)
                    dones = np.zeros((n_steps,), dtype=bool)
                    dones[-1] = True
                    out_ep_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        out_p,
                        schema_sha256=np.array(SCHEMA_SHA256),
                        seed=np.int64(seed),
                        win=np.bool_(True),
                        grids=grids,
                        vecs=vecs,
                        masks=masks,
                        actions=actions,
                        dones=dones,
                        meta_json=np.array(json.dumps({
                            'source': 'r2', 'total_decisions': n_steps,
                            'mapped_legal': n_steps, 'mapped_masked': 0, 'unmapped': 0,
                        })),
                    )
        return {
            'seed': seed,
            'source': source,
            'win': won,
            'steps': n_steps,
            'error': error_str,
            'wall_s': round(time.monotonic() - t0, 3),
        }
    finally:
        arena_env.close()


def pack_bc_episodes_to_shards(
    ep_files: List[Path],
    out_dir: Path,
    *,
    num_shards: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """Pack individual bc_s*.npz files into num_shards compressed bc_shard_*.npz files."""
    from autoascend.soko_rl.features import SCHEMA_SHA256

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ep_files))
    splits = np.array_split(perm, max(1, min(num_shards, len(ep_files))))
    tot_eps = 0
    tot_steps = 0
    tot_bytes = 0
    for sh_i, idxs in enumerate(splits):
        g_l, v_l, m_l, a_l = [], [], [], []
        offs = [0]
        ewins = []
        eseeds = []
        cur = 0
        for idx in idxs:
            fp = ep_files[int(idx)]
            with np.load(fp, allow_pickle=False) as d:
                n = len(d['actions'])
                if n == 0:
                    continue
                g_l.append(d['grids'].astype(np.float16, copy=False))
                v_l.append(d['vecs'].astype(np.float32, copy=False))
                m_l.append(d['masks'].astype(bool, copy=False))
                a_l.append(d['actions'].astype(np.int16, copy=False))
                cur += n
                offs.append(cur)
                ewins.append(bool(d['win']))
                eseeds.append(int(d['seed']))
        if not g_l:
            continue
        out_p = out_dir / f'bc_shard_{sh_i:03d}.npz'
        np.savez_compressed(
            out_p,
            schema_sha256=np.array(SCHEMA_SHA256),
            is_packed_shard=np.bool_(True),
            ep_offsets=np.asarray(offs, dtype=np.int64),
            ep_wins=np.asarray(ewins, dtype=bool),
            ep_seeds=np.asarray(eseeds, dtype=np.int64),
            grids=np.concatenate(g_l, axis=0),
            vecs=np.concatenate(v_l, axis=0),
            masks=np.concatenate(m_l, axis=0),
            actions=np.concatenate(a_l, axis=0),
        )
        tot_eps += len(ewins)
        tot_steps += cur
        tot_bytes += out_p.stat().st_size
        print(
            f'  [PACK shard {sh_i + 1}/{len(splits)}] eps={len(ewins)} steps={cur} '
            f'size={out_p.stat().st_size / (1024*1024):.1f} MB',
            flush=True,
        )
    return {
        'shards': len(splits),
        'episodes': tot_eps,
        'total_steps': tot_steps,
        'total_mb': round(tot_bytes / (1024 * 1024), 1),
    }


def run_harvest_v4_bc(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    ep_dir = out_dir / 'episodes'
    ep_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(args.manifest_json).read_text())
    if args.limit > 0:
        manifest = manifest[:args.limit]

    todo: List[Dict[str, Any]] = []
    skipped = 0
    for item in manifest:
        cp = str(item['ckpt_path'])
        seed = int(Path(cp).stem.split('_s')[-1])
        if (ep_dir / f'bc_s{seed}.npz').exists() and not args.overwrite:
            skipped += 1
            continue
        todo.append({
            'ckpt_path': cp,
            'source': str(item['source']),
            'r2_weights': str(Path(args.r2_weights).resolve()) if args.r2_weights else '',
            'out_ep_dir': str(ep_dir),
            'solution_dir': str(REPO_ROOT),
            'wall_budget': float(args.wall_budget),
            'max_steps': int(args.max_steps),
        })

    print(
        f'[HARVEST-V4-BC] manifest={len(manifest)} skipped={skipped} todo={len(todo)} workers={args.workers}',
        flush=True,
    )
    t0 = time.monotonic()
    cnt = {'done': 0, 'wins': 0, 'steps': 0, 'errs': 0}

    def _count(r: Dict[str, Any]) -> None:
        cnt['done'] += 1
        if r.get('win'):
            cnt['wins'] += 1
            cnt['steps'] += int(r.get('steps', 0))
        if r.get('error') is not None:
            cnt['errs'] += 1
        done = cnt['done']
        if done % 100 == 0 or done == len(todo):
            el = time.monotonic() - t0
            rate = 3600.0 * done / max(1.0, el)
            print(
                f"  [{done}/{len(todo)}] wins={cnt['wins']} steps={cnt['steps']} err={cnt['errs']} "
                f'rate={rate:.0f}/hr elapsed={el:.1f}s',
                flush=True,
            )

    if todo:
        pstats = run_pool_resilient(
            _v4_bc_harvest_worker, todo, int(args.workers),
            on_result=lambda _t, r: _count(r),
            on_error=lambda _t, exc: _count({'win': False, 'steps': 0, 'error': f'worker_exc: {exc}'}),
            task_timeout=float(args.wall_budget) + 180.0,
        )
        print(f'  [POOL STATS] {pstats}', flush=True)

    # Pack into train shards + 5% disjoint val shard for fast scp & Mac Mini MPS training
    all_eps = sorted(ep_dir.glob('bc_s*.npz'))
    print(f'[PACK] Found {len(all_eps)} winning v4 BC episodes in {ep_dir}', flush=True)
    if all_eps and args.num_shards > 0:
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(all_eps))
        n_val = max(1, int(round(float(args.val_frac) * len(all_eps)))) if len(all_eps) >= 20 else 0
        val_eps = [all_eps[int(i)] for i in perm[:n_val]]
        tr_eps = [all_eps[int(i)] for i in perm[n_val:]]
        tr_info = pack_bc_episodes_to_shards(tr_eps, out_dir / 'train_shards', num_shards=args.num_shards, seed=args.seed)
        val_info = pack_bc_episodes_to_shards(val_eps, out_dir / 'val_shards', num_shards=1, seed=args.seed + 1) if val_eps else {}
        summary = {'train_shards': tr_info, 'val_shards': val_info}
        (out_dir / 'pack_summary.json').write_text(json.dumps(summary, indent=2))
        print('[PACK DONE]', json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description='Sokoban 4:1 Router & v4 BC Shard Harvester')
    ap.add_argument('--mode', choices=('harvest-router', 'fit-router', 'harvest-v4-bc'), required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--workers', type=int, default=88)
    ap.add_argument('--wall-budget', type=float, default=180.0)
    ap.add_argument('--max-steps', type=int, default=45000)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--overwrite', action='store_true')

    # harvest-router args
    ap.add_argument('--ckpt-dirs', default='')
    ap.add_argument('--seeds-file', default='')
    ap.add_argument('--run-mode', choices=('run_r2', 'extract_only', 'run_pkg'), default='run_r2')
    ap.add_argument('--primary-weights', default='')
    ap.add_argument('--aux-weights', default='')

    # fit-router args
    ap.add_argument('--train-dataset', default='')
    ap.add_argument('--val-dataset', default='')

    # harvest-v4-bc args
    ap.add_argument('--manifest-json', default='')
    ap.add_argument('--r2-weights', default='')
    ap.add_argument('--num-shards', type=int, default=12)
    ap.add_argument('--val-frac', type=float, default=0.05)

    args = ap.parse_args()
    if args.mode == 'harvest-router':
        run_harvest_router(args)
    elif args.mode == 'fit-router':
        run_fit_router(args)
    elif args.mode == 'harvest-v4-bc':
        run_harvest_v4_bc(args)


if __name__ == '__main__':
    main()
