"""PyTorch-free push-based rollout & evaluation workers for Sokoban 4:1 RL.

Runs inside spawned CPU worker processes WITHOUT importing PyTorch (low RAM,
zero CUDA fork issues, bit-identical execution path to production evaluation).
"""
from __future__ import annotations

import json
import os
import signal
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .actions import NUM_ACTIONS
from .features import GRID_CHANNELS, GRID_SIZE, VEC_DIM
from .numpy_policy import HIDDEN_DIM

REPO_ROOT = Path(__file__).resolve().parents[2]
NETHACK_ROOT = Path(os.environ.get('NETHACK_ROOT', str(REPO_ROOT.parent)))

_WEIGHTS_CACHE: Dict[str, Tuple[int, Dict[str, np.ndarray]]] = {}


def _resolve_weights(task: Dict[str, Any]) -> Optional[Dict[str, np.ndarray]]:
    """Resolve weights either directly from task['weights'] or cached from task['weights_path']."""
    w = task.get('weights')
    if w is not None:
        return w
    wp = task.get('weights_path')
    if not wp:
        return None
    wp_str = str(wp)
    mtime_ns = os.stat(wp_str).st_mtime_ns
    cached = _WEIGHTS_CACHE.get(wp_str)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1]
    with np.load(wp_str, allow_pickle=False) as wz:
        w_dict = {k: wz[k] for k in wz.files}
    _WEIGHTS_CACHE.clear()
    _WEIGHTS_CACHE[wp_str] = (mtime_ns, w_dict)
    return w_dict


def _ensure_worker_env(solution_dir: str, enable_rl: bool = True) -> None:
    """Configure AutoAscend Pkg34 env + jf_config inside worker process."""
    if solution_dir not in sys.path:
        sys.path.insert(0, solution_dir)
    if str(NETHACK_ROOT) not in sys.path:
        sys.path.insert(0, str(NETHACK_ROOT))

    # Import canonical Pkg34 env & cfg from fast_soko_runner
    scripts_tv = str(Path(solution_dir) / 'scripts' / 'tactical_value')
    if scripts_tv not in sys.path:
        sys.path.insert(0, scripts_tv)
    from fast_soko_runner import DEFAULT_CFG, DEFAULT_GAME_ENV

    for k, v in DEFAULT_GAME_ENV.items():
        os.environ.setdefault(k, v)
    cfg = dict(DEFAULT_CFG)
    cfg['SOKO41_RL_COMBAT_V1'] = bool(enable_rl)
    os.environ['JF_CFG'] = json.dumps(cfg)

    cache_root = Path(tempfile.gettempdir()) / 'nethack_arena_submission_cache'
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('NUMBA_CACHE_DIR', str(cache_root / 'numba'))

    # Also update ALL DEFAULT_CFG flags on already-imported jf_config module (fixes pre-env import order!)
    if 'autoascend.jf_config' in sys.modules:
        jfc = sys.modules['autoascend.jf_config']
        for k, v in cfg.items():
            if hasattr(jfc, k):
                setattr(jfc, k, v)
        jfc.DITCH_PET = os.environ.get('JF_DITCH_PET') == '1'


def _open_oracle(arena_env):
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


def _compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact episodic GAE advantages and returns."""
    T = len(rewards)
    adv = np.zeros((T,), dtype=np.float32)
    last_gae = 0.0
    for t in range(T - 1, -1, -1):
        not_done = 0.0 if dones[t] else 1.0
        next_v = 0.0 if (t == T - 1 or dones[t]) else float(values[t + 1])
        delta = float(rewards[t]) + gamma * next_v * not_done - float(values[t])
        last_gae = delta + gamma * gae_lambda * not_done * last_gae
        adv[t] = last_gae
    ret = adv + values
    return adv, ret


def _chunk_episode_transitions(
    transitions: List[Dict[str, Any]],
    seq_len: int,
    gamma: float,
    gae_lambda: float,
) -> Optional[Dict[str, np.ndarray]]:
    """Pack one episode's transitions into padded fixed-length GRU chunks."""
    n = len(transitions)
    if n == 0:
        return None

    rewards = np.asarray([tr['reward'] for tr in transitions], dtype=np.float32)
    values = np.asarray([tr['value'] for tr in transitions], dtype=np.float32)
    dones = np.asarray([tr['done'] for tr in transitions], dtype=bool)
    advs, rets = _compute_gae(rewards, values, dones, gamma=gamma, gae_lambda=gae_lambda)

    n_chunks = (n + seq_len - 1) // seq_len
    grids = np.zeros((n_chunks, seq_len, GRID_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float16)
    vecs = np.zeros((n_chunks, seq_len, VEC_DIM), dtype=np.float32)
    masks = np.zeros((n_chunks, seq_len, NUM_ACTIONS), dtype=bool)
    masks[:, :, 19] = True  # padded slots keep ACT_WAIT legal to avoid all-masked softmax NaNs
    h0s = np.zeros((n_chunks, HIDDEN_DIM), dtype=np.float32)
    actions = np.zeros((n_chunks, seq_len), dtype=np.int64)
    old_log_probs = np.zeros((n_chunks, seq_len), dtype=np.float32)
    old_values = np.zeros((n_chunks, seq_len), dtype=np.float32)
    chunk_advs = np.zeros((n_chunks, seq_len), dtype=np.float32)
    chunk_rets = np.zeros((n_chunks, seq_len), dtype=np.float32)
    chunk_dones = np.ones((n_chunks, seq_len), dtype=bool)
    chunk_h_resets = np.zeros((n_chunks, seq_len), dtype=bool)
    valid = np.zeros((n_chunks, seq_len), dtype=bool)

    for c in range(n_chunks):
        s0 = c * seq_len
        s1 = min(n, s0 + seq_len)
        h0s[c] = transitions[s0]['h_in']
        for i, idx in enumerate(range(s0, s1)):
            tr = transitions[idx]
            grids[c, i] = tr['grid']
            vecs[c, i] = tr['vec']
            masks[c, i] = tr['mask']
            actions[c, i] = tr['action']
            old_log_probs[c, i] = tr['log_prob']
            old_values[c, i] = tr['value']
            chunk_advs[c, i] = advs[idx]
            chunk_rets[c, i] = rets[idx]
            chunk_dones[c, i] = dones[idx]
            chunk_h_resets[c, i] = bool(tr.get('h_reset', False))
            valid[c, i] = True

    return {
        'grids': grids,
        'vecs': vecs,
        'masks': masks,
        'h0s': h0s,
        'actions': actions,
        'old_log_probs': old_log_probs,
        'old_values': old_values,
        'advantages': chunk_advs,
        'returns': chunk_rets,
        'dones': chunk_dones,
        'h_resets': chunk_h_resets,
        'valid': valid,
    }


def run_single_ckpt_episode(
    ckpt_path: str,
    *,
    weights: Optional[Dict[str, np.ndarray]],
    solution_dir: str,
    deterministic: bool = True,
    record_rollout: bool = False,
    enable_rl: bool = True,
    rng: Optional[np.random.Generator] = None,
    temperature: float = 1.0,
    gamma: float = 0.99,
    drop_penalty: float = 0.10,
    max_steps: int = 45000,
    max_rl_steps_ep: int = 2500,
    wall_budget: float = 120.0,
) -> Dict[str, Any]:
    """Run one 4:1 checkpoint episode through the exact production Agent.main() path."""
    _ensure_worker_env(solution_dir, enable_rl=enable_rl)

    from nethackers.arena.environment import NLEEnvironment
    from nethackers.arena.seeds import trajectory_spec
    from nethackers.contracts.models import DEFAULT_NO_PROGRESS_TIMEOUT
    from autoascend.agent import Agent, AgentFinished
    from autoascend.soko_rl.controller import Soko41RLController, hydrate_agent_meta
    from autoascend.soko_rl.numpy_policy import load_soko41_policy_dict
    from fast_soko_runner import DirectNLEAdapter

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
    transitions: List[Dict[str, Any]] = []
    action_counts = np.zeros((NUM_ACTIONS,), dtype=np.int64)
    rl_turns = 0
    ep_return = 0.0
    t0 = time.monotonic()

    try:
        obs = arena_env.reset(spec)
        oracle = _open_oracle(arena_env)
        for a in acts:
            obs, _, term, trunc, _ = env.step(int(a))
            if term or trunc:
                error_str = f'Checkpoint replay ended prematurely on seed {seed}'
                return {
                    'seed': seed,
                    'win': False,
                    'died': False,
                    'dropped_or_timeout': False,
                    'error': error_str,
                    'steps': 0,
                    'rl_turns': 0,
                    'ep_return': 0.0,
                    'wall_s': round(time.monotonic() - t0, 3),
                    'action_counts': action_counts,
                    'transitions': transitions,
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

        ctrl = None
        if enable_rl and weights is not None:
            np_pol = load_soko41_policy_dict(weights)
            ctrl = Soko41RLController(
                agent,
                policy=np_pol,
                deterministic=deterministic,
                record_rollout=record_rollout,
                rng=rng,
                temperature=temperature,
                gamma=gamma,
                drop_penalty=drop_penalty,
                max_rl_steps_ep=max_rl_steps_ep,
            )
            agent._soko41_rl_controller = ctrl

        def _on_alarm(_signum, _frame):
            adapter.wall_stopped = True
            adapter.truncated = True
            raise AgentFinished()

        prev_alarm = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(max(20, int(wall_budget) + 15))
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
        dropped_or_to = bool(
            adapter.early_stopped_drop
            or adapter.truncated
            or adapter.wall_stopped
            or (ctrl is not None and ctrl._reached_rl_timeout)
        )
        died = bool(not won and not dropped_or_to and error_str is None)

        if ctrl is not None:
            transitions = ctrl.finalize_episode(
                finish_sokoban=won,
                died=died,
                dropped_or_timeout=dropped_or_to,
            )
            action_counts = ctrl.action_counts.copy()
            rl_turns = int(ctrl.reward_tracker.rl_turns_ep)
            ep_return = float(sum(tr['reward'] for tr in transitions)) if transitions else 0.0

        return {
            'seed': seed,
            'win': won,
            'died': died,
            'dropped_or_timeout': dropped_or_to,
            'error': error_str,
            'steps': int(adapter.steps),
            'rl_turns': rl_turns,
            'ep_return': ep_return,
            'wall_s': round(time.monotonic() - t0, 3),
            'action_counts': action_counts,
            'transitions': transitions,
        }
    finally:
        arena_env.close()


def rollout_worker_batch(task: Dict[str, Any]) -> Dict[str, Any]:
    """Collect >= min_steps RL transitions across sampled train checkpoints."""
    worker_id = int(task['worker_id'])
    weights = _resolve_weights(task)
    ckpt_paths = list(task['ckpt_paths'])
    min_steps = int(task['min_steps'])
    seq_len = int(task['seq_len'])
    gamma = float(task['gamma'])
    drop_penalty = float(task.get('drop_penalty', 0.10))
    gae_lambda = float(task['gae_lambda'])
    temperature = float(task['temperature'])
    max_rl_steps_ep = int(task['max_rl_steps_ep'])
    wall_budget = float(task['wall_budget'])
    solution_dir = str(task['solution_dir'])
    rng = np.random.default_rng(int(task['rng_seed']))

    chunks_list: List[Dict[str, np.ndarray]] = []
    total_steps = 0
    episodes = 0
    wins = 0
    deaths = 0
    drops = 0
    errors = 0
    error_samples: List[str] = []
    ep_returns: List[float] = []
    ep_rl_turns: List[int] = []
    ep_ckpt_wins: List[Tuple[str, int]] = []
    action_counts = np.zeros((NUM_ACTIONS,), dtype=np.int64)

    # Shuffle local sampling order so workers cover diverse checkpoints without repeats
    order = rng.permutation(len(ckpt_paths))
    ptr = 0
    max_eps = int(task.get('max_episodes', max(4, min_steps // 4 + 4)))

    while total_steps < min_steps and episodes < max_eps:
        if ptr >= len(order):
            order = rng.permutation(len(ckpt_paths))
            ptr = 0
        ckpt_p = ckpt_paths[int(order[ptr])]
        ptr += 1

        res = run_single_ckpt_episode(
            ckpt_p,
            weights=weights,
            solution_dir=solution_dir,
            deterministic=False,
            record_rollout=True,
            enable_rl=True,
            rng=rng,
            temperature=temperature,
            gamma=gamma,
            drop_penalty=drop_penalty,
            max_rl_steps_ep=max_rl_steps_ep,
            wall_budget=wall_budget,
        )
        episodes += 1
        if res['win']:
            wins += 1
        elif res['died']:
            deaths += 1
        elif res['dropped_or_timeout']:
            drops += 1
        if res['error'] is not None:
            errors += 1
            if len(error_samples) < 3:
                error_samples.append(f"seed={res['seed']}: {res['error']}")
        action_counts += res['action_counts']
        ep_rl_turns.append(res['rl_turns'])
        ep_returns.append(res['ep_return'])
        if res['error'] is None:
            ep_ckpt_wins.append((str(ckpt_p), 1 if res['win'] else 0))

        if res['transitions'] and res['error'] is None:
            packed = _chunk_episode_transitions(res['transitions'], seq_len, gamma, gae_lambda)
            if packed is not None:
                chunks_list.append(packed)
                total_steps += len(res['transitions'])

    if chunks_list:
        merged = {
            k: np.concatenate([c[k] for c in chunks_list], axis=0)
            for k in chunks_list[0].keys()
        }
    else:
        merged = None

    return {
        'worker_id': worker_id,
        'batch': merged,
        'total_steps': total_steps,
        'episodes': episodes,
        'wins': wins,
        'deaths': deaths,
        'drops': drops,
        'errors': errors,
        'error_samples': error_samples,
        'ep_returns': ep_returns,
        'ep_rl_turns': ep_rl_turns,
        'ep_ckpt_wins': ep_ckpt_wins,
        'action_counts': action_counts,
    }


def eval_worker_single(task: Dict[str, Any]) -> Dict[str, Any]:
    """Run one evaluation episode on a val_4_1 checkpoint (greedy if temperature <= 0)."""
    temp = float(task.get('temperature', 0.0))
    det = (temp <= 0.0)
    rng = None if det else np.random.default_rng(int(task.get('eval_seed', 42)))
    res = run_single_ckpt_episode(
        str(task['ckpt_path']),
        weights=_resolve_weights(task),
        solution_dir=str(task['solution_dir']),
        deterministic=det,
        record_rollout=False,
        enable_rl=bool(task.get('enable_rl', True)),
        rng=rng,
        temperature=max(0.01, temp) if not det else 1.0,
        wall_budget=float(task.get('wall_budget', 120.0)),
        max_steps=int(task.get('max_steps', 45000)),
    )
    res.pop('transitions', None)
    return res
