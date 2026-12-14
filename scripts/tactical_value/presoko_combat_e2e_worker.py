"""Torch-free live full-episode (--stop-at-44) Pre-Sokoban Combat RL rollout worker.

Zero top-level `torch` or `autoascend` imports so macOS spawned ProcessPoolExecutor
workers never import torch, while reusing imported modules + NLEEnvironment via
`ae.reset(...)` across episodes within each worker process.
"""
from __future__ import annotations

import atexit
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

REPO_ROOT = Path(__file__).resolve().parents[2]
NETHACK_ROOT = REPO_ROOT.parent

# Per-worker cached imports & reusable NLEEnvironment (zero cold spawn / re-import overhead)
_WORKER_MODS: Optional[Dict[str, Any]] = None
_WORKER_ENV: Any = None
_WORKER_ENV_KEY: Optional[Tuple[int, str]] = None


def _close_worker_env() -> None:
    global _WORKER_ENV, _WORKER_ENV_KEY
    env = _WORKER_ENV
    _WORKER_ENV = None
    _WORKER_ENV_KEY = None
    if env is not None:
        try:
            env.close()
        except Exception:
            pass


atexit.register(_close_worker_env)


def _ensure_worker_mods() -> Dict[str, Any]:
    global _WORKER_MODS
    if _WORKER_MODS is not None:
        return _WORKER_MODS

    for p in (str(REPO_ROOT), str(NETHACK_ROOT), str(REPO_ROOT / 'scripts' / 'tactical_value')):
        if p not in sys.path:
            sys.path.insert(0, p)

    import numpy as np
    import fast_soko_runner as fsr

    for k, v in fsr.DEFAULT_GAME_ENV.items():
        os.environ.setdefault(k, v)

    # Set default JF_CFG before importing autoascend so jf_config resolves cleanly
    cfg = dict(fsr.DEFAULT_CFG)
    cfg['PRESOKO_COMBAT_RL_V1'] = True
    cfg['PRESOKO_COMBAT_RL_TACTICAL_ONLY'] = True
    os.environ['JF_CFG'] = json.dumps(cfg)

    from nethackers.arena.environment import NLEEnvironment
    from nethackers.arena.seeds import trajectory_spec
    from nethackers.contracts.models import DEFAULT_NO_PROGRESS_TIMEOUT
    from autoascend import jf_config
    from autoascend.agent import Agent, AgentFinished
    from autoascend.presoko_combat_rl.actions import (
        ACT_ELBERETH,
        ACT_PRAY,
        ACT_QUAFF_HEAL,
        ACT_STAIRS,
        ACT_YIELD,
        ACT_ZAP_BASE,
        ACT_ZAP_CONTROL,
        ACT_ZAP_DIG_ESC,
        ACT_ZAP_TELEPORT,
    )
    from autoascend.presoko_combat_rl.controller import (
        CombatTrajectoryRecorder,
        PreSokoCombatRLController,
    )
    from autoascend.presoko_combat_rl.numpy_policy import load_cached_presoko_combat_policy

    _WORKER_MODS = {
        'np': np,
        'fsr': fsr,
        'NLEEnvironment': NLEEnvironment,
        'trajectory_spec': trajectory_spec,
        'DEFAULT_NO_PROGRESS_TIMEOUT': DEFAULT_NO_PROGRESS_TIMEOUT,
        'jf_config': jf_config,
        'Agent': Agent,
        'AgentFinished': AgentFinished,
        'ACT_ELBERETH': ACT_ELBERETH,
        'ACT_PRAY': ACT_PRAY,
        'ACT_QUAFF_HEAL': ACT_QUAFF_HEAL,
        'ACT_STAIRS': ACT_STAIRS,
        'ACT_YIELD': ACT_YIELD,
        'ACT_ZAP_BASE': ACT_ZAP_BASE,
        'ACT_ZAP_CONTROL': ACT_ZAP_CONTROL,
        'ACT_ZAP_DIG_ESC': ACT_ZAP_DIG_ESC,
        'ACT_ZAP_TELEPORT': ACT_ZAP_TELEPORT,
        'CombatTrajectoryRecorder': CombatTrajectoryRecorder,
        'PreSokoCombatRLController': PreSokoCombatRLController,
        'load_cached_presoko_combat_policy': load_cached_presoko_combat_policy,
    }
    return _WORKER_MODS


def _get_worker_env(mods: Dict[str, Any], env_max_steps: int, character: str = 'val-dwa-law-fem'):
    global _WORKER_ENV, _WORKER_ENV_KEY
    key = (int(env_max_steps), str(character))
    if _WORKER_ENV is None or _WORKER_ENV_KEY != key:
        _close_worker_env()
        ae = mods['NLEEnvironment'](
            max_steps=key[0],
            no_progress_timeout=mods['DEFAULT_NO_PROGRESS_TIMEOUT'],
            character=key[1],
        )
        ae._env._reward_fn = lambda *a, **kw: 0.0
        _WORKER_ENV = ae
        _WORKER_ENV_KEY = key
    return _WORKER_ENV


def run_e2e_presoko_episode(task: Dict[str, Any]) -> Dict[str, Any]:
    """Run one full --stop-at-44 Pre-Sokoban episode and return segmented combat encounters."""
    mods = _ensure_worker_mods()
    np = mods['np']
    fsr = mods['fsr']
    jf_config = mods['jf_config']
    Agent = mods['Agent']
    AgentFinished = mods['AgentFinished']
    ACT_ELBERETH = mods['ACT_ELBERETH']
    ACT_PRAY = mods['ACT_PRAY']
    ACT_QUAFF_HEAL = mods['ACT_QUAFF_HEAL']
    ACT_STAIRS = mods['ACT_STAIRS']
    ACT_YIELD = mods['ACT_YIELD']
    ACT_ZAP_BASE = mods['ACT_ZAP_BASE']
    ACT_ZAP_CONTROL = mods['ACT_ZAP_CONTROL']
    ACT_ZAP_DIG_ESC = mods['ACT_ZAP_DIG_ESC']
    ACT_ZAP_TELEPORT = mods['ACT_ZAP_TELEPORT']
    CombatTrajectoryRecorder = mods['CombatTrajectoryRecorder']
    PreSokoCombatRLController = mods['PreSokoCombatRLController']
    load_cached_presoko_combat_policy = mods['load_cached_presoko_combat_policy']

    seed = int(task['seed'])
    weights_path = str(task['weights_path'])
    deterministic = bool(task.get('deterministic', False))
    temperature = float(task.get('temperature', 1.0))
    mix_eps = float(task.get('mix_eps', 0.0))
    rng_seed = int(task.get('rng_seed', seed))
    record_encounters = bool(task.get('record_encounters', True))
    max_steps = int(task.get('max_steps', 200000))
    wall_budget = float(task.get('wall_budget', 180.0))
    allow_stairs = bool(task.get('allow_stairs', False))
    allow_elbereth = bool(task.get('allow_elbereth', False))

    # Sync jf_config explicitly inside reused worker
    jf_config.PRESOKO_COMBAT_RL_V1 = True
    jf_config.PRESOKO_COMBAT_RL_TACTICAL_ONLY = True
    jf_config.PRESOKO_COMBAT_RL_ALLOW_STAIRS = allow_stairs
    jf_config.PRESOKO_COMBAT_RL_ALLOW_ELBERETH = allow_elbereth
    jf_config.PRESOKO_COMBAT_RL_WEIGHTS_PATH = weights_path
    jf_config.PRESOKO_COMBAT_RL_DETERMINISTIC = deterministic
    jf_config.PRESOKO_COMBAT_RL_TEMPERATURE = temperature

    t0 = time.monotonic()
    ae = _get_worker_env(mods, max_steps + 60000, 'val-dwa-law-fem')
    err_str = None
    env_dirty = False
    try:
        obs = ae.reset(mods['trajectory_spec']('public', 'local', seed))
        # stop_at_44=True stops immediately upon entering Sokoban 4:4, so finish_sokoban
        # can never become True -> oracle=None skips per-episode dylib hashing & ctypes calls.
        ad = fsr.DirectNLEAdapter(
            ae._env, obs, None,
            seed=seed, max_steps=max_steps, wall_budget=wall_budget,
            early_stop_soko_drop=True, stop_at_44=True,
        )
        ag = Agent(ad, panic_on_errors=True)
        ad.agent_ref = ag

        # In eval mode (record_encounters=False), skip storing 25x21x21 grids/vecs/masks!
        # In train mode, store grids directly as float16 (2x less worker RAM, zero cast copy).
        rec = CombatTrajectoryRecorder(store_obs=record_encounters, grid_dtype=np.float16)
        step_marks: List[int] = []
        enc_seq_marks: List[int] = []
        pol = load_cached_presoko_combat_policy(weights_path)
        ctrl = PreSokoCombatRLController(
            ag,
            policy=pol,
            deterministic=deterministic,
            temperature=temperature,
            mix_eps=mix_eps,
            tactical_only=True,
            seed=rng_seed,
            recorder=rec,
            force_active=False,
        )
        if record_encounters:
            orig_rec = rec.record

            def _rec_with_step(grid, vec, mask, action, logp, value, turn):
                orig_rec(grid, vec, mask, action, logp, value, turn)
                step_marks.append(int(ad.steps))
                enc_seq_marks.append(int(ctrl._encounter_seq))

            rec.record = _rec_with_step  # type: ignore[method-assign]
        ag._presoko_combat_rl_ctrl = ctrl

        def _on_alarm(_s, _f):
            ad.wall_stopped = True
            ad.truncated = True
            raise AgentFinished()

        prev_sig = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(int(wall_budget) + 25)
        try:
            ag.main()
        except AgentFinished:
            pass
        except Exception:
            err_str = traceback.format_exc(limit=5)
            env_dirty = True
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, prev_sig)

        if ad.wall_stopped or ad.truncated:
            env_dirty = True

        entered_soko = bool(ad.entered_soko or ad.stopped_at_44)
        pf = bool(getattr(ag, 'prayer_failed', False))
        acts_all = np.asarray(rec.actions, dtype=np.int32)
        n_rl = int(len(acts_all))
        ov_mask = (acts_all != ACT_YIELD) if n_rl > 0 else np.zeros((0,), dtype=bool)
        n_ov = int(np.sum(ov_mask))
        wands_n = int(
            np.sum((acts_all >= ACT_ZAP_BASE) & (acts_all < ACT_ZAP_BASE + 8))
            + np.sum(np.isin(acts_all, [ACT_ZAP_CONTROL, ACT_ZAP_TELEPORT, ACT_ZAP_DIG_ESC]))
        ) if n_rl > 0 else 0
        elb_n = int(np.sum(acts_all == ACT_ELBERETH)) if n_rl > 0 else 0
        stair_n = int(np.sum(acts_all == ACT_STAIRS)) if n_rl > 0 else 0
        heal_n = int(np.sum(acts_all == ACT_QUAFF_HEAL)) if n_rl > 0 else 0
        pray_n = int(np.sum(acts_all == ACT_PRAY)) if n_rl > 0 else 0

        # Segment combat trace into exact GRU encounters (split on turn gap > 4 or max len 48)
        encounters: List[Dict[str, Any]] = []
        if record_encounters and n_rl > 0:
            # Optional exact pre-filter matching e2e_ppo_update: avoids pickling unused encounters!
            has_pkg_hint = ('pkg_entered_soko' in task) and ('pkg_prayer_failed' in task)
            skip_all_enc = False
            only_last_enc = False
            if has_pkg_hint:
                pkg_s = bool(task['pkg_entered_soko'])
                pkg_pf = bool(task['pkg_prayer_failed'])
                if pkg_s and entered_soko and (pf == pkg_pf):
                    skip_all_enc = True
                elif (not pkg_s) and (not entered_soko):
                    only_last_enc = True

            if not skip_all_enc:
                turns = rec.turns
                steps_arr = np.asarray(step_marks, dtype=np.int32)
                splits = [0]
                seg_len = 1
                for i in range(1, n_rl):
                    if (int(turns[i]) - int(turns[i - 1]) > 4) or seg_len >= 48:
                        splits.append(i)
                        seg_len = 1
                    else:
                        seg_len += 1
                splits.append(n_rl)
                final_enc_seq = int(ctrl._encounter_seq)
                n_segs = len(splits) - 1
                for si in range(n_segs):
                    a0, a1 = splits[si], splits[si + 1]
                    seg_enc_seq = enc_seq_marks[a1 - 1]
                    is_last = (si == n_segs - 1) and (seg_enc_seq >= final_enc_seq)
                    if only_last_enc and not is_last:
                        continue
                    sub_acts = acts_all[a0:a1]
                    has_ov = bool(np.any(sub_acts != ACT_YIELD))
                    is_tail = (seg_enc_seq >= final_enc_seq - 1)
                    # Keep encounters with overrides or final 2 encounters (for lethal DEFER credit)
                    if not (has_ov or is_tail):
                        continue
                    # Stack ONLY kept encounter slices (avoids stacking all discarded turns!)
                    encounters.append({
                        'grids': np.stack(rec.grids[a0:a1], axis=0),
                        'vecs': np.stack(rec.vecs[a0:a1], axis=0),
                        'masks': np.stack(rec.masks[a0:a1], axis=0),
                        'actions': sub_acts.astype(np.int32),
                        'logps': np.asarray(rec.logps[a0:a1], dtype=np.float32),
                        'step_start': int(steps_arr[a0]),
                        'step_end': int(steps_arr[a1 - 1]),
                        'is_tail': is_tail,
                        'is_last': is_last,
                    })

        return {
            'seed': seed,
            'entered_soko': entered_soko,
            'prayer_failed': pf,
            'steps': int(ad.steps),
            'n_rl': n_rl,
            'n_ov': n_ov,
            'wands_n': wands_n,
            'elb_n': elb_n,
            'stair_n': stair_n,
            'heal_n': heal_n,
            'pray_n': pray_n,
            'encounters': encounters,
            'error': err_str,
            'wall_s': round(time.monotonic() - t0, 1),
        }
    except Exception:
        env_dirty = True
        raise
    finally:
        if env_dirty:
            _close_worker_env()
