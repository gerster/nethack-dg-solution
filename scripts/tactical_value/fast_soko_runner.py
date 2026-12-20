#!/usr/bin/env python3
"""High-throughput direct in-process NLE Sokoban runner & action-tape checkpoint harness.

Eliminates:
  1. Arena subprocess Pipe pickle (~18 KB/step)
  2. ArenaEnvAdapter worker-thread queue.Queue / threading.wait handoffs (~15% CPU)
  3. Per-turn bot_*.log & forensics diary disk spam
  4. Gehennom tail stragglers after SOKO DROP (--early-stop-soko-drop, 30-50% wall-time win)

Also supports:
  - Recording compact action-tape checkpoints at Sokoban 4:4 and 4:1 entry (--record-checkpoints-dir)
  - Replaying checkpoints at ~88,000 steps/s (~0.25s fast-forward) straight into Sokoban 4:4 or 4:1
    for 5x-15x faster Sokoban iteration and dense 4:1 tactical training data (--replay-checkpoints-dir)
  - Authoritative engine-verified PrizeOracle (u.uachieve.finish_sokoban) strictly outside the agent
  - Standard arena.json + prize-game-*.json + optional tactical_logs/ output compatible with build_dataset.py

NOTE: Keep ./run_batch.sh as the official provenance-checked harness for blind lockbox & final gates!
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

for _blas_var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_blas_var, '1')
os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
os.environ.setdefault('GOMP_SPINCOUNT', '0')
os.environ.setdefault('KMP_BLOCKTIME', '0')

import numpy as np

_RUNNER_DIR = str(Path(__file__).resolve().parent)
if _RUNNER_DIR not in sys.path:
    sys.path.insert(0, _RUNNER_DIR)
from entry_quality import extract_entry_snapshot, format_guardrail_bar, summarize_entry_44

REPO_ROOT = Path(__file__).resolve().parents[2]
NETHACK_ROOT = Path(os.environ.get('NETHACK_ROOT', str(REPO_ROOT.parent)))

DEFAULT_GAME_ENV = {
    'PYTHONHASHSEED': '0',
    'JF_FEYE_UNSTICK': '1',
    'JF_FEYE_RANGED': '1',
    'JF_SOKO_STALL_RETRY': '2',
    'JF_SOKO_STALL_DIG': '1',
    'JF_EAT_FIX': '1',
    'JF_FEYE_SAFE': '1',
    'JF_LOG_EVENTS': '1',
    'JF_NUTRITION': '1',
    'JF_SOKO_ENDGAME': '1',
    'JF_SOKO_REP_ESCAPE': '1',
    'JF_BOT_SEED': '0',
    'JF_ENGRAVE_FIX': '1',
    'JF_WAND_SMART': '1',
    'JF_WAND_BOUNCE': '1',
    'JF_ELBERETH_BURN': '1',
    'JF_ARRANGE_FIX': '1',
    'JF_SOKO_JUNK': '1',
    'JF_SOKO_DIGBREAK': '1',
    'JF_SOKO_DIGBREAK_NUT': '300',
    'JF_EAT_WHEN_HUNGRY': '1',
    'JF_NO_DIG': '1',
    'JF_SOKO_ROUTE': '1',
    'JF_SOKO_FIRST': '1',
    'JF_SOKO_FIND': '1',
    'JF_SOKO_NAV': '1',
    'JF_SOKO_MIN_XL': '8',
    'JF_SOKO_MB': '1',
    'JF_SOKO_RETURN': '1',
    'JF_SOKO_OVERSHOOT': '1',
    'JF_SOKO_BOTHACK': '1',
    'JF_SOKO_GUARD': '1',
    'JF_SOKO_NOPET': '1',
    'JF_SOKO_THROW': '1',
    'JF_SOKO_KILL2': '1',
    'JF_TRIP_ESCAPE': '1',
    'JF_WAND_DANGER': '1',
    'JF_DITCH_PET': '1',
    'JF_SOKO_WAIT': '1',
    'JF_SOKO_SEARCH_TURNS': '10000',
    'JF_FAST_TRAIN': '1',
    'JF_SKILL_PRIO': '1',
    'JF_ARMOR_RISK': '1',
}

DEFAULT_CFG = {
    'HAIKU_HIGH_VALUE_ONLY': True,
    'HAIKU_ACTION_MENU': True,
    'HAIKU_SELECTIVE': True,
    'SPORE_SAFE': True,
    'FEYE_FIX': True,
    'LR_ELBERETH': True,
    'ENGULF_WIELD': True,
    'DEMON_NO_REDIP': True,
    'WELD_PRAY': True,
    'BUY_FOOD_UNTIL': 100000,
    'EAT_NEARBY_CORPSES': True,
    'LICHEN_RESERVE': 2,
    'THREAT_PRAYER_GAP': 1100,
    'DIVE_FAINT_PRAYER_GAP': 900,
    'DIVE_WEAK_PRAYER_GAP': 1000,
    'DIVE_GAP_MIN_DEPTH': 1,
    'TOUR_FAINT_PRAYER_GAP': 900,
    'TOUR_WEAK_PRAYER_GAP': 1000,
    'GEMINI_ITEM_ID': False,
    'ITEM_ID_OBSERVE': False,
    'GEMINI_NEON_ZOO_COMMANDER': False,
    'NEON_ZOO_COMMANDER': False,
    'GEMINI_ZOO_COMMANDER': False,
    'GEMINI_STUCK_SOLVER': False,
    'GEMINI_RARE_EXPERT': False,
    'NEON_FALLBACK_MONITOR_V1': False,
}


class DirectNLEAdapter:
    """Zero-IPC single-thread adapter connecting AutoAscend Agent directly to NLE."""

    _noop_debug = True

    def __init__(
        self,
        nle_env,
        initial_obs: Dict[str, Any],
        oracle,
        *,
        seed: int,
        max_steps: int = 50000,
        wall_budget: float = 600.0,
        early_stop_soko_drop: bool = False,
        stop_at_44: bool = False,
        record_ckpt_dir: Optional[Path] = None,
        pre_actions: Optional[List[int]] = None,
    ) -> None:
        import nle.nethack as nh
        self._env = nle_env
        self._oracle = oracle
        self._seed = int(seed)
        self._max_steps = int(max_steps)
        self._wall_budget = float(wall_budget)
        self._early_stop_soko_drop = bool(early_stop_soko_drop)
        self._stop_at_44 = bool(stop_at_44)
        self._record_ckpt_dir = record_ckpt_dir
        self._action_to_idx = {int(a): i for i, a in enumerate(nh.ACTIONS)}

        self._t0 = time.monotonic()
        self.steps = 0
        self.last_obs = initial_obs
        self.last_alive_bl = initial_obs['blstats'].copy() if initial_obs.get('blstats') is not None else None
        self.d123_turns = 0
        self._prev_turn = int(initial_obs['blstats'][20]) if initial_obs.get('blstats') is not None else 0
        self._prev_dnum = int(initial_obs['blstats'][23]) if initial_obs.get('blstats') is not None else 0
        self._prev_dlev = int(initial_obs['blstats'][24]) if initial_obs.get('blstats') is not None else 1
        self.last_info: Dict[str, Any] = {}
        self.terminated = False
        self.truncated = False
        self.finish_sokoban = bool(oracle.flag()) if oracle is not None else False
        self.early_stopped_drop = False
        self.stopped_at_44 = False
        self.wall_stopped = False
        self.entered_soko = False
        self.reached_41 = False
        self.soko_entry_44: Optional[Dict[str, Any]] = None
        self.max_depth = int(initial_obs['blstats'][12])
        self.agent_ref = None
        self.native_interface_enabled = False

        self._tape: Optional[bytearray] = bytearray(pre_actions or ()) if record_ckpt_dir is not None else None
        self._saved_44 = False
        self._saved_41 = False
        self._arrived_41_turn: Optional[int] = None

        from autoascend.agent import AgentFinished
        from autoascend.global_logic import Milestone
        from autoascend import jf_config as _jfc
        self._AgentFinished = AgentFinished
        self._soko_ms_int = int(Milestone.SOLVE_SOKOBAN)
        self._depth_stop = 17 if _jfc.P30_SHOP_RING_AND_DEPTH17_V1 else 14

        # Fast NLE step binding: skips per-step 14-array last_observation.copy() and unused _reward_fn/_get_information
        self._fast_nle = (
            hasattr(nle_env, 'nethack')
            and hasattr(nle_env, 'actions')
            and hasattr(nle_env, '_program_state_index')
            and hasattr(nle_env, '_perform_known_steps')
            and hasattr(nle_env, '_get_observation')
            and hasattr(nle_env, '_get_end_status')
            and hasattr(nle_env, '_get_information')
        )
        if self._fast_nle:
            self._nle_nethack_step = nle_env.nethack.step
            self._nle_actions = nle_env.actions
            self._nle_ps_idx = nle_env._program_state_index
            self._nle_allow_all = nle_env._allow_all_modes
            self._nle_orig_pairs = tuple(zip(nle_env._original_observation_keys, nle_env._original_indices))
            self._nle_max_ep_steps = nle_env._max_episode_steps
            self._nle_is_base_end = (
                getattr(type(nle_env)._is_episode_end, '__qualname__', '') == 'NLE._is_episode_end'
            )

    def _maybe_record_ckpt(self, obs: Dict[str, Any]) -> None:
        bl = obs['blstats']
        dnum, dlev = int(bl[23]), int(bl[24])
        if dnum == 4:
            self.entered_soko = True
            if dlev == 1:
                self.reached_41 = True
        if self._record_ckpt_dir is None or self._tape is None:
            return
        if dnum == 4 and dlev == 4 and not self._saved_44:
            self._saved_44 = True
            self._save_ckpt('4_4', obs)
        elif dnum == 4 and dlev == 1 and not self._saved_41:
            t_now = int(bl[20])
            if self._arrived_41_turn is None:
                self._arrived_41_turn = t_now
            # Save right after arrival settles (first turn advance on 4:1, outside atom_operation)
            # so Turn-0 post-climb search_neighbors_for_traps doesn't skew replay RNG.
            ag = self.agent_ref
            in_atom = bool(getattr(ag, 'in_atom_operation', False)) if ag is not None else False
            if t_now > self._arrived_41_turn and not in_atom:
                self._saved_41 = True
                self._save_ckpt('4_1', obs)

    def _save_ckpt(self, stage: str, obs: Dict[str, Any]) -> None:
        assert self._record_ckpt_dir is not None and self._tape is not None
        self._record_ckpt_dir.mkdir(parents=True, exist_ok=True)
        bl = obs['blstats']
        out = self._record_ckpt_dir / f'ckpt_{stage}_s{self._seed}.npz'
        meta_json = ''
        if self.agent_ref is not None:
            from autoascend.soko_rl.controller import extract_agent_meta
            meta_json = json.dumps(extract_agent_meta(self.agent_ref))
        np.savez_compressed(
            out,
            seed=np.int64(self._seed),
            stage=np.array(stage),
            actions=np.frombuffer(bytes(self._tape), dtype=np.uint8),
            turn=np.int32(bl[20]),
            xl=np.int32(bl[18]),
            hp=np.int32(bl[10]),
            max_hp=np.int32(bl[11]),
            ac=np.int32(bl[17]),
            dnum=np.int32(bl[23]),
            dlev=np.int32(bl[24]),
            agent_meta_json=np.array(meta_json),
        )

    def step(self, action: Any):
        AgentFinished = self._AgentFinished

        if self.terminated or self.truncated or self.finish_sokoban or self.early_stopped_drop or self.stopped_at_44:
            raise AgentFinished()
        idx = self._action_to_idx[int(action)]
        if self._fast_nle:
            env = self._env
            observation, done = self._nle_nethack_step(self._nle_actions[idx])
            truncated = env._steps >= self._nle_max_ep_steps
            if observation[self._nle_ps_idx][0] == 1 or not self._nle_allow_all:
                observation, done = env._perform_known_steps(observation, done, exceptions=True)
            env._steps += 1
            env.last_observation = observation
            if self._nle_is_base_end and not done and not truncated:
                terminated = False
                info = {}
            else:
                end_status = env._get_end_status(observation, done)
                if end_status and not done:
                    env._quit_game(observation, done)
                    done = True
                terminated = bool(done)
                info = env._get_information(end_status)
            obs = {k: observation[i] for k, i in self._nle_orig_pairs}
            reward = 0.0
        else:
            obs, reward, terminated, truncated, info = self._env.step(idx)
        self.steps += 1
        self.last_obs = obs
        self.last_info = info
        if self._tape is not None:
            self._tape.append(idx)

        bl = obs['blstats']
        if bl is not None and int(bl[11]) > 0:
            self.last_alive_bl = bl.copy()
            cur_t = int(bl[20])
            cur_dnum = int(bl[23])
            cur_dlev = int(bl[24])
            if cur_t > self._prev_turn:
                if self._prev_dnum == 0 and self._prev_dlev in (1, 2, 3):
                    self.d123_turns += (cur_t - self._prev_turn)
                self._prev_turn = cur_t
            self._prev_dnum = cur_dnum
            self._prev_dlev = cur_dlev
        depth = int(bl[12])
        if depth > self.max_depth:
            self.max_depth = depth
        if self._record_ckpt_dir is not None and self._tape is not None:
            self._maybe_record_ckpt(obs)
        elif int(bl[23]) == 4:
            self.entered_soko = True
            if int(bl[24]) == 1:
                self.reached_41 = True

        if self.entered_soko and self.soko_entry_44 is None and bl is not None and int(bl[11]) > 0:
            self.soko_entry_44 = extract_entry_snapshot(
                self.agent_ref, bl, d123_turns=self.d123_turns
            )

        if self._stop_at_44 and self.entered_soko:
            self.stopped_at_44 = True
            raise AgentFinished()

        if self._oracle is not None and self._oracle.flag():
            self.finish_sokoban = True
            raise AgentFinished()

        if terminated or truncated:
            self.terminated = bool(terminated)
            self.truncated = bool(truncated)
            raise AgentFinished()

        if self.steps >= self._max_steps:
            self.truncated = True
            raise AgentFinished()

        if (self.steps & 63) == 0:
            if time.monotonic() - self._t0 >= self._wall_budget:
                self.wall_stopped = True
                self.truncated = True
                raise AgentFinished()
            if self._early_stop_soko_drop and not self.finish_sokoban and int(bl[23]) != 4:
                ag = self.agent_ref
                gl = getattr(ag, 'global_logic', None) if ag is not None else None
                ms = getattr(gl, 'milestone', None)
                if (ms is not None and int(ms) > self._soko_ms_int) or depth >= self._depth_stop:
                    self.early_stopped_drop = True
                    raise AgentFinished()

        return obs, float(reward), False, {}

    def debug_tiles(self, *args, **kwargs):
        return contextlib.nullcontext()

    def debug_log(self, *args, **kwargs):
        return contextlib.nullcontext()


def _run_one_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    # Configure env BEFORE importing autoascend so jf_config resolves cleanly.
    for k, v in DEFAULT_GAME_ENV.items():
        os.environ.setdefault(k, v)
    for k, v in (task.get('extra_env') or {}).items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)

    cfg = dict(DEFAULT_CFG)
    cfg.update(task.get('cfg_extra') or {})
    os.environ['JF_CFG'] = json.dumps(cfg)

    sol_root = str(task['solution_dir'])
    if sol_root not in sys.path:
        sys.path.insert(0, sol_root)
    if str(NETHACK_ROOT) not in sys.path:
        sys.path.insert(0, str(NETHACK_ROOT))

    # Keep numba cache shared across workers
    import tempfile
    cache_root = Path(tempfile.gettempdir()) / 'nethack_arena_submission_cache'
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('NUMBA_CACHE_DIR', str(cache_root / 'numba'))

    from nethackers.arena.environment import NLEEnvironment
    from nethackers.arena.seeds import trajectory_spec
    from nethackers.contracts.models import DEFAULT_NO_PROGRESS_TIMEOUT
    from probe_prize.oracle import PrizeOracle
    from autoascend.agent import Agent, AgentFinished

    seed = int(task['seed'])
    ckpt_path = task.get('checkpoint_path')
    max_steps = int(task['max_steps'])
    wall_budget = float(task['wall_budget'])
    early_stop = bool(task['early_stop_soko_drop'])
    stop_at_44 = bool(task.get('stop_at_44', False))
    record_ckpt_dir = Path(task['record_checkpoints_dir']) if task.get('record_checkpoints_dir') else None

    t_start = time.monotonic()
    ff_seconds = 0.0
    ff_steps = 0
    error_str = None
    cause = None
    end_status = ''
    bl_end = None

    pre_actions = None
    resumed = False
    ck_meta_json = None
    ck_acts = None
    if ckpt_path is not None:
        ck = np.load(ckpt_path, allow_pickle=False)
        ck_acts = ck['actions']
        if 'agent_meta_json' in ck.files:
            raw_meta = str(ck['agent_meta_json'].item())
            if raw_meta:
                ck_meta_json = raw_meta

    ff_budget = int(len(ck_acts)) + 2000 if ck_acts is not None else 60000
    arena_env = NLEEnvironment(
        max_steps=max_steps + ff_budget,
        no_progress_timeout=DEFAULT_NO_PROGRESS_TIMEOUT,
        character='val-dwa-law-fem',
    )
    spec = trajectory_spec('public', 'local', seed)
    env = arena_env._env
    # Bypass NetHackChallenge Python _reward_fn (~0.23s/4k steps, ~2x slower than C nethack.step);
    # DirectNLEAdapter ignores reward and uses authoritative PrizeOracle (u.uachieve.finish_sokoban).
    env._reward_fn = lambda *a, **kw: 0.0
    try:
        obs = arena_env.reset(spec)
        try:
            oracle = PrizeOracle(arena_env)
        except Exception:
            import ctypes, _ctypes
            _nh_obj = getattr(arena_env, 'nethack', None) or arena_env._env.nethack
            _path = getattr(_nh_obj, 'dlpath', None) or getattr(_nh_obj, '_dlpath', None)
            _dll = ctypes.CDLL(_path)
            _handle = _dll._handle
            _ctypes.dlclose(_handle)
            _layout = Path(NETHACK_ROOT) / 'probe_prize/build/layout_linux.so'
            oracle = PrizeOracle(
                arena_env,
                layout=str(_layout) if _layout.exists() else None,
                allow_unvalidated=True,
                engine_handle=_handle,
            )

        if ck_acts is not None:
            t_ff = time.monotonic()
            for a in ck_acts:
                obs, _, term, trunc, _ = env.step(int(a))
                if term or trunc:
                    raise RuntimeError(f'Checkpoint replay ended prematurely on seed {seed}')
            ff_seconds = time.monotonic() - t_ff
            ff_steps = int(len(ck_acts))
            resumed = True

        adapter = DirectNLEAdapter(
            env, obs, oracle,
            seed=seed,
            max_steps=max_steps,
            wall_budget=wall_budget,
            early_stop_soko_drop=early_stop,
            stop_at_44=stop_at_44,
            record_ckpt_dir=record_ckpt_dir,
            pre_actions=pre_actions,
        )
        # Check initial observation for Sokoban stage
        adapter._maybe_record_ckpt(obs)
        agent = Agent(adapter, panic_on_errors=True)
        agent.resumed_game = resumed
        adapter.agent_ref = agent
        if ckpt_path is not None:
            from autoascend.soko_rl.controller import hydrate_agent_meta
            hydrate_agent_meta(agent, ck_meta_json)

        bc_dir_str = task.get('log_soko41_bc_dir')
        bc_collector = None
        if bc_dir_str:
            from autoascend.soko_rl.controller import Soko41BCCollector
            bc_collector = Soko41BCCollector()
            agent._soko41_bc_observer = bc_collector
        import signal as _signal

        def _on_wall_alarm(_signum, _frame):
            adapter.wall_stopped = True
            adapter.truncated = True
            raise AgentFinished()

        _prev_alarm = _signal.signal(_signal.SIGALRM, _on_wall_alarm)
        _signal.alarm(max(30, int(wall_budget) + 20))
        try:
            agent.main()
        except AgentFinished:
            pass
        except Exception:
            error_str = traceback.format_exc(limit=8)
        finally:
            _signal.alarm(0)
            _signal.signal(_signal.SIGALRM, _prev_alarm)

        # Ensure tactical logger flushes with this process's PID and exact episode_seq
        tlog = getattr(agent, '_tactical_logger', None)
        ep_seq = int(getattr(tlog, 'seq', 0)) if tlog is not None else 0
        if tlog is not None:
            try:
                tlog.flush(reason='fast_runner_end')
            except Exception:
                pass

        bc_summary = None
        if bc_collector is not None and (adapter.reached_41 or adapter.finish_sokoban):
            try:
                bc_collector.save_episode(Path(bc_dir_str), seed, bool(adapter.finish_sokoban))
                bc_summary = bc_collector.summary()
            except Exception:
                pass

        bl_end = adapter.last_obs['blstats']
        bl_alive = adapter.last_alive_bl
        bl_ref = bl_alive if (bl_end is None or int(bl_end[11]) <= 0) and bl_alive is not None else bl_end
        info = adapter.last_info or {}
        end_status = str(info.get('end_status', ''))
        if adapter.finish_sokoban:
            cause = None
            end_status = '0'
        elif adapter.stopped_at_44:
            cause = 'reached_44'
            end_status = '0'
        elif adapter.early_stopped_drop:
            cause = 'soko_drop_early_stop'
            end_status = '1'
        elif adapter.wall_stopped or adapter.truncated:
            cause = 'truncated'
            end_status = 'timeout'
        else:
            msg = bytes(adapter.last_obs['message']).split(b'\x00', 1)[0].decode('latin-1', errors='ignore')
            # Extract real cause from tty_chars (e.g. "killed by a leocrotta") when message is cleared on death screen
            tty = adapter.last_obs.get('tty_chars')
            tty_cause = ''
            if tty is not None:
                import re as _re
                screen_txt = ' '.join(bytes(r).decode('latin-1', errors='ignore').strip() for r in tty)
                m = _re.search(r'(?:killed by|poisoned by|petrified by|died of|choked on|burned to a crisp by|drowned in|slipped while)[^.,\n]{1,50}', screen_txt, _re.I)
                if m:
                    tty_cause = m.group(0).strip()
            cause = tty_cause or msg or 'died'
            end_status = '1'

        wall = time.monotonic() - t_start
        pid = os.getpid()
        diag = {}
        try:
            _end_snap = extract_entry_snapshot(agent, bl_ref, d123_turns=adapter.d123_turns)
            _gl = getattr(agent, 'global_logic', None)
            diag = dict(
                end_dnum=int(bl_ref[23]) if bl_ref is not None else -1,
                end_dlvl=int(bl_ref[24]) if bl_ref is not None else -1,
                end_ac=int(bl_ref[16]) if bl_ref is not None else 99,
                end_hp=int(bl_end[10]) if bl_end is not None else 0,
                end_hpmax=int(bl_ref[11]) if bl_ref is not None else 0,
                end_hunger=int(bl_ref[21]) if bl_ref is not None else 0,
                end_cap=int(bl_ref[22]) if bl_ref is not None else 0,
                end_str=int(_end_snap['str']),
                end_str_pct=int(_end_snap['str_pct']),
                death_dnum=int(bl_ref[23]) if bl_ref is not None else -1,
                death_dlvl=int(bl_ref[24]) if bl_ref is not None else -1,
                death_ac=int(bl_ref[16]) if bl_ref is not None else 99,
                death_hp=int(bl_ref[10]) if bl_ref is not None else 0,
                death_hpmax=int(bl_ref[11]) if bl_ref is not None else 0,
                death_hunger=int(bl_ref[21]) if bl_ref is not None else 0,
                death_xl=int(bl_ref[18]) if bl_ref is not None else 1,
                death_cap=int(bl_ref[22]) if bl_ref is not None else 0,
                prayer_count=int(_end_snap['prayer_count']),
                d123_turns=int(adapter.d123_turns),
                prayer_failed=bool(_end_snap['prayer_failed']),
                prayer_gap=int(_end_snap['prayer_gap']),
                est_nutrition=_end_snap['est_nutrition'],
                carried_food_nut=int(_end_snap['carried_food_nut']),
                food_runway_nut=float(_end_snap['food_runway_nut']),
                carried_tins=int(_end_snap['carried_tins']),
                has_excal=bool(_end_snap['has_excal']),
                has_mithril=bool(_end_snap['has_mithril']),
                has_pick=bool(_end_snap['has_pick']),
                has_unihorn=bool(_end_snap['has_unihorn']),
                has_elb_burner=bool(_end_snap['has_elb_burner']),
                weapon_eroded=int(_end_snap['weapon_eroded']),
                wielded_enchant=_end_snap['wielded_enchant'],
                has_poison_res=bool(_end_snap['has_poison_res']),
                presoko_option=getattr(agent, '_presoko_last_option', None),
                presoko_layer=getattr(agent, '_presoko_last_layer', None),
                heal_pots=int(_end_snap['heal_pots']),
                atk_wands=int(_end_snap['atk_wands']),
                soko_drop_reason=getattr(_gl, '_last_soko_drop_reason', None) if _gl is not None else None,
                soko_bh_done=bool(getattr(_gl, '_soko_bh_done', False)) if _gl is not None else False,
                soko_budget_hit=bool(getattr(_gl, '_soko_budget_hit', False)) if _gl is not None else False,
                soko_tour_stall=getattr(_gl, '_last_tour_stall_ms', None) if _gl is not None else None,
                prize_walked_n=len(getattr(_gl, '_bh_prize_walked', ())) if _gl is not None else 0,
                prayer_fail_info=getattr(agent, '_prayer_fail_info', None),
                soko_entry_44=adapter.soko_entry_44,
                eswr_p=float(adapter.soko_entry_44['p_win_44']) if isinstance(adapter.soko_entry_44, dict) else 0.0,
            )
        except Exception:
            pass
        result = dict(
            seed=seed,
            bot_pid=pid,
            episode_seq=ep_seq,
            status='valid' if error_str is None else 'error',
            finish_sokoban=bool(adapter.finish_sokoban),
            entered_soko=bool(adapter.entered_soko or adapter.finish_sokoban),
            reached_41=bool(adapter.reached_41 or adapter.finish_sokoban),
            early_stopped_drop=bool(adapter.early_stopped_drop),
            truncated=bool(adapter.truncated),
            steps=int(adapter.steps),
            ff_steps=ff_steps,
            turns=int(bl_ref[20]) if bl_ref is not None else 0,
            max_depth=int(adapter.max_depth),
            xl=int(bl_ref[18]) if bl_ref is not None else 1,
            wall_seconds=round(wall, 3),
            ff_seconds=round(ff_seconds, 3),
            cause_of_death=cause,
            end_status=end_status,
            error=error_str,
            bc_summary=bc_summary,
            **diag,
        )
    finally:
        arena_env.close()

    # Write per-game prize-game-<seed>.json if out_dir requested
    out_dir = Path(task['out_dir'])
    (out_dir / f'prize-game-{seed}.json').write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description='Fast direct in-process NLE Sokoban runner & checkpoint harness.')
    ap.add_argument('--tag', required=True, help='Output folder name under bench/')
    ap.add_argument('--solution', default=str(REPO_ROOT), help='Path to dg_dev or dg_solution')
    ap.add_argument('--first-seed', type=int, default=975100001)
    ap.add_argument('--count', type=int, default=24)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--parallel', type=int, default=12)
    ap.add_argument('--max-steps', type=int, default=50000)
    ap.add_argument('--wall-budget', type=float, default=600.0)
    ap.add_argument('--early-stop-soko-drop', action='store_true',
                    help='Stop episode immediately after SOKO DROP or depth>=14 without prize')
    ap.add_argument('--stop-at-44', action='store_true',
                    help='Stop episode immediately upon entering Sokoban 4:4 (fast Pre-Sokoban arrival/gear screening)')
    ap.add_argument('--min-wins', type=int, default=-1, help='Early-stop if max possible wins drops below this')
    ap.add_argument('--max-presoko', type=int, default=-1, help='Early-stop if pre-Soko deaths reach this')
    ap.add_argument('--cfg-extra', default='{}', help='JSON overrides for jf_config')
    ap.add_argument('--tactical-log-dir', default='', help='Optional directory for tactical_pid*.npz logs')
    ap.add_argument('--tactical-log-v2', action='store_true', help='Log Package 31 v2 120-dim entity + geometry features')
    ap.add_argument('--tactical-explore-p', type=float, default=0.0)
    ap.add_argument('--macro-explore-p', type=float, default=0.0)
    ap.add_argument('--record-checkpoints-dir', default='', help='Save 4:4 and 4:1 action-tape checkpoints here')
    ap.add_argument('--replay-checkpoints-dir', default='', help='Replay saved action-tape checkpoints from here')
    ap.add_argument('--log-soko41-bc-dir', default='', help='Optional directory to save Sokoban 4:1 BC trajectories (bc_s*.npz)')
    ap.add_argument('--checkpoint-stage', choices=('4_4', '4_1'), default='4_4')
    ap.add_argument('--order-from-arena', default='', help='Optional arena.json to schedule slowest seeds first (LPT)')
    ap.add_argument('--seeds-file', default='', help='Optional JSON or newline file of explicit integer seeds')
    args = ap.parse_args()

    out_dir = NETHACK_ROOT / 'bench' / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_extra = json.loads(args.cfg_extra)

    extra_env: Dict[str, Optional[str]] = {}
    if args.tactical_log_dir:
        extra_env['JF_TACTICAL_LOG_DIR'] = args.tactical_log_dir
        extra_env['JF_TACTICAL_LOG_V2'] = '1' if args.tactical_log_v2 else None
    else:
        extra_env['JF_TACTICAL_LOG_DIR'] = None
        extra_env['JF_TACTICAL_LOG_V2'] = None
    extra_env['JF_TACTICAL_EXPLORE_P'] = str(args.tactical_explore_p) if args.tactical_explore_p > 0 else None
    extra_env['JF_MACRO_EXPLORE_P'] = str(args.macro_explore_p) if args.macro_explore_p > 0 else None

    tasks: List[Dict[str, Any]] = []
    if args.replay_checkpoints_dir:
        ck_files = sorted(Path(args.replay_checkpoints_dir).glob(f'ckpt_{args.checkpoint_stage}_s*.npz'))
        if args.count > 0:
            ck_files = ck_files[:args.count]
        for cf in ck_files:
            seed = int(cf.stem.split('_s')[-1])
            tasks.append(dict(
                seed=seed,
                checkpoint_path=str(cf),
                solution_dir=args.solution,
                out_dir=str(out_dir),
                max_steps=args.max_steps,
                wall_budget=args.wall_budget,
                early_stop_soko_drop=args.early_stop_soko_drop,
                stop_at_44=args.stop_at_44,
                cfg_extra=cfg_extra,
                extra_env=extra_env,
                record_checkpoints_dir=args.record_checkpoints_dir or None,
                log_soko41_bc_dir=args.log_soko41_bc_dir or None,
            ))
    else:
        if args.seeds_file:
            raw_s = Path(args.seeds_file).read_text().strip()
            seed_list = [int(x) for x in json.loads(raw_s)] if raw_s.startswith('[') else [
                int(line.strip()) for line in raw_s.splitlines() if line.strip()
            ]
        else:
            seed_list = [args.first_seed + i_s * max(1, args.stride) for i_s in range(args.count)]
        for seed in seed_list:
            tasks.append(dict(
                seed=seed,
                checkpoint_path=None,
                solution_dir=args.solution,
                out_dir=str(out_dir),
                max_steps=args.max_steps,
                wall_budget=args.wall_budget,
                early_stop_soko_drop=args.early_stop_soko_drop,
                stop_at_44=args.stop_at_44,
                cfg_extra=cfg_extra,
                extra_env=extra_env,
                record_checkpoints_dir=args.record_checkpoints_dir or None,
                log_soko41_bc_dir=args.log_soko41_bc_dir or None,
            ))

    if args.order_from_arena and Path(args.order_from_arena).exists():
        try:
            _ref = json.loads(Path(args.order_from_arena).read_text())
            _wall = {int(r['trajectory_id']): float(r.get('wall_seconds', 0.0)) for r in _ref}
            tasks.sort(key=lambda t: _wall.get(int(t['seed']), 0.0), reverse=True)
        except Exception:
            pass

    t0 = time.monotonic()
    results: List[Dict[str, Any]] = []
    wins_live = enter_live = r41_live = pre_dead_live = errs_live = 0
    pruned = False
    prune_reason = None
    report_every = max(1, min(25, len(tasks) // 4))
    # Fresh process per episode guarantees 100% determinism and zero cross-episode global-state leakage
    # (and with C++ _fastgrid eliminating Numba JIT startup, cold process overhead is <0.4s).
    pool = ProcessPoolExecutor(max_workers=max(1, args.parallel), max_tasks_per_child=1)
    try:
        futs = {pool.submit(_run_one_worker, t): t['seed'] for t in tasks}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                r = fut.result()
            except Exception as exc:
                r = dict(
                    seed=s, bot_pid=0, episode_seq=0, status='error',
                    finish_sokoban=False, entered_soko=False, reached_41=False,
                    early_stopped_drop=False, truncated=True, steps=0, ff_steps=0,
                    turns=0, max_depth=0, xl=1, wall_seconds=0.0, ff_seconds=0.0,
                    cause_of_death='error', end_status='error', error=str(exc),
                )
            results.append(r)
            if r.get('finish_sokoban'):
                wins_live += 1
            if r.get('entered_soko'):
                enter_live += 1
            else:
                pre_dead_live += 1
            if r.get('reached_41'):
                r41_live += 1
            if r.get('error') is not None:
                errs_live += 1
            done = len(results)
            if done % report_every == 0 or done == len(tasks):
                print(
                    f'  [{done}/{len(tasks)}] wins={wins_live} ({100.0*wins_live/done:.1f}%) '
                    f'soko={enter_live} 4:1={r41_live} pre_dead={pre_dead_live} err={errs_live} '
                    f'elapsed={time.monotonic()-t0:.1f}s',
                    flush=True,
                )
            rem = len(tasks) - done
            if args.max_presoko > 0 and pre_dead_live >= args.max_presoko:
                pruned = True
                prune_reason = f'pre_dead={pre_dead_live} >= {args.max_presoko} (done={done})'
                print(f'  [EARLY STOP] {prune_reason}', flush=True)
                for f_ in futs:
                    f_.cancel()
                break
            if args.min_wins >= 0 and wins_live + rem < args.min_wins:
                pruned = True
                prune_reason = f'max_possible_wins={wins_live + rem} < {args.min_wins} (done={done})'
                print(f'  [EARLY STOP] {prune_reason}', flush=True)
                for f_ in futs:
                    f_.cancel()
                break
    finally:
        pool.shutdown(wait=not pruned, cancel_futures=True)

    results.sort(key=lambda r: r['seed'])
    wall_total = time.monotonic() - t0
    arena_rows = [
        dict(
            trajectory_id=r['seed'],
            status='completed' if r['status'] == 'valid' else 'error',
            steps=r['steps'],
            turns=r['turns'],
            max_depth=r['max_depth'],
            end_status=r['end_status'],
            cause_of_death=r['cause_of_death'],
            error=r['error'],
            wall_seconds=r['wall_seconds'],
        )
        for r in results
    ]
    (out_dir / 'arena.json').write_text(json.dumps(arena_rows, indent=2))

    n = len(results)
    wins = sum(1 for r in results if r['finish_sokoban'])
    enter = sum(1 for r in results if r['entered_soko'])
    r41 = sum(1 for r in results if r['reached_41'])
    drops = sum(1 for r in results if r['early_stopped_drop'])
    errs = sum(1 for r in results if r['error'] is not None)
    tot_steps = sum(r['steps'] for r in results)
    tot_wall = sum(r['wall_seconds'] for r in results)
    mean_ff = float(np.mean([r['ff_seconds'] for r in results])) if results else 0.0
    pre_deaths = [r for r in results if not r['entered_soko'] and not r['finish_sokoban'] and not r['truncated']]
    summary = dict(
        tag=args.tag,
        n=n,
        wins=wins,
        win_rate=round(100.0 * wins / max(1, n), 1),
        entered_soko=enter,
        entered_soko_pct=round(100.0 * enter / max(1, n), 1),
        reached_41=r41,
        conv_41=round(100.0 * wins / max(1, r41), 1),
        early_stopped_drops=drops,
        errors=errs,
        pre_dead=len(pre_deaths),
        pre_dead_starve=sum(1 for r in pre_deaths if int(r.get('death_hunger', 0)) >= 4),
        pre_dead_naked=sum(1 for r in pre_deaths if int(r.get('death_ac', 0)) >= 9),
        pre_dead_pf=sum(1 for r in pre_deaths if r.get('prayer_failed')),
        median_d123_turns=int(np.median([int(r.get('d123_turns', 0)) for r in results])) if results else 0,
        mean_prayers=round(float(np.mean([int(r.get('prayer_count', 0)) for r in results])), 2) if results else 0.0,
        wall_total_s=round(wall_total, 1),
        eps_per_hour=round(3600.0 * n / max(1.0, wall_total), 1),
        mean_steps_per_sec=round(tot_steps / max(0.1, tot_wall), 1),
        mean_ff_s=round(mean_ff, 3),
    )
    if enter > 0:
        summary.update(summarize_entry_44(results))
    if args.log_soko41_bc_dir:
        from collections import Counter as _Counter
        bc_rows = [r['bc_summary'] for r in results if r.get('bc_summary')]
        bc_tot = sum(int(b.get('total_decisions', 0)) for b in bc_rows)
        bc_leg = sum(int(b.get('mapped_legal', 0)) for b in bc_rows)
        bc_msk = sum(int(b.get('mapped_masked', 0)) for b in bc_rows)
        bc_unm = sum(int(b.get('unmapped', 0)) for b in bc_rows)
        unm_c = _Counter()
        msk_c = _Counter()
        for b in bc_rows:
            for k, v in (b.get('unmapped_by_tag') or {}).items():
                unm_c[k] += int(v)
            for k, v in (b.get('masked_by_action') or {}).items():
                msk_c[k] += int(v)
        summary['soko41_bc'] = dict(
            episodes_with_41=len(bc_rows),
            total_decisions=bc_tot,
            mapped_legal=bc_leg,
            mapped_masked=bc_msk,
            unmapped=bc_unm,
            mapping_coverage_pct=round(100.0 * (bc_leg + bc_msk) / max(1, bc_tot), 2),
            legal_mapping_pct=round(100.0 * bc_leg / max(1, bc_tot), 2),
            top_unmapped=dict(unm_c.most_common(12)),
            top_masked=dict(msk_c.most_common(8)),
        )
    (out_dir / 'fast_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if enter > 0:
        print(format_guardrail_bar(summary), flush=True)


if __name__ == '__main__':
    if os.environ.get('PYTHONHASHSEED') != '0':
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, 'PYTHONHASHSEED': '0'})
    main()
