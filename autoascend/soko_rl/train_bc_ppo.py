#!/usr/bin/env python3
"""Sokoban 4:1 Combat RL Trainer: Behavioral Cloning -> Critic Warmup -> KL-Anchored Online PPO.

Modes:
  --mode train-bc  : Train recurrent Actor-Critic via BC on Pkg34 4:1 trajectories + Gate 1 val_4_1 eval
  --mode eval      : Evaluate pure-NumPy .npz weights (or Pkg34 baseline) on val_4_1 checkpoints
  --mode train-ppo : Critic Warmup -> KL-Anchored Online PPO using PyTorch-free push-based rollout workers

Example (Stage 0 local smoke):
  python -m autoascend.soko_rl.train_bc_ppo --mode train-bc --bc-dir ... --val-ckpt-dir ... --out-dir ... --epochs 2
  python -m autoascend.soko_rl.train_bc_ppo --mode train-ppo --init-bc-weights .../bc_best.npz \
      --train-ckpt-dir ... --val-ckpt-dir ... --out-dir ... --total-updates 5 --critic-warmup-updates 2
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# CRITICAL: Configure canonical Pkg34 DEFAULT_GAME_ENV + JF_CFG BEFORE importing any autoascend.*
# module so autoascend.jf_config resolves identically to fast_soko_runner.py (e.g. GEMINI_ITEM_ID=False)!
_SCRIPTS_TV = str(REPO_ROOT / 'scripts' / 'tactical_value')
if _SCRIPTS_TV not in sys.path:
    sys.path.insert(0, _SCRIPTS_TV)
try:
    from fast_soko_runner import DEFAULT_CFG as _FSR_CFG, DEFAULT_GAME_ENV as _FSR_ENV
    for _ek, _ev in _FSR_ENV.items():
        os.environ.setdefault(_ek, _ev)
    os.environ.setdefault('JF_CFG', json.dumps(_FSR_CFG))
except Exception:
    pass

from autoascend.soko_rl.actions import ACTION_NAMES, DIRS_8, DIR_TO_IDX, NUM_ACTIONS
from autoascend.soko_rl.features import GRID_CHANNELS, GRID_SIZE, SCHEMA_SHA256, VEC_DIM
from autoascend.soko_rl.numpy_policy import HIDDEN_DIM
from autoascend.soko_rl.rollout_worker import eval_worker_single, rollout_worker_batch

# CRITICAL: Never import PyTorch in spawned workers (__mp_main__) OR in pure-NumPy subprocess modes
# (--mode eval / --mode collect-rollouts). Keeps rollout & eval processes 100% PyTorch-free!
def _is_pure_numpy_cli_mode() -> bool:
    for i, a in enumerate(sys.argv):
        if a == '--mode' and i + 1 < len(sys.argv) and sys.argv[i + 1] in ('eval', 'collect-rollouts'):
            return True
        if a.startswith('--mode=') and a.split('=', 1)[1] in ('eval', 'collect-rollouts'):
            return True
    return False


if __name__ != '__mp_main__' and not _is_pure_numpy_cli_mode():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from autoascend.soko_rl.model import Soko41ActorCritic


# ==============================================================================
# 0. Exact 8-Fold D4 Dihedral Symmetry Tables for (15x15 grid, 26-action space)
# ==============================================================================

def _build_d4_tables() -> Tuple[np.ndarray, np.ndarray]:
    """Build exact action permutation and inverse tables for all 8 D4 symmetries.

    sym_id in 0..7:
      k_rot90 = sym_id % 4 (CCW 90-deg rotations: (dy, dx) -> (-dx, dy))
      flip_lr = sym_id >= 4 (horizontal flip after rotation: (dy, dx) -> (dy, -dx))
    """
    perm = np.zeros((8, NUM_ACTIONS), dtype=np.int64)
    inv = np.zeros((8, NUM_ACTIONS), dtype=np.int64)
    for sym_id in range(8):
        k = sym_id % 4
        flip = sym_id >= 4
        dir_perm = []
        for dy, dx in DIRS_8:
            ny, nx = dy, dx
            for _ in range(k):
                ny, nx = -nx, ny
            if flip:
                nx = -nx
            dir_perm.append(DIR_TO_IDX[(ny, nx)])
        for a in range(NUM_ACTIONS):
            if 0 <= a < 8:
                na = dir_perm[a]
            elif 8 <= a < 16:
                na = 8 + dir_perm[a - 8]
            else:
                na = a
            perm[sym_id, a] = na
            inv[sym_id, na] = a
    return perm, inv


D4_ACTION_PERM, D4_ACTION_INV = _build_d4_tables()


def apply_d4_transform(
    grids: np.ndarray,
    vecs: np.ndarray,
    masks: np.ndarray,
    actions: np.ndarray,
    sym_id: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply exact D4 symmetry sym_id (0..7) to a batch/chunk of (grids, vecs, masks, actions)."""
    if sym_id == 0:
        return grids, vecs, masks, actions
    k = sym_id % 4
    flip = sym_id >= 4
    g_out = grids
    if k > 0:
        g_out = np.rot90(g_out, k=k, axes=(-2, -1))
    if flip:
        g_out = np.flip(g_out, axis=-1)
    g_out = np.ascontiguousarray(g_out)

    perm = D4_ACTION_PERM[sym_id]
    inv = D4_ACTION_INV[sym_id]
    m_out = np.ascontiguousarray(masks[..., inv])
    a_out = perm[actions]

    # vec[62] encodes prev_action / (NUM_ACTIONS - 1) (or -0.1 when none); permute directional prev_action
    pa_denom = float(NUM_ACTIONS - 1)
    v_out = vecs.copy()
    pa_raw = v_out[..., 62]
    has_pa = pa_raw >= -0.01
    if np.any(has_pa):
        pa_idx = np.clip(np.rint(pa_raw[has_pa] * pa_denom).astype(np.int64), 0, NUM_ACTIONS - 1)
        v_out[..., 62][has_pa] = (perm[pa_idx].astype(np.float32) / pa_denom)

    return g_out, v_out, m_out, a_out


def _select_device(device_arg: str) -> torch.device:
    if device_arg == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(device_arg)


def _list_ckpts(ckpt_dir: str, limit: int = 0) -> List[str]:
    files: List[str] = []
    for part in str(ckpt_dir).split(','):
        part = part.strip()
        if not part:
            continue
        p_dir = Path(part).expanduser()
        found = sorted(str(p) for p in p_dir.glob('ckpt_4_1_s*.npz'))
        if not found:
            raise FileNotFoundError(f'No ckpt_4_1_s*.npz found in {p_dir} (from {part!r})')
        files.extend(found)
    if limit > 0:
        files = files[:limit]
    return files


def _list_bc_files(bc_dir: str) -> List[Path]:
    files: List[Path] = []
    for part in str(bc_dir).split(','):
        part = part.strip()
        if not part:
            continue
        p_dir = Path(part).expanduser()
        found = sorted(p_dir.glob('bc_shard_*.npz'))
        if not found:
            found = sorted(p_dir.glob('bc_s*.npz'))
        if not found:
            raise FileNotFoundError(f'No bc_shard_*.npz or bc_s*.npz found in {p_dir} (from {part!r})')
        files.extend(found)
    return files


# ==============================================================================
# 1. Parallel Pure-NumPy Evaluation on val_4_1 Checkpoints
# ==============================================================================

def _pin_worker_blas_threads() -> None:
    """Ensure spawned NumPy workers run single-threaded BLAS and passive OpenMP."""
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


def evaluate_on_checkpoints(
    ckpt_paths: List[str],
    *,
    weights: Optional[Dict[str, np.ndarray]],
    enable_rl: bool = True,
    workers: int = 8,
    wall_budget: float = 120.0,
    max_steps: int = 45000,
    temperature: float = 0.0,
    solution_dir: str = str(REPO_ROOT),
) -> Dict[str, Any]:
    """Evaluate a pure-NumPy policy (or Pkg34 baseline if enable_rl=False) on val_4_1 checkpoints."""
    t0 = time.monotonic()
    _pin_worker_blas_threads()
    tmp_w_path: Optional[str] = None
    if enable_rl and weights is not None:
        fd, tmp_w_path = tempfile.mkstemp(prefix='soko41_eval_w_', suffix='.npz')
        os.close(fd)
        np.savez(tmp_w_path, **weights)

    tasks = [
        {
            'ckpt_path': cp,
            'weights_path': tmp_w_path,
            'enable_rl': enable_rl,
            'wall_budget': wall_budget,
            'max_steps': max_steps,
            'temperature': temperature,
            'eval_seed': 42 + i_cp,
            'solution_dir': solution_dir,
        }
        for i_cp, cp in enumerate(ckpt_paths)
    ]
    results: List[Dict[str, Any]] = []
    ctx = mp.get_context('spawn')
    n_workers = max(1, min(workers, len(tasks)))
    try:
        if n_workers == 1:
            for t in tasks:
                results.append(eval_worker_single(t))
        else:
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, max_tasks_per_child=1) as pool:
                futs = [pool.submit(eval_worker_single, t) for t in tasks]
                for fut in as_completed(futs):
                    results.append(fut.result())
    finally:
        if tmp_w_path is not None:
            try:
                os.unlink(tmp_w_path)
            except OSError:
                pass

    n = len(results)
    wins = sum(1 for r in results if r['win'])
    deaths = sum(1 for r in results if r['died'])
    drops = sum(1 for r in results if r['dropped_or_timeout'])
    errs = sum(1 for r in results if r['error'] is not None)
    err_samples = [f"seed={r['seed']}: {r['error']}" for r in results if r['error'] is not None][:5]
    tot_act = np.zeros((NUM_ACTIONS,), dtype=np.int64)
    for r in results:
        tot_act += np.asarray(r.get('action_counts', 0), dtype=np.int64)
    mean_rl_turns = float(np.mean([r['rl_turns'] for r in results])) if results else 0.0
    top_actions = [
        (ACTION_NAMES[i], int(tot_act[i]))
        for i in np.argsort(-tot_act)[:8]
        if tot_act[i] > 0
    ]
    return {
        'n': n,
        'wins': wins,
        'conv_pct': round(100.0 * wins / max(1, n), 2),
        'deaths': deaths,
        'drops_or_timeouts': drops,
        'errors': errs,
        'error_samples': err_samples,
        'mean_rl_turns': round(mean_rl_turns, 1),
        'top_actions': top_actions,
        'wall_s': round(time.monotonic() - t0, 1),
    }


# ==============================================================================
# 2. BC Dataset & Supervised Behavioral Cloning (Gate 1)
# ==============================================================================

def _build_class_weight_table(wait_weight: float, class_balance: bool) -> np.ndarray:
    w = np.ones((NUM_ACTIONS,), dtype=np.float32)
    w[19] = float(wait_weight)
    if class_balance:
        for i in range(8, 16):
            w[i] = 3.5   # ZAP_DMG_*
        w[16] = 1.75     # THROW_BEST_RANGED
        w[17] = 3.5      # ZAP_CONTROL_WAND_BEST
        w[18] = 1.75     # ENGRAVE_ELBERETH
        w[20] = 5.0      # QUAFF_BEST_HEALING
        w[21] = 5.0      # QUAFF_COMBAT_BUFF
        w[22] = 3.5      # APPLY_UNIHORN
        w[23] = 5.0      # PRAY
        w[24] = 1.75     # STAIR_RETREAT_OR_RETURN
        w[25] = 5.0      # DROP_SCARE_MONSTER
        if NUM_ACTIONS > 26:
            w[26] = 2.0  # YIELD_TO_SOKO_SOLVER
    return w


def load_bc_chunks_from_files(
    files: List[Path],
    *,
    seq_len: int = 32,
    gamma: float = 0.99,
    win_weight: float = 1.25,
    wait_weight: float = 1.0,
    wins_only: bool = False,
    filter_ghost: bool = False,
    class_balance: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Load a list of bc_s*.npz files into memory-compact float16-grid chunks."""
    if not files:
        raise FileNotFoundError('Empty file list passed to load_bc_chunks_from_files')

    cls_w = _build_class_weight_table(wait_weight, class_balance)
    g_list, v_list, m_list, a_list, r_list, w_list, d_list, val_list = [], [], [], [], [], [], [], []
    tot_trans = 0
    tot_ghost_zeroed = 0
    tot_eps = 0
    tot_wins = 0
    cov_tot = cov_mapped = cov_legal = 0

    def _ingest_episode(
        grids: np.ndarray,
        vecs: np.ndarray,
        masks: np.ndarray,
        actions: np.ndarray,
        win: bool,
    ) -> None:
        nonlocal tot_trans, tot_ghost_zeroed, tot_eps, tot_wins
        if wins_only and not win:
            return
        n = len(actions)
        if n == 0:
            return
        tot_eps += 1
        if win:
            tot_wins += 1
        tot_trans += n

        # Keep grids in float16 in RAM (~2x smaller); cast to float32 per minibatch on device
        grids = grids.astype(np.float16, copy=False)
        vecs = vecs.astype(np.float32, copy=False)
        masks = masks.astype(bool, copy=False)
        ep_w = float(win_weight if win else 1.0)
        term_ret = 1.0 if win else -1.0
        mc_rets = np.array([term_ret * (gamma ** (n - 1 - i)) for i in range(n)], dtype=np.float32)

        step_w = ep_w * cls_w[actions]
        if filter_ghost:
            has_real_mon = (grids[:, 8] > 0.75).any(axis=(1, 2))
            on_42 = (vecs[:, 20] > 0.5)
            low_hp = (vecs[:, 0] < 0.55)
            is_ghost = (~has_real_mon) & (~on_42) & (~low_hp)
            if np.any(is_ghost):
                step_w = step_w.copy()
                step_w[is_ghost] = 0.0
                tot_ghost_zeroed += int(is_ghost.sum())

        n_chunks = (n + seq_len - 1) // seq_len
        for c in range(n_chunks):
            s0 = c * seq_len
            s1 = min(n, s0 + seq_len)
            L = s1 - s0
            cg = np.zeros((seq_len, GRID_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float16)
            cv = np.zeros((seq_len, VEC_DIM), dtype=np.float32)
            cm = np.zeros((seq_len, NUM_ACTIONS), dtype=bool)
            cm[:, 19] = True
            ca = np.zeros((seq_len,), dtype=np.int64)
            cr = np.zeros((seq_len,), dtype=np.float32)
            cw = np.zeros((seq_len,), dtype=np.float32)
            cd = np.ones((seq_len,), dtype=bool)
            cval = np.zeros((seq_len,), dtype=bool)

            cg[:L] = grids[s0:s1]
            cv[:L] = vecs[s0:s1]
            cm[:L] = masks[s0:s1]
            ca[:L] = actions[s0:s1]
            cr[:L] = mc_rets[s0:s1]
            cw[:L] = step_w[s0:s1]
            cd[:L] = False
            if s1 == n:
                cd[L - 1] = True
            cval[:L] = True

            g_list.append(cg)
            v_list.append(cv)
            m_list.append(cm)
            a_list.append(ca)
            r_list.append(cr)
            w_list.append(cw)
            d_list.append(cd)
            val_list.append(cval)

    for fp in files:
        with np.load(fp, allow_pickle=False) as d:
            if 'schema_sha256' in d.files:
                got = str(d['schema_sha256'].item())
                if got != SCHEMA_SHA256:
                    raise ValueError(f'{fp}: schema mismatch {got!r} != {SCHEMA_SHA256!r}')
            if 'meta_json' in d.files:
                meta = json.loads(str(d['meta_json'].item()))
                cov_tot += int(meta.get('total_decisions', 0))
                cov_legal += int(meta.get('mapped_legal', 0))
                cov_mapped += int(meta.get('mapped_legal', 0)) + int(meta.get('mapped_masked', 0))

            if 'is_packed_shard' in d.files and bool(d['is_packed_shard']):
                all_g = d['grids']
                all_v = d['vecs']
                all_m = d['masks']
                all_a = d['actions']
                offs = d['ep_offsets']
                ewins = d['ep_wins']
                for ei in range(len(ewins)):
                    i0, i1 = int(offs[ei]), int(offs[ei + 1])
                    _ingest_episode(all_g[i0:i1], all_v[i0:i1], all_m[i0:i1], all_a[i0:i1], bool(ewins[ei]))
            else:
                _ingest_episode(d['grids'], d['vecs'], d['masks'], d['actions'], bool(d['win']))

    if not g_list:
        raise ValueError('Loaded 0 non-empty BC transitions')

    data = {
        'grids': np.stack(g_list, axis=0),
        'vecs': np.stack(v_list, axis=0),
        'masks': np.stack(m_list, axis=0),
        'actions': np.stack(a_list, axis=0),
        'returns': np.stack(r_list, axis=0),
        'weights': np.stack(w_list, axis=0),
        'dones': np.stack(d_list, axis=0),
        'valid': np.stack(val_list, axis=0),
    }
    stats = {
        'files': len(files),
        'non_empty_episodes': tot_eps,
        'win_episodes': tot_wins,
        'total_transitions': tot_trans,
        'ghost_zeroed': tot_ghost_zeroed,
        'num_chunks': len(g_list),
        'mapping_coverage_pct': round(100.0 * cov_mapped / max(1, cov_tot), 2),
        'legal_mapping_pct': round(100.0 * cov_legal / max(1, cov_tot), 2),
    }
    return data, stats


def load_bc_chunks(
    bc_dir: str,
    *,
    seq_len: int = 32,
    gamma: float = 0.99,
    win_weight: float = 1.25,
    wait_weight: float = 1.0,
    max_files: int = 0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Load bc_s*.npz trajectories into sequence chunks (N_chunks, seq_len, ...)."""
    files = sorted(Path(bc_dir).glob('bc_s*.npz'))
    if max_files > 0:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f'No bc_s*.npz files found in {bc_dir}')
    return load_bc_chunks_from_files(
        files, seq_len=seq_len, gamma=gamma, win_weight=win_weight, wait_weight=wait_weight
    )


def _eval_bc_data(
    model: Soko41ActorCritic,
    vdata: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int,
    use_amp: bool,
) -> Tuple[float, float, float, float, float]:
    """Return (val_ce, val_acc_pct, val_nw_acc_pct, fw_nw_acc_pct, fw_pred_wait_pct).

    Evaluates only positive-weight valid steps (so filtered ghost frames are excluded)
    and also stress-tests copycat immunity by forcing vec[62] = WAIT on all steps.
    """
    model.eval()
    n_v = vdata['grids'].shape[0]
    v_loss_sum = 0.0
    v_num = v_den = nw_num = nw_den = fw_nw_num = fw_wait_num = 0
    amp_ctx = (
        torch.autocast(device.type, dtype=torch.bfloat16)
        if (use_amp and device.type in ('cuda', 'mps', 'cpu'))
        else torch.no_grad()
    )
    with torch.no_grad():
        for start in range(0, n_v, batch_size):
            g = torch.from_numpy(vdata['grids'][start:start + batch_size]).to(device=device, dtype=torch.float32)
            v = torch.from_numpy(vdata['vecs'][start:start + batch_size]).to(device)
            m = torch.from_numpy(vdata['masks'][start:start + batch_size]).to(device)
            a = torch.from_numpy(vdata['actions'][start:start + batch_size]).to(device)
            w = torch.from_numpy(vdata['weights'][start:start + batch_size]).to(device)
            dones = torch.from_numpy(vdata['dones'][start:start + batch_size]).to(device)
            valid = torch.from_numpy(vdata['valid'][start:start + batch_size]).to(device) & (w > 0)
            with amp_ctx:
                logits, _, _ = model.forward_seq(g, v, h0=None, action_masks=m, dones=dones)
            ce_all = F.cross_entropy(logits.reshape(-1, NUM_ACTIONS), a.reshape(-1), reduction='none').reshape(a.shape)
            v_loss_sum += float((ce_all * valid.float()).sum().item())
            preds = logits.argmax(dim=-1)
            v_num += int(((preds == a) & valid).sum().item())
            v_den += int(valid.sum().item())
            nw_mask = valid & (a != 19)
            nw_num += int(((preds == a) & nw_mask).sum().item())
            nw_den += int(nw_mask.sum().item())

            # Forced-WAIT copycat stress test (vec[62] = 19 / (NUM_ACTIONS - 1))
            v_fw = v.clone()
            v_fw[..., 62] = 19.0 / float(NUM_ACTIONS - 1)
            with amp_ctx:
                logits_fw, _, _ = model.forward_seq(g, v_fw, h0=None, action_masks=m, dones=dones)
            preds_fw = logits_fw.argmax(dim=-1)
            fw_nw_num += int(((preds_fw == a) & nw_mask).sum().item())
            fw_wait_num += int(((preds_fw == 19) & nw_mask).sum().item())
    return (
        v_loss_sum / max(1, v_den),
        100.0 * v_num / max(1, v_den),
        100.0 * nw_num / max(1, nw_den),
        100.0 * fw_nw_num / max(1, nw_den),
        100.0 * fw_wait_num / max(1, nw_den),
    )


def masked_label_smoothed_ce(logits, actions, masks, eps: float):
    """Per-element CE with label smoothing restricted to LEGAL actions.

    torch's built-in `label_smoothing` spreads eps/K target mass over all K actions, including
    illegal ones whose logits were masked_fill'ed to -1e9 -> each masked action adds
    ~eps/K * 1e9 to the loss (overnight Mac v4 BC logged tr_ce = 14,615,395).  Target here is
    (1 - eps) * onehot(a) + eps * mask / |mask|, so illegal actions get exactly zero mass.
    Shapes: logits [..., K], actions [...], masks [..., K] (bool/0-1).  Returns [...].
    """
    logp = F.log_softmax(logits.float(), dim=-1)
    nll = -logp.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
    if eps <= 0.0:
        return nll
    m = masks.bool()
    n_legal = m.sum(-1).clamp_min(1).to(logp.dtype)
    smooth = -torch.where(m, logp, torch.zeros_like(logp)).sum(-1) / n_legal
    return (1.0 - eps) * nll + eps * smooth


def train_bc(args: argparse.Namespace) -> None:
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    is_ddp = world_size > 1
    if is_ddp:
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP
        device = _select_device(args.device)
        if device.type == 'cuda':
            torch.cuda.set_device(local_rank)
            device = torch.device(f'cuda:{local_rank}')
            dist.init_process_group(backend='nccl')
        else:
            dist.init_process_group(backend='gloo')
    else:
        dist = None
        DDP = None
        device = _select_device(args.device)
    is_main = (rank == 0)

    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    if device.type == 'cpu':
        req_threads = int(getattr(args, 'torch_threads', 0) or 0)
        if req_threads > 0:
            torch.set_num_threads(req_threads)

    all_tr_files = _list_bc_files(args.bc_dir)
    if not all_tr_files:
        raise FileNotFoundError(f'No bc_s*.npz files found in {args.bc_dir}')

    rng_split = np.random.default_rng(args.seed)
    rng = np.random.default_rng(args.seed + rank * 997)
    if args.bc_val_dir:
        val_files = _list_bc_files(args.bc_val_dir)
        tr_files_all = all_tr_files
    else:
        perm_f = rng_split.permutation(len(all_tr_files))
        n_vf = max(1, int(0.1 * len(all_tr_files))) if len(all_tr_files) >= 5 else 0
        val_files = [all_tr_files[int(i)] for i in perm_f[:n_vf]]
        tr_files_all = [all_tr_files[int(i)] for i in (perm_f[n_vf:] if n_vf > 0 else perm_f)]
    tr_files = tr_files_all[rank::world_size] if is_ddp else tr_files_all

    vdata = None
    if val_files and is_main:
        vdata, vstats = load_bc_chunks_from_files(
            val_files,
            seq_len=args.seq_len,
            gamma=args.gamma,
            win_weight=1.0,
            wait_weight=1.0,
            wins_only=args.bc_wins_only,
            filter_ghost=args.bc_filter_ghost,
            class_balance=False,
        )
        print(f'[BC] Loaded val dataset: {json.dumps(vstats)}', flush=True)

    n_shards = max(1, min(int(args.bc_shards), len(tr_files)))
    cached_tr_data = None
    if n_shards == 1:
        cached_tr_data, tr_stats = load_bc_chunks_from_files(
            tr_files,
            seq_len=args.seq_len,
            gamma=args.gamma,
            win_weight=args.bc_win_weight,
            wait_weight=args.bc_wait_weight,
            wins_only=args.bc_wins_only,
            filter_ghost=args.bc_filter_ghost,
            class_balance=args.bc_class_balance,
        )
        if is_main:
            print(f'[BC] Loaded train dataset (1 shard, world={world_size}): {json.dumps(tr_stats)} on device={device}', flush=True)
    elif is_main:
        print(
            f'[BC] Sharded streaming mode: {len(tr_files_all)} train files ({len(tr_files)}/rank) across {n_shards} shards '
            f'on device={device} world={world_size} amp={args.amp} wins_only={args.bc_wins_only} '
            f'filter_ghost={args.bc_filter_ghost} class_bal={args.bc_class_balance} '
            f'pa_corrupt={args.bc_prev_act_corrupt} h_reset_p={args.bc_h_reset_p}',
            flush=True,
        )

    raw_model = Soko41ActorCritic().to(device)
    if args.init_bc_weights:
        wp = Path(args.init_bc_weights)
        if wp.suffix == '.npz':
            with np.load(wp, allow_pickle=False) as wz:
                raw_model.load_from_numpy_dict({k: wz[k] for k in wz.files})
        else:
            sd = torch.load(wp, map_location=device)
            raw_model.load_state_dict(sd['model'] if 'model' in sd else sd, strict=True)
        if is_main:
            print(f'[BC] Resumed weights from {wp}', flush=True)

    if is_ddp:
        # Broadcast initial weights from rank 0 so all ranks start bit-identical
        for p in raw_model.parameters():
            dist.broadcast(p.data, src=0)
        model = DDP(raw_model, device_ids=[local_rank] if device.type == 'cuda' else None)
    else:
        model = raw_model

    opt = torch.optim.AdamW(model.parameters(), lr=args.bc_lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    use_amp = bool(
        args.amp
        and (
            (device.type == 'cuda' and torch.cuda.is_bf16_supported())
            or device.type in ('mps', 'cpu')
        )
    )
    amp_dtype = torch.bfloat16
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    bc_ls = float(getattr(args, 'bc_label_smoothing', 0.0) or 0.0)

    best_val_loss = float('inf')
    best_npz = out_dir / 'bc_best.npz'
    best_pt = out_dir / 'bc_best.pt'
    metrics_path = out_dir / 'bc_metrics.jsonl'

    for ep in range(1, args.epochs + 1):
        t_ep = time.monotonic()
        model.train()
        tr_loss_sum = 0.0
        tr_acc_num = tr_acc_den = tr_nw_num = tr_nw_den = 0

        if cached_tr_data is not None:
            shard_iter = [cached_tr_data]
        else:
            f_perm = rng.permutation(len(tr_files))
            shard_splits = np.array_split(f_perm, n_shards)
            shard_iter = shard_splits

        for sh_idx, sh in enumerate(shard_iter, 1):
            if cached_tr_data is not None:
                sdata = cached_tr_data
            else:
                sh_files = [tr_files[int(i)] for i in sh]
                sdata, _ = load_bc_chunks_from_files(
                    sh_files,
                    seq_len=args.seq_len,
                    gamma=args.gamma,
                    win_weight=args.bc_win_weight,
                    wait_weight=args.bc_wait_weight,
                    wins_only=args.bc_wins_only,
                    filter_ghost=args.bc_filter_ghost,
                    class_balance=args.bc_class_balance,
                )

            n_ch = sdata['grids'].shape[0]
            order = rng.permutation(n_ch)
            n_batches = (n_ch + args.batch_size - 1) // args.batch_size
            if is_ddp:
                nb_t = torch.tensor([n_batches], dtype=torch.int64, device=device)
                dist.all_reduce(nb_t, op=dist.ReduceOp.MIN)
                n_batches = int(nb_t.item())
            for b_i in range(n_batches):
                start = b_i * args.batch_size
                b_idx = order[start:start + args.batch_size]
                g_np = sdata['grids'][b_idx]
                v_np = sdata['vecs'][b_idx]
                m_np = sdata['masks'][b_idx]
                a_np = sdata['actions'][b_idx]
                if args.bc_d4_aug:
                    g_aug = np.empty_like(g_np)
                    v_aug = np.empty_like(v_np)
                    m_aug = np.empty_like(m_np)
                    a_aug = np.empty_like(a_np)
                    syms = rng.integers(0, 8, size=len(b_idx))
                    for bi, sid in enumerate(syms):
                        g_aug[bi], v_aug[bi], m_aug[bi], a_aug[bi] = apply_d4_transform(
                            g_np[bi], v_np[bi], m_np[bi], a_np[bi], int(sid)
                        )
                    g_np, v_np, m_np, a_np = g_aug, v_aug, m_aug, a_aug

                # Adversarial prev_action (vec[62]) corruption to eliminate BC WAIT/direction copycat loops
                if args.bc_prev_act_corrupt > 0.0:
                    if not args.bc_d4_aug:
                        v_np = v_np.copy()
                    B_sz, T_sz = v_np.shape[0], v_np.shape[1]
                    u_c = rng.random((B_sz, T_sz))
                    p_c = float(args.bc_prev_act_corrupt)
                    m_drop = u_c < (0.50 * p_c)
                    m_wait = (u_c >= 0.50 * p_c) & (u_c < 0.85 * p_c)
                    m_rand = (u_c >= 0.85 * p_c) & (u_c < p_c)
                    pa_denom = float(NUM_ACTIONS - 1)
                    v_np[..., 62][m_drop] = -0.1
                    v_np[..., 62][m_wait] = 19.0 / pa_denom
                    if np.any(m_rand):
                        v_np[..., 62][m_rand] = rng.integers(0, NUM_ACTIONS, size=int(m_rand.sum())).astype(np.float32) / pa_denom

                g = torch.from_numpy(g_np).to(device=device, dtype=torch.float32)
                v = torch.from_numpy(v_np).to(device)
                m = torch.from_numpy(m_np).to(device)
                a = torch.from_numpy(a_np).to(device)
                ret = torch.from_numpy(sdata['returns'][b_idx]).to(device)
                w = torch.from_numpy(sdata['weights'][b_idx]).to(device)
                dones = torch.from_numpy(sdata['dones'][b_idx]).to(device)
                valid = torch.from_numpy(sdata['valid'][b_idx]).to(device)
                dones_in = dones
                if args.bc_h_reset_p > 0.0:
                    dones_in = dones | (torch.rand(dones.shape, device=device) < float(args.bc_h_reset_p))

                opt.zero_grad(set_to_none=True)
                if use_amp:
                    with torch.autocast(device.type, dtype=amp_dtype):
                        logits, values, _ = (
                            model(g, v, h0=None, action_masks=m, dones=dones_in)
                            if is_ddp else
                            raw_model.forward_seq(g, v, h0=None, action_masks=m, dones=dones_in)
                        )
                        ce_all = masked_label_smoothed_ce(logits, a, m, bc_ls)
                        v_f = valid.float()
                        denom = (v_f * w).sum().clamp_min(1.0)
                        pi_loss = (ce_all * v_f * w).sum() / denom
                        vf_loss = (((values - ret) ** 2) * v_f).sum() / v_f.sum().clamp_min(1.0)
                        loss = pi_loss + args.bc_value_coef * vf_loss
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                else:
                    logits, values, _ = (
                        model(g, v, h0=None, action_masks=m, dones=dones_in)
                        if is_ddp else
                        raw_model.forward_seq(g, v, h0=None, action_masks=m, dones=dones_in)
                    )
                    ce_all = masked_label_smoothed_ce(logits, a, m, bc_ls)
                    v_f = valid.float()
                    denom = (v_f * w).sum().clamp_min(1.0)
                    pi_loss = (ce_all * v_f * w).sum() / denom
                    vf_loss = (((values - ret) ** 2) * v_f).sum() / v_f.sum().clamp_min(1.0)
                    loss = pi_loss + args.bc_value_coef * vf_loss
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                with torch.no_grad():
                    preds = logits.argmax(dim=-1)
                    pos_valid = valid & (w > 0)
                    tr_acc_num += int(((preds == a) & pos_valid).sum().item())
                    tr_acc_den += int(pos_valid.sum().item())
                    nw_m = pos_valid & (a != 19)
                    tr_nw_num += int(((preds == a) & nw_m).sum().item())
                    tr_nw_den += int(nw_m.sum().item())
                    tr_loss_sum += float(pi_loss.item()) * int(pos_valid.sum().item())
            if n_shards > 1 and is_main:
                print(
                    f'  [BC ep {ep:02d} shard {sh_idx}/{n_shards}] '
                    f'tr_ce={tr_loss_sum / max(1, tr_acc_den):.4f} '
                    f'tr_acc={100.0 * tr_acc_num / max(1, tr_acc_den):.2f}% '
                    f'nw={100.0 * tr_nw_num / max(1, tr_nw_den):.2f}% '
                    f'elapsed={time.monotonic() - t_ep:.1f}s',
                    flush=True,
                )

        sched.step()
        if is_ddp:
            dist.barrier()
        if is_main:
            tr_ce = tr_loss_sum / max(1, tr_acc_den)
            tr_acc = 100.0 * tr_acc_num / max(1, tr_acc_den)
            tr_nw_acc = 100.0 * tr_nw_num / max(1, tr_nw_den)

            if vdata is not None:
                val_ce, val_acc, val_nw_acc, fw_nw_acc, fw_wait_pct = _eval_bc_data(raw_model, vdata, device, args.batch_size, use_amp)
            else:
                val_ce, val_acc, val_nw_acc, fw_nw_acc, fw_wait_pct = tr_ce, tr_acc, tr_nw_acc, tr_nw_acc, 0.0

            ep_s = time.monotonic() - t_ep
            row = dict(
                ep=ep, tr_ce=round(tr_ce, 4), tr_acc=round(tr_acc, 2), tr_nw_acc=round(tr_nw_acc, 2),
                val_ce=round(val_ce, 4), val_acc=round(val_acc, 2), val_nw_acc=round(val_nw_acc, 2),
                fw_nw_acc=round(fw_nw_acc, 2), fw_wait_pct=round(fw_wait_pct, 2),
                lr=sched.get_last_lr()[0], wall_s=round(ep_s, 1),
            )
            print(
                f'[BC ep {ep:02d}/{args.epochs}] tr_ce={tr_ce:.4f} tr_acc={tr_acc:.2f}% (nw={tr_nw_acc:.2f}%) '
                f'val_ce={val_ce:.4f} val_acc={val_acc:.2f}% (nw={val_nw_acc:.2f}% fw_nw={fw_nw_acc:.2f}% fw_w={fw_wait_pct:.1f}%) '
                f'lr={sched.get_last_lr()[0]:.2e} wall={ep_s:.1f}s',
                flush=True,
            )
            with metrics_path.open('a') as f:
                f.write(json.dumps(row) + '\n')

            if val_ce < best_val_loss:
                best_val_loss = val_ce
                torch.save({'model': raw_model.state_dict(), 'epoch': ep, 'val_ce': val_ce, 'val_acc': val_acc}, best_pt)
                raw_model.export_to_numpy_npz(best_npz)
            raw_model.export_to_numpy_npz(out_dir / 'bc_latest.npz')
        if is_ddp:
            dist.barrier()

    if is_main:
        print(f'[BC] Exported best weights to {best_npz} (val_ce={best_val_loss:.4f})', flush=True)

        # Gate 1 live evaluation on val_4_1 checkpoints in isolated PyTorch-free subprocess
        if args.val_ckpt_dir:
            val_ckpts = _list_ckpts(args.val_ckpt_dir, limit=args.eval_limit)
            if val_ckpts:
                ev = _run_eval_subprocess(
                    best_npz,
                    val_ckpt_dir=args.val_ckpt_dir,
                    eval_workers=args.eval_workers,
                    wall_budget=max(240.0, args.wall_budget),
                    eval_limit=args.eval_limit,
                    eval_temp=args.eval_temp,
                )
                print(f'[BC Gate 1 val_4_1] {json.dumps(ev)}', flush=True)
                (out_dir / 'bc_gate1_eval.json').write_text(json.dumps(ev, indent=2))
    if is_ddp:
        dist.destroy_process_group()


# ==============================================================================
# 3. Critic Warmup -> KL-Anchored Recurrent PPO (Gate 2)
# ==============================================================================

def _explained_variance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    var_y = float(np.var(y_true))
    if var_y < 1e-8:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / var_y)


def _apply_grpo_group_advantages(
    group_outs: List[Dict[str, Any]],
    *,
    outcome_blend: float = 0.80,
    drop_penalty: float = 0.25,
    length_norm: bool = True,
) -> Tuple[bool, float]:
    """Center advantages across K perturbed rollouts of the SAME 4:1 seed (RLOO/GRPO).

    - Cancels 100% of cross-seed difficulty variance and shared-prefix noise (sum_i rloo_i == 0).
    - With length_norm=True (default), scales each episode's RLOO outcome advantage by T_bar / T_i
      so the step-weighted mean advantage across every split group is exact 0.0 (eliminating the
      episode-length bias where longer winning rollouts dominated shorter deaths).
    - All-win (K/K) and all-loss (0/K) groups receive exact zero actor advantage (zero noise,
      zero suicide-over-drop reward hacking).
    - Mixed ("support-vector") groups compute exact leave-one-out RLOO advantages with
      R(win)=+1.0, R(death)=0.0, R(drop)=-drop_penalty (clamped so drop < death < 0 < win
      for every mixed group), blended with within-group normalized GAE for turn-level timing.
    Returns (is_split_group, win_rate).
    """
    valid_outs = [o for o in group_outs if o.get('batch') is not None and o.get('errors', 0) == 0 and o.get('episodes', 0) > 0]
    if not valid_outs:
        return False, 0.5
    wins = np.asarray([1.0 if o['wins'] > 0 else 0.0 for o in valid_outs], dtype=np.float32)
    drops = np.asarray([1.0 if (o.get('drops', 0) > 0 and o['wins'] == 0) else 0.0 for o in valid_outs], dtype=np.float32)
    n_k = len(valid_outs)
    n_wins = int(wins.sum())
    win_rate = float(wins.mean())
    if n_k < 2 or n_wins == 0 or n_wins == n_k:
        for o in valid_outs:
            o['batch']['advantages'] = np.zeros_like(o['batch']['advantages'], dtype=np.float32)
        return False, win_rate

    # Clamp drop_penalty strictly below 1/(K-2) (for K>=3) so death never receives positive RLOO advantage
    max_dp = 0.9 / max(1, n_k - 2) if n_k > 2 else 0.5
    dp = float(np.clip(drop_penalty, 0.0, max_dp))
    scores = np.where(wins > 0.5, 1.0, np.where(drops > 0.5, -dp, 0.0)).astype(np.float32)
    total_s = float(scores.sum())
    km1 = float(n_k - 1)

    rloo_vals = np.asarray([float(sc - (total_s - float(sc)) / km1) for sc in scores], dtype=np.float64)
    if length_norm:
        lens = np.asarray(
            [max(1, int(o['batch']['valid'].sum())) for o in valid_outs],
            dtype=np.float64,
        )
        t_bar = float(lens.mean())
        t_floor = min(8.0, 0.1 * t_bar)
        eff_lens = np.maximum(lens, max(1.0, t_floor))
        rloo_vals = rloo_vals * (t_bar / eff_lens)
        # Re-center residual if any episode hit t_floor so step-weighted mean is guaranteed exact 0.0
        step_mean = float(np.dot(lens, rloo_vals) / max(1.0, float(lens.sum())))
        rloo_vals = rloo_vals - step_mean

    all_gae = np.concatenate([o['batch']['advantages'][o['batch']['valid']] for o in valid_outs])
    gae_mean = float(all_gae.mean()) if len(all_gae) > 0 else 0.0
    gae_std = float(all_gae.std()) + 1e-8 if len(all_gae) > 0 else 1.0

    b = float(np.clip(outcome_blend, 0.0, 1.0))
    for o, rloo_adv in zip(valid_outs, rloo_vals):
        gae_norm = (o['batch']['advantages'] - gae_mean) / gae_std
        o['batch']['advantages'] = (b * float(rloo_adv) + (1.0 - b) * gae_norm).astype(np.float32)
    return True, win_rate


def _clean_subproc_env() -> Dict[str, str]:
    """Environment for isolated PyTorch-free rollout & eval subprocesses."""
    env = dict(os.environ)
    for var in (
        'OMP_NUM_THREADS',
        'OPENBLAS_NUM_THREADS',
        'MKL_NUM_THREADS',
        'VECLIB_MAXIMUM_THREADS',
        'NUMEXPR_NUM_THREADS',
    ):
        env[var] = '1'
    env['PYTHONHASHSEED'] = '0'
    env['OMP_WAIT_POLICY'] = 'PASSIVE'
    env['GOMP_SPINCOUNT'] = '0'
    env['KMP_BLOCKTIME'] = '0'
    env.pop('TORCHINDUCTOR_CACHE_DIR', None)
    return env


def collect_rollouts_cli(spec_path: str, out_prefix: str) -> None:
    """PyTorch-free subprocess entry point for collecting parallel PPO / GRPO rollouts."""
    _pin_worker_blas_threads()
    spec = json.loads(Path(spec_path).read_text())
    worker_tasks: List[Dict[str, Any]] = spec['worker_tasks']
    n_workers = max(1, min(int(spec['num_workers']), len(worker_tasks)))
    max_tpc = max(1, int(spec.get('max_tasks_per_child', 1)))
    group_size = max(1, int(spec.get('grpo_group_size', 1)))
    outcome_blend = float(spec.get('grpo_outcome_blend', 0.80))
    drop_penalty = float(spec.get('grpo_drop_penalty', 0.25))
    length_norm = bool(spec.get('grpo_len_norm', True))
    in_warmup = bool(spec.get('in_warmup', False))

    if n_workers == 1:
        w_outs = [rollout_worker_batch(t) for t in worker_tasks]
    else:
        ctx = mp.get_context('spawn')
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, max_tasks_per_child=max_tpc) as pool:
            futs = [pool.submit(rollout_worker_batch, t) for t in worker_tasks]
            w_outs = [f.result() for f in futs]

    all_batches = [o['batch'] for o in w_outs if o['batch'] is not None]
    all_ev = 0.0
    if all_batches:
        ov_all = np.concatenate([b['old_values'][b['valid']] for b in all_batches], axis=0)
        rt_all = np.concatenate([b['returns'][b['valid']] for b in all_batches], axis=0)
        all_ev = _explained_variance(rt_all, ov_all)

    group_stats: List[List[Any]] = []
    sv_splits = 0
    if group_size > 1:
        active_batches: List[Dict[str, np.ndarray]] = []
        n_grp = len(w_outs) // group_size
        for g_i in range(n_grp):
            g_outs = w_outs[g_i * group_size:(g_i + 1) * group_size]
            is_split, p_win = _apply_grpo_group_advantages(
                g_outs, outcome_blend=outcome_blend, drop_penalty=drop_penalty, length_norm=length_norm
            )
            group_stats.append([bool(is_split), float(p_win)])
            if is_split:
                sv_splits += 1
                for o in g_outs:
                    if o.get('batch') is not None and o.get('errors', 0) == 0 and o.get('episodes', 0) > 0:
                        active_batches.append(o['batch'])
        pack_batches = all_batches if in_warmup else active_batches
    else:
        pack_batches = all_batches

    meta = {
        'has_batch': bool(pack_batches),
        'total_steps': int(sum(o['total_steps'] for o in w_outs)),
        'episodes': int(sum(o['episodes'] for o in w_outs)),
        'wins': int(sum(o['wins'] for o in w_outs)),
        'deaths': int(sum(o['deaths'] for o in w_outs)),
        'drops': int(sum(o['drops'] for o in w_outs)),
        'errors': int(sum(o['errors'] for o in w_outs)),
        'error_samples': [s for o in w_outs for s in o.get('error_samples', [])][:5],
        'ep_returns': [float(r) for o in w_outs for r in o.get('ep_returns', ())],
        'ep_ckpt_wins': [[str(cp), int(wf)] for o in w_outs for cp, wf in o.get('ep_ckpt_wins', ())],
        'all_ev': float(all_ev),
        'sv_splits': int(sv_splits),
        'group_stats': group_stats,
    }
    if pack_batches:
        merged = {
            k: np.concatenate([b[k] for b in pack_batches], axis=0)
            for k in pack_batches[0].keys()
        }
        np.savez(out_prefix + '.npz', **merged)
    Path(out_prefix + '_meta.json').write_text(json.dumps(meta))


def _run_rollouts_subprocess(
    worker_tasks: List[Dict[str, Any]],
    *,
    num_workers: int,
    max_tasks_per_child: int,
    out_dir: Path,
    grpo_group_size: int = 1,
    grpo_outcome_blend: float = 0.80,
    grpo_drop_penalty: float = 0.25,
    grpo_len_norm: bool = True,
    in_warmup: bool = False,
) -> Tuple[Optional[Dict[str, np.ndarray]], Dict[str, Any]]:
    """Run rollout collection in a 100% PyTorch-free subprocess (avoids parent PyTorch contamination)."""
    shm_dir = Path('/dev/shm') if Path('/dev/shm').is_dir() and os.access('/dev/shm', os.W_OK) else out_dir
    tag = f'soko41_roll_{os.getpid()}_{int(time.monotonic() * 1000)}'
    spec_p = shm_dir / f'{tag}_spec.json'
    out_prefix = str(shm_dir / tag)
    npz_p = Path(out_prefix + '.npz')
    meta_p = Path(out_prefix + '_meta.json')
    try:
        spec_p.write_text(json.dumps({
            'worker_tasks': worker_tasks,
            'num_workers': int(num_workers),
            'max_tasks_per_child': int(max_tasks_per_child),
            'grpo_group_size': int(grpo_group_size),
            'grpo_outcome_blend': float(grpo_outcome_blend),
            'grpo_drop_penalty': float(grpo_drop_penalty),
            'grpo_len_norm': bool(grpo_len_norm),
            'in_warmup': bool(in_warmup),
        }))
        cmd = [
            sys.executable, '-m', 'autoascend.soko_rl.train_bc_ppo',
            '--mode', 'collect-rollouts',
            '--rollout-spec', str(spec_p),
            '--rollout-out', out_prefix,
        ]
        proc = subprocess.run(cmd, env=_clean_subproc_env(), check=False)
        if proc.returncode != 0 or not meta_p.exists():
            raise RuntimeError(f'collect-rollouts subprocess failed with code {proc.returncode}')
        meta = json.loads(meta_p.read_text())
        merged = None
        if meta.get('has_batch') and npz_p.exists():
            with np.load(npz_p, allow_pickle=False) as bz:
                merged = {k: bz[k] for k in bz.files}
        return merged, meta
    finally:
        for fp in (spec_p, npz_p, meta_p):
            try:
                if fp.exists():
                    fp.unlink()
            except OSError:
                pass


def _run_eval_subprocess(
    weights_npz_path: Path,
    *,
    val_ckpt_dir: str,
    eval_workers: int,
    wall_budget: float,
    eval_limit: int = 0,
    eval_temp: float = 0.0,
) -> Dict[str, Any]:
    """Run val_4_1 eval in a 100% PyTorch-free subprocess (bit-exact standalone parity)."""
    cmd = [
        sys.executable, '-m', 'autoascend.soko_rl.train_bc_ppo',
        '--mode', 'eval',
        '--weights-npz', str(weights_npz_path),
        '--val-ckpt-dir', str(val_ckpt_dir),
        '--eval-workers', str(int(eval_workers)),
        '--wall-budget', str(float(wall_budget)),
        '--eval-temp', str(float(eval_temp)),
    ]
    if eval_limit > 0:
        cmd.extend(['--eval-limit', str(int(eval_limit))])
    proc = subprocess.run(cmd, env=_clean_subproc_env(), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f'eval subprocess failed ({proc.returncode}): {proc.stderr[-500:]}')
    txt = proc.stdout.strip()
    start = txt.find('{')
    if start < 0:
        raise RuntimeError(f'eval subprocess produced non-JSON stdout: {txt[-300:]}')
    return json.loads(txt[start:])


def train_ppo(args: argparse.Namespace) -> None:
    device = _select_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_ckpts = _list_ckpts(args.train_ckpt_dir)
    val_ckpts = _list_ckpts(args.val_ckpt_dir, limit=args.eval_limit) if args.val_ckpt_dir else []
    if not train_ckpts:
        raise FileNotFoundError(f'No train ckpt_4_1_s*.npz in {args.train_ckpt_dir}')

    model = Soko41ActorCritic().to(device)
    bc_anchor = Soko41ActorCritic().to(device)

    if args.init_bc_weights:
        wp = Path(args.init_bc_weights)
        if wp.suffix == '.npz':
            with np.load(wp, allow_pickle=False) as wz:
                w_init = {k: wz[k] for k in wz.files}
            model.load_from_numpy_dict(w_init, allow_input_expand=True)
            bc_anchor.load_from_numpy_dict(w_init, allow_input_expand=True)
        else:
            sd = torch.load(wp, map_location=device)
            sd = sd['model'] if 'model' in sd else sd
            model.load_state_dict_compat(sd, allow_input_expand=True)
            bc_anchor.load_state_dict_compat(sd, allow_input_expand=True)
        print(f'[PPO] Warm-started actor+critic & frozen BC anchor from {wp}', flush=True)
    else:
        bc_anchor.load_state_dict(model.state_dict())
        print('[PPO] Warning: no --init-bc-weights supplied; starting from random init', flush=True)

    if getattr(args, 'resume_model', ''):
        rp = Path(args.resume_model)
        if rp.suffix == '.npz':
            with np.load(rp, allow_pickle=False) as wz:
                model.load_from_numpy_dict({k: wz[k] for k in wz.files}, allow_input_expand=True)
        else:
            sd = torch.load(rp, map_location=device)
            sd = sd['model'] if 'model' in sd else sd
            model.load_state_dict_compat(sd, allow_input_expand=True)
        print(f'[PPO] Resumed live actor+critic weights from {rp} (keeping BC anchor frozen!)', flush=True)

    bc_anchor.eval()
    for p in bc_anchor.parameters():
        p.requires_grad_(False)

    # Separate optimizers for Critic Warmup vs full PPO
    critic_params = list(model.critic_parameters())
    critic_opt = torch.optim.Adam(critic_params, lr=args.critic_warmup_lr)
    ppo_opt = torch.optim.AdamW(model.parameters(), lr=args.ppo_lr, eps=1e-5, weight_decay=1e-5)

    metrics_path = out_dir / 'train_metrics.jsonl'
    best_val_conv = -1.0
    total_rl_steps = 0
    last_eval_steps = 0
    warmup_done = (args.critic_warmup_updates <= 0)
    ppo_updates_done = 0
    total_ppo_updates = max(1, args.total_updates - args.critic_warmup_updates)

    _pin_worker_blas_threads()
    if device.type == 'cpu':
        req_threads = int(getattr(args, 'torch_threads', 0) or 0)
        n_th = req_threads if req_threads > 0 else min(44, max(1, os.cpu_count() or 8))
        torch.set_num_threads(n_th)
    ctx = mp.get_context('spawn')
    n_workers = max(1, args.num_workers)
    group_size = max(1, int(getattr(args, 'grpo_group_size', 1)))
    req_groups = int(getattr(args, 'grpo_groups', 0) or 0)
    if group_size > 1:
        n_groups = req_groups if req_groups > 0 else max(1, n_workers // group_size)
    else:
        n_groups = n_workers
    steps_per_worker = 1 if group_size > 1 else max(1, args.rollout_steps // n_workers)
    live_weights_path = str(out_dir / '_live_weights.npz')
    ema_decay = float(getattr(args, 'ema_decay', 0.0) or 0.0)
    ema_model: Optional[Soko41ActorCritic] = None
    ema_steps = 0
    if ema_decay > 0.0:
        ema_model = Soko41ActorCritic().to(device)
        ema_model.load_state_dict(model.state_dict())
        ema_model.eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
    use_amp = bool(
        args.amp
        and (
            (device.type == 'cuda' and torch.cuda.is_bf16_supported())
            or device.type in ('mps', 'cpu')
        )
    )

    # Support-vector boundary-seed curriculum weights (active when group_size > 1 or --sv-curriculum)
    ckpt_to_idx = {cp: i for i, cp in enumerate(train_ckpts)}
    sv_curr = bool(getattr(args, 'sv_curriculum', False))
    rng_curr = np.random.default_rng(args.seed + 777)
    seed_weights = np.ones((len(train_ckpts),), dtype=np.float64)
    seed_p_ema = np.full((len(train_ckpts),), 0.5, dtype=np.float64)

    print(
        f'[PPO] Starting: device={device} torch_threads={torch.get_num_threads()} amp={use_amp} '
        f'train_ckpts={len(train_ckpts)} val_ckpts={len(val_ckpts)} '
        f'workers={n_workers} grpo_k={group_size} groups={n_groups} ema={ema_decay} steps_per_worker={steps_per_worker} '
        f'total_updates={args.total_updates} warmup={args.critic_warmup_updates}',
        flush=True,
    )

    for upd in range(1, args.total_updates + 1):
        t_upd = time.monotonic()
        np_weights = model.export_numpy_dict()
        tmp_live = live_weights_path + '.tmp.npz'
        np.savez(tmp_live, **np_weights)
        os.replace(tmp_live, live_weights_path)

        # 1. Push-based parallel rollout collection (zero PyTorch in workers; pool closed before opt/eval!)
        group_seed_idxs: List[int] = []
        drop_pen_val = float(getattr(args, 'drop_penalty', 0.10))
        grpo_ln_val = bool(getattr(args, 'grpo_len_norm', True))
        if group_size > 1:
            probs_s = seed_weights / seed_weights.sum()
            k_draw = min(n_groups, len(train_ckpts))
            group_seed_idxs = list(rng_curr.choice(len(train_ckpts), size=k_draw, replace=False, p=probs_s))
            while len(group_seed_idxs) < n_groups:
                group_seed_idxs.append(int(rng_curr.integers(0, len(train_ckpts))))
            worker_tasks = []
            for g_i, s_idx in enumerate(group_seed_idxs):
                ck_single = [train_ckpts[int(s_idx)]]
                for m_i in range(group_size):
                    w_id = g_i * group_size + m_i
                    worker_tasks.append({
                        'worker_id': w_id,
                        'weights_path': live_weights_path,
                        'ckpt_paths': ck_single,
                        'min_steps': 1,
                        'max_episodes': 1,
                        'seq_len': args.seq_len,
                        'gamma': args.gamma,
                        'drop_penalty': drop_pen_val,
                        'gae_lambda': args.gae_lambda,
                        'temperature': args.temperature,
                        'max_rl_steps_ep': args.max_rl_steps_ep,
                        'wall_budget': args.wall_budget,
                        'solution_dir': str(REPO_ROOT),
                        'rng_seed': args.seed * 100003 + upd * 997 + w_id * 31 + m_i,
                    })
        else:
            rollout_eps = int(getattr(args, 'rollout_episodes', 0) or 0)
            if rollout_eps > 0:
                probs_s = (seed_weights / seed_weights.sum()) if sv_curr else None
                n_draw = min(rollout_eps, len(train_ckpts))
                s_idxs = list(rng_curr.choice(len(train_ckpts), size=n_draw, replace=False, p=probs_s))
                while len(s_idxs) < rollout_eps:
                    s_idxs.append(int(rng_curr.integers(0, len(train_ckpts))))
                worker_tasks = [
                    {
                        'worker_id': t_i,
                        'weights_path': live_weights_path,
                        'ckpt_paths': [train_ckpts[int(si)]],
                        'min_steps': 1,
                        'max_episodes': 1,
                        'seq_len': args.seq_len,
                        'gamma': args.gamma,
                        'drop_penalty': drop_pen_val,
                        'gae_lambda': args.gae_lambda,
                        'temperature': args.temperature,
                        'max_rl_steps_ep': args.max_rl_steps_ep,
                        'wall_budget': args.wall_budget,
                        'solution_dir': str(REPO_ROOT),
                        'rng_seed': args.seed * 100003 + upd * 997 + t_i,
                    }
                    for t_i, si in enumerate(s_idxs)
                ]
            elif sv_curr:
                probs_s = seed_weights / seed_weights.sum()
                per_w = min(len(train_ckpts), 8)
                worker_tasks = []
                for w_id in range(n_workers):
                    s_idxs = rng_curr.choice(len(train_ckpts), size=per_w, replace=False, p=probs_s)
                    worker_tasks.append({
                        'worker_id': w_id,
                        'weights_path': live_weights_path,
                        'ckpt_paths': [train_ckpts[int(si)] for si in s_idxs],
                        'min_steps': steps_per_worker,
                        'seq_len': args.seq_len,
                        'gamma': args.gamma,
                        'drop_penalty': drop_pen_val,
                        'gae_lambda': args.gae_lambda,
                        'temperature': args.temperature,
                        'max_rl_steps_ep': args.max_rl_steps_ep,
                        'wall_budget': args.wall_budget,
                        'solution_dir': str(REPO_ROOT),
                        'rng_seed': args.seed * 100003 + upd * 997 + w_id,
                    })
            else:
                worker_tasks = [
                    {
                        'worker_id': w_id,
                        'weights_path': live_weights_path,
                        'ckpt_paths': train_ckpts,
                        'min_steps': steps_per_worker,
                        'seq_len': args.seq_len,
                        'gamma': args.gamma,
                        'drop_penalty': drop_pen_val,
                        'gae_lambda': args.gae_lambda,
                        'temperature': args.temperature,
                        'max_rl_steps_ep': args.max_rl_steps_ep,
                        'wall_budget': args.wall_budget,
                        'solution_dir': str(REPO_ROOT),
                        'rng_seed': args.seed * 100003 + upd * 997 + w_id,
                    }
                    for w_id in range(n_workers)
                ]

        subproc_merged: Optional[Dict[str, np.ndarray]] = None
        ep_returns_all: List[float] = []
        ep_ckpt_wins_all: List[Tuple[str, int]] = []
        w_outs: List[Dict[str, Any]] = []
        subproc_group_stats: List[List[Any]] = []
        subproc_ev: Optional[float] = None
        in_warmup_pre = (not warmup_done) and (upd <= args.critic_warmup_updates)
        if n_workers > 1:
            max_tpc = 4 if len(worker_tasks) > n_workers else 1
            subproc_merged, rmeta = _run_rollouts_subprocess(
                worker_tasks,
                num_workers=n_workers,
                max_tasks_per_child=max_tpc,
                out_dir=out_dir,
                grpo_group_size=group_size,
                grpo_outcome_blend=float(getattr(args, 'grpo_outcome_blend', 0.80)),
                grpo_drop_penalty=float(getattr(args, 'grpo_drop_penalty', 0.25)),
                grpo_len_norm=grpo_ln_val,
                in_warmup=in_warmup_pre,
            )
            ep_n = int(rmeta['episodes'])
            ep_wins = int(rmeta['wins'])
            ep_deaths = int(rmeta['deaths'])
            ep_drops = int(rmeta['drops'])
            ep_errs = int(rmeta['errors'])
            batch_steps = int(rmeta['total_steps'])
            ep_returns_all = [float(x) for x in rmeta.get('ep_returns', ())]
            ep_ckpt_wins_all = [(str(cp), int(wf)) for cp, wf in rmeta.get('ep_ckpt_wins', ())]
            subproc_group_stats = list(rmeta.get('group_stats', ()))
            subproc_ev = float(rmeta.get('all_ev', 0.0))
            if ep_errs > 0:
                print(f"  [PPO upd {upd}] ERROR SAMPLES ({ep_errs} total): {rmeta.get('error_samples', [])[:3]}", flush=True)
            batches = [subproc_merged] if subproc_merged is not None else []
        else:
            w_outs = [rollout_worker_batch(t) for t in worker_tasks]
            batches = [o['batch'] for o in w_outs if o['batch'] is not None]
            ep_n = sum(o['episodes'] for o in w_outs)
            ep_wins = sum(o['wins'] for o in w_outs)
            ep_deaths = sum(o['deaths'] for o in w_outs)
            ep_drops = sum(o['drops'] for o in w_outs)
            ep_errs = sum(o['errors'] for o in w_outs)
            ep_returns_all = [float(r) for o in w_outs for r in o['ep_returns']]
            ep_ckpt_wins_all = [(str(cp), int(wf)) for o in w_outs for cp, wf in o.get('ep_ckpt_wins', ())]
            if ep_errs > 0:
                samples = [s for o in w_outs for s in o.get('error_samples', [])][:3]
                print(f'  [PPO upd {upd}] ERROR SAMPLES ({ep_errs} total): {samples}', flush=True)
            batch_steps = sum(o['total_steps'] for o in w_outs)

        t_roll = time.monotonic() - t_upd
        total_rl_steps += batch_steps

        if batch_steps == 0:
            print(f'[PPO upd {upd}] WARNING: 0 valid rollout transitions collected (errs={ep_errs}); skipping', flush=True)
            continue

        # Apply GRPO paired within-seed centering + update support-vector curriculum weights
        sv_splits = 0
        active_batches: List[Dict[str, np.ndarray]] = []
        if group_size > 1:
            if subproc_group_stats:
                for g_i, s_idx in enumerate(group_seed_idxs):
                    if g_i < len(subproc_group_stats):
                        is_split, p_win = bool(subproc_group_stats[g_i][0]), float(subproc_group_stats[g_i][1])
                    else:
                        is_split, p_win = False, 0.5
                    if is_split:
                        sv_splits += 1
                    p_ema = 0.6 * p_win + 0.4 * float(seed_p_ema[s_idx])
                    seed_p_ema[s_idx] = p_ema
                    if is_split:
                        seed_weights[s_idx] = 1.5 + 4.0 * p_ema * (1.0 - p_ema)
                    else:
                        seed_weights[s_idx] = max(0.25, 0.25 + 2.0 * p_ema * (1.0 - p_ema))
                active_batches = batches
            else:
                for g_i, s_idx in enumerate(group_seed_idxs):
                    g_outs = w_outs[g_i * group_size:(g_i + 1) * group_size]
                    is_split, p_win = _apply_grpo_group_advantages(
                        g_outs,
                        outcome_blend=float(getattr(args, 'grpo_outcome_blend', 0.80)),
                        drop_penalty=float(getattr(args, 'grpo_drop_penalty', 0.25)),
                        length_norm=grpo_ln_val,
                    )
                    if is_split:
                        sv_splits += 1
                        for o in g_outs:
                            if o.get('batch') is not None and o.get('errors', 0) == 0 and o.get('episodes', 0) > 0:
                                active_batches.append(o['batch'])
                    p_ema = 0.6 * p_win + 0.4 * float(seed_p_ema[s_idx])
                    seed_p_ema[s_idx] = p_ema
                    if is_split:
                        seed_weights[s_idx] = 1.5 + 4.0 * p_ema * (1.0 - p_ema)
                    else:
                        seed_weights[s_idx] = max(0.25, 0.25 + 2.0 * p_ema * (1.0 - p_ema))
        elif sv_curr:
            for cp_str, w_flag in ep_ckpt_wins_all:
                si = ckpt_to_idx.get(cp_str)
                if si is not None:
                    p_ema = 0.5 * float(w_flag) + 0.5 * float(seed_p_ema[si])
                    seed_p_ema[si] = p_ema
                    seed_weights[si] = 0.5 + 3.0 * p_ema * (1.0 - p_ema)

        # Check critic warmup phase transition before selecting active split batches
        if subproc_ev is not None:
            ev = subproc_ev
        elif batches:
            merged_all = {
                k: np.concatenate([b[k] for b in batches], axis=0)
                for k in batches[0].keys()
            }
            valid_flat = merged_all['valid'].reshape(-1)
            old_v_flat = merged_all['old_values'].reshape(-1)[valid_flat]
            ret_flat = merged_all['returns'].reshape(-1)[valid_flat]
            ev = _explained_variance(ret_flat, old_v_flat)
        else:
            ev = 0.0

        in_warmup = (not warmup_done) and (upd <= args.critic_warmup_updates)
        if in_warmup and upd >= min(5, args.critic_warmup_updates) and ev >= args.warmup_ev_target:
            warmup_done = True
            in_warmup = False
            print(f'[PPO upd {upd}] Critic warmup reached EV={ev:.3f} >= {args.warmup_ev_target}; unlocking actor!', flush=True)

        # In GRPO actor updates, train strictly on split ("support-vector") groups so non-split
        # zero-advantage groups neither waste CPU learner time nor dilute pi_loss vs kl_bc/ent.
        if group_size > 1 and not in_warmup:
            train_batches = active_batches
        else:
            train_batches = batches

        merged = (
            {k: np.concatenate([b[k] for b in train_batches], axis=0) for k in train_batches[0].keys()}
            if train_batches else None
        )
        active_steps = int(merged['valid'].sum()) if merged is not None else 0
        adv_mean_logged = 0.0

        # Normalize advantages across valid transitions (for standard PPO; GRPO already group-normalized!)
        if merged is not None:
            if group_size <= 1:
                adv_arr = merged['advantages'].copy()
                adv_valid = adv_arr[merged['valid']]
                adv_mean = float(adv_valid.mean())
                adv_std = float(adv_valid.std()) + 1e-8
                adv_arr = (adv_arr - adv_mean) / adv_std
                merged['advantages'] = adv_arr
                adv_mean_logged = 0.0
            else:
                # Re-scale only across active non-zero split transitions while preserving exact 0 on shared prefixes
                adv_arr = merged['advantages']
                nz = merged['valid'] & (np.abs(adv_arr) > 1e-7)
                if np.any(nz):
                    nz_std = float(adv_arr[nz].std()) + 1e-8
                    merged['advantages'] = np.where(nz, adv_arr / nz_std, 0.0).astype(np.float32)
                    adv_mean_logged = float(merged['advantages'][nz].mean())

        # Anneal KL-to-BC coefficient & PPO learning rate
        if not in_warmup:
            ppo_updates_done += 1
            frac = min(1.0, (ppo_updates_done - 1) / max(1, total_ppo_updates))
            kl_bc_coef = args.kl_bc_start + (args.kl_bc_end - args.kl_bc_start) * frac
            lr_now = args.ppo_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in ppo_opt.param_groups:
                pg['lr'] = lr_now
        else:
            kl_bc_coef = args.kl_bc_start
            lr_now = args.critic_warmup_lr

        # 2. GPU/CPU learner update over sequence chunks
        t_opt = time.monotonic()
        pi_losses, vf_losses, ent_vals, kl_bc_vals, approx_kls = [], [], [], [], []
        early_stop_kl = False

        if merged is not None and active_steps > 0:
            model.train()
            n_chunks = merged['grids'].shape[0]
            seq_len_b = merged['grids'].shape[1]
            mb_size = max(1, min(args.minibatch_chunks, n_chunks))
            rng_opt = np.random.default_rng(args.seed + upd)

            # Precompute frozen bc_anchor log-probs ONCE per update (eliminates (n_epochs-1)x redundant forward passes!)
            has_h_resets = 'h_resets' in merged
            bc_lp_all: Optional[torch.Tensor] = None
            if not in_warmup and kl_bc_coef > 0.0:
                bc_lp_all = torch.empty((n_chunks, seq_len_b, NUM_ACTIONS), dtype=torch.float32)
                bc_bs = max(mb_size, min(128, n_chunks))
                with torch.no_grad():
                    for s0 in range(0, n_chunks, bc_bs):
                        s1 = min(n_chunks, s0 + bc_bs)
                        gb = torch.from_numpy(merged['grids'][s0:s1]).to(device=device, dtype=torch.float32)
                        vb = torch.from_numpy(merged['vecs'][s0:s1]).to(device)
                        mb_m = torch.from_numpy(merged['masks'][s0:s1]).to(device)
                        hb0 = torch.from_numpy(merged['h0s'][s0:s1]).to(device)
                        db = torch.from_numpy(merged['dones'][s0:s1]).to(device)
                        hrb = torch.from_numpy(merged['h_resets'][s0:s1]).to(device) if has_h_resets else None
                        if use_amp:
                            with torch.autocast(device.type, dtype=torch.bfloat16):
                                bc_lo, _, _ = bc_anchor.forward_seq(gb, vb, h0=hb0, action_masks=mb_m, dones=db, h_resets=hrb)
                        else:
                            bc_lo, _, _ = bc_anchor.forward_seq(gb, vb, h0=hb0, action_masks=mb_m, dones=db, h_resets=hrb)
                        bc_lp_all[s0:s1] = F.log_softmax(bc_lo.float(), dim=-1).cpu()

            n_epochs = args.critic_warmup_epochs if in_warmup else args.ppo_epochs
            roll_temp = float(args.temperature)
            for _ep in range(n_epochs):
                perm = rng_opt.permutation(n_chunks)
                for s0 in range(0, n_chunks, mb_size):
                    idx = perm[s0:s0 + mb_size]
                    g = torch.from_numpy(merged['grids'][idx]).to(device=device, dtype=torch.float32)
                    v = torch.from_numpy(merged['vecs'][idx]).to(device)
                    m = torch.from_numpy(merged['masks'][idx]).to(device)
                    h0 = torch.from_numpy(merged['h0s'][idx]).to(device)
                    a = torch.from_numpy(merged['actions'][idx]).to(device)
                    old_lp = torch.from_numpy(merged['old_log_probs'][idx]).to(device)
                    old_val = torch.from_numpy(merged['old_values'][idx]).to(device)
                    adv = torch.from_numpy(merged['advantages'][idx]).to(device)
                    ret = torch.from_numpy(merged['returns'][idx]).to(device)
                    dones = torch.from_numpy(merged['dones'][idx]).to(device)
                    h_resets = torch.from_numpy(merged['h_resets'][idx]).to(device) if has_h_resets else None
                    valid = torch.from_numpy(merged['valid'][idx]).to(device)
                    v_f = valid.float()
                    v_den = v_f.sum().clamp_min(1.0)

                    if use_amp:
                        with torch.autocast(device.type, dtype=torch.bfloat16):
                            logits, values, _ = model.forward_seq(g, v, h0=h0, action_masks=m, dones=dones, h_resets=h_resets)
                    else:
                        logits, values, _ = model.forward_seq(g, v, h0=h0, action_masks=m, dones=dones, h_resets=h_resets)

                    # Clipped value loss
                    v_pred_clip = old_val + torch.clamp(values - old_val, -args.vf_clip, args.vf_clip)
                    vf_l1 = (values - ret) ** 2
                    vf_l2 = (v_pred_clip - ret) ** 2
                    vf_loss = 0.5 * (torch.maximum(vf_l1, vf_l2) * v_f).sum() / v_den

                    if in_warmup:
                        loss = vf_loss
                        critic_opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(critic_params, args.max_grad_norm)
                        critic_opt.step()
                        vf_losses.append(float(vf_loss.item()))
                        continue

                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = torch.where(m, log_probs.exp(), torch.zeros_like(log_probs))
                    if roll_temp != 1.0 and roll_temp > 0.0:
                        scaled_logits = torch.where(m, logits / roll_temp, torch.full_like(logits, -1e9))
                        samp_log_probs = F.log_softmax(scaled_logits, dim=-1)
                    else:
                        samp_log_probs = log_probs
                    new_lp = samp_log_probs.gather(-1, a.unsqueeze(-1)).squeeze(-1)

                    log_ratio = new_lp - old_lp
                    ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                    pi_loss = -(torch.minimum(surr1, surr2) * v_f).sum() / v_den

                    # Masked entropy
                    ent = -(probs * torch.where(m, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)
                    ent_mean = (ent * v_f).sum() / v_den

                    # Exact masked KL(pi_theta || pi_BC) using precomputed frozen bc_lp_all
                    if bc_lp_all is not None:
                        bc_log_probs = bc_lp_all[idx].to(device=device)
                        kl_bc_per = (probs * torch.where(m, log_probs - bc_log_probs, torch.zeros_like(log_probs))).sum(dim=-1)
                        kl_bc_mean = (kl_bc_per * v_f).sum() / v_den
                    else:
                        kl_bc_mean = torch.zeros((), dtype=logits.dtype, device=device)

                    loss = pi_loss + args.vf_coef * vf_loss - args.ent_coef * ent_mean + kl_bc_coef * kl_bc_mean

                    ppo_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    ppo_opt.step()

                    if ema_model is not None:
                        ema_steps += 1
                        d_ema = min(ema_decay, float(ema_steps + 1) / float(ema_steps + 15))
                        with torch.no_grad():
                            for p_ema, p_live in zip(ema_model.parameters(), model.parameters()):
                                p_ema.mul_(d_ema).add_(p_live, alpha=1.0 - d_ema)
                            for b_ema, b_live in zip(ema_model.buffers(), model.buffers()):
                                b_ema.copy_(b_live)

                    with torch.no_grad():
                        approx_kl = (((ratio - 1.0) - log_ratio) * v_f).sum() / v_den
                        pi_losses.append(float(pi_loss.item()))
                        vf_losses.append(float(vf_loss.item()))
                        ent_vals.append(float(ent_mean.item()))
                        kl_bc_vals.append(float(kl_bc_mean.item()))
                        approx_kls.append(float(approx_kl.item()))

                if not in_warmup and approx_kls and float(np.mean(approx_kls[-max(1, n_chunks // mb_size):])) > args.target_kl:
                    early_stop_kl = True
                    break

        t_opt_s = time.monotonic() - t_opt
        mean_ret = float(np.mean(ep_returns_all)) if ep_returns_all else 0.0
        row = {
            'upd': upd,
            'phase': 'warmup' if in_warmup else 'ppo',
            'total_steps': total_rl_steps,
            'batch_steps': batch_steps,
            'active_steps': active_steps,
            'adv_mean': round(adv_mean_logged, 4),
            'episodes': ep_n,
            'train_conv_pct': round(100.0 * ep_wins / max(1, ep_n), 2),
            'wins': ep_wins,
            'deaths': ep_deaths,
            'drops': ep_drops,
            'errors': ep_errs,
            'mean_ret': round(mean_ret, 4),
            'ev': round(ev, 4),
            'pi_loss': round(float(np.mean(pi_losses)), 5) if pi_losses else 0.0,
            'vf_loss': round(float(np.mean(vf_losses)), 5) if vf_losses else 0.0,
            'ent': round(float(np.mean(ent_vals)), 4) if ent_vals else 0.0,
            'kl_bc': round(float(np.mean(kl_bc_vals)), 4) if kl_bc_vals else 0.0,
            'kl_bc_coef': round(kl_bc_coef, 4),
            'approx_kl': round(float(np.mean(approx_kls)), 5) if approx_kls else 0.0,
            'early_stop_kl': early_stop_kl,
            'lr': round(lr_now, 7),
            'roll_s': round(t_roll, 2),
            'opt_s': round(t_opt_s, 2),
            'sv_splits': sv_splits,
            'n_groups': n_groups,
        }
        sv_tag = f' sv={sv_splits}/{n_groups} act={active_steps} am={adv_mean_logged:+.2f}' if group_size > 1 else ''
        print(
            f"[PPO upd {upd:04d} {row['phase']:6s}] steps={total_rl_steps} eps={ep_n} "
            f"tr_conv={row['train_conv_pct']:.1f}% (d={ep_deaths} dr={ep_drops}){sv_tag} err={ep_errs} ret={row['mean_ret']:+.3f} "
            f"EV={row['ev']:.3f} vf={row['vf_loss']:.4f} ent={row['ent']:.3f} "
            f"kl_bc={row['kl_bc']:.3f}({kl_bc_coef:.3f}) roll={t_roll:.1f}s opt={t_opt_s:.2f}s",
            flush=True,
        )

        # Periodic pure-NumPy greedy val_4_1 eval in a 100% isolated PyTorch-free subprocess
        should_eval = (
            bool(val_ckpts)
            and (
                (args.eval_every_steps > 0 and total_rl_steps - last_eval_steps >= args.eval_every_steps)
                or upd == args.total_updates
            )
        )
        if should_eval:
            last_eval_steps = total_rl_steps
            eval_model = ema_model if (ema_model is not None and ema_steps > 0) else model
            eval_w_path = out_dir / '_eval_weights.npz'
            eval_model.export_to_numpy_npz(eval_w_path)
            ev_res = _run_eval_subprocess(
                eval_w_path,
                val_ckpt_dir=args.val_ckpt_dir,
                eval_workers=args.eval_workers,
                wall_budget=max(240.0, args.wall_budget),
                eval_limit=args.eval_limit,
                eval_temp=args.eval_temp,
            )
            row['val_eval'] = ev_res
            tag_eval = 'EMA' if (ema_model is not None and ema_steps > 0) else 'LIVE'
            print(
                f"  [VAL EVAL {tag_eval} @ steps={total_rl_steps}] conv={ev_res['conv_pct']:.2f}% "
                f"({ev_res['wins']}/{ev_res['n']} d={ev_res['deaths']} dr={ev_res['drops_or_timeouts']}) "
                f"err={ev_res['errors']} wall={ev_res['wall_s']}s",
                flush=True,
            )
            if ev_res['errors'] <= 5 and ev_res['conv_pct'] > best_val_conv:
                best_val_conv = ev_res['conv_pct']
                eval_model.export_to_numpy_npz(out_dir / 'best_val.npz')
                torch.save({'model': eval_model.state_dict(), 'live_model': model.state_dict(), 'upd': upd, 'val': ev_res}, out_dir / 'best_val.pt')

        with metrics_path.open('a') as f:
            f.write(json.dumps(row) + '\n')

        if upd % max(1, args.save_every_updates) == 0 or upd == args.total_updates:
            model.export_to_numpy_npz(out_dir / 'latest.npz')
            torch.save({'model': model.state_dict(), 'upd': upd, 'total_steps': total_rl_steps}, out_dir / 'latest.pt')
            if ema_model is not None:
                ema_model.export_to_numpy_npz(out_dir / 'ema_latest.npz')
                torch.save({'model': ema_model.state_dict(), 'upd': upd, 'total_steps': total_rl_steps}, out_dir / 'ema_latest.pt')


def main() -> None:
    ap = argparse.ArgumentParser(description='Sokoban 4:1 Combat RL (BC -> KL-Anchored Online PPO)')
    ap.add_argument('--mode', choices=('train-bc', 'eval', 'train-ppo', 'collect-rollouts'), required=True)
    ap.add_argument('--device', default='auto', help='auto | cuda | mps | cpu')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out-dir', default='/tmp/soko41_rl_run')
    ap.add_argument('--rollout-spec', default='', help='Internal JSON task spec for --mode collect-rollouts')
    ap.add_argument('--rollout-out', default='', help='Internal output path prefix for --mode collect-rollouts')

    # Data & checkpoint directories
    ap.add_argument('--bc-dir', default='', help='Directory of train bc_s*.npz files')
    ap.add_argument('--bc-val-dir', default='', help='Optional disjoint directory of val bc_s*.npz files')
    ap.add_argument('--bc-shards', type=int, default=1, help='Number of streaming shards per epoch to bound RAM')
    ap.add_argument('--amp', action='store_true', help='Use mixed-precision autocast on CUDA/MPS')
    ap.add_argument('--train-ckpt-dir', default='', help='Directory of disjoint train ckpt_4_1_s*.npz')
    ap.add_argument('--val-ckpt-dir', default='', help='Directory of disjoint val ckpt_4_1_s*.npz')
    ap.add_argument('--weights-npz', default='', help='Weights .npz for --mode eval (omit for Pkg34 baseline)')
    ap.add_argument('--init-bc-weights', default='', help='BC .npz or .pt to warm-start PPO + BC KL anchor')
    ap.add_argument('--resume-model', default='', help='Optional PPO .pt or .npz to initialize live actor+critic while keeping BC anchor frozen')

    # BC hyperparameters
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--seq-len', type=int, default=32)
    ap.add_argument('--bc-lr', type=float, default=1e-3)
    ap.add_argument('--bc-value-coef', type=float, default=0.25)
    ap.add_argument('--bc-win-weight', type=float, default=1.25)
    ap.add_argument('--bc-wait-weight', type=float, default=1.0, help='Loss weight multiplier on WAIT_SEARCH_1 transitions')
    ap.add_argument('--bc-wins-only', action='store_true', help='Train BC only on winning Pkg34 trajectories')
    ap.add_argument('--bc-filter-ghost', action='store_true', help='Zero actor loss on non-combat ghost frames')
    ap.add_argument('--bc-class-balance', action='store_true', help='Upweight rare high-leverage combat/survival actions')
    ap.add_argument('--bc-prev-act-corrupt', type=float, default=0.0, help='Prob of corrupting vec[62] prev_action per step')
    ap.add_argument('--bc-h-reset-p', type=float, default=0.0, help='Per-step GRU hidden reset dropout prob in BC')
    ap.add_argument('--bc-label-smoothing', type=float, default=0.0, help='Cross-entropy label smoothing for BC')
    ap.add_argument('--bc-d4-aug', action='store_true', default=True, help='Enable 8-fold D4 symmetry augmentation in BC')
    ap.add_argument('--no-bc-d4-aug', dest='bc_d4_aug', action='store_false', help='Disable D4 symmetry augmentation in BC')

    # PPO hyperparameters
    ap.add_argument('--total-updates', type=int, default=500)
    ap.add_argument('--critic-warmup-updates', type=int, default=20)
    ap.add_argument('--critic-warmup-epochs', type=int, default=4)
    ap.add_argument('--critic-warmup-lr', type=float, default=1e-3)
    ap.add_argument('--warmup-ev-target', type=float, default=0.45)
    ap.add_argument('--num-workers', type=int, default=8)
    ap.add_argument('--torch-threads', type=int, default=0, help='CPU PyTorch intra-op threads (0 = auto)')
    ap.add_argument('--rollout-steps', type=int, default=6144)
    ap.add_argument('--rollout-episodes', type=int, default=0, help='If >0, dispatch this many single-episode load-balanced tasks per update')
    ap.add_argument('--minibatch-chunks', type=int, default=32)
    ap.add_argument('--ppo-epochs', type=int, default=4)
    ap.add_argument('--ppo-lr', type=float, default=1.5e-4)
    ap.add_argument('--clip-eps', type=float, default=0.15)
    ap.add_argument('--vf-clip', type=float, default=0.2)
    ap.add_argument('--vf-coef', type=float, default=0.5)
    ap.add_argument('--ent-coef', type=float, default=0.005)
    ap.add_argument('--kl-bc-start', type=float, default=0.10)
    ap.add_argument('--kl-bc-end', type=float, default=0.01)
    ap.add_argument('--target-kl', type=float, default=0.03)
    ap.add_argument('--max-grad-norm', type=float, default=0.5)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--drop-penalty', type=float, default=0.10, help='Terminal reward penalty for drop/timeout in Soko41RewardTracker')
    ap.add_argument('--gae-lambda', type=float, default=0.95)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--grpo-group-size', type=int, default=1, help='>1 enables paired same-seed RLOO/GRPO + support-vector seed curriculum')
    ap.add_argument('--grpo-groups', type=int, default=0, help='Number of unique seeds per GRPO update (0 = num_workers // grpo_group_size)')
    ap.add_argument('--grpo-outcome-blend', type=float, default=0.80, help='Weight of exact group RLOO win/death/drop contrast vs GAE in GRPO')
    ap.add_argument('--grpo-drop-penalty', type=float, default=0.25, help='Extra negative outcome score for drops on mixed GRPO groups (clamped < 1/(K-2))')
    ap.add_argument('--grpo-len-norm', action='store_true', default=True, help='Length-normalize RLOO advantages (1/T_i) to eliminate episode-length bias')
    ap.add_argument('--no-grpo-len-norm', dest='grpo_len_norm', action='store_false', help='Disable length-normalized RLOO')
    ap.add_argument('--ema-decay', type=float, default=0.0, help='>0 enables warmup Polyak EMA weights for lower-variance evaluation and saving')
    ap.add_argument('--sv-curriculum', action='store_true', help='Upweight 50/50 support-vector boundary seeds in standard GAE PPO')
    ap.add_argument('--max-rl-steps-ep', type=int, default=2500)
    ap.add_argument('--save-every-updates', type=int, default=10)

    # Eval settings
    ap.add_argument('--eval-workers', type=int, default=8)
    ap.add_argument('--eval-every-steps', type=int, default=250000)
    ap.add_argument('--eval-limit', type=int, default=0)
    ap.add_argument('--eval-temp', type=float, default=0.0, help='0.0 = greedy argmax; >0 = low-temp sampling')
    ap.add_argument('--wall-budget', type=float, default=120.0)
    args = ap.parse_args()

    if args.mode == 'train-bc':
        train_bc(args)
    elif args.mode == 'train-ppo':
        train_ppo(args)
    elif args.mode == 'collect-rollouts':
        collect_rollouts_cli(args.rollout_spec, args.rollout_out)
    elif args.mode == 'eval':
        ckpts = _list_ckpts(args.val_ckpt_dir, limit=args.eval_limit)
        if not ckpts:
            raise FileNotFoundError(f'No ckpt_4_1_s*.npz in {args.val_ckpt_dir}')
        if args.weights_npz:
            with np.load(args.weights_npz, allow_pickle=False) as wz:
                w = {k: wz[k] for k in wz.files}
            res = evaluate_on_checkpoints(
                ckpts, weights=w, enable_rl=True, workers=args.eval_workers,
                wall_budget=args.wall_budget, temperature=args.eval_temp,
            )
        else:
            res = evaluate_on_checkpoints(ckpts, weights=None, enable_rl=False, workers=args.eval_workers, wall_budget=args.wall_budget)
        print(json.dumps(res, indent=2), flush=True)


if __name__ == '__main__':
    main()
