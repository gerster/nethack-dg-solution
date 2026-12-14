#!/usr/bin/env python3
"""Direct Full-Episode Paired Pre-Sokoban Tactical Combat RL (E2E GRPO/PPO on MPS GPU).

Optimizes the EXACT Pre-Sokoban objective (`enter Sokoban 4:4` vs `die Pre-Sokoban`) directly
against cached Pkg34 baselines on the exact same seeds from `bench/mac_v4_train_gen` (5,800 train,
200 held-out paired live dev eval), eliminating all 50-turn proxy horizon mismatch!

Zero top-level `torch` or `autoascend` imports so macOS ProcessPoolExecutor(max_tasks_per_child=1)
stays fast and 100% crash-free.
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execvpe(sys.executable, [sys.executable, *sys.argv], dict(os.environ, PYTHONHASHSEED='0'))

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
NETHACK_ROOT = REPO_ROOT.parent
if str(REPO_ROOT / 'scripts' / 'tactical_value') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'scripts' / 'tactical_value'))


def load_pkg34_cache(cache_dir: Path) -> Dict[int, Dict[str, Any]]:
    cache: Dict[int, Dict[str, Any]] = {}
    for p in sorted(glob.glob(str(cache_dir / 'prize-game-*.json'))):
        r = json.loads(Path(p).read_text())
        s = int(r['seed'])
        cache[s] = {
            'entered_soko': bool(r.get('entered_soko', False)),
            'prayer_failed': bool(r.get('prayer_failed', False)),
            'steps': int(r.get('steps', 0) or 0),
            'cause': str(r.get('cause_of_death', '') or ''),
        }
    return cache


def run_e2e_batch(
    seeds: List[int],
    *,
    weights_path: str,
    K: int,
    deterministic: bool,
    mix_eps: float,
    parallel: int,
    record_encounters: bool,
    rng_offset: int,
    allow_stairs: bool = False,
    allow_elbereth: bool = False,
    executor: Optional[ProcessPoolExecutor] = None,
    pkg_cache: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], float, int]:
    from presoko_combat_e2e_worker import run_e2e_presoko_episode

    tasks = []
    for s in seeds:
        pkg = pkg_cache.get(int(s)) if pkg_cache is not None else None
        for k_i in range(K):
            t: Dict[str, Any] = {
                'seed': int(s),
                'weights_path': weights_path,
                'deterministic': deterministic,
                'temperature': 1.0,
                'mix_eps': (0.0 if (deterministic or (K > 1 and k_i == 0)) else mix_eps),
                'rng_seed': int(s) * 1009 + k_i * 37 + rng_offset,
                'record_encounters': record_encounters,
                'allow_stairs': allow_stairs,
                'allow_elbereth': allow_elbereth,
                'max_steps': 200000,
                'wall_budget': 180.0,
            }
            if pkg is not None and record_encounters:
                t['pkg_entered_soko'] = bool(pkg['entered_soko'])
                t['pkg_prayer_failed'] = bool(pkg['prayer_failed'])
            tasks.append(t)

    # LPT scheduling (longest Pkg34 episodes first) eliminates tail-straggler idle cores
    if pkg_cache is not None and len(tasks) > parallel:
        tasks.sort(key=lambda t: int((pkg_cache.get(t['seed']) or {}).get('steps', 0)), reverse=True)

    t0 = time.monotonic()
    results: List[Dict[str, Any]] = []
    errs = 0

    def _run_on(ex: ProcessPoolExecutor) -> None:
        nonlocal errs
        futs = [ex.submit(run_e2e_presoko_episode, t) for t in tasks]
        for idx_done, fut in enumerate(as_completed(futs), 1):
            try:
                res = fut.result()
            except Exception:
                errs += 1
                continue
            if res.get('error'):
                errs += 1
            results.append(res)
            if idx_done % 50 == 0 or idx_done == len(tasks):
                print(f'    [e2e {idx_done}/{len(tasks)}] elapsed={time.monotonic()-t0:.1f}s err={errs}', flush=True)

    if executor is not None:
        _run_on(executor)
    else:
        mp_ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers=parallel, max_tasks_per_child=32, mp_context=mp_ctx) as ex:
            _run_on(ex)
    return results, round(time.monotonic() - t0, 1), errs


def summarize_paired(results: List[Dict[str, Any]], pkg_cache: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    by_seed: Dict[int, List[Dict[str, Any]]] = {}
    for r in results:
        by_seed.setdefault(int(r['seed']), []).append(r)

    pkg_s_list, rl_s_list = [], []
    rescues, n_pkg_dead = 0.0, 0
    regress, n_pkg_live = 0.0, 0
    wands, elbs, stairs, heals, prays, ovs, rl_pfs = [], [], [], [], [], [], []
    for s, rs in by_seed.items():
        pkg_s = bool(pkg_cache[s]['entered_soko'])
        rl_rate = float(np.mean([1.0 if r['entered_soko'] else 0.0 for r in rs]))
        pkg_s_list.append(1.0 if pkg_s else 0.0)
        rl_s_list.append(rl_rate)
        if pkg_s:
            n_pkg_live += 1
            regress += (1.0 - rl_rate)
        else:
            n_pkg_dead += 1
            rescues += rl_rate
        wands.append(float(np.mean([r['wands_n'] for r in rs])))
        elbs.append(float(np.mean([r['elb_n'] for r in rs])))
        stairs.append(float(np.mean([r['stair_n'] for r in rs])))
        heals.append(float(np.mean([r['heal_n'] for r in rs])))
        prays.append(float(np.mean([r['pray_n'] for r in rs])))
        ovs.append(float(np.mean([r['n_ov'] for r in rs])))
        rl_pfs.append(float(np.mean([1.0 if (not r['entered_soko'] and r['prayer_failed']) else 0.0 for r in rs])))

    pkg_pct = 100.0 * float(np.mean(pkg_s_list)) if pkg_s_list else 0.0
    rl_pct = 100.0 * float(np.mean(rl_s_list)) if rl_s_list else 0.0
    return {
        'n_seeds': len(by_seed),
        'n_eps': len(results),
        'pkg_enter_pct': round(pkg_pct, 2),
        'rl_enter_pct': round(rl_pct, 2),
        'delta_pp': round(rl_pct - pkg_pct, 2),
        'rescues': round(rescues, 1),
        'n_pkg_dead': n_pkg_dead,
        'rescue_pct': round(100.0 * rescues / max(1, n_pkg_dead), 1),
        'regress': round(regress, 1),
        'n_pkg_live': n_pkg_live,
        'regress_pct': round(100.0 * regress / max(1, n_pkg_live), 1),
        'ov_per_ep': round(float(np.mean(ovs)), 2) if ovs else 0.0,
        'wand_per_ep': round(float(np.mean(wands)), 2) if wands else 0.0,
        'elb_per_ep': round(float(np.mean(elbs)), 2) if elbs else 0.0,
        'stair_per_ep': round(float(np.mean(stairs)), 2) if stairs else 0.0,
        'heal_per_ep': round(float(np.mean(heals)), 2) if heals else 0.0,
        'pray_per_ep': round(float(np.mean(prays)), 2) if prays else 0.0,
        'pf_pre_pct': round(100.0 * float(np.mean(rl_pfs)), 2) if rl_pfs else 0.0,
    }


def e2e_ppo_update(
    model,
    opt,
    results: List[Dict[str, Any]],
    pkg_cache: Dict[int, Dict[str, Any]],
    *,
    device,
    clip_eps: float = 0.20,
    ent_coef: float = 0.001,
    vf_coef: float = 0.3,
    ppo_epochs: int = 4,
    batch_size: int = 32,
    target_kl: float = 0.05,
) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from autoascend.presoko_combat_rl.actions import ACT_YIELD, NUM_ACTIONS
    from autoascend.presoko_combat_rl.features import GRID_CHANNELS, GRID_SIZE, VEC_DIM

    items = []
    for r in results:
        s = int(r['seed'])
        pkg = pkg_cache[s]
        pkg_s = bool(pkg['entered_soko'])
        pkg_steps = int(pkg['steps'])
        pkg_pf = bool(pkg['prayer_failed'])
        rl_s = bool(r['entered_soko'])
        rl_pf = bool(r['prayer_failed'])
        ret_ep = 1.0 if rl_s else -1.0

        for enc in r.get('encounters', ()):
            acts = enc['actions']
            L = len(acts)
            if L == 0:
                continue
            is_ov = (acts != ACT_YIELD)
            adv_v = np.zeros((L,), dtype=np.float32)

            if (not pkg_s) and rl_s:
                # FULL-EPISODE RESCUE (Pkg34 died pre-Soko, RL entered Sokoban 4:4!)
                near_pkg_death = (pkg_steps > 0 and enc['step_start'] <= pkg_steps + 2500 and enc['step_end'] >= pkg_steps - 2500)
                if near_pkg_death:
                    adv_v[is_ov] = 3.0
                    adv_v[~is_ov] = -0.25
                else:
                    adv_v[is_ov] = 1.5
                    adv_v[~is_ov] = 0.0
            elif pkg_s and (not rl_s):
                # FULL-EPISODE REGRESSION (Pkg34 entered 4:4, RL died pre-Soko!) — symmetric!
                if enc['is_tail']:
                    adv_v[is_ov] = -3.0
                    adv_v[~is_ov] = 0.25
                else:
                    adv_v[is_ov] = -1.5
                    adv_v[~is_ov] = 0.0
            elif (not pkg_s) and (not rl_s):
                # BOTH DIED: ONLY gently penalize DEFER on final fatal encounter when an active override was legal & unused!
                if enc['is_last']:
                    has_alt = np.any(enc['masks'][:, :ACT_YIELD] > 0, axis=-1)
                    adv_v[(~is_ov) & has_alt] = -0.50
                else:
                    continue
            else:
                # BOTH ENTERED 4:4: zero noise on ties; mild handoff PF shaping only
                if (not rl_pf) and pkg_pf:
                    adv_v[is_ov] = 0.35
                elif rl_pf and (not pkg_pf):
                    adv_v[is_ov] = -0.35
                else:
                    continue

            if not np.any(np.abs(adv_v) > 1e-6):
                continue
            items.append((enc['grids'], enc['vecs'], enc['masks'], acts, enc['logps'], adv_v, ret_ep))

    if not items:
        return {'n_seqs': 0, 'n_steps': 0, 'ent': 0.0, 'approx_kl': 0.0, 'clip_frac': 0.0}

    rng = np.random.default_rng()
    model.train()
    stats = {'pi_loss': 0.0, 'vf_loss': 0.0, 'ent': 0.0, 'approx_kl': 0.0, 'clip_frac': 0.0, 'n_b': 0}
    stop_early = False

    for _ in range(ppo_epochs):
        if stop_early:
            break
        perm = rng.permutation(len(items))
        for start in range(0, len(items), batch_size):
            batch = [items[i] for i in perm[start:start + batch_size]]
            B = len(batch)
            T = max(len(x[3]) for x in batch)
            n_valid = sum(len(x[3]) for x in batch)
            g_flat_np = np.empty((n_valid, GRID_CHANNELS, GRID_SIZE, GRID_SIZE), dtype=np.float16)
            v_flat_np = np.empty((n_valid, VEC_DIM), dtype=np.float32)
            v_idx_np = np.empty((n_valid,), dtype=np.int64)
            m_np = np.zeros((B, T, NUM_ACTIONS), dtype=np.uint8)
            a_np = np.zeros((B, T), dtype=np.int64)
            olp_np = np.zeros((B, T), dtype=np.float32)
            adv_np = np.zeros((B, T), dtype=np.float32)
            ret_np = np.zeros((B, T), dtype=np.float32)
            val_np = np.zeros((B, T), dtype=np.float32)
            pos = 0
            for bi, (gi, vi, mi, ai, olpi, adv_v, ret_e) in enumerate(batch):
                L = len(ai)
                g_flat_np[pos:pos + L] = gi if gi.dtype == np.float16 else gi.astype(np.float16)
                v_flat_np[pos:pos + L] = vi
                v_idx_np[pos:pos + L] = np.arange(bi * T, bi * T + L, dtype=np.int64)
                pos += L
                m_np[bi, :L] = mi
                a_np[bi, :L] = ai
                olp_np[bi, :L] = olpi
                adv_np[bi, :L] = adv_v
                ret_np[bi, :L] = ret_e
                val_np[bi, :L] = 1.0

            g_flat_t = torch.from_numpy(g_flat_np).to(device)
            v_flat_t = torch.from_numpy(v_flat_np).to(device)
            v_idx_t = torch.from_numpy(v_idx_np).to(device)
            m_t = torch.from_numpy(m_np).bool().to(device)
            a_t = torch.from_numpy(a_np).to(device)
            olp_t = torch.from_numpy(olp_np).to(device)
            adv_t = torch.from_numpy(adv_np).to(device)
            ret_t = torch.from_numpy(ret_np).to(device)
            valid = torch.from_numpy(val_np).to(device)

            logits, vals, _ = model.forward_packed_sequence(g_flat_t, v_flat_t, v_idx_t, B, T, m_t)
            logp_all = F.log_softmax(logits, dim=-1)
            probs = torch.exp(logp_all) * m_t.float()
            logp_a = logp_all.gather(-1, a_t.unsqueeze(-1)).squeeze(-1)

            log_ratio = torch.clamp(logp_a - olp_t, -10.0, 10.0)
            ratio = torch.exp(log_ratio)
            s1 = ratio * adv_t
            s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            denom = valid.sum().clamp(min=1.0)
            pi_loss = -(torch.minimum(s1, s2) * valid).sum() / denom
            vf_loss = (((vals - ret_t) ** 2) * valid).sum() / denom
            ent = (-(probs * torch.where(m_t, logp_all, torch.zeros_like(logp_all))).sum(dim=-1) * valid).sum() / denom
            akl_t = (((ratio - 1.0) - log_ratio) * valid).sum() / denom
            clip_t = (((ratio - 1.0).abs() > clip_eps).float() * valid).sum() / denom

            loss = pi_loss + vf_coef * vf_loss - ent_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            # Single GPU->CPU sync for all 5 scalar metrics (replaces 6 separate .item() stalls/minibatch)
            m_pi, m_vf, m_ent, akl, clip_f = torch.stack((pi_loss, vf_loss, ent, akl_t, clip_t)).detach().cpu().tolist()
            stats['pi_loss'] += float(m_pi)
            stats['vf_loss'] += float(m_vf)
            stats['ent'] += float(m_ent)
            stats['approx_kl'] += float(akl)
            stats['clip_frac'] += float(clip_f)
            stats['n_b'] += 1
            del g_flat_t, v_flat_t, v_idx_t, m_t, a_t, olp_t, adv_t, ret_t, valid
            del logits, vals, logp_all, probs, logp_a, log_ratio, ratio, s1, s2, pi_loss, vf_loss, ent, akl_t, clip_t, loss
            if akl > 1.5 * target_kl:
                stop_early = True
                break

    if device.type == 'mps':
        torch.mps.synchronize()
        torch.mps.empty_cache()

    nb = max(1, stats['n_b'])
    return {
        'n_seqs': len(items),
        'n_steps': int(sum(len(x[3]) for x in items)),
        'pi_loss': round(stats['pi_loss'] / nb, 4),
        'vf_loss': round(stats['vf_loss'] / nb, 4),
        'ent': round(stats['ent'] / nb, 4),
        'approx_kl': round(stats['approx_kl'] / nb, 4),
        'clip_frac': round(stats['clip_frac'] / nb, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='Direct Full-Episode Paired Pre-Soko Combat RL (E2E GRPO on MPS)')
    ap.add_argument('--init-pt', type=str, required=True)
    ap.add_argument('--out-dir', type=str, required=True)
    ap.add_argument('--pkg-cache-dir', type=str, default=str(NETHACK_ROOT / 'bench' / 'mac_v4_train_gen'))
    ap.add_argument('--iters', type=int, default=12)
    ap.add_argument('--seeds-per-iter', type=int, default=80)
    ap.add_argument('--K', type=int, default=2)
    ap.add_argument('--parallel', type=int, default=12)
    ap.add_argument('--eval-every', type=int, default=3)
    ap.add_argument('--lr', type=float, default=2.5e-4)
    ap.add_argument('--lr-end', type=float, default=5e-5)
    ap.add_argument('--ent-coef', type=float, default=0.001)
    ap.add_argument('--clip-eps', type=float, default=0.20)
    ap.add_argument('--ppo-epochs', type=int, default=4)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--target-kl', type=float, default=0.05)
    ap.add_argument('--mix-eps', type=float, default=0.08)
    ap.add_argument('--mix-eps-end', type=float, default=0.015)
    ap.add_argument('--residual-defer-init', action='store_true')
    ap.add_argument('--defer-bias', type=float, default=0.9)
    ap.add_argument('--allow-stairs', action='store_true')
    ap.add_argument('--allow-elbereth', action='store_true')
    ap.add_argument('--natural-sampling', action='store_true',
                    help='Sample seeds uniformly from true natural population (~59% live / 41% dead) for zero bias')
    ap.add_argument('--allow-cpu', action='store_true')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    mp_ctx = multiprocessing.get_context('spawn')
    # Create ONE persistent worker pool across all training + eval iterations (eliminates ~200 cold spawns/iter)
    with ProcessPoolExecutor(max_workers=args.parallel, max_tasks_per_child=32, mp_context=mp_ctx) as rollout_executor:
        _run_e2e_main(args, out_dir, rollout_executor)


def _run_e2e_main(args, out_dir: Path, rollout_executor: Optional[ProcessPoolExecutor]) -> None:
    import torch
    from autoascend.presoko_combat_rl.actions import ACT_YIELD
    from autoascend.presoko_combat_rl.model import PreSokoCombatActorCritic

    mps_avail = bool(torch.backends.mps.is_available())
    device = torch.device('mps' if mps_avail else 'cpu')
    print(f'[E2E-GRPO] device={device} torch={torch.__version__} mps_available={mps_avail}', flush=True)
    if sys.platform == 'darwin' and device.type != 'mps' and not args.allow_cpu:
        raise RuntimeError(
            f'MPS GPU unavailable on macOS (device={device}, torch={torch.__version__}, '
            f'mps_available={mps_avail}). Run outside sandbox or pass --allow-cpu.'
        )

    pkg_cache = load_pkg34_cache(Path(args.pkg_cache_dir))
    all_seeds = sorted(pkg_cache.keys())
    eval_seeds = [s for s in all_seeds if s >= 978005801]
    train_seeds = [s for s in all_seeds if s < 978005801]
    dead_nonpf = [s for s in train_seeds if (not pkg_cache[s]['entered_soko']) and (not pkg_cache[s]['prayer_failed'])]
    dead_pf = [s for s in train_seeds if (not pkg_cache[s]['entered_soko']) and pkg_cache[s]['prayer_failed']]
    live_soko = [s for s in train_seeds if pkg_cache[s]['entered_soko']]
    print(f'[E2E-GRPO] train pool: nonPF_dead={len(dead_nonpf)} pf_dead={len(dead_pf)} enter={len(live_soko)} | heldout_eval={len(eval_seeds)}', flush=True)

    rng = np.random.default_rng(20261213)
    rng.shuffle(train_seeds)
    rng.shuffle(dead_nonpf)
    rng.shuffle(dead_pf)
    rng.shuffle(live_soko)

    model = PreSokoCombatActorCritic().to(device)
    model.load_state_dict(torch.load(args.init_pt, map_location=device, weights_only=True))
    if args.residual_defer_init:
        with torch.no_grad():
            model.actor_out.weight.mul_(0.25)
            model.actor_out.bias.mul_(0.25)
            model.actor_out.weight[ACT_YIELD].zero_()
            model.actor_out.bias[ACT_YIELD] = float(args.defer_bias)
    cur_npz = out_dir / 'iter_00_init.npz'
    torch.save(model.state_dict(), out_dir / 'iter_00_init.pt')
    model.export_numpy().save(cur_npz)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    best_eval_delta = -1e9
    i_all, i_npf, i_pf, i_liv = 0, 0, 0, 0

    for it in range(1, args.iters + 1):
        frac = float(it - 1) / max(1, args.iters - 1)
        lr_now = args.lr + frac * (args.lr_end - args.lr)
        mix_now = args.mix_eps + frac * (args.mix_eps_end - args.mix_eps)
        for pg in opt.param_groups:
            pg['lr'] = lr_now

        if args.natural_sampling:
            batch_seeds = []
            for _ in range(args.seeds_per_iter):
                batch_seeds.append(train_seeds[i_all % len(train_seeds)])
                i_all += 1
        else:
            # Balanced batch: 50% non-PF lethal, 12.5% PF lethal, 37.5% Pkg34 survive
            n_npf = args.seeds_per_iter // 2
            n_pf = args.seeds_per_iter // 8
            n_liv = args.seeds_per_iter - n_npf - n_pf
            batch_seeds = []
            for _ in range(n_npf):
                batch_seeds.append(dead_nonpf[i_npf % len(dead_nonpf)])
                i_npf += 1
            for _ in range(n_pf):
                batch_seeds.append(dead_pf[i_pf % len(dead_pf)])
                i_pf += 1
            for _ in range(n_liv):
                batch_seeds.append(live_soko[i_liv % len(live_soko)])
                i_liv += 1

        results, roll_s, errs = run_e2e_batch(
            batch_seeds, weights_path=str(cur_npz), K=args.K,
            deterministic=False, mix_eps=mix_now, parallel=args.parallel,
            record_encounters=True, rng_offset=it * 100003,
            allow_stairs=args.allow_stairs, allow_elbereth=args.allow_elbereth,
            executor=rollout_executor,
            pkg_cache=pkg_cache,
        )
        summ = summarize_paired(results, pkg_cache)

        t_upd0 = time.monotonic()
        upd = e2e_ppo_update(
            model, opt, results, pkg_cache, device=device,
            clip_eps=args.clip_eps, ent_coef=args.ent_coef,
            ppo_epochs=args.ppo_epochs, batch_size=args.batch_size,
            target_kl=args.target_kl,
        )
        del results
        gc.collect()
        if device.type == 'mps':
            torch.mps.synchronize()
            torch.mps.empty_cache()
        upd_wall_s = round(time.monotonic() - t_upd0, 2)
        upd['wall_s'] = upd_wall_s

        cur_npz = out_dir / f'iter_{it:02d}.npz'
        torch.save(model.state_dict(), out_dir / f'iter_{it:02d}.pt')
        model.export_numpy().save(cur_npz)

        print(
            f'[E2E it {it:02d}/{args.iters}] enter: Pkg={summ["pkg_enter_pct"]:.1f}% RL={summ["rl_enter_pct"]:.1f}% ({summ["delta_pp"]:+.1f}pp) '
            f'rescue={summ["rescues"]:.1f}/{summ["n_pkg_dead"]}({summ["rescue_pct"]:.0f}%) '
            f'regress={summ["regress"]:.1f}/{summ["n_pkg_live"]}({summ["regress_pct"]:.0f}%) '
            f'ov={summ["ov_per_ep"]:.1f} w={summ["wand_per_ep"]:.2f} e={summ["elb_per_ep"]:.1f} st={summ["stair_per_ep"]:.1f} h={summ["heal_per_ep"]:.2f} pr={summ["pray_per_ep"]:.2f} | '
            f'seqs={upd["n_seqs"]} ent={upd["ent"]:.3f} aKL={upd["approx_kl"]:.4f} err={errs} (roll={roll_s}s upd={upd_wall_s}s)',
            flush=True,
        )

        rec = {'iter': it, 'lr': lr_now, 'rollout': summ, 'update': upd, 'errors': errs}
        if args.eval_every > 0 and (it % args.eval_every == 0 or it == args.iters):
            ev_res, ev_s, ev_err = run_e2e_batch(
                eval_seeds, weights_path=str(cur_npz), K=1,
                deterministic=True, mix_eps=0.0, parallel=args.parallel,
                record_encounters=False, rng_offset=99999,
                allow_stairs=args.allow_stairs, allow_elbereth=args.allow_elbereth,
                executor=rollout_executor,
                pkg_cache=pkg_cache,
            )
            ev = summarize_paired(ev_res, pkg_cache)
            del ev_res
            gc.collect()
            star = ''
            if ev['delta_pp'] > best_eval_delta:
                best_eval_delta = ev['delta_pp']
                torch.save(model.state_dict(), out_dir / 'best_e2e.pt')
                model.export_numpy().save(out_dir / 'best_e2e.npz')
                star = ' *BEST*'
            print(
                f'  >> HELD-OUT LIVE 200-SEED EVAL: Pkg={ev["pkg_enter_pct"]:.1f}% RL={ev["rl_enter_pct"]:.1f}% ({ev["delta_pp"]:+.1f}pp) '
                f'rescue={ev["rescues"]:.0f}/{ev["n_pkg_dead"]}({ev["rescue_pct"]:.1f}%) '
                f'regress={ev["regress"]:.0f}/{ev["n_pkg_live"]}({ev["regress_pct"]:.1f}%) '
                f'ov={ev["ov_per_ep"]:.1f} w={ev["wand_per_ep"]:.2f} e={ev["elb_per_ep"]:.1f} st={ev["stair_per_ep"]:.1f} '
                f'pf_pre={ev["pf_pre_pct"]:.1f}% err={ev_err} ({ev_s}s){star}',
                flush=True,
            )
            rec['heldout_eval'] = ev
        history.append(rec)
        (out_dir / 'e2e_history.json').write_text(json.dumps({'args': vars(args), 'history': history}, indent=2))


if __name__ == '__main__':
    main()
