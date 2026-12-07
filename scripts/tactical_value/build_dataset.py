#!/usr/bin/env python3
"""Build leak-free, label-hygienic tactical MLP dataset from self-play bench dirs.

Enforces all hard-won guardrails:
1. Authoritative join by `bot_pid` against `prize-game-*.json` and `arena.json`.
2. Truncation / stall label hygiene:
   - Drops episodes with `status != 'valid'`, arena errors, timeouts/step-cap
     truncations, or non-terminal endings so truncated runs are NEVER labeled
     as combat deaths (`y_surv = 0`).
   - Excludes non-combat starvation (`died of starvation` with 0 hostiles within 6)
     from combat death labels.
3. Encounter-bounded + H-turn horizon (`H = 30` game turns default):
   - Computes exact `t_end = min(t + H, encounter_clear_t, death_t)` from the
     logged per-turn HP/hostile timeline.
   - Outputs both `y_dhp = clip((hp_end - hp) / max_hp, -1.0, 0.5)` and
     `y_endhp = clip(hp_end / max_hp, 0.0, 1.0)` for A/B testing.
4. Caps logged rows per `(run_id, enc_id)` encounter at `<= max_per_encounter`
   (default 25: first 10 + up to 15 prioritized by HP loss & action diversity)
   so Elbereth/wait loops cannot flood training.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _is_truncated_episode(prize_meta: Dict[str, Any], arena_meta: Dict[str, Any]) -> bool:
    if prize_meta.get('status') != 'valid':
        return True
    if arena_meta.get('error'):
        return True
    if prize_meta.get('finish_sokoban'):
        return False
    cause = str(arena_meta.get('cause_of_death') or '').lower()
    end_status = str(arena_meta.get('end_status') or '').lower()
    # Non-prize run with no death cause (e.g. step cap, wall budget, escaped/quit)
    if not cause and end_status not in ('died', '1'):
        return True
    if any(tok in cause for tok in ('timeout', 'truncated', 'watchdog', 'step_cap', 'escaped', 'quit')):
        return True
    return False


def _is_noncombat_starvation(arena_meta: Dict[str, Any], tl_hostiles_r6: np.ndarray) -> bool:
    cause = str(arena_meta.get('cause_of_death') or '').lower()
    if 'starvation' not in cause:
        return False
    if len(tl_hostiles_r6) == 0:
        return True
    # Last 5 recorded turns had 0 visible hostiles within 6 -> pure food starvation, not combat death.
    return int(tl_hostiles_r6[-5:].max()) == 0


def label_episode(
    npz_data: Dict[str, Any],
    *,
    run_id: int,
    died_in_combat: bool,
    finish_sokoban: bool,
    horizon: int = 30,
    aftermath_grace: int = 5,
    clear_quiet_turns: int = 5,
    max_per_encounter: int = 25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute encounter-bounded H-turn targets + encounter row cap for one episode."""
    X = np.asarray(npz_data['X'], dtype=np.float32)
    turns = np.asarray(npz_data['turn'], dtype=np.int32)
    hps = np.asarray(npz_data['hp'], dtype=np.int32)
    max_hps = np.maximum(1, np.asarray(npz_data['max_hp'], dtype=np.int32))
    enc_ids = np.asarray(npz_data['enc_id'], dtype=np.int32)
    weights = np.asarray(npz_data['weight'], dtype=np.float32)
    act_fams = np.asarray(npz_data['act_fam'], dtype=np.int8)

    tl_turn = np.asarray(npz_data['tl_turn'], dtype=np.int32)
    tl_hp = np.asarray(npz_data['tl_hp'], dtype=np.int32)
    tl_branch = np.asarray(npz_data['tl_branch'], dtype=np.int16)
    tl_lvl = np.asarray(npz_data['tl_lvl'], dtype=np.int16)
    tl_h6 = np.asarray(npz_data['tl_hostiles_r6'], dtype=np.int16)

    n = len(X)
    if n == 0 or len(tl_turn) == 0:
        empty_x = np.zeros((0, X.shape[1] if X.ndim == 2 else 68), dtype=np.float32)
        return (
            empty_x,
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
        )

    final_turn = int(tl_turn[-1])
    y_surv = np.ones(n, dtype=np.float32)
    y_dhp = np.zeros(n, dtype=np.float32)
    y_endhp = np.zeros(n, dtype=np.float32)

    tl_len = len(tl_turn)
    for i in range(n):
        t0 = int(turns[i])
        hp0 = int(hps[i])
        mhp0 = int(max_hps[i])
        idx = int(np.searchsorted(tl_turn, t0, side='left'))
        if idx >= tl_len:
            idx = tl_len - 1
        start_lv = (int(tl_branch[idx]), int(tl_lvl[idx]))

        # Walk timeline forward up to t0 + horizon until encounter clears or level changes.
        quiet_streak = 0
        end_idx = idx
        escaped = False
        for j in range(idx + 1, tl_len):
            tj = int(tl_turn[j])
            if tj > t0 + horizon:
                break
            end_idx = j
            if (int(tl_branch[j]), int(tl_lvl[j])) != start_lv and int(tl_h6[j]) == 0:
                escaped = True
                break
            if int(tl_h6[j]) == 0:
                quiet_streak += 1
                if quiet_streak >= clear_quiet_turns:
                    break
            else:
                quiet_streak = 0

        end_t = int(tl_turn[end_idx])
        # Combat death if hero died within horizon + aftermath grace (and did not cleanly escape).
        if died_in_combat and not escaped and final_turn <= t0 + horizon + aftermath_grace:
            # If the episode ended at or before our horizon window, label as combat death.
            if end_idx == tl_len - 1 or final_turn <= end_t + aftermath_grace:
                y_surv[i] = 0.0
                hp_end = 0.0
            else:
                hp_end = float(tl_hp[end_idx])
        else:
            hp_end = float(tl_hp[end_idx])

        y_dhp[i] = float(np.clip((hp_end - hp0) / float(mhp0), -1.0, 0.5))
        y_endhp[i] = float(np.clip(hp_end / float(mhp0), 0.0, 1.0))

    # Cap rows per encounter at <= max_per_encounter (first 10 + up to 15 stratified by HP drop & action).
    keep_indices: List[int] = []
    uniq_encs = np.unique(enc_ids)
    for eid in uniq_encs:
        e_idx = np.where(enc_ids == eid)[0]
        if len(e_idx) <= max_per_encounter:
            keep_indices.extend(e_idx.tolist())
            continue
        first_k = min(10, max_per_encounter)
        selected = list(e_idx[:first_k])
        rem = e_idx[first_k:]
        slots = max_per_encounter - len(selected)
        if slots > 0 and len(rem) > 0:
            # Prioritize rows with death, largest HP drop, or rare action families, then uniform stride.
            severity = (1.0 - y_surv[rem]) * 2.0 + np.maximum(0.0, -y_dhp[rem]) + (act_fams[rem] != act_fams[rem[0]]).astype(np.float32) * 0.15
            top_half = slots // 2
            top_order = np.argsort(-severity, kind='mergesort')[:top_half]
            chosen_set = set(rem[top_order].tolist())
            rest_rem = [int(k) for k in rem if int(k) not in chosen_set]
            need = slots - len(chosen_set)
            if need > 0 and rest_rem:
                lin = np.linspace(0, len(rest_rem) - 1, num=min(need, len(rest_rem)), dtype=int)
                for pos in lin:
                    chosen_set.add(rest_rem[pos])
            selected.extend(sorted(chosen_set))
        keep_indices.extend(sorted(selected))

    keep = np.asarray(sorted(keep_indices), dtype=np.int64)
    run_arr = np.full(len(keep), int(run_id), dtype=np.int64)
    return (
        X[keep],
        y_surv[keep],
        y_dhp[keep],
        y_endhp[keep],
        weights[keep],
        run_arr,
        enc_ids[keep],
        turns[keep],
    )


def build_dataset(
    bench_dirs: List[str],
    out_path: str,
    *,
    horizon: int = 30,
    max_per_encounter: int = 25,
    dir_weights: List[float] | None = None,
) -> Dict[str, Any]:
    all_X, all_ys, all_yd, all_ye, all_yw, all_w, all_run, all_enc, all_t = [], [], [], [], [], [], [], [], []
    stats = dict(
        bench_dirs=len(bench_dirs),
        npz_found=0,
        episodes_used=0,
        episodes_prize=0,
        episodes_combat_death=0,
        dropped_unmatched=0,
        dropped_truncated=0,
        dropped_starvation=0,
        dropped_empty=0,
    )
    if dir_weights is None:
        dir_weights = [1.0] * len(bench_dirs)
    if len(dir_weights) != len(bench_dirs):
        raise ValueError('--dir-weights length must match --bench-dirs length')

    for bdir, dmult in zip(bench_dirs, dir_weights):
        bpath = Path(bdir)
        arena_path = bpath / 'arena.json'
        if not arena_path.exists():
            continue
        arena_list = json.loads(arena_path.read_text())
        arena_by_seed = {int(e['trajectory_id']): e for e in arena_list if 'trajectory_id' in e}

        prize_by_pid: Dict[int, Dict[str, Any]] = {}
        prize_by_pid_seq: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for pp in sorted(bpath.glob('prize-game-*.json')):
            pm = json.loads(pp.read_text())
            bpid = pm.get('bot_pid')
            if bpid is not None:
                ep_seq = int(pm.get('episode_seq') or 0)
                if ep_seq > 0:
                    prize_by_pid_seq[(int(bpid), ep_seq)] = pm
                prize_by_pid[int(bpid)] = pm

        # Search for tactical_pid*.npz either inside bdir or bdir/tactical_logs
        npz_files = sorted(bpath.glob('tactical_pid*.npz')) + sorted((bpath / 'tactical_logs').glob('tactical_pid*.npz'))
        for nf in npz_files:
            stats['npz_found'] += 1
            data = dict(np.load(nf, allow_pickle=False))
            bpid = int(data['bot_pid'].item())
            eseq = int(data['episode_seq'].item()) if 'episode_seq' in data else 0
            pm = prize_by_pid_seq.get((bpid, eseq)) or prize_by_pid.get(bpid)
            if pm is None:
                stats['dropped_unmatched'] += 1
                continue
            seed = int(pm['seed'])
            am = arena_by_seed.get(seed, {})
            if _is_truncated_episode(pm, am):
                stats['dropped_truncated'] += 1
                continue
            prize = bool(pm.get('finish_sokoban'))
            if not prize and _is_noncombat_starvation(am, np.asarray(data['tl_hostiles_r6'])):
                stats['dropped_starvation'] += 1
                continue
            died_in_combat = (not prize) and (not bool(pm.get('early_stopped_drop'))) and ('soko_drop_early_stop' not in str(am.get('cause_of_death') or ''))
            X, ys, yd, ye, w, rid, eid, trn = label_episode(
                data,
                run_id=seed,
                died_in_combat=died_in_combat,
                finish_sokoban=prize,
                horizon=horizon,
                max_per_encounter=max_per_encounter,
            )
            if len(X) == 0:
                stats['dropped_empty'] += 1
                continue
            stats['episodes_used'] += 1
            if prize:
                stats['episodes_prize'] += 1
            else:
                stats['episodes_combat_death'] += 1
            all_X.append(X)
            all_ys.append(ys)
            all_yd.append(yd)
            all_ye.append(ye)
            all_yw.append(np.full(len(X), 1.0 if prize else 0.0, dtype=np.float32))
            all_w.append(w * float(dmult))
            all_run.append(rid)
            all_enc.append(eid)
            all_t.append(trn)

    if not all_X:
        raise RuntimeError(f'No usable tactical episodes found across {bench_dirs}: {stats}')

    X_cat = np.concatenate(all_X, axis=0)
    ys_cat = np.concatenate(all_ys, axis=0)
    yd_cat = np.concatenate(all_yd, axis=0)
    ye_cat = np.concatenate(all_ye, axis=0)
    yw_cat = np.concatenate(all_yw, axis=0)
    w_cat = np.concatenate(all_w, axis=0)
    run_cat = np.concatenate(all_run, axis=0)
    enc_cat = np.concatenate(all_enc, axis=0)
    t_cat = np.concatenate(all_t, axis=0)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        X=X_cat,
        y_surv=ys_cat,
        y_dhp=yd_cat,
        y_endhp=ye_cat,
        y_win=yw_cat,
        weight=w_cat,
        run_id=run_cat,
        enc_id=enc_cat,
        turn=t_cat,
    )
    stats['total_rows'] = int(len(X_cat))
    stats['unique_runs'] = int(len(np.unique(run_cat)))
    stats['surv_rate'] = float(ys_cat.mean())
    stats['death_rows'] = int((ys_cat < 0.5).sum())
    stats['mean_dhp'] = float(yd_cat.mean())
    stats['mean_endhp'] = float(ye_cat.mean())
    stats['mean_weight'] = float(w_cat.mean())
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description='Build tactical Leaf Value MLP dataset from bench dirs.')
    ap.add_argument('--bench-dirs', nargs='+', required=True, help='Bench directories containing arena.json, prize-game-*.json, and tactical_pid*.npz')
    ap.add_argument('--dir-weights', nargs='*', type=float, default=None, help='Optional recency weights matching --bench-dirs')
    ap.add_argument('--out', required=True, help='Output .npz dataset path')
    ap.add_argument('--horizon', type=int, default=30, help='Tactical horizon in game turns')
    ap.add_argument('--max-per-encounter', type=int, default=25, help='Cap rows per encounter')
    args = ap.parse_args()
    stats = build_dataset(
        args.bench_dirs,
        args.out,
        horizon=args.horizon,
        max_per_encounter=args.max_per_encounter,
        dir_weights=args.dir_weights,
    )
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
