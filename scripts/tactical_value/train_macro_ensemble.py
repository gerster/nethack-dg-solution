#!/usr/bin/env python3
"""Train Macro Value Ensemble (HistGradientBoosting + Ridge/Logistic) with leak-free run_id split.

Reads `macro_X`, `macro_kind`, `tl_branch`, `tl_lvl` from `tactical_pid*.npz`
files across self-play bench directories, joins authoritatively by `bot_pid`
against `prize-game-*.json` & `arena.json`, drops truncated episodes, and trains
a blended HistGradientBoosting + regularized linear ensemble predicting:
    V_macro(s, a) = 0.6 * P(finish_sokoban | s, a) + 0.4 * E[soko_progress | s, a]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from autoascend.level import Level
from autoascend.macro_value import MACRO_FEATURE_DIM, MACRO_SCHEMA_SHA256, MacroValueEnsemble
from scripts.tactical_value.build_dataset import _is_truncated_episode
from scripts.tactical_value.train_tactical_mlp import split_by_run_id


def compute_soko_progress(finish_sokoban: bool, tl_branch: np.ndarray, tl_lvl: np.ndarray) -> float:
    """Compute monotonic [0, 1] Sokoban progress target from episode timeline."""
    if finish_sokoban:
        return 1.0
    if len(tl_branch) == 0:
        return 0.0
    soko_mask = (tl_branch == int(Level.SOKOBAN))
    if np.any(soko_mask):
        min_soko_lvl = int(tl_lvl[soko_mask].min())
        if min_soko_lvl <= 1:
            return 0.75
        if min_soko_lvl <= 2:
            return 0.50
        return 0.35
    dod_mask = (tl_branch == int(Level.DUNGEONS_OF_DOOM))
    if np.any(dod_mask) and int(tl_lvl[dod_mask].max()) >= 6:
        return 0.15
    return 0.0


def load_macro_dataset(
    bench_dirs: List[str],
    *,
    decision_weight: float = 3.0,
    dir_weights: List[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    all_X, all_yw, all_yp, all_w, all_run, all_kind = [], [], [], [], [], []
    stats = dict(
        bench_dirs=len(bench_dirs),
        episodes_used=0,
        episodes_prize=0,
        dropped_unmatched=0,
        dropped_truncated=0,
        dropped_no_macro=0,
    )
    if dir_weights is None:
        dir_weights = [1.0] * len(bench_dirs)

    for bdir, dmult in zip(bench_dirs, dir_weights):
        bpath = Path(bdir)
        arena_path = bpath / 'arena.json'
        if not arena_path.exists():
            continue
        arena_list = json.loads(arena_path.read_text())
        arena_by_seed = {int(e['trajectory_id']): e for e in arena_list if 'trajectory_id' in e}

        prize_by_pid: Dict[int, Dict[str, Any]] = {}
        prize_by_pid_seq: Dict[tuple[int, int], Dict[str, Any]] = {}
        for pp in sorted(bpath.glob('prize-game-*.json')):
            pm = json.loads(pp.read_text())
            bpid = pm.get('bot_pid')
            if bpid is not None:
                ep_seq = int(pm.get('episode_seq') or 0)
                if ep_seq > 0:
                    prize_by_pid_seq[(int(bpid), ep_seq)] = pm
                prize_by_pid[int(bpid)] = pm

        npz_files = sorted(bpath.glob('tactical_pid*.npz')) + sorted((bpath / 'tactical_logs').glob('tactical_pid*.npz'))
        for nf in npz_files:
            data = dict(np.load(nf, allow_pickle=False))
            if 'macro_X' not in data or len(data['macro_X']) == 0:
                stats['dropped_no_macro'] += 1
                continue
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
            prog = compute_soko_progress(prize, np.asarray(data['tl_branch']), np.asarray(data['tl_lvl']))

            mx = np.asarray(data['macro_X'], dtype=np.float32)
            mk = np.asarray(data['macro_kind'], dtype=np.int8)
            if mx.ndim != 2 or mx.shape[1] != MACRO_FEATURE_DIM:
                stats['dropped_no_macro'] += 1
                continue

            # Upweight actual grind-exit decision snapshots (kind 1=stay, 2=advance)
            w = np.where(mk >= 1, float(decision_weight), 1.0).astype(np.float32) * float(dmult)
            n = len(mx)
            all_X.append(mx)
            all_yw.append(np.full(n, 1.0 if prize else 0.0, dtype=np.float32))
            all_yp.append(np.full(n, prog, dtype=np.float32))
            all_w.append(w)
            all_run.append(np.full(n, seed, dtype=np.int64))
            all_kind.append(mk)
            stats['episodes_used'] += 1
            if prize:
                stats['episodes_prize'] += 1

    if not all_X:
        raise RuntimeError(f'No usable macro episodes found across {bench_dirs}: {stats}')

    X = np.concatenate(all_X, axis=0)
    yw = np.concatenate(all_yw, axis=0)
    yp = np.concatenate(all_yp, axis=0)
    w = np.concatenate(all_w, axis=0)
    run_id = np.concatenate(all_run, axis=0)
    kind = np.concatenate(all_kind, axis=0)
    stats['total_rows'] = int(len(X))
    stats['decision_rows'] = int((kind >= 1).sum())
    stats['unique_runs'] = int(len(np.unique(run_id)))
    stats['prize_rate'] = float(stats['episodes_prize'] / max(1, stats['episodes_used']))
    return X, yw, yp, w, run_id, kind, stats


def train_macro_ensemble(
    X_tr: np.ndarray,
    yw_tr: np.ndarray,
    yp_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    yw_va: np.ndarray,
    yp_va: np.ndarray,
    kind_va: np.ndarray | None = None,
    *,
    w_win: float = 0.6,
    w_hgb: float = 0.5,
    seed: int = 42,
) -> tuple[MacroValueEnsemble, Dict[str, Any]]:
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = np.maximum(X_tr.std(axis=0), 1e-4).astype(np.float32)
    Z_tr = np.clip((X_tr - mean) / std, -8.0, 8.0)
    Z_va = np.clip((X_va - mean) / std, -8.0, 8.0)

    hgb_win = HistGradientBoostingClassifier(
        max_iter=120, max_depth=4, learning_rate=0.05,
        min_samples_leaf=15, l2_regularization=1.0, random_state=seed,
    )
    hgb_prog = HistGradientBoostingRegressor(
        max_iter=120, max_depth=4, learning_rate=0.05,
        min_samples_leaf=15, l2_regularization=1.0, random_state=seed,
    )
    lin_win = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
    lin_prog = Ridge(alpha=10.0)

    hgb_win.fit(X_tr, yw_tr.astype(int), sample_weight=w_tr)
    hgb_prog.fit(X_tr, yp_tr, sample_weight=w_tr)
    lin_win.fit(Z_tr, yw_tr.astype(int), sample_weight=w_tr)
    lin_prog.fit(Z_tr, yp_tr, sample_weight=w_tr)

    model = MacroValueEnsemble(
        hgb_win=hgb_win,
        hgb_prog=hgb_prog,
        lin_win=lin_win,
        lin_prog=lin_prog,
        mean=mean,
        std=std,
        w_win=w_win,
        w_hgb=w_hgb,
        schema_sha256=MACRO_SCHEMA_SHA256,
    )

    p_hgb = hgb_win.predict_proba(X_va)[:, 1]
    p_lin = lin_win.predict_proba(Z_va)[:, 1]
    p_ens = w_hgb * p_hgb + (1.0 - w_hgb) * p_lin
    r_hgb = np.clip(hgb_prog.predict(X_va), 0.0, 1.0)
    r_lin = np.clip(lin_prog.predict(Z_va), 0.0, 1.0)
    r_ens = w_hgb * r_hgb + (1.0 - w_hgb) * r_lin
    v_ens = model.predict_value(X_va)

    def _safe_auc(y_true, y_score) -> float:
        if len(np.unique(y_true)) < 2:
            return float('nan')
        return float(roc_auc_score(y_true, y_score))

    metrics: Dict[str, Any] = dict(
        val_auc_hgb=_safe_auc(yw_va, p_hgb),
        val_auc_lin=_safe_auc(yw_va, p_lin),
        val_auc_ens=_safe_auc(yw_va, p_ens),
        val_auc_value=_safe_auc(yw_va, v_ens),
        val_prog_mae_hgb=float(np.mean(np.abs(r_hgb - yp_va))),
        val_prog_mae_lin=float(np.mean(np.abs(r_lin - yp_va))),
        val_prog_mae_ens=float(np.mean(np.abs(r_ens - yp_va))),
        val_prog_r2_ens=float(r2_score(yp_va, r_ens)) if len(yp_va) > 1 else float('nan'),
        lin_action_coef_win=float(lin_win.coef_[0, -1]),
        lin_action_coef_prog=float(lin_prog.coef_[-1]),
    )
    if kind_va is not None and np.any(kind_va >= 1):
        dm = kind_va >= 1
        metrics['val_decision_rows'] = int(dm.sum())
        metrics['val_decision_auc_ens'] = _safe_auc(yw_va[dm], p_ens[dm])
        metrics['val_decision_prog_mae'] = float(np.mean(np.abs(r_ens[dm] - yp_va[dm])))
    return model, metrics


def main() -> None:
    ap = argparse.ArgumentParser(description='Train Macro Value Ensemble from self-play bench dirs.')
    ap.add_argument('--bench-dirs', nargs='+', required=True)
    ap.add_argument('--dir-weights', nargs='*', type=float, default=None,
                    help='Optional recency weights matching --bench-dirs')
    ap.add_argument('--out', required=True, help='Output .pkl path for MacroValueEnsemble')
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--decision-weight', type=float, default=3.0)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    t0 = time.monotonic()
    X, yw, yp, w, run_id, kind, data_stats = load_macro_dataset(
        args.bench_dirs,
        decision_weight=args.decision_weight,
        dir_weights=args.dir_weights,
    )
    tr_mask, va_mask, n_tr, n_va = split_by_run_id(run_id, val_frac=args.val_frac, seed=args.seed)
    model, metrics = train_macro_ensemble(
        X[tr_mask], yw[tr_mask], yp[tr_mask], w[tr_mask],
        X[va_mask], yw[va_mask], yp[va_mask], kind[va_mask],
        seed=args.seed,
    )
    elapsed = time.monotonic() - t0
    out_path = Path(args.out)
    model.save(out_path)
    summary = dict(
        model_path=str(out_path),
        train_seconds=round(elapsed, 2),
        train_runs=n_tr,
        val_runs=n_va,
        data=data_stats,
        metrics=metrics,
    )
    (out_path.parent / 'macro_train_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
