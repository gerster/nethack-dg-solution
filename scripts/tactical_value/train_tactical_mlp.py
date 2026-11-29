#!/usr/bin/env python3
"""Train pure-NumPy Leaf Value MLP (68->112->56->2) with leak-free run_id split.

Supports A/B comparison of `dhp` (ΔHP) vs `endhp` (TargetEndHp) on the exact
same run_id-grouped train/val split.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Allow running directly from repo root or scripts/
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from autoascend.combat.tactical_mlp import evaluate_mlp, train_tactical_mlp


def split_by_run_id(run_ids: np.ndarray, val_frac: float = 0.2, seed: int = 42):
    uniq = np.unique(run_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_val = max(1, int(round(len(uniq) * val_frac)))
    val_runs = set(perm[:n_val].tolist())
    train_runs = set(perm[n_val:].tolist())
    assert val_runs.isdisjoint(train_runs), 'run_id leakage detected!'
    val_mask = np.isin(run_ids, list(val_runs))
    train_mask = ~val_mask
    return train_mask, val_mask, len(train_runs), len(val_runs)


def main() -> None:
    ap = argparse.ArgumentParser(description='Train pure-NumPy Tactical Leaf Value MLP.')
    ap.add_argument('--dataset', required=True, help='Input .npz dataset from build_dataset.py')
    ap.add_argument('--out-dir', required=True, help='Directory to write trained .npz weights & metrics')
    ap.add_argument('--hp-target', choices=('dhp', 'endhp', 'both'), default='both')
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch-size', type=int, default=512)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--state-only', action=argparse.BooleanOptionalAction, default=True,
                    help='Mask out Block E action-family tags to train an unconfounded afterstate V(s\') network')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    data = np.load(args.dataset, allow_pickle=False)
    X = data['X'].astype(np.float32)
    y_surv = data['y_surv'].astype(np.float32)
    w = data['weight'].astype(np.float32)
    run_ids = data['run_id'].astype(np.int64)

    tr_mask, va_mask, n_tr_runs, n_va_runs = split_by_run_id(run_ids, val_frac=args.val_frac, seed=args.seed)
    print(f'Split strictly by run_id: train={n_tr_runs} runs ({int(tr_mask.sum())} rows), '
          f'val={n_va_runs} runs ({int(va_mask.sum())} rows)')

    modes = ('dhp', 'endhp') if args.hp_target == 'both' else (args.hp_target,)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    for mode in modes:
        y_hp = data['y_dhp' if mode == 'dhp' else 'y_endhp'].astype(np.float32)
        t0 = time.monotonic()
        model, val_metrics = train_tactical_mlp(
            X[tr_mask], y_surv[tr_mask], y_hp[tr_mask], w[tr_mask],
            X[va_mask], y_surv[va_mask], y_hp[va_mask], w[va_mask],
            hp_target_mode=mode,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            state_only=args.state_only,
            seed=args.seed,
        )
        elapsed = time.monotonic() - t0
        tr_metrics = evaluate_mlp(model, X[tr_mask], y_surv[tr_mask], y_hp[tr_mask], w[tr_mask])
        wpath = out_dir / f'tactical_mlp_{mode}.npz'
        model.save(wpath)
        summary[mode] = dict(
            weights_path=str(wpath),
            train_seconds=round(elapsed, 2),
            train=tr_metrics,
            val=val_metrics,
        )
        print(f'[{mode}] trained in {elapsed:.2f}s -> {wpath}')
        print(f'  VAL: AUC={val_metrics["auc"]:.4f} BCE={val_metrics["bce"]:.4f} '
              f'Huber={val_metrics["huber"]:.4f} MAE={val_metrics["hp_mae"]:.4f} '
              f'(best_epoch={val_metrics["best_epoch"]})')

    (out_dir / 'train_summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
