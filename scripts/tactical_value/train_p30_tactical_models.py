#!/usr/bin/env python3
"""Train & temperature-calibrate Package 30 TacticalValueMLP specialist models.

Trains leak-free (run_id-grouped) pure-NumPy MLPs compatible 1-to-1 with
`autoascend.combat.tactical_mlp.TacticalValueMLP`:
  - `all_state_dhp.npz`:  unconfounded afterstate V(s') across all branches
  - `pre_state_dhp.npz`:  Pre-Sokoban (branch != 4) unconfounded specialist V(s')
  - `soko_state_dhp.npz`: Sokoban (branch == 4) unconfounded specialist V(s')
  - `all_q_dhp.npz`:      full 68-dim counterfactual Q(s, a) across all branches
  - `pre_q_dhp.npz`:      Pre-Sokoban full 68-dim counterfactual Q(s, a)
  - `soko_q_dhp.npz`:     Sokoban full 68-dim counterfactual Q(s, a)

Applies post-hoc temperature scaling on the held-out `run_id` validation split
directly into the output head (`w3[:, 0] /= T`, `b3[0] /= T`) so `p_surv` is
tightly probability-calibrated for risk-gated overrides and `losing_fight()`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from autoascend.combat.tactical_mlp import (
    TacticalValueMLP,
    _sigmoid,
    evaluate_mlp,
    train_tactical_mlp,
)
from scripts.tactical_value.train_tactical_mlp import split_by_run_id

# Feature index 23 in FEATURE_NAMES is `in_sokoban`, 24 is `in_soko_41`.
IDX_IN_SOKOBAN = 23
IDX_IN_SOKO_41 = 24


def _weighted_bce_from_logits(logits: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    lg = logits.astype(np.float64)
    yt = y.astype(np.float64)
    wt = w.astype(np.float64)
    bce = np.maximum(lg, 0.0) - lg * yt + np.log1p(np.exp(-np.abs(lg)))
    return float((bce * wt).sum() / max(1e-12, float(wt.sum())))


def _brier_and_ece(p: np.ndarray, y: np.ndarray, w: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    pf = p.astype(np.float64)
    yf = y.astype(np.float64)
    wf = w.astype(np.float64)
    wsum = max(1e-12, float(wf.sum()))
    brier = float((((pf - yf) ** 2) * wf).sum() / wsum)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (pf >= lo) & (pf < hi if b < n_bins - 1 else pf <= hi)
        if not np.any(m):
            continue
        bw = float(wf[m].sum())
        acc = float((yf[m] * wf[m]).sum() / max(1e-12, bw))
        conf = float((pf[m] * wf[m]).sum() / max(1e-12, bw))
        ece += (bw / wsum) * abs(acc - conf)
    return brier, ece


def calibrate_temperature(
    model: TacticalValueMLP,
    X_val: np.ndarray,
    y_val: np.ndarray,
    w_val: np.ndarray,
) -> tuple[TacticalValueMLP, float, float, float]:
    """Fit scalar temperature T > 0 on val logits to minimize weighted BCE, baking T into w3/b3."""
    raw_logits = model.forward_logits(X_val)[:, 0].astype(np.float64)
    best_T = 1.0
    best_bce = _weighted_bce_from_logits(raw_logits, y_val, w_val)
    # Coarse then fine 1D search over T in [0.4, 3.0]
    for T in np.linspace(0.4, 3.0, 105):
        bce = _weighted_bce_from_logits(raw_logits / float(T), y_val, w_val)
        if bce < best_bce:
            best_bce = bce
            best_T = float(T)
    lo = max(0.25, best_T - 0.05)
    hi = min(4.0, best_T + 0.05)
    for T in np.linspace(lo, hi, 41):
        bce = _weighted_bce_from_logits(raw_logits / float(T), y_val, w_val)
        if bce < best_bce:
            best_bce = bce
            best_T = float(T)

    w3_cal = model.w3.copy()
    b3_cal = model.b3.copy()
    w3_cal[:, 0] = (w3_cal[:, 0] / np.float32(best_T)).astype(np.float32)
    b3_cal[0] = np.float32(b3_cal[0] / np.float32(best_T))
    cal_model = TacticalValueMLP(
        w1=model.w1, b1=model.b1, w2=model.w2, b2=model.b2,
        w3=w3_cal, b3=b3_cal, mean=model.mean, std=model.std,
        hp_target_mode=model.hp_target_mode,
        clip_z=model.clip_z,
        state_only=model.state_only,
        schema_version=model.schema_version,
        schema_sha256=model.schema_sha256,
    )
    p_cal = _sigmoid(raw_logits / best_T)
    brier, ece = _brier_and_ece(p_cal, y_val, w_val)
    return cal_model, best_T, brier, ece


def train_one(
    name: str,
    X: np.ndarray,
    y_surv: np.ndarray,
    y_hp: np.ndarray,
    w: np.ndarray,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    out_dir: Path,
    *,
    state_only: bool,
    hp_target_mode: str,
    epochs: int,
    hidden1: int,
    hidden2: int,
    lr: float,
    weight_decay: float,
    seed: int,
    batch_size: int = 512,
    dropout: float = 0.0,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    # Train across 2 seeds and keep the lower validation loss for robustness
    best_model = None
    best_vm = None
    for s_off in (0, 101):
        m, vm = train_tactical_mlp(
            X[tr_mask], y_surv[tr_mask], y_hp[tr_mask], w[tr_mask],
            X[va_mask], y_surv[va_mask], y_hp[va_mask], w[va_mask],
            hp_target_mode=hp_target_mode,
            hidden1=hidden1,
            hidden2=hidden2,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            dropout=dropout,
            state_only=state_only,
            seed=seed + s_off,
        )
        if best_vm is None or vm['val_total'] < best_vm['val_total']:
            best_model = m
            best_vm = vm

    cal_model, T_opt, brier, ece = calibrate_temperature(
        best_model, X[va_mask], y_surv[va_mask], w[va_mask],
    )
    va_cal = evaluate_mlp(cal_model, X[va_mask], y_surv[va_mask], y_hp[va_mask], w[va_mask])
    tr_cal = evaluate_mlp(cal_model, X[tr_mask], y_surv[tr_mask], y_hp[tr_mask], w[tr_mask])
    out_path = out_dir / f'{name}.npz'
    cal_model.save(out_path)
    elapsed = time.monotonic() - t0
    rec = dict(
        name=name,
        path=str(out_path),
        state_only=state_only,
        n_train=int(tr_mask.sum()),
        n_val=int(va_mask.sum()),
        death_rows_train=int((y_surv[tr_mask] < 0.5).sum()),
        death_rows_val=int((y_surv[va_mask] < 0.5).sum()),
        temp_T=round(T_opt, 4),
        val_auc=round(float(va_cal['auc']), 5),
        val_bce=round(float(va_cal['bce']), 5),
        val_brier=round(brier, 5),
        val_ece=round(ece, 5),
        val_hp_mae=round(float(va_cal['hp_mae']), 5),
        train_auc=round(float(tr_cal['auc']), 5),
        train_sec=round(elapsed, 2),
    )
    print(
        f'[{name:16s}] n_tr={rec["n_train"]:6d} (dead={rec["death_rows_train"]:4d}) '
        f'VAL AUC={rec["val_auc"]:.4f} BCE={rec["val_bce"]:.4f} Brier={rec["val_brier"]:.5f} '
        f'ECE={rec["val_ece"]:.4f} T={rec["temp_T"]:.2f} ({rec["train_sec"]:.1f}s)',
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description='Train calibrated Package 30 TacticalValueMLP specialists.')
    ap.add_argument('--dataset', required=True, help='Input .npz dataset from build_dataset.py')
    ap.add_argument('--out-dir', required=True, help='Output directory for calibrated .npz models')
    ap.add_argument('--hp-target', choices=('dhp', 'endhp'), default='dhp')
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--epochs', type=int, default=28)
    ap.add_argument('--hidden1', type=int, default=128)
    ap.add_argument('--hidden2', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--weight-decay', type=float, default=1.5e-3)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    data = np.load(args.dataset, allow_pickle=False)
    X = data['X'].astype(np.float32)
    y_surv = data['y_surv'].astype(np.float32)
    y_hp = data['y_dhp' if args.hp_target == 'dhp' else 'y_endhp'].astype(np.float32)
    w = data['weight'].astype(np.float32)
    run_ids = data['run_id'].astype(np.int64)

    tr_base, va_base, n_tr, n_va = split_by_run_id(run_ids, val_frac=args.val_frac, seed=args.seed)
    in_soko = X[:, IDX_IN_SOKOBAN] > 0.5
    in_soko41 = X[:, IDX_IN_SOKO_41] > 0.5
    print(f'Loaded {len(X)} rows from {n_tr + n_va} runs (train={n_tr}, val={n_va}, '
          f'pre={int((~in_soko).sum())}, soko={int(in_soko.sum())}, soko41={int(in_soko41.sum())}, '
          f'deaths={int((y_surv < 0.5).sum())})', flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ('all_state_dhp', np.ones(len(X), dtype=bool), True),
        ('pre_state_dhp', ~in_soko, True),
        ('soko_state_dhp', in_soko, True),
        ('soko41_state_dhp', in_soko41, True),
        ('all_q_dhp', np.ones(len(X), dtype=bool), False),
        ('pre_q_dhp', ~in_soko, False),
        ('soko_q_dhp', in_soko, False),
        ('soko41_q_dhp', in_soko41, False),
    ]
    summary: Dict[str, Any] = {}
    for name, domain_mask, state_only in specs:
        tr_m = tr_base & domain_mask
        va_m = va_base & domain_mask
        if int(tr_m.sum()) < 1500 or int(va_m.sum()) < 250 or int((y_surv[tr_m] < 0.5).sum()) < 120:
            print(f'Skipping {name}: insufficient rows/deaths (tr={int(tr_m.sum())}, va={int(va_m.sum())}, '
                  f'tr_dead={int((y_surv[tr_m] < 0.5).sum())})')
            continue
        summary[name] = train_one(
            name, X, y_surv, y_hp, w, tr_m, va_m, out_dir,
            state_only=state_only,
            hp_target_mode=args.hp_target,
            epochs=args.epochs,
            hidden1=args.hidden1,
            hidden2=args.hidden2,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
        )

    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'Saved summary -> {out_dir / "summary.json"}')


if __name__ == '__main__':
    main()
