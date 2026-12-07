"""Pure-NumPy 3-layer Leaf Value MLP (D -> 112 -> 56 -> 2) for tactical scoring.

Head 0 (BCE): P(survive_horizon | s, a) via sigmoid.
Head 1 (Smooth-L1 / Huber): E[ΔHP / max_hp] (mode='dhp') or E[end_HP / max_hp] (mode='endhp').
Trained in pure NumPy (Adam + cosine LR decay + L2 weight decay) and exported
as static float32 .npz weights for ~15-30 us batched inference per fight2 turn.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .tactical_features import FEATURE_DIM, FEATURE_SCHEMA_SHA256, FEATURE_SCHEMA_VERSION, clamp_features
from .tactical_features_v2 import (
    FEATURE_DIM_V2,
    FEATURE_SCHEMA_SHA256_V2,
    FEATURE_SCHEMA_VERSION_V2,
    STATE_DIM_V2,
    clamp_features_v2,
)


def _clamp_for_dim(X: np.ndarray) -> np.ndarray:
    d = X.shape[-1]
    if d == FEATURE_DIM_V2:
        return clamp_features_v2(X)
    return clamp_features(X)


def _state_dim_for_dim(d: int) -> int:
    return STATE_DIM_V2 if d == FEATURE_DIM_V2 else 60


def _schema_for_dim(d: int) -> Tuple[str, str]:
    if d == FEATURE_DIM_V2:
        return FEATURE_SCHEMA_VERSION_V2, FEATURE_SCHEMA_SHA256_V2
    return FEATURE_SCHEMA_VERSION, FEATURE_SCHEMA_SHA256


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC in pure NumPy (returns NaN if single-class)."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y > 0.5
    n_pos = int(pos.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    s_sorted = s[order]
    y_sorted = pos[order]
    # Average ranks for ties
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_r
        i = j
    sum_pos_ranks = float(ranks[y_sorted].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)


@dataclass
class TacticalValueMLP:
    w1: np.ndarray       # (D, 112) float32
    b1: np.ndarray       # (112,) float32
    w2: np.ndarray       # (112, 56) float32
    b2: np.ndarray       # (56,) float32
    w3: np.ndarray       # (56, 2) float32
    b3: np.ndarray       # (2,) float32
    mean: np.ndarray     # (D,) float32
    std: np.ndarray      # (D,) float32
    hp_target_mode: str = 'dhp'   # 'dhp' or 'endhp'
    clip_z: float = 8.0
    state_only: bool = False
    schema_version: str = FEATURE_SCHEMA_VERSION
    schema_sha256: str = FEATURE_SCHEMA_SHA256

    def standardize(self, X: np.ndarray) -> np.ndarray:
        Xc = _clamp_for_dim(np.asarray(X, dtype=np.float32))
        z = (Xc - self.mean) / self.std
        z = np.clip(z, -self.clip_z, self.clip_z).astype(np.float32, copy=False)
        sdim = _state_dim_for_dim(z.shape[-1])
        if self.state_only and z.shape[-1] > sdim:
            z = z.copy()
            z[..., sdim:] = 0.0
        return z

    def forward_logits(self, X: np.ndarray) -> np.ndarray:
        """Return raw (K, 2) float32 outputs: [surv_logit, hp_pred]."""
        z = self.standardize(X)
        h1 = np.maximum(0.0, z @ self.w1 + self.b1)
        h2 = np.maximum(0.0, h1 @ self.w2 + self.b2)
        return (h2 @ self.w3 + self.b3).astype(np.float32, copy=False)

    @property
    def has_win_head(self) -> bool:
        return self.w3.shape[1] >= 3

    def predict_batch(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (p_surv: float32[K], hp_pred: float32[K])."""
        out = self.forward_logits(X)
        p_surv = _sigmoid(out[:, 0]).astype(np.float32, copy=False)
        hp_pred = out[:, 1].astype(np.float32, copy=False)
        return p_surv, hp_pred

    def predict_batch_3head(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Return (p_surv: float32[K], hp_pred: float32[K], p_win: Optional[float32[K]])."""
        out = self.forward_logits(X)
        p_surv = _sigmoid(out[:, 0]).astype(np.float32, copy=False)
        hp_pred = out[:, 1].astype(np.float32, copy=False)
        p_win = _sigmoid(out[:, 2]).astype(np.float32, copy=False) if out.shape[1] >= 3 else None
        return p_surv, hp_pred, p_win

    def score_actions(
        self,
        X: np.ndarray,
        *,
        alpha_surv: float = 1.0,
        alpha_hp: float = 1.0,
    ) -> np.ndarray:
        """Bounded scalar tactical leaf score per candidate action."""
        out = self.forward_logits(X)
        # Centered survival probability + bounded logit blend prevents extreme blowups.
        p_surv = _sigmoid(out[:, 0])
        surv_term = np.clip(out[:, 0], -5.0, 5.0) * 0.25 + (p_surv - 0.5)
        hp_term = np.clip(out[:, 1], -1.5, 1.5)
        return (alpha_surv * surv_term + alpha_hp * hp_term).astype(np.float32, copy=False)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            w1=self.w1.astype(np.float32),
            b1=self.b1.astype(np.float32),
            w2=self.w2.astype(np.float32),
            b2=self.b2.astype(np.float32),
            w3=self.w3.astype(np.float32),
            b3=self.b3.astype(np.float32),
            mean=self.mean.astype(np.float32),
            std=self.std.astype(np.float32),
            hp_target_mode=np.array(self.hp_target_mode),
            clip_z=np.array(self.clip_z, dtype=np.float32),
            state_only=np.array(bool(self.state_only)),
            schema_version=np.array(self.schema_version),
            schema_sha256=np.array(self.schema_sha256),
        )

    @classmethod
    def load(cls, path: str | Path) -> 'TacticalValueMLP':
        data = np.load(path, allow_pickle=False)
        sha = str(data['schema_sha256'].item())
        w1 = data['w1'].astype(np.float32)
        _, expected_sha = _schema_for_dim(w1.shape[0])
        if sha != expected_sha:
            raise ValueError(
                f'TacticalValueMLP schema mismatch: weights={sha} != code={expected_sha} (dim={w1.shape[0]})'
            )
        return cls(
            w1=w1,
            b1=data['b1'].astype(np.float32),
            w2=data['w2'].astype(np.float32),
            b2=data['b2'].astype(np.float32),
            w3=data['w3'].astype(np.float32),
            b3=data['b3'].astype(np.float32),
            mean=data['mean'].astype(np.float32),
            std=data['std'].astype(np.float32),
            hp_target_mode=str(data['hp_target_mode'].item()),
            clip_z=float(data['clip_z'].item()),
            state_only=bool(data['state_only'].item()) if 'state_only' in data else False,
            schema_version=str(data['schema_version'].item()),
            schema_sha256=sha,
        )


_MODEL_CACHE: Dict[str, Optional[TacticalValueMLP]] = {}


def get_cached_model(path: str) -> Optional[TacticalValueMLP]:
    if not path:
        return None
    if path not in _MODEL_CACHE:
        p = Path(path)
        if not p.is_absolute() and not p.exists():
            p = Path(__file__).resolve().parent / path
        if not p.exists():
            _MODEL_CACHE[path] = None
        else:
            _MODEL_CACHE[path] = TacticalValueMLP.load(p)
    return _MODEL_CACHE[path]


def _smooth_l1_loss_and_grad(pred: np.ndarray, target: np.ndarray, beta: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    diff = pred - target
    ad = np.abs(diff)
    quad = ad < beta
    loss = np.where(quad, 0.5 * (diff * diff) / beta, ad - 0.5 * beta)
    grad = np.where(quad, diff / beta, np.sign(diff))
    return loss, grad


def evaluate_mlp(
    model: TacticalValueMLP,
    X: np.ndarray,
    y_surv: np.ndarray,
    y_hp: np.ndarray,
    weights: np.ndarray,
    huber_beta: float = 0.1,
) -> Dict[str, float]:
    out = model.forward_logits(X)
    logits = out[:, 0].astype(np.float64)
    hp_pred = out[:, 1].astype(np.float64)
    ys = y_surv.astype(np.float64)
    yh = y_hp.astype(np.float64)
    w = weights.astype(np.float64)
    w_sum = max(1e-12, float(w.sum()))

    # Numerically stable weighted BCE
    bce = np.maximum(logits, 0.0) - logits * ys + np.log1p(np.exp(-np.abs(logits)))
    bce_mean = float((bce * w).sum() / w_sum)
    p_surv = _sigmoid(logits)
    auc = _roc_auc(ys, p_surv)
    huber, _ = _smooth_l1_loss_and_grad(hp_pred, yh, beta=huber_beta)
    huber_mean = float((huber * w).sum() / w_sum)
    mae = float((np.abs(hp_pred - yh) * w).sum() / w_sum)
    return dict(
        bce=bce_mean,
        auc=auc,
        huber=huber_mean,
        hp_mae=mae,
        n=int(len(ys)),
        pos_rate=float(ys.mean()) if len(ys) else float('nan'),
    )


def train_tactical_mlp(
    X_train: np.ndarray,
    y_surv_train: np.ndarray,
    y_hp_train: np.ndarray,
    w_train: np.ndarray,
    X_val: np.ndarray,
    y_surv_val: np.ndarray,
    y_hp_val: np.ndarray,
    w_val: np.ndarray,
    *,
    hp_target_mode: str = 'dhp',
    hidden1: int = 112,
    hidden2: int = 56,
    epochs: int = 25,
    batch_size: int = 512,
    lr: float = 2e-3,
    min_lr: float = 1e-4,
    weight_decay: float = 1e-3,
    hp_loss_weight: float = 2.0,
    huber_beta: float = 0.1,
    dropout: float = 0.0,
    state_only: bool = False,
    seed: int = 42,
) -> Tuple[TacticalValueMLP, Dict[str, float]]:
    """Train a D->hidden1->hidden2->2 Leaf Value MLP in pure NumPy (Adam + cosine LR)."""
    rng = np.random.default_rng(seed)
    Xtr_c = _clamp_for_dim(X_train)
    mean = Xtr_c.mean(axis=0).astype(np.float32)
    std = Xtr_c.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    Xtr_z = np.clip((Xtr_c - mean) / std, -8.0, 8.0).astype(np.float32)
    d = Xtr_z.shape[1]
    assert d in (FEATURE_DIM, FEATURE_DIM_V2), f'Expected dim {FEATURE_DIM} or {FEATURE_DIM_V2}, got {d}'
    sdim = _state_dim_for_dim(d)
    schema_ver, schema_sha = _schema_for_dim(d)
    if state_only and d > sdim:
        Xtr_z[:, sdim:] = 0.0

    # He initialization for ReLU layers, small Xavier for output head
    params = [
        (rng.normal(0.0, math.sqrt(2.0 / d), (d, hidden1))).astype(np.float32),
        np.zeros(hidden1, dtype=np.float32),
        (rng.normal(0.0, math.sqrt(2.0 / hidden1), (hidden1, hidden2))).astype(np.float32),
        np.zeros(hidden2, dtype=np.float32),
        (rng.normal(0.0, math.sqrt(1.0 / hidden2), (hidden2, 2))).astype(np.float32),
        np.zeros(2, dtype=np.float32),
    ]
    # Initialize survival bias to empirical log-odds for fast calibration
    pos_p = float(np.clip(np.average(y_surv_train, weights=w_train), 1e-4, 1.0 - 1e-4))
    params[5][0] = math.log(pos_p / (1.0 - pos_p))
    params[5][1] = float(np.average(y_hp_train, weights=w_train))

    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n = len(Xtr_z)
    steps_per_epoch = max(1, (n + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * steps_per_epoch)
    step = 0

    best_val_loss = float('inf')
    best_params = [p.copy() for p in params]
    best_metrics: Dict[str, float] = {}

    y_surv_tr = y_surv_train.astype(np.float32)
    y_hp_tr = y_hp_train.astype(np.float32)
    w_tr = w_train.astype(np.float32)

    for epoch in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = Xtr_z[idx]
            ysb = y_surv_tr[idx]
            yhb = y_hp_tr[idx]
            wb = w_tr[idx]
            w_norm = wb / max(1e-8, float(wb.sum()))

            w1, b1, w2, b2, w3, b3 = params
            z1 = xb @ w1 + b1
            h1 = np.maximum(0.0, z1)
            if dropout > 0.0:
                keep = np.float32(1.0 - dropout)
                m1 = (rng.random(h1.shape) < keep).astype(np.float32) / keep
                h1_d = h1 * m1
            else:
                h1_d = h1
            z2 = h1_d @ w2 + b2
            h2 = np.maximum(0.0, z2)
            if dropout > 0.0:
                m2 = (rng.random(h2.shape) < keep).astype(np.float32) / keep
                h2_d = h2 * m2
            else:
                h2_d = h2
            out = h2_d @ w3 + b3

            # Gradients wrt out (B, 2)
            p_surv = _sigmoid(out[:, 0])
            g_surv = (p_surv - ysb) * w_norm
            _, g_hp_raw = _smooth_l1_loss_and_grad(out[:, 1], yhb, beta=huber_beta)
            g_hp = (hp_loss_weight * g_hp_raw) * w_norm
            dout = np.stack([g_surv, g_hp], axis=1).astype(np.float32)

            gw3 = h2_d.T @ dout + weight_decay * w3
            gb3 = dout.sum(axis=0)
            dh2 = dout @ w3.T
            if dropout > 0.0:
                dh2 = dh2 * m2
            dz2 = dh2 * (z2 > 0.0)
            gw2 = h1_d.T @ dz2 + weight_decay * w2
            gb2 = dz2.sum(axis=0)
            dh1 = dz2 @ w2.T
            if dropout > 0.0:
                dh1 = dh1 * m1
            dz1 = dh1 * (z1 > 0.0)
            gw1 = xb.T @ dz1 + weight_decay * w1
            gb1 = dz1.sum(axis=0)

            grads = [gw1, gb1, gw2, gb2, gw3, gb3]
            step += 1
            cos_frac = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / total_steps))
            cur_lr = min_lr + (lr - min_lr) * cos_frac
            b1_corr = 1.0 - beta1 ** step
            b2_corr = 1.0 - beta2 ** step
            for i in range(6):
                m_adam[i] = beta1 * m_adam[i] + (1.0 - beta1) * grads[i]
                v_adam[i] = beta2 * v_adam[i] + (1.0 - beta2) * (grads[i] * grads[i])
                m_hat = m_adam[i] / b1_corr
                v_hat = v_adam[i] / b2_corr
                params[i] -= np.float32(cur_lr) * m_hat / (np.sqrt(v_hat) + eps)

        cand = TacticalValueMLP(
            w1=params[0], b1=params[1], w2=params[2], b2=params[3],
            w3=params[4], b3=params[5], mean=mean, std=std,
            hp_target_mode=hp_target_mode,
            state_only=state_only,
            schema_version=schema_ver,
            schema_sha256=schema_sha,
        )
        vm = evaluate_mlp(cand, X_val, y_surv_val, y_hp_val, w_val, huber_beta=huber_beta)
        val_total = vm['bce'] + hp_loss_weight * vm['huber']
        if val_total < best_val_loss:
            best_val_loss = val_total
            best_params = [p.copy() for p in params]
            best_metrics = dict(vm, best_epoch=epoch + 1, val_total=val_total)

    if state_only and best_params[0].shape[0] > sdim:
        best_params[0][sdim:, :] = 0.0

    best_model = TacticalValueMLP(
        w1=best_params[0], b1=best_params[1], w2=best_params[2], b2=best_params[3],
        w3=best_params[4], b3=best_params[5], mean=mean, std=std,
        hp_target_mode=hp_target_mode,
        state_only=state_only,
        schema_version=schema_ver,
        schema_sha256=schema_sha,
    )
    return best_model, best_metrics
