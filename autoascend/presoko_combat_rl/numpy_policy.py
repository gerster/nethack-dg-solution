"""Pure-NumPy inference for PreSokoCombatRL (~1.4M-param IMPALA-ResNet-SE + Center-Skip + GRU-256).

Zero PyTorch dependency at inference time; exact <1e-4 parity with PyTorch model.py.
Uses pre-fused (384, 32) monster table = [SiLU(enc_proj(MON_ENC_TABLE)), mon_emb] for O(1) lookup!
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .actions import NUM_ACTIONS
from .features import (
    CONV_IN_CHANNELS,
    GRID_CONT_CHANNELS,
    GRID_HALF,
    GRID_SIZE,
    GRID_SPECIES_CHANNEL,
    MON_FUSED_DIM,
    MON_VOCAB_SIZE,
    SCHEMA_SHA256,
    VEC_DIM,
)

C1 = 48
C2 = 96
C3 = 128
SE2_RED = 24
SE3_RED = 32
PROJ_C = 32
SPATIAL_DIM = 256
CENTER_DIM = 128
VEC_HIDDEN_DIM = 128
FUSE_DIM = 256
HIDDEN_DIM = 256
HEAD_HIDDEN_DIM = 128
MASK_LOGIT_FILL = -1e9


_F32_NEG20 = np.float32(-20.0)
_F32_POS20 = np.float32(20.0)
_F32_ONE = np.float32(1.0)


def _silu(x: np.ndarray) -> np.ndarray:
    out = np.clip(x, _F32_NEG20, _F32_POS20)
    np.negative(out, out=out)
    np.exp(out, out=out)
    out += _F32_ONE
    np.divide(x, out, out=out)
    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.clip(x, _F32_NEG20, _F32_POS20)
    np.negative(out, out=out)
    np.exp(out, out=out)
    out += _F32_ONE
    np.reciprocal(out, out=out)
    return out


def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean()
    diff = x - mu
    var = float(np.dot(diff, diff)) / float(diff.size)
    return diff * np.float32(1.0 / np.sqrt(var + eps)) * w + b


def _conv3x3_2d(x: np.ndarray, w2d: np.ndarray, b: np.ndarray, stride: int = 1) -> np.ndarray:
    """Fast pure-NumPy 3x3 Conv2d using contiguous slice-based im2col BLAS matmul."""
    c_in, H, W = x.shape
    c_out = w2d.shape[0]
    xp = np.zeros((c_in, H + 2, W + 2), dtype=np.float32)
    xp[:, 1:H + 1, 1:W + 1] = x
    H_out = (H + 2 - 3) // stride + 1
    W_out = (W + 2 - 3) // stride + 1
    cols = np.empty((c_in, 9, H_out, W_out), dtype=np.float32)
    if stride == 1:
        cols[:, 0] = xp[:, 0:H_out, 0:W_out]
        cols[:, 1] = xp[:, 0:H_out, 1:W_out + 1]
        cols[:, 2] = xp[:, 0:H_out, 2:W_out + 2]
        cols[:, 3] = xp[:, 1:H_out + 1, 0:W_out]
        cols[:, 4] = xp[:, 1:H_out + 1, 1:W_out + 1]
        cols[:, 5] = xp[:, 1:H_out + 1, 2:W_out + 2]
        cols[:, 6] = xp[:, 2:H_out + 2, 0:W_out]
        cols[:, 7] = xp[:, 2:H_out + 2, 1:W_out + 1]
        cols[:, 8] = xp[:, 2:H_out + 2, 2:W_out + 2]
    else:
        he = H_out * stride
        we = W_out * stride
        cols[:, 0] = xp[:, 0:he:stride, 0:we:stride]
        cols[:, 1] = xp[:, 0:he:stride, 1:we + 1:stride]
        cols[:, 2] = xp[:, 0:he:stride, 2:we + 2:stride]
        cols[:, 3] = xp[:, 1:he + 1:stride, 0:we:stride]
        cols[:, 4] = xp[:, 1:he + 1:stride, 1:we + 1:stride]
        cols[:, 5] = xp[:, 1:he + 1:stride, 2:we + 2:stride]
        cols[:, 6] = xp[:, 2:he + 2:stride, 0:we:stride]
        cols[:, 7] = xp[:, 2:he + 2:stride, 1:we + 1:stride]
        cols[:, 8] = xp[:, 2:he + 2:stride, 2:we + 2:stride]
    out = w2d @ cols.reshape(c_in * 9, H_out * W_out)
    out += b[:, None]
    return out.reshape(c_out, H_out, W_out)


def _conv3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1) -> np.ndarray:
    c_out = w.shape[0]
    return _conv3x3_2d(x, w.reshape(c_out, -1), b, stride=stride)


def _conv1x1(x: np.ndarray, w2d: np.ndarray, b: np.ndarray) -> np.ndarray:
    c_in, H, W = x.shape
    c_out = w2d.shape[0]
    out = w2d @ x.reshape(c_in, H * W)
    out += b[:, None]
    return out.reshape(c_out, H, W)


def _se_block(x: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    gap = x.mean(axis=(1, 2))
    s = _sigmoid(w2 @ _silu(w1 @ gap + b1) + b2)
    return x * s[:, None, None]


class NumpyPreSokoCombatPolicy:
    """Pure-NumPy recurrent actor-critic policy loaded from .npz."""

    def __init__(self, weights: Dict[str, np.ndarray]) -> None:
        self.w = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in weights.items() if k != 'schema_sha256'}
        sha = weights.get('schema_sha256')
        self.schema_sha256 = str(sha.item()) if (sha is not None and sha.ndim == 0) else str(sha or SCHEMA_SHA256)
        self._w2d = {
            k: np.ascontiguousarray(v.reshape(v.shape[0], -1), dtype=np.float32)
            for k, v in self.w.items()
            if v.ndim == 4
        }

    def init_hidden(self) -> np.ndarray:
        return np.zeros((HIDDEN_DIM,), dtype=np.float32)

    def forward(
        self,
        grid: np.ndarray,
        vec: np.ndarray,
        h_prev: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        w = self.w
        w2d = self._w2d
        cont = grid[:GRID_CONT_CHANNELS].astype(np.float32, copy=False)
        sids = np.clip(grid[GRID_SPECIES_CHANNEL].astype(np.int32), 0, MON_VOCAB_SIZE - 1)
        # Fused (384, 32) -> (21, 21, 32) -> (32, 21, 21)
        m_emb = w['mon_fused_table'][sids].transpose(2, 0, 1)
        x_in = np.concatenate([cont, m_emb], axis=0)  # (56, 21, 21)

        # Stage 1: 21x21 @48
        h1 = _conv3x3_2d(x_in, w2d['conv_stem_w'], w['conv_stem_b'], stride=1)
        r1 = _conv3x3_2d(_silu(h1), w2d['res1a_w'], w['res1a_b'], stride=1)
        h1 = h1 + _conv3x3_2d(_silu(r1), w2d['res1b_w'], w['res1b_b'], stride=1)

        # Stage 2: 11x11 @96 + SE
        h2 = _conv3x3_2d(_silu(h1), w2d['down1_w'], w['down1_b'], stride=2)
        r2 = _conv3x3_2d(_silu(h2), w2d['res2a_w'], w['res2a_b'], stride=1)
        r2 = _conv3x3_2d(_silu(r2), w2d['res2b_w'], w['res2b_b'], stride=1)
        h2 = h2 + _se_block(r2, w['se2_fc1_w'], w['se2_fc1_b'], w['se2_fc2_w'], w['se2_fc2_b'])

        # Stage 3: 6x6 @128 + SE -> 1x1 @32 -> 256
        h3 = _conv3x3_2d(_silu(h2), w2d['down2_w'], w['down2_b'], stride=2)
        r3 = _conv3x3_2d(_silu(h3), w2d['res3a_w'], w['res3a_b'], stride=1)
        r3 = _conv3x3_2d(_silu(r3), w2d['res3b_w'], w['res3b_b'], stride=1)
        h3 = h3 + _se_block(r3, w['se3_fc1_w'], w['se3_fc1_b'], w['se3_fc2_w'], w['se3_fc2_b'])
        hp = _silu(_conv1x1(_silu(h3), w2d['proj_1x1_w'], w['proj_1x1_b'])).reshape(-1)
        sp = _silu(_layernorm(w['spatial_fc_w'] @ hp + w['spatial_fc_b'], w['spatial_ln_w'], w['spatial_ln_b']))

        # 3x3 un-downsampled center-ring skip
        c_patch = x_in[:, GRID_HALF - 1:GRID_HALF + 2, GRID_HALF - 1:GRID_HALF + 2].reshape(-1)
        cp = _silu(_layernorm(w['center_fc_w'] @ c_patch + w['center_fc_b'], w['center_ln_w'], w['center_ln_b']))

        # Vector MLP
        v1 = _silu(_layernorm(w['vec_fc1_w'] @ vec + w['vec_fc1_b'], w['vec_ln1_w'], w['vec_ln1_b']))
        vp = _silu(_layernorm(w['vec_fc2_w'] @ v1 + w['vec_fc2_b'], w['vec_ln2_w'], w['vec_ln2_b']))

        # Fusion + GRUCell
        fu = _silu(_layernorm(w['fuse_fc_w'] @ np.concatenate([sp, cp, vp]) + w['fuse_fc_b'], w['fuse_ln_w'], w['fuse_ln_b']))
        gi = w['gru_w_ih'] @ fu + w['gru_b_ih']
        gh = w['gru_w_hh'] @ h_prev + w['gru_b_hh']
        H = HIDDEN_DIM
        r_g = _sigmoid(gi[:H] + gh[:H])
        z_g = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
        n_g = np.tanh(gi[2 * H:] + r_g * gh[2 * H:])
        h_new = ((1.0 - z_g) * n_g + z_g * h_prev).astype(np.float32)

        # Actor & Critic heads
        ah = _silu(_layernorm(w['actor_fc1_w'] @ h_new + w['actor_fc1_b'], w['actor_ln1_w'], w['actor_ln1_b']))
        logits = (w['actor_out_w'] @ ah + w['actor_out_b']).astype(np.float64)
        if mask is not None:
            logits = np.where(mask, logits, MASK_LOGIT_FILL)

        ch = _silu(_layernorm(w['critic_fc1_w'] @ h_new + w['critic_fc1_b'], w['critic_ln1_w'], w['critic_ln1_b']))
        val = float((w['critic_out_w'] @ ch + w['critic_out_b'])[0])
        return logits.astype(np.float32), val, h_new

    def select_action(
        self,
        grid: np.ndarray,
        vec: np.ndarray,
        h_prev: np.ndarray,
        mask: np.ndarray,
        *,
        deterministic: bool = True,
        temperature: float = 1.0,
        mix_eps: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[int, float, float, np.ndarray]:
        logits, val, h_new = self.forward(grid, vec, h_prev, mask)
        m = np.asarray(mask, dtype=bool)
        if not m.any():
            m = np.ones((NUM_ACTIONS,), dtype=bool)
        lg = logits.astype(np.float64)
        if deterministic:
            act = int(np.argmax(np.where(m, lg, -1e18)))
            mx = np.max(lg[m])
            logp = float(lg[act] - (mx + np.log(np.sum(np.exp(lg[m] - mx)))))
            return act, logp, val, h_new
        t = max(1e-3, float(temperature))
        scaled = np.where(m, lg / t, -1e18)
        mx = np.max(scaled[m])
        ex = np.where(m, np.exp(scaled - mx), 0.0)
        probs = ex / np.sum(ex)
        if mix_eps > 0.0:
            n_valid = max(1, int(np.sum(m)))
            unif = np.where(m, 1.0 / n_valid, 0.0)
            probs = (1.0 - mix_eps) * probs + mix_eps * unif
            probs = probs / max(1e-12, float(np.sum(probs)))
        gen = rng if rng is not None else np.random.default_rng()
        act = int(gen.choice(NUM_ACTIONS, p=probs))
        # Policy logp under unscaled logits so PPO ratio starts at 1.0 and rewards successful rare rescues!
        mx0 = np.max(lg[m])
        logp = float(lg[act] - (mx0 + np.log(np.sum(np.exp(lg[m] - mx0)))))
        return act, logp, val, h_new

    def save(self, path: str | Path) -> None:
        out = dict(self.w)
        out['schema_sha256'] = np.array(self.schema_sha256)
        np.savez(str(path), **out)

    @classmethod
    def load(cls, path: str | Path) -> 'NumpyPreSokoCombatPolicy':
        data = np.load(str(path), allow_pickle=False)
        return cls({k: data[k] for k in data.files})


@lru_cache(maxsize=4)
def load_cached_presoko_combat_policy(path: str) -> NumpyPreSokoCombatPolicy:
    return NumpyPreSokoCombatPolicy.load(path)
