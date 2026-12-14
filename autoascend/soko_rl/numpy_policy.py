"""Pure-NumPy recurrent IMPALA-ResNet-SE + Monster Species Embedding + Center-Skip + GRU-512 inference (v4).

Zero PyTorch / GPU dependency at evaluation or rollout time.
Matches autoascend.soko_rl.model.Soko41ActorCritic (~5.99M params) to < 1e-5 max abs diff
via preallocated im2col + BLAS SGEMM. Also includes LegacyV3NumpyPolicy for bit-identical
v3 (26ch) weight inference (e.g. r2 / r3 in Track A router & Track B BC distillation).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np

from .actions import NUM_ACTIONS
from .features import (
    CONV_IN_CHANNELS,
    GRID_CHANNELS,
    GRID_CONT_CHANNELS,
    GRID_HALF,
    GRID_SIZE,
    GRID_SPECIES_CHANNEL,
    MON_EMB_DIM,
    MON_VOCAB_SIZE,
    SCHEMA_SHA256,
    VEC_DIM,
)

LEGACY_V3_GRID_CHANNELS = 26
LEGACY_V3_SCHEMA_SHA256 = 'res6m_se_5bf65e77e3b24bac'
WEIGHTS_SCHEMA_SHA256 = f'res6m_se_v4_{SCHEMA_SHA256}'
C1 = 96
C2 = 192
C3 = 256
PROJ_C = 64
SE2_RED = 48
SE3_RED = 64
SPATIAL_DIM = 384
CENTER_DIM = 128
VEC_HIDDEN_DIM = 256
FUSE_DIM = 512
HIDDEN_DIM = 512
HEAD_HIDDEN_DIM = 256
MASK_LOGIT_FILL = -1e9

_BASE_WEIGHT_KEYS = (
    # Spatial stem + 3 IMPALA residual stages with SE attention (21x21 @96 -> 11x11 @192 -> 6x6 @256 -> 1x1 @64)
    'conv_stem_w', 'conv_stem_b',
    'res1a_w', 'res1a_b', 'res1b_w', 'res1b_b',
    'down1_w', 'down1_b',
    'res2a_w', 'res2a_b', 'res2b_w', 'res2b_b',
    'se2_fc1_w', 'se2_fc1_b', 'se2_fc2_w', 'se2_fc2_b',
    'down2_w', 'down2_b',
    'res3a_w', 'res3a_b', 'res3b_w', 'res3b_b',
    'se3_fc1_w', 'se3_fc1_b', 'se3_fc2_w', 'se3_fc2_b',
    'proj_1x1_w', 'proj_1x1_b',
    'spatial_fc_w', 'spatial_fc_b', 'spatial_ln_w', 'spatial_ln_b',
    # Hero 3x3 un-downsampled center-ring skip
    'center_fc_w', 'center_fc_b', 'center_ln_w', 'center_ln_b',
    # 2-layer Vector MLP
    'vec_fc1_w', 'vec_fc1_b', 'vec_ln1_w', 'vec_ln1_b',
    'vec_fc2_w', 'vec_fc2_b', 'vec_ln2_w', 'vec_ln2_b',
    # Fusion + GRU-512
    'fuse_fc_w', 'fuse_fc_b', 'fuse_ln_w', 'fuse_ln_b',
    'gru_w_ih', 'gru_w_hh', 'gru_b_ih', 'gru_b_hh',
    # Decoupled 2-layer Actor & Critic heads
    'actor_fc1_w', 'actor_fc1_b', 'actor_ln1_w', 'actor_ln1_b',
    'actor_out_w', 'actor_out_b',
    'critic_fc1_w', 'critic_fc1_b', 'critic_ln1_w', 'critic_ln1_b',
    'critic_out_w', 'critic_out_b',
)

REQUIRED_WEIGHT_KEYS = ('mon_emb_w',) + _BASE_WEIGHT_KEYS

_WEIGHTS_CACHE: Dict[str, Dict[str, np.ndarray]] = {}


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean()
    diff = x - mean
    var = float(np.dot(diff, diff)) / float(x.shape[0])
    return (diff / np.sqrt(var + eps)) * w + b


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = float(np.max(logits))
    shifted = logits - m
    lse = m + float(np.log(np.sum(np.exp(shifted))))
    return logits - lse


class NumpySoko41Policy:
    """Pure-NumPy forward pass for Soko41ActorCritic v4 (~5.99M params, 30ch + 16d species emb + SE + GRU-512)."""

    hidden_dim: int = HIDDEN_DIM
    _is_legacy_v3: bool = False

    def __init__(
        self,
        weights: Dict[str, np.ndarray],
        *,
        expected_schema: Optional[str] = WEIGHTS_SCHEMA_SHA256,
    ) -> None:
        req_keys = _BASE_WEIGHT_KEYS if self._is_legacy_v3 else REQUIRED_WEIGHT_KEYS
        if expected_schema is not None and 'schema_sha256' in weights:
            got = str(weights['schema_sha256'].item() if isinstance(weights['schema_sha256'], np.ndarray) else weights['schema_sha256'])
            if got != expected_schema:
                raise ValueError(
                    f'Soko41RL schema mismatch: weights have {got!r}, code expects {expected_schema!r}'
                )
        for k in req_keys:
            if k not in weights:
                raise KeyError(f'Missing required weight key {k!r} in Soko41RL weights')

        def _conv_w(name: str, c_out: int, c_in: int) -> np.ndarray:
            arr = np.ascontiguousarray(weights[name], dtype=np.float32)
            assert arr.shape == (c_out, c_in, 3, 3), (name, arr.shape)
            return np.ascontiguousarray(arr.reshape(c_out, c_in * 9))

        def _conv_b(name: str) -> np.ndarray:
            return np.ascontiguousarray(weights[name], dtype=np.float32)[:, None]

        def _vec(name: str) -> np.ndarray:
            return np.ascontiguousarray(weights[name], dtype=np.float32)

        self._conv_in_c = LEGACY_V3_GRID_CHANNELS if self._is_legacy_v3 else CONV_IN_CHANNELS
        if self._is_legacy_v3:
            self.mon_emb_w = None
        else:
            self.mon_emb_w = np.ascontiguousarray(weights['mon_emb_w'], dtype=np.float32)
            assert self.mon_emb_w.shape == (MON_VOCAB_SIZE, MON_EMB_DIM), self.mon_emb_w.shape

        # Stage 1: 21x21 @(46 -> 96) [or (26 -> 96) for legacy v3]
        self.conv_stem_w = _conv_w('conv_stem_w', C1, self._conv_in_c)
        self.conv_stem_b = _conv_b('conv_stem_b')
        self.res1a_w = _conv_w('res1a_w', C1, C1)
        self.res1a_b = _conv_b('res1a_b')
        self.res1b_w = _conv_w('res1b_w', C1, C1)
        self.res1b_b = _conv_b('res1b_b')

        # Stage 2: 11x11 @192 + SE(192->48->192)
        self.down1_w = _conv_w('down1_w', C2, C1)
        self.down1_b = _conv_b('down1_b')
        self.res2a_w = _conv_w('res2a_w', C2, C2)
        self.res2a_b = _conv_b('res2a_b')
        self.res2b_w = _conv_w('res2b_w', C2, C2)
        self.res2b_b = _conv_b('res2b_b')
        self.se2_fc1_w = _vec('se2_fc1_w')
        self.se2_fc1_b = _vec('se2_fc1_b')
        self.se2_fc2_w = _vec('se2_fc2_w')
        self.se2_fc2_b = _vec('se2_fc2_b')

        # Stage 3: 6x6 @256 + SE(256->64->256) -> 1x1 @64
        self.down2_w = _conv_w('down2_w', C3, C2)
        self.down2_b = _conv_b('down2_b')
        self.res3a_w = _conv_w('res3a_w', C3, C3)
        self.res3a_b = _conv_b('res3a_b')
        self.res3b_w = _conv_w('res3b_w', C3, C3)
        self.res3b_b = _conv_b('res3b_b')
        self.se3_fc1_w = _vec('se3_fc1_w')
        self.se3_fc1_b = _vec('se3_fc1_b')
        self.se3_fc2_w = _vec('se3_fc2_w')
        self.se3_fc2_b = _vec('se3_fc2_b')

        p1 = np.ascontiguousarray(weights['proj_1x1_w'], dtype=np.float32)
        assert p1.shape == (PROJ_C, C3, 1, 1), p1.shape
        self.proj_1x1_w = np.ascontiguousarray(p1.reshape(PROJ_C, C3))
        self.proj_1x1_b = _conv_b('proj_1x1_b')

        # Spatial FC + LN
        self.spatial_fc_w = _vec('spatial_fc_w')
        self.spatial_fc_b = _vec('spatial_fc_b')
        self.spatial_ln_w = _vec('spatial_ln_w')
        self.spatial_ln_b = _vec('spatial_ln_b')

        # 3x3 Center-ring skip FC + LN
        self.center_fc_w = _vec('center_fc_w')
        self.center_fc_b = _vec('center_fc_b')
        self.center_ln_w = _vec('center_ln_w')
        self.center_ln_b = _vec('center_ln_b')

        # 2-layer Vector MLP
        self.vec_fc1_w = _vec('vec_fc1_w')
        self.vec_fc1_b = _vec('vec_fc1_b')
        self.vec_ln1_w = _vec('vec_ln1_w')
        self.vec_ln1_b = _vec('vec_ln1_b')
        self.vec_fc2_w = _vec('vec_fc2_w')
        self.vec_fc2_b = _vec('vec_fc2_b')
        self.vec_ln2_w = _vec('vec_ln2_w')
        self.vec_ln2_b = _vec('vec_ln2_b')

        # Fusion + GRU-512
        self.fuse_fc_w = _vec('fuse_fc_w')
        self.fuse_fc_b = _vec('fuse_fc_b')
        self.fuse_ln_w = _vec('fuse_ln_w')
        self.fuse_ln_b = _vec('fuse_ln_b')
        self.gru_w_ih = _vec('gru_w_ih')
        self.gru_w_hh = _vec('gru_w_hh')
        self.gru_b_ih = _vec('gru_b_ih')
        self.gru_b_hh = _vec('gru_b_hh')

        # Decoupled 2-layer Actor & Critic heads
        self.actor_fc1_w = _vec('actor_fc1_w')
        self.actor_fc1_b = _vec('actor_fc1_b')
        self.actor_ln1_w = _vec('actor_ln1_w')
        self.actor_ln1_b = _vec('actor_ln1_b')
        self.actor_out_w = _vec('actor_out_w')
        self.actor_out_b = _vec('actor_out_b')

        self.critic_fc1_w = _vec('critic_fc1_w')
        self.critic_fc1_b = _vec('critic_fc1_b')
        self.critic_ln1_w = _vec('critic_ln1_w')
        self.critic_ln1_b = _vec('critic_ln1_b')
        self.critic_out_w = _vec('critic_out_w').reshape(HEAD_HIDDEN_DIM)
        self.critic_out_b = float(np.asarray(weights['critic_out_b'], dtype=np.float32).reshape(-1)[0])

        assert self.center_fc_w.shape == (CENTER_DIM, self._conv_in_c * 9), self.center_fc_w.shape
        assert self.vec_fc1_w.shape == (VEC_HIDDEN_DIM, VEC_DIM), self.vec_fc1_w.shape
        assert self.actor_out_w.shape == (NUM_ACTIONS, HEAD_HIDDEN_DIM), self.actor_out_w.shape

        # Preallocated im2col scratch buffers (21x21 -> 11x11 -> 6x6; zero per-step allocations)
        self._x_in = np.empty((self._conv_in_c, GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self._pad_in = np.zeros((self._conv_in_c, GRID_SIZE + 2, GRID_SIZE + 2), dtype=np.float32)
        self._col_in = np.empty((self._conv_in_c, 9, 21, 21), dtype=np.float32)

        self._pad_c1_21 = np.zeros((C1, 23, 23), dtype=np.float32)
        self._col_c1_21 = np.empty((C1, 9, 21, 21), dtype=np.float32)
        self._col_c1_11 = np.empty((C1, 9, 11, 11), dtype=np.float32)

        self._pad_c2_11 = np.zeros((C2, 13, 13), dtype=np.float32)
        self._col_c2_11 = np.empty((C2, 9, 11, 11), dtype=np.float32)
        self._col_c2_6 = np.empty((C2, 9, 6, 6), dtype=np.float32)

        self._pad_c3_6 = np.zeros((C3, 8, 8), dtype=np.float32)
        self._col_c3_6 = np.empty((C3, 9, 6, 6), dtype=np.float32)

        self._fuse_in = np.empty((SPATIAL_DIM + CENTER_DIM + VEC_HIDDEN_DIM,), dtype=np.float32)

    def _prepare_spatial_input(self, g: np.ndarray) -> np.ndarray:
        if self._is_legacy_v3:
            self._x_in[:] = g[:LEGACY_V3_GRID_CHANNELS]
            return self._x_in
        self._x_in[:GRID_CONT_CHANNELS] = g[:GRID_CONT_CHANNELS]
        mon_ids = np.clip(np.rint(g[GRID_SPECIES_CHANNEL]).astype(np.int32), 0, MON_VOCAB_SIZE - 1)
        self._x_in[GRID_CONT_CHANNELS:] = self.mon_emb_w[mon_ids].transpose(2, 0, 1)
        return self._x_in

    @classmethod
    def from_npz(cls, path: Union[str, Path], *, use_cache: bool = True) -> 'NumpySoko41Policy':
        key = str(Path(path).resolve())
        if use_cache and key in _WEIGHTS_CACHE:
            return cls(_WEIGHTS_CACHE[key])
        with np.load(key, allow_pickle=False) as data:
            w = {k: data[k] for k in data.files}
        if use_cache:
            _WEIGHTS_CACHE[key] = w
        return cls(w)

    @staticmethod
    def init_hidden() -> np.ndarray:
        return np.zeros((HIDDEN_DIM,), dtype=np.float32)

    @staticmethod
    def _conv3x3(
        x: np.ndarray,
        w_col: np.ndarray,
        b_col: np.ndarray,
        pad_buf: np.ndarray,
        col_buf: np.ndarray,
        stride: int,
        h_out: int,
        w_out: int,
    ) -> np.ndarray:
        c_in, h_in, w_in = x.shape
        pad_buf[:, 1:h_in + 1, 1:w_in + 1] = x
        idx = 0
        for ky in range(3):
            y_end = ky + h_out * stride
            for kx in range(3):
                col_buf[:, idx, :, :] = pad_buf[:, ky:y_end:stride, kx:kx + w_out * stride:stride]
                idx += 1
        out = w_col @ col_buf.reshape(c_in * 9, h_out * w_out)
        out += b_col
        return out.reshape(w_col.shape[0], h_out, w_out)

    def _impala_resblock(
        self,
        x: np.ndarray,
        wa: np.ndarray,
        ba: np.ndarray,
        wb: np.ndarray,
        bb: np.ndarray,
        pad_buf: np.ndarray,
        col_buf: np.ndarray,
        hw: int,
    ) -> np.ndarray:
        """IMPALA pre-activation residual block: x + ConvB(ReLU(ConvA(ReLU(x))))."""
        h = np.maximum(x, 0.0)
        h = self._conv3x3(h, wa, ba, pad_buf, col_buf, 1, hw, hw)
        np.maximum(h, 0.0, out=h)
        h = self._conv3x3(h, wb, bb, pad_buf, col_buf, 1, hw, hw)
        h += x
        return h

    @staticmethod
    def _se_gate(
        x: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
    ) -> np.ndarray:
        """Squeeze-and-Excitation global channel attention."""
        s = x.mean(axis=(1, 2))
        h = w1 @ s + b1
        np.maximum(h, 0.0, out=h)
        g = _sigmoid(w2 @ h + b2).astype(np.float32, copy=False)
        return x * g[:, None, None]

    def forward(
        self,
        grid: np.ndarray,
        vec: np.ndarray,
        h: Optional[np.ndarray] = None,
        action_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        """Run one recurrent forward step."""
        g = np.asarray(grid, dtype=np.float32)
        v = np.asarray(vec, dtype=np.float32)
        h_prev = self.init_hidden() if h is None else np.asarray(h, dtype=np.float32)

        x_in = self._prepare_spatial_input(g)

        # Stage 1 (21x21 @96): Stem -> ResBlock1
        x = self._conv3x3(x_in, self.conv_stem_w, self.conv_stem_b, self._pad_in, self._col_in, 1, 21, 21)
        x = self._impala_resblock(x, self.res1a_w, self.res1a_b, self.res1b_w, self.res1b_b, self._pad_c1_21, self._col_c1_21, 21)

        # Stage 2 (11x11 @192): ReLU -> Down1(s=2) -> ResBlock2 -> SE2
        np.maximum(x, 0.0, out=x)
        x = self._conv3x3(x, self.down1_w, self.down1_b, self._pad_c1_21, self._col_c1_11, 2, 11, 11)
        x = self._impala_resblock(x, self.res2a_w, self.res2a_b, self.res2b_w, self.res2b_b, self._pad_c2_11, self._col_c2_11, 11)
        x = self._se_gate(x, self.se2_fc1_w, self.se2_fc1_b, self.se2_fc2_w, self.se2_fc2_b)

        # Stage 3 (6x6 @256): ReLU -> Down2(s=2) -> ResBlock3 -> SE3 -> ReLU -> 1x1 Proj(@64) -> ReLU
        np.maximum(x, 0.0, out=x)
        x = self._conv3x3(x, self.down2_w, self.down2_b, self._pad_c2_11, self._col_c2_6, 2, 6, 6)
        x = self._impala_resblock(x, self.res3a_w, self.res3a_b, self.res3b_w, self.res3b_b, self._pad_c3_6, self._col_c3_6, 6)
        x = self._se_gate(x, self.se3_fc1_w, self.se3_fc1_b, self.se3_fc2_w, self.se3_fc2_b)
        np.maximum(x, 0.0, out=x)

        p = self.proj_1x1_w @ x.reshape(C3, 36) + self.proj_1x1_b
        np.maximum(p, 0.0, out=p)

        # Spatial FC: 2304 -> 384 -> LN -> ReLU
        sp = self.spatial_fc_w @ p.reshape(PROJ_C * 36) + self.spatial_fc_b
        sp = _layer_norm(sp, self.spatial_ln_w, self.spatial_ln_b)
        np.maximum(sp, 0.0, out=sp)

        # Un-downsampled 3x3 center-ring skip around hero (hy, hx)
        c3 = x_in[:, GRID_HALF - 1:GRID_HALF + 2, GRID_HALF - 1:GRID_HALF + 2].reshape(self._conv_in_c * 9)
        cf = self.center_fc_w @ c3 + self.center_fc_b
        cf = _layer_norm(cf, self.center_ln_w, self.center_ln_b)
        np.maximum(cf, 0.0, out=cf)

        # 2-layer Vector MLP: 76 -> 256 -> 256
        vf = self.vec_fc1_w @ v + self.vec_fc1_b
        vf = _layer_norm(vf, self.vec_ln1_w, self.vec_ln1_b)
        np.maximum(vf, 0.0, out=vf)
        vf = self.vec_fc2_w @ vf + self.vec_fc2_b
        vf = _layer_norm(vf, self.vec_ln2_w, self.vec_ln2_b)
        np.maximum(vf, 0.0, out=vf)

        # Fusion: Concat(384 + 128 + 256 = 768) -> 512 -> LN -> ReLU
        self._fuse_in[:SPATIAL_DIM] = sp
        self._fuse_in[SPATIAL_DIM:SPATIAL_DIM + CENTER_DIM] = cf
        self._fuse_in[SPATIAL_DIM + CENTER_DIM:] = vf
        fu = self.fuse_fc_w @ self._fuse_in + self.fuse_fc_b
        fu = _layer_norm(fu, self.fuse_ln_w, self.fuse_ln_b)
        np.maximum(fu, 0.0, out=fu)

        # GRUCell(512 -> 512)
        gi = self.gru_w_ih @ fu + self.gru_b_ih
        gh = self.gru_w_hh @ h_prev + self.gru_b_hh
        i_r, i_z, i_n = gi[:HIDDEN_DIM], gi[HIDDEN_DIM:2 * HIDDEN_DIM], gi[2 * HIDDEN_DIM:]
        h_r, h_z, h_n = gh[:HIDDEN_DIM], gh[HIDDEN_DIM:2 * HIDDEN_DIM], gh[2 * HIDDEN_DIM:]
        r = _sigmoid(i_r + h_r)
        z = _sigmoid(i_z + h_z)
        n = np.tanh(i_n + r * h_n)
        h_next = ((1.0 - z) * n + z * h_prev).astype(np.float32, copy=False)

        # Decoupled 2-layer Actor head
        ah = self.actor_fc1_w @ h_next + self.actor_fc1_b
        ah = _layer_norm(ah, self.actor_ln1_w, self.actor_ln1_b)
        np.maximum(ah, 0.0, out=ah)
        logits = (self.actor_out_w @ ah + self.actor_out_b).astype(np.float32, copy=False)
        if action_mask is not None:
            m = np.asarray(action_mask, dtype=bool)
            if m.any():
                logits = np.where(m, logits, np.float32(MASK_LOGIT_FILL))

        # Decoupled 2-layer Critic head
        ch = self.critic_fc1_w @ h_next + self.critic_fc1_b
        ch = _layer_norm(ch, self.critic_ln1_w, self.critic_ln1_b)
        np.maximum(ch, 0.0, out=ch)
        value = float(np.dot(self.critic_out_w, ch) + self.critic_out_b)
        return logits, value, h_next

    def select_action(
        self,
        grid: np.ndarray,
        vec: np.ndarray,
        h: Optional[np.ndarray],
        action_mask: np.ndarray,
        *,
        deterministic: bool = True,
        rng: Optional[np.random.Generator] = None,
        temperature: float = 1.0,
    ) -> Tuple[int, float, float, np.ndarray]:
        """Select one masked action, returning (action_id, log_prob, value, h_next)."""
        logits, value, h_next = self.forward(grid, vec, h, action_mask)
        if temperature != 1.0 and temperature > 0.0:
            scaled = np.where(action_mask, logits / float(temperature), np.float32(MASK_LOGIT_FILL))
        else:
            scaled = logits
        log_probs = _log_softmax(scaled)
        if deterministic:
            action_id = int(np.argmax(scaled))
        else:
            probs = np.exp(log_probs)
            probs = np.where(action_mask, probs, 0.0)
            s = float(probs.sum())
            if s <= 0.0 or not np.isfinite(s):
                legal = np.flatnonzero(action_mask)
                action_id = int(legal[0]) if len(legal) > 0 else 19
            else:
                probs /= s
                g = rng if rng is not None else np.random.default_rng()
                action_id = int(g.choice(NUM_ACTIONS, p=probs))
        return action_id, float(log_probs[action_id]), value, h_next


class LegacyV3NumpyPolicy(NumpySoko41Policy):
    """Bit-identical pure-NumPy forward pass for banked v3 (26ch x 21x21, 5.95M) weights inside v4 runtime."""

    _is_legacy_v3: bool = True

    def __init__(
        self,
        weights: Dict[str, np.ndarray],
        *,
        expected_schema: Optional[str] = LEGACY_V3_SCHEMA_SHA256,
    ) -> None:
        super().__init__(weights, expected_schema=expected_schema)


def load_soko41_policy_dict(
    weights: Dict[str, np.ndarray],
    *,
    allow_legacy_v2: bool = False,
) -> Union[NumpySoko41Policy, LegacyV3NumpyPolicy]:
    """Auto-dispatch pure-NumPy policy loader supporting v4 (31ch+emb), legacy v3 (26ch), and optional v2."""
    raw_sch = weights.get('schema_sha256')
    sch = str(raw_sch.item() if isinstance(raw_sch, np.ndarray) else raw_sch) if raw_sch is not None else ''
    if sch == WEIGHTS_SCHEMA_SHA256 or ('mon_emb_w' in weights and not sch):
        return NumpySoko41Policy(weights)
    if sch == LEGACY_V3_SCHEMA_SHA256:
        return LegacyV3NumpyPolicy(weights)
    if allow_legacy_v2 and sch.startswith('res2m_'):
        from .legacy_v2_policy import LegacyV2NumpyPolicy
        return LegacyV2NumpyPolicy(weights)
    # Reject unknown/bad schema hashes via NumpySoko41Policy strict check
    return NumpySoko41Policy(weights)


def load_soko41_policy_npz(
    path: Union[str, Path],
    *,
    use_cache: bool = True,
    allow_legacy_v2: bool = False,
) -> Union[NumpySoko41Policy, LegacyV3NumpyPolicy]:
    key = str(Path(path).resolve())
    if use_cache and key in _WEIGHTS_CACHE:
        w = _WEIGHTS_CACHE[key]
    else:
        with np.load(key, allow_pickle=False) as data:
            w = {k: data[k] for k in data.files}
        if use_cache:
            _WEIGHTS_CACHE[key] = w
    return load_soko41_policy_dict(w, allow_legacy_v2=allow_legacy_v2)


class EnsembleNumpySoko41Policy:
    """Pure-NumPy multi-checkpoint Product-of-Experts ensemble (averages masked log-probs)."""

    def __init__(self, policies: Tuple[NumpySoko41Policy, ...]) -> None:
        assert len(policies) >= 1
        self.policies = tuple(policies)
        self.hidden_dim = self.policies[0].hidden_dim

    @classmethod
    def from_npz_paths(cls, paths: str, *, use_cache: bool = True) -> Union[NumpySoko41Policy, 'EnsembleNumpySoko41Policy']:
        parts = [p.strip() for p in str(paths).split(',') if p.strip()]
        if len(parts) == 1:
            return load_soko41_policy_npz(parts[0], use_cache=use_cache)
        return cls(tuple(load_soko41_policy_npz(p, use_cache=use_cache) for p in parts))

    def init_hidden(self) -> np.ndarray:
        return np.zeros((len(self.policies), self.hidden_dim), dtype=np.float32)

    def forward(
        self,
        grid: np.ndarray,
        vec: np.ndarray,
        h: Optional[np.ndarray] = None,
        action_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        k = len(self.policies)
        h_prev = self.init_hidden() if h is None else np.asarray(h, dtype=np.float32)
        if h_prev.ndim == 1:
            h_prev = np.broadcast_to(h_prev[None, :], (k, self.hidden_dim)).copy()
        h_next = np.empty((k, self.hidden_dim), dtype=np.float32)
        lp_sum = np.zeros((NUM_ACTIONS,), dtype=np.float32)
        v_sum = 0.0
        for i, pol in enumerate(self.policies):
            lo, val, hn = pol.forward(grid, vec, h_prev[i], action_mask)
            lp_sum += _log_softmax(lo)
            v_sum += float(val)
            h_next[i] = hn
        avg_lp = (lp_sum / float(k)).astype(np.float32)
        if action_mask is not None:
            m = np.asarray(action_mask, dtype=bool)
            if m.any():
                avg_lp = np.where(m, avg_lp, np.float32(MASK_LOGIT_FILL))
        return avg_lp, v_sum / float(k), h_next

    def select_action(
        self,
        grid: np.ndarray,
        vec: np.ndarray,
        h: Optional[np.ndarray],
        action_mask: np.ndarray,
        *,
        deterministic: bool = True,
        rng: Optional[np.random.Generator] = None,
        temperature: float = 1.0,
    ) -> Tuple[int, float, float, np.ndarray]:
        logits, value, h_next = self.forward(grid, vec, h, action_mask)
        if temperature != 1.0 and temperature > 0.0:
            scaled = np.where(action_mask, logits / float(temperature), np.float32(MASK_LOGIT_FILL))
        else:
            scaled = logits
        log_probs = _log_softmax(scaled)
        if deterministic:
            action_id = int(np.argmax(scaled))
        else:
            probs = np.exp(log_probs)
            probs = np.where(action_mask, probs, 0.0)
            s = float(probs.sum())
            if s <= 0.0 or not np.isfinite(s):
                legal = np.flatnonzero(action_mask)
                action_id = int(legal[0]) if len(legal) > 0 else 19
            else:
                probs /= s
                g = rng if rng is not None else np.random.default_rng()
                action_id = int(g.choice(NUM_ACTIONS, p=probs))
        return action_id, float(log_probs[action_id]), value, h_next
