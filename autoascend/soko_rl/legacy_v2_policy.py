"""Read-only Legacy v2 pure-NumPy policy adapter for harvesting v3 Union-of-Winners BC data.

Allows replaying banked v2 weights (e.g. soko41_ppo_v6_best_val.npz: 26ch x 15x15, 72d vec,
26 actions, 1.93M IMPALA-ResNet + GRU-256) inside the v3 runtime (26ch x 21x21, 76d vec, 27 actions)
by taking the exact central 15x15 crop and first 72 vector dims / 26 actions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np

V2_GRID_CHANNELS = 26
V2_GRID_SIZE = 15
V2_GRID_HALF = 7
V2_VEC_DIM = 72
V2_NUM_ACTIONS = 26
V2_HIDDEN_DIM = 256
V2_SPATIAL_DIM = 256
V2_CENTER_DIM = 96
V2_VEC_HIDDEN_DIM = 192
V2_FUSE_DIM = 320
V2_HEAD_HIDDEN_DIM = 128
MASK_LOGIT_FILL = -1e9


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


class LegacyV2NumpyPolicy:
    """Pure-NumPy forward pass for legacy v2 (~1.93M) weights fed from v3 observations."""

    hidden_dim: int = V2_HIDDEN_DIM

    def __init__(self, weights: Dict[str, np.ndarray]) -> None:
        def _conv_w(name: str, c_out: int, c_in: int) -> np.ndarray:
            arr = np.ascontiguousarray(weights[name], dtype=np.float32)
            assert arr.shape == (c_out, c_in, 3, 3), (name, arr.shape)
            return np.ascontiguousarray(arr.reshape(c_out, c_in * 9))

        def _conv_b(name: str) -> np.ndarray:
            return np.ascontiguousarray(weights[name], dtype=np.float32)[:, None]

        def _vec(name: str) -> np.ndarray:
            return np.ascontiguousarray(weights[name], dtype=np.float32)

        self.conv_stem_w = _conv_w('conv_stem_w', 64, V2_GRID_CHANNELS)
        self.conv_stem_b = _conv_b('conv_stem_b')
        self.res1a_w = _conv_w('res1a_w', 64, 64)
        self.res1a_b = _conv_b('res1a_b')
        self.res1b_w = _conv_w('res1b_w', 64, 64)
        self.res1b_b = _conv_b('res1b_b')

        self.down1_w = _conv_w('down1_w', 128, 64)
        self.down1_b = _conv_b('down1_b')
        self.res2a_w = _conv_w('res2a_w', 128, 128)
        self.res2a_b = _conv_b('res2a_b')
        self.res2b_w = _conv_w('res2b_w', 128, 128)
        self.res2b_b = _conv_b('res2b_b')

        self.down2_w = _conv_w('down2_w', 128, 128)
        self.down2_b = _conv_b('down2_b')
        self.res3a_w = _conv_w('res3a_w', 128, 128)
        self.res3a_b = _conv_b('res3a_b')
        self.res3b_w = _conv_w('res3b_w', 128, 128)
        self.res3b_b = _conv_b('res3b_b')

        p1 = np.ascontiguousarray(weights['proj_1x1_w'], dtype=np.float32)
        self.proj_1x1_w = np.ascontiguousarray(p1.reshape(64, 128))
        self.proj_1x1_b = _conv_b('proj_1x1_b')

        self.spatial_fc_w = _vec('spatial_fc_w')
        self.spatial_fc_b = _vec('spatial_fc_b')
        self.spatial_ln_w = _vec('spatial_ln_w')
        self.spatial_ln_b = _vec('spatial_ln_b')

        self.center_fc_w = _vec('center_fc_w')
        self.center_fc_b = _vec('center_fc_b')
        self.center_ln_w = _vec('center_ln_w')
        self.center_ln_b = _vec('center_ln_b')

        self.vec_fc1_w = _vec('vec_fc1_w')
        self.vec_fc1_b = _vec('vec_fc1_b')
        self.vec_ln1_w = _vec('vec_ln1_w')
        self.vec_ln1_b = _vec('vec_ln1_b')
        self.vec_fc2_w = _vec('vec_fc2_w')
        self.vec_fc2_b = _vec('vec_fc2_b')
        self.vec_ln2_w = _vec('vec_ln2_w')
        self.vec_ln2_b = _vec('vec_ln2_b')

        self.fuse_fc_w = _vec('fuse_fc_w')
        self.fuse_fc_b = _vec('fuse_fc_b')
        self.fuse_ln_w = _vec('fuse_ln_w')
        self.fuse_ln_b = _vec('fuse_ln_b')
        self.gru_w_ih = _vec('gru_w_ih')
        self.gru_w_hh = _vec('gru_w_hh')
        self.gru_b_ih = _vec('gru_b_ih')
        self.gru_b_hh = _vec('gru_b_hh')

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
        self.critic_out_w = _vec('critic_out_w').reshape(V2_HEAD_HIDDEN_DIM)
        self.critic_out_b = float(np.asarray(weights['critic_out_b'], dtype=np.float32).reshape(-1)[0])

        self._pad_in = np.zeros((V2_GRID_CHANNELS, 17, 17), dtype=np.float32)
        self._col_in = np.empty((V2_GRID_CHANNELS, 9, 15, 15), dtype=np.float32)
        self._pad_64_15 = np.zeros((64, 17, 17), dtype=np.float32)
        self._col_64_15 = np.empty((64, 9, 15, 15), dtype=np.float32)
        self._col_64_8 = np.empty((64, 9, 8, 8), dtype=np.float32)
        self._pad_128_8 = np.zeros((128, 10, 10), dtype=np.float32)
        self._col_128_8 = np.empty((128, 9, 8, 8), dtype=np.float32)
        self._col_128_4 = np.empty((128, 9, 4, 4), dtype=np.float32)
        self._pad_128_4 = np.zeros((128, 6, 6), dtype=np.float32)
        self._col_128_4s1 = np.empty((128, 9, 4, 4), dtype=np.float32)
        self._fuse_in = np.empty((V2_SPATIAL_DIM + V2_CENTER_DIM + V2_VEC_HIDDEN_DIM,), dtype=np.float32)

    @classmethod
    def from_npz(cls, path: Union[str, Path]) -> 'LegacyV2NumpyPolicy':
        with np.load(str(Path(path).resolve()), allow_pickle=False) as data:
            w = {k: data[k] for k in data.files}
        return cls(w)

    @staticmethod
    def init_hidden() -> np.ndarray:
        return np.zeros((V2_HIDDEN_DIM,), dtype=np.float32)

    @staticmethod
    def _conv3x3(x, w_col, b_col, pad_buf, col_buf, stride, h_out, w_out):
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

    def _impala_resblock(self, x, wa, ba, wb, bb, pad_buf, col_buf, hw):
        h = np.maximum(x, 0.0)
        h = self._conv3x3(h, wa, ba, pad_buf, col_buf, 1, hw, hw)
        np.maximum(h, 0.0, out=h)
        h = self._conv3x3(h, wb, bb, pad_buf, col_buf, 1, hw, hw)
        h += x
        return h

    def _adapt_inputs(
        self,
        grid: np.ndarray,
        vec: np.ndarray,
        action_mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        g = np.asarray(grid, dtype=np.float32)
        if g.shape[1] != V2_GRID_SIZE or g.shape[2] != V2_GRID_SIZE:
            off = (g.shape[1] - V2_GRID_SIZE) // 2
            g = np.ascontiguousarray(g[:V2_GRID_CHANNELS, off:off + V2_GRID_SIZE, off:off + V2_GRID_SIZE])
        else:
            g = np.ascontiguousarray(g[:V2_GRID_CHANNELS])

        v_raw = np.asarray(vec, dtype=np.float32)
        v = np.ascontiguousarray(v_raw[:V2_VEC_DIM].copy())
        if len(v_raw) > V2_VEC_DIM and v[62] >= -0.01:
            # Rescale v3 prev_action (/26.0) back to v2 (/25.0)
            pa_idx = int(round(float(v[62]) * 26.0))
            v[62] = float(pa_idx) / 25.0 if 0 <= pa_idx < V2_NUM_ACTIONS else -0.1

        m = None
        if action_mask is not None:
            m = np.asarray(action_mask[:V2_NUM_ACTIONS], dtype=bool)
        return g, v, m

    def forward(
        self,
        grid: np.ndarray,
        vec: np.ndarray,
        h: Optional[np.ndarray] = None,
        action_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        g, v, m = self._adapt_inputs(grid, vec, action_mask)
        h_prev = self.init_hidden() if h is None else np.asarray(h, dtype=np.float32)

        x = self._conv3x3(g, self.conv_stem_w, self.conv_stem_b, self._pad_in, self._col_in, 1, 15, 15)
        x = self._impala_resblock(x, self.res1a_w, self.res1a_b, self.res1b_w, self.res1b_b, self._pad_64_15, self._col_64_15, 15)

        np.maximum(x, 0.0, out=x)
        x = self._conv3x3(x, self.down1_w, self.down1_b, self._pad_64_15, self._col_64_8, 2, 8, 8)
        x = self._impala_resblock(x, self.res2a_w, self.res2a_b, self.res2b_w, self.res2b_b, self._pad_128_8, self._col_128_8, 8)

        np.maximum(x, 0.0, out=x)
        x = self._conv3x3(x, self.down2_w, self.down2_b, self._pad_128_8, self._col_128_4, 2, 4, 4)
        x = self._impala_resblock(x, self.res3a_w, self.res3a_b, self.res3b_w, self.res3b_b, self._pad_128_4, self._col_128_4s1, 4)
        np.maximum(x, 0.0, out=x)

        p = self.proj_1x1_w @ x.reshape(128, 16) + self.proj_1x1_b
        np.maximum(p, 0.0, out=p)

        sp = self.spatial_fc_w @ p.reshape(1024) + self.spatial_fc_b
        sp = _layer_norm(sp, self.spatial_ln_w, self.spatial_ln_b)
        np.maximum(sp, 0.0, out=sp)

        c3 = g[:, V2_GRID_HALF - 1:V2_GRID_HALF + 2, V2_GRID_HALF - 1:V2_GRID_HALF + 2].reshape(V2_GRID_CHANNELS * 9)
        cf = self.center_fc_w @ c3 + self.center_fc_b
        cf = _layer_norm(cf, self.center_ln_w, self.center_ln_b)
        np.maximum(cf, 0.0, out=cf)

        vf = self.vec_fc1_w @ v + self.vec_fc1_b
        vf = _layer_norm(vf, self.vec_ln1_w, self.vec_ln1_b)
        np.maximum(vf, 0.0, out=vf)
        vf = self.vec_fc2_w @ vf + self.vec_fc2_b
        vf = _layer_norm(vf, self.vec_ln2_w, self.vec_ln2_b)
        np.maximum(vf, 0.0, out=vf)

        self._fuse_in[:V2_SPATIAL_DIM] = sp
        self._fuse_in[V2_SPATIAL_DIM:V2_SPATIAL_DIM + V2_CENTER_DIM] = cf
        self._fuse_in[V2_SPATIAL_DIM + V2_CENTER_DIM:] = vf
        fu = self.fuse_fc_w @ self._fuse_in + self.fuse_fc_b
        fu = _layer_norm(fu, self.fuse_ln_w, self.fuse_ln_b)
        np.maximum(fu, 0.0, out=fu)

        gi = self.gru_w_ih @ fu + self.gru_b_ih
        gh = self.gru_w_hh @ h_prev + self.gru_b_hh
        i_r, i_z, i_n = gi[:V2_HIDDEN_DIM], gi[V2_HIDDEN_DIM:2 * V2_HIDDEN_DIM], gi[2 * V2_HIDDEN_DIM:]
        h_r, h_z, h_n = gh[:V2_HIDDEN_DIM], gh[V2_HIDDEN_DIM:2 * V2_HIDDEN_DIM], gh[2 * V2_HIDDEN_DIM:]
        r = _sigmoid(i_r + h_r)
        z = _sigmoid(i_z + h_z)
        n = np.tanh(i_n + r * h_n)
        h_next = ((1.0 - z) * n + z * h_prev).astype(np.float32, copy=False)

        ah = self.actor_fc1_w @ h_next + self.actor_fc1_b
        ah = _layer_norm(ah, self.actor_ln1_w, self.actor_ln1_b)
        np.maximum(ah, 0.0, out=ah)
        logits = (self.actor_out_w @ ah + self.actor_out_b).astype(np.float32, copy=False)
        if m is not None and m.any():
            logits = np.where(m, logits, np.float32(MASK_LOGIT_FILL))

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
        m26 = np.asarray(action_mask[:V2_NUM_ACTIONS], dtype=bool)
        logits, value, h_next = self.forward(grid, vec, h, m26)
        if temperature != 1.0 and temperature > 0.0:
            scaled = np.where(m26, logits / float(temperature), np.float32(MASK_LOGIT_FILL))
        else:
            scaled = logits
        log_probs = _log_softmax(scaled)
        if deterministic:
            action_id = int(np.argmax(scaled))
        else:
            probs = np.exp(log_probs)
            probs = np.where(m26, probs, 0.0)
            s = float(probs.sum())
            if s <= 0.0 or not np.isfinite(s):
                legal = np.flatnonzero(m26)
                action_id = int(legal[0]) if len(legal) > 0 else 19
            else:
                probs /= s
                g = rng if rng is not None else np.random.default_rng()
                action_id = int(g.choice(V2_NUM_ACTIONS, p=probs))
        return action_id, float(log_probs[action_id]), value, h_next
