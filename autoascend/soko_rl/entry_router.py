"""Pure-NumPy Episode-Level Sokoban 4:1 Entry Router (Pkg34 vs RL, Zero Step-Dithering).

Evaluates strictly ONCE per episode (at first 4:1 combat activation or 4:1 entry) using
public 4:1 features (vec_0 + grid threat summary + r2/r3 initial critic/policy features)
to predict ΔP = P(win_RL | s_0) - P(win_Pkg34 | s_0).

Zero-Churn Contract:
  - Dormant outside Sokoban 4:1 (0.00% Pre-Sokoban and 4:4..4:2 churn).
  - When ΔP < threshold, latches to Pkg34 for the entire episode (0 RL steps, bit-identical Pkg34).
  - When ΔP >= threshold, latches to RL for the entire 4:1 level (zero GRU cold-start, zero step-dithering).
  - 100% pure NumPy; zero PyTorch / scikit-learn runtime dependency.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from .actions import (
    ACT_ELBERETH,
    ACT_MOVE_BASE,
    ACT_STAIRS,
    ACT_WAIT,
    ACT_YIELD_PUZZLE,
    ACT_ZAP_BASE,
    ACT_ZAP_CONTROL,
    NUM_ACTIONS,
)
from .features import VEC_DIM, _resolve_bothack_tag_readonly
from .numpy_policy import _log_softmax, load_soko41_policy_npz

ROUTER_SCHEMA_VERSION = 'soko41_entry_router_v1_d104'
ROUTER_FEAT_DIM = VEC_DIM + 16 + 12  # 76 vec + 16 policy/critic + 12 grid/layout = 104

_ROUTER_CACHE: Dict[str, Dict[str, np.ndarray]] = {}


def _sigmoid_scalar(x: float) -> float:
    xc = float(np.clip(x, -60.0, 60.0))
    return float(1.0 / (1.0 + np.exp(-xc)))


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    m = float(np.max(logits))
    e = np.exp(logits - m)
    return e / float(np.sum(e))


def _policy_probe(
    policy,
    grid: np.ndarray,
    vec: np.ndarray,
    mask: Optional[np.ndarray],
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Run one zero-hidden-state forward step; return (V, log_probs, probs)."""
    h0 = policy.init_hidden()
    logits, val, _ = policy.forward(grid, vec, h0, mask)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.any():
            logits = np.where(m, logits, np.float32(-1e9))
    lp = _log_softmax(np.asarray(logits, dtype=np.float32))
    probs = np.exp(lp)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        probs = np.where(m, probs, 0.0)
        s = float(probs.sum())
        if s > 0.0:
            probs = probs / s
    return float(val), lp.astype(np.float32), probs.astype(np.float32)


def extract_router_features(
    grid: np.ndarray,
    vec: np.ndarray,
    mask: Optional[np.ndarray],
    primary_policy,
    aux_policy=None,
    *,
    agent=None,
) -> np.ndarray:
    """Extract 104-dim pure-NumPy feature vector at 4:1 entry / first combat decision.

    Layout:
      [0..75]   : vec (76-dim hero vitals, kit, statuses, resistances, threats, mask summary)
      [76..91]  : primary (r2) & optional aux (r3) critic/policy diagnostics:
                    76: V_primary(s_0)
                    77: V_aux(s_0) (or V_primary if aux is None)
                    78: V_primary - V_aux
                    79: entropy(pi_primary)
                    80: entropy(pi_aux)
                    81: max_p(pi_primary)
                    82: max_p(pi_aux)
                    83: sym_kl(pi_primary, pi_aux) (clipped to [0, 5])
                    84: sum(p_primary[MOVE 0..7])
                    85: sum(p_primary[ZAP_DMG 8..15]) + p_primary[ZAP_CTRL]
                    86: p_primary[ELBERETH]
                    87: p_primary[WAIT]
                    88: p_primary[STAIRS]
                    89: p_primary[YIELD_PUZZLE]
                    90: top1_margin(logits_primary) = top1_p - top2_p
                    91: 1.0 if aux_policy is present else 0.0
      [92..103] : compact spatial threat & layout summary from grid (12 dims):
                    92: count(ch8 >= 0.9) / 10.0   (visible hostiles in 21x21)
                    93: count(ch13 >= 0.5) / 5.0   (Elbereth-ignorers in 21x21)
                    94: count(ch14 >= 0.5) / 5.0   (ranged/gaze threats)
                    95: count(ch15 >= 0.5) / 5.0   (passive hazards)
                    96: count(ch25 >= 0.9) / 3.0   (special threats: cockatrice/flayer/etc.)
                    97: max(ch9)                   (max hostile DPT / max_hp)
                    98: max(ch10)                  (max hostile burst95 / hp)
                    99: count(ch2 >= 0.5) / 20.0   (local boulders)
                   100: count(ch3 >= 0.5) / 10.0   (local holes/traps)
                   101: mean(ch22 > 0.5) * 10.0    (pyrolisk gaze exposure frac)
                   102: mean(ch23 > 0.5) * 10.0    (ranged ray exposure frac)
                   103: is_soko_4a (1.0 if soko-4a, 0.0 if soko-4b, 0.5 if unknown)
    """
    feat = np.zeros((ROUTER_FEAT_DIM,), dtype=np.float32)
    v = np.asarray(vec, dtype=np.float32)
    feat[:VEC_DIM] = v[:VEC_DIM]

    v1, lp1, p1 = _policy_probe(primary_policy, grid, v, mask)
    ent1 = float(-np.sum(np.where(p1 > 1e-12, p1 * lp1, 0.0)))
    max_p1 = float(np.max(p1))
    top2 = np.partition(p1, -2)[-2:] if len(p1) >= 2 else np.array([0.0, max_p1], dtype=np.float32)
    margin1 = float(top2[-1] - top2[-2])

    if aux_policy is not None:
        v2, lp2, p2 = _policy_probe(aux_policy, grid, v, mask)
        ent2 = float(-np.sum(np.where(p2 > 1e-12, p2 * lp2, 0.0)))
        max_p2 = float(np.max(p2))
        kl12 = float(np.sum(np.where(p1 > 1e-9, p1 * (lp1 - lp2), 0.0)))
        kl21 = float(np.sum(np.where(p2 > 1e-9, p2 * (lp2 - lp1), 0.0)))
        sym_kl = float(np.clip(0.5 * (kl12 + kl21), 0.0, 5.0))
        has_aux = 1.0
    else:
        v2, ent2, max_p2, sym_kl, has_aux = v1, ent1, max_p1, 0.0, 0.0

    feat[76] = v1
    feat[77] = v2
    feat[78] = v1 - v2
    feat[79] = ent1
    feat[80] = ent2
    feat[81] = max_p1
    feat[82] = max_p2
    feat[83] = sym_kl
    feat[84] = float(np.sum(p1[ACT_MOVE_BASE:ACT_MOVE_BASE + 8]))
    feat[85] = float(np.sum(p1[ACT_ZAP_BASE:ACT_ZAP_BASE + 8]) + p1[ACT_ZAP_CONTROL])
    feat[86] = float(p1[ACT_ELBERETH])
    feat[87] = float(p1[ACT_WAIT])
    feat[88] = float(p1[ACT_STAIRS])
    feat[89] = float(p1[ACT_YIELD_PUZZLE]) if len(p1) > ACT_YIELD_PUZZLE else 0.0
    feat[90] = margin1
    feat[91] = has_aux

    g = np.asarray(grid, dtype=np.float32)
    feat[92] = float(np.clip((g[8] >= 0.9).sum() / 10.0, 0.0, 3.0))
    feat[93] = float(np.clip((g[13] >= 0.5).sum() / 5.0, 0.0, 3.0))
    feat[94] = float(np.clip((g[14] >= 0.5).sum() / 5.0, 0.0, 3.0))
    feat[95] = float(np.clip((g[15] >= 0.5).sum() / 5.0, 0.0, 3.0))
    feat[96] = float(np.clip((g[25] >= 0.9).sum() / 3.0, 0.0, 3.0))
    feat[97] = float(np.clip(float(g[9].max()), 0.0, 2.0))
    feat[98] = float(np.clip(float(g[10].max()), 0.0, 2.0))
    feat[99] = float(np.clip((g[2] >= 0.5).sum() / 20.0, 0.0, 2.0))
    feat[100] = float(np.clip((g[3] >= 0.5).sum() / 10.0, 0.0, 2.0))
    feat[101] = float(np.clip(float((g[22] > 0.5).mean()) * 10.0, 0.0, 5.0))
    feat[102] = float(np.clip(float((g[23] > 0.5).mean()) * 10.0, 0.0, 5.0))

    is_4a = 0.5
    if agent is not None:
        try:
            lv = agent.current_level()
            gl = getattr(agent, 'global_logic', None)
            tag = _resolve_bothack_tag_readonly(agent, lv, gl)
            if tag == 'soko-4a':
                is_4a = 1.0
            elif tag == 'soko-4b':
                is_4a = 0.0
        except Exception:
            pass
    feat[103] = is_4a
    return feat


class Soko41EntryRouter:
    """Pure-NumPy episode-level 4:1 router predicting ΔP = P(win_RL | s_0) - P(win_Pkg34 | s_0).

    Supports regularized pure-NumPy model families:
      - 'linear_delta'      : Ridge / linear direct ΔP = w @ z + b
      - 'two_head_logistic' : ΔP = sigmoid(w_rl @ z + b_rl) - sigmoid(w_pkg @ z + b_pkg)
      - 'discordant_logit'  : ΔP = 2 * sigmoid(w @ z + b) - 1  (trained on discordant pairs)
      - 'four_class_softmax': ΔP = P(01|z) - P(10|z) via 4-class linear softmax
      - 'mlp_delta'         : 1-hidden-layer ReLU/tanh MLP predicting direct ΔP (or 2-head sigmoid diff)
    """

    def __init__(self, weights: Dict[str, np.ndarray]) -> None:
        raw_ver = weights.get('schema_version')
        if raw_ver is not None:
            ver = str(raw_ver.item() if isinstance(raw_ver, np.ndarray) else raw_ver)
            if ver != ROUTER_SCHEMA_VERSION:
                raise ValueError(f'Router schema mismatch: {ver!r} != {ROUTER_SCHEMA_VERSION!r}')

        self.model_type = str(weights['model_type'].item() if isinstance(weights['model_type'], np.ndarray) else weights['model_type'])
        self.trigger_mode = str(
            weights['trigger_mode'].item() if 'trigger_mode' in weights and isinstance(weights['trigger_mode'], np.ndarray)
            else weights.get('trigger_mode', 'first_combat')
        )
        self.feat_indices = np.asarray(weights['feat_indices'], dtype=np.int64)
        self.mean = np.asarray(weights['mean'], dtype=np.float32)
        self.std = np.maximum(np.asarray(weights['std'], dtype=np.float32), 1e-6)
        self.threshold = float(np.asarray(weights['threshold'], dtype=np.float32).reshape(-1)[0])
        self.needs_aux = bool(int(np.asarray(weights.get('needs_aux', 0)).reshape(-1)[0]))
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items() if k.startswith('w_') or k.startswith('b_')}

    @classmethod
    def from_npz(cls, path: Union[str, Path], *, use_cache: bool = True) -> 'Soko41EntryRouter':
        key = str(Path(path).resolve())
        if use_cache and key in _ROUTER_CACHE:
            return cls(_ROUTER_CACHE[key])
        with np.load(key, allow_pickle=False) as d:
            w = {k: d[k] for k in d.files}
        if use_cache:
            _ROUTER_CACHE[key] = w
        return cls(w)

    def predict_delta(self, feat: np.ndarray) -> float:
        """Predict ΔP = P(win_RL | s_0) - P(win_Pkg34 | s_0)."""
        x = np.asarray(feat, dtype=np.float32)[self.feat_indices]
        z = np.clip((x - self.mean) / self.std, -8.0, 8.0)

        mt = self.model_type
        if mt == 'linear_delta':
            return float(np.dot(self.weights['w_delta'], z) + float(self.weights['b_delta'].reshape(-1)[0]))
        if mt == 'two_head_logistic':
            p_rl = _sigmoid_scalar(float(np.dot(self.weights['w_rl'], z) + float(self.weights['b_rl'].reshape(-1)[0])))
            p_pkg = _sigmoid_scalar(float(np.dot(self.weights['w_pkg'], z) + float(self.weights['b_pkg'].reshape(-1)[0])))
            return float(p_rl - p_pkg)
        if mt == 'discordant_logit':
            p_rl_better = _sigmoid_scalar(float(np.dot(self.weights['w_disc'], z) + float(self.weights['b_disc'].reshape(-1)[0])))
            return float(2.0 * p_rl_better - 1.0)
        if mt == 'four_class_softmax':
            # Classes: 0=(0,0), 1=(pkg=0, rl=1), 2=(pkg=1, rl=0), 3=(1,1)
            logits = self.weights['w_cls'] @ z + self.weights['b_cls']
            probs = _softmax_1d(logits)
            return float(probs[1] - probs[2])
        if mt == 'mlp_delta':
            h = np.tanh(self.weights['w_h1'] @ z + self.weights['b_h1'])
            return float(np.dot(self.weights['w_out'], h) + float(self.weights['b_out'].reshape(-1)[0]))
        if mt == 'mlp_two_head':
            h = np.tanh(self.weights['w_h1'] @ z + self.weights['b_h1'])
            out = self.weights['w_out'] @ h + self.weights['b_out']
            return float(_sigmoid_scalar(float(out[0])) - _sigmoid_scalar(float(out[1])))
        raise ValueError(f'Unknown router model_type: {mt!r}')

    def should_route_to_rl(self, feat: np.ndarray, *, threshold_override: Optional[float] = None) -> Tuple[bool, float]:
        delta = self.predict_delta(feat)
        thr = self.threshold if threshold_override is None else float(threshold_override)
        return (delta >= thr), delta


def load_aux_policy_if_configured(aux_path: Optional[str]):
    if not aux_path:
        return None
    p = Path(str(aux_path).strip())
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p
    return load_soko41_policy_npz(p)
