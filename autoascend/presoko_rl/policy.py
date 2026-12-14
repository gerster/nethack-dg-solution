"""Pure-NumPy multi-head Actor-Critic policy & trajectory recorder for Pre-Soko Macro RL.

Architecture:
  x (36) -> standardize -> Linear(36, 128) -> LayerNorm -> SiLU
         -> Linear(128, 64) -> LayerNorm -> SiLU
         -> 4 policy heads:
              HEAD_GOAL  (0): 5 actions (GRIND_D1, GRIND_D2, GRIND_D3, MINES_GEAR, ADVANCE_SOKO)
              HEAD_PRAY  (1): 2 actions (WAIT_ELBERETH, PRAY_NOW)
              HEAD_DWARF (2): 2 actions (SKIP_DWARF, HUNT_DWARF)
              HEAD_EXCAL (3): 2 actions (SKIP_DIP, ALLOW_DIP)
         -> 1 value head: V(s) predicting calibrated V_handoff(s_4:4).

Zero PyTorch dependency at runtime; exact parity with PyTorch trainer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .features import PRESOKO_FEAT_DIM, PRESOKO_SCHEMA_SHA256

HEAD_GOAL = 0
HEAD_PRAY = 1
HEAD_DWARF = 2
HEAD_EXCAL = 3

HEAD_SIZES: Tuple[int, ...] = (5, 2, 2, 2)
MAX_HEAD_ACTIONS = max(HEAD_SIZES)

GOAL_GRIND_D1 = 0
GOAL_GRIND_D2 = 1
GOAL_GRIND_D3 = 2
GOAL_MINES_GEAR = 3
GOAL_ADVANCE_SOKO = 4

GOAL_NAMES: Tuple[str, ...] = ('GRIND_D1', 'GRIND_D2', 'GRIND_D3', 'MINES_GEAR', 'ADVANCE_SOKO')


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = float(np.mean(x))
    var = float(np.mean((x - mu) ** 2))
    return ((x - mu) / np.sqrt(var + eps)) * w + b


def _log_softmax_masked(logits: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        m = np.ones_like(m, dtype=bool)
    masked = np.where(m, logits.astype(np.float64), -1e9)
    mx = float(np.max(masked))
    ex = np.where(m, np.exp(masked - mx), 0.0)
    s = float(np.sum(ex))
    if s <= 0.0:
        probs = m.astype(np.float64) / float(np.sum(m))
        lp = np.where(m, np.log(np.maximum(probs, 1e-12)), -1e9)
        return lp.astype(np.float32), probs.astype(np.float32)
    probs = ex / s
    lp = np.where(m, (masked - mx) - np.log(s), -1e9)
    return lp.astype(np.float32), probs.astype(np.float32)


@dataclass
class PreSokoMacroNumpyPolicy:
    mean: np.ndarray
    std: np.ndarray
    fc1_w: np.ndarray
    fc1_b: np.ndarray
    ln1_w: np.ndarray
    ln1_b: np.ndarray
    fc2_w: np.ndarray
    fc2_b: np.ndarray
    ln2_w: np.ndarray
    ln2_b: np.ndarray
    head_w: Tuple[np.ndarray, ...]
    head_b: Tuple[np.ndarray, ...]
    val_w: np.ndarray
    val_b: np.ndarray
    schema_sha256: str = PRESOKO_SCHEMA_SHA256

    def _trunk(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        z = np.clip((x - self.mean) / self.std, -8.0, 8.0)
        h1 = _silu(_layernorm(z @ self.fc1_w.T + self.fc1_b, self.ln1_w, self.ln1_b))
        h2 = _silu(_layernorm(h1 @ self.fc2_w.T + self.fc2_b, self.ln2_w, self.ln2_b))
        return h2.astype(np.float32)

    def forward_head(
        self,
        obs: np.ndarray,
        head_id: int,
        legal_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Return (log_probs, probs, value) for a single head."""
        h = self._trunk(obs)
        logits = h @ self.head_w[head_id].T + self.head_b[head_id]
        n_act = HEAD_SIZES[head_id]
        if legal_mask is None:
            mask = np.ones((n_act,), dtype=bool)
        else:
            mask = np.asarray(legal_mask, dtype=bool)[:n_act]
        lp, probs = _log_softmax_masked(logits, mask)
        val = float((h @ self.val_w.T + self.val_b)[0])
        return lp, probs, val

    def select_action(
        self,
        obs: np.ndarray,
        head_id: int,
        legal_mask: np.ndarray,
        *,
        deterministic: bool = True,
        temperature: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[int, float, float]:
        """Select action for `head_id`. Returns (action, logp_of_action, value)."""
        h = self._trunk(obs)
        logits = h @ self.head_w[head_id].T + self.head_b[head_id]
        n_act = HEAD_SIZES[head_id]
        mask = np.asarray(legal_mask, dtype=bool)[:n_act]
        if not mask.any():
            mask = np.ones((n_act,), dtype=bool)
        val = float((h @ self.val_w.T + self.val_b)[0])

        if deterministic:
            lp, _ = _log_softmax_masked(logits, mask)
            act = int(np.argmax(lp))
            return act, float(lp[act]), val

        t = max(0.05, float(temperature))
        lp, probs = _log_softmax_masked(logits / t, mask)
        if rng is None:
            rng = np.random.default_rng()
        act = int(rng.choice(n_act, p=probs.astype(np.float64) / float(np.sum(probs))))
        # Always report un-tempered log-prob for PPO ratio consistency? No: report behavior log-prob!
        return act, float(lp[act]), val

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, np.ndarray] = {
            'schema_sha256': np.array([self.schema_sha256]),
            'mean': self.mean.astype(np.float32),
            'std': self.std.astype(np.float32),
            'fc1_w': self.fc1_w.astype(np.float32),
            'fc1_b': self.fc1_b.astype(np.float32),
            'ln1_w': self.ln1_w.astype(np.float32),
            'ln1_b': self.ln1_b.astype(np.float32),
            'fc2_w': self.fc2_w.astype(np.float32),
            'fc2_b': self.fc2_b.astype(np.float32),
            'ln2_w': self.ln2_w.astype(np.float32),
            'ln2_b': self.ln2_b.astype(np.float32),
            'val_w': self.val_w.astype(np.float32),
            'val_b': self.val_b.astype(np.float32),
        }
        for i in range(len(HEAD_SIZES)):
            payload[f'head{i}_w'] = self.head_w[i].astype(np.float32)
            payload[f'head{i}_b'] = self.head_b[i].astype(np.float32)
        np.savez(p, **payload)

    @classmethod
    def load(cls, path: str | Path) -> 'PreSokoMacroNumpyPolicy':
        d = np.load(Path(path), allow_pickle=False)
        sha = str(d['schema_sha256'][0])
        if sha != PRESOKO_SCHEMA_SHA256:
            raise ValueError(f'PreSokoMacroNumpyPolicy schema mismatch: {sha} != {PRESOKO_SCHEMA_SHA256}')
        return cls(
            mean=d['mean'].astype(np.float32),
            std=d['std'].astype(np.float32),
            fc1_w=d['fc1_w'].astype(np.float32),
            fc1_b=d['fc1_b'].astype(np.float32),
            ln1_w=d['ln1_w'].astype(np.float32),
            ln1_b=d['ln1_b'].astype(np.float32),
            fc2_w=d['fc2_w'].astype(np.float32),
            fc2_b=d['fc2_b'].astype(np.float32),
            ln2_w=d['ln2_w'].astype(np.float32),
            ln2_b=d['ln2_b'].astype(np.float32),
            head_w=tuple(d[f'head{i}_w'].astype(np.float32) for i in range(len(HEAD_SIZES))),
            head_b=tuple(d[f'head{i}_b'].astype(np.float32) for i in range(len(HEAD_SIZES))),
            val_w=d['val_w'].astype(np.float32),
            val_b=d['val_b'].astype(np.float32),
            schema_sha256=sha,
        )


_POLICY_CACHE: Dict[str, PreSokoMacroNumpyPolicy] = {}


def load_cached_presoko_policy(path: str) -> Optional[PreSokoMacroNumpyPolicy]:
    if not path:
        return None
    if path not in _POLICY_CACHE:
        p = Path(path)
        if not p.is_absolute() and not p.exists():
            p = Path(__file__).resolve().parent / path
        if not p.exists():
            return None
        _POLICY_CACHE[path] = PreSokoMacroNumpyPolicy.load(p)
    return _POLICY_CACHE[path]


@dataclass
class PreSokoTrajectoryRecorder:
    """In-memory recorder of macro RL decisions during one Pre-Sokoban episode."""
    obs: List[np.ndarray] = field(default_factory=list)
    head_ids: List[int] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    masks: List[np.ndarray] = field(default_factory=list)
    logps: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    turns: List[int] = field(default_factory=list)

    def record(
        self,
        obs: np.ndarray,
        head_id: int,
        action: int,
        legal_mask: np.ndarray,
        logp: float,
        value: float,
        turn: int,
    ) -> None:
        m = np.zeros((MAX_HEAD_ACTIONS,), dtype=np.uint8)
        lm = np.asarray(legal_mask, dtype=bool)
        m[:len(lm)] = lm.astype(np.uint8)
        self.obs.append(np.asarray(obs, dtype=np.float32))
        self.head_ids.append(int(head_id))
        self.actions.append(int(action))
        self.masks.append(m)
        self.logps.append(float(logp))
        self.values.append(float(value))
        self.turns.append(int(turn))

    def to_dict(self) -> Dict[str, np.ndarray]:
        n = len(self.actions)
        if n == 0:
            return {
                'obs': np.zeros((0, PRESOKO_FEAT_DIM), dtype=np.float32),
                'head_ids': np.zeros((0,), dtype=np.int32),
                'actions': np.zeros((0,), dtype=np.int32),
                'masks': np.zeros((0, MAX_HEAD_ACTIONS), dtype=np.uint8),
                'logps': np.zeros((0,), dtype=np.float32),
                'values': np.zeros((0,), dtype=np.float32),
                'turns': np.zeros((0,), dtype=np.int32),
            }
        return {
            'obs': np.stack(self.obs, axis=0).astype(np.float32),
            'head_ids': np.asarray(self.head_ids, dtype=np.int32),
            'actions': np.asarray(self.actions, dtype=np.int32),
            'masks': np.stack(self.masks, axis=0).astype(np.uint8),
            'logps': np.asarray(self.logps, dtype=np.float32),
            'values': np.asarray(self.values, dtype=np.float32),
            'turns': np.asarray(self.turns, dtype=np.int32),
        }
