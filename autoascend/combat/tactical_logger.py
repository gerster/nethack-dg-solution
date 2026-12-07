"""Opt-in tactical encounter & HP-timeline logger for Leaf Value MLP training.

Activated ONLY when env var `JF_TACTICAL_LOG_DIR` is set to a non-empty path.
Zero overhead and 100% byte-identical behavior when unset.
Flushes a compact per-episode `.npz` keyed by `bot_pid` and episode sequence so
`build_dataset.py` can join authoritatively against `prize-game-*.json` and
`arena.json` for exact stall/truncation label hygiene.
"""
from __future__ import annotations

import atexit
import os
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from .tactical_features import (
    FEATURE_DIM,
    FEATURE_SCHEMA_SHA256,
    FEATURE_SCHEMA_VERSION,
    PublicTacticalSnapshot,
    action_family_id,
    compute_sample_weight,
    extract_action_features,
    extract_base_features,
)

_EPISODE_SEQ = 0
_ACTIVE_LOGGERS: List['TacticalEpisodeLogger'] = []


def _flush_all_at_exit() -> None:
    for lg in list(_ACTIVE_LOGGERS):
        try:
            lg.flush(reason='atexit')
        except Exception:  # noqa: BLE001
            pass


atexit.register(_flush_all_at_exit)


def tactical_log_dir() -> str:
    return os.environ.get('JF_TACTICAL_LOG_DIR', '').strip()


class TacticalEpisodeLogger:
    """Collects per-turn HP timeline + combat leaf transitions for one episode."""

    def __init__(self, out_dir: str) -> None:
        global _EPISODE_SEQ
        _EPISODE_SEQ += 1
        self.out_dir = Path(out_dir)
        self.pid = os.getpid()
        self.seq = _EPISODE_SEQ
        self.flushed = False
        self.use_v2 = (os.environ.get('JF_TACTICAL_LOG_V2', '').strip() == '1')
        self._last_timeline_turn = -1

        # Encounter tracking
        self._enc_id = 0
        self._enc_start_turn = -999
        self._last_combat_turn = -999
        self._last_combat_level = (-1, -1)

        # Compact combat leaf buffers
        self._X: List[np.ndarray] = []
        self._turn: List[int] = []
        self._hp: List[int] = []
        self._max_hp: List[int] = []
        self._enc: List[int] = []
        self._weight: List[float] = []
        self._act_fam: List[int] = []
        self._branch: List[int] = []
        self._lvl: List[int] = []
        self._hostiles_r6: List[int] = []

        # Per-turn HP/safety timeline (used offline to compute exact H-turn / encounter outcomes)
        self._tl_turn: List[int] = []
        self._tl_hp: List[int] = []
        self._tl_max_hp: List[int] = []
        self._tl_branch: List[int] = []
        self._tl_lvl: List[int] = []
        self._tl_hostiles_r6: List[int] = []

        # Macro state snapshots (logged on XL change, level change, or grind-exit decision)
        self._macro_X: List[np.ndarray] = []
        self._macro_turn: List[int] = []
        self._macro_xl: List[int] = []
        self._macro_kind: List[int] = []   # 0=xl/level snapshot, 1=grind_exit_stay, 2=grind_exit_advance
        self._last_macro_key: Optional[tuple] = None

        _ACTIVE_LOGGERS.append(self)

    def turns_in_current_encounter(self, turn: int, level_key: tuple[int, int]) -> int:
        if level_key != self._last_combat_level or turn - self._last_combat_turn > 5:
            return 0
        return max(0, turn - self._enc_start_turn)

    def note_turn(self, agent) -> None:
        """Record one lightweight timeline entry whenever game turn advances."""
        bl = agent.blstats
        t = int(bl.time)
        if t <= self._last_timeline_turn:
            return
        self._last_timeline_turn = t
        lv = agent.current_level()
        y0, x0 = int(bl.y), int(bl.x)
        pm = getattr(getattr(agent, 'monster_tracker', None), 'peaceful_monster_mask', None)
        h6 = 0
        for m in agent.get_visible_monsters():
            my, mx = int(m[1]), int(m[2])
            if (my, mx) == (y0, x0):
                continue
            if pm is not None and pm[my, mx]:
                continue
            if max(abs(my - y0), abs(mx - x0)) <= 6:
                h6 += 1
        self._tl_turn.append(t)
        self._tl_hp.append(int(bl.hitpoints))
        self._tl_max_hp.append(max(1, int(bl.max_hitpoints)))
        self._tl_branch.append(int(lv.dungeon_number))
        self._tl_lvl.append(int(lv.level_number))
        self._tl_hostiles_r6.append(h6)
        mkey = (int(getattr(bl, 'experience_level', 1)), int(lv.dungeon_number), int(lv.level_number))
        if mkey != self._last_macro_key:
            self._last_macro_key = mkey
            self.record_macro_snapshot(agent, action_advance_soko=0.0, kind=0)

    def record_macro_snapshot(self, agent, *, action_advance_soko: float = 0.0, kind: int = 0) -> None:
        from ..macro_value import extract_macro_features
        vec = extract_macro_features(agent, action_advance_soko=action_advance_soko)
        bl = agent.blstats
        self._macro_X.append(vec)
        self._macro_turn.append(int(bl.time))
        self._macro_xl.append(int(getattr(bl, 'experience_level', 1)))
        self._macro_kind.append(int(kind))

    def record_combat_step(
        self,
        snap: PublicTacticalSnapshot,
        chosen_action: Optional[tuple] = None,
        chosen_vec: Optional[np.ndarray] = None,
        agent=None,
    ) -> None:
        """Log one combat decision state + chosen action projection."""
        lv_key = (snap.branch, snap.level_num)
        if lv_key != self._last_combat_level or snap.turn - self._last_combat_turn > 5:
            self._enc_id += 1
            self._enc_start_turn = snap.turn
        self._last_combat_turn = snap.turn
        self._last_combat_level = lv_key

        if self.use_v2 and agent is not None:
            from .tactical_features_v2 import extract_action_features_v2
            act_list = [chosen_action] if chosen_action is not None else [('wait',)]
            chosen_vec = extract_action_features_v2(agent, snap, act_list)[0]
        elif chosen_vec is None:
            if chosen_action is not None:
                chosen_vec = extract_action_features(snap, [chosen_action])[0]
            else:
                chosen_vec = extract_base_features(snap)

        h6 = sum(1 for m in snap.monsters if max(abs(m.y - snap.y), abs(m.x - snap.x)) <= 6)
        self._X.append(np.asarray(chosen_vec, dtype=np.float32))
        self._turn.append(snap.turn)
        self._hp.append(snap.hp)
        self._max_hp.append(snap.max_hp)
        self._enc.append(self._enc_id)
        self._weight.append(compute_sample_weight(snap))
        self._act_fam.append(action_family_id(chosen_action) if chosen_action is not None else 4)
        self._branch.append(snap.branch)
        self._lvl.append(snap.level_num)
        self._hostiles_r6.append(h6)

    def flush(self, reason: str = 'end') -> Optional[Path]:
        if self.flushed:
            return None
        self.flushed = True
        if self in _ACTIVE_LOGGERS:
            _ACTIVE_LOGGERS.remove(self)
        if not self._X and not self._tl_turn:
            return None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.out_dir / f'tactical_pid{self.pid}_g{self.seq}.npz'
        if self.use_v2:
            from .tactical_features_v2 import FEATURE_DIM_V2, FEATURE_SCHEMA_SHA256_V2, FEATURE_SCHEMA_VERSION_V2
            f_dim, s_ver, s_sha = FEATURE_DIM_V2, FEATURE_SCHEMA_VERSION_V2, FEATURE_SCHEMA_SHA256_V2
        else:
            f_dim, s_ver, s_sha = FEATURE_DIM, FEATURE_SCHEMA_VERSION, FEATURE_SCHEMA_SHA256
        X_arr = np.stack(self._X, axis=0).astype(np.float32) if self._X else np.zeros((0, f_dim), dtype=np.float32)
        from ..macro_value import MACRO_FEATURE_DIM, MACRO_SCHEMA_SHA256
        M_arr = np.stack(self._macro_X, axis=0).astype(np.float32) if self._macro_X else np.zeros((0, MACRO_FEATURE_DIM), dtype=np.float32)
        np.savez_compressed(
            out_path,
            X=X_arr,
            turn=np.asarray(self._turn, dtype=np.int32),
            hp=np.asarray(self._hp, dtype=np.int32),
            max_hp=np.asarray(self._max_hp, dtype=np.int32),
            enc_id=np.asarray(self._enc, dtype=np.int32),
            weight=np.asarray(self._weight, dtype=np.float32),
            act_fam=np.asarray(self._act_fam, dtype=np.int8),
            branch=np.asarray(self._branch, dtype=np.int16),
            lvl=np.asarray(self._lvl, dtype=np.int16),
            hostiles_r6=np.asarray(self._hostiles_r6, dtype=np.int16),
            tl_turn=np.asarray(self._tl_turn, dtype=np.int32),
            tl_hp=np.asarray(self._tl_hp, dtype=np.int32),
            tl_max_hp=np.asarray(self._tl_max_hp, dtype=np.int32),
            tl_branch=np.asarray(self._tl_branch, dtype=np.int16),
            tl_lvl=np.asarray(self._tl_lvl, dtype=np.int16),
            tl_hostiles_r6=np.asarray(self._tl_hostiles_r6, dtype=np.int16),
            macro_X=M_arr,
            macro_turn=np.asarray(self._macro_turn, dtype=np.int32),
            macro_xl=np.asarray(self._macro_xl, dtype=np.int16),
            macro_kind=np.asarray(self._macro_kind, dtype=np.int8),
            macro_schema_sha256=np.array(MACRO_SCHEMA_SHA256),
            bot_pid=np.int64(self.pid),
            episode_seq=np.int64(self.seq),
            flush_reason=np.array(reason),
            flush_ts=np.float64(time.time()),
            schema_version=np.array(s_ver),
            schema_sha256=np.array(s_sha),
        )
        return out_path
