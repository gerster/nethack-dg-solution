"""Stateful public-observation Monster HP Tracker.

Tracks estimated remaining HP of visible monsters across combat turns using ONLY
public NetHack messages ("You hit...", "You slash...", "The dagger hits...", wand
hits) so multi-turn search never resets a 1-HP injured monster back to full HP.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .combat_physics import get_profile

_HIT_PHRASES = (
    'You hit ', 'You slash ', 'You strike ', 'You smite ', 'You kick ',
    'You barely hit ', ' hits the ', ' strikes the ', ' burns the ',
    ' freezes the ', ' shocks the ', ' zaps the ', ' is hit',
)
_KILL_PHRASES = ('You kill ', 'You destroy ', ' is killed', ' dies')


class MonsterHPTracker:
    """Lightweight per-level monster HP tracker with conservative floors and regen."""

    def __init__(self) -> None:
        self._level_key: Optional[Tuple[int, int]] = None
        self._last_turn: int = -1
        # List of [y, x, mname, est_hp, max_hp, last_seen_turn]
        self._tracked: List[List] = []

    def reset(self, level_key: Tuple[int, int]) -> None:
        self._level_key = level_key
        self._tracked = []

    @staticmethod
    def initial_hp(mname: str, mlevel: int) -> float:
        if mname == 'unknown':
            return 22.5
        prof = get_profile(mname)
        lvl = prof.level if prof is not None else max(0, int(mlevel))
        if lvl <= 0:
            return 4.5
        return max(4.5, 4.5 * lvl)

    def sync_and_estimate(
        self,
        level_key: Tuple[int, int],
        turn: int,
        visible_monsters: List[Tuple],
        last_action: Optional[Tuple] = None,
        last_action_dmg: float = 0.0,
        last_target_pos: Optional[Tuple[int, int]] = None,
        last_message: str = '',
    ) -> Dict[Tuple[int, int], Tuple[float, float]]:
        """Update tracked HP from current visible monsters + last turn's public hit message.

        Returns dict mapping (y, x) -> (est_hp, max_hp) for each visible monster.
        """
        if level_key != self._level_key:
            self.reset(level_key)
        dt = max(0, turn - self._last_turn) if self._last_turn >= 0 else 0
        self._last_turn = turn

        # Apply natural regen to previously tracked monsters
        if dt > 0:
            for entry in self._tracked:
                regen_rate = 1.2 if 'troll' in entry[2] else 0.15
                entry[3] = min(entry[4], entry[3] + regen_rate * dt)

        # Match currently visible monsters to previously tracked ones (same species, dist <= 2)
        used_prev = set()
        new_tracked: List[List] = []
        result: Dict[Tuple[int, int], Tuple[float, float]] = {}

        # Check if last turn's public message indicates a hit on a monster
        msg = last_message or ''
        landed_hit = any(p in msg for p in _HIT_PHRASES) and not any(k in msg for k in _KILL_PHRASES)

        for m in visible_monsters:
            _, my, mx, mon, _ = m
            my, mx = int(my), int(mx)
            mname = getattr(mon, 'mname', 'unknown')
            mlvl = int(getattr(mon, 'mlevel', 1) or 1)
            init_hp = self.initial_hp(mname, mlvl)

            best_idx = None
            best_d = 3
            for idx, prev in enumerate(self._tracked):
                if idx in used_prev or prev[2] != mname:
                    continue
                if turn - prev[5] > 15:
                    continue
                d = max(abs(prev[0] - my), abs(prev[1] - mx))
                if d < best_d:
                    best_d = d
                    best_idx = idx

            if best_idx is not None:
                used_prev.add(best_idx)
                est_hp = float(self._tracked[best_idx][3])
                max_hp = float(self._tracked[best_idx][4])
            else:
                est_hp = init_hp
                max_hp = init_hp

            # Credit observed hit damage conservatively (never drop a living monster below 3.0 HP)
            if landed_hit and last_action_dmg > 0.0 and last_target_pos is not None:
                if max(abs(my - last_target_pos[0]), abs(mx - last_target_pos[1])) <= 1:
                    est_hp = max(3.0, est_hp - 0.80 * last_action_dmg)

            new_tracked.append([my, mx, mname, est_hp, max_hp, turn])
            result[(my, mx)] = (est_hp, max_hp)

        self._tracked = new_tracked
        return result
