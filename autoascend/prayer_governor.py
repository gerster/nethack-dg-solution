"""Clean Strangler-Fig Pre-Sokoban Prayer Governor (`PrayerGovernor`).

Replaces the scattered Pre-Sokoban hunger-prayer gap overrides in `agent.py`
with one readable, physics-grounded module.

NetHack 3.6.7 `pray.c` / `eat.c` physics:
  - `u.ublesscnt = rnz(350)`; major trouble (Weak/Fainting) succeeds if `u.ublesscnt <= 200`.
  - Praying at `gap = 900` fails ~7.0% of the time; waiting past the `k=2` cliff
    (`gap > 1200`) cuts per-prayer failure ~3x (~2.3%), guarded underneath by
    `STARVE_DEADLINE = True`.
  - Delaying is ONLY safe when calm (outside Sokoban, not diving, `HP >= 75%`, and no
    mobile hostile approaching while Fainting or within 15 nutrition of Fainting).

Single config switch: `jf_config.PRAYER_GOVERNOR_MODE`
  - ''          : disabled (legacy Pkg34 gaps untouched)
  - 'parity'    : exact Pkg34 prayer gaps routed through this module (0-diff verification)
  - 'calm_1200' : calm Pre-Soko hunger-prayer delay to `gap >= 1200` (R=6, HP>=75%; promoted)
"""
from __future__ import annotations

from typing import Any, Optional

from . import combat, jf_config
from .level import Level

VALID_MODES = frozenset((
    'parity',
    'calm_1200',
))

PASSIVE_SESSILE_NAMES = frozenset((
    'brown mold', 'yellow mold', 'green mold', 'red mold',
    'shrieker', 'floating eye', 'acid blob', 'gas spore', 'lichen',
))


class PrayerGovernor:
    """Single owner of Pre-Sokoban hunger-prayer gap discipline."""

    CALM_RADIUS = 6
    WEAK_SAFE_NUTRITION = 15

    def __init__(self, agent: Any, mode: Optional[str] = None) -> None:
        self.agent = agent
        resolved = str(
            mode if mode is not None else getattr(jf_config, 'PRAYER_GOVERNOR_MODE', '') or ''
        ).strip().lower()
        if resolved and resolved not in VALID_MODES:
            raise ValueError(
                f'Unknown PRAYER_GOVERNOR_MODE={resolved!r}; expected one of {sorted(VALID_MODES)}'
            )
        self.mode: str = resolved

    @property
    def active(self) -> bool:
        return bool(self.mode)

    def _mobile_hostiles_within(self, radius: int):
        """Yield (chebyshev_dist, mon) for visible non-peaceful mobile hostiles within `radius`."""
        agent = self.agent
        bl = agent.blstats
        by, bx = int(bl.y), int(bl.x)
        pm = agent.monster_tracker.peaceful_monster_mask
        for _, my, mx, mon, _ in agent.get_visible_monsters():
            iy, ix = int(my), int(mx)
            if pm[iy, ix]:
                continue
            d = max(abs(iy - by), abs(ix - bx))
            if d > radius:
                continue
            mname = getattr(mon, 'mname', '')
            if mname in PASSIVE_SESSILE_NAMES or mname in combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS:
                continue
            if getattr(mon, 'mmove', 12) <= 3:
                continue
            yield d, mon

    def has_mobile_hostile_near(self, radius: int = CALM_RADIUS) -> bool:
        return any(True for _ in self._mobile_hostiles_within(radius))

    def is_calm_for_delay(self, *, is_fainting: bool) -> bool:
        """True iff delaying a Pre-Sokoban hunger prayer past 900/1000 is safe right now."""
        agent = self.agent
        if agent.current_level().dungeon_number == Level.SOKOBAN:
            return False
        if agent.global_logic.dive.diving:
            return False
        bl = agent.blstats
        if bl.hitpoints * 4 < bl.max_hitpoints * 3:
            return False

        if not self.has_mobile_hostile_near(self.CALM_RADIUS):
            return True
        if is_fainting:
            return False
        est = agent.uhunger_weak_estimate()
        return est is not None and est > self.WEAK_SAFE_NUTRITION

    def target_gap(self, *, is_fainting: bool, base_gap: int) -> int:
        """Compute hunger-prayer minimum turn gap given Pkg34's `base_gap`."""
        if not self.active or self.mode == 'parity':
            return int(base_gap)
        if self.mode == 'calm_1200' and self.is_calm_for_delay(is_fainting=is_fainting):
            return max(int(base_gap), 1200)
        return int(base_gap)
