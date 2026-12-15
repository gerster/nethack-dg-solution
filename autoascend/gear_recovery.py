"""Clean Strangler-Fig Armor & Lycanthropy Gear Recovery Module (`GearRecovery`).

Fixes two empirically verified high-AC / naked survival bugs found in live
Pre-Sokoban autopsies, behind a single config switch `jf_config.GEAR_RECOVERY_MODE`:

  1. Empty-slot `JF_ARMOR_RISK` cursed-cloak lockout bug (`inventory.py`):
     `JF_ARMOR_RISK` adds a +2 AC risk penalty to un-BUC-tested plain armor so it
     only equips pieces beating the slot by >= 2 AC. Because `best_ac[slot]` started
     at `None` instead of `0`, 0-AC cloaks (`mummy wrapping`, `dwarvish cloak`,
     `orcish cloak`) and -1-AC plain pieces (`leather cloak`, `orcish helm`,
     `low boots`, `leather gloves`) bypassed the check on an empty slot — cursing
     the cloak slot ~10% of the time and permanently locking out `ARM_SUIT`
     (mithril-coat / splint mail / scale mail). Enforcing `penalized_ac <= 0` for
     `risky` (`status == UNKNOWN`) items eliminates blind cursed-cloak lockouts
     while preserving all >= 2 AC plain upgrades and all BUC-verified armor.

  2. Lycanthropy / naked gear recovery gaps (`agent.py`, `character.py`):
     - Records non-polymorph armor-loss piles (nymph/succubus/monkey strip).
     - Keeps `_were_piles` entry until armor/weapon is actually cleared (up to 3 visits).
     - Expands cross-level refetch reach to <= 4 main-dungeon floors (5 tries) when
       naked (`AC >= 6`) or unarmed/dagger-only.
     - Enables safe 1-turn combat wield + <= 6-step same-floor pile fetch when
       human, unarmed, and naked (`AC >= 9`) with a hostile within 2.

Modes (`jf_config.GEAR_RECOVERY_MODE`):
  - ''               : disabled (legacy behavior untouched)
  - 'parity'         : routed through this module with exact legacy behavior (0-diff)
  - 'armor_risk_fix' : Bug Fix 1 only (empty-slot risky armor guard)
  - 'lycan_recover'  : Bug Fix 2 only (lycanthropy / naked gear recovery)
  - 'v1'             : Bug Fix 1 + Bug Fix 2 combined
"""
from __future__ import annotations

from typing import Optional

from . import jf_config

VALID_MODES = frozenset((
    'parity',
    'armor_risk_fix',
    'lycan_recover',
    'v1',
))


def current_mode(mode: Optional[str] = None) -> str:
    resolved = str(
        mode if mode is not None else getattr(jf_config, 'GEAR_RECOVERY_MODE', '') or ''
    ).strip().lower()
    if resolved and resolved not in VALID_MODES:
        raise ValueError(
            f'Unknown GEAR_RECOVERY_MODE={resolved!r}; expected one of {sorted(VALID_MODES)}'
        )
    return resolved


def allow_empty_slot_risky_armor(penalized_ac: int, *, mode: Optional[str] = None) -> bool:
    """True iff an un-BUC-tested plain armor item (`risky=True`) may equip an empty slot.

    In AutoAscend, better AC is more negative (`mithril-coat` = -6, `iron helm` = -2,
    `dwarvish cloak` = 0). After adding the +2 risk surcharge, `penalized_ac <= 0`
    enforces the intended >= 2 AC gain over an empty (0 AC) slot.
    """
    m = current_mode(mode)
    if m in ('armor_risk_fix', 'v1'):
        return int(penalized_ac) <= 0
    return True


def lycan_recovery_enabled(*, mode: Optional[str] = None) -> bool:
    return current_mode(mode) in ('lycan_recover', 'v1')


def cross_level_refetch_limits(*, need_gear: bool, mode: Optional[str] = None) -> tuple[int, int]:
    """Return (max_level_delta, max_cross_level_tries) for `were_refetch`."""
    if lycan_recovery_enabled(mode=mode) and need_gear:
        return (4, 5)
    return (2, 3)


def record_strip_pile_enabled(*, mode: Optional[str] = None) -> bool:
    return lycan_recovery_enabled(mode=mode)


def keep_pile_until_gear_cleared(*, mode: Optional[str] = None) -> bool:
    return lycan_recovery_enabled(mode=mode)


def naked_combat_recovery_enabled(*, mode: Optional[str] = None) -> bool:
    return lycan_recovery_enabled(mode=mode)
