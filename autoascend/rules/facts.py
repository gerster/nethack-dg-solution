"""Per-turn cached StateFacts snapshot shared across survival, combat, and prayer rules.

Eliminates duplicated, inconsistent ad-hoc state queries across strategies by exposing a
single canonical, read-only view of the hero's current vitals, status effects, Elbereth
state, prayer timing, location, and immediate threats.

Cached on `agent._state_facts_cache` keyed by `(agent._update_cycle_id, agent.step_count)`
so repeated queries within the same turn do zero redundant work and never go stale across
turns or steps.
"""
from __future__ import annotations

from functools import cached_property
from typing import Any, Optional, Tuple

import nle.nethack as nh

from ..glyph import Hunger
from ..level import Level

DEADLY_STATUS_MASK = (
    nh.BL_MASK_STONE
    | nh.BL_MASK_SLIME
    | nh.BL_MASK_STRNGL
    | nh.BL_MASK_FOODPOIS
    | nh.BL_MASK_TERMILL
)
DEADLY_ILLNESS_MASK = nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL
NON_DEADLY_AILMENT_MASK = (
    nh.BL_MASK_BLIND
    | nh.BL_MASK_CONF
    | nh.BL_MASK_STUN
    | nh.BL_MASK_HALLU
)


class StateFacts:
    """Read-only per-turn snapshot of core NetHack state for declarative rules & tracing."""

    __slots__ = (
        'agent',
        'turn',
        'step_count',
        'hp',
        'hp_max',
        'hp_frac',
        'ac',
        'xl',
        'hunger_state',
        'prop_mask',
        'y',
        'x',
        'depth',
        'dungeon_number',
        'level_number',
        'level_key',
        '__dict__',  # for cached_property lazy threat/Elbereth lookups
    )

    def __init__(self, agent: Any):
        self.agent = agent
        bl = agent.blstats
        self.turn: int = int(bl.time)
        self.step_count: int = int(getattr(agent, 'step_count', 0))
        self.hp: int = int(bl.hitpoints)
        self.hp_max: int = max(1, int(bl.max_hitpoints))
        self.hp_frac: float = self.hp / self.hp_max
        self.ac: int = int(bl.armor_class)
        self.xl: int = int(bl.experience_level)
        self.hunger_state: int = int(bl.hunger_state)
        self.prop_mask: int = int(getattr(bl, 'prop_mask', 0))
        self.y: int = int(bl.y)
        self.x: int = int(bl.x)
        self.depth: int = int(getattr(bl, 'depth', 0))
        self.dungeon_number: int = int(getattr(bl, 'dungeon_number', 0))
        self.level_number: int = int(getattr(bl, 'level_number', 0))
        self.level_key: Tuple[int, int] = (self.dungeon_number, self.level_number)

    @classmethod
    def for_agent(cls, agent: Any) -> 'StateFacts':
        """Return the cached StateFacts for `agent` on the current update cycle and step."""
        key = (
            getattr(agent, '_update_cycle_id', None),
            getattr(agent, 'step_count', None),
            getattr(getattr(agent, 'blstats', None), 'time', None),
        )
        cached = getattr(agent, '_state_facts_cache', None)
        if cached is not None and cached[0] == key:
            return cached[1]
        facts = cls(agent)
        agent._state_facts_cache = (key, facts)
        return facts

    # --- Hunger ---

    @property
    def is_hungry(self) -> bool:
        return self.hunger_state >= Hunger.HUNGRY

    @property
    def is_weak(self) -> bool:
        return self.hunger_state >= Hunger.WEAK

    @property
    def is_fainting(self) -> bool:
        return self.hunger_state >= Hunger.FAINTING

    # --- Status / intrinsics ---

    @cached_property
    def _prop(self) -> Any:
        char = getattr(self.agent, 'character', None)
        return getattr(char, 'prop', None)

    @property
    def is_blind(self) -> bool:
        p = self._prop
        return bool(p.blind) if p is not None else bool(self.prop_mask & nh.BL_MASK_BLIND)

    @property
    def is_confused(self) -> bool:
        p = self._prop
        return bool(p.confusion) if p is not None else bool(self.prop_mask & nh.BL_MASK_CONF)

    @property
    def is_stunned(self) -> bool:
        p = self._prop
        return bool(p.stun) if p is not None else bool(self.prop_mask & nh.BL_MASK_STUN)

    @property
    def is_hallucinating(self) -> bool:
        p = self._prop
        return bool(p.hallu) if p is not None else bool(self.prop_mask & nh.BL_MASK_HALLU)

    @property
    def is_polymorphed(self) -> bool:
        p = self._prop
        return bool(p.polymorph) if p is not None else False

    @property
    def deadly_status_mask(self) -> int:
        return self.prop_mask & DEADLY_STATUS_MASK

    @property
    def has_deadly_status(self) -> bool:
        return bool(self.deadly_status_mask)

    @property
    def has_deadly_illness(self) -> bool:
        return bool(self.prop_mask & DEADLY_ILLNESS_MASK)

    @property
    def has_non_deadly_ailment(self) -> bool:
        return bool(self.prop_mask & NON_DEADLY_AILMENT_MASK)

    @property
    def can_read_scroll(self) -> bool:
        """NetHack 3.6.7 read.c:966: reading a scroll while blind is a 0-turn no-op."""
        return not self.is_blind

    # --- Branch & milestone ---

    @property
    def in_sokoban(self) -> bool:
        return self.dungeon_number == Level.SOKOBAN

    @property
    def in_mines(self) -> bool:
        return self.dungeon_number == Level.GNOMISH_MINES

    @property
    def in_gehennom(self) -> bool:
        gl = getattr(self.agent, 'global_logic', None)
        dive = getattr(gl, 'dive', None) if gl is not None else None
        return bool(dive is not None and dive.in_gehennom())

    @property
    def is_diving(self) -> bool:
        gl = getattr(self.agent, 'global_logic', None)
        dive = getattr(gl, 'dive', None) if gl is not None else None
        return bool(dive is not None and getattr(dive, 'diving', False))

    @property
    def milestone(self) -> Any:
        gl = getattr(self.agent, 'global_logic', None)
        return getattr(gl, 'milestone', None) if gl is not None else None

    # --- Prayer & Elbereth ---

    @property
    def prayer_failed(self) -> bool:
        return bool(getattr(self.agent, 'prayer_failed', False))

    @property
    def prayer_gap(self) -> int:
        last_p = getattr(self.agent, 'last_prayed', None)
        if last_p is None:
            return self.turn
        return self.turn - int(last_p)

    @cached_property
    def engraving_below_me(self) -> str:
        inv = getattr(self.agent, 'inventory', None)
        return (getattr(inv, 'engraving_below_me', None) or '').lower()

    @property
    def on_elbereth(self) -> bool:
        return self.engraving_below_me == 'elbereth'

    @cached_property
    def on_burned_elbereth(self) -> bool:
        burned = getattr(self.agent, '_burned_elbereth', None)
        if burned is None:
            return False
        cur_lv = self.agent.current_level()
        cur_key = cur_lv.key() if cur_lv is not None else self.level_key
        return burned == (cur_key, self.y, self.x)

    @property
    def on_dust_elbereth(self) -> bool:
        return self.on_elbereth and not self.on_burned_elbereth

    @cached_property
    def can_engrave(self) -> bool:
        fn = getattr(self.agent, 'can_engrave', None)
        if not callable(fn):
            return False
        blocked_fn = getattr(self.agent, 'elbereth_blocked', None)
        if callable(blocked_fn) and blocked_fn():
            return False
        return bool(fn())

    # --- Lazy combat/threat facts ---

    @cached_property
    def losing_fight(self) -> bool:
        fn = getattr(self.agent, 'losing_fight', None)
        return bool(fn()) if callable(fn) else False

    @cached_property
    def hostile_adjacent(self) -> bool:
        fn = getattr(self.agent, '_mobile_hostile_adjacent', None)
        return bool(fn(radius=1)) if callable(fn) else False

    @cached_property
    def hostile_near_2(self) -> bool:
        fn = getattr(self.agent, '_mobile_hostile_adjacent', None)
        return bool(fn(radius=2)) if callable(fn) else False

    @cached_property
    def hostile_near_5(self) -> bool:
        fn = getattr(self.agent, 'hostile_near', None)
        return bool(fn(5)) if callable(fn) else False

    @cached_property
    def shot_recently(self) -> bool:
        gl = getattr(self.agent, 'global_logic', None)
        dive = getattr(gl, 'dive', None) if gl is not None else None
        fn = getattr(dive, 'shot_recently', None) if dive is not None else None
        return bool(fn()) if callable(fn) else False

    @cached_property
    def pyrolisk_gaze_exposed(self) -> bool:
        gl = getattr(self.agent, 'global_logic', None)
        dive = getattr(gl, 'dive', None) if gl is not None else None
        fn = getattr(dive, 'pyrolisk_gaze_exposed', None) if dive is not None else None
        return bool(fn()) if callable(fn) else False

    # --- Diagnostics / tracing ---

    def to_dict(self) -> dict:
        return {
            'turn': self.turn,
            'step': self.step_count,
            'level': self.level_key,
            'hp': self.hp,
            'hp_max': self.hp_max,
            'hp_frac': round(self.hp_frac, 3),
            'ac': self.ac,
            'xl': self.xl,
            'hunger': self.hunger_state,
            'deadly': self.has_deadly_status,
            'blind': self.is_blind,
            'poly': self.is_polymorphed,
            'elb': 'burned' if self.on_burned_elbereth else ('dust' if self.on_elbereth else 'none'),
            'prayer_gap': self.prayer_gap,
            'prayer_failed': self.prayer_failed,
        }

    def summary(self) -> str:
        elb = 'burned' if self.on_burned_elbereth else ('dust' if self.on_elbereth else 'none')
        return (
            f't={self.turn} lv={self.level_key[0]}:{self.level_key[1]} '
            f'hp={self.hp}/{self.hp_max} ac={self.ac} xl={self.xl} '
            f'hun={self.hunger_state} elb={elb} pgap={self.prayer_gap}'
        )
