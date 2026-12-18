"""Clean Strangler-Fig Pre-Sokoban Macro Planner (`PreSokoMacroPlan`).

Replaces the tangled Pre-Sokoban macro branches in `GlobalLogic.tour_strategy()`
and blocks non-Sokoban BALROG `dive.should_dive()` hijacks before `SOLVE_SOKOBAN`,
while keeping Pkg34's survival, combat, sustenance, and Post-4:4 Sokoban logic
100% untouched.

Single config switch: `jf_config.PRESOKO_PLAN_MODE`
  - ''                : disabled (legacy Pkg34 path untouched)
  - 'parity'          : exact Pkg34 Pre-Soko routing via this module (0-diff verification)
  - 'xl7_ready'       : Pkg34 D1->D3->D2 grind + safety-gated XL 7 ready exit
  - 'xl7_kit'         : Pkg34 D1->D3->D2 grind + stricter kit-preserving XL 7 exit
  - 'mines_only'      : strictly peaceful (pick_trip=False) Mines 1-2 gear-up + XL 8 exit
  - 'mines_peaceful'  : strictly peaceful (pick_trip=False) Mines 1-2 gear-up + XL 7 ready exit
  - 'xl7_ready_excal' : 'xl7_ready' + safe unwielded Excalibur fountain dipping at XL >= 7
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

from . import jf_config
from .glyph import Hunger
from .item import flatten_items
from .level import Level

VALID_MODES = frozenset((
    'parity',
    'xl7_ready',
    'xl7_kit',
    'mines_only',
    'mines_peaceful',
    'xl7_ready_excal',
))


@dataclass(frozen=True)
class PreSokoKit:
    """Snapshot of the character's Pre-Sokoban combat & progression state."""
    xl: int
    ac: int
    hp: int
    max_hp: int
    turn: int
    hunger: int
    prayer_failed: bool
    hallucinating: bool
    has_excal: bool
    has_mithril: bool
    has_pick: bool

    @property
    def hp_frac(self) -> float:
        return self.hp / max(1, self.max_hp)


@dataclass
class MacroDecision:
    """Single macro routing decision returned to `GlobalLogic.tour_strategy()`."""
    name: str
    level: Tuple[int, int]
    condition: Callable[[], bool]
    restart: Callable[[], bool]
    pick_trip: bool = False


class PreSokoMacroPlan:
    """Self-contained Pre-Sokoban macro planner for one episode."""

    MINES_SEARCH_CAP = 650
    MINES_EXPLORE_CAP = 900
    MINES_M1_MIN_TURNS = 350

    def __init__(self, gl: Any, mode: Optional[str] = None) -> None:
        self.gl = gl
        self.agent = gl.agent
        resolved = str(mode if mode is not None else getattr(jf_config, 'PRESOKO_PLAN_MODE', '') or '').strip().lower()
        if resolved and resolved not in VALID_MODES:
            raise ValueError(f'Unknown PRESOKO_PLAN_MODE={resolved!r}; expected one of {sorted(VALID_MODES)}')
        self.mode: str = resolved

        # Latched episode state (monotonic transitions -> zero dithering)
        self._exited_grind: bool = False
        self._exit_logged: bool = False
        self._mines_start_t: Optional[int] = None
        self._mines_entered_t: Optional[int] = None
        self._mines_m1_arrived_t: Optional[int] = None
        self._mines_done: bool = False

    # ------------------------------------------------------------------
    # Capability queries (used by GlobalLogic hooks)
    # ------------------------------------------------------------------
    @property
    def active(self) -> bool:
        return bool(self.mode)

    def should_block_balrog_dive(self) -> bool:
        """Never let BALROG dive_logic hijack a Sokoban run before Sokoban finishes."""
        if not self.active or self.mode == 'parity':
            return False
        from .global_logic import Milestone
        return self.gl.milestone <= Milestone.SOLVE_SOKOBAN

    def allows_xl7_exit(self) -> bool:
        return self.mode in ('xl7_ready', 'xl7_kit', 'mines_peaceful', 'xl7_ready_excal')

    def allows_unwielded_excal(self) -> bool:
        return self.mode == 'xl7_ready_excal'

    def uses_peaceful_mines(self) -> bool:
        return self.mode in ('mines_only', 'mines_peaceful')

    def has_exited_grind(self) -> bool:
        return self._exited_grind

    def mark_mines_done(self) -> None:
        self._mines_done = True

    # ------------------------------------------------------------------
    # Kit inspection (public agent state only)
    # ------------------------------------------------------------------
    def inspect_kit(self) -> PreSokoKit:
        bl = self.agent.blstats
        items = list(flatten_items(getattr(self.agent.inventory, 'items', None) or ()))
        has_excal = False
        has_mith = False
        for it in items:
            txt = str(getattr(it, 'text', '') or '')
            if 'Excalibur' in txt:
                has_excal = True
            if 'mithril-coat' in txt.lower():
                has_mith = True
        _pick_fn = getattr(self.gl.dive, 'carried_digging_tool', None) or self.gl.dive.digging_tool
        has_pick = _pick_fn() is not None
        prop = getattr(getattr(self.agent, 'character', None), 'prop', None)
        hallu = bool(getattr(prop, 'hallu', False))
        return PreSokoKit(
            xl=int(bl.experience_level),
            ac=int(bl.armor_class),
            hp=int(bl.hitpoints),
            max_hp=int(bl.max_hitpoints),
            turn=int(bl.time),
            hunger=int(bl.hunger_state),
            prayer_failed=bool(getattr(self.agent, 'prayer_failed', False)),
            hallucinating=hallu,
            has_excal=has_excal,
            has_mithril=has_mith,
            has_pick=has_pick,
        )

    def _exit_gates_ok(self) -> bool:
        """Require Pkg34's fed / prayer-ready / HP-ready gates before early XL 7 descent."""
        dive = self.gl.dive
        fed = dive.fed_for_dive() if callable(getattr(dive, 'fed_for_dive', None)) else True
        pr = dive.prayer_ready_for_dive() if callable(getattr(dive, 'prayer_ready_for_dive', None)) else True
        hp = dive.hp_ready_for_dive() if callable(getattr(dive, 'hp_ready_for_dive', None)) else True
        return bool(fed and pr and hp)

    # ------------------------------------------------------------------
    # Grind exit predicate (monotonic latch once True)
    # ------------------------------------------------------------------
    def ready_to_exit_grind(self) -> bool:
        if self.mode == 'parity':
            return bool(self.gl.dive.first_level_done())
        if self._exited_grind:
            return True
        if self.gl.dive.first_level_done():
            self._exited_grind = True
            return True

        if not self.allows_xl7_exit():
            return False

        kit = self.inspect_kit()
        if kit.xl < 7:
            return False
        if not self._exit_gates_ok():
            return False

        if self.mode == 'xl7_kit':
            ready = (
                kit.has_excal
                and (kit.ac <= -1 or kit.turn >= 9500)
                and (kit.has_pick or kit.ac <= -2 or kit.turn >= 10000)
            )
        else:
            # xl7_ready / mines_peaceful / xl7_ready_excal
            ready = (
                (kit.has_excal and kit.ac <= 0)
                or kit.ac <= -2
                or (kit.has_excal and kit.turn >= 8500)
                or kit.turn >= 10500
            )

        if ready:
            self._exited_grind = True
            self.gl.dive._grind_exited = True
            if not self._exit_logged:
                self._exit_logged = True
                self.agent.log(
                    f'PRESOKO_PLAN[{self.mode}] exiting grind at XL={kit.xl} AC={kit.ac} '
                    f'HP={kit.hp}/{kit.max_hp} excal={int(kit.has_excal)} '
                    f'mith={int(kit.has_mithril)} pick={int(kit.has_pick)} t={kit.turn}'
                )
            return True
        return False

    # ------------------------------------------------------------------
    # Strictly peaceful Mines 1-2 gear-up (pick_trip=False ALWAYS!)
    # ------------------------------------------------------------------
    def active_mines_target(self) -> Optional[Tuple[int, int]]:
        """Return (GNOMISH_MINES, 1|2) while peaceful Mines gear-up is active, else None."""
        if not self.uses_peaceful_mines() or self._mines_done or self._exited_grind:
            return None

        kit = self.inspect_kit()
        cur = self.agent.current_level()

        # Hard safety aborts
        if kit.prayer_failed or kit.hallucinating or kit.hunger >= Hunger.FAINTING:
            if self._mines_start_t is not None:
                self._mines_done = True
                self.agent.log(
                    f'PRESOKO_PLAN[{self.mode}] aborting peaceful Mines '
                    f'(pf={kit.prayer_failed}, hallu={kit.hallucinating}, h={kit.hunger}, t={kit.turn})'
                )
            return None

        if (
            cur.dungeon_number == Level.GNOMISH_MINES
            and kit.hp_frac < 0.50
            and not self.agent.is_safe_to_pray(500)
        ):
            self._mines_done = True
            self.agent.log(
                f'PRESOKO_PLAN[{self.mode}] aborting peaceful Mines on low HP '
                f'({kit.hp}/{kit.max_hp}, AC={kit.ac})'
            )
            return None

        # Entry trigger: XL 5-6, actually needing armor or pick-axe, healthy & fed
        if self._mines_start_t is None:
            if not (5 <= kit.xl <= 6):
                return None
            if kit.ac <= -2 and kit.has_pick:
                self._mines_done = True
                return None
            if not (kit.ac > -1 or not kit.has_pick):
                return None
            if kit.hp_frac < 0.75 or kit.hunger >= Hunger.WEAK:
                return None
            if cur.dungeon_number != Level.DUNGEONS_OF_DOOM or cur.level_number > 4:
                return None
            self._mines_start_t = kit.turn
            self.agent.log(
                f'PRESOKO_PLAN[{self.mode}] starting peaceful Mines 1-2 gear-up '
                f'(XL={kit.xl}, AC={kit.ac}, pick={int(kit.has_pick)}, t={kit.turn})'
            )

        if cur.dungeon_number == Level.GNOMISH_MINES and self._mines_entered_t is None:
            self._mines_entered_t = kit.turn
            self.agent.log(
                f'PRESOKO_PLAN[{self.mode}] entered {cur.key()} '
                f'after {kit.turn - self._mines_start_t}t (XL={kit.xl}, AC={kit.ac})'
            )

        # Bounded search cap before entering Mines
        if self._mines_entered_t is None:
            if kit.turn - self._mines_start_t >= self.MINES_SEARCH_CAP:
                self._mines_done = True
                self.agent.log(
                    f'PRESOKO_PLAN[{self.mode}] Mines branch search cap reached '
                    f'({kit.turn - self._mines_start_t}t): aborting'
                )
                return None
            return (Level.GNOMISH_MINES, 1)

        # Bounded exploration inside Mines 1-2 ONLY (never Minetown / Mines 3+)
        mines_elapsed = kit.turn - self._mines_entered_t
        if (
            (kit.ac <= -2 and kit.has_pick)
            or kit.ac <= -3
            or kit.xl >= 7
            or mines_elapsed >= self.MINES_EXPLORE_CAP
        ):
            self._mines_done = True
            self.agent.log(
                f'PRESOKO_PLAN[{self.mode}] finishing peaceful Mines 1-2 '
                f'(XL={kit.xl}, AC={kit.ac}, pick={int(kit.has_pick)}, mines_t={mines_elapsed})'
            )
            return None

        if cur.key() == (Level.GNOMISH_MINES, 1) and self._mines_m1_arrived_t is None:
            self._mines_m1_arrived_t = kit.turn
        if (
            cur.key() == (Level.GNOMISH_MINES, 2)
            or (self._mines_m1_arrived_t is not None and kit.turn - self._mines_m1_arrived_t >= self.MINES_M1_MIN_TURNS)
        ):
            return (Level.GNOMISH_MINES, 2)
        return (Level.GNOMISH_MINES, 1)

    def should_climb_out_of_mines(self) -> bool:
        """True once peaceful Mines gear-up ended while still inside the Mines."""
        if not self.uses_peaceful_mines():
            return False
        return bool(
            self._mines_done
            and self.agent.current_level().dungeon_number == Level.GNOMISH_MINES
        )

    # ------------------------------------------------------------------
    # Main routing entry point called by GlobalLogic.tour_strategy()
    # ------------------------------------------------------------------
    def _grind_level(self) -> int:
        lv = self.gl._grind_level()
        return int(lv) if lv is not None else 1

    def choose_decision(self) -> Optional[MacroDecision]:
        """Return MacroDecision during BE_ON_FIRST_LEVEL, or None to use Pkg34's FIND_SOKOBAN."""
        if not self.active:
            return None
        from .global_logic import Milestone

        if self.gl.milestone != Milestone.BE_ON_FIRST_LEVEL:
            return None

        if self.mode == 'parity':
            deep = bool(jf_config.GRIND_DEEP_XL) and self.agent.blstats.experience_level >= jf_config.GRIND_DEEP_XL
            level = (Level.DUNGEONS_OF_DOOM, jf_config.GRIND_DEEP_LEVEL if deep else 1)
            restart: Callable[[], bool] = (
                (lambda: self.agent.blstats.experience_level >= jf_config.GRIND_DEEP_XL)
                if (jf_config.GRIND_DEEP_XL and not deep)
                else (lambda: False)
            )
            glv = self.gl._grind_level()
            if glv is not None:
                level = (Level.DUNGEONS_OF_DOOM, glv)
                restart = lambda lv=glv: self.gl._grind_level() != lv
            return MacroDecision(
                name=f'parity_d{level[1]}',
                level=level,
                condition=self.gl.dive.first_level_done,
                restart=restart,
                pick_trip=False,
            )

        mines_tgt = self.active_mines_target()
        if mines_tgt is not None:
            # CRITICAL: pick_trip=False ALWAYS so we NEVER hunt peaceful dwarves!
            return MacroDecision(
                name=f'peaceful_mines_m{mines_tgt[1]}',
                level=mines_tgt,
                condition=lambda: False,
                restart=lambda t=mines_tgt: self.active_mines_target() != t or self.ready_to_exit_grind(),
                pick_trip=False,
            )

        g_lv = self._grind_level()
        return MacroDecision(
            name=f'grind_d{g_lv}',
            level=(Level.DUNGEONS_OF_DOOM, g_lv),
            condition=self.ready_to_exit_grind,
            restart=lambda lv=g_lv: (
                self._grind_level() != lv
                or self.active_mines_target() is not None
            ),
            pick_trip=False,
        )
