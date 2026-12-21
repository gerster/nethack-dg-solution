"""Strangler-Fig Mines & Minetown Early Progression Controller (`MINETOWN_EARLY_PROG_V1`).

Replaces the 13,000-turn D1-D3 camping grind with source-verified NetHack 3.6.7
progression:
  1. Fast D1-D4 descent to locate the Gnomish Mines entrance (dungeon.def: D2-D4).
  2. Automatic oil-lamp / brass-lantern / magic-lamp management in dark Mines
     (src/apply.c:1352-1403 use_lamp).
  3. Robust Minetown + Orcish Town detection on Mines 3-4 (dungeon.def: minetn @ (3, 2);
     dat/mines.des minetn-1..minetn-7) with hard cap preventing descent into Mines 5+.
  4. Bounded Minetown Visit loop (explore town, shop food/gear/Izchak magic lamp,
     buy priest protection, BUC-test pack & sacrifice on altar; tighter loot + bailout
     in Orcish Town).
  5. Post-Mines Sokoban readiness: Excalibur fountain-dipping (unwielded-safe even
     with a Mines pick-axe, src/fountain.c:362-405) + safe XL floor before Sokoban 4:4.

All behavior is strictly gated on `jf_config.MINETOWN_EARLY_PROG_V1` (default False)
for zero churn when disabled, and uses strictly public observations.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
from nle import nethack as nh
from nle.nethack import actions as A

from . import jf_config, utils
from .character import Character
from .exceptions import AgentPanic
from .glyph import G, Hunger, SS
from .item import Item, flatten_items
from .level import Level
from .strategy import Strategy


_LAMP_NAMES = frozenset(('magic lamp', 'brass lantern', 'oil lamp'))


def is_lamp_item(item: Item) -> bool:
    """True if `item` is an oil lamp, brass lantern, magic lamp, or ambiguous 'lamp'."""
    if item is None or item.category != nh.TOOL_CLASS:
        return False
    objs = getattr(item, 'objs', None) or ()
    if not objs:
        return False
    names = {getattr(o, 'name', '') for o in objs}
    return bool(names) and names.issubset(_LAMP_NAMES)


def is_item_lit(item: Item) -> bool:
    """True if public item text shows the light source is currently burning."""
    txt = str(getattr(item, 'text', '') or '').lower()
    return '(lit)' in txt or ', lit)' in txt or 'being lit' in txt


def lamp_priority_key(item: Item) -> Tuple[int, int]:
    """Preference order for keeping/lighting a lamp: magic > lantern > ambiguous > oil."""
    names = {getattr(o, 'name', '') for o in (getattr(item, 'objs', None) or ())}
    if names == {'magic lamp'}:
        rank = 4
    elif names == {'brass lantern'}:
        rank = 3
    elif 'magic lamp' in names:
        rank = 2  # unID'd 'lamp' (could be magic lamp!)
    else:
        rank = 1
    lit_bonus = 1 if is_item_lit(item) else 0
    return (rank, lit_bonus)


class MinesProgressionController:
    """Per-episode state and decisions for `MINETOWN_EARLY_PROG_V1`."""

    def __init__(self, gl: Any) -> None:
        self.gl = gl
        self.agent = gl.agent

        # Monotonic episode state
        self.mines_trip_started: bool = False
        self.mines_entered_turn: Optional[int] = None
        self.mines_floor_entered_turn: dict[Tuple[int, int], int] = {}
        self.minetown_arrived_turn: Optional[int] = None
        self.m3_checked: bool = False
        self.m4_checked: bool = False
        self.saw_regular_town: bool = False
        self.is_orcish_town: bool = False
        self.mines_visit_done: bool = False
        self.mines_bail_reason: Optional[str] = None
        self.town_angered: bool = False

        # Lamp tracking
        self.bad_lamp_keys: set[Tuple[str, str]] = set()  # (letter, text) known empty/cursed
        self.last_lamp_try_turn: int = -1000

        # Magic lamp & holy water tracking
        self.used_magic_lamp_keys: set[Tuple[str, str]] = set()
        self.last_magic_try_turn: int = -1000
        self.holy_water_made: int = 0
        self.magic_lamp_blessed: int = 0
        self.magic_lamp_rubs: int = 0
        self.wishes_triggered: int = 0

        # Post-Mines readiness tracking
        self.soko_doorstep_seen_turn: Optional[int] = None
        self.d5_hold_seen_turn: Optional[int] = None

    @staticmethod
    def enabled() -> bool:
        return bool(jf_config.MINETOWN_EARLY_PROG_V1)

    def is_mines_trip_active(self) -> bool:
        """True once the Mines/Minetown progression path is actually active for this game.

        In `main_plus_rescue` mode, stays strictly False during `BE_ON_FIRST_LEVEL` and
        for every run that skips Mines straight to `FIND_SOKOBAN` -> 0% RNG churn on strong runs!
        """
        if not self.enabled():
            return False
        mode = str(getattr(jf_config, 'MINES_ROUTE_MODE', 'full_excal') or 'full_excal')
        if mode != 'main_plus_rescue':
            return True
        from .global_logic import Milestone
        if getattr(self.gl, 'milestone', None) in (Milestone.FIND_GNOMISH_MINES, Milestone.FIND_MINETOWN):
            self.mines_trip_started = True
        return bool(self.mines_trip_started)

    @staticmethod
    def lamp_enabled() -> bool:
        return bool(jf_config.MINETOWN_EARLY_PROG_V1 or jf_config.MINES_LAMP_V1 or jf_config.MINES_COMPETENCY_V1)

    def lamp_active_now(self) -> bool:
        return bool(jf_config.MINES_LAMP_V1 or jf_config.MINES_COMPETENCY_V1 or self.is_mines_trip_active())

    def magic_lamp_active_now(self) -> bool:
        return bool(jf_config.MINES_COMPETENCY_V1 or self.is_mines_trip_active())

    # ------------------------------------------------------------------
    # Public per-step state tracking (called from GlobalLogic.update_state)
    # ------------------------------------------------------------------
    def on_step_update(self) -> None:
        if not self.is_mines_trip_active():
            return
        agent = self.agent
        if agent.character.prop.hallu:
            return
        lv = agent.current_level()
        key = lv.key()
        now = int(agent.blstats.time)

        if lv.dungeon_number == Level.GNOMISH_MINES:
            from .global_logic import Milestone
            if (self.mines_entered_turn is None
                    and self.gl.milestone in (Milestone.FIND_GNOMISH_MINES, Milestone.FIND_MINETOWN)):
                self.mines_entered_turn = now
                agent.log(
                    f'MINES_PROG entered Mines at T={now} XL={int(agent.blstats.experience_level)} '
                    f'AC={int(agent.blstats.armor_class)} gold={int(agent.blstats.gold)}'
                )
            if (key not in self.mines_floor_entered_turn
                    and self.gl.milestone in (Milestone.FIND_GNOMISH_MINES, Milestone.FIND_MINETOWN)):
                self.mines_floor_entered_turn[key] = now

            # Scan BOTH peaceful_monster_mask (get_visible_monsters skips peacefuls when quiet!)
            # and visible hostiles for living town NPCs & angered town NPCs.
            from .glyph import MON
            pm = agent.monster_tracker.peaceful_monster_mask
            saw_living_town_npc = False
            saw_orcish_mob = False
            if pm is not None and pm.any():
                for py_, px_ in zip(*pm.nonzero()):
                    g_id = int(agent.glyphs[py_, px_])
                    if MON.is_monster(g_id):
                        mn = str(getattr(MON.permonst(g_id), 'mname', '') or '')
                        if mn in ('watchman', 'watch captain', 'shopkeeper', 'aligned priest', 'high priest'):
                            saw_living_town_npc = True
            for m in agent.get_visible_monsters():
                mn = str(getattr(m[3], 'mname', '') or '')
                if mn in ('watchman', 'watch captain', 'shopkeeper', 'aligned priest', 'high priest'):
                    saw_living_town_npc = True
                    if not pm[m[1], m[2]]:
                        if not self.town_angered:
                            self.town_angered = True
                            agent.log(f'MINES_PROG town NPC hostile ({mn}) on {key} -> bailing Mines')
                elif mn in ('orc shaman', 'Uruk-hai', 'Mordor orc', 'orc-captain'):
                    saw_orcish_mob = True

            # Immediate Orcish Town detection on Mines 3-4 if orc-captain / orc shaman / Uruk-hai seen with no living town NPCs
            if lv.level_number in (3, 4) and saw_orcish_mob and not saw_living_town_npc:
                if self.gl.minetown_level is None:
                    self.gl.minetown_level = key
                    self.minetown_arrived_turn = now
                    agent.log(f'MINES_PROG detected Orcish Town via orc squad at {key} T={now}')
                if self.gl.minetown_level == key and not self.is_orcish_town:
                    self.is_orcish_town = True
                    agent.log(f'MINES_PROG classified {key} as Orcish Town via orc squad T={now}')

            # Source-verified Minetown detection (dungeon.def: RNDLEVEL "minetn" @ (3, 2))
            if lv.level_number in (3, 4):
                g = agent.glyphs
                has_shk = bool(utils.isin(g, G.SHOPKEEPER).any())
                has_shop = bool(lv.shop.any() or lv.shop_interior.any())
                has_altar = bool(lv.altars)
                n_fountains = int(utils.isin(lv.objects, G.FOUNTAIN).sum())
                n_doors = int(utils.isin(lv.objects, G.DOORS).sum())

                regular_signal = has_shk or has_shop or saw_living_town_npc
                # Mines filler floors NEVER generate altars or doors (dive_logic.py:1099, mines.des);
                # every Minetown variant including Orcish Town (minetn-1) has an altar + 8+ shop doors.
                structural_signal = has_altar or n_doors >= 2 or (n_fountains >= 2 and n_doors >= 1)

                if (regular_signal or structural_signal) and self.gl.minetown_level is None:
                    self.gl.minetown_level = key
                    self.minetown_arrived_turn = now
                    agent.log(
                        f'MINES_PROG detected Minetown at {key} T={now} '
                        f'(regular={regular_signal} altar={has_altar} fount={n_fountains} doors={n_doors})'
                    )
                elif regular_signal and self.gl.minetown_level != key:
                    self.gl.minetown_level = key
                    self.minetown_arrived_turn = now
                    self.is_orcish_town = False
                    agent.log(f'MINES_PROG authoritative Minetown override to {key} T={now}')

                if self.gl.minetown_level == key:
                    if self.minetown_arrived_turn is None:
                        self.minetown_arrived_turn = now
                    has_aligned_altar = any(
                        al not in (Character.UNKNOWN, Character.UNALIGNED)
                        for al in lv.altars.values()
                    )
                    if regular_signal or has_aligned_altar:
                        self.saw_regular_town = True
                        if self.is_orcish_town:
                            self.is_orcish_town = False
                    elif not self.saw_regular_town:
                        # Orcish Town (minetn-1): unaligned altar, orcish squad in town, or town structures with no NPCs
                        has_unaligned = Character.UNALIGNED in lv.altars.values()
                        elapsed_mt = now - self.minetown_arrived_turn
                        if has_unaligned or (structural_signal and (saw_orcish_mob or elapsed_mt >= 200)):
                            if not self.is_orcish_town:
                                self.is_orcish_town = True
                                agent.log(
                                    f'MINES_PROG classified {key} as Orcish Town '
                                    f'(unaligned={has_unaligned}, orc_mob={saw_orcish_mob}, elapsed={elapsed_mt})'
                                )

    # ------------------------------------------------------------------
    # Safety bailout & Minetown completion predicates
    # ------------------------------------------------------------------
    def _carried_healing_count(self) -> int:
        cnt = 0
        for it in flatten_items(self.agent.inventory.items):
            if it.is_unambiguous() and it.category == nh.POTION_CLASS:
                if it.object.name in ('healing', 'extra healing', 'full healing'):
                    cnt += max(1, int(it.count or 1))
        return cnt

    def should_bail_mines(self) -> Optional[str]:
        if self.mines_visit_done:
            return self.mines_bail_reason or 'done'
        agent = self.agent
        bl = agent.blstats
        now = int(bl.time)
        lv = agent.current_level()

        if getattr(agent, 'prayer_failed', False):
            if not jf_config.MINES_PF_RESCUE:
                return 'prayer_failed'
            # Under MINES_PF_RESCUE, Minetown is a lifeline (food shops + co-aligned altar sacrifice)!
            # Bail on prayer_failed only if Orcish Town, low HP, or we already checked a non-coaligned Minetown altar & no food left.
            if self.is_orcish_town:
                return 'prayer_failed_orcish'
            if lv.dungeon_number == Level.GNOMISH_MINES:
                hp_frac_pf = float(bl.hitpoints) / max(1, int(bl.max_hitpoints))
                if hp_frac_pf < 0.50:
                    return 'prayer_failed_low_hp'
                if self.gl.minetown_level is not None and lv.key() == self.gl.minetown_level:
                    if lv.altars and all(al != Character.UNKNOWN and al != agent.character.alignment for al in lv.altars.values()):
                        # Altar is non-coaligned: stay only while buy_food can still buy food
                        try:
                            if not agent.inventory.buy_food().check_condition():
                                return 'prayer_failed_noncoaligned_altar'
                        except Exception:
                            return 'prayer_failed_noncoaligned_altar'
        if agent.character.prop.hallu:
            return 'hallucinating'
        if self.town_angered:
            return 'town_angered'
        if bl.hunger_state >= Hunger.FAINTING and agent.inventory.carried_nutrition() < 50:
            # During PF rescue, Minetown food shops are our primary survival path — don't bail from Minetown!
            if not (getattr(agent, 'prayer_failed', False) and jf_config.MINES_PF_RESCUE
                    and self.gl.minetown_level is not None and not self.is_orcish_town):
                return 'fainting_no_food'
        if self.mines_entered_turn is not None:
            if now - self.mines_entered_turn >= int(jf_config.MINES_TOTAL_BUDGET):
                return 'mines_total_budget'
        if lv.dungeon_number == Level.GNOMISH_MINES:
            hp_frac = float(bl.hitpoints) / max(1, int(bl.max_hitpoints))
            if (hp_frac < 0.45
                    and not agent.is_safe_to_pray(500)
                    and self._carried_healing_count() == 0):
                return 'low_hp_no_prayer'
            if self.is_orcish_town and lv.key() == self.gl.minetown_level:
                # Orcish Town squads (orc-captains + orc shamans + Uruk-hai) shred low-AC heroes
                if (hp_frac < 0.65 and agent.hostile_near(5)) or (int(bl.armor_class) > -1 and agent.hostile_near(5)):
                    return 'orcish_hot'
            deep_ac_gate = int(jf_config.MINES_DEEP_AC_GATE)
            if (deep_ac_gate < 99 and lv.level_number >= 2 and self.gl.minetown_level is None
                    and int(bl.armor_class) > deep_ac_gate and not self._has_excalibur()):
                m2_t = self.mines_floor_entered_turn.get((Level.GNOMISH_MINES, 2), now)
                if now - m2_t >= 180 or lv.level_number >= 3:
                    return 'weak_ac_deep_mines'
            # Stagnant Mines 1-2 down-stair bailout (fixes s063/s007/s087 spending 2,600t on disconnected Mines 1)
            if lv.level_number in (1, 2) and self.gl.minetown_level is None:
                fl_t0 = self.mines_floor_entered_turn.get(lv.key(), now)
                if now - fl_t0 >= 450 and not utils.isin(lv.objects, G.STAIR_DOWN).any() and self._reachable_unseen_count() < 4:
                    return f'm{lv.level_number}_no_down_stair'
        return None

    def _minetown_has_pending_work(self) -> bool:
        agent = self.agent
        lv = agent.current_level()
        if lv.key() != self.gl.minetown_level:
            return False
        # Still carrying unpaid shop goods -> must finish shop transaction!
        if any(i.shop_status == Item.UNPAID for i in flatten_items(agent.inventory.items)):
            return True
        # Pick-axe stashed outside shop -> recover it before leaving!
        if getattr(agent.inventory, '_dig_stash', None) is not None:
            return True
        # Unseen tiles still reachable in town (keep exploring)
        stone = ~lv.seen & utils.isin(agent.glyphs, G.STONE)
        doors = utils.isin(agent.glyphs, G.DOOR_CLOSED) & (lv.door_open_count < 4)
        dis = agent.bfs()
        if stone.any() or doors.any():
            from .door_reach import diagonal_allowed
            diag_d = diagonal_allowed(agent, lv)
            if utils._FG is not None and stone.flags.c_contiguous and doors.flags.c_contiguous:
                to_visit = utils._FG.dilate_visit(stone, doors, bool(diag_d))
            else:
                to_visit = np.zeros_like(stone)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy or dx:
                            to_visit |= utils.translate(stone, dy, dx)
                            if dx == 0 or dy == 0 or diag_d:
                                to_visit |= utils.translate(doors, dy, dx)
            if int((to_visit & (dis >= 0)).sum()) >= 4:
                return True
        # Pending altar alignment check, OR haven't located guaranteed Minetown temple altar yet
        if any(al == Character.UNKNOWN and dis[p] >= 0 for p, al in lv.altars.items()):
            return True
        # Under PF rescue, stay on Minetown while a co-aligned altar exists so offer_corpses can appease Tyr!
        if (getattr(agent, 'prayer_failed', False) and jf_config.MINES_PF_RESCUE
                and any(al == agent.character.alignment and dis[p] >= 0 for p, al in lv.altars.items())):
            return True
        if (not self.is_orcish_town and not lv.altars
                and self.minetown_arrived_turn is not None
                and int(agent.blstats.time) - self.minetown_arrived_turn < 700):
            return True
        # Pending holy water creation / magic lamp blessing & wishing
        try:
            if self.use_magic_lamp_and_holy_water().check_condition():
                return True
        except Exception:
            pass
        # Pending affordable protection / food / gear buy
        try:
            if agent.buy_protection().check_condition():
                return True
        except Exception:
            pass
        try:
            if agent.inventory.buy_food().check_condition():
                return True
        except Exception:
            pass
        try:
            if agent.inventory.buy_shop_gear().check_condition():
                return True
        except Exception:
            pass
        return False

    def _reachable_unseen_count(self) -> int:
        agent = self.agent
        lv = agent.current_level()
        stone = ~lv.seen & utils.isin(agent.glyphs, G.STONE)
        doors = utils.isin(agent.glyphs, G.DOOR_CLOSED) & (lv.door_open_count < 4)
        if not stone.any() and not doors.any():
            return 0
        dis = agent.bfs()
        from .door_reach import diagonal_allowed
        diag_d = diagonal_allowed(agent, lv)
        if utils._FG is not None and stone.flags.c_contiguous and doors.flags.c_contiguous:
            to_visit = utils._FG.dilate_visit(stone, doors, bool(diag_d))
        else:
            to_visit = np.zeros_like(stone)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy or dx:
                        to_visit |= utils.translate(stone, dy, dx)
                        if dx == 0 or dy == 0 or diag_d:
                            to_visit |= utils.translate(doors, dy, dx)
        return int((to_visit & (dis >= 0)).sum())

    def _has_excalibur(self) -> bool:
        for it in flatten_items(self.agent.inventory.items):
            if 'Excalibur' in str(getattr(it, 'text', '') or ''):
                return True
        return False

    def _has_known_d14_fountain(self) -> bool:
        for (dn, ln), lv in self.agent.levels.items():
            if dn == Level.DUNGEONS_OF_DOOM and 1 <= ln <= 4:
                if utils.isin(lv.objects, G.FOUNTAIN).any():
                    return True
        return False

    def _has_mithril_coat(self) -> bool:
        for it in flatten_items(self.agent.inventory.items):
            if 'mithril-coat' in str(getattr(it, 'text', '') or '').lower():
                return True
        return False

    def first_level_plan(self):
        """Return (condition, level, restart) for Milestone.BE_ON_FIRST_LEVEL.

        Always stays safely on D1 until XL 5 (matching main's safe early ramp),
        then uses D3 (XL 5-6) / D2 (XL 7) while optionally forging Excalibur on
        any known D1-D4 fountain before entering Gnomish Mines.
        """
        mode = str(getattr(jf_config, 'MINES_ROUTE_MODE', 'full_excal') or 'full_excal')
        if mode == 'pf_and_weak':
            enter_xl = max(7, int(jf_config.MINES_ENTER_XL))
            enter_cap = max(7500, int(jf_config.MINES_ENTER_CAP_TURNS))
        else:
            enter_xl = int(jf_config.MINES_ENTER_XL)
            enter_cap = int(jf_config.MINES_ENTER_CAP_TURNS)

        def _target_dlvl() -> int:
            xl = int(self.agent.blstats.experience_level)
            if xl < 5:
                return 1
            if xl >= 7:
                return 2
            return 3

        def _done() -> bool:
            dive = self.gl.dive
            bl = self.agent.blstats
            now = int(bl.time)
            # Always honor main's exact first_level_done() exits (XL 8 + gates_ok, PF, Friday-13th, stagnant)
            if dive.first_level_done():
                return True
            if mode == 'main_plus_rescue':
                return False
            # Emergency prayer_failed exit (routes to Minetown for food shops + altar sacrifice)
            if getattr(self.agent, 'prayer_failed', False):
                return True
            gates_ok = dive.fed_for_dive() and dive.prayer_ready_for_dive() and dive.hp_ready_for_dive()
            if not gates_ok:
                return False
            if now >= enter_cap and int(bl.experience_level) >= 5:
                return True
            if int(bl.experience_level) < enter_xl:
                return False
            # At XL >= enter_xl (7+): if we already saw a fountain on D1-D4 and don't have Excalibur yet,
            # give excal_seek / dip_for_excalibur a short healthy window to forge Excalibur BEFORE Mines!
            if (jf_config.MINES_WAIT_EXCAL_ON_D13
                    and not self._has_excalibur()
                    and self._has_known_d14_fountain()
                    and now < enter_cap - 400
                    and self.gl._safe_to_dip()):
                swords = self.gl._excalibur_swords()
                if swords:
                    return False
            return True

        dl = _target_dlvl()
        return _done, (Level.DUNGEONS_OF_DOOM, dl), (lambda cur_dl=dl: _target_dlvl() != cur_dl)

    def should_skip_mines_entirely(self) -> bool:
        """Optional smart routing: skip Mines detour if hero is already strongly geared."""
        if not self.enabled():
            return False
        if getattr(self.agent, 'prayer_failed', False):
            # Under MINES_PF_RESCUE, prayer_failed goes TO Minetown (food shops + altar sacrifice!)
            return not bool(jf_config.MINES_PF_RESCUE)
        mode = str(getattr(jf_config, 'MINES_ROUTE_MODE', 'full_excal') or 'full_excal')
        skip_strong = bool(jf_config.MINES_SKIP_IF_STRONG or mode in ('cap_hybrid', 'pf_and_weak', 'main_plus_rescue'))
        if not skip_strong:
            return False
        bl = self.agent.blstats
        skip_ac = int(jf_config.MINES_SKIP_AC)
        ac_ok = int(bl.armor_class) <= skip_ac or self._has_mithril_coat()
        if jf_config.MINES_SKIP_REQUIRE_EXCAL:
            return self._has_excalibur() and ac_ok
        return ac_ok

    def _update_m34_checked(self) -> None:
        if self.gl.minetown_level is not None:
            return
        cur = self.agent.current_level()
        if cur.dungeon_number != Level.GNOMISH_MINES:
            return
        now = int(self.agent.blstats.time)
        m3_lim = int(jf_config.MINES_M3_CHECK_TURNS)
        if cur.level_number == 3 and not self.m3_checked:
            entered = self.mines_floor_entered_turn.get((Level.GNOMISH_MINES, 3), now)
            elapsed = now - entered
            if elapsed >= m3_lim or (elapsed >= 60 and self._reachable_unseen_count() < 4):
                self.m3_checked = True
                self.agent.log(f'MINES_PROG Mines 3 checked ({elapsed}t, no Minetown) -> descending to Mines 4')
        elif cur.level_number == 4 and not self.m4_checked:
            entered = self.mines_floor_entered_turn.get((Level.GNOMISH_MINES, 4), now)
            elapsed = now - entered
            if elapsed >= m3_lim + 120 or (elapsed >= 100 and self._reachable_unseen_count() < 4):
                self.m4_checked = True
                self.agent.log(f'MINES_PROG Mines 4 checked ({elapsed}t, no Minetown; m3_checked={self.m3_checked})')

    def minetown_visit_complete(self) -> bool:
        """Condition for exiting Milestone.FIND_MINETOWN -> Milestone.FIND_SOKOBAN."""
        if self.mines_visit_done:
            return True
        if getattr(self.gl, 'mines_not_found', False):
            self.mines_visit_done = True
            self.mines_bail_reason = 'mines_not_found'
            return True
        agent = self.agent
        bl = agent.blstats
        now = int(bl.time)

        bail = self.should_bail_mines()
        if bail is not None:
            self.mines_visit_done = True
            self.mines_bail_reason = bail
            agent.log(
                f'MINES_PROG exiting Mines ({bail}) at T={now} XL={int(bl.experience_level)} '
                f'AC={int(bl.armor_class)} gold={int(bl.gold)} mt={self.gl.minetown_level}'
            )
            return True

        self._update_m34_checked()
        # Safety cap if BOTH Mines 3 and Mines 4 have been checked without detecting Minetown
        if self.gl.minetown_level is None:
            if self.m3_checked and self.m4_checked:
                self.mines_visit_done = True
                self.mines_bail_reason = 'm34_no_minetown'
                agent.log('MINES_PROG both Mines 3 & 4 checked with no Minetown -> exiting Mines')
                return True
            return False

        # We have found Minetown! Stay until town sweep/shopping finishes or budget expires.
        if self.minetown_arrived_turn is None:
            self.minetown_arrived_turn = now
        elapsed = now - self.minetown_arrived_turn
        budget = int(jf_config.MINES_ORCISH_TURNS if self.is_orcish_town else jf_config.MINES_VISIT_TURNS)
        if elapsed >= budget:
            # Don't abandon mid-shop with unpaid items or stashed pick-axe unless way over budget
            has_unpaid = any(i.shop_status == Item.UNPAID for i in flatten_items(agent.inventory.items))
            has_stash = getattr(agent.inventory, '_dig_stash', None) is not None
            if (has_unpaid or has_stash) and elapsed < budget + 150:
                return False
            self.mines_visit_done = True
            self.mines_bail_reason = 'orcish_budget' if self.is_orcish_town else 'minetown_budget'
            agent.log(
                f'MINES_PROG finished Minetown ({self.mines_bail_reason}, {elapsed}t) '
                f'T={now} XL={int(bl.experience_level)} AC={int(bl.armor_class)} gold={int(bl.gold)}'
            )
            return True

        lv = agent.current_level()
        if lv.key() == self.gl.minetown_level and elapsed >= 180 and not self._minetown_has_pending_work():
            self.mines_visit_done = True
            self.mines_bail_reason = 'minetown_complete'
            agent.log(
                f'MINES_PROG completed Minetown visit in {elapsed}t '
                f'T={now} XL={int(bl.experience_level)} AC={int(bl.armor_class)} gold={int(bl.gold)}'
            )
            return True

        return False

    # ------------------------------------------------------------------
    # Navigation & homebound overrides for tour_strategy / explore_stairs
    # ------------------------------------------------------------------
    def find_minetown_target_level(self) -> Tuple[int, int]:
        """Target level while in Milestone.FIND_MINETOWN."""
        if self.gl.minetown_level is not None:
            return tuple(self.gl.minetown_level)
        # Always check Mines 3 first (50% Minetown!), then Mines 4 (50% Minetown!)
        if not self.m3_checked:
            return (Level.GNOMISH_MINES, 3)
        return (Level.GNOMISH_MINES, 4)

    def homebound_override(self, target_level: Tuple[int, int]) -> Optional[bool]:
        """Return True/False to control outer exploration_strategy(0) preempt in tour_strategy."""
        if not self.is_mines_trip_active():
            return None
        from .global_logic import Milestone
        ms = self.gl.milestone
        cur = self.agent.current_level()
        now = int(self.agent.blstats.time)

        if ms == Milestone.FIND_GNOMISH_MINES:
            # Always let go_to_level_strategy drive fast descent & stair testing across D1..D4
            # (never stall 1,500t wall-searching D1 or dead ends on D2 before checking D3/D4!)
            return True

        if ms == Milestone.FIND_MINETOWN:
            self._update_m34_checked()
            if cur.dungeon_number != Level.GNOMISH_MINES:
                return True
            if cur.level_number >= 5:
                return True  # Fell through trapdoor below Minetown: climb straight back up!
            if self.gl.minetown_level is not None:
                # Explore Minetown thoroughly; transit rapidly on other Mines floors
                return cur.key() != tuple(self.gl.minetown_level)
            if cur.level_number in (1, 2):
                return True
            if cur.level_number == 3:
                # Explore Mines 3 open area FIRST before descending to Mines 4 (Minetown is 50% on M3!)
                return bool(self.m3_checked)
            if cur.level_number == 4:
                # Explore Mines 4 until Minetown detected or m4_checked
                return bool(self.m4_checked)
            return True

        if ms == Milestone.FIND_SOKOBAN:
            if cur.dungeon_number == Level.GNOMISH_MINES:
                return True
            if self.needs_d5_xl_prep() and cur.dungeon_number == Level.DUNGEONS_OF_DOOM and 3 <= cur.level_number <= 5:
                return False
            # If we need XL readiness on D5..D9 before entering Sokoban, explore Oracle/Soko floor
            if self.needs_presoko_xl_prep() and cur.dungeon_number == Level.DUNGEONS_OF_DOOM and 4 <= cur.level_number <= 9:
                return False
            return None  # Let normal FIND_SOKOBAN homebound logic handle Main Dungeon

        return None

    def may_kick_doors_in_mines(self) -> bool:
        """NetHack 3.6.7 dokick.c:1296-1310: safe to kick a non-shop locked door when trapped in a tiny
        sealed room (e.g. minetn-6 locked closet) with zero reachable stairs and no watchman in view."""
        if not self.is_mines_trip_active():
            return False
        agent = self.agent
        lv = agent.current_level()
        if lv.dungeon_number != Level.GNOMISH_MINES:
            return True
        y0, x0 = int(agent.blstats.y), int(agent.blstats.x)
        if lv.shop[y0, x0] or lv.shop_interior[y0, x0]:
            return False
        from .combat.fight_heur import WATCH_GLYPHS
        if utils.any_in(agent.glyphs, WATCH_GLYPHS) or utils.isin(agent.glyphs, G.SHOPKEEPER).any():
            return False
        dis = agent.bfs()
        reachable_n = int((dis >= 0).sum())
        if reachable_n > 30:
            return False
        stairs = utils.isin(lv.objects, G.STAIR_UP | G.STAIR_DOWN)
        if (stairs & (dis >= 0)).any():
            return False
        return True

    def block_down_stairs(self) -> bool:
        """True if explore_stairs must NOT descend '>' from current level."""
        if not self.is_mines_trip_active():
            return False
        from .global_logic import Milestone
        cur = self.agent.current_level()
        if cur.dungeon_number == Level.GNOMISH_MINES:
            # NEVER descend deeper into Mines while trying to climb OUT to Sokoban! (fixes s001 M6, s022 M9)
            if self.gl.milestone == Milestone.FIND_SOKOBAN:
                return True
            if self.gl.milestone == Milestone.FIND_MINETOWN:
                # Never descend past Mines 4 (Minetown is strictly Mines 3-4)
                if cur.level_number >= 4:
                    return True
                # Never descend past Mines 3 until Mines 3 open area has been checked (or Minetown found here!)
                if cur.level_number == 3 and (self.gl.minetown_level == cur.key() or not self.m3_checked):
                    return True
        return False

    # ------------------------------------------------------------------
    # Post-Mines Excalibur & Sokoban XL readiness
    # ------------------------------------------------------------------
    def allow_excal_dip_with_tool(self) -> bool:
        """Allow unwielded Excalibur fountain dipping at XL>=7 even when carrying a Mines pick-axe."""
        if not self.is_mines_trip_active():
            return False
        agent = self.agent
        bl = agent.blstats
        if (bl.experience_level < 7
                or bl.hitpoints < 0.75 * bl.max_hitpoints
                or bl.hunger_state >= Hunger.WEAK
                or getattr(agent, 'prayer_failed', False)
                or agent.hostile_near(6)
                or agent.character.prop.polymorph):
            return False
        return True

    def doorstep_min_xl(self) -> int:
        return 7

    def needs_presoko_xl_prep(self) -> bool:
        """Before climbing '<' into Sokoban 4:4, avoid entering at XL 5-6 (0-9% win rate)."""
        if not self.is_mines_trip_active():
            return False
        agent = self.agent
        bl = agent.blstats
        if getattr(agent, 'prayer_failed', False) or bl.hunger_state >= Hunger.WEAK:
            return False
        min_xl = int(jf_config.MINES_PRE_SOKO_MIN_XL)
        if int(bl.experience_level) >= min_xl:
            return False
        now = int(bl.time)
        if self.soko_doorstep_seen_turn is not None and now - self.soko_doorstep_seen_turn >= 1200:
            return False
        return True

    def note_soko_doorstep(self) -> None:
        if self.soko_doorstep_seen_turn is None:
            self.soko_doorstep_seen_turn = int(self.agent.blstats.time)

    def needs_d5_xl_prep(self) -> bool:
        """Avoid plunging from Mines into D6-D9 (soldier ants/werewolves/mumaks) at XL <= 5."""
        if not self.is_mines_trip_active():
            return False
        agent = self.agent
        bl = agent.blstats
        if getattr(agent, 'prayer_failed', False) or bl.hunger_state >= Hunger.WEAK:
            return False
        if int(bl.experience_level) >= 6:
            return False
        now = int(bl.time)
        if self.d5_hold_seen_turn is not None and now - self.d5_hold_seen_turn >= 900:
            return False
        return True

    def note_d5_hold(self) -> None:
        if self.d5_hold_seen_turn is None:
            self.d5_hold_seen_turn = int(self.agent.blstats.time)

    # ------------------------------------------------------------------
    # Source-verified Lamp / Lantern management (NetHack 3.6.7 apply.c:1352-1403)
    # ------------------------------------------------------------------
    def _is_dark_mines_now(self) -> bool:
        agent = self.agent
        cur = agent.current_level()
        if cur.dungeon_number != Level.GNOMISH_MINES:
            return False
        g = agent.glyphs
        dark_tiles = int(np.sum(g == SS.S_darkroom))
        lit_tiles = int(np.sum(g == SS.S_room))
        # Dark floor if any darkroom tiles visible, or very few lit room tiles in Mines
        if dark_tiles >= 1:
            return True
        if cur.key() == self.gl.minetown_level and lit_tiles >= 30:
            return False
        return lit_tiles < 25

    def _should_extinguish_non_magic_lamp(self) -> bool:
        agent = self.agent
        cur = agent.current_level()
        if cur.dungeon_number != Level.GNOMISH_MINES:
            return True
        g = agent.glyphs
        if cur.key() == self.gl.minetown_level and int(np.sum(g == SS.S_room)) >= 40 and int(np.sum(g == SS.S_darkroom)) == 0:
            return True
        return False

    def best_pack_lamp(self, *, want_lit: Optional[bool] = None) -> Optional[Item]:
        """Return best owned non-cursed lamp (main pack or bag) matching `want_lit`."""
        cands = []
        for it in flatten_items(self.agent.inventory.items):
            if not is_lamp_item(it):
                continue
            if it.shop_status != Item.NOT_SHOP or it.status == Item.CURSED:
                continue
            if getattr(it, 'comment', None) == 'empty':
                continue
            let = ''
            try:
                if it in self.agent.inventory.items:
                    let = str(self.agent.inventory.items.get_letter(it) or '')
            except Exception:
                let = ''
            txt = str(getattr(it, 'text', '') or '')
            if (let, txt) in self.bad_lamp_keys or ('', txt) in self.bad_lamp_keys:
                continue
            lit = is_item_lit(it)
            if want_lit is not None and lit != want_lit:
                continue
            cands.append(it)
        if not cands:
            return None
        cands.sort(key=lamp_priority_key, reverse=True)
        return cands[0]

    @utils.debug_log('manage_lamp')
    @Strategy.wrap
    def manage_lamp(self):
        """Light an owned lamp/lantern in dark Mines; extinguish non-magic lamp outside dark Mines."""
        if not self.lamp_active_now():
            yield False
        agent = self.agent
        bl = agent.blstats
        now = int(bl.time)
        if (now < self.last_lamp_try_turn + 8
                or agent.in_atom_operation
                or agent.character.prop.blind
                or agent.character.prop.polymorph
                or agent.hostile_near(2)):
            yield False

        lit_lamp = self.best_pack_lamp(want_lit=True)
        need_light = self._is_dark_mines_now()
        if need_light and not self.is_mines_trip_active():
            # Under standalone MINES_COMPETENCY_V1, never burn turns lighting a lamp on a 1-turn Mines 1 stair-test!
            lv_l = agent.current_level()
            tol_l = agent.global_logic.dive.turns_on_level() if hasattr(agent, 'global_logic') else 0
            if int(lv_l.level_number) < 2 and tol_l < 10:
                need_light = False

        target = None
        turning_on = False
        if need_light and lit_lamp is None:
            cand = self.best_pack_lamp(want_lit=False)
            if cand is not None:
                target = cand
                turning_on = True
        elif (not need_light) and lit_lamp is not None and self._should_extinguish_non_magic_lamp():
            if not self.is_mines_trip_active() and not self.__dict__.get('_lit_by_mines_prog', False):
                yield False
            # Never extinguish a known magic lamp (infinite light!); only save oil on oil lamp / lantern / unknown lamp
            is_known_magic = (lit_lamp.is_unambiguous() and lit_lamp.object.name == 'magic lamp')
            if not is_known_magic:
                target = lit_lamp
                turning_on = False

        if target is None:
            yield False

        yield True
        self.last_lamp_try_turn = int(agent.blstats.time)
        try:
            agent.inventory.items.update(force=True)
            live = self.best_pack_lamp(want_lit=(not turning_on))
            if live is None:
                return
            if not turning_on and live.is_unambiguous() and live.object.name == 'magic lamp':
                return
            live = agent.inventory.move_to_inventory(live)
            if live is None:
                return
            letter = agent.inventory.items.get_letter(live)
            if not letter:
                return
            live_txt = str(getattr(live, 'text', '') or '')
            with agent.atom_operation():
                agent.step(A.Command.APPLY)
                if 'What do you want to use or apply' in (agent.single_message or agent.message or ''):
                    agent.type_text(letter)
                else:
                    agent.type_text('\x1b')
                    return
            msg = (agent.message or '').lower()
            if ('no oil' in msg or 'run out of power' in msg or 'flicker' in msg
                    or 'diving lamp' in msg):
                self.bad_lamp_keys.add((str(letter), live_txt))
                self.bad_lamp_keys.add(('', live_txt))
            agent.inventory.items.update(force=True)
            if turning_on:
                self._lit_by_mines_prog = True
            else:
                self._lit_by_mines_prog = False
            agent.log(
                f'MINES_LAMP {"ON" if turning_on else "OFF"} {live_txt!r} '
                f'on {agent.current_level().key()}: {(agent.message or "")[:80]!r}'
            )
        except (AgentPanic, AssertionError, KeyError) as e:
            agent.log(f'MINES_LAMP failed safely: {e}')

    # ------------------------------------------------------------------
    # Source-verified Co-Aligned Altar Holy Water + Blessed Magic Lamp Wish
    # (pray.c:1931 water_prayer, potion.c:1240 H2Opotion_dip, apply.c:1484 dorub)
    # ------------------------------------------------------------------
    def _find_owned_magic_lamps(self):
        out = []
        for it in flatten_items(self.agent.inventory.items):
            if (it.category == nh.TOOL_CLASS and it.is_unambiguous()
                    and it.object.name == 'magic lamp'
                    and it.shop_status == Item.NOT_SHOP
                    and it.status != Item.CURSED):
                txt = str(getattr(it, 'text', '') or '')
                if ('', txt) in self.used_magic_lamp_keys:
                    continue
                out.append(it)
        return out

    def _find_water_potions(self, *, blessed: bool):
        out = []
        for it in flatten_items(self.agent.inventory.items):
            if (it.category == nh.POTION_CLASS and it.is_unambiguous()
                    and it.object.name == 'water'
                    and it.shop_status == Item.NOT_SHOP):
                if blessed and it.status == Item.BLESSED:
                    out.append(it)
                elif (not blessed) and it.status in (Item.UNCURSED, Item.UNKNOWN):
                    out.append(it)
        return out

    @utils.debug_log('use_magic_lamp_and_holy_water')
    @Strategy.wrap
    def use_magic_lamp_and_holy_water(self):
        """Make holy water on a co-aligned altar, bless a magic lamp, and rub blessed magic lamp for a wish."""
        if not self.magic_lamp_active_now():
            yield False
        agent = self.agent
        bl = agent.blstats
        now = int(bl.time)
        lv = agent.current_level()
        if (now < self.last_magic_try_turn + 6
                or agent.in_atom_operation
                or agent.character.prop.blind
                or agent.character.prop.hallu
                or agent.character.prop.polymorph
                or (int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION])
                    & (nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU))
                or agent.hostile_near(4)
                or any(i.shop_status == Item.UNPAID for i in flatten_items(agent.inventory.items))):
            yield False

        magic_lamps = self._find_owned_magic_lamps()
        blessed_lamps = [i for i in magic_lamps if i.status == Item.BLESSED]
        unblessed_lamps = [i for i in magic_lamps if i.status in (Item.UNCURSED, Item.UNKNOWN)]
        holy_waters = self._find_water_potions(blessed=True)
        plain_waters = self._find_water_potions(blessed=False)

        action_kind = None
        target_altar = None

        # Priority 1: Rub a blessed magic lamp (apply.c:1484-1499: 80% wish, 0% hostile!)
        if (blessed_lamps
                and not lv.shop_interior[bl.y, bl.x]
                and not agent.hands_welded()):
            action_kind = 'rub_magic_lamp'
        # Priority 2: Bless an unblessed magic lamp by dipping into holy water (potion.c:1245)
        elif (unblessed_lamps and holy_waters
                and lv.objects[bl.y, bl.x] not in (G.FOUNTAIN | {SS.S_pool, SS.S_water, SS.S_lava})):
            action_kind = 'bless_magic_lamp'
        # Priority 3: Create holy water on a reachable co-aligned altar (pray.c:1931)
        elif (plain_waters
                and (unblessed_lamps or (self.is_mines_trip_active() and not holy_waters and sum(max(1, int(w.count or 1)) for w in plain_waters) >= 2))
                and not getattr(agent, 'prayer_failed', False)
                and agent.is_safe_to_pray(1100)
                and bl.hitpoints >= 0.85 * bl.max_hitpoints
                and bl.hunger_state <= Hunger.NOT_HUNGRY
                and agent.inventory.carried_nutrition() >= 700
                and not agent.hostile_near(6)
                and lv.altars):
            co_altars = [p for p, al in lv.altars.items() if al == agent.character.alignment]
            if co_altars:
                dis = agent.bfs()
                reach = [p for p in co_altars if dis[p] >= 0]
                if reach:
                    target_altar = min(reach, key=lambda p: dis[p])
                    action_kind = 'make_holy_water'

        if action_kind is None:
            yield False

        yield True
        self.last_magic_try_turn = int(agent.blstats.time)

        try:
            if action_kind == 'rub_magic_lamp':
                agent.inventory.items.update(force=True)
                lamps = [i for i in self._find_owned_magic_lamps() if i.status == Item.BLESSED]
                if not lamps:
                    return
                lamp = agent.inventory.move_to_inventory(lamps[0])
                if lamp is None:
                    return
                let = agent.inventory.items.get_letter(lamp)
                if not let:
                    return
                lamp_txt = str(getattr(lamp, 'text', '') or '')
                try:
                    with agent.atom_operation():
                        agent.step(A.Command.RUB)
                        if 'rub' in (agent.single_message or agent.message or '').lower():
                            agent.type_text(let)
                        else:
                            agent.type_text('\x1b')
                            return
                    self.magic_lamp_rubs += 1
                    msg_l = (agent.message or '').lower()
                    if 'wish' in msg_l or 'djinni' in msg_l:
                        self.wishes_triggered += 1
                    agent.log(f'MINES_MAGIC_LAMP rub {lamp_txt!r}: {(agent.message or "")[:100]!r}')
                finally:
                    try:
                        agent.inventory.items.update(force=True)
                        best_wep = agent.inventory.get_best_melee_weapon()
                        if best_wep is not None and not best_wep.equipped and best_wep.status != Item.CURSED:
                            agent.inventory.wield(best_wep)
                    except (AgentPanic, AssertionError):
                        pass
                return

            if action_kind == 'bless_magic_lamp':
                agent.inventory.items.update(force=True)
                lamps = [i for i in self._find_owned_magic_lamps() if i.status in (Item.UNCURSED, Item.UNKNOWN)]
                hws = self._find_water_potions(blessed=True)
                if not lamps or not hws:
                    return
                lamp = agent.inventory.move_to_inventory(lamps[0])
                hw = agent.inventory.move_to_inventory(hws[0])
                if lamp is None or hw is None:
                    return
                l_let = agent.inventory.items.get_letter(lamp)
                w_let = agent.inventory.items.get_letter(hw)
                if not l_let or not w_let:
                    return
                with agent.atom_operation():
                    agent.step(A.Command.DIP)
                    if 'What do you want to dip?' in (agent.single_message or agent.message or ''):
                        agent.type_text(l_let)
                    else:
                        agent.type_text('\x1b')
                        return
                    if 'into?' in (agent.single_message or agent.message or ''):
                        agent.type_text(w_let)
                    else:
                        agent.type_text('\x1b')
                        return
                agent.inventory.items.update(force=True)
                self.magic_lamp_blessed += 1
                agent.log(f'MINES_MAGIC_LAMP blessed with holy water: {(agent.message or "")[:100]!r}')
                return

            if action_kind == 'make_holy_water' and target_altar is not None:
                ay, ax = int(target_altar[0]), int(target_altar[1])
                if (int(agent.blstats.y), int(agent.blstats.x)) != (ay, ax):
                    agent.go_to(ay, ax)
                    if (int(agent.blstats.y), int(agent.blstats.x)) != (ay, ax):
                        return
                if agent.current_level().altars.get((ay, ax)) != agent.character.alignment:
                    return
                if agent.hostile_near(5) or getattr(agent, 'prayer_failed', False) or not agent.is_safe_to_pray(1100):
                    return
                agent.inventory.items.update(force=True)
                waters = [w for w in self._find_water_potions(blessed=False) if w.can_be_dropped_from_inventory()]
                if not waters:
                    return
                dropped = []
                for w in waters:
                    w_top = agent.inventory.move_to_inventory(w)
                    if w_top is not None:
                        dropped.append(w_top)
                if not dropped:
                    return
                agent.inventory.drop(dropped)
                agent.pray()
                agent.inventory.get_items_below_me()
                blessed_floor = [
                    i for i in (agent.inventory.items_below_me or ())
                    if i.category == nh.POTION_CLASS and i.is_unambiguous()
                    and i.object.name == 'water' and i.shop_status == Item.NOT_SHOP
                ]
                if blessed_floor:
                    agent.inventory.pickup(blessed_floor)
                agent.inventory.items.update(force=True)
                self.holy_water_made += 1
                agent.log(f'MINES_ALTAR made holy water on {agent.current_level().key()} (count={len(blessed_floor)})')
        except (AgentPanic, AssertionError, KeyError) as e:
            agent.log(f'MINES_MAGIC_LAMP/HW failed safely: {e}')
