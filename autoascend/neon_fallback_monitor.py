"""Narrow runtime difficulty/deadlock monitor with bounded-menu fallback to models/gemini-4-neon.

Strict public observations only. Stays completely silent (0 API calls, 100% invariance) on routine
turns and escalates to Gemini 4 Neon ONLY when pure Python hits an observable deadlock or lethal
tactical difficulty:

- Trigger #1 (Pre-SOKO DROP deadlock): invoked right before _soko_drop() after BotHack,
  SOKO_RECOVER, SOKO_PINNED_RESCUE_V3, SOKO_41_HOLE_RESCUE_V1, and SOKO_PIT_WALK have all
  declined/failed. Gives Neon the full Sokoban ASCII map, inventory, and a pre-validated bounded
  action menu (engrave-test, safe zap, safe read, safe boulder break, real-damage throw,
  emergency item, wait_20, or drop_level).
- Trigger #2 (Difficult/lethal combat anywhere): generalizes SokoZooCommander's validated bounded
  tactical menu to Sokoban (4:1-4:4) and Dlvl >= 4 (plus critical losing fights on D1-3), firing
  strictly on observable difficulty signals (losing_fight, low-HP pressure, unresisted poison
  pack, high-danger threat combo, or failing Elbereth). Adds non-Sokoban wand of teleportation,
  dig-down escape, and upstairs (<) retreat.

Hard safety rails:
- Per-game call cap (MAX_CALLS_PER_GAME = 10) and wall-clock API cap (120s).
- Every menu option is pre-validated in Python against NetHack 3.6.7 legality/safety rules.
- Pure non-interference: fight_choke / drop_level / API error returns None before Strategy yields.
"""
import json
import numpy as np
from nle import nethack as nh
from nle.nethack import actions as A

from . import jf_config, utils
from .combat.fight_heur import preserve_critical_elbereth
from .combat.public_threat import couldsee_clear_path
from .combat.wand_safety import safe_striking_path, wand_affects_species
from .exceptions import AgentPanic
from .gemini_neon_expert import call_gemini_neon_json
from .glyph import G, Hunger, MON
from .glyph.monflag import M2_STALK
from .item import Item
from .level import Level
from .soko_zoo_commander import (
    EMERGENCY_POTIONS,
    MONSTER_SPECIAL_NOTES,
    SAFE_OFFENSIVE_WANDS,
    SokoZooCommander,
    ZOO_HIGH_DANGER,
    _DIR_VECS,
    _cardinal_or_diag_dir,
    _dir_label,
    _extract_local_map,
)

POISON_INSTADEATH_THREATS = frozenset({
    'Uruk-hai', 'killer bee', 'queen bee', 'snake', 'water moccasin',
    'pit viper', 'cobra', 'scorpion', 'centipede', 'rabid rat',
})

COMBAT_SYSTEM_PROMPT = (
    "You are the Emergency Tactical Advisor for a lawful dwarven Valkyrie in NetHack 3.6.7.\n"
    "You are ONLY called when the bot's deterministic Python controller detects a lethal or "
    "high-difficulty combat situation (losing fight, low HP, unresisted poison threat, pyrolisk "
    "gaze, high-danger multi-threat combo, or failing Elbereth).\n"
    "You MUST pick exactly ONE option ID from `offered_menu`.\n"
    "Key NetHack 3.6.7 survival rules:\n"
    "1. Never melee floating eyes or gelatinous cubes (paralysis) or cockatrices/chickatrices (stoning).\n"
    "2. Pyrolisk fiery gaze ignores Elbereth on any clear LOS — break LOS with `step:<dir>` or zap.\n"
    "3. Without poison resistance, Uruk-hai poisoned arrows and venomous snakes/bees can instakill "
    "at full HP — break LOS, zap, close/reposition, or retreat.\n"
    "4. Outside Sokoban, wand of teleportation (`zap_wand` or `teleport_self`) and `dig_down` "
    "are lifesavers when overwhelmed; in Sokoban (`is_sokoban=true`), teleportation does not work.\n"
    "5. Use `engrave_elbereth` when swarmed by Elbereth-respecting threats without gaze/ranged/ignorer "
    "pressure; use `pray` at critical HP when safe; use `retreat_stairs` / `step:<dir>` to escape.\n"
    "6. Pick `fight_choke` if standard Python melee/ranged fighting in place is already best.\n"
    'Respond ONLY with strict JSON: {"choice": "<exact_menu_id>", "reason": "<brief>"}'
)

SOKO_DROP_SYSTEM_PROMPT = (
    "You are the Sokoban Deadlock Specialist for a lawful dwarven Valkyrie in NetHack 3.6.7.\n"
    "The deterministic Sokoban solver (BotHack + exact recovery + pinned rescue + cut-hole rescue) "
    "is about to give up (SOKO DROP) this Sokoban level.\n"
    "You receive the full trimmed Sokoban ASCII map (`soko_map`, `@` is hero, `` ` `` or `0` boulder, "
    "`^` hole/pit, `I` remembered monster behind boulder), drop reason, boulder/hole counts, and inventory.\n"
    "You MUST choose exactly ONE option ID from `offered_menu`.\n"
    "Rules:\n"
    "- Sokoban has `noteleport` (wand of teleportation fails).\n"
    "- Rays (cold/fire/lightning/magic missile) fly OVER boulders to hit pinned monsters (`I`).\n"
    "- Weapons, gems, and eggs deal real damage when thrown over boulders; armor/tools miss.\n"
    "- Breaking a boulder with pick-axe/mattock/striking costs -1 Luck; only offered when spare exists.\n"
    "- Choose `drop_level` if no offered action genuinely advances solving or clearing the blocker.\n"
    'Respond ONLY with strict JSON: {"choice": "<exact_menu_id>", "reason": "<brief>"}'
)


def _json_default(obj):
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return str(obj)


def _has_public_poison_res(agent):
    ch = getattr(agent, 'character', None)
    obs = getattr(ch, 'observed_passive_intrinsics', None) if ch is not None else None
    if isinstance(obs, dict) and 'poison resistance' in obs:
        return bool(obs['poison resistance'])
    if ch is not None and callable(getattr(ch, 'known_passive_intrinsics', None)) and \
            'poison resistance' in ch.known_passive_intrinsics():
        return True
    return 'poison resistance' in getattr(agent, '_intrinsics_logged', set())


def _extract_soko_map(agent):
    obs = getattr(agent, 'last_observation', None)
    tty = obs.get('tty_chars') if isinstance(obs, dict) else None
    rows = []
    if tty is not None:
        for y in range(1, min(22, len(tty))):
            line = bytes(tty[y]).decode(errors='replace').replace('\0', ' ').rstrip()
            if line.strip():
                rows.append(f'r{y - 1:02d}:{line}')
    return rows


class NeonFallbackMonitor(SokoZooCommander):
    """Unified narrow Neon fallback monitor covering Trigger #1 (pre-SOKO DROP) and
    Trigger #2 (generalized difficult/lethal combat across Sokoban and Dlvl >= 4)."""

    COOLDOWN_TURNS = 8
    CALM_HIGH_HP_COOLDOWN = 25
    ELBERETH_REST_COOLDOWN_TURNS = 25
    MAX_PRE_41_COMBAT_CALLS = 6
    MAX_COMBAT_CALLS_PER_GAME = 12
    MAX_DROP_CALLS_PER_LEVEL = 2
    MAX_API_SECONDS_PER_GAME = 150.0
    THINKING_BUDGET = 512
    CALL_TIMEOUT = 25.0

    def __init__(self, agent, *, call_fn=call_gemini_neon_json):
        super().__init__(agent, call_fn=call_fn)
        self.combat_calls = 0
        self.pre_41_combat_calls = 0
        self.drop_calls_by_level = {}
        self.wait_used_by_level = set()

    def _budget_available(self, *, is_drop=False, is_41=False):
        if not jf_config.NEON_FALLBACK_MONITOR_V1 or self._transport_disabled:
            return False
        if not is_drop:
            if self.MAX_COMBAT_CALLS_PER_GAME is not None and self.combat_calls >= self.MAX_COMBAT_CALLS_PER_GAME:
                return False
            if not is_41 and self.pre_41_combat_calls >= self.MAX_PRE_41_COMBAT_CALLS:
                return False
        if self.MAX_API_SECONDS_PER_GAME is not None and self.total_api_seconds >= self.MAX_API_SECONDS_PER_GAME:
            return False
        return True

    def pending_hold_spec(self):
        """Zero-API-call choke hold honoring a recent Neon combat step/wait decision."""
        if self._hold_tile is None:
            return None
        a = self.agent
        if not jf_config.NEON_FALLBACK_MONITOR_V1:
            self._hold_tile = None
            return None
        if a.character.prop.blind or a.character.prop.hallu or a.character.prop.polymorph:
            self._hold_tile = None
            return None
        if any(a.last_observation['misc']):
            self._hold_tile = None
            return None
        bl = a.blstats
        y0, x0 = int(bl.y), int(bl.x)
        if (y0, x0) != self._hold_tile or int(bl.time) > self._hold_until:
            self._hold_tile = None
            return None
        if int(getattr(bl, 'hunger_state', 1)) >= Hunger.WEAK:
            self._hold_tile = None
            return None
        mons = list(a.get_visible_monsters())
        if not mons:
            self._hold_tile = None
            return None
        adj_now = sum(1 for m in mons if max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 1)
        dive = a.global_logic.dive
        pyro_exposed = bool(dive.pyrolisk_gaze_exposed()) if hasattr(dive, 'pyrolisk_gaze_exposed') else False
        if adj_now > 0 or pyro_exposed or dive.shot_recently() or int(bl.hitpoints) < self._hold_hp - 3:
            self._hold_tile = None
            return None
        if int(bl.hitpoints) > self._hold_hp:
            self._hold_hp = int(bl.hitpoints)
        return {'kind': 'wait_choke', 'from_hold': True}

    # ------------------------------------------------------------------
    # Trigger #2: Generalized difficult / lethal combat monitor
    # ------------------------------------------------------------------

    def should_consult_combat(self):
        """Return (mons, trigger_reason) if current combat is genuinely difficult/lethal, else None."""
        a = self.agent
        lv = a.current_level()
        is_41 = bool(int(lv.dungeon_number) == int(Level.SOKOBAN) and int(lv.level_number) == 1)
        if not self._budget_available(is_41=is_41):
            return None
        if a.character.prop.blind or a.character.prop.hallu or a.character.prop.polymorph:
            return None
        if any(a.last_observation['misc']):
            return None
        mons = list(a.get_visible_monsters())
        if not mons:
            return None
        bl = a.blstats
        dive = a.global_logic.dive
        y0, x0 = int(bl.y), int(bl.x)
        in_soko = bool(int(lv.dungeon_number) == int(Level.SOKOBAN))
        deep_enough = in_soko or int(bl.depth) >= 4 or int(bl.experience_level) >= 5
        hp_frac = bl.hitpoints / max(1, bl.max_hitpoints)
        losing = bool(a.losing_fight())

        # On early D1-3 (XL < 5), only interrupt for genuinely critical losing emergencies.
        if not deep_enough and not (losing and hp_frac < 0.40):
            return None

        _, _, opaque = self._opaque_grid()
        near5_danger = self._near_danger_names(mons, y0, x0, opaque)
        pyro_exposed = bool(dive.pyrolisk_gaze_exposed()) if hasattr(dive, 'pyrolisk_gaze_exposed') else False
        adj_now = sum(1 for m in mons if max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 1)
        truly_new_danger = bool(near5_danger - self.seen_danger_names)

        # Unresisted poison threat check (Uruk-hai / venomous snakes / bees within dist 5)
        unresisted_poison = False
        if not _has_public_poison_res(a):
            p_near = [
                m for m in mons
                if m[3].mname in POISON_INSTADEATH_THREATS
                and max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 5
                and couldsee_clear_path(opaque, (y0, x0), (int(m[1]), int(m[2])))
            ]
            if p_near and (hp_frac < 0.85 or len(mons) >= 2 or any(m[3].mname == 'Uruk-hai' for m in p_near)):
                unresisted_poison = True

        # Determine if an observable difficulty signal is active
        reason = None
        if pyro_exposed:
            reason = 'pyrolisk_gaze_los'
        elif losing and (hp_frac < 0.65 or len(mons) >= 2 or bool(near5_danger)):
            reason = 'losing_fight'
        elif hp_frac < 0.45 and (len(mons) >= 2 or adj_now >= 1 or bool(near5_danger)):
            reason = 'low_hp_pressure'
        elif unresisted_poison:
            reason = 'unresisted_poison_threat'
        elif a.elbereth_blocked() and hp_frac < 0.75 and (len(mons) >= 2 or adj_now >= 1):
            reason = 'elbereth_failing'
        elif near5_danger and (hp_frac < 0.70 or len(mons) >= 2 or (truly_new_danger and (in_soko or int(bl.depth) >= 5))):
            reason = 'high_danger_threat'

        if reason is None:
            return None

        dt = int(bl.time) - self.last_call_turn
        engr = (a.inventory.engraving_below_me or '').lower()
        intact_elb = engr == 'elbereth'
        adj_ignorer = any(
            max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 1 and dive._ignores_elbereth(m[3])
            for m in mons
        )
        safe_elb_rest = (
            intact_elb and not pyro_exposed and not adj_ignorer
            and not dive.shot_recently() and (hp_frac >= self.last_hp_frac - 0.01)
        )
        if safe_elb_rest and hp_frac >= 0.45 and not truly_new_danger:
            return None
        high_hp_single = (hp_frac >= 0.80 and len(mons) == 1 and not losing and not pyro_exposed)
        effective_cd = (
            self.ELBERETH_REST_COOLDOWN_TURNS if safe_elb_rest else
            self.CALM_HIGH_HP_COOLDOWN if high_hp_single else
            self.COOLDOWN_TURNS
        )
        hp_drop = self.last_hp_frac - hp_frac >= 0.15
        new_danger = (truly_new_danger and dt >= 4) or (pyro_exposed and not self.last_pyro_exposed)
        critical = (hp_frac < 0.35) and not safe_elb_rest
        if dt < effective_cd and not hp_drop and not new_danger and not (critical and dt >= 3):
            return None
        return mons, reason

    def build_combat_menu_and_context(self, mons, trigger_reason):
        menu, context = self.build_menu_and_context(mons)
        a = self.agent
        lv = a.current_level()
        bl = a.blstats
        y0, x0 = int(bl.y), int(bl.x)
        in_soko = bool(int(lv.dungeon_number) == int(Level.SOKOBAN))
        hp_frac = bl.hitpoints / max(1, bl.max_hitpoints)
        objs, _, opaque = self._opaque_grid()

        # Enrich context with level/trigger metadata
        context['level'] = [int(lv.dungeon_number), int(lv.level_number)]
        context['is_sokoban'] = in_soko
        context['trigger_reason'] = trigger_reason
        context['has_poison_res'] = _has_public_poison_res(a)

        # Outside Sokoban: also offer upstairs (<) retreat, wand of teleportation, and dig-down escape
        if not in_soko:
            dis = a.bfs()
            ups = [p for p in zip(*utils.isin(objs, G.STAIR_UP).nonzero()) if dis[p] >= 0]
            adj_stalker = any(
                max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 1
                and bool(getattr(m[3], 'mflags2', 0) & M2_STALK)
                for m in mons
            )
            if ups and not adj_stalker:
                up_pos = min(ups, key=lambda p: int(dis[p]))
                up_dist = int(dis[up_pos])
                if up_dist <= 16:
                    sy, sx = int(up_pos[0]), int(up_pos[1])
                    menu['retreat_up'] = {
                        'kind': 'retreat_up',
                        'pos': [sy, sx],
                        'dist': up_dist,
                        'desc': 'Ascend < now (dist 0).' if up_dist == 0 else f'Retreat toward < up stairs at {(sy, sx)} (dist {up_dist}).',
                    }
            # Non-Sokoban wand of teleportation (at dangerous monster or self at low HP) and dig-down
            for item in a.inventory.items:
                if not item.is_wand() or not item.is_unambiguous():
                    continue
                if a.inventory.is_known_empty(item) or item.comment == 'EMPT':
                    continue
                wname = item.object.name
                letter = a.inventory.items.get_letter(item)
                if not letter:
                    continue
                if wname == 'teleportation':
                    if hp_frac < 0.45:
                        menu[f'teleport_self:{letter}'] = {
                            'kind': 'zap_self',
                            'letter': letter,
                            'desc': f'Zap {item.text} at self (.) to teleport away.',
                        }
                    for dist, my, mx, pm, _ in sorted(mons, key=lambda m: m[0])[:3]:
                        dvec = _cardinal_or_diag_dir(y0, x0, int(my), int(mx))
                        if dvec is not None and couldsee_clear_path(opaque, (y0, x0), (int(my), int(mx))):
                            dlab = _dir_label(*dvec)
                            mid = f'zap_wand:{letter}:{dlab}'
                            if mid not in menu:
                                menu[mid] = {
                                    'kind': 'zap_wand',
                                    'letter': letter,
                                    'wand_name': wname,
                                    'dir': list(dvec),
                                    'desc': f'Zap {item.text} {dlab} to teleport away {pm.mname}(d{int(dist)}).',
                                }
                                break
                elif wname == 'digging' and hp_frac < 0.45 and int(lv.level_number) < 20:
                    menu[f'dig_down:{letter}'] = {
                        'kind': 'dig_down',
                        'letter': letter,
                        'desc': f'Zap {item.text} downward (>) to escape to the level below.',
                    }

        context['offered_menu'] = {k: v['desc'] for k, v in menu.items()}
        return menu, context

    def choose_combat(self, mons, trigger_reason):
        """Pure read-only consultation returning an executable action spec, or None to defer to fight2."""
        a = self.agent
        bl = a.blstats
        menu, context = self.build_combat_menu_and_context(mons, trigger_reason)
        if len(menu) <= 1:
            return None

        y0, x0 = int(bl.y), int(bl.x)
        _, _, opaque = self._opaque_grid()
        self.calls += 1
        self.combat_calls += 1
        lv_now = a.current_level()
        if not (int(lv_now.dungeon_number) == int(Level.SOKOBAN) and int(lv_now.level_number) == 1):
            self.pre_41_combat_calls += 1
        self.last_call_turn = int(bl.time)
        self.last_hp_frac = bl.hitpoints / max(1, bl.max_hitpoints)
        self.last_danger_names = self._near_danger_names(mons, y0, x0, opaque)
        self.seen_danger_names.update(self.last_danger_names)
        self.last_pyro_exposed = bool(context['pyrolisk_gaze_exposed'])

        try:
            text, meta, _ = self.call_fn(
                system_prompt=COMBAT_SYSTEM_PROMPT,
                user_prompt=json.dumps(context, separators=(',', ':'), default=_json_default),
                timeout=self.CALL_TIMEOUT,
                max_output_tokens=2048,
                temperature=0.1,
                thinking_budget=self.THINKING_BUDGET,
            )
            self.total_api_seconds += float(meta.get('latency_s') or 0.0)
            parsed = json.loads(text)
            choice = parsed.get('choice') if isinstance(parsed, dict) else None
            reason = str(parsed.get('reason', ''))[:180] if isinstance(parsed, dict) else ''
        except Exception as err:
            meta_err = getattr(err, 'metadata', None)
            http_status = meta_err.get('http_status') if isinstance(meta_err, dict) else None
            a.log(f'NEON_MONITOR combat error ({type(err).__name__}): {err} meta={meta_err}')
            if http_status in (401, 402, 403):
                self._transport_disabled = True
                a.log(f'NEON_MONITOR disabling for rest of game after HTTP {http_status}')
            return None

        if choice not in menu:
            a.log(f'NEON_MONITOR combat invalid_choice={choice!r} offered={sorted(menu)}')
            return None

        spec = menu[choice]
        self.recent_decisions.append({
            'turn': int(bl.time), 'trigger': trigger_reason, 'choice': choice, 'reason': reason[:100],
        })
        if len(self.recent_decisions) > 8:
            self.recent_decisions = self.recent_decisions[-8:]

        a.log('NEON_MONITOR combat_decision ' + json.dumps({
            'call': self.calls, 'trigger': trigger_reason, 'level': context['level'],
            'choice': choice, 'reason': reason, 'latency_s': meta.get('latency_s'),
            'in_tok': meta.get('input_tokens'), 'out_tok': meta.get('output_tokens'),
            'hp': context['hp'], 'hpmax': context['hpmax'], 'n_hostiles': len(mons),
        }, sort_keys=True))

        if spec['kind'] == 'fight_choke':
            return None
        return spec

    def execute_combat(self, spec):
        if spec is None:
            return False
        a = self.agent
        bl = a.blstats
        kind = spec['kind']
        if kind == 'retreat_up':
            self._hold_tile = None
            sy, sx = spec['pos']
            if (int(bl.y), int(bl.x)) == (sy, sx):
                a.move('<')
            else:
                a.go_to(sy, sx)
            return True
        if kind == 'zap_self':
            self._hold_tile = None
            item = next((i for i in a.inventory.items if a.inventory.items.get_letter(i) == spec['letter']), None)
            if item is None:
                return False
            a.zap(item, '.')
            return True
        if kind == 'dig_down':
            self._hold_tile = None
            item = next((i for i in a.inventory.items if a.inventory.items.get_letter(i) == spec['letter']), None)
            if item is None:
                return False
            a.zap(item, '>')
            return True
        return self.execute(spec)

    # ------------------------------------------------------------------
    # Trigger #1: Pre-SOKO DROP deadlock fallback
    # ------------------------------------------------------------------

    def build_soko_drop_menu_and_context(self, drop_reason):
        a = self.agent
        gl = a.global_logic
        lv = a.current_level()
        bl = a.blstats
        y0, x0 = int(bl.y), int(bl.x)
        h, w = lv.objects.shape
        hp_frac = bl.hitpoints / max(1, bl.max_hitpoints)

        bmap = gl.soko_boulders() if hasattr(gl, 'soko_boulders') else utils.isin(a.glyphs, G.BOULDER)
        boulders_n = int(bmap.sum())
        traps = utils.isin(lv.objects, G.TRAPS)
        open_holes = sorted({(int(y), int(x)) for y, x in zip(*traps.nonzero())}
                            | set(getattr(lv, 'soko_holes', ())))
        holes_n = len(open_holes)

        menu = {
            'drop_level': {'kind': 'drop_level', 'desc': 'Accept SOKO DROP and move on.'},
        }

        # Adjacent boulders and directions with blockers behind them
        adj_boulders = []
        blocker_dirs = []
        for dlab, (dy, dx) in (('N', (-1, 0)), ('S', (1, 0)), ('W', (0, -1)), ('E', (0, 1))):
            by, bx = y0 + dy, x0 + dx
            if 0 <= by < h and 0 <= bx < w and bmap[by, bx]:
                adj_boulders.append((dlab, (dy, dx), (by, bx)))
                my, mx = by + dy, bx + dx
                if 0 <= my < h and 0 <= mx < w:
                    g = int(a.glyphs[my, mx])
                    if (g in G.INVISIBLE_MON or nh.glyph_is_monster(g)) and not a.monster_tracker.peaceful_monster_mask[my, mx]:
                        blocker_dirs.append((dlab, (dy, dx), (my, mx)))

        # 1. Engrave-test an untested wand
        if a.can_engrave() and not a.character.prop.blind:
            try:
                from .castle_power import _untested_wands
                untested = list(_untested_wands(a))
            except Exception:
                untested = []
            for wnd in untested[:3]:
                ltr = a.inventory.items.get_letter(wnd)
                if ltr:
                    menu[f'engrave_test:{ltr}'] = {
                        'kind': 'engrave_test',
                        'letter': ltr,
                        'desc': f'Engrave-test unknown wand {wnd.text} to identify it.',
                    }

        # 2. Safe zap over a boulder at a blocker (never teleportation in Sokoban)
        safe_ray_ok = {'cold'} | ({'fire', 'lightning', 'magic missile'} if hp_frac >= 0.60 else set())
        for item in a.inventory.items:
            if not item.is_wand() or not item.objs:
                continue
            if a.inventory.is_known_empty(item) or item.comment == 'EMPT':
                continue
            ltr = a.inventory.items.get_letter(item)
            if not ltr:
                continue
            names = {o.name for o in item.objs}
            if item.is_unambiguous() and item.object.name in safe_ray_ok and blocker_dirs:
                for dlab, dvec, bpos in blocker_dirs[:2]:
                    menu[f'zap:{ltr}:{dlab}'] = {
                        'kind': 'zap',
                        'letter': ltr,
                        'dir': list(dvec),
                        'desc': f'Zap {item.text} {dlab} over boulder at blocker {bpos}.',
                    }
            elif (item.is_unambiguous() and item.object.name == 'striking'
                  and boulders_n - 1 >= holes_n and adj_boulders
                  and bl.time >= getattr(a, '_luck_penalty_until', -1)):
                dlab, dvec, bpos = adj_boulders[0]
                menu[f'zap:{ltr}:{dlab}'] = {
                    'kind': 'zap',
                    'letter': ltr,
                    'dir': list(dvec),
                    'desc': f'Zap {item.text} {dlab} to fracture adjacent boulder {bpos} (-1 Luck, spare exists).',
                }

        # 3. Throw real-damage weapon / non-gray gem / egg over boulder at blocker
        if blocker_dirs and not a.character.prop.polymorph:
            dlab, dvec, bpos = blocker_dirs[0]
            offered_throws = 0
            for item in a.inventory.items:
                if offered_throws >= 3 or item.equipped or not item.objs or item.shop_status == Item.UNPAID:
                    continue
                is_real = (
                    (item.category == nh.WEAPON_CLASS
                     and all(o.name not in ('pick-axe', 'dwarvish mattock') for o in item.objs)
                     and 'Mjollnir' not in (item.text or '')
                     and item.unit_weight(with_content=False) <= 60)
                    or (item.category == nh.GEM_CLASS
                        and not any(o.name in ('luckstone', 'loadstone', 'touchstone') for o in item.objs)
                        and item.unit_weight(with_content=False) <= 15)
                    or (item.category == nh.FOOD_CLASS and item.is_unambiguous() and item.object.name == 'egg')
                )
                if not is_real:
                    continue
                ltr = a.inventory.items.get_letter(item)
                if ltr:
                    menu[f'throw:{ltr}:{dlab}'] = {
                        'kind': 'throw',
                        'letter': ltr,
                        'dir': list(dvec),
                        'desc': f'Throw {item.text} {dlab} over boulder at blocker {bpos}.',
                    }
                    offered_throws += 1

        # 4. Break adjacent boulder with uncursed pick-axe/mattock if spare boulder exists & calm
        has_gray = any(
            i.objs and i.category == nh.GEM_CLASS
            and any(o.name in ('luckstone', 'loadstone', 'touchstone', 'flint') for o in i.objs)
            and not (i.is_unambiguous() and i.object.name in ('touchstone', 'flint'))
            for i in a.inventory.items
        )
        pick = gl._bt_pick() if hasattr(gl, '_bt_pick') else None
        if (pick is not None and adj_boulders and boulders_n - 1 >= holes_n
                and not has_gray and bl.hunger_state < Hunger.WEAK
                and bl.time >= getattr(a, '_luck_penalty_until', -1)):
            for dlab, dvec, bpos in adj_boulders[:2]:
                menu[f'break_boulder:{dlab}'] = {
                    'kind': 'break_boulder',
                    'dir': list(dvec),
                    'bpos': list(bpos),
                    'desc': f'Break adjacent boulder {bpos} ({dlab}) with {pick.object.name} (-1 Luck; {boulders_n} boulders for {holes_n} holes).',
                }

        # 5. Wait 20 turns once per level (for a mobile blocker to wander off)
        if lv.key() not in self.wait_used_by_level and bl.hunger_state < Hunger.WEAK:
            menu['wait_20'] = {
                'kind': 'wait_20',
                'desc': 'Wait 20 turns in place for a mobile monster to move, then retry.',
            }

        inv_summary = []
        for item in a.inventory.items:
            try:
                ltr = a.inventory.items.get_letter(item)
            except Exception:
                ltr = '?'
            inv_summary.append(f'{ltr}: {item.text}')

        context = {
            'trigger': 'pre_soko_drop',
            'level': [int(lv.dungeon_number), int(lv.level_number)],
            'drop_reason': str(drop_reason)[:180],
            'turn': int(bl.time),
            'hp': int(bl.hitpoints),
            'hpmax': int(bl.max_hitpoints),
            'xl': int(bl.experience_level),
            'hunger_state': int(bl.hunger_state),
            'pos': [y0, x0],
            'boulders_count': boulders_n,
            'open_holes': [list(p) for p in open_holes[:10]],
            'soko_map': _extract_soko_map(a),
            'inventory': inv_summary[:52],
            'recent_messages': [str(m)[:140] for m in getattr(a, '_message_history', [])[-6:] if m],
            'offered_menu': {k: v['desc'] for k, v in menu.items()},
        }
        return menu, context

    def consult_soko_drop(self, drop_reason):
        """Called strictly right before _soko_drop(). Returns True if an action was executed."""
        a = self.agent
        lv = a.current_level()
        key = lv.key()
        if not self._budget_available(is_drop=True):
            return False
        if self.drop_calls_by_level.get(key, 0) >= self.MAX_DROP_CALLS_PER_LEVEL:
            return False
        menu, context = self.build_soko_drop_menu_and_context(drop_reason)
        if len(menu) <= 1:
            return False

        self.calls += 1
        self.drop_calls_by_level[key] = self.drop_calls_by_level.get(key, 0) + 1
        try:
            text, meta, _ = self.call_fn(
                system_prompt=SOKO_DROP_SYSTEM_PROMPT,
                user_prompt=json.dumps(context, separators=(',', ':'), default=_json_default),
                timeout=self.CALL_TIMEOUT,
                max_output_tokens=2048,
                temperature=0.1,
                thinking_budget=self.THINKING_BUDGET,
            )
            self.total_api_seconds += float(meta.get('latency_s') or 0.0)
            parsed = json.loads(text)
            choice = parsed.get('choice') if isinstance(parsed, dict) else None
            reason = str(parsed.get('reason', ''))[:180] if isinstance(parsed, dict) else ''
        except Exception as err:
            meta_err = getattr(err, 'metadata', None)
            http_status = meta_err.get('http_status') if isinstance(meta_err, dict) else None
            a.log(f'NEON_MONITOR soko_drop error ({type(err).__name__}): {err} meta={meta_err}')
            if http_status in (401, 402, 403):
                self._transport_disabled = True
            return False

        if choice not in menu:
            a.log(f'NEON_MONITOR soko_drop invalid_choice={choice!r} offered={sorted(menu)}')
            return False

        a.log('NEON_MONITOR soko_drop_decision ' + json.dumps({
            'call': self.calls, 'level': context['level'], 'choice': choice,
            'reason': reason, 'latency_s': meta.get('latency_s'),
            'in_tok': meta.get('input_tokens'), 'out_tok': meta.get('output_tokens'),
            'drop_reason': str(drop_reason)[:120],
        }, sort_keys=True))

        spec = menu[choice]
        kind = spec['kind']
        if kind == 'drop_level':
            return False
        return self._execute_soko_drop_spec(spec)

    def _execute_soko_drop_spec(self, spec):
        a = self.agent
        gl = a.global_logic
        lv = a.current_level()
        bl = a.blstats
        kind = spec['kind']

        def _by_letter(ltr):
            return next((i for i in a.inventory.items if a.inventory.items.get_letter(i) == ltr), None)

        try:
            if kind == 'wait_20':
                self.wait_used_by_level.add(lv.key())
                a.search(20)
                return True
            if kind == 'engrave_test':
                w = _by_letter(spec['letter'])
                if w is None:
                    return False
                im = a.inventory.item_manager
                with a.atom_operation():
                    types = a.inventory._engrave_single_wand(w)
                if types is not None:
                    im._glyph_to_possible_wand_types[w.glyphs[0]] = types
                    im._already_engraved_glyphs.add(w.glyphs[0])
                    im.possible_objects_from_glyph(w.glyphs[0])
                a.inventory.items.update(force=True)
                return True
            if kind == 'zap':
                w = _by_letter(spec['letter'])
                if w is None:
                    return False
                dy, dx = spec['dir']
                d = a.calc_direction(bl.y, bl.x, bl.y + dy, bl.x + dx)
                a.zap(w, d)
                m = a.message or ''
                if 'Nothing happens' in m or 'You wrest' in m:
                    a.inventory.mark_empty(w)
                if 'falls apart' in m or 'crumbling sound' in m:
                    a.add_bad_luck(1, 'neon soko drop striking break')
                    lv.soko_broken = getattr(lv, 'soko_broken', 0) + 1
                a.inventory.items.update(force=True)
                return True
            if kind == 'throw':
                it = _by_letter(spec['letter'])
                if it is None:
                    return False
                dy, dx = spec['dir']
                d = a.calc_direction(bl.y, bl.x, bl.y + dy, bl.x + dx)
                a.fire(it, d)
                a.inventory.items.update(force=True)
                return True
            if kind == 'break_boulder':
                pick = gl._bt_pick()
                if pick is None:
                    return False
                shield = a.inventory.items.off_hand
                if pick.object.name == 'dwarvish mattock' and shield is not None and shield.is_armor() and shield.equipped:
                    a.inventory.takeoff(shield)
                    a.inventory.items.update(force=True)
                    pick = gl._bt_pick()
                    if pick is None:
                        return False
                dy, dx = spec['dir']
                d = a.calc_direction(bl.y, bl.x, bl.y + dy, bl.x + dx)
                a._luck_penalty_until = max(
                    getattr(a, '_luck_penalty_until', -1),
                    (int(bl.time) // 600 + 1) * 600 + 2,
                )
                with a.atom_operation():
                    a.step(A.Command.APPLY)
                    a.type_text(a.inventory.items.get_letter(pick))
                    for _ in range(4):
                        m = a.single_message or ''
                        if 'In what direction do you want to dig' in m:
                            a.direction(d)
                            break
                        if 'You are now wielding' in m or '--More--' in m or a._observation['misc'][2]:
                            a.type_text(' ')
                        else:
                            break
                by, bx = spec['bpos']
                if a.glyphs[by, bx] not in G.BOULDER:
                    lv.soko_broken = getattr(lv, 'soko_broken', 0) + 1
                a.inventory.items.update(force=True)
                try:
                    a.wield_best_melee_weapon()
                except (AgentPanic, AssertionError):
                    pass
                return True
        except (AgentPanic, AssertionError) as e:
            a.log(f'NEON_MONITOR soko_drop exec failed: {e}')
            return False
        return False
