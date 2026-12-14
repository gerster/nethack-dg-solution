"""Rich-context bounded-menu Zoo Tactical Commander on solved Sokoban 4:1 using models/gemini-4-neon.

Strict public observations only. Gives Gemini 4 Neon full local tactical vision
(13x27 ASCII map crop, complete carried inventory, monster DPT/specials/LOS,
recent messages, HP trajectory, intrinsics, recent decisions) and a Python-
validated bounded action menu (fight_choke, step:<dir>, zap_wand:<slot>:<dir>,
use_item:<slot>, engrave_elbereth, pray, retreat_stairs) grounded in NetHack
3.6.7 mechanics (couldsee LOS, wand species immunity, Sokoban noteleport,
intact Elbereth, M2_STALK stair-follow, bounce safety).
Falls back cleanly to fight2 on fight_choke or any transport/parse error.
"""
import json
import numpy as np
from nle import nethack as nh

from . import jf_config, utils
from .combat.fight_heur import preserve_critical_elbereth
from .combat.public_threat import couldsee_clear_path
from .combat.wand_safety import safe_striking_path, wand_affects_species
from .gemini_neon_expert import call_gemini_neon_json
from .glyph import G, MON
from .glyph.monflag import M2_STALK
from .item import Item
from .level import Level

ZOO_HIGH_DANGER = frozenset({
    'pyrolisk', 'chickatrice', 'cockatrice', 'quantum mechanic', 'ogre lord',
    'gelatinous cube', 'troll', 'rock troll', 'ice troll', 'minotaur',
    'leocrotta', 'fire elemental', 'air elemental', 'water elemental',
    'black unicorn', 'sergeant', 'lieutenant', 'captain', 'wraith',
    'vampire', 'vampire lord', 'mumak', 'winter wolf', 'hell hound',
    'mountain nymph', 'wood nymph', 'water nymph', 'mind flayer',
    'master mind flayer', 'shocking sphere', 'flaming sphere', 'freezing sphere',
    'gray dragon', 'red dragon', 'black dragon', 'blue dragon', 'white dragon',
    'green dragon', 'orange dragon', 'yellow dragon', 'silver dragon',
})

# NetHack 3.6.7 teleport.c:1296: Sokoban has level.flags.noteleport=1, so wand
# of teleportation fails on Sokoban monsters ("A mysterious force prevents...").
SAFE_OFFENSIVE_WANDS = frozenset({
    'cold', 'fire', 'lightning', 'magic missile', 'sleep', 'death',
    'striking', 'slow monster', 'cancellation',
})

EMERGENCY_POTIONS = frozenset({'full healing', 'extra healing', 'healing', 'speed'})

MONSTER_SPECIAL_NOTES = {
    'pyrolisk': 'fiery_gaze_2d6_ignores_elbereth_any_couldsee_LOS',
    'fire elemental': 'passive_fire_8d4_on_melee_and_3d6_claw',
    'chickatrice': 'stoning_touch_and_hiss',
    'cockatrice': 'stoning_touch_and_hiss',
    'gelatinous cube': 'passive_paralysis_on_melee',
    'floating eye': 'passive_paralysis_on_melee_never_melee',
    'mountain nymph': 'steals_armor_or_items',
    'wood nymph': 'steals_armor_or_items',
    'water nymph': 'steals_armor_or_items',
    'quantum mechanic': 'high_dmg_teleport_and_speed_toggle',
    'leocrotta': 'speed_18_heavy_melee_burst',
    'mumak': 'heavy_melee_burst',
    'troll': 'heavy_melee_regenerates_revives',
    'rock troll': 'heavy_melee_regenerates_revives',
    'ice troll': 'heavy_melee_cold_res_regenerates_revives',
    'mind flayer': 'brain_suck_and_psychic_blast',
    'master mind flayer': 'brain_suck_and_psychic_blast',
}

ZOO_SYSTEM_PROMPT = (
    "You are the Grandmaster Tactical Commander for a lawful dwarven Valkyrie "
    "clearing the solved NetHack 3.6.7 Sokoban top-level (4:1) treasure zoo.\n"
    "You receive the exact local ASCII map (`local_map`, `@` is hero), full "
    "public inventory, visible hostiles with NetHack 3.6.7 DPT & special notes, "
    "hero state, recent messages, and recent decisions.\n"
    "You MUST choose exactly ONE option ID from `offered_menu`.\n"
    "Key NetHack 3.6.7 tactical principles:\n"
    "1. Survive multi-threat combos: pyrolisk fiery gaze (ignores Elbereth at "
    "any clear LOS — break LOS with `step:<dir>` around a corner/boulder or "
    "zap/blind it with lightning/cold/striking!), fire elemental (passive 8d4 "
    "fire on melee without fire res — zap cold for bonus 6d6+6d3 or ranged!), "
    "chickatrice/cockatrice stoning, gelatinous cube/floating eye paralysis, "
    "nymph gear theft (snipe before adjacent!), leocrotta/troll/mumak burst.\n"
    "2. Positioning is huge: use `step:<dir>` when stepping 1 tile breaks "
    "pyrolisk LOS, pulls back into a 1-wide corridor choke, or cuts adjacent "
    "attackers from 2-3 down to 1. Use `wait_choke` when already in a safe "
    "1-wide corridor choke with no adjacent monster and you want monsters to "
    "funnel into the doorway instead of `fight_choke` stepping into the open room. "
    "Both `wait_choke` and stepping into a choke automatically hold the choke for "
    "up to 4 turns (until a monster steps adjacent or danger changes) — if monsters "
    "are asleep/distant and won't come out, choose `fight_choke` to advance.\n"
    "3. Use high-value wands decisively (especially multi-target beams or "
    "eliminating nymphs/pyrolisks/fire elementals/dragons/chickatrices). "
    "Valkyries have intrinsic cold resistance (cold rays never hurt hero).\n"
    "4. Engrave Elbereth when swarmed by Elbereth-respecting threats AND not "
    "exposed to pyrolisk gaze or adjacent Elbereth-ignorers; never break an "
    "intact critical Elbereth unnecessarily.\n"
    "5. Drink healing/speed, `pray` at critical HP when safe, or `retreat_stairs` "
    "when overwhelmed and stalker-free.\n"
    "6. Choose `fight_choke` when standard melee/ranged fighting in place is best.\n"
    'Respond ONLY with strict JSON: {"choice": "<exact_menu_id>", "reason": "<brief>"}'
)

_DIR_VECS = {
    'N': (-1, 0), 'S': (1, 0), 'W': (0, -1), 'E': (0, 1),
    'NW': (-1, -1), 'NE': (-1, 1), 'SW': (1, -1), 'SE': (1, 1),
}
_VEC_TO_DIR = {v: k for k, v in _DIR_VECS.items()}


def _cardinal_or_diag_dir(y0, x0, y1, x1):
    dy, dx = y1 - y0, x1 - x0
    if dy == 0 and dx == 0:
        return None
    if dy == 0:
        return (0, 1 if dx > 0 else -1)
    if dx == 0:
        return (1 if dy > 0 else -1, 0)
    if abs(dy) == abs(dx):
        return (1 if dy > 0 else -1, 1 if dx > 0 else -1)
    return None


def _dir_label(dy, dx):
    return _VEC_TO_DIR[(dy, dx)]


def _extract_local_map(agent, y0, x0, radius_y=6, radius_x=13):
    """Build a compact strictly-public ASCII map crop centered on hero (y0, x0)."""
    obs = getattr(agent, 'last_observation', None)
    chars = obs.get('chars') if isinstance(obs, dict) else None
    lv = agent.current_level()
    h, w = lv.walkable.shape
    y_min = max(0, y0 - radius_y)
    y_max = min(h, y0 + radius_y + 1)
    x_min = max(0, x0 - radius_x)
    x_max = min(w, x0 + radius_x + 1)
    rows = []
    if chars is not None and getattr(chars, 'shape', None) == (h, w):
        for y in range(y_min, y_max):
            line = ''.join(chr(int(c)) if 32 <= int(c) <= 126 else ' ' for c in chars[y, x_min:x_max])
            rows.append(f'r{y:02d}:{line}')
    else:
        # Fallback from public walkable/objects/monsters (used in lightweight unit tests)
        mon_pos = {(int(m[1]), int(m[2])): m[3].mname[0] for m in agent.get_visible_monsters()}
        for y in range(y_min, y_max):
            buf = []
            for x in range(x_min, x_max):
                if (y, x) == (y0, x0):
                    buf.append('@')
                elif (y, x) in mon_pos:
                    buf.append(mon_pos[(y, x)])
                elif lv.objects[y, x] in G.STAIR_DOWN:
                    buf.append('>')
                elif lv.objects[y, x] in G.STAIR_UP:
                    buf.append('<')
                elif lv.objects[y, x] in G.DOOR_CLOSED:
                    buf.append('+')
                elif lv.walkable[y, x]:
                    buf.append('.')
                else:
                    buf.append('#')
            rows.append(f'r{y:02d}:{"".join(buf)}')
    return {'origin': [y_min, x_min], 'rows': rows}


class SokoZooCommander:
    """Rich-context bounded-menu tactical commander for solved 4:1 zoo fights."""

    COOLDOWN_TURNS = 6
    CALM_COOLDOWN_TURNS = 25
    ELBERETH_REST_COOLDOWN_TURNS = 25
    CHOKE_HOLD_TURNS = 4
    STEP_LOOP_WINDOW_TURNS = 40
    MAX_CALLS_PER_GAME = None  # uncapped
    # Hard wall-clock safety rail (driver budget is 1200s): leave >=600s for NetHack engine steps
    MAX_API_SECONDS_PER_GAME = 600.0

    def __init__(self, agent, *, call_fn=call_gemini_neon_json):
        self.agent = agent
        self.call_fn = call_fn
        self.calls = 0
        self.total_api_seconds = 0.0
        self.last_call_turn = -10**9
        self.last_hp_frac = 1.0
        self.last_danger_names = frozenset()
        self.seen_danger_names = set()
        self.last_pyro_exposed = False
        self.recent_decisions = []
        self._hold_tile = None
        self._hold_until = -1
        self._hold_hp = 0
        self._recent_steps = []
        self._zap_cd = {}
        self._scare_tiles = set()
        self._transport_disabled = False

    def _opaque_grid(self):
        a = self.agent
        lv = a.current_level()
        objs = np.asarray(lv.objects, dtype=np.int16)
        glyphs = np.asarray(getattr(a, 'glyphs', objs), dtype=np.int16)
        opaque = (
            (~lv.walkable & ~utils.isin(objs, G.FLOOR | G.STAIR_UP | G.STAIR_DOWN | G.TRAPS))
            | utils.isin(objs, G.DOOR_CLOSED)
            | utils.isin(glyphs, G.BOULDER)
        )
        return objs, glyphs, opaque

    def _near_danger_names(self, mons, y0, x0, opaque):
        names = set()
        for m in mons:
            nm = m[3].mname
            if nm not in ZOO_HIGH_DANGER:
                continue
            my, mx = int(m[1]), int(m[2])
            cdist = max(abs(my - y0), abs(mx - x0))
            if cdist <= 1 or (cdist <= 5 and couldsee_clear_path(opaque, (y0, x0), (my, mx))):
                names.add(nm)
        return frozenset(names)

    def pending_hold_spec(self):
        """Return a zero-API-call choke-hold wait spec while honoring a recent Neon choke decision."""
        if self._hold_tile is None:
            return None
        a = self.agent
        if not (jf_config.GEMINI_NEON_ZOO_COMMANDER or jf_config.SOKO_ZOO_PLANNER_V2):
            self._hold_tile = None
            return None
        lv = a.current_level()
        if lv.key() != (Level.SOKOBAN, 1) or getattr(a, '_soko_prize_logged', False) or not a._soko_top_solved():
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
        if int(getattr(bl, 'hunger_state', 1)) >= 3:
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

    def should_consult(self):
        """Return visible hostiles list if 4:1 zoo pressure warrants consultation, else None."""
        a = self.agent
        det_mode = bool(jf_config.SOKO_ZOO_PLANNER_V2 and not jf_config.GEMINI_NEON_ZOO_COMMANDER)
        if not (jf_config.GEMINI_NEON_ZOO_COMMANDER or det_mode):
            return None
        if det_mode and getattr(a, 'inventory', None) is not None and int(getattr(a.blstats, 'armor_class', 10)) <= 1:
            dive0 = getattr(getattr(a, 'global_logic', None), 'dive', None)
            if not (dive0 is not None and hasattr(dive0, 'pyrolisk_gaze_exposed') and dive0.pyrolisk_gaze_exposed()):
                return None
        if not det_mode and self._transport_disabled:
            return None
        if not det_mode and self.MAX_CALLS_PER_GAME is not None and self.calls >= self.MAX_CALLS_PER_GAME:
            return None
        if not det_mode and self.MAX_API_SECONDS_PER_GAME is not None and self.total_api_seconds >= self.MAX_API_SECONDS_PER_GAME:
            return None
        lv = a.current_level()
        if lv.key() != (Level.SOKOBAN, 1):
            return None
        if getattr(a, '_soko_prize_logged', False) or not a._soko_top_solved():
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
        _, _, opaque = self._opaque_grid()
        near5_danger = self._near_danger_names(mons, y0, x0, opaque)
        pyro_exposed = bool(dive.pyrolisk_gaze_exposed()) if hasattr(dive, 'pyrolisk_gaze_exposed') else False
        adj_now = sum(1 for m in mons if max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 1)
        hp_frac = bl.hitpoints / max(1, bl.max_hitpoints)
        losing = bool(a.losing_fight())
        # Never waste turns against a single non-danger trash monster at >=45% HP
        if len(mons) == 1 and not near5_danger and not losing and not pyro_exposed and hp_frac >= 0.45:
            return None
        truly_new_danger = bool(near5_danger - self.seen_danger_names)
        active_pressure = losing or (hp_frac < (0.78 if det_mode else 0.75)) or pyro_exposed or (det_mode and (adj_now >= 2 or len(mons) >= 3))
        if not active_pressure and not truly_new_danger:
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
        base_cd = 1 if det_mode else self.COOLDOWN_TURNS
        effective_cd = self.ELBERETH_REST_COOLDOWN_TURNS if safe_elb_rest else base_cd
        hp_drop = self.last_hp_frac - hp_frac >= 0.15
        new_danger = (truly_new_danger and (active_pressure or dt >= base_cd)) or (
            pyro_exposed and not self.last_pyro_exposed
        )
        critical = (hp_frac < 0.35) and not safe_elb_rest
        if dt < effective_cd and not hp_drop and not new_danger and not (critical and dt >= 1):
            return None
        return mons

    def build_menu_and_context(self, mons):
        """Build rich strictly-public tactical snapshot and pre-validated bounded menu."""
        a = self.agent
        bl = a.blstats
        lv = a.current_level()
        dive = a.global_logic.dive
        y0, x0 = int(bl.y), int(bl.x)
        h, w = lv.walkable.shape
        objs, glyphs, opaque = self._opaque_grid()
        engr = (a.inventory.engraving_below_me or '').lower()
        intact_elb = engr == 'elbereth'
        hp_frac = bl.hitpoints / max(1, bl.max_hitpoints)
        losing_now = bool(a.losing_fight())
        pyro_exposed = bool(dive.pyrolisk_gaze_exposed()) if hasattr(dive, 'pyrolisk_gaze_exposed') else False

        try:
            import escalation
            dpt_fn = lambda nm: round(float(escalation.their_dpt(nm, bl.armor_class)), 1)
        except Exception:
            dpt_fn = lambda _nm: 0.0

        obs = getattr(a, 'last_observation', None)
        chars = obs.get('chars') if isinstance(obs, dict) else None

        mon_rows = []
        pyro_positions = []
        for dist, my, mx, pm, _ in sorted(mons, key=lambda m: m[0])[:16]:
            my, mx = int(my), int(mx)
            los = bool(couldsee_clear_path(opaque, (y0, x0), (my, mx)))
            dvec = _cardinal_or_diag_dir(y0, x0, my, mx)
            dlab = _dir_label(*dvec) if dvec else 'off-axis'
            if pm.mname == 'pyrolisk':
                pyro_positions.append((my, mx))
            ch = ''
            if chars is not None and getattr(chars, 'shape', None) == (h, w):
                cval = int(chars[my, mx])
                ch = chr(cval) if 32 <= cval <= 126 else ''
            row = {
                'name': pm.mname,
                'char': ch,
                'dist': int(dist),
                'pos': [my, mx],
                'dir': dlab,
                'speed': int(getattr(pm, 'mmove', 12)),
                'dpt': dpt_fn(pm.mname),
                'ignores_elbereth': bool(dive._ignores_elbereth(pm)),
                'los_clear': los,
                'danger': pm.mname in ZOO_HIGH_DANGER,
            }
            note = MONSTER_SPECIAL_NOTES.get(pm.mname)
            if note:
                row['special'] = note
            mon_rows.append(row)

        menu = {
            'fight_choke': {'kind': 'fight_choke', 'desc': 'Delegate turn to standard fight2 melee/ranged/choke.'},
        }

        dis = a.bfs()
        downs = [p for p in zip(*utils.isin(objs, G.STAIR_DOWN).nonzero()) if dis[p] >= 0]
        stair_pos = min(downs, key=lambda p: int(dis[p])) if downs else None
        stair_dist = int(dis[stair_pos]) if stair_pos is not None else None

        # 1. Tactical 1-step movement: step:<dir> (break pyrolisk LOS, enter choke, cut adjacent count)
        adj_now = sum(1 for m in mons if max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 1)
        here_walk_nbrs = sum(
            1 for ddy, ddx in _DIR_VECS.values()
            if 0 <= y0 + ddy < h and 0 <= x0 + ddx < w and lv.walkable[y0 + ddy, x0 + ddx]
        )
        if adj_now == 0 and here_walk_nbrs <= 2 and not pyro_exposed and not dive.shot_recently():
            menu['wait_choke'] = {
                'kind': 'wait_choke',
                'desc': f'Hold position up to {self.CHOKE_HOLD_TURNS + 1} turns in this 1-wide choke at {(y0, x0)} until a monster steps adjacent.',
            }
        here_pyro_los = bool(pyro_positions) and any(couldsee_clear_path(opaque, (y0, x0), pp) for pp in pyro_positions)
        step_cands = []
        mon_mask = getattr(a.monster_tracker, 'monster_mask', None)
        mon_coords = {(int(m[1]), int(m[2])) for m in mons}
        cur_turn = int(bl.time)
        for dlab, (dy, dx) in _DIR_VECS.items():
            ny, nx = y0 + dy, x0 + dx
            if not (0 <= ny < h and 0 <= nx < w):
                continue
            occupied = bool(mon_mask[ny, nx]) if mon_mask is not None else ((ny, nx) in mon_coords)
            if not lv.walkable[ny, nx] or occupied:
                continue
            if objs[ny, nx] in G.DOOR_CLOSED or objs[ny, nx] in G.TRAPS or glyphs[ny, nx] in G.BOULDER:
                continue
            # Sokoban diagonal squeeze check (doors or boulders/walls on both sides)
            if dy and dx:
                if objs[y0, x0] in G.DOORS or objs[ny, nx] in G.DOORS:
                    continue
                if ((not lv.walkable[y0 + dy, x0] or glyphs[y0 + dy, x0] in G.BOULDER)
                        and (not lv.walkable[y0, x0 + dx] or glyphs[y0, x0 + dx] in G.BOULDER)):
                    continue
            adj_after = sum(1 for m in mons if max(abs(int(m[1]) - ny), abs(int(m[2]) - nx)) <= 1)
            new_pyro_los = bool(pyro_positions) and any(couldsee_clear_path(opaque, (ny, nx), pp) for pp in pyro_positions)
            breaks_pyro = here_pyro_los and not new_pyro_los
            # Anti-oscillation guard: if we already took this exact step (from -> to) within
            # STEP_LOOP_WINDOW_TURNS and did not break pyrolisk LOS, suppress repeating it
            # (at >=70% HP after 1 repeat — defeats sleeping-monster doorway ping-pong even when
            # adj_after < adj_now; at <70% HP after 2 repeats).
            repeat_count = sum(
                1 for st, fr, to in self._recent_steps
                if (cur_turn - st) <= self.STEP_LOOP_WINDOW_TURNS and fr == (y0, x0) and to == (ny, nx)
            )
            if not breaks_pyro and ((hp_frac >= 0.70 and repeat_count >= 1) or repeat_count >= 2):
                continue
            walk_nbrs = sum(
                1 for ddy, ddx in _DIR_VECS.values()
                if 0 <= ny + ddy < h and 0 <= nx + ddx < w and lv.walkable[ny + ddy, nx + ddx]
            )
            choke = walk_nbrs <= 2
            closer_stair = (
                stair_pos is not None
                and abs(ny - stair_pos[0]) + abs(nx - stair_pos[1]) < abs(y0 - stair_pos[0]) + abs(x0 - stair_pos[1])
            )
            score = (4 if breaks_pyro else 0) + max(0, adj_now - adj_after) * 2 + (2 if choke else 0) + (1 if closer_stair else 0)
            if score > 0 or (hp_frac < 0.65 and adj_after <= adj_now):
                tags = []
                if breaks_pyro:
                    tags.append('breaks pyrolisk LOS')
                if adj_after < adj_now:
                    tags.append(f'adj {adj_now}->{adj_after}')
                elif adj_after > 0:
                    tags.append(f'adj={adj_after}')
                if choke:
                    tags.append('choke tile')
                if closer_stair:
                    tags.append('toward > stairs')
                hold_after = bool((choke or breaks_pyro) and adj_after == 0 and not new_pyro_los)
                step_cands.append((score, -adj_after, dlab, (ny, nx), hold_after, breaks_pyro, choke, ', '.join(tags) or 'reposition'))
        for _, neg_adj, dlab, (ny, nx), hold_after, breaks_pyro, choke, tag_str in sorted(step_cands, reverse=True)[:3]:
            menu[f'step:{dlab}'] = {
                'kind': 'step',
                'pos': [ny, nx],
                'from_pos': [y0, x0],
                'hold_after': hold_after,
                'breaks_pyro': bool(breaks_pyro),
                'choke': bool(choke),
                'adj_after': int(-neg_adj),
                'desc': f'Step {dlab} to {(ny, nx)} ({tag_str}).',
            }

        # 2. engrave_elbereth (never when pyrolisk gaze exposed, blocked, or >=85% HP unless losing)
        near4 = [m for m in mons if max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 4]
        respecting = [m for m in near4 if not dive._ignores_elbereth(m[3])]
        adj_ignorer = any(
            max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 1 and dive._ignores_elbereth(m[3])
            for m in mons
        )
        if ((hp_frac < 0.85 or losing_now) and not intact_elb and not pyro_exposed
                and not adj_ignorer and a.can_engrave() and not a.elbereth_blocked()
                and not dive.shot_recently() and respecting):
            menu['engrave_elbereth'] = {
                'kind': 'engrave_elbereth',
                'desc': f'Write Elbereth in dust here (scares {[m[3].mname for m in respecting[:4]]}).',
            }

        # 3. zap_wand:<letter>:<dir> (all aligned targets per direction + species immunity check)
        critical_elb = intact_elb and preserve_critical_elbereth(a, losing=losing_now)
        if not (critical_elb and hp_frac < 0.50):
            dir_lines = {}
            for dist, my, mx, pm, _ in sorted(mons, key=lambda m: m[0]):
                my, mx = int(my), int(mx)
                if max(abs(my - y0), abs(mx - x0)) > 8:
                    continue
                dvec = _cardinal_or_diag_dir(y0, x0, my, mx)
                if dvec is None or not couldsee_clear_path(opaque, (y0, x0), (my, mx)):
                    continue
                dy, dx = dvec
                cy, cx = y0 + dy, x0 + dx
                peaceful_in_line = False
                while (cy, cx) != (my, mx):
                    if a.monster_tracker.peaceful_monster_mask[cy, cx]:
                        peaceful_in_line = True
                        break
                    cy, cx = cy + dy, cx + dx
                if peaceful_in_line:
                    continue
                dlab = _dir_label(dy, dx)
                dir_lines.setdefault(dlab, {'vec': dvec, 'targets': []})['targets'].append((int(dist), pm))

            if dir_lines:
                # Rank directions by multi-target value & danger
                ranked_dirs = sorted(
                    dir_lines.items(),
                    key=lambda kv: (
                        sum(2 if pm.mname in ZOO_HIGH_DANGER else 1 for _, pm in kv[1]['targets']),
                        -kv[1]['targets'][0][0],
                    ),
                    reverse=True,
                )
                for item in a.inventory.items:
                    if not item.is_wand() or not item.is_unambiguous():
                        continue
                    wname = item.object.name
                    if wname not in SAFE_OFFENSIVE_WANDS:
                        continue
                    if a.inventory.is_known_empty(item) or item.comment == 'EMPT':
                        continue
                    # Bounce safety: Valkyrie is cold-resistant; fire/lightning/mm require >=50% HP
                    if wname in ('fire', 'lightning', 'magic missile') and hp_frac < 0.50:
                        continue
                    letter = a.inventory.items.get_letter(item)
                    if not letter:
                        continue
                    offered_for_wand = 0
                    for dlab, info in ranked_dirs:
                        if offered_for_wand >= 3:
                            break
                        dvec = info['vec']
                        # Filter targets that this wand actually affects (zap.c:3624-3674)
                        eff = [(d, pm) for d, pm in info['targets'] if wand_affects_species(wname, pm)]
                        if not eff:
                            continue
                        if wname == 'striking' and not safe_striking_path(a, dvec[0], dvec[1]):
                            continue
                        if (jf_config.P35_WAVE_A_V1
                                and wname in ('sleep', 'death')
                                and not a.wand_ray_self_safe(item, wname, dvec[0], dvec[1], mons)):
                            continue
                        tlist = ', '.join(f'{pm.mname}(d{d})' for d, pm in eff[:4])
                        mid = f'zap_wand:{letter}:{dlab}'
                        menu[mid] = {
                            'kind': 'zap_wand',
                            'letter': letter,
                            'wand_name': wname,
                            'dlab': dlab,
                            'dir': list(dvec),
                            'targets': [(int(d), pm.mname, bool(pm.mname in ZOO_HIGH_DANGER)) for d, pm in eff],
                            'desc': f'Zap {item.text} {dlab} hitting [{tlist}].',
                        }
                        offered_for_wand += 1

        # 4. use_item:<letter> (healing/speed potions, unicorn horn when impaired, scare monster)
        impaired = bool(int(getattr(bl, 'prop_mask', 0)) & (
            nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_TERMILL | nh.BL_MASK_FOODPOIS
        ))
        for item in a.inventory.items:
            if not item.is_unambiguous() or item.status == Item.CURSED:
                continue
            letter = a.inventory.items.get_letter(item)
            if not letter:
                continue
            name = item.object.name
            if item.category == nh.POTION_CLASS and name in EMERGENCY_POTIONS:
                if name != 'speed' and hp_frac >= 0.85:
                    continue
                menu[f'use_item:{letter}'] = {
                    'kind': 'quaff',
                    'letter': letter,
                    'item_name': name,
                    'desc': f'Quaff {item.text}.',
                }
            elif item.category == nh.SCROLL_CLASS and name == 'scare monster':
                menu[f'use_item:{letter}'] = {
                    'kind': 'drop_scare',
                    'letter': letter,
                    'item_name': name,
                    'desc': f'Drop {item.text} underfoot to ward zoo monsters.',
                }
            elif impaired and item.category == nh.TOOL_CLASS and name == 'unicorn horn':
                menu[f'use_item:{letter}'] = {
                    'kind': 'apply_horn',
                    'letter': letter,
                    'item_name': name,
                    'desc': f'Apply {item.text} to cure impairment.',
                }

        # 5. pray at critical HP (pray.c: uhp <= max/7 or uhp <= 5) when safe
        low_hp_trouble = (bl.hitpoints * 7 <= bl.max_hitpoints) or (bl.hitpoints <= 5)
        safe_pray = False
        try:
            safe_pray = bool(not a.prayer_failed and a.is_safe_to_pray(limit=1000))
        except Exception:
            safe_pray = False
        if low_hp_trouble and safe_pray:
            menu['pray'] = {
                'kind': 'pray',
                'desc': f'Pray to Tyr for critical-HP emergency full heal (hp {bl.hitpoints}/{bl.max_hitpoints}).',
            }

        # 6. retreat_stairs (only if > reachable <= 16 steps and no adjacent M2_STALK)
        adj_stalker = any(
            max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 1
            and bool(getattr(m[3], 'mflags2', 0) & M2_STALK)
            for m in mons
        )
        if stair_pos is not None and stair_dist <= 16 and not adj_stalker:
            sy, sx = int(stair_pos[0]), int(stair_pos[1])
            menu['retreat_stairs'] = {
                'kind': 'retreat_stairs',
                'pos': [sy, sx],
                'dist': stair_dist,
                'desc': 'Descend > now (dist 0).' if stair_dist == 0 else f'Retreat toward > stairs at {(sy, sx)} (dist {stair_dist}).',
            }

        # Full compact public inventory summary so Neon sees all gear/resources
        inv_summary = []
        for item in a.inventory.items:
            try:
                ltr = a.inventory.items.get_letter(item)
            except Exception:
                ltr = '?'
            inv_summary.append(f'{ltr}: {item.text}')

        pray_gap = None if a.last_prayer_turn is None else int(bl.time - a.last_prayer_turn)
        hp_hist = [[int(t), int(hp)] for t, hp in getattr(dive, '_hp_history', [])[-6:]]
        recent_msgs = [str(m)[:140] for m in getattr(a, '_message_history', [])[-6:] if m]
        _obs_intr = (
            getattr(a.character, 'observed_passive_intrinsics', {})
            if jf_config.P35_WAVE_A_V1
            else getattr(a.character.prop, 'observed_passive_intrinsics', {})
        )
        intrinsics = sorted(k for k, v in _obs_intr.items() if v)
        try:
            outlook_val = a.fight_outlook([m for m in mons if m[0] <= 4])
            outlook_val = round(float(outlook_val), 2) if outlook_val is not None else None
        except Exception:
            outlook_val = None

        context = {
            'turn': int(bl.time),
            'hp': int(bl.hitpoints),
            'hpmax': int(bl.max_hitpoints),
            'ac': int(bl.armor_class),
            'xl': int(bl.experience_level),
            'hunger_state': int(bl.hunger_state),
            'carrying_capacity': int(getattr(bl, 'carrying_capacity', 0)),
            'prayer_gap': pray_gap,
            'prayer_failed': bool(a.prayer_failed),
            'safe_to_pray': safe_pray,
            'intact_elbereth': intact_elb,
            'engraving_below_me': engr,
            'shot_recently': bool(dive.shot_recently()),
            'pyrolisk_gaze_exposed': pyro_exposed,
            'losing_fight': losing_now,
            'fight_outlook': outlook_val,
            'observed_intrinsics': intrinsics,
            'pos': [y0, x0],
            'stair_dist': stair_dist,
            'stair_pos': [int(stair_pos[0]), int(stair_pos[1])] if stair_pos is not None else None,
            'hp_history_last6': hp_hist,
            'local_map': _extract_local_map(a, y0, x0),
            'visible_hostiles': mon_rows,
            'inventory': inv_summary[:52],
            'recent_messages': recent_msgs,
            'recent_decisions': self.recent_decisions[-4:],
            'offered_menu': {k: v['desc'] for k, v in menu.items()},
        }
        return menu, context

    def _choose_deterministic_v2(self, mons, menu, context):
        """Zero-LLM ($0, <0.1ms) exact NetHack 3.6.7 physics tactical selector over `menu`."""
        a = self.agent
        hp = int(context['hp'])
        hpmax = max(1, int(context['hpmax']))
        hp_frac = hp / hpmax
        turn = int(context['turn'])
        y0, x0 = context['pos']
        pyro_exposed = bool(context['pyrolisk_gaze_exposed'])
        intact_elb = bool(context['intact_elbereth'])
        losing = bool(context['losing_fight'])
        vis_rows = context['visible_hostiles']
        adj_rows = [r for r in vis_rows if int(r['dist']) <= 1]
        adj_dpt = sum(float(r.get('dpt') or 0.0) for r in adj_rows)
        adj_ignorer = any(bool(r['ignores_elbereth']) for r in adj_rows)
        safe_elb_now = intact_elb and not pyro_exposed and not adj_ignorer and not context['shot_recently']

        # 1. Critical-HP emergency prayer / healing / impairment cure
        if 'pray' in menu and not safe_elb_now:
            return 'pray', 'det_critical_pray'

        if (hp_frac < 0.38 or (adj_dpt > 0 and hp <= max(12, int(1.8 * adj_dpt)))) and not safe_elb_now:
            heal_rank = {'full healing': 3, 'extra healing': 2, 'healing': 1}
            heals = [
                (heal_rank[sp.get('item_name', '')], mid)
                for mid, sp in menu.items()
                if sp.get('kind') == 'quaff' and sp.get('item_name') in heal_rank
            ]
            if heals:
                best_heal = sorted(heals, reverse=True)[0][1]
                return best_heal, 'det_emergency_heal'

        for mid, sp in menu.items():
            if sp.get('kind') == 'apply_horn' and hp > adj_dpt + 6:
                return mid, 'det_cure_impairment'

        # 2. Pyrolisk fiery gaze (2d6/turn ignores Elbereth): snipe/blind/cancel or step around L-corner
        has_refl = 'reflection' in context['observed_intrinsics']
        has_fire_res = 'fire resistance' in context['observed_intrinsics']
        if pyro_exposed and not has_fire_res:
            pyro_zaps = []
            pyro_pref = {
                'cold': 7,
                'lightning': 6 if has_refl else 0,
                'magic missile': 5 if has_refl else 0,
                'striking': 4, 'sleep': 3, 'cancellation': 3, 'fire': 0, 'death': 1,
            }
            for mid, sp in menu.items():
                if sp.get('kind') != 'zap_wand':
                    continue
                wname = sp['wand_name']
                dlab = sp.get('dlab', '')
                t_names = [nm for _, nm, _ in sp.get('targets', [])]
                if 'pyrolisk' not in t_names or pyro_pref.get(wname, 0) <= 0:
                    continue
                last_z = self._zap_cd.get((wname, dlab), -999)
                if wname in ('cancellation', 'sleep') and turn - last_z < 14:
                    continue
                pyro_zaps.append((pyro_pref[wname] + len(t_names), mid, wname, dlab))
            if pyro_zaps:
                _, best_mid, wname, dlab = sorted(pyro_zaps, reverse=True)[0]
                self._zap_cd[(wname, dlab)] = turn
                return best_mid, f'det_pyro_zap_{wname}'
            for mid, sp in menu.items():
                if sp.get('kind') == 'step' and sp.get('breaks_pyro'):
                    return mid, 'det_break_pyro_los'

        cur_ac = int(getattr(a.blstats, 'armor_class', 10))
        # Strict Zero-Churn TE2 delegation: when AC <= 1 (where Package 28 TE2 already wins ~80%),
        # never override TE2 except for pyrolisk gaze cover handled above (or mock tests without inventory).
        if getattr(a, 'inventory', None) is not None and cur_ac <= 1:
            return 'fight_choke', 'det_delegate_te2_hard_ac'

        # 3. Permanent speed boost at zoo engagement (Soft-AC / No-Excal / losing)
        is_fast = (
            'speed' in context['observed_intrinsics']
            or bool(getattr(a, '_fast_intrinsic', False))
            or bool(int(getattr(a.blstats, 'prop_mask', 0)) & int(getattr(nh, 'BL_MASK_FAST', 0)))
        )
        if not is_fast and (len(mons) >= 3 or any(r['danger'] for r in vis_rows) or losing or hp_frac < 0.75):
            for mid, sp in menu.items():
                if sp.get('kind') == 'quaff' and sp.get('item_name') == 'speed':
                    return mid, 'det_quaff_speed'

        # 4. High-value multi-target & priority-killer wand beams (never self-bouncing lightning/mm without reflection)
        canc_useful = {
            'cockatrice', 'chickatrice', 'pyrolisk', 'fire elemental',
            'floating eye', 'gelatinous cube', 'black pudding', 'brown pudding',
            'mountain nymph', 'wood nymph', 'water nymph',
            'vampire', 'vampire lord', 'wraith',
            'shocking sphere', 'flaming sphere', 'freezing sphere',
        }
        must_snipe = {
            'cockatrice', 'chickatrice',
            'mountain nymph', 'wood nymph', 'water nymph',
            'floating eye', 'gelatinous cube',
        }
        heavy_killer = {
            'fire elemental', 'pyrolisk', 'mind flayer', 'master mind flayer',
            'minotaur', 'mumak', 'leocrotta', 'troll', 'rock troll', 'ice troll',
            'winged gargoyle', 'black unicorn', 'elf-lord', 'Elvenking',
        }
        has_excal = any('Excalibur' in (getattr(i, 'text', '') or '') for i in getattr(getattr(a, 'inventory', None), 'items', ()))
        healthy_hard_ac = bool(cur_ac <= 1 and has_excal and hp_frac >= 0.55 and not losing)

        best_wand = None
        for mid, sp in menu.items():
            if sp.get('kind') != 'zap_wand':
                continue
            if intact_elb and not pyro_exposed and not adj_ignorer:
                continue
            wname = sp['wand_name']
            if wname in ('lightning', 'magic missile') and not has_refl:
                continue
            if wname == 'fire' and not has_fire_res and not has_refl:
                continue
            dlab = sp.get('dlab', '')
            targets = sp.get('targets', [])
            if not targets:
                continue
            if healthy_hard_ac and not any(
                (nm in must_snipe and d <= 5) or (nm == 'fire elemental' and not has_fire_res)
                for d, nm, _ in targets
            ):
                continue
            if not losing and hp_frac >= 0.72 and not any(
                (nm in must_snipe and d <= 5) or (nm == 'fire elemental' and not has_fire_res)
                for d, nm, _ in targets
            ):
                continue
            last_z = self._zap_cd.get((wname, dlab), -999)
            if wname == 'cancellation':
                if turn - last_z < 20 or not any(nm in canc_useful for _, nm, _ in targets):
                    continue
            elif wname in ('sleep', 'slow monster'):
                if turn - last_z < 10:
                    continue
            elif turn - last_z < 2 and hp_frac >= 0.65:
                continue

            sc = 0.0
            for d, nm, is_dng in targets:
                if nm in must_snipe and d <= 5:
                    sc += 30.0
                elif nm == 'fire elemental' and not has_fire_res:
                    sc += 40.0 if wname in ('cold', 'cancellation') else 30.0
                elif nm in heavy_killer or nm.endswith(' dragon'):
                    sc += 20.0 if (losing or hp_frac < 0.78 or len(adj_rows) >= 1) else 14.0
                elif is_dng:
                    sc += 10.0
                else:
                    sc += 3.5
            if wname in ('cold', 'lightning', 'fire', 'magic missile', 'sleep') and len(targets) >= 2:
                sc += 6.5 * len(targets) + (8.0 if len(targets) >= 3 else 0.0)
            if wname == 'cold':
                sc += 4.0
            if wname == 'death' and not (
                losing or hp_frac < 0.55
                or any(nm in ('minotaur', 'master mind flayer', 'Elvenking', 'cockatrice', 'chickatrice') or nm.endswith(' dragon') for _, nm, _ in targets)
            ):
                sc -= 18.0
            if sc >= 20.0 and (best_wand is None or sc > best_wand[0]):
                best_wand = (sc, mid, wname, dlab)
        if best_wand is not None:
            sc, best_mid, wname, dlab = best_wand
            self._zap_cd[(wname, dlab)] = turn
            return best_mid, f'det_wand_{wname}_{int(sc)}'

        # 5. Step out of open-room surround (x <= 48, >=2 adjacent) back into 1-wide choke
        # Strictly for hurt Soft-AC / losing positions (never bounce against sleeping zoo monsters or healthy Hard-AC)
        hurt_now = bool(getattr(a, '_hurt_recently', lambda *_: True)(2))
        retreat_cnt = int(getattr(self, '_choke_retreats', 0))
        if (False and x0 <= 48 and len(adj_rows) >= 2
                and not healthy_hard_ac
                and hurt_now
                and (losing or hp_frac < 0.78 or cur_ac >= 0)
                and retreat_cnt < 4):
            retreat_steps = [
                (1 if sp.get('choke') else 0, -int(sp.get('adj_after', 9)), int(sp['pos'][1]), mid)
                for mid, sp in menu.items()
                if sp.get('kind') == 'step' and int(sp['pos'][1]) >= x0 and int(sp.get('adj_after', 9)) < len(adj_rows)
            ]
            if retreat_steps:
                best_step = sorted(retreat_steps, reverse=True)[0][3]
                self._choke_retreats = retreat_cnt + 1
                return best_step, 'det_step_back_to_choke'

        # 6. Scare monster scroll / dust Elbereth when pressured at the choke
        if (losing or hp_frac < 0.52) and len(adj_rows) >= 1 and not intact_elb and not pyro_exposed and not adj_ignorer:
            if x0 in (49, 50) and (y0, x0) not in self._scare_tiles:
                for mid, sp in menu.items():
                    if sp.get('kind') == 'drop_scare':
                        self._scare_tiles.add((y0, x0))
                        return mid, 'det_drop_scare_choke'
            if 'engrave_elbereth' in menu and hp_frac < 0.48:
                return 'engrave_elbereth', 'det_dust_elbereth'

        return 'fight_choke', 'det_delegate_fight2'

    def choose(self, mons):
        """Pure read-only consultation returning an executable action spec, or None to defer to fight2.

        Calling this BEFORE Strategy.wrap yields True ensures fight_choke and
        transient errors never preempt or perturb fight2's generator state.
        """
        a = self.agent
        bl = a.blstats
        menu, context = self.build_menu_and_context(mons)
        if len(menu) <= 1:
            return None

        y0, x0 = int(bl.y), int(bl.x)
        _, _, opaque = self._opaque_grid()
        self.calls += 1
        self.last_call_turn = int(bl.time)
        self.last_hp_frac = bl.hitpoints / max(1, bl.max_hitpoints)
        self.last_danger_names = self._near_danger_names(mons, y0, x0, opaque)
        self.seen_danger_names.update(self.last_danger_names)
        self.last_pyro_exposed = bool(context['pyrolisk_gaze_exposed'])

        if jf_config.SOKO_ZOO_PLANNER_V2 and not jf_config.GEMINI_NEON_ZOO_COMMANDER:
            choice, reason = self._choose_deterministic_v2(mons, menu, context)
            if choice not in menu or menu[choice]['kind'] == 'fight_choke':
                return None
            spec = menu[choice]
            self.recent_decisions.append({
                'turn': int(bl.time), 'hp': context['hp'], 'choice': choice, 'reason': reason[:100],
            })
            if len(self.recent_decisions) > 8:
                self.recent_decisions = self.recent_decisions[-8:]
            a.log(f'SOKO_ZOO_PLANNER decision turn={int(bl.time)} hp={context["hp"]}/{context["hpmax"]} choice={choice} reason={reason}')
            return spec

        try:
            text, meta, _ = self.call_fn(
                system_prompt=ZOO_SYSTEM_PROMPT,
                user_prompt=json.dumps(context, separators=(',', ':')),
                timeout=45.0,
                max_output_tokens=4096,
                temperature=0.1,
                thinking_budget=1536,
            )
            self.total_api_seconds += float(meta.get('latency_s') or 0.0)
            parsed = json.loads(text)
            choice = parsed.get('choice') if isinstance(parsed, dict) else None
            reason = str(parsed.get('reason', ''))[:180] if isinstance(parsed, dict) else ''
        except Exception as err:
            meta_err = getattr(err, 'metadata', None)
            http_status = meta_err.get('http_status') if isinstance(meta_err, dict) else None
            a.log(f'ZOO_COMMANDER error ({type(err).__name__}): {err} meta={meta_err}')
            if http_status in (401, 402, 403):
                self._transport_disabled = True
                a.log(f'ZOO_COMMANDER disabling for rest of game after HTTP {http_status}')
            return None

        if choice not in menu:
            a.log(f'ZOO_COMMANDER invalid_choice={choice!r} offered={sorted(menu)}')
            return None

        spec = menu[choice]
        self.recent_decisions.append({
            'turn': int(bl.time), 'hp': context['hp'], 'choice': choice, 'reason': reason[:100],
        })
        if len(self.recent_decisions) > 8:
            self.recent_decisions = self.recent_decisions[-8:]

        a.log('ZOO_COMMANDER decision ' + json.dumps({
            'call': self.calls, 'choice': choice, 'reason': reason,
            'latency_s': meta.get('latency_s'), 'in_tok': meta.get('input_tokens'),
            'out_tok': meta.get('output_tokens'), 'hp': context['hp'],
            'hpmax': context['hpmax'], 'n_hostiles': len(mons),
        }, sort_keys=True))

        if spec['kind'] == 'fight_choke':
            return None
        return spec

    def execute(self, spec):
        """Execute a validated non-choke action spec natively."""
        if spec is None:
            return False
        a = self.agent
        bl = a.blstats

        def _item_by_letter(letter):
            return next((i for i in a.inventory.items if a.inventory.items.get_letter(i) == letter), None)

        kind = spec['kind']
        if kind == 'fight_choke':
            self._hold_tile = None
            return False
        if kind == 'wait_choke':
            if not spec.get('from_hold'):
                self._hold_tile = (int(bl.y), int(bl.x))
                self._hold_until = int(bl.time) + self.CHOKE_HOLD_TURNS
                self._hold_hp = int(bl.hitpoints)
            a.search(1)
            return True
        if kind == 'step':
            ny, nx = spec['pos']
            from_pos = tuple(spec.get('from_pos', (int(bl.y), int(bl.x))))
            self._recent_steps.append((int(bl.time), from_pos, (int(ny), int(nx))))
            if len(self._recent_steps) > 12:
                self._recent_steps = self._recent_steps[-12:]
            self._hold_tile = None
            a.move(ny, nx)
            if spec.get('hold_after') and (int(bl.y), int(bl.x)) == (int(ny), int(nx)):
                self._hold_tile = (int(ny), int(nx))
                self._hold_until = int(bl.time) + self.CHOKE_HOLD_TURNS
                self._hold_hp = int(bl.hitpoints)
            return True
        self._hold_tile = None
        if kind == 'engrave_elbereth':
            a.engrave('Elbereth')
            return True
        if kind == 'zap_wand':
            item = _item_by_letter(spec['letter'])
            if item is None:
                return False
            dy, dx = spec['dir']
            d = a.calc_direction(bl.y, bl.x, bl.y + dy, bl.x + dx)
            a.zap(item, d)
            return True
        if kind == 'quaff':
            item = _item_by_letter(spec['letter'])
            if item is None:
                return False
            a.inventory.quaff(item)
            return True
        if kind == 'drop_scare':
            item = _item_by_letter(spec['letter'])
            if item is None:
                return False
            a.inventory.drop(item, 1, smart=False)
            return True
        if kind == 'apply_horn':
            item = _item_by_letter(spec['letter'])
            if item is None:
                return False
            a.inventory.apply(item)
            return True
        if kind == 'pray':
            a._pray_reason = 'zoo_commander_low_hp'
            a.pray()
            return True
        if kind == 'retreat_stairs':
            sy, sx = spec['pos']
            if (int(bl.y), int(bl.x)) == (sy, sx):
                a.move('>')
            else:
                a.go_to(sy, sx)
            return True
        return False

    def decide_and_execute(self, mons):
        """Backward-compatible wrapper: choose() then execute()."""
        spec = self.choose(mons)
        if spec is None:
            return False
        return self.execute(spec)
