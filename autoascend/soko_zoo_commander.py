"""Bounded-menu Zoo Tactical Commander on solved Sokoban 4:1 using models/gemini-4-neon.

Strict public observations only. Python constructs and pre-validates every
offered tactical option against NetHack 3.6.7 mechanics (couldsee LOS, intact
Elbereth, passive-paralysis, M2_STALK stair-follow, bounce safety) and executes
the validated choice natively. Falls back cleanly to fight2 on fight_choke or
any transport/parse error.
"""
import json
from nle import nethack as nh

from . import jf_config, utils
from .combat.fight_heur import preserve_critical_elbereth
from .combat.public_threat import couldsee_clear_path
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
})

SAFE_OFFENSIVE_WANDS = frozenset({
    'cold', 'fire', 'lightning', 'magic missile', 'sleep', 'death',
    'teleportation', 'cancellation',
})

EMERGENCY_POTIONS = frozenset({'full healing', 'extra healing', 'healing', 'speed'})

ZOO_SYSTEM_PROMPT = (
    "You are the Tactical Commander for a lawful dwarven Valkyrie clearing the "
    "solved NetHack 3.6.7 Sokoban top-level (4:1) treasure zoo.\n"
    "You MUST choose exactly ONE option ID from `offered_menu`.\n"
    "Priorities:\n"
    "1. Survive multi-threat combos (pyrolisk fiery gaze, chickatrice/cockatrice "
    "stoning, gelatinous cube passive paralysis with follow-up hitters, quantum "
    "mechanic/nymph/elven/elemental burst).\n"
    "2. Never waste an intact Elbereth ward unnecessarily; engrave Elbereth "
    "when swarmed by Elbereth-respecting threats and no ranged/gaze damage is landing.\n"
    "3. Use high-value wands (sleep/death/cold/fire/lightning/magic missile/"
    "teleportation) decisively against lethal zoo threats with clear LOS.\n"
    "4. Drink healing/speed or retreat down '>' stairs when overwhelmed and "
    "stalker-free.\n"
    "5. Choose `fight_choke` when standard melee/ranged fighting in the choke is best.\n"
    'Respond ONLY with strict JSON: {"choice": "<exact_menu_id>", "reason": "<brief>"}'
)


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
    return {
        (-1, 0): 'N', (1, 0): 'S', (0, -1): 'W', (0, 1): 'E',
        (-1, -1): 'NW', (-1, 1): 'NE', (1, -1): 'SW', (1, 1): 'SE',
    }[(dy, dx)]


class SokoZooCommander:
    """Bounded-menu tactical commander for solved 4:1 zoo fights."""

    COOLDOWN_TURNS = 8
    MAX_CALLS_PER_GAME = 20

    def __init__(self, agent, *, call_fn=call_gemini_neon_json):
        self.agent = agent
        self.call_fn = call_fn
        self.calls = 0
        self.last_call_turn = -10**9
        self.last_hp_frac = 1.0
        self.last_danger_names = frozenset()

    def should_consult(self):
        """Return visible hostiles list if 4:1 zoo pressure warrants consultation, else None."""
        a = self.agent
        if not jf_config.GEMINI_NEON_ZOO_COMMANDER:
            return None
        if self.calls >= self.MAX_CALLS_PER_GAME:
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
        y0, x0 = int(bl.y), int(bl.x)
        near4_danger = frozenset(
            m[3].mname for m in mons
            if m[3].mname in ZOO_HIGH_DANGER and max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 4
        )
        hp_frac = bl.hitpoints / max(1, bl.max_hitpoints)
        losing = bool(a.losing_fight())
        # Consult only under real tactical threat (never burn the 20-call budget at 100% HP
        # against ordinary zoo trash where fight2 already dominates).
        under_pressure = losing or (hp_frac < 0.75) or bool(near4_danger)
        if not under_pressure:
            return None
        dt = int(bl.time) - self.last_call_turn
        hp_drop = self.last_hp_frac - hp_frac >= 0.15
        new_danger = bool(near4_danger - self.last_danger_names)
        if dt < self.COOLDOWN_TURNS and not hp_drop and not new_danger:
            return None
        return mons

    def build_menu_and_context(self, mons):
        """Build strictly public tactical snapshot and pre-validated bounded menu."""
        a = self.agent
        bl = a.blstats
        lv = a.current_level()
        dive = a.global_logic.dive
        y0, x0 = int(bl.y), int(bl.x)
        opaque = ~lv.walkable & ~utils.isin(lv.objects, G.FLOOR | G.STAIR_UP | G.STAIR_DOWN | G.TRAPS)
        engr = (a.inventory.engraving_below_me or '').lower()
        intact_elb = engr == 'elbereth'

        mon_rows = []
        for dist, my, mx, pm, _ in sorted(mons, key=lambda m: m[0])[:12]:
            my, mx = int(my), int(mx)
            los = bool(couldsee_clear_path(opaque, (y0, x0), (my, mx)))
            mon_rows.append({
                'name': pm.mname,
                'dist': int(dist),
                'pos': [my, mx],
                'speed': int(getattr(pm, 'mmove', 12)),
                'ignores_elbereth': bool(dive._ignores_elbereth(pm)),
                'los_clear': los,
                'danger': pm.mname in ZOO_HIGH_DANGER,
            })

        menu = {
            'fight_choke': {'kind': 'fight_choke', 'desc': 'Delegate turn to standard fight2 melee/ranged/choke.'},
        }

        # 1. engrave_elbereth (never waste turns engraving at >=85% HP unless fight outlook is losing)
        hp_frac = bl.hitpoints / max(1, bl.max_hitpoints)
        losing_now = bool(a.losing_fight())
        near4 = [m for m in mons if max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 4]
        respecting = [m for m in near4 if not dive._ignores_elbereth(m[3])]
        if ((hp_frac < 0.85 or losing_now) and not intact_elb and a.can_engrave()
                and not a.elbereth_blocked() and not dive.shot_recently() and respecting):
            menu['engrave_elbereth'] = {
                'kind': 'engrave_elbereth',
                'desc': f'Write Elbereth in dust here (scares {[m[3].mname for m in respecting[:4]]}).',
            }

        # 2. zap_wand:<letter>:<dir>
        critical_elb = intact_elb and preserve_critical_elbereth(a, losing=losing_now)
        if not (critical_elb and hp_frac < 0.50):
            # Find clear-LOS aligned targets within 8 squares
            dir_targets = {}
            for dist, my, mx, pm, _ in sorted(mons, key=lambda m: m[0]):
                my, mx = int(my), int(mx)
                if max(abs(my - y0), abs(mx - x0)) > 8:
                    continue
                dvec = _cardinal_or_diag_dir(y0, x0, my, mx)
                if dvec is None:
                    continue
                if not couldsee_clear_path(opaque, (y0, x0), (my, mx)):
                    continue
                # Never fire through a peaceful monster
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
                if dlab not in dir_targets:
                    dir_targets[dlab] = (dvec, pm.mname, int(dist), pm)

            if dir_targets:
                from .combat.wand_safety import wand_affects_species
                for item in a.inventory.items:
                    if not item.is_wand() or not item.is_unambiguous():
                        continue
                    wname = item.object.name
                    if wname not in SAFE_OFFENSIVE_WANDS:
                        continue
                    if a.inventory.is_known_empty(item) or item.comment == 'EMPT':
                        continue
                    # Bounce safety: fire/lightning/magic missile only at >= 60% HP unless cold (Valkyrie cold-res)
                    if wname in ('fire', 'lightning', 'magic missile') and hp_frac < 0.60:
                        continue
                    letter = a.inventory.items.get_letter(item)
                    if not letter:
                        continue
                    # Offer best 2 lined-up directions per wand to keep menu compact
                    for dlab, (dvec, tname, tdist, tpm) in list(dir_targets.items())[:2]:
                        if jf_config.L1_COMBAT_WAND_FIX_V1 and not wand_affects_species(wname, tpm):
                            continue
                        mid = f'zap_wand:{letter}:{dlab}'
                        menu[mid] = {
                            'kind': 'zap_wand',
                            'letter': letter,
                            'wand_name': wname,
                            'dir': list(dvec),
                            'desc': f'Zap {item.text} {dlab} at {tname} (dist {tdist}).',
                        }

        # 3. use_item:<letter> (healing/speed potions, unicorn horn when impaired, scare monster)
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
                    'desc': f'Quaff {item.text}.',
                }
            elif item.category == nh.SCROLL_CLASS and name == 'scare monster':
                menu[f'use_item:{letter}'] = {
                    'kind': 'drop_scare',
                    'letter': letter,
                    'desc': f'Drop {item.text} underfoot to ward zoo monsters.',
                }
            elif impaired and item.category == nh.TOOL_CLASS and name == 'unicorn horn':
                menu[f'use_item:{letter}'] = {
                    'kind': 'apply_horn',
                    'letter': letter,
                    'desc': f'Apply {item.text} to cure impairment.',
                }

        # 4. retreat_stairs (only if > reachable <= 12 steps and no adjacent M2_STALK)
        adj_stalker = any(
            max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 1
            and bool(getattr(m[3], 'mflags2', 0) & M2_STALK)
            for m in mons
        )
        dis = a.bfs()
        downs = [p for p in zip(*utils.isin(lv.objects, G.STAIR_DOWN).nonzero()) if dis[p] >= 0 and dis[p] <= 12]
        stair_dist = None
        if downs and not adj_stalker:
            sy, sx = min(downs, key=lambda p: int(dis[p]))
            stair_dist = int(dis[sy, sx])
            menu['retreat_stairs'] = {
                'kind': 'retreat_stairs',
                'pos': [int(sy), int(sx)],
                'dist': stair_dist,
                'desc': f'Descend > now (dist 0)' if stair_dist == 0 else f'Retreat toward > stairs at {(int(sy), int(sx))} (dist {stair_dist}).',
            }

        pray_gap = None if a.last_prayer_turn is None else int(bl.time - a.last_prayer_turn)
        context = {
            'turn': int(bl.time),
            'hp': int(bl.hitpoints),
            'hpmax': int(bl.max_hitpoints),
            'ac': int(bl.armor_class),
            'xl': int(bl.experience_level),
            'hunger_state': int(bl.hunger_state),
            'prayer_gap': pray_gap,
            'prayer_failed': bool(a.prayer_failed),
            'intact_elbereth': intact_elb,
            'losing_fight': bool(a.losing_fight()),
            'pos': [y0, x0],
            'stair_dist': stair_dist,
            'visible_hostiles': mon_rows,
            'offered_menu': {k: v['desc'] for k, v in menu.items()},
        }
        return menu, context

    def choose(self, mons):
        """Pure read-only consultation returning an executable action spec, or None to defer to fight2.

        Calling this BEFORE Strategy.wrap yields True ensures fight_choke and
        transient errors never preempt or perturb fight2's generator state.
        """
        a = self.agent
        bl = a.blstats
        menu, context = self.build_menu_and_context(mons)
        # If only fight_choke is legal, no reason to spend an API call!
        if len(menu) <= 1:
            return None

        y0, x0 = int(bl.y), int(bl.x)
        self.calls += 1
        self.last_call_turn = int(bl.time)
        self.last_hp_frac = bl.hitpoints / max(1, bl.max_hitpoints)
        self.last_danger_names = frozenset(
            m[3].mname for m in mons
            if m[3].mname in ZOO_HIGH_DANGER and max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 4
        )

        try:
            text, meta, _ = self.call_fn(
                system_prompt=ZOO_SYSTEM_PROMPT,
                user_prompt=json.dumps(context, separators=(',', ':')),
                timeout=45.0,
                max_output_tokens=4096,
                temperature=0.1,
            )
            parsed = json.loads(text)
            choice = parsed.get('choice') if isinstance(parsed, dict) else None
            reason = str(parsed.get('reason', ''))[:160] if isinstance(parsed, dict) else ''
        except Exception as err:
            a.log(f'ZOO_COMMANDER error ({type(err).__name__}): {err}')
            return None

        if choice not in menu:
            a.log(f'ZOO_COMMANDER invalid_choice={choice!r} offered={sorted(menu)}')
            return None

        spec = menu[choice]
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
            return False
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
        if kind == 'retreat_stairs':
            sy, sx = spec['pos']
            if (int(bl.y), int(bl.x)) == (sy, sx):
                a.move('>')
            else:
                a.go_to(sy, sx)
            return True
        return False

    def decide_and_execute(self, mons):
        """Consult models/gemini-4-neon and execute the chosen action."""
        spec = self.choose(mons)
        return self.execute(spec) if spec is not None else False
