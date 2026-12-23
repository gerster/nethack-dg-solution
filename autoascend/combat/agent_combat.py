"""Tactical combat, floating-eye safety, and boulder/Sokoban exit clearing for Agent."""
import os
import re
from collections import Counter, defaultdict
from functools import partial

import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A

from .. import combat, jf_config, jf_log, objects as O, power, utils
from ..calm_ownership import legacy_allowed
from ..character import Character
from ..exceptions import AgentChangeStrategy, AgentFinished, AgentPanic, RouteUnavailable
from ..glyph import C, G, Hunger, MON, SHOP, SS
from ..item import Item, flatten_items
from ..item.hunger import before_hunger_prayer_meal as _before_hunger_prayer_meal
from ..level import Level
from ..milestone import Milestone
from ..strategy import Strategy


class AgentCombatMixin:
    _FEYE_TOOLS = ('blindfold', 'towel')


    def _feye_safe_attack(self, y, x, *, allow_soko_junk=False):
        """Try a ranged eye attack; melee is unconditionally forbidden."""
        dy, dx = y - self.blstats.y, x - self.blstats.x
        if not self.character.prop.polymorph and self.inventory.get_best_ranged_set()[1] is not None:
            monsters = self.get_visible_monsters()
            if combat.fight_heur.ranged_priority(self, dy, dx, monsters) is not None:
                _, ammo = self.inventory.get_best_ranged_set()
                self.log(f'FEYE throwing {ammo.text!r} at the floating eye instead of hitting it')
                return self.fire(ammo, self.calc_direction(self.blstats.y, self.blstats.x, y, x))
        if not self.character.prop.polymorph:
            junk = self._feye_junk()
            if allow_soko_junk and self.current_level().dungeon_number == Level.SOKOBAN:
                if junk is None:
                    gl_f = getattr(self, 'global_logic', None)
                    if gl_f is not None and callable(getattr(gl_f, '_soko_junk_throw_item', None)):
                        junk = gl_f._soko_junk_throw_item(last_resort=True)
                if junk is None and self.inventory.items.free_slots() >= 1:
                    # Unpack 1 stack of bagged projectiles or rocks for a Sokoban corridor floating eye.
                    bag_ammo = next((
                        i for i in flatten_items(self.inventory.items)
                        if not any(x is i for x in self.inventory.items)
                        and i.shop_status != Item.UNPAID and i.count > 0
                        and (i.is_thrown_projectile()
                             or (i.objs and i.is_unambiguous() and i.object.name == 'rock'))
                    ), None)
                    if bag_ammo is not None:
                        try:
                            junk = self.inventory.move_to_inventory(bag_ammo)
                            self.inventory.items.update(force=True)
                        except (AgentPanic, AssertionError):
                            junk = None
                if junk is not None:
                    # Pass _ranged_set=(None, junk): ranged_priority(..., _ranged_set=None) calls
                    # permitted_ranged_set(), which is None here. Scoped to Sokoban corridor blockers
                    # (breakthrough, stair-clear, SOKO_EYE_KILL) for zero Pre-Soko / normal-combat churn.
                    adj_eye = (
                        max(abs(dy), abs(dx)) == 1
                        and not self.monster_tracker.peaceful_monster_mask[y, x]
                    )
                    if adj_eye or combat.fight_heur.ranged_priority(
                            self, dy, dx, self.get_visible_monsters(), _ranged_set=(None, junk)) is not None:
                        self.log(f'FEYE throwing junk {junk.text!r} at the floating eye')
                        return self.fire(junk, self.calc_direction(self.blstats.y, self.blstats.x, y, x))
            elif junk is not None and combat.fight_heur.ranged_priority(
                    self, dy, dx, self.get_visible_monsters()) is not None:
                self.log(f'FEYE throwing junk {junk.text!r} at the floating eye')
                return self.fire(junk, self.calc_direction(self.blstats.y, self.blstats.x, y, x))
        return False


    def _floating_eye_melee_reason(self, action):
        """Known public target only; uhitm.c:2876-2904 passive gaze.

        The user forbids even protected melee. Do not consult hidden native state.
        """
        directions = {A.CompassDirection.N: (-1, 0), A.CompassDirection.S: (1, 0),
                      A.CompassDirection.E: (0, 1), A.CompassDirection.W: (0, -1),
                      A.CompassDirection.NE: (-1, 1), A.CompassDirection.NW: (-1, -1),
                      A.CompassDirection.SE: (1, 1), A.CompassDirection.SW: (1, -1)}
        if (getattr(self, '_farlook_cursor_active', False)
                or (getattr(self, '_non_melee_direction_active', False))
                or action not in directions or getattr(self, 'blstats', None) is None):
            return None
        obs = getattr(self, '_observation', None)
        if obs is None or (any(obs['misc']) and not getattr(self, '_eye_attack_command', False)):
            return None
        if not getattr(self, '_eye_attack_command', False):
            env = getattr(self, 'env', None)
            if getattr(env, 'native_interface_enabled', False) and callable(getattr(env, 'native_request', None)):
                req = env.native_request()
                if req is not None and req.get('kind') != 'command':
                    return None
        y, x = self.blstats.y, self.blstats.x
        dy, dx = directions[action]
        if self._is_floating_eye_at(y + dy, x + dx):
            return 'known target'
        if int(obs['blstats'][nh.NLE_BL_CONDITION]) & (nh.BL_MASK_STUN | nh.BL_MASK_CONF):
            if any(self._is_floating_eye_at(yy, xx)
                   for yy in range(max(0, y-1), min(self.glyphs.shape[0], y+2))
                   for xx in range(max(0, x-1), min(self.glyphs.shape[1], x+2))):
                return 'confused/stunned movement beside known eye'
        return None


    def _disoriented_move_reason(self, action):
        """A requested safe direction can still attack a different adjacent tile."""
        if (not isinstance(action, A.CompassDirection) or getattr(self, 'blstats', None) is None or self.last_observation is None or any(w in (self.single_message or '') + ' '.join(self.single_popup or [])
                       for w in ('direction', 'Where do you want', 'Pick ', 'instructions', 'pick ')) or any(self._observation['misc']) or not int(self._observation['blstats'][nh.NLE_BL_CONDITION])
                & (nh.BL_MASK_STUN | nh.BL_MASK_CONF)):
            return None
        y, x = self.blstats.y, self.blstats.x
        area = np.s_[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
        if self.monster_tracker.peaceful_monster_mask[area].any():
            return 'a peaceful'
        # hack.c:1443-1455 randomizes steps; uhitm.c:2876-2904 then
        # applies the eye's passive gaze. Reflection/free action/blindness
        # permit movement; no route search or RNG is needed for this check.
        if not self._gaze_protected() and any(
                MON.is_monster(glyph) and MON.permonst(glyph).mname == 'floating eye'
                for glyph in self.glyphs[area].flat):
            return 'an unprotected floating eye'
        return None


    def _filter_disoriented_fight_actions(self, actions):
        reason = self._disoriented_move_reason(A.CompassDirection.N)
        if reason != 'an unprotected floating eye':
            return actions
        # Keep healing, ranged attacks and escape candidates in contention;
        # replacing the winning movement with SEARCH would hide those options.
        safe = [entry for entry in actions if entry[1][0] not in ('move', 'go_to', 'melee')]
        if len(safe) != len(actions) and getattr(self, '_disoriented_filtered_turn', None) != self.blstats.time:
            self._disoriented_filtered_turn = self.blstats.time
            self.log(f'DISORIENTED filtering random movement/melee near {reason}')
        return safe


    _GAZE_PROTECT = ('amulet of reflection', 'shield of reflection', 'silver dragon scale mail',
                     'silver dragon scales', 'free action')


    _REFLECTION_ITEMS = ('amulet of reflection', 'shield of reflection', 'silver dragon scale mail',
                         'silver dragon scales')


    _LR_USEFUL_WANDS = frozenset((
        'death', 'sleep', 'cold', 'fire', 'lightning', 'magic missile', 'striking',
        'teleportation', 'polymorph', 'slow monster', 'digging', 'cancellation', 'make invisible',
    ))


    def has_reflection(self):
        """Publicly known equipped reflection gear."""
        return any(i.equipped and i.objs and len(i.objs) == 1 and i.objs[0].name in self._REFLECTION_ITEMS
                   for i in self.inventory.items)


    def wand_ray_self_safe(self, wand, wname, dy, dx, monsters=None):
        """True if zapping wand (name wname) along (dy, dx) won't dangerously bounce back onto us."""
        if wname == 'striking':
            return True
        if wname == 'cold' and self.character.role == self.character.VALKYRIE:
            return True
        if self.has_reflection():
            return True
        if not callable(getattr(wand, 'is_ray_wand', None)) or not wand.is_ray_wand():
            return True
        try:
            vis = self.get_visible_monsters() if monsters is None else monsters
            path_hits = list(combat.fight_heur.simulate_wand_path(self, wand, vis, dy, dx))
            if any(isinstance(h, tuple) and p > 0 and h[3].mname in ('silver dragon', 'baby silver dragon')
                   for _, _, h, p in path_hits):
                return False
            self_p = sum(p for _, _, h, p in path_hits if h == 'self')
            if wname in ('death', 'sleep'):
                empty_reach = 15
                empty_hits = list(combat.fight_heur.simulate_wand_path(self, wand, [], dy, dx, reach=empty_reach))
                self_p = max(self_p, sum(p for _, _, h, p in empty_hits if h == 'self'))
        except Exception:  # noqa: BLE001
            return False
        limit = (1e-9) if wname in ('death', 'sleep') else 0.05
        return self_p < limit


    def _gaze_protected(self):
        """(ours) uhitm.c passive() AD_PLYS: meleeing a floating eye freezes us only if we can see it, it can see,
        and we have neither reflection nor free action. True if a melee is safe (blind, reflecting, free action)."""
        if self.character.prop.blind:
            return True
        return any(i.equipped and i.objs and len(i.objs) == 1 and i.objs[0].name in self._GAZE_PROTECT
                   for i in self.inventory.items)


    def _feye_junk(self):
        """(ours) JF_FEYE_RANGED: something expendable to throw at a floating eye (a spare weapon, a rock)."""
        for i in self.inventory.items:
            recovery=getattr(self.inventory,'meal_equipment',None)
            if recovery is not None and recovery.protects(i):
                continue
            if i.equipped or i.shop_status == Item.UNPAID or not i.objs:
                continue
            name = i.objs[0].name
            # Artifact throwing needs its own wield/strength/return handling;
            # Mjollnir must not become expendable ammunition (dothrow.c:73-81).
            if 'Mjollnir' in (i.text or ''):
                if not getattr(self, '_junk_mjollnir_logged', False):
                    self.log('JUNK retained Mjollnir: not expendable throwable ammunition')
                    self._junk_mjollnir_logged = True
                continue
            if ((self.current_level().dungeon_number == Level.SOKOBAN)):
                txt_j = i.text or ''
                if ('Excalibur' in txt_j or 'Stormbringer' in txt_j
                        or 'Grayswandir' in txt_j or 'Frost Brand' in txt_j
                        or 'Fire Brand' in txt_j or getattr(i, 'dmg_bonus', None) is not None):
                    continue
            if i.category == nh.WEAPON_CLASS and name not in ('pick-axe', 'dwarvish mattock') or \
                    name in ('rock', 'flint stone'):
                return i
        return None


    def _feye_can_safe_attack(self):
        """(ours) JF_FEYE_RANGED: a floating eye can be killed without meeting its gaze."""
        if self.character.prop.polymorph or self.blstats.time < getattr(self, '_feye_pause_until', 0):
            return False
        return self.inventory.get_best_ranged_set()[1] is not None or self._feye_junk() is not None


    def fight_outlook(self, monsters=None):
        """(2026-10-09, priority redesign step 1) Predicted HP fraction at the end of the current melee: kill the adjacent
        hostiles in order of time-to-kill (their HP ~ 4.5/level, our hits from character.get_melee_bonus with the
        wielded weapon vs their AC), taking escalation.their_dpt x FIGHT_OUTLOOK_CAL from the ones still alive.
        Offline on disc63/67 tails: '< 0.2' at a fight's start flags 54% of fatal fights and 18% of survived ones.
        None when no hostile is adjacent. Cached per turn; one shared model for the survival layers."""
        bl = self.blstats
        cache = getattr(self, '_outlook_cache', None)
        if monsters is None and cache is not None and cache[0] == bl.time:
            return cache[1]
        out = None
        try:
            import escalation
            adj = [m for m in (self.get_visible_monsters() if monsters is None else monsters)
                   if (monsters is not None or utils.adjacent((m[1], m[2]), (bl.y, bl.x))) and
                   not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
            mons = [(m[3], escalation.their_dpt(m[3].mname, bl.armor_class)) for m in adj]
            mons = [(pm, d) for pm, d in mons if d > 0]
            if mons:
                weapon = self.inventory.items.main_hand
                try:
                    roll, dmg = self.character.get_melee_bonus(weapon)
                except AssertionError:      # an unidentified weapon (xo1 T17763): judge it as bare hands + XL
                    roll, dmg = self.character.get_melee_bonus(None)
                    dmg = max(dmg, 5)
                def ttk(pm):
                    ours = utils.calc_dps(roll + getattr(pm, 'ac', 5), max(dmg, 1))
                    return max(2.5, getattr(pm, 'mlevel', 1) * 4.5) / max(ours, 0.1)
                order = sorted(mons, key=lambda md: ttk(md[0]))
                alive = list(order)
                taken = 0.0
                for pm, d in order:
                    taken += ttk(pm) * sum(dd for _, dd in alive) * jf_config.FIGHT_OUTLOOK_CAL
                    alive.remove((pm, d))
                # (2026-10-09, doctrine audit gap 4) a pyrolisk's gaze (mhitu.c gazemu AD_FIRE 2d6, speed 6 vs our 12:
                # ~3.5 HP a turn) reaches us anywhere in view and through Elbereth: it burns for the whole fight plus
                # the walk to it and its own kill time
                if monsters is None:
                    for m in self.get_visible_monsters():
                        if m[3].mname == 'pyrolisk' and not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]:
                            dist = max(abs(m[1] - bl.y), abs(m[2] - bl.x))
                            taken += 3.5 * (sum(ttk(pm) for pm, _ in order) + dist + ttk(m[3]))
                out = (bl.hitpoints - taken) / max(1, bl.max_hitpoints)
        except Exception as e:  # noqa: BLE001
            if getattr(self, '_outlook_err', None) != bl.time // 1000:
                self._outlook_err = bl.time // 1000
                self.log(f'OUTLOOK failed: {type(e).__name__}: {str(e)[:80]}')
            out = None
        if monsters is None:
            self._outlook_cache = (bl.time, out)
        return out


    def _losing_to_unseen_attacks(self, *, record=True, max_age=2):
        """Existing public damage-history signal, without BFS or monster prediction."""
        if jf_config.FIGHT_OUTLOOK_BELOW is None:
            return False
        m = self.message or ''
        hit_t = getattr(self, '_unseen_hit_t', -99)
        if re.search(r'\bIt (hits|bites|stings|butts|kicks|claws|touches|smites)', m):
            hit_t = self.blstats.time
            if record:
                self._unseen_hit_t = hit_t
        if self.blstats.time - hit_t <= max_age:
            hist = getattr(getattr(self.global_logic, 'dive', None), '_hp_history', None) or []
            old = [h for t_, h in hist if self.blstats.time - 3 <= t_ < self.blstats.time]
            if old and max(old) - self.blstats.hitpoints >= 0.2 * self.blstats.max_hitpoints and \
                    self.blstats.hitpoints < 0.7 * self.blstats.max_hitpoints:
                if record and getattr(self, '_outlook_logged', None) != self.blstats.time:
                    self._outlook_logged = self.blstats.time
                    self.log(f'OUTLOOK losing: unseen attacker, {max(old) - self.blstats.hitpoints} HP in 3 turns')
                return True
        return False


    def losing_fight(self):
        """FIGHT_OUTLOOK_BELOW: the shared 'disengage now' signal for elbereth_rest and retreat_upstairs."""
        thr = jf_config.FIGHT_OUTLOOK_BELOW
        if thr is None:
            return False
        # (2026-10-10) an unseen attacker ('It hits!') has no outlook: hunt11 s10967 went 88 -> 0 HP in 4 turns on Dlvl 2
        # without Elbereth or a wand. Heavy recent damage from 'It' counts as losing.
        if self._losing_to_unseen_attacks():
            return True
        o = self.fight_outlook()
        if o is not None and o < thr:
            if getattr(self, '_outlook_logged', None) != self.blstats.time:
                self._outlook_logged = self.blstats.time
                self.log(f'OUTLOOK losing: predicted end HP {o:.2f} of max (hp {self.blstats.hitpoints}/{self.blstats.max_hitpoints})')
            return True
        return False


    def _mobile_hostile_adjacent(self, radius=1):
        """A non-peaceful monster within `radius` (default: next to us) that can move (mmove > 3: not a mold, jelly or
        floating eye)."""
        bl = self.blstats
        return any(max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= radius and getattr(m[3], 'mmove', 12) > 3 and
                   not self.monster_tracker.peaceful_monster_mask[m[1], m[2]] for m in self.get_visible_monsters())


    def hostile_near(self, radius=6):
        """(2026-09-30) a non-peaceful monster within `radius`. The old 'get_visible_monsters()' checks counted the
        shopkeeper, the watch and peaceful gnomes -- shopping, the pick-axe drop and price identification never ran."""
        bl = self.blstats
        return any(max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= radius and
                   not self.monster_tracker.peaceful_monster_mask[m[1], m[2]] for m in self.get_visible_monsters())


    def _hurt_recently(self, turns=3):
        hist = self.global_logic.dive._hp_history
        now = self.blstats.time
        recent = [hp for t, hp in hist if t >= now - turns]
        return bool(recent) and max(recent) > self.blstats.hitpoints


    def _defer_soko_corpse(self):
        return False


    def _soko_top_solved(self):
        """Cached public check that all official top-board Sokoban holes are floor.

        NetHack 3.6.7 src/hack.c:224-240 removes the hole trap on a successful push.
        Never issues a terrain command from combat or strategy conditions.
        """
        level = self.current_level()
        if level.key() != (Level.SOKOBAN, 1):
            return False
        if getattr(self.global_logic, '_soko_breakthrough', None) == (Level.SOKOBAN, 1):
            return True
        board = getattr(self.global_logic, '_soko_official', {}).get(level.key())
        holes = board[3] if board else None
        return bool(holes and all(level.objects[square] in G.FLOOR for square in holes))


    def _fight_stall_turns(self):
        """jf_config.FIGHT_STALL_TURNS; in the Valley of the Dead (GEHENNOM_DIVE) VALLEY_FIGHT_STALL_TURNS when that
        is 0: its graveyards' sleeping undead, seen across their boundaries, held fight2 dancing between two
        squares for 1300-2500 turns in 3 of 15 valley-x10 scenario games (they starved)."""
        if jf_config.FIGHT_STALL_TURNS:
            return jf_config.FIGHT_STALL_TURNS
        return jf_config.VALLEY_FIGHT_STALL_TURNS if self.global_logic.dive.in_valley() else 0


    # monsters fight2 never melees and that don't come at us: once let go, they stay let go even when adjacent
    # (rescue's public/6 run: fight2 stepped away from an adjacent gas spore, the explorer walked back beside it,
    # and the stall breaker re-fired every ~30 turns, 54 times)
    _FIGHT_PASSIVE = frozenset(combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS) - {'gelatinous cube', 'Oracle'}


    def fight_monsters(self):
        """get_visible_monsters() without those a stalled fight let go of (jf_config.FIGHT_STALL_TURNS). They count
        again once adjacent (unless passive), after FIGHT_IGNORE_TURNS, or when something hurts us (only those
        within 3 when any is: a sleeping zoo further off stays let go)."""
        monsters = self.get_visible_monsters()
        # the Valley's graveyards: their sleepers are left alone unless they attack (dive.VALLEY_GRAVE_FILTER)
        monsters = self.global_logic.dive.valley_fight_filter(monsters)
        bl = self.blstats
        yield_until = getattr(self, '_soko_zoo_stall_yield_until', -1)
        if bl.time <= yield_until:
            adj_any = any(
                utils.adjacent((bl.y, bl.x), (m[1], m[2]))
                and m[3].mname not in self._FIGHT_PASSIVE
                for m in monsters
            )
            gaze_visible = any(m[3].mname == 'pyrolisk' for m in monsters)
            impaired = bool(getattr(bl, 'prop_mask', 0)) or self.character.prop.hallu or self.character.prop.blind
            if (not self._soko_top_solved() or impaired or adj_any or gaze_visible
                    or bl.hitpoints * 5 < bl.max_hitpoints * 4
                    or self._hurt_recently(2) or self.global_logic.dive.shot_recently()):
                self._soko_zoo_stall_yield_until = -1
            else:
                return []
        if self._fight_stall_turns() <= 0 or not self._fight_ignored:
            return monsters
        bl = self.blstats
        near = lambda m: max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 3
        hurt = self._hurt_recently(3)
        # Recent HP loss need not come from a monster (for example prayer
        # punishment). Passive contact defenses do not become active attacks:
        # monst.c:308-311; uhitm.c:2875-2909. Preserve their existing suppression,
        # not its expiry, while still reconsidering every active threat.
        # Hallucinated species cannot establish this safety distinction.
        def passive_identity(glyph):
            if not nh.glyph_is_monster(int(glyph)):
                return False
            return (not self.character.prop.hallu
                    and MON.permonst(glyph).mname in self._FIGHT_PASSIVE)
        if hurt and not any(near(m) for m in monsters):
            # hurt by something unseen or from afar: it may be one we let go
            self._fight_ignored = {k: ent for k, ent in self._fight_ignored.items()
                                   if passive_identity(k[1])}
        key = self.current_level().key()
        kept = []
        for m in monsters:
            _, y, x, mon, glyph = m
            ent = self._fight_ignored.get((key, glyph))
            if ent is not None and ent[2] >= bl.time and (ent[3] or max(abs(y - ent[0]), abs(x - ent[1])) <= 2) and \
                    (mon.mname in self._FIGHT_PASSIVE or not utils.adjacent((bl.y, bl.x), (y, x))) and \
                    not (hurt and near(m) and not passive_identity(glyph)):
                ent[0], ent[1] = int(y), int(x)   # a slow drifter (a floating eye) stays let go
                continue
            kept.append(m)
        return kept


    def _note_fight_stall(self, best_action, monsters):
        """FIGHT_STALL_TURNS: fight2's 'strike first' heatmap parks us two squares from a monster and waits for
        it to step in; one that never comes (asleep, immobile, trapped, out of throwing line with the missiles
        spent) kept fight2 -- which preempts the dive plan, exploration and eating -- dancing between two
        squares: public s9 (a sleeping nymph held the XL8 dive on Dlvl 4 for 3300 turns and three hunger
        prayers), jf26 s3 (4000 turns on Dlvl 3, died there), public s11 (a starving rescue stepped W/E beside
        zombies for ~1500 turns until it starved). In a 45-game profile, 67 fight2 stalls lasted 150+ turns.
        Two triggers (merged with rescue's FIGHT_STALL_BREAK):
        - the dance itself: FIGHT_STALL_MOVES consecutive moves among at most 3 squares (over >= n/2 turns);
        - FIGHT_STALL_TURNS turns with no contact (melee/kick/zap, or holding out on Elbereth), kill or damage
          while above half HP (legitimate fights resolve sooner: most 40-149-turn ones ended in a kill).
        Then the monsters fight2 faces are let go (FIGHT_IGNORE_TURNS, see fight_monsters)."""
        bl = self.blstats
        st = self._fight_stall
        key = self.current_level().key()
        if jf_config.PASSIVE_LET_GO:
            self._note_passive_blockers(key)
        # contact, or deliberately holding out on Elbereth / hurt: not a stall to break
        contact = best_action[0] in ('melee', 'kick', 'zap', 'wait', 'elbereth') or \
            bl.hitpoints < 0.5 * bl.max_hitpoints
        names = frozenset(m[3].mname for m in monsters if not utils.adjacent((bl.y, bl.x), (m[1], m[2])))
        ended = None if st is None else 'gap' if bl.time - st[2] > jf_config.FIGHT_STALL_GAP else 'contact' if contact else \
            'kill' if bl.experience_points != st[1] else 'hurt' if self._hurt_recently(3) else None
        if st is None or ended:
            if st is not None and st[2] - st[0] >= 20:
                # diagnostics (also with FIGHT_STALL_TURNS < 0: log only, no behaviour change)
                self.log(f'FIGHT stall of {st[2] - st[0]} turns ended ({ended}): {sorted(st[3])}')
            self._fight_stall = (bl.time, bl.experience_points, bl.time, names)
            self._fight_moves = []
            return
        self._fight_stall = (st[0], st[1], bl.time, st[3] | names)
        n = jf_config.FIGHT_STALL_MOVES
        if best_action[0] in ('move', 'go_to'):
            self._fight_moves = (self._fight_moves + [(bl.time, key, (bl.y, bl.x))])[-max(n, 1):]
        else:
            self._fight_moves = []   # a throw or a pickup: not (yet) a dance
        dance = bool(n) and len(self._fight_moves) >= n and len({m[1:] for m in self._fight_moves}) <= 3 and \
            bl.time - self._fight_moves[0][0] >= n // 2
        if self._fight_stall_turns() < 0:
            mark = (bl.time - st[0]) // 500
            if mark and mark != getattr(self, '_fight_stall_mark', None):
                self._fight_stall_mark = mark
                self.log(f'FIGHT stall ongoing {bl.time - st[0]} turns: {sorted(st[3] | names)}')
            if dance:
                self.log(f'FIGHT dance (log only): {n} moves among {len({m[1:] for m in self._fight_moves})} squares')
                self._fight_moves = []
            return
        # the tour's grind (spawn-limited: its turns cost little) only lets go of the long stalls: the dance trigger
        # there fired on molds and floating eyes within ~40 turns and just reshuffled games (6 of 15 public games)
        diving = self.global_logic.dive.diving
        from ..global_logic import Milestone
        travel_stall = diving or (self.global_logic.milestone == Milestone.FIND_SOKOBAN)
        solved_top = self._soko_top_solved()
        if solved_top:
            # NetHack 3.6.7 hack.c:2562-2580, monmove.c:209: stealthy heroes can see
            # sleeping/stationary zoo monsters through the open gate without waking them.
            # Do not apply the early-game 400-turn grind cap on a solved top board.
            short_moves = self._fight_moves[-10:]
            short_dance = (len(short_moves) >= 10 and len({m[1:] for m in short_moves}) <= 3
                           and bl.time - short_moves[0][0] >= 5)
            dance = dance or short_dance
            stall_limit = 40
        else:
            if not travel_stall:
                dance = False
            stall_limit = self._fight_stall_turns() if travel_stall else jf_config.FIGHT_STALL_TOUR_TURNS
        if not dance and bl.time - st[0] < stall_limit:
            return
        until = bl.time + jf_config.FIGHT_IGNORE_TURNS
        let_go = []
        for _, y, x, mon, glyph in monsters:
            if mon.mname in self._FIGHT_PASSIVE or not utils.adjacent((bl.y, bl.x), (y, x)):
                # let go twice on this level: anywhere on it from now on (a leprechaun that keeps its distance and
                # hops around re-engaged fight2 every 40 turns: 649 let-go events in 45 games)
                again = (key, glyph) in self._fight_ignored
                self._fight_ignored[(key, glyph)] = [int(y), int(x), until, again]
                let_go.append((mon.mname, int(y), int(x)))
        impaired = bool(getattr(bl, 'prop_mask', 0)) or self.character.prop.hallu or self.character.prop.blind
        if (solved_top and not impaired and bl.hitpoints * 5 >= bl.max_hitpoints * 4
                and not self._hurt_recently(3) and not self.global_logic.dive.shot_recently()
                and not any(utils.adjacent((bl.y, bl.x), (m[1], m[2])) for m in monsters)
                and not any(m[3].mname == 'pyrolisk' for m in monsters)):
            # Bounded handoff so the prize router can cross the open doorway without fight2
            # immediately reversing north on the next visible species in the 20+ monster zoo.
            self._soko_zoo_stall_yield_until = bl.time + 12
            self._soko_zoo_stall_last_t = bl.time
            self.log(f'SOKO_ZOO_STALL_HANDOFF yielding non-adjacent combat for 12 turns at T{bl.time}')
        self.log(f'FIGHT stalled ({"dance" if dance else f"{bl.time - st[0]} turns"}, no contact, kill or damage): '
                 f'letting go of {let_go}')
        self._fight_stall = None
        self._fight_moves = []


    def _note_passive_blockers(self, key):
        """PASSIVE_LET_GO (bug fix 2026-09-29): a passive monster fight2 won't melee (a floating eye) that stays in
        view near one spot for PASSIVE_LET_GO turns is let go on this level. rep1 s10042: a floating eye in the
        corridor to a sleeping throne room kept fight2 stepping N/S for 3900 turns -- the FIGHT_STALL breaker
        never fired, since the passers-by it killed meanwhile counted as contact."""
        bl = self.blstats
        seen = self.__dict__.setdefault('_passive_seen', {})
        # display.h:305-306 maps species to glyphs, not individual monsters.
        # Two separated eyes otherwise reset the same timer on every pass.
        # Match public positions one-to-one to bounded, local observation tracks;
        # these slots are not engine identities.  BotHack dungeon.clj:126-131
        # likewise keeps distinct monsters at distinct public positions.
        for k, ent in list(seen.items()):
            if len(k) == 4 and k[0] == 'passive' and k[1] == key and bl.time - ent[3] > 60:
                del seen[k]
        used_passive = set()
        # (also any monster that stays out of reach near one spot -- the throne room's sleepers behind that eye kept
        # the dance going: FIGHT_STALL_TOUR_TURNS in the tour, the dive's stall turns while diving)
        far_limit = self._fight_stall_turns() if self.global_logic.dive.diving else jf_config.FIGHT_STALL_TOUR_TURNS
        for _, y, x, mon, glyph in self.get_visible_monsters():
            passive = mon.mname in self._FIGHT_PASSIVE
            if not passive and (far_limit <= 0 or utils.adjacent((bl.y, bl.x), (y, x))):
                seen.pop((key, glyph, int(y) // 3, int(x) // 3), None)
                continue
            if passive:
                candidates = [k for k, ent in seen.items()
                              if len(k) == 4 and k[:3] == ('passive', key, glyph)
                              and k not in used_passive and bl.time - ent[3] <= 60
                              and max(abs(y - ent[1]), abs(x - ent[2])) <= 2]
                if candidates:
                    k = min(candidates, key=lambda k: (
                        max(abs(y - seen[k][1]), abs(x - seen[k][2])), k[3]))
                else:
                    slot = 0
                    while ('passive', key, glyph, slot) in seen:
                        slot += 1
                    k = ('passive', key, glyph, slot)
                used_passive.add(k)
            else:
                k = (key, glyph, int(y) // 3, int(x) // 3)
            ent = seen.get(k)
            if ent is None or bl.time - ent[3] > 60 or max(abs(y - ent[1]), abs(x - ent[2])) > 2:
                seen[k] = [bl.time, int(y), int(x), bl.time]
                continue
            ent[3] = bl.time
            if bl.time - ent[0] >= (jf_config.PASSIVE_LET_GO if passive else far_limit):
                k = (key, glyph)
                cur = self._fight_ignored.get(k)
                if cur is None or cur[2] < bl.time:
                    self._fight_ignored[k] = [int(y), int(x), bl.time + jf_config.FIGHT_IGNORE_TURNS, passive]
                    track_note = (f' public_track_slots={sum(
                        len(s) == 4 and s[:3] == ("passive", key, glyph) for s in seen)}' if passive else '')
                    self.log(f'FIGHT letting go of {"passive " if passive else "unreached "}{mon.mname} at {(int(y), int(x))} '
                             f'after {bl.time - ent[0]} turns in view{track_note}')


    def _passive_eye_corpse_ready(self):
        return False


    def _service_passive_eye_corpse(self):
        if not self._passive_eye_corpse_ready():
            return False
        before = self.step_count
        self.eat_corpses_from_ground(only_below_me=False, max_dist=jf_config.CLAIM_DIST,
                                     max_age=jf_config.CLAIM_MAX_AGE).run()
        acted = self.step_count > before
        if acted:
            self.log('FEYE corpse service: existing fresh-corpse routine ran before passive wait')
        return acted  # No action must not restart a zero-input fight loop.


    @utils.debug_log('fight2')
    @Strategy.wrap
    def fight2(self):
        yielded = False
        wait_counter = 0
        feye_empty_turns = 0
        while 1:
            monsters = self.fight_monsters()
            feye_melee = []   # JF_FEYE_UNSTICK
            # hallucinating, every monster looks hostile: in the Mines (peaceful to a dwarf; Minetown's Watch)
            # the bot attacked peacefuls and was arrested (~half of 13 angry-Watch games after a yellow light).
            # Only fight back when something is actually hurting us; otherwise wait it out.
            # (everywhere, not only the Mines: a hallucinating XL9 angered a peaceful on the Oracle's level,
            # then hit the Oracle and died to her passive magic missiles)
            if monsters and self.character.prop.hallu and \
                    (not self._hurt_recently() or
                     self.current_level().key() == self.global_logic.minetown_level):
                # in Minetown not even when hurt: a hallucinating XL10 hit a peaceful there, killed four
                # angry watchmen ('You murderer!' x4 = Luck -8, every later prayer failed) and starved;
                # dive_logic.leave_minetown_hallucinating takes the stairs out instead
                if (self.current_level().dungeon_number == Level.SOKOBAN and any(dis <= 1 for dis, *_ in monsters)):
                    monsters = [m for m in monsters if m[0] <= 1]
                else:
                    monsters = []
            allow_attack_all = self._last_turn - self._allow_attack_all_turn < 3
            # A nearby active slow attacker still owns combat; ranged-only does not mean harmless.
            # Preserve the legacy close-cube exception and existing melee scoring.
            only_ranged_slow_monsters = all([(monster[3].mname in combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS and not combat.monster_utils.consider_melee_only_ranged_if_hp_full(self,
                                                                                                                monster) and not (monster[3].mname == 'gelatinous cube' and monster[0] <= 3))
                                             for monster in monsters])

            dis = self.bfs()

            if not monsters or all(dis > 7 for dis, *_ in monsters) or \
                    (only_ranged_slow_monsters and not combat.fight_heur.ranged_planning_available(self)
                     and np.sum(dis != -1) > 1 and not allow_attack_all):
                if wait_counter:
                    self.search()
                    wait_counter -= 1
                    continue
                if not yielded:
                    yield False
                return

            if not yielded:
                yielded = True
                yield True
                self.character.parse_enhance_view()
                # UI commands can be preempted and the fight can end meanwhile.
                # Re-enter selection with fresh state after this command boundary.
                continue

            if self._service_passive_eye_corpse():
                continue  # Rebind threats and state after the ordinary meal/approach.

            move_priority_heatmap, actions = combat.fight_heur.get_priorities(self, monsters=monsters)
            actions.extend(combat.fight_heur.get_move_actions(self, dis, move_priority_heatmap))
            actions = self._filter_disoriented_fight_actions(actions)


            if self.character.prop.polymorph:
                actions = list(filter(lambda x: x[1][0] != 'ranged', actions))
            # (ours) JF_SOKO_SAVE_AMMO: in Sokoban a missile thrown in an ordinary fight often ends in a hole or
            # behind a boulder; keep them for monsters trapped behind boulders (bots had 0-1 missiles there).

            dive = self.global_logic.dive
            if self.global_logic.dive.diving and self.in_pit() and any(utils.adjacent((self.blstats.y, self.blstats.x), (m[1], m[2])) for m in monsters):
                # B001: climbing out of a pit takes several tries ('You are still in a pit'), each a turn the
                # attacker gets for free (jf16 s11: in our dig pit beside a Grey-elf and a werewolf, 90 -> 38 HP
                # while fight2 kept stepping). With an attacker next to us, fight from the pit.
                stay = [a for a in actions if a[1][0] not in ('move', 'go_to')]
                if stay:
                    if len(stay) < len(actions) and getattr(self, '_pit_fight_logged', None) != self.blstats.time // 50:
                        self._pit_fight_logged = self.blstats.time // 50
                        self.log('PIT fight: in a pit beside an attacker, no stepping out')
                    actions = stay

            # Absolute policy: no melee/kick, including stall-breaker overrides.
            feye_melee = [entry for entry in actions if entry[1][0] in ('melee', 'kick') and
                          self._is_floating_eye_at(self.blstats.y + entry[1][1],
                                                   self.blstats.x + entry[1][2])]
            actions = [entry for entry in actions if entry not in feye_melee]
            if feye_melee and getattr(self, '_eye_filter_logged_turn', None) != self.blstats.time:
                self._eye_filter_logged_turn = self.blstats.time
                self.log('FLOATING_EYE melee veto: combat candidates filtered')
            actions = [a for a in actions if not (
                a[1][0] in ('melee', 'kick') and self._spore_unsafe_at(self.blstats.y + a[1][1],
                                                                      self.blstats.x + a[1][2]))]
            if allow_attack_all:
                attack_actions = [a for a in actions if a[1][0] in ('melee', 'kick', 'ranged', 'zap')]
                if attack_actions:
                    actions = attack_actions

            if not actions and feye_melee and all(self._is_floating_eye_at(m[1], m[2]) for m in monsters):
                # (ours) JF_FEYE_UNSTICK: boxed in by floating eyes (FEYE_FIX filtered every melee) the search
                # below looped inside fight2 for ~4000 turns, so the eat preempt never ran: s10027 starved on
                # Dlvl 3 with a food ration in the pack between eyes at (6,44) and (6,46). Eat what we carry
                # when Hungry; otherwise preserve the absolute no-melee rule.
                bl = self.blstats
                food = [i for i in self.edible_carried_food()
                        if not self.inventory.tin_eating_blocked(i)]
                if food and bl.hunger_state >= Hunger.HUNGRY:
                    self.log(f'FEYE_UNSTICK eating {food[0].text!r} between floating eyes')
                    self.inventory.eat(food[0])
                    continue
            if not actions:
                if (feye_melee and monsters and all(self._is_floating_eye_at(m[1], m[2]) for m in monsters)):
                    key = self.current_level().key()
                    feye_empty_turns += 1
                    in_soko = key[0] == Level.SOKOBAN
                    soko_stuck = in_soko and feye_empty_turns >= 150
                    faint_stuck = feye_empty_turns >= 20 and self.blstats.hunger_state >= Hunger.FAINTING
                    dive = getattr(self.global_logic, 'dive', None)
                    under_fire = (
                        feye_empty_turns >= 2 and (self._hurt_recently(5)
                             or (dive is not None and (dive.shot_recently() or dive.pyrolisk_gaze_exposed())))
                    )
                    if soko_stuck or faint_stuck or under_fire:
                        use_long = (soko_stuck
                                    or (in_soko and faint_stuck))
                        dur = jf_config.FIGHT_IGNORE_TURNS if use_long else (30 if under_fire else 15)
                        for _, y, x, _mon, glyph in monsters:
                            self._fight_ignored[(key, glyph)] = [int(y), int(x), self.blstats.time + dur, True]
                        self.log(f'FEYE_VETO_UNSTICK yielding fight2 after {feye_empty_turns} empty-action turns '
                                 f'(hunger={self.blstats.hunger_state}, under_fire={under_fire}, ignore={dur}t)')
                        return
                else:
                    feye_empty_turns = 0
                # nothing possible (cornered, inventory unknown): let a turn pass instead of a panic loop
                # that freezes the game clock until the no-progress timeout (an s6 dive, T38441)
                self.search()
                continue
            feye_empty_turns = 0

            tlog = getattr(self, '_tactical_logger', None)
            if tlog is None and os.environ.get('JF_TACTICAL_LOG_DIR'):
                from ..combat.tactical_logger import TacticalEpisodeLogger, tactical_log_dir
                ldir = tactical_log_dir()
                if ldir:
                    tlog = self._tactical_logger = TacticalEpisodeLogger(ldir)
            tactical_snap = None
            tactical_cand_X = None
            if actions and (tlog is not None):
                from ..combat.tactical_features import capture_public_tactical_snapshot, extract_action_features
                enc_turns = (
                    tlog.turns_in_current_encounter(int(self.blstats.time), self.current_level().key())
                    if tlog is not None else 0
                )
                tactical_snap = capture_public_tactical_snapshot(
                    self, monsters=monsters, dis=dis, turns_in_encounter=enc_turns,
                )
                tactical_cand_X = extract_action_features(tactical_snap, [a[1] for a in actions])

            priority, best_action = max(actions, key=lambda x: x[0]) if actions else None
            if actions:
                from ..combat.monster_hp_tracker import MonsterHPTracker
                from ..combat.tactical_engine_v2 import augment_candidates_v2, choose_action_v2
                hp_tr = getattr(self, '_te2_hp_tracker', None)
                if hp_tr is None:
                    hp_tr = self._te2_hp_tracker = MonsterHPTracker()
                cand_actions = augment_candidates_v2(self, monsters, actions) if not allow_attack_all else actions
                te2_res = choose_action_v2(self, monsters, cand_actions, hp_tracker=hp_tr)
                if te2_res is not None:
                    best_idx, b_sc, h_sc, dbg = te2_res
                    old_act = best_action[0] if best_action is not None else None
                    priority, best_action = cand_actions[best_idx]
                    actions = cand_actions
                    if old_act != best_action[0] and getattr(self, '_te2_log_t', -1) != self.blstats.time:
                        self._te2_log_t = self.blstats.time
                        self.log(dbg)
            # Controlled safe tactical exploration during self-play data generation ONLY
            # (strictly post-veto safe actions, within heuristic margin <= 8.0, HP > 35%).
            exp_p_raw = os.environ.get('JF_TACTICAL_EXPLORE_P', '')
            if exp_p_raw and len(actions) >= 2 and self.blstats.hitpoints * 20 > self.blstats.max_hitpoints * 7:
                try:
                    exp_p = float(exp_p_raw)
                except ValueError:
                    exp_p = 0.0
                if exp_p > 0.0:
                    rng_exp = getattr(self, '_tactical_exp_rng', None)
                    if rng_exp is None:
                        rng_exp = self._tactical_exp_rng = np.random.default_rng(
                            (os.getpid() * 1000003 + int(self.blstats.time)) & 0xFFFFFFFF
                        )
                    if rng_exp.random() < exp_p:
                        ranked = sorted(actions, key=lambda x: x[0], reverse=True)
                        if ranked[0][0] - ranked[1][0] <= 8.0:
                            priority, best_action = ranked[1]
            if (best_action is not None and best_action[0] == 'move' and self.current_level().key() == (Level.SOKOBAN, 1) and ((best_action[2] > 0 and (int(self.blstats.y), int(self.blstats.x)) in ((15, 49), (16, 49)))
                        or (12 <= int(self.blstats.y) <= 18 and 43 <= int(self.blstats.x) <= 49)) and self.blstats.time - getattr(self, '_soko_zoo_stall_last_t', -999) <= 20 and self.blstats.hitpoints * 10 >= self.blstats.max_hitpoints * 7 and not self.losing_fight()):
                # movement_priority.py:164 sums -9 per adjacent monster, so 2-3 sleeping zoo
                # monsters behind the 4:1 doorway/room give +18..+32 to step out, beating
                # melee (+16) and causing 50-290x bounce loops until starvation.
                melees = [a for a in actions if a[1][0] == 'melee' and a[0] >= 10]
                if melees:
                    priority, best_action = max(melees, key=lambda a: (a[1][1] == 0 and a[1][2] == -1, a[0]))
                    self.log(f'SOKO_TOP_RESCUE doorway melee {best_action} instead of retreating '
                             f'at {(int(self.blstats.y), int(self.blstats.x))} '
                             f'hp={int(self.blstats.hitpoints)}/{int(self.blstats.max_hitpoints)}')
            if tlog is not None and tactical_snap is not None and best_action is not None:
                try:
                    chosen_vec = None
                    if not getattr(tlog, 'use_v2', False) and tactical_cand_X is not None and len(tactical_cand_X) == len(actions):
                        for idx, (_, act) in enumerate(actions):
                            if act is best_action or act == best_action:
                                chosen_vec = tactical_cand_X[idx]
                                break
                    tlog.record_combat_step(tactical_snap, chosen_action=best_action, chosen_vec=chosen_vec, agent=self)
                except Exception:  # noqa: BLE001
                    pass

            with self.env.debug_tiles(move_priority_heatmap, color='turbo', is_heatmap=True):
                actions_str = '|'.join([combat.utils.action_str(self, a) for a in sorted(actions, key=lambda x: x[0])])
                with self.env.debug_log(actions_str):
                    wait_counter = self._fight2_perform_action(best_action, wait_counter)
            if self._fight_stall_turns():
                self._note_fight_stall(best_action, monsters)


    _GAS_SPORE = None


    def _spore_unsafe_at(self, y, x):
        if type(self)._GAS_SPORE is None:
            type(self)._GAS_SPORE = MON.from_name('gas spore')
        return 0 <= y < self.glyphs.shape[0] and 0 <= x < self.glyphs.shape[1] and \
            self.glyphs[y, x] == type(self)._GAS_SPORE and combat.fight_heur.spore_blast_hits_friend(self, y, x)


    _FLOATING_EYE = None


    def _is_floating_eye_at(self, y, x):
        if type(self)._FLOATING_EYE is None:
            type(self)._FLOATING_EYE = MON.from_name('floating eye')
        return 0 <= y < self.glyphs.shape[0] and 0 <= x < self.glyphs.shape[1] and \
            self.glyphs[y, x] == type(self)._FLOATING_EYE


    @utils.debug_log('feye_blocker')
    @Strategy.wrap
    def feye_blocker(self):
        """Try ranged clearance of an eye blocker; never permit melee."""
        if self.character.prop.blind or self.character.prop.polymorph:
            yield False
        # (2026-10-09, early_deaths.md B) only in Sokoban (no other way through): elsewhere 4 early deaths came from
        # this melee -- frozen up to 127 turns, killed by a bat/kitten/hobbit; outside Sokoban go around or leave
        bl = self.blstats
        here = (*self.current_level().key(), bl.y, bl.x)
        st = getattr(self, '_feye_block_since', None)
        blk = getattr(self, '_attack_blocker', None)
        forced = blk is not None and tuple(blk[:2]) == tuple(self.current_level().key()) and bl.time - blk[4] < 100 and \
            utils.adjacent((bl.y, bl.x), (blk[2], blk[3]))
        if st is None or st[0] != here:
            self._feye_block_since = (here, bl.time)
            st = self._feye_block_since
        weak_pinned = False
        if bl.hunger_state >= Hunger.WEAK:
            wst = getattr(self, '_feye_weak_since', None)
            if (wst is None or wst[0][:2] != here[:2]
                    or max(abs(int(wst[0][2]) - int(bl.y)), abs(int(wst[0][3]) - int(bl.x))) > 2):
                self._feye_weak_since = (here, bl.time)
                wst = self._feye_weak_since
            weak_pinned = (bl.time - wst[1] >= 200)
        else:
            self._feye_weak_since = None
        if (bl.time - st[1] < 300 and not forced and not weak_pinned) or bl.hitpoints < bl.max_hitpoints / 2:
            yield False
        mons = self.get_visible_monsters()
        if forced:
            g = self.glyphs[blk[2], blk[3]]
            eye = MON.is_monster(g) and MON.permonst(g).mname == 'floating eye'
            # (bug fix 2026-09-30) an eye: blind/throw first, and the unsafe melee only with no mobile hostile within 7
            # (dev115 s? top level: forced melee of an eye at full HP, paralysed and killed)
            busy = any(m[3].mname not in self._FIGHT_PASSIVE and getattr(m[3], 'mmove', 12) > 3 and
                       not self.monster_tracker.peaceful_monster_mask[m[1], m[2]] and
                       max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 7 for m in mons)
            if eye and self._feye_can_safe_attack():
                yield True
                self.log(f'PASSIVE_BLOCKER floating eye at {(blk[2], blk[3])}: safe attack')
                if not self._feye_safe_attack(blk[2], blk[3]):
                    self.search()
                return
            if MON.is_monster(g) and MON.permonst(g).mname in self._FIGHT_PASSIVE and \
                    (not eye and bl.hitpoints >= 40):
                yield True
                self.log(f'PASSIVE_BLOCKER {MON.permonst(g).mname} at {(blk[2], blk[3])} blocked us 20 times: attacking it')
                with self.atom_operation():
                    self.step(A.Command.FIGHT)
                    self.direction(blk[2], blk[3])
                return
            self._attack_blocker = None
        # an eye in a dark corridor flickers in and out of view (disc7 s10093 never fired): remember where one was seen
        seen = self.__dict__.setdefault('_eye_seen', {})
        key = self.current_level().key()
        for m in mons:
            if m[3].mname == 'floating eye':
                seen[(key, int(m[1]), int(m[2]))] = bl.time
        eyes = [(None, y, x, None, None) for (k, y, x), t in seen.items()
                if k == key and bl.time - t <= 50 and utils.adjacent((bl.y, bl.x), (y, x))]
        # (only mobile hostiles within 3 count: disc6 s10093 never fired -- Sokoban's monsters behind boulders are 'near')
        # only hostiles that can reach us veto it: disc9 trace of s10093 -- a 1-wide dead-end corridor, the eye below us and a
        # queue of monsters (x v i d i) stuck behind it, all 'within 3' -- the bot waited there until it starved
        if not eyes or any(m[3].mname not in self._FIGHT_PASSIVE and utils.adjacent((bl.y, bl.x), (m[1], m[2]))
                           for m in mons):
            yield False
        # (bug fix 2026-09-30) not while resting/fainting next to it (that isn't 'pinned'), and only with HP to spare and
        # no mobile hostile within 7 that can walk up while we're frozen: dev103 s10317 (39/78 HP, bats + homunculus +
        # rock mole about) and s10284 (fainting, kitten + rock mole) were killed during the paralysis
        # Note: under FEYE_DEADEND_FIX_V1, feye_blocker NEVER melees (ranged throws/zaps only, 0 paralysis risk),
        # so mobile hostiles trapped behind the eye at d=2..7 must not veto safe ranged clearance (d<=1 already vetoed above).
        if (bl.hitpoints < 0.75 * bl.max_hitpoints or any(
                    m[3].mname not in self._FIGHT_PASSIVE and getattr(m[3], 'mmove', 12) > 3 and
                    not self.monster_tracker.peaceful_monster_mask[m[1], m[2]] and
                    max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 7 for m in mons)):
            yield False
        _, y, x, _, _ = eyes[0]
        # Admission must be read-only. A blocker with no executable ranged
        # action must not preempt navigation merely to SEARCH indefinitely.
        # The melee veto remains unconditional (uhitm.c:2876-2904).
        ranged_available = self.inventory.get_best_ranged_set()[1] is not None or (
            self._feye_junk() is not None)
        safe_ranged = ranged_available and combat.fight_heur.ranged_priority(
            self, y - bl.y, x - bl.x, mons) is not None
        # (2026-10-10) adjacent and pinned: throw any missile straight at it (no line to check past one square) --
        # hunt7 s10945 meleed with 5 darts in the pack (ranged_priority said no), was frozen, an Uruk-hai killed it
        _, ammo = self.inventory.get_best_ranged_set()
        if ammo is None:
            ammo = next((i for i in self.inventory.items if not i.equipped and i.is_unambiguous() and
                         i.object.name in ('dart', 'dagger', 'orcish dagger', 'elven dagger', 'knife', 'shuriken',
                                           'flint stone', 'rock')), None)
        if ammo is None:
            # any junk: a thrown non-weapon still does 1-2 (dmgval), a floating eye has ~9 HP (hunt7 s10941: meleed it,
            # frozen 30+ turns, a hobbit beat it to death from 77 HP)
            from .. import item_values
            junk = [i for i in self.inventory.items if not i.equipped and
                    i.category in (nh.TOOL_CLASS, nh.WEAPON_CLASS, nh.ARMOR_CLASS) and
                    not i.is_possible_container() and not i.is_container() and item_values.value(i) < 6 and
                    i.shop_status != Item.UNPAID and i.unit_weight(with_content=False) <= 400 and
                    i.status != Item.CURSED and
                    not (i.objs and i.objs[0].name in ('mirror', 'crystal ball', 'expensive camera', 'magic lamp',
                                                       'magic marker'))]   # hunt8 s10946: one dagger thrown, nothing else allowed
            # (2026-10-10) never anything that breaks: a thrown mirror shatters, Luck -2 (dothrow.c breakobj) -- disc137
            # threw looking glasses 7 times in 6 games, then hunger prayers failed at 1000-1700-turn gaps
            ammo = min(junk, key=lambda i: (item_values.value(i), i.unit_weight(with_content=False)), default=None)
        if (ammo is None and bl.hunger_state >= Hunger.WEAK and ((bl.time - st[1] >= 300 or weak_pinned))):
            # Starvation emergency pinned next to a 9-HP floating eye: throw any non-fragile
            # unequipped item (picked right back up 1 tile away once the eye dies) instead of starving.
            from .. import item_values
            _ban = ('mirror', 'crystal ball', 'expensive camera', 'magic lamp', 'magic marker',
                    'luckstone', 'loadstone', 'touchstone', 'egg')
            desp = [
                i for i in self.inventory.items
                if not i.equipped
                and i.category in (nh.TOOL_CLASS, nh.WEAPON_CLASS, nh.ARMOR_CLASS, nh.GEM_CLASS,
                                   nh.SCROLL_CLASS, nh.RING_CLASS, nh.AMULET_CLASS, nh.FOOD_CLASS,
                                   nh.SPBOOK_CLASS)
                and not i.is_possible_container() and not i.is_container()
                and i.shop_status != Item.UNPAID
                and i.unit_weight(with_content=False) <= 400
                and i.status != Item.CURSED
                and not (i.objs and any(o.name in _ban for o in i.objs))
            ]
            ammo = min(desp, key=lambda i: (item_values.value(i), i.unit_weight(with_content=False)), default=None)
        # a miss flies on past the eye: not with a pet or a peaceful within 8 behind it
        dy_, dx_ = y - self.blstats.y, x - self.blstats.x
        behind_friend = False
        by_, bx_ = y, x
        for _ in range(8):
            by_, bx_ = by_ + dy_, bx_ + dx_
            if not (0 <= by_ < self.glyphs.shape[0] and 0 <= bx_ < self.glyphs.shape[1]) or \
                    not self.current_level().walkable[by_, bx_]:
                break
            if self.glyphs[by_, bx_] in G.PETS or self.monster_tracker.peaceful_monster_mask[by_, bx_]:
                behind_friend = True
                break
        fallback_ready = ammo is not None and not behind_friend and \
                not self.monster_tracker.peaceful_monster_mask[y, x] and self.glyphs[y, x] not in G.PETS
        wand_fallback = None
        if (not safe_ranged and not fallback_ready and not behind_friend and not self.monster_tracker.peaceful_monster_mask[y, x] and self.glyphs[y, x] not in G.PETS):
            ok_wands = ('striking', 'magic missile', 'cold', 'fire', 'lightning', 'teleportation')
            for wi in self.inventory.items:
                if not wi.is_wand() or not wi.objs or self.inventory.is_known_empty(wi) or wi.comment == 'EMPT':
                    continue
                if not all(o.name in ok_wands for o in wi.objs):
                    continue
                if wi.uses and ':' in wi.uses and wi.uses.split(':')[1].isdigit() and int(wi.uses.split(':')[1]) <= 0:
                    continue
                if callable(getattr(wi, 'has_known_empty_charges', None)) and wi.has_known_empty_charges():
                    continue
                wand_fallback = wi
                break
        if not safe_ranged and not fallback_ready and wand_fallback is None:
            yield False
        yield True
        self._feye_block_since = (here, bl.time - 290)
        self.log(f'FEYE_BLOCKER pinned {bl.time - st[1]} turns next to the floating eye at {(y, x)}: ranged attack')
        if safe_ranged and self._feye_safe_attack(y, x):
            return
        if fallback_ready:
            self.log(f'FEYE_BLOCKER throwing {ammo.text!r} at the floating eye instead of hitting it')
            if self.fire(ammo, self.calc_direction(self.blstats.y, self.blstats.x, y, x)):
                return
        if wand_fallback is not None:
            self.log(f'FEYE_BLOCKER zapping {wand_fallback.text!r} at the floating eye instead of stalling')
            if self.zap(wand_fallback, self.calc_direction(self.blstats.y, self.blstats.x, y, x)):
                return
        self.log('FLOATING_EYE melee veto: blocker has no safe ranged attack')
        self.search()


    def _boulder_exit_obstruction(self, component, *, _dis=None, _exits=None):
        """Use the existing public route guards, relaxing boulders only."""
        level = self.current_level()
        if level.dungeon_number == Level.SOKOBAN:
            return None
        exits = _exits if _exits is not None else (set(level.get_stairs(all=True)) - set(component))
        if not exits or not utils.any_in(self.glyphs, G.BOULDER):
            return None
        boulders = utils.isin(self.glyphs, G.BOULDER)
        try:
            self.bfs(_allow_boulders=True)
            walkable = self._bfs_walkable.copy()
        finally:
            # The hypothetical query must not leave routing masks paired with
            # the normal cached distance map. Normal bfs restores that cache.
            self.bfs()
        # Never plan destructive recovery through shop merchandise.
        walkable[boulders & (level.shop | level.shop_interior)] = False
        if (utils._FG is not None and _dis is not None and _dis.flags.c_contiguous
                and walkable.flags.c_contiguous and boulders.flags.c_contiguous):
            return utils._FG.exit_obstruction(_dis, exits, walkable, boulders)
        from ..boulder_recovery import exit_obstruction
        return exit_obstruction(component, exits, walkable, boulders)


    @utils.debug_log('unbox_boulders')
    @Strategy.wrap
    def unbox_boulders(self):
        """UNBOX (bug fix 2026-09-29): boulders on every walkable neighbour leave the BFS one square (it never
        pushes), and the bot searched in place: rep 216 had 5 games stuck 3500-38000 turns (STALL reachable=1,
        neighbours all boulders; Sokoban 4:1/4:4 and Dlvl 10/17). After 100 turns boxed in, push each boulder
        in turn (hack.c moverock; in Sokoban only orthogonally), else break one with a pick-axe (dig.c)."""
        level = self.current_level()
        dis = self.bfs()
        soko = level.dungeon_number == Level.SOKOBAN
        n_reach = utils._FG.count_reachable(dis) if (utils._FG is not None and dis.flags.c_contiguous) else int((dis != -1).sum())
        if soko:
            if n_reach > 1:
                self._unbox_since = None
                yield False
            component = tuple(zip(*((dis != -1).nonzero())))
            exit_plan = None
        else:
            # Fast-path: when >2 tiles are reachable and either no boulder is visible or all
            # known stairs are already reachable, exit_plan is guaranteed None!
            unreach_exits = None
            if utils.any_in(self.glyphs, G.BOULDER):
                unreach_exits = [p for p in level.get_stairs(all=True) if dis[p[0], p[1]] == -1]
            if n_reach > 2 and not unreach_exits:
                self._unbox_since = None
                yield False
            if unreach_exits:
                exit_plan = self._boulder_exit_obstruction(None, _dis=dis, _exits=unreach_exits)
            else:
                exit_plan = None
            if n_reach > 2 and exit_plan is None:
                self._unbox_since = None
                yield False
            component = tuple(zip(*((dis != -1).nonzero())))
        # Recorded two-square pocket alternated search targets across an own pit.
        # Bind the wait to the component, not the current square. Keep the
        # existing Sokoban solver/recovery boundary unchanged.
        here = (*level.key(), component)
        since = getattr(self, '_unbox_since', None)
        if since is None or since[0] != here:
            self._unbox_since = (here, self.blstats.time)
            self._unbox_evals = 0
            if not getattr(self, '_unbox_now', False):
                yield False
            since = self._unbox_since
        # (fix 2026-09-29) also after 20 checks with no turn passing, or right after a scroll of earth: boxed in, the
        # exploration spun without acting (no turns -> the 100-turn wait never ended; id1 s10151 hung until abandoned)
        self._unbox_evals = getattr(self, '_unbox_evals', 0) + 1
        if self.blstats.time - since[1] < 100 and self._unbox_evals < 20 and not getattr(self, '_unbox_now', False):
            yield False
        self._unbox_now = False
        y0, x0 = self.blstats.y, self.blstats.x
        stance = (y0, x0)
        if exit_plan is not None:
            stance = exit_plan['stance']
            boulders = [exit_plan['boulder']]
        elif len(component) == 2:
            # Prefer an observed free destination outside the pocket. Native
            # moverock still owns legality (hack.c:105-156); a monster or a
            # changed square can refuse the push. Never infer unseen terrain.
            exits = []
            for sy, sx in component:
                for by, bx in self.neighbors(sy, sx, shuffle=False):
                    dy, dx = 2 * by - sy, 2 * bx - sx
                    if (self.glyphs[by, bx] in G.BOULDER
                            and 0 <= dy < level.objects.shape[0]
                            and 0 <= dx < level.objects.shape[1]
                            and level.walkable[dy, dx]
                            and self.glyphs[dy, dx] not in G.BOULDER
                            and (dy, dx) not in component):
                        exits.append((int(self.bfs()[sy, sx]), (sy, sx), (by, bx)))
            if not exits:
                yield False
            _, stance, boundary = min(exits)
            boulders = [boundary]
        else:
            boulders = [(y, x) for y, x in self.neighbors(y0, x0, shuffle=False)
                        if self.glyphs[y, x] in G.BOULDER and (not soko or y == y0 or x == x0)]
        if not boulders:
            yield False
        yield True
        _unbox_was_stuck = getattr(self, '_unbox_evals', 0) >= 20
        self._unbox_since = (here, self.blstats.time)   # one round per 100 turns
        if stance != (y0, x0):
            self.go_to(*stance)
            if (self.blstats.y, self.blstats.x) != stance or self.current_level() is not level:
                return
            y0, x0 = stance
        if any(self.glyphs[y, x] not in G.BOULDER for y, x in boulders):
            return
        if exit_plan is not None:
            self.log(f'UNBOX restoring known exit {exit_plan["exit"]}: '
                     f'{exit_plan["obstruction_count"]} public boulder obstruction(s)')
        if soko:
            # (bug fix 2026-09-29) boxed in on a Sokoban level is just a board position: the whole-board solver plans
            # from here. dev27rec s10283: UNBOX pushed one boulder blind and broke another (Luck -1), the level was
            # never touched again and the game sat 10000 turns on it until a leocrotta killed it.
            try:
                r = self.global_logic._soko_endgame_push()
            except (AgentPanic, AssertionError):
                r = None
            if r is not None:
                self.log(f'UNBOX boxed in on a Sokoban level at {(y0, x0)}: following the solver plan instead')
                return
        self.log(f'UNBOX boxed in by {len(boulders)} boulder(s) at {(y0, x0)}: pushing')
        for y, x in boulders:
            try:
                self.direction(y, x)
            except (AgentPanic, AssertionError):
                pass
            if (self.blstats.y, self.blstats.x) != (y0, x0):
                self.log(f'UNBOX pushed the boulder at {(y, x)}')
                return
        if soko and len(boulders) > 1:
            # (2026-09-30) break a boulder whose loss leaves the board solvable, if there is one (dev33 s10315: blind
            # breaks left 1 boulder for 2 holes); if none, the level is lost either way and getting out comes first
            ok = [b for b in boulders if self.global_logic._soko_solvable_without(b)]
            boulders = ok + [b for b in boulders if b not in ok]
            self.log(f'UNBOX Sokoban: {len(ok)} of {len(boulders)} boulders can go without losing the level')
        _unbox_ext = bool((soko))
        _unbox_pool = list(flatten_items(self.inventory.items)) if _unbox_ext else self.inventory.items
        pick = next((i for i in _unbox_pool if i.is_unambiguous() and i.status != Item.CURSED and
                     i.object.name == 'pick-axe'), None)
        if pick is None:
            pick = next((i for i in _unbox_pool if i.is_unambiguous() and i.status != Item.CURSED and
                         i.object.name == 'dwarvish mattock'), None)
        _shield_unbox = self.inventory.items.off_hand
        _mattock_ok = (
            pick is not None and pick.object.name == 'dwarvish mattock'
            and (_shield_unbox is None or (_unbox_ext and _shield_unbox.status != Item.CURSED))
        )
        if pick is None or self.hands_welded() or (pick.object.name == 'dwarvish mattock' and not _mattock_ok):
            # (bug fix 2026-09-29) zap.c bhito(): a wand of striking at a boulder -- 'The boulder falls apart.'
            # (disc5 s76680: boxed in by 2 Sokoban boulders for ~28000 turns with no pick, then starved)
            _ok_wands = ('striking', 'digging') if _unbox_ext else ('striking',)
            wand = next((i for i in _unbox_pool if i.category == nh.WAND_CLASS and i.is_unambiguous() and
                         i.object.name in _ok_wands and not self.inventory.is_known_empty(i) and
                         i.comment != 'EMPT'), None)
            if wand is not None:
                if _unbox_ext and not any(x is wand for x in self.inventory.items):
                    try:
                        wand = self.inventory.move_to_inventory(wand)
                        self.inventory.items.update(force=True)
                    except (AgentPanic, AssertionError):
                        wand = None
            if wand is not None:
                y, x = boulders[0]
                self.log(f'UNBOX zapping {wand.text!r} at the boulder at {(y, x)}')
                try:
                    self.zap(wand, self.calc_direction(y0, x0, y, x))
                except (AgentPanic, AssertionError) as e:
                    self.log(f'UNBOX zap failed: {e}')
                return
            # (2026-10-10) pray.c stuck_in_wall(): all 8 neighbours rock/wall or unpushable boulders is a major trouble
            # (TROUBLE_STUCK_IN_WALL) -- the god teleports us out, even on a no-teleport level. disc133 s10xxx sat 30000
            # turns boxed in on Sokoban's top level with no pick or wand of striking.
            lvl_ = self.current_level()
            walled = all(not (0 <= yy < lvl_.objects.shape[0] and 0 <= xx < lvl_.objects.shape[1]) or
                         self.glyphs[yy, xx] in G.BOULDER or
                         (not lvl_.walkable[yy, xx] and lvl_.objects[yy, xx] not in G.DOORS)
                         for yy in range(y0 - 1, y0 + 2) for xx in range(x0 - 1, x0 + 2) if (yy, xx) != (y0, x0))
            if walled and self.is_safe_to_pray(500):
                self._pray_reason = 'stuck in wall (boxed in)'
                self.log('UNBOX walled in on all 8 sides with no way to break out: praying (TROUBLE_STUCK_IN_WALL)')
                self.pray()
                return
            self.log('UNBOX no boulder moved and no usable pick')
            if self.current_level().dungeon_number == Level.SOKOBAN:
                self.search(1)
            return
        if _unbox_ext and not any(x is pick for x in self.inventory.items):
            try:
                pick = self.inventory.move_to_inventory(pick)
                self.inventory.items.update(force=True)
            except (AgentPanic, AssertionError) as e:
                self.log(f'UNBOX extract pick failed: {e}')
                return
        _took_off_sh = False
        if (_unbox_ext and pick.object.name == 'dwarvish mattock'
                and _shield_unbox is not None and _shield_unbox.is_armor() and _shield_unbox.equipped):
            try:
                self.inventory.takeoff(_shield_unbox)
                self.inventory.items.update(force=True)
                _took_off_sh = True
                pick = next((i for i in self.inventory.items if i.is_unambiguous()
                             and i.object.name == 'dwarvish mattock'), None)
                if pick is None:
                    return
            except (AgentPanic, AssertionError) as e:
                self.log(f'UNBOX shield takeoff failed: {e}')
                return
        y, x = boulders[0]
        d = self.calc_direction(y0, x0, y, x)
        self.log(f'UNBOX breaking the boulder at {(y, x)} with the {pick.object.name}')
        try:
            with self.atom_operation():
                self.step(A.Command.APPLY)
                self.type_text(self.inventory.items.get_letter(pick))
                for _ in range(4):
                    m = self.single_message or ''
                    if 'In what direction do you want to dig' in m:
                        self.direction(d)
                        break
                    if 'You are now wielding' in m or '--More--' in m or self._observation['misc'][2]:
                        self.type_text(' ')
                    else:
                        break
        except (AgentPanic, AssertionError) as e:
            self.log(f'UNBOX dig failed: {e}')
        self.inventory.items.update(force=True)
        try:
            self.wield_best_melee_weapon()
            if _took_off_sh:
                sh = next((i for i in self.inventory.items if i.is_armor() and not i.equipped
                           and i.is_unambiguous() and getattr(i.object, 'sub', None) == O.ARM_SHIELD), None)
                if sh is not None:
                    self.inventory.wear(sh)
        except (AgentPanic, AssertionError):
            pass


    @utils.debug_log('soko_exit_break')
    @Strategy.wrap
    def soko_exit_break(self, stair_target=None):
        """(2026-10-10) SOKO_EXIT_BREAK: leaving a dropped Sokoban level, the way back to its '>' is sealed by boulders
        (hunt4 s10923: 'return to main dungeon' stuck 30000 turns on Sokoban level 1 with a pick-axe and a wand of
        striking in the pack; UNBOX only acts when boxed into one square). After 300 turns with the stairs unreachable,
        plan a path through boulders, walk to the first one and break it (dig.c / zap.c fracture_rock, Luck -1)."""
        # Reuse this bounded executor for a directly blocked ordinary staircase.
        # Never use that shortcut on Sokoban: its solver/recovery owns the boulders.
        label = 'DIVE stair' if stair_target is not None else 'SOKO exit'
        level = self.current_level()
        targeted = stair_target is not None
        if self.character.prop.polymorph or self.hands_welded():
            yield False
        if targeted:
            if level.dungeon_number == Level.SOKOBAN or not utils.adjacent(
                    (self.blstats.y, self.blstats.x), stair_target) or self.glyphs[stair_target] not in G.BOULDER:
                yield False
            stairs = np.zeros(level.objects.shape, dtype=bool)
            stairs[stair_target] = True
        else:
            if level.dungeon_number != Level.SOKOBAN or not self.global_logic.dive.diving:
                yield False
            stairs = utils.isin(level.objects, G.STAIR_DOWN)
            if not stairs.any():
                yield False
            dis = self.bfs()
            if (dis[stairs] != -1).any():
                self._soko_exit_since = None
                yield False
            since = getattr(self, '_soko_exit_since', None)
            if since is None or since[0] != level.key():
                self._soko_exit_since = (level.key(), self.blstats.time)
                yield False
            if self.blstats.time - since[1] < 300:
                yield False
        pick = next((i for i in self.inventory.items if i.is_unambiguous() and i.status != Item.CURSED and
                     i.object.name == 'pick-axe'), None)
        if pick is None:
            shield = self.inventory.items.off_hand
            if shield is None or shield.status != Item.CURSED:
                pick = next((i for i in self.inventory.items if i.is_unambiguous() and i.status != Item.CURSED and
                             i.object.name == 'dwarvish mattock'), None)
        wand = next((i for i in self.inventory.items if i.category == nh.WAND_CLASS and i.is_unambiguous() and
                     i.object.name == 'striking' and not self.inventory.is_known_empty(i) and
                     i.comment != 'EMPT'), None)
        if pick is None and wand is None:
            yield False
        boulders = utils.isin(self.glyphs, G.BOULDER)
        w = self._bfs_walkable | boulders
        wd = self._bfs_walkable_diagonally & ~boulders
        y0, x0 = self.blstats.y, self.blstats.x
        dis2 = utils.bfs(y0, x0, walkable=w, walkable_diagonally=wd, can_squeeze=False)
        sy, sx = np.nonzero(stairs & (dis2 != -1))
        if len(sy) == 0:
            yield False
        i = int(np.argmin(dis2[sy, sx]))
        ty, tx = int(sy[i]), int(sx[i])
        # walk the path back from the stairs; the boulder nearest to us on it is the one to break
        path = [(ty, tx)]
        cy, cx = ty, tx
        while dis2[cy, cx] > 0:
            nxt = next(((ny, nx) for ny, nx in self.neighbors(cy, cx, shuffle=False)
                        if dis2[ny, nx] == dis2[cy, cx] - 1 and (ny == cy or nx == cx or not boulders[ny, nx])), None)
            if nxt is None:
                yield False
            path.append(nxt)
            cy, cx = nxt
        path = path[::-1]
        first = next((k for k, (py, px) in enumerate(path) if boulders[py, px]), None)
        if first is None or first == 0:
            yield False
        yield True
        stand, (by, bx) = path[first - 1], path[first]
        if stand != (y0, x0):
            self.log(f'{label}: walking to {stand} to break the boulder at {(by, bx)} on the way to {(ty, tx)}')
            self.go_to(*stand)
            return
        d = self.calc_direction(y0, x0, by, bx)
        if not targeted:
            self._soko_exit_since = (level.key(), self.blstats.time - 250)   # retry after 50 turns
        if pick is not None:
            from ..meal_equipment import identity
            primary = self.inventory.items.main_hand
            expected_primary = identity(primary) if primary is not None else None
            took_off_shield = False
            shield = self.inventory.items.off_hand
            if (pick.object.name == 'dwarvish mattock' and shield is not None and shield.is_armor() and shield.equipped):
                try:
                    self.inventory.takeoff(shield)
                    self.inventory.items.update(force=True)
                    took_off_shield = True
                    pick = next((i for i in self.inventory.items if i.is_unambiguous()
                                 and i.object.name == 'dwarvish mattock'), None)
                    if pick is None:
                        return
                except (AgentPanic, AssertionError) as e:
                    self.log(f'{label}: shield takeoff failed for mattock: {e}')
                    return
            self.log(f'{label}: breaking the boulder at {(by, bx)} with {pick.text!r}')
            try:
                with self.atom_operation():
                    self.step(A.Command.APPLY)
                    self.type_text(self.inventory.items.get_letter(pick))
                    for _ in range(4):
                        m = self.single_message or ''
                        if 'In what direction do you want to dig' in m:
                            self.direction(d)
                            break
                        if 'You are now wielding' in m or '--More--' in m or self._observation['misc'][2]:
                            self.type_text(' ')
                        else:
                            break
            except (AgentPanic, AssertionError) as e:
                self.log(f'{label}: dig failed: {e}')
            self.inventory.items.update(force=True)
            try:
                if expected_primary is not None:
                    matches = [i for i in self.inventory.items if identity(i) == expected_primary]
                    if len(matches) == 1:
                        self.inventory.wield(matches[0])
                        self.inventory.items.update(force=True)
                        current = self.inventory.items.main_hand
                        restored = current is not None and identity(current) == expected_primary
                        self.log(f'{label}: primary restoration verified={restored}')
                    else:
                        self.log(f'{label}: primary restoration unresolved: identity matches={len(matches)}')
                else:
                    self.wield_best_melee_weapon()
                if took_off_shield:
                    sh = next((i for i in self.inventory.items if i.is_armor() and not i.equipped
                               and i.is_unambiguous() and getattr(i.object, 'sub', None) == O.ARM_SHIELD), None)
                    if sh is not None:
                        self.inventory.wear(sh)
            except (AgentPanic, AssertionError) as error:
                self.log(f'{label}: primary restoration interrupted: {error}')
        else:
            self.log(f'{label}: zapping {wand.text!r} at the boulder at {(by, bx)}')
            try:
                self.zap(wand, d)
            except (AgentPanic, AssertionError) as e:
                self.log(f'{label}: zap failed: {e}')


    def _soko_break_boulder_toward_stairs(self, level, targets):
        """SOKO_DROP_ELIM_V8: During SOKO_41_HOLE_RESCUE_V1 fetch_44/return_41, break a single boulder
        blocking the shortest path to Sokoban stairs instead of aborting rescue with a pick-axe in hand."""
        if (not targets or level.dungeon_number != Level.SOKOBAN
                or self.character.prop.polymorph or self.hands_welded()
                or self.blstats.hunger_state >= Hunger.FAINTING):
            return False
        self.inventory.items.update(force=True)
        pool = list(flatten_items(self.inventory.items))
        pick = next((i for i in pool if i.is_unambiguous() and i.status != Item.CURSED
                     and i.object.name == 'pick-axe'), None)
        shield = self.inventory.items.off_hand
        if pick is None and (shield is None or shield.status != Item.CURSED):
            pick = next((i for i in pool if i.is_unambiguous() and i.status != Item.CURSED
                         and i.object.name == 'dwarvish mattock'), None)
        wand = None
        if pick is None:
            wand = next((i for i in pool if i.category == nh.WAND_CLASS and i.is_unambiguous()
                         and i.object.name in ('striking', 'digging')
                         and not self.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
        if pick is None and wand is None:
            return False
        gl_b = getattr(self, 'global_logic', None)
        soko_b = gl_b.soko_boulders() if (gl_b is not None and callable(getattr(gl_b, 'soko_boulders', None))) else np.zeros_like(level.walkable, dtype=bool)
        boulders = (
            utils.isin(self.glyphs, G.BOULDER) | utils.isin(level.objects, G.BOULDER) | soko_b
        )
        if getattr(self, '_bfs_walkable', None) is None:
            self.bfs()
        w = self._bfs_walkable | boulders
        wd = self._bfs_walkable_diagonally & ~boulders
        y0, x0 = int(self.blstats.y), int(self.blstats.x)
        dis2 = utils.bfs(y0, x0, walkable=w, walkable_diagonally=wd, can_squeeze=False)
        reach2 = [q for q in targets if dis2[q] != -1]
        if not reach2:
            # Fallback when closed doors, monsters, or stale forbidden_until also lie on the stair route.
            non_wall = ~utils.isin(level.objects, G.WALL | G.BARS | G.TRAPS)
            w_rel = (level.walkable | boulders | utils.isin(level.objects, G.DOOR_CLOSED | G.STAIR_UP | G.STAIR_DOWN)) & non_wall
            wd_rel = w_rel & ~boulders & ~utils.isin(level.objects, G.DOORS)
            dis2 = utils.bfs(y0, x0, walkable=w_rel, walkable_diagonally=wd_rel, can_squeeze=False)
            reach2 = [q for q in targets if dis2[q] != -1]
        if not reach2:
            return False
        ty, tx = min(reach2, key=lambda q: int(dis2[q]))
        path = [(ty, tx)]
        cy, cx = ty, tx
        while dis2[cy, cx] > 0:
            nxt = next(((ny, nx) for ny, nx in self.neighbors(cy, cx, shuffle=False)
                        if dis2[ny, nx] == dis2[cy, cx] - 1 and (ny == cy or nx == cx or not boulders[ny, nx])), None)
            if nxt is None:
                return False
            path.append(nxt)
            cy, cx = nxt
        path = path[::-1]
        first = next((k for k, (py, px) in enumerate(path) if boulders[py, px]), None)
        if first is None or first == 0:
            return False
        stand, (by, bx) = path[first - 1], path[first]
        if stand != (y0, x0):
            if int(self.bfs()[stand]) < 0:
                return False
            self.log(f'SOKO_DROP_ELIM_V8 stair-path: walking to {stand} to break boulder at {(by, bx)} toward {(ty, tx)}')
            try:
                self.go_to(*stand)
            except (AgentPanic, AssertionError):
                return False
            return True
        d = self.calc_direction(y0, x0, by, bx)
        if pick is not None:
            if not any(x is pick for x in self.inventory.items):
                try:
                    pick = self.inventory.move_to_inventory(pick)
                    self.inventory.items.update(force=True)
                except (AgentPanic, AssertionError):
                    return False
            from ..meal_equipment import identity
            primary = self.inventory.items.main_hand
            expected_primary = identity(primary) if primary is not None else None
            took_off_shield = False
            shield = self.inventory.items.off_hand
            if pick.object.name == 'dwarvish mattock' and shield is not None and shield.is_armor() and shield.equipped:
                try:
                    self.inventory.takeoff(shield)
                    self.inventory.items.update(force=True)
                    took_off_shield = True
                    pick = next((i for i in self.inventory.items if i.is_unambiguous()
                                 and i.object.name == 'dwarvish mattock'), None)
                    if pick is None:
                        return False
                except (AgentPanic, AssertionError):
                    return False
            self.log(f'SOKO_DROP_ELIM_V8 stair-path: breaking boulder at {(by, bx)} with {pick.text!r}')
            try:
                with self.atom_operation():
                    self.step(A.Command.APPLY)
                    self.type_text(self.inventory.items.get_letter(pick))
                    for _ in range(4):
                        m = self.single_message or ''
                        if 'In what direction do you want to dig' in m:
                            self.direction(d)
                            break
                        if 'You are now wielding' in m or '--More--' in m or self._observation['misc'][2]:
                            self.type_text(' ')
                        else:
                            break
            except (AgentPanic, AssertionError) as e:
                self.log(f'SOKO_DROP_ELIM_V8 stair-path dig failed: {e}')
            self.inventory.items.update(force=True)
            try:
                if expected_primary is not None:
                    matches = [i for i in self.inventory.items if identity(i) == expected_primary]
                    if len(matches) == 1:
                        self.inventory.wield(matches[0])
                        self.inventory.items.update(force=True)
                else:
                    self.wield_best_melee_weapon()
                if took_off_shield:
                    sh = next((i for i in self.inventory.items if i.is_armor() and not i.equipped
                               and i.is_unambiguous() and getattr(i.object, 'sub', None) == O.ARM_SHIELD), None)
                    if sh is not None:
                        self.inventory.wear(sh)
            except (AgentPanic, AssertionError):
                pass
            return True
        if not any(x is wand for x in self.inventory.items):
            try:
                wand = self.inventory.move_to_inventory(wand)
                self.inventory.items.update(force=True)
            except (AgentPanic, AssertionError):
                return False
        self.log(f'SOKO_DROP_ELIM_V8 stair-path: zapping {wand.text!r} at boulder {(by, bx)}')
        try:
            self.zap(wand, d)
        except (AgentPanic, AssertionError):
            return False
        return True


    def _soko_clear_monster_toward_stairs(self, level, targets):
        """SOKO_DROP_ELIM_V8: During SOKO_41_HOLE_RESCUE_V1 fetch_44/return_41, clear a monster
        blocking the shortest corridor path to Sokoban stairs instead of aborting rescue."""
        if (not targets or level.dungeon_number != Level.SOKOBAN
                or self.character.prop.polymorph or self.blstats.hitpoints * 2 < self.blstats.max_hitpoints):
            return False
        mons = self.monster_tracker.monster_mask & ~self.monster_tracker.peaceful_monster_mask
        if not mons.any():
            return False
        if getattr(self, '_bfs_walkable', None) is None:
            self.bfs()
        w = self._bfs_walkable | mons
        wd = self._bfs_walkable_diagonally | mons
        y0, x0 = int(self.blstats.y), int(self.blstats.x)
        dis2 = utils.bfs(y0, x0, walkable=w, walkable_diagonally=wd, can_squeeze=False)
        reach2 = [q for q in targets if dis2[q] != -1]
        if not reach2:
            non_wall = ~utils.isin(level.objects, G.WALL | G.BARS | G.TRAPS)
            gl_m = getattr(self, 'global_logic', None)
            soko_bm = gl_m.soko_boulders() if (gl_m is not None and callable(getattr(gl_m, 'soko_boulders', None))) else np.zeros_like(level.walkable, dtype=bool)
            b_all = utils.isin(level.objects, G.BOULDER) | utils.isin(self.glyphs, G.BOULDER) | soko_bm
            w_rel = (level.walkable | mons | b_all | utils.isin(level.objects, G.DOOR_CLOSED | G.STAIR_UP | G.STAIR_DOWN)) & non_wall
            wd_rel = w_rel & ~b_all & ~utils.isin(level.objects, G.DOORS)
            dis2 = utils.bfs(y0, x0, walkable=w_rel, walkable_diagonally=wd_rel, can_squeeze=False)
            reach2 = [q for q in targets if dis2[q] != -1]
        if not reach2:
            return False
        ty, tx = min(reach2, key=lambda q: int(dis2[q]))
        path = [(ty, tx)]
        cy, cx = ty, tx
        while dis2[cy, cx] > 0:
            nxt = next(((ny, nx) for ny, nx in self.neighbors(cy, cx, shuffle=False)
                        if dis2[ny, nx] == dis2[cy, cx] - 1), None)
            if nxt is None:
                return False
            path.append(nxt)
            cy, cx = nxt
        path = path[::-1]
        first = next((k for k, (py, px) in enumerate(path) if mons[py, px]), None)
        if first is None or first == 0:
            return False
        stand, (my, mx) = path[first - 1], path[first]
        if stand != (y0, x0):
            if int(self.bfs()[stand]) < 0:
                return False
            self.log(f'SOKO_DROP_ELIM_V8 stair-path: walking to {stand} to clear monster at {(my, mx)} toward {(ty, tx)}')
            try:
                self.go_to(*stand)
            except (AgentPanic, AssertionError):
                return False
            return True
        if self._is_floating_eye_at(my, mx):
            return bool(self._feye_safe_attack(my, mx, allow_soko_junk=True))
        g_m = int(self.glyphs[my, mx])
        pm_m = MON.permonst(g_m) if MON.is_monster(g_m) else None
        nm_m = getattr(pm_m, 'mname', '') if pm_m is not None else ''
        from .fight_heur import _is_cockatrice_corpse_wielder
        if (nm_m in ('cockatrice', 'chickatrice', 'floating eye')
                or (nm_m == 'gas spore' and self.blstats.hitpoints <= 40)
                or (pm_m is not None and _is_cockatrice_corpse_wielder(self, pm_m))):
            return False
        self.log(f'SOKO_DROP_ELIM_V8 stair-path: attacking corridor blocker at {(my, mx)}')
        try:
            self.melee_attack(my, mx)
        except (AgentPanic, AssertionError):
            return False
        return True


    def _fight2_perform_action(self, best_action, wait_counter):
        if best_action[0] == 'move':
            _, dy, dx = best_action
            target_y, target_x = self.blstats.y + dy, self.blstats.x + dx
            with self.env.debug_tiles([[self.blstats.y, self.blstats.x],
                                       [target_y, target_x]], color=(0, 255, 0), is_path=True):
                wait_counter = 5
                self.move(target_y, target_x)
                return wait_counter
        elif best_action[0] == 'melee':
            _, dy, dx = best_action
            target_y = self.blstats.y + dy
            target_x = self.blstats.x + dx
            if self.wield_best_melee_weapon():
                return wait_counter
            with self.env.debug_tiles([[self.blstats.y, self.blstats.x],
                                       [target_y, target_x]], color=(255, 0, 255), is_path=True):
                self.melee_attack(target_y, target_x)
                wait_counter = 0
                return wait_counter

        elif best_action[0] == 'kick':
            _, dy, dx = best_action
            self.kick(self.blstats.y + dy, self.blstats.x + dx)
            wait_counter = 0
            return wait_counter

        elif best_action[0] == 'ranged':
            _, dy, dx = best_action
            target_y = self.blstats.y + dy
            target_x = self.blstats.x + dx
            launcher, ammo = self.inventory.get_best_ranged_set()
            assert ammo is not None
            if launcher is not None and not launcher.equipped:
                if self.inventory.wield(launcher):
                    return wait_counter
            with self.env.debug_tiles([[target_y, target_x]], (0, 0, 255, 255), mode='frame'):
                dir = self.calc_direction(self.blstats.y, self.blstats.x, target_y, target_x,
                                          allow_nonunit_distance=True)
                reserve_shot = (launcher is None and self.current_level().dungeon_number == Level.SOKOBAN
                                and ammo in self.inventory.items and not getattr(self, '_soko_prize_logged', False)
                                and self.blstats.hitpoints >= 0.5 * self.blstats.max_hitpoints
                                and sum(i.count for i in self.inventory.items if i.is_thrown_projectile())
                                <= (max(jf_config.SOKO_AMMO_RESERVE, 12)))
                reserve_letter = self.inventory.items.get_letter(ammo) if reserve_shot else None
                reserve_text = ammo.text
                range_bounds = self.character.get_range_bounds(launcher, ammo)
                fired = self.fire(ammo, dir)
                assert fired, (ammo, dir)
                if range_bounds != (7, 7):
                    self.log(f'PROJECTILE range {range_bounds}: {reserve_text!r}; '
                             f'observed {self.message[:180]!r}')
                if reserve_shot:
                    observed = {chr(int(l)): bytes(t).split(b'\0')[0].decode(errors='replace')
                                for l, t in zip(self.last_observation['inv_letters'], self.last_observation['inv_strs'])
                                if l}
                    self.log(f'SOKO ammo reserve shot {reserve_letter}: {reserve_text!r} -> '
                             f'{observed.get(reserve_letter)!r}; observed {self.message[:180]!r}')
                return wait_counter

        elif best_action[0] == 'elbereth':
            assert self.inventory.engraving_below_me.lower() != 'elbereth'
            self.engrave("Elbereth")
            return wait_counter
        elif best_action[0] == 'bait':
            # (bundle 6) BAIT_WAIT: let the monster at distance 2 step up to us (fight_heur.bait_action)
            self.search()
            return wait_counter
        elif best_action[0] == 'wait':
            assert self.inventory.engraving_below_me.lower() == 'elbereth'
            self.stats_logger.log_event('wait_in_fight')
            self.search()
            return wait_counter
        elif best_action[0] == 'zap':
            if len(best_action) == 5:
                _, dy, dx, wand, targeted_monsters = best_action
            else:
                _, dy, dx, = best_action
                for item in self.inventory.items:
                    if item.is_offensive_usable_wand() and not self.inventory.is_known_empty(item):
                        wand = item
                        break
                else:
                    assert 0
                targeted_monsters = []
            dir = self.calc_direction(self.blstats.y, self.blstats.x, self.blstats.y + dy, self.blstats.x + dx,
                                      allow_nonunit_distance=True)

            # Publicly identified species only: postmortem charge-use audit, no action changes.
            targets = sorted((int(my), int(mx), mon[3].mname,
                              int(mon[3].mresists) if hasattr(mon[3], 'mresists') else None)
                             for my, mx, mon in targeted_monsters)
            self.log(f'WAND combat chosen {wand.text!r} dir={dir} targets={targets}')
            with self.env.debug_tiles([[my, mx] for my, mx, _ in targeted_monsters],
                                      (255, 0, 255, 255), mode='frame'):
                self.zap(wand, dir)
            return wait_counter

        elif best_action[0] == 'pickup':
            if len(best_action) == 2:
                _, items_to_pickup = best_action
            else:
                items_to_pickup = combat.fight_heur.decide_what_to_pickup(self)
            self.inventory.pickup(items_to_pickup)
            return wait_counter
        elif best_action[0] == 'go_to':
            _, target_y, target_x = best_action
            self.go_to(target_y, target_x, stop_one_before=True, max_steps=1,
                       debug_tiles_args=dict(color=(255, 0, 0), is_path=True))
            return wait_counter
        elif best_action[0] == 'quaff':
            pot = best_action[1]
            if pot in self.inventory.items:
                self.log(f'TACTICAL_ENGINE_V2 quaff {getattr(pot, "text", "")!r} '
                         f'at hp={int(self.blstats.hitpoints)}/{int(self.blstats.max_hitpoints)}')
                self.inventory.quaff(pot)
            return wait_counter
        elif best_action[0] == 'read':
            scr = best_action[1]
            if scr in self.inventory.items:
                self.log(f'NHSIM read {getattr(scr, "text", "")!r} '
                         f'at hp={int(self.blstats.hitpoints)}/{int(self.blstats.max_hitpoints)}')
                self.inventory.read(scr)
            return wait_counter
        elif best_action[0] == 'stairs':
            direction = best_action[1]
            self.log(f'TACTICAL_ENGINE_V2 stairs escape {"<" if direction == "up" else ">"} '
                     f'at hp={int(self.blstats.hitpoints)}/{int(self.blstats.max_hitpoints)}')
            self.step(A.MiscDirection.UP if direction == 'up' else A.MiscDirection.DOWN)
            self._te2_stair_cd_until = int(self.blstats.time) + 30
            return 0
        elif best_action[0] == 'pray':
            self.log(f'LIGHTSPEED_SOLO emergency pray at hp={int(self.blstats.hitpoints)}/{int(self.blstats.max_hitpoints)}')
            self.pray()
            return 0
        raise NotImplementedError(best_action)


    @utils.debug_log('engulfed_fight')
    @Strategy.wrap
    def engulfed_fight(self):
        if not utils.any_in(self.glyphs, G.SWALLOW):
            yield False
        yield True
        best = self.inventory.get_best_melee_weapon()
        main = self.inventory.items.main_hand
        if best is not None and main is not best and (main is None or main.status != Item.CURSED):
            self.log(f'ENGULFED: wielding {best.text!r} instead of {main.text if main else None!r}')
            self.inventory.wield(best)
        while True:
            mask = utils.isin(self.glyphs, G.SWALLOW)
            if not mask.any():
                break
            bl = self.blstats
            if (bl.hitpoints < bl.max_hitpoints / 7 or bl.hitpoints < 6) and self.is_safe_to_pray():
                # (2026-09-30) pray.c: HP < 1/7 max (or < 6) is major trouble, fixed by prayer even while engulfed --
                # dev79 s83029 hit the ochre jelly from inside at 12/86 HP and its acid splash killed us
                self.log(f'ENGULFED at {bl.hitpoints}/{bl.max_hitpoints} HP: praying instead of attacking')
                self.pray()
                continue
            assert self.melee_attack(*list(zip(*mask.nonzero()))[0])
