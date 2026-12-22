"""Emergency survival, healing, escape, trap, and lycanthropy/naked recovery for Agent."""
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


class SurvivalMixin:
    @utils.debug_log('escape_bear_trap')
    @Strategy.wrap
    def escape_bear_trap(self):
        """BEARTRAP_ESCAPE: hack.c trapmove() frees us from a bear trap one step per move attempt -- every diagonal
        attempt, but only 1 in 5 orthogonal ones ('[why does diagonal movement give quickest escape?]'). The
        strategies' go_to kept trying the same orthogonal step: 747 failed attempts, 731 trapped turns in 32
        episodes over 90 base2 games (43 turns once), each a panic; 25 in a row made the panic-loop breaker forbid
        the target square for good (base2-jf25 s11 was then boxed in for 5000+ turns). Try diagonals instead:
        4-7 turns. Below fight2, so an adjacent attacker is fought from the trap first."""
        here = (*self.current_level().key(), self.blstats.y, self.blstats.x)
        # (the dive only: in the spawn-limited grind trapped turns cost little, and the b3 guard's jf14 s0 reshuffled
        # from a Dlvl-1 bear trap at T9)
        if getattr(self, '_beartrap_at', None) != here:
            yield False
        level = self.current_level()
        y0, x0 = self.blstats.y, self.blstats.x
        options = [(y, x) for y, x in self.neighbors(y0, x0, shuffle=False)
                   if y != y0 and x != x0 and level.walkable[y, x] and not self.monster_tracker.monster_mask[y, x]
                   and not utils.isin(level.objects[y:y + 1, x:x + 1], G.TRAPS).any()
                   and not level.intact_doors[y0, x0] and level.objects[y, x] not in G.DOORS]
        if not options:
            # (2026-10-10) hack.c domove: trapmove() runs before test_move(), so a diagonal attempt into solid rock
            # loosens the trap as well (and costs nothing once free). hunt1 s10902: a Mines corridor with no open
            # diagonal, 440 turns held by one bear trap on orthogonal 1-in-5 tries
            options = [(y, x) for y, x in self.neighbors(y0, x0, shuffle=False)
                       if y != y0 and x != x0 and not self.monster_tracker.monster_mask[y, x] and
                       not level.walkable[y, x] and not utils.isin(self.glyphs[y:y + 1, x:x + 1], G.BOULDER).any()]
        if not options:
            yield False
        yield True
        y, x = options[0]
        if getattr(self, '_beartrap_logged', None) != here:
            self._beartrap_logged = here
            self.log(f'BEARTRAP escape: diagonal attempts from {here[2:]}')
        with self.atom_operation():
            self.direction(self.calc_direction(y0, x0, y, x))


    def _instant_escape_ok(self):
        """A known wand of digging we could zap down here, or a known teleportation scroll/wand (not in Sokoban)."""
        level = self.current_level()
        here = level.objects[self.blstats.y, self.blstats.x]
        dive = self.global_logic.dive
        dig_ok = self._dig_down_possible()
        tele_ok = self._teleport_possible()
        for i in self.inventory.items:
            if not i.is_unambiguous() or i.category not in (nh.WAND_CLASS, nh.SCROLL_CLASS):
                continue
            if i.category == nh.WAND_CLASS and (self.inventory.is_known_empty(i) or i.comment == 'EMPT'):
                continue
            name = i.object.name
            if name == 'digging' and i.category == nh.WAND_CLASS and dig_ok:
                return True
            if name == 'teleportation' and tele_ok:
                return True
        return False


    def _dig_down_possible(self):
        """Port of dig.c zap_dig()/dighole() for a downward zap: the beam bounces off stairs and ladders; the floor is
        too hard on hardfloor or bottom levels (Sokoban's top level, the Castle, Mines' End -- learned from the message);
        thrones, altars, graves, water and lava don't hole (fountains do)."""
        level = self.current_level()
        here = level.objects[self.blstats.y, self.blstats.x]
        if here in G.STAIR_UP or here in G.STAIR_DOWN or here in G.ALTAR or \
                here in (SS.S_throne, SS.S_grave, SS.S_pool, SS.S_lava, SS.S_water):
            return False
        if level.dungeon_number == Level.SOKOBAN or level.key() in self.global_logic.dive.undiggable:
            return False
        castle = self.global_logic.dive.castle.castle_key
        return not (castle is not None and level.key() == castle)


    def _teleport_possible(self):
        """noteleport levels (dat/*.des FLAGS): Sokoban, Medusa, the Castle, Fort Ludios (and Gehennom's special
        levels): a teleport scroll or wand does nothing there ('You feel disoriented')."""
        level = self.current_level()
        dive = self.global_logic.dive
        if level.dungeon_number in (Level.SOKOBAN, 1):   # 1: Gehennom
            return False
        if level.key() in getattr(self, '_noteleport_levels', ()):   # learned: 'A mysterious force prevents you...'
            return False
        castle = dive.castle.castle_key
        if castle is not None and level.key() == castle:
            return False
        try:
            return not dive.on_medusa_level()
        except Exception:  # noqa: BLE001
            return True


    def _critically_low_hp(self):
        """pray.c critically_low_hp(): the only HP level at which prayer fixes anything. DT6A's
        'HP < 12' made an XL1 Valkyrie (18 max HP) pray at 11 HP -- no trouble, so once the timeout
        wasn't zero: 'Tyr is displeased', Luck -3, and every later prayer failed."""
        bl = self.blstats
        xl = bl.experience_level
        maxhp = min(bl.max_hitpoints, 15 * xl)
        divisor = 5 if xl <= 5 else 6 if xl <= 13 else 7 if xl <= 21 else 8 if xl <= 29 else 9
        return bl.hitpoints <= 5 or bl.hitpoints * divisor <= maxhp


    def teleport_escape(self, item, scroll=False):
        """Keep destination ownership through an emergency scroll/self-zap.

        Source teleport.c:519-530 and read.c:398-406: canceling the cursor
        can spend a scroll without moving. Other getpos prompts still cancel.
        """
        from ..teleport_escape import destination
        before = (self.current_level().key(), int(self.blstats.y), int(self.blstats.x))
        self._escape_teleport_target = destination(self)
        try:
            if scroll:
                with self.atom_operation():
                    self.step(A.Command.READ)
                    self.type_text(self.inventory.items.get_letter(item))
            else:
                self.zap(item, '.')
        finally:
            self._escape_teleport_target = None
        after = (self.current_level().key(), int(self.blstats.y), int(self.blstats.x))
        self.log(f'TELEPORT ESCAPE result moved={before != after} from={before} to={after}')


    def _critical_healing_potion(self):
        """Existing emergency HP threshold, shared with the early priority guard."""
        if self.character.poly_hp_is_buffer():
            return None
        bl = self.blstats
        if not (bl.hitpoints < bl.max_hitpoints / 3 or bl.hitpoints < 8):
            return None
        return next((item for item in flatten_items(self.inventory.items)
                     if item.is_unambiguous() and item.category == nh.POTION_CLASS and
                     item.object.name in ('healing', 'extra healing', 'full healing')), None)


    @utils.debug_log('critical_healing')
    @Strategy.wrap
    def critical_healing(self):
        """Do not repeatedly cure blindness while a carried heal goes unused.

        potion.c:993-1011,1162-1185: healing restores HP; noncursed healing also
        cures timed blindness. Leave deadly-status horn/prayer ordering intact.
        """
        condition = int(self.last_observation['blstats'][nh.NLE_BL_CONDITION])
        deadly = condition & (nh.BL_MASK_STONE | nh.BL_MASK_SLIME | nh.BL_MASK_STRNGL |
                              nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL)
        potion = self._critical_healing_potion() if not deadly else None
        if potion is None:
            yield False
        yield True
        self.log(f'CRITICAL healing before status maintenance: {potion.text!r} '
                 f'hp {self.blstats.hitpoints}/{self.blstats.max_hitpoints}, condition {condition:#x}')
        self.inventory.quaff(potion)
        self.log(f'CRITICAL healing result: hp {self.blstats.hitpoints}/{self.blstats.max_hitpoints}, '
                 f'condition {int(self.last_observation["blstats"][nh.NLE_BL_CONDITION]):#x}')


    @utils.debug_log('blind_combat_escape')
    @Strategy.wrap
    def blind_combat_escape(self):
        """A losing unseen fight outranks repeatedly curing combat blindness.

        Reuse the existing measured-loss signal, not hallucinated monster names.
        apply.c:1970-1973,2027-2044: a horn can fail or be immediately undone;
        zap.c:2234-2248,2438-2440: self zaps work without sight.
        """
        bl = self.blstats
        condition = int(self.last_observation['blstats'][nh.NLE_BL_CONDITION])
        deadly = condition & (nh.BL_MASK_STONE | nh.BL_MASK_SLIME | nh.BL_MASK_STRNGL |
                              nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL)
        if (not self.character.prop.blind or deadly or self.character.prop.polymorph or bl.carrying_capacity >= 4):
            yield False
        level = self.current_level()
        if level.shop[bl.y, bl.x] or level.shop_interior[bl.y, bl.x]:
            yield False
        gl = self.global_logic
        dig = next(iter(gl._known(nh.WAND_CLASS, ('digging',), wand=True, top=True)), None) \
            if self._dig_down_possible() else None
        tele = next(iter(gl._known(nh.WAND_CLASS, ('teleportation',), wand=True, top=True)), None) \
            if self._teleport_possible() else None
        # Reading a teleport scroll while blind cannot provide this escape.
        item = dig or tele
        if item is None or not self._losing_to_unseen_attacks(record=False, max_age=1):
            yield False
        yield True
        self.log(f'BLIND COMBAT escape before horn: {item.text!r} '
                 f'hp {bl.hitpoints}/{bl.max_hitpoints}')
        before = (bl.dungeon_number, bl.level_number, bl.y, bl.x)
        if dig is not None:
            self.zap(item, '>')
        else:
            self.teleport_escape(item)
        after = (self.blstats.dungeon_number, self.blstats.level_number,
                 self.blstats.y, self.blstats.x)
        self.log(f'BLIND COMBAT escape result: moved={before != after} '
                 f'from={before} to={after} msg={(self.message or "")[:100]!r}')


    @utils.debug_log('unihorn')
    @Strategy.wrap
    def unihorn(self, deadly_only=None):
        """(2026-10-09, item strategy) UNIHORN: apply a non-cursed unicorn horn for confusion, stun, hallucination,
        blindness (not our own blindfold/towel) or sickness (apply.c use_unicorn_horn; a cursed one makes it worse).
        14/132 disc71 games died carrying one -- it was only ever thrown as a spare.

        `deadly_only`:
          - None: handle both deadly illness (FOODPOIS|TERMILL) and non-deadly ailments (legacy default).
          - True: handle ONLY deadly illness (FOODPOIS|TERMILL) — runs above emergency prayer to save prayer.
          - False: handle ONLY non-deadly ailments (CONF|STUN|HALLU|BLIND) — runs below critical survival
            and active lightning/ray retreat."""
        if self.character.prop.polymorph:
            yield False
        cond = int(self.last_observation['blstats'][nh.NLE_BL_CONDITION])
        own_blind = any(i.equipped and i.objs and i.objs[0].name in self._FEYE_TOOLS for i in self.inventory.items)
        if deadly_only is True:
            trouble = cond & (nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL)
        elif deadly_only is False:
            trouble = cond & (nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU)
            if (cond & nh.BL_MASK_BLIND) and not own_blind:
                trouble |= nh.BL_MASK_BLIND
        else:
            trouble = cond & (nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU | nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL)
            if (cond & nh.BL_MASK_BLIND) and not own_blind:
                trouble |= nh.BL_MASK_BLIND
        if not trouble or self.blstats.time - getattr(self, '_unihorn_turn', -9) < 1:
            yield False
        from ..item_id_horn import known_noncursed_owned_horns, _owned_horns
        horn = next((item for _, item in known_noncursed_owned_horns(self)), None)
        if horn is None:
            bad_h = getattr(self, '_cursed_horn_refs', set())
            horn = next((
                item for ref, item in _owned_horns(self)
                if item.status != Item.CURSED and ref not in bad_h
            ), None)
        if horn is None:
            yield False
        yield True
        self._unihorn_turn = self.blstats.time
        letter = self.inventory.items.get_letter(horn)
        with self.atom_operation():
            self.step(A.Command.APPLY)
            if 'What do you want to use or apply' in (self.single_message or self.message or ''):
                self.type_text(letter)
        self.log(f'UNIHORN applied for condition {trouble:#x} -> {(self.message or "")[:80]!r}')
        m_uh = (self.message or '').lower()
        cursed_uh = any(w in m_uh for w in ('worse', 'sicker', 'more confused', 'vibrates ominously', 'black light', 'dizzy'))
        if cursed_uh:
            horn.status = Item.CURSED     # a cursed horn: don't use it again
            self.__dict__.setdefault('_cursed_horn_refs', set()).add(letter)


    @Strategy.wrap
    def unsqueeze(self):
        """UNSQUEEZE: a diagonal step between two rock corners needs <= 600 carried (hack.c cant_squeeze_thru), and the
        item logic fills up to ~950. Picking up loot in a corridor bend left a base2-public s9 Valkyrie with no
        way out of its square for 8000 turns (the whole XL7-8 grind, then 4700 turns of its dive; STALL
        reachable=1, both exits diagonal squeezes); base-public s10, base-jf16 s0 and base-jf26 s12 (Dlvl 1) and
        base2-public s1 (Mines 1) were boxed in the same way. When a squeeze would open up the level, drop to 550
        for a while and leave the dropped pile alone."""
        # the dive only (the b3 guard fired it in 3 public grinds on boxes that resolve themselves, reshuffling them),
        # and only once boxed in on one square for UNSQUEEZE_TURNS
        if self.inventory.items.total_weight <= 600 or not self.global_logic.dive.diving or self.blstats.time < getattr(self, '_squeeze_cap_until', -1) or self.current_level().dungeon_number == Level.SOKOBAN:
            yield False
        here = (*self.current_level().key(), self.blstats.y, self.blstats.x)
        reach = int((self.bfs() != -1).sum())
        if reach > 5:
            self._boxed_since = None
            yield False
        boxed = getattr(self, '_boxed_since', None)
        if boxed is None or boxed[0] != here:
            self._boxed_since = (here, self.blstats.time)
            yield False
        if self.blstats.time - boxed[1] < jf_config.UNSQUEEZE_TURNS:
            yield False
        wide = int((self.bfs(force_squeeze=True) != -1).sum())
        if wide < reach + 10:
            yield False
        # never at the price of the essentials: what we wear and wield and the digging tool must fit under the cap
        # (the b3 guard's grind version dropped a pick-axe in jf16 s6 -- the split keeps it only while diving -- and
        # the dive, 0.602 in base3, had no tool: 0.075)
        tool = self.global_logic.dive.digging_tool()
        essential = sum(i.weight() for i in self.inventory.items.all_items if i.equipped or i is tool)
        if essential > 540:
            yield False
        yield True
        self._boxed_since = None
        self.log(f'UNSQUEEZE: boxed in ({reach} squares) carrying {self.inventory.items.total_weight}; a squeeze '
                 f'reaches {wide}: dropping to 550')
        self._squeeze_cap_until = self.blstats.time + 300
        self.inventory.arrange_items().run()
        self.inventory.unreachable_items_until[self.inventory._here()] = self.blstats.time + 5000


    @utils.debug_log('gas_escape')
    @Strategy.wrap
    def gas_escape(self):
        """(bug fix 2026-09-29) GAS_ESCAPE: inside a stinking cloud (region.c: 'Something is burning your lungs!', 'You cough
        and spit blood!' blind; the cloud glyph S_poisoncloud when seen) walk out -- disc4 s75121 stood blind in one
        until dead. Target: the nearest reachable square 4+ from where the gas hit us and not under a visible cloud."""
        bl = self.blstats
        msg = self.message or ''
        cloud = self.glyphs == SS.S_poisoncloud
        y0, x0 = bl.y, bl.x
        near_cloud = cloud[max(y0 - 1, 0):y0 + 2, max(x0 - 1, 0):x0 + 2].any()
        if 'burning your lungs' in msg or 'You cough' in msg or near_cloud:
            if bl.time > getattr(self, '_gas_until', -1):
                self._gas_origin = (y0, x0)
            self._gas_until = bl.time + 8
        if bl.time > getattr(self, '_gas_until', -1):
            yield False
        oy, ox = self._gas_origin
        if max(abs(y0 - oy), abs(x0 - ox)) >= 4 and not near_cloud:
            yield False
        dis = self.bfs()
        cand = (dis > 0) & ~cloud
        ys, xs = np.nonzero(cand)
        far = [(int(dis[y, x]), int(y), int(x)) for y, x in zip(ys, xs) if max(abs(y - oy), abs(x - ox)) >= 4]
        if not far:
            yield False
        yield True
        _, ty, tx = min(far)
        self.log(f'GAS escaping the cloud: {(y0, x0)} -> {(ty, tx)}')
        self.go_to(ty, tx, max_steps=3)


    @utils.debug_log('unstick_blindfold')
    @Strategy.wrap
    def unstick_blindfold(self):
        """(bug fix 2026-09-29) a blindfold/towel still worn after a FEYE blind attack: b22_0 s49718 put on a cursed towel,
        '_feye_blindfold_stuck' was set once and never retried, and it stayed blind for ~10000 turns (its towel was
        uncursed by then). Retry REMOVE every 50 turns; while it's cursed, pray when safe (pray.c: TROUBLE_CURSED_BLINDFOLD
        is a major trouble)."""
        if self.character.prop.polymorph:
            yield False
        worn = next((i for i in self.inventory.items if i.objs and i.objs[0].name in self._FEYE_TOOLS and i.equipped),
                    None)
        if worn is None or self.blstats.time - getattr(self, '_unstick_try', -999) < 50:
            yield False
        yield True
        self._unstick_try = self.blstats.time
        if worn.status == Item.CURSED:
            if not self.prayer_failed and self.is_safe_to_pray(800):
                self.log(f'UNSTICK praying for the cursed {worn.text!r}')
                self._pray_reason = 'cursed blindfold'
                self.pray()
                # pray.c:463-465,501-511 uncurses but does not remove the tool.
                # Finish the public-confirmed recovery before the 50-turn retry.
                self.inventory.items.update(force=True)
                worn = next((i for i in self.inventory.items if i.objs and
                             i.objs[0].name in self._FEYE_TOOLS and i.equipped), None)
                if worn is None or worn.status not in (Item.UNCURSED, Item.BLESSED):
                    return
            else:
                return
        letter = self.inventory.items.get_letter(worn)

        def remove():
            if 'What do you want to remove?' in self.single_message:
                yield letter

        self.step(A.Command.REMOVE, remove())
        self.inventory.items.update(force=True)
        if not any(i.objs and i.objs[0].name in self._FEYE_TOOLS and i.equipped for i in self.inventory.items):
            self._feye_blindfold_stuck = False
            self.log(f'UNSTICK removed {worn.text!r}')
        elif 'cursed' in (self.message or ''):
            worn.status = Item.CURSED
            self.log(f'UNSTICK {worn.text!r} is cursed')


    @utils.debug_log('unseen_threat')
    @Strategy.wrap
    def unseen_threat(self):
        """(2026-10-10) UNSEEN_LOSING reaction: every other defence keys on a visible monster, so an invisible hitter got
        nothing (hunt12 s10967: 'OUTLOOK losing: unseen attacker' three turns running, 88 -> 0 HP). Engrave Elbereth;
        hit again while standing on it -> dig down / read teleportation if we can."""
        bl = self.blstats
        # (2026-10-10) an unseen wand user ('You hear a nearby zap.  The wand hits you!', disc138 s42926 died at T2168):
        # Elbereth doesn't stop wands -- step off the line of fire diagonally (a diagonal step leaves every straight line
        # through our square), at most every other turn
        m_ = self.message or ''
        if re.search(r'(The wand hits you|missile hits you|bolt of [a-z]+ hits you|'
                                                  r'ray hits you)', m_) and not any(not self.monster_tracker.peaceful_monster_mask[m[1], m[2]] for m in self.get_visible_monsters()) and bl.time - getattr(self, '_unseen_dodge_t', -9) >= 2:
            lvl_ = self.current_level()
            opts = [(y, x) for y, x in self.neighbors(bl.y, bl.x, shuffle=False)
                    if y != bl.y and x != bl.x and lvl_.walkable[y, x] and not self.monster_tracker.monster_mask[y, x]
                    and lvl_.objects[y, x] not in G.DOORS and lvl_.objects[bl.y, bl.x] not in G.DOORS]
            if opts:
                yield True
                self._unseen_dodge_t = bl.time
                self.log(f'UNSEEN zapper: stepping off the line to {opts[0]}')
                try:
                    self.move(*opts[0])
                except AgentPanic:
                    pass
                return
        in_soko_zapper = (
            self.current_level().key() == (Level.SOKOBAN, 1)
            or (self.current_level().dungeon_number == Level.SOKOBAN and not self.has_reflection())
            or (self.current_level().dungeon_number == Level.DUNGEONS_OF_DOOM and not self.has_reflection())
        )
        if (in_soko_zapper and re.search(r'(The wand hits you|bolt of [a-z]+ hits you|ray hits you)', m_) and not self._mobile_hostile_adjacent() and bl.time - getattr(self, '_unseen_dodge_t', -9) >= 2):
            lvl_ = self.current_level()
            vis_h = [m for m in self.get_visible_monsters()
                     if not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
            aligned = [(int(m[1]), int(m[2])) for m in vis_h
                       if max(abs(int(m[1]) - int(bl.y)), abs(int(m[2]) - int(bl.x))) >= 2
                       and (int(m[1]) == int(bl.y) or int(m[2]) == int(bl.x)
                            or abs(int(m[1]) - int(bl.y)) == abs(int(m[2]) - int(bl.x)))]
            if aligned:
                boulders_ = utils.isin(self.glyphs, G.BOULDER)
                traps_ = utils.isin(lvl_.objects, G.TRAPS)
                opts = []
                for ny, nx in self.neighbors(bl.y, bl.x, shuffle=False):
                    if (not lvl_.walkable[ny, nx] or self.monster_tracker.monster_mask[ny, nx]
                            or boulders_[ny, nx] or traps_[ny, nx]):
                        continue
                    if ny != bl.y and nx != bl.x and (
                            lvl_.objects[ny, nx] in G.DOORS or lvl_.objects[bl.y, bl.x] in G.DOORS):
                        continue
                    on_line = any(ny == my or nx == mx or abs(ny - my) == abs(nx - mx) for my, mx in aligned)
                    if not on_line:
                        adj_h = any(max(abs(ny - int(m[1])), abs(nx - int(m[2]))) <= 1 for m in vis_h)
                        opts.append((int(adj_h), ny, nx))
                if opts:
                    opts.sort()
                    _, ny, nx = opts[0]
                    yield True
                    self._unseen_dodge_t = bl.time
                    self.log(f'SOKO_41_COMBAT zapper sidestep: stepping off ray line to {(ny, nx)}')
                    try:
                        self.move(ny, nx)
                    except AgentPanic:
                        pass
                    return
        losing = self.losing_fight()   # first: it records the unseen hit
        if not losing or self.blstats.time - getattr(self, '_unseen_hit_t', -99) > 1 or \
                self.character.prop.polymorph:
            yield False
        engr = (self.inventory.engraving_below_me or '').lower()
        unseen_impaired = False
        if (self.current_level().key() == (Level.SOKOBAN, 1) and self.character.prop.blind and self._elbereth_wand() is None):
            # Blind dust Elbereth fails >90% and never verifies via ':', causing lethal engrave loops.
            unseen_impaired = True
        if engr != 'elbereth' and not unseen_impaired and not self.elbereth_blocked() and self.can_engrave():
            yield True
            self.log(f'UNSEEN threat at {bl.hitpoints}/{bl.max_hitpoints}: engraving Elbereth')
            self.engrave('Elbereth')
            return
        # already on Elbereth (or can't write) and still hit: leave
        if self._instant_escape_ok():
            gl = self.global_logic
            dig = next(iter(gl._known(nh.WAND_CLASS, ('digging',), wand=True, top=True)), None) \
                if self._dig_down_possible() else None
            tele = next(iter(gl._known(nh.SCROLL_CLASS, ('teleportation',), top=True)), None) \
                if self._teleport_possible() else None
            twand = (
                None
            )
            if dig is not None or tele is not None or twand is not None:
                yield True
                self.log(f'UNSEEN threat at {bl.hitpoints}/{bl.max_hitpoints}: escaping with '
                         f'{(dig or tele or twand).text!r}')
                if dig is not None:
                    self.zap(dig, '>')
                elif tele is not None:
                    with self.atom_operation():
                        self.step(A.Command.READ)
                        self.type_text(self.inventory.items.get_letter(tele))
                else:
                    self.teleport_escape(twand)
                return
        yield False


    def should_cast_heal(self):
        # TODO: consider casting for other classes
        if self.character.role != self.character.HEALER:
            return False
        if 'healing' not in self.character.known_spells:
            return False
        if self.blstats.hunger_state >= Hunger.FAINTING:
            return False
        if self._last_turn - self.last_cast_fail_turn['healing'] < 2:
            return False
        if self.character.spell_fail_chance['healing'] > 0.2:
            return False
        hp_ratio = self.blstats.hitpoints / self.blstats.max_hitpoints
        low_hp = hp_ratio < 0.5 or (self.blstats.hitpoints < 10 and self.blstats.max_hitpoints > 10)
        return self.blstats.energy >= 5 and low_hp


    def should_cast_extra_heal(self):
        if 'extra healing' not in self.character.known_spells:
            return False
        if self.blstats.hunger_state >= Hunger.FAINTING:
            return False
        if self._last_turn - self.last_cast_fail_turn['extra healing'] < 2:
            return False
        if self.character.spell_fail_chance['extra healing'] > 0.15:
            return False
        hp_ratio = self.blstats.hitpoints / self.blstats.max_hitpoints
        low_hp = hp_ratio < 0.5 and (self.blstats.max_hitpoints - self.blstats.hitpoints > 25)
        return self.blstats.energy >= 15 and low_hp


    @utils.debug_log('emergency_strategy')
    @Strategy.wrap
    def emergency_strategy(self, critical_only=None):
        """Emergency survival handler.

        `critical_only`:
          - None: run all emergency branches (legacy default for direct callers/tests).
          - True: deadly status, critical healing potion, critical-HP safe prayer, and
            critical-HP last-resort escape/items — strictly outranks non-deadly unihorn
            and ray retreat.
          - False: non-critical branches (fainting juice, hunger meal/prayer, PF rescue,
            weld prayer, early escape, <1/3 heal potions) — runs below non-deadly unihorn.
        """
        run_critical = (critical_only is not False)
        run_general = (critical_only is not True)
        can_read_scroll = not bool(self.character.prop.blind)  # NetHack 3.6.7 read.c:966

        # hypothesis (astra guard.py stop list): stoning, sliming, strangling and food poisoning /
        # terminal illness kill within a few turns; prayer fixes all of them, so a riskier-than-usual
        # prayer beats certain death. Stoning: a carried lizard corpse cures it without prayer.
        deadly = int(self.last_observation['blstats'][nh.NLE_BL_CONDITION]) & (
            nh.BL_MASK_STONE | nh.BL_MASK_SLIME | nh.BL_MASK_STRNGL | nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL)
        # Only fires when death is otherwise certain within a few turns, so it can never lower a
        # max-progress score: on in every configuration (the elite's early game is untouched).
        if run_critical and deadly:
            if deadly & nh.BL_MASK_STONE:
                lizards = [item for item in flatten_items(self.inventory.items) if item.is_corpse() and
                           item.monster_id == MON.from_name('lizard') - nh.GLYPH_MON_OFF]
                if lizards:
                    yield True
                    self.log('EMERGENCY stoning: eating a lizard corpse')
                    self.inventory.eat(lizards[0])
                    return
            if deadly & nh.BL_MASK_STRNGL:
                # (2026-10-09) disc35 s10360: wear_unknown_amulet's PUTON -> 'It constricts your throat!' and this
                # emergency prayed at gap 345 ('Tyr is displeased', strangled) before the amulet came off. do_wear.c:
                # a non-cursed amulet comes straight off with R; only a cursed one needs the prayer.
                amu = next((i for i in self.inventory.items if i.category == nh.AMULET_CLASS and i.equipped), None)
                tried = self.__dict__.setdefault('_strangle_remove_tried', set())
                # (2026-10-09, early_deaths.md B') one try only: 'You can't. It is cursed.' and the next turns went to more
                # remove attempts instead of the prayer (s10426) -- 6 turns to live
                if amu is not None and amu.status != Item.CURSED and not getattr(self, '_strangle_cursed', False) and \
                        not tried:
                    yield True
                    tried.add(self.blstats.time)
                    letter = self.inventory.items.get_letter(amu)

                    def gen():
                        if 'What do you want to remove?' in self.single_message:
                            yield letter

                    with self.atom_operation():
                        self.step(A.Command.REMOVE, gen())
                    self.log(f'EMERGENCY strangulation: removing {amu.text!r} -> {(self.message or "")[:80]!r}')
                    if 'cursed' in (self.message or ''):
                        self._strangle_cursed = True
                    self.inventory.items.update(force=True)
                    return
            # Stoning can finish before any 100-turn retry floor. Preserve the
            # existing last-chance response even after a recent rescue prayer;
            # pray.c:191,1819-1824 admits major trouble at cooldown <=200.
            if self.current_level().dungeon_number != 1 and self.is_safe_to_pray(
                    0 if deadly & nh.BL_MASK_STONE else 100, certain_death=True):
                yield True
                self.log(f'EMERGENCY deadly status {deadly:#x}: praying')
                self.pray()
                return

        # a were form's HP is only a buffer: at 0 we rehumanize with the HP we had before (polyself.c), so
        # low form HP is no reason to spend healing, a prayer or the last resort (jf16 s11 and jf25 s9 prayed
        # at 1/11 and 2/13 in rat form: the prayer fixed only the rat's HP, reset the prayer timeout without
        # fixing hunger, and both starved before the next safe prayer; jf25 s10 zapped its wands and drank
        # a full healing as a 6-HP jackal)
        poly_buffer = self.character.poly_hp_is_buffer()

        if run_critical:
            healing = self._critical_healing_potion()
            if healing is not None:
                yield True
                self.inventory.quaff(healing)
                return

        if run_general and self.blstats.hunger_state >= Hunger.FAINTING:
            items = [item for item in flatten_items(self.inventory.items) if item.is_unambiguous() and
                     item.category == nh.POTION_CLASS and item.object.name == 'fruit juice' and
                     item.shop_status != Item.UNPAID]
            if items:
                yield True
                pot = items[0]
                if (self.prayer_failed):
                    from ..curse_unlock import ensure_in_main_inventory
                    pot = ensure_in_main_inventory(self, pot) or pot
                self.inventory.quaff(pot)
                return

        # LOWHP_EXACT: only where pray.c sees TROUBLE_HIT -- the DT6A 'HP < 12' rule prayed at 10/49 HP (no HP
        # trouble: base2-jf26 s8 got its lycanthropy cured, stayed at 10 HP with the timeout reset, and died)
        low_hp = self._critically_low_hp()
        if poly_buffer:
            low_hp = False
        # (bug fix 2026-09-29) polymorphed and unhurt: pray.c counts u.mh <= 5 as trouble even at full HP, but the prayer only
        # 'heals' the form and resets the timeout -- disc6 s78435/s78512 prayed at 3/3 as wererats (gaps 736, 501); the next
        # hunger prayer then failed and they starved
        if self.character.prop.polymorph and self.blstats.hitpoints >= self.blstats.max_hitpoints:
            low_hp = False
        # (bug fix 2026-09-29) ESCAPE_BEFORE_RISKY_PRAYER: a prayer < 1000 turns after the last fails ~1 in 8 (rnz(350) >
        # gap + 200); a known teleport/dig-down escape is near-certain -- disc8 s82227 prayed at 4/110 HP (gap 529) with a
        # teleport scroll, the prayer failed and the elf-lord killed it. With a hostile adjacent, let the last resort go first.
        if (low_hp and self.last_prayer_turn is not None and self.blstats.hitpoints <= max(5, self.blstats.max_hitpoints // 10) and self.blstats.time - self.last_prayer_turn < 1000 and self._instant_escape_ok() and any(utils.adjacent((m[1], m[2]), (self.blstats.y, self.blstats.x)) for m in self.get_visible_monsters())):
            self.log(f'EMERGENCY escape before a risky prayer (gap {self.blstats.time - self.last_prayer_turn})')
            low_hp = False
        if run_critical and low_hp and self.is_safe_to_pray(500):
            yield True
            self.pray()
            return
        if run_general:
            # Seven full-HP stocked-food hunger prayers in disc194 failed: five
            # bypassed food at gaps >=1500, two excluded nonrotting lichens. A
            # known ready meal should precede a hunger-only prayer, independently
            # of that guessed safe gap. Deadly conditions above and HP rescue keep
            # priority. Execute here so another prayer branch cannot bypass eating.
            meal = _before_hunger_prayer_meal(self) if not low_hp else None
            if meal is not None:
                yield True
                meal = _before_hunger_prayer_meal(self)
                if meal is None:
                    return
                self.log(f'HUNGER meal before prayer: {meal.text!r}')
                self.inventory.eat(meal)
                return
            if (
                    self.fainting_prayer_due()
                    or self.threat_prayer_due()
                    or (not self.prayer_failed and self.blstats.hunger_state >= Hunger.WEAK and
                        self.is_safe_to_pray(self._hunger_prayer_gap()) and not self._eat_before_praying())
            ):
                yield True
                self.pray()
                return

        if (run_general and ((self.prayer_failed))
                and not low_hp
                and not self.character.prop.polymorph
                and self.blstats.hunger_state >= Hunger.WEAK
                and not self.edible_carried_food()
                and (
                    self.prayer_failed
                )):
            from ..curse_unlock import ensure_in_main_inventory
            all_pack = list(flatten_items(self.inventory.items))
            juice = next((
                i for i in all_pack
                if i.category == nh.POTION_CLASS and i.is_unambiguous()
                and i.object.name == 'fruit juice' and i.status != Item.CURSED
                and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
            ), None)
            if juice is not None:
                yield True
                juice = ensure_in_main_inventory(self, juice)
                if juice is not None:
                    self.log(f'PF_RESCUE quaffing {juice.text!r} after failed/unavailable hunger prayer')
                    self.inventory.quaff(juice)
                return
            lv_now = self.current_level()
            here_obj = lv_now.objects[int(self.blstats.y), int(self.blstats.x)]
            booze_safe = (
                not self.hostile_near(4)
                and here_obj not in (G.STAIR_UP | G.STAIR_DOWN)
                and here_obj not in (SS.S_pool, SS.S_water, SS.S_lava)
            )
            booze = next((
                i for i in all_pack
                if booze_safe and i.category == nh.POTION_CLASS and i.is_unambiguous()
                and i.object.name == 'booze' and i.status != Item.CURSED
                and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
            ), None)
            if booze is not None:
                yield True
                booze = ensure_in_main_inventory(self, booze)
                if booze is not None:
                    self.log(f'PF_RESCUE quaffing {booze.text!r} in calm room after failed/unavailable hunger prayer')
                    self.inventory.quaff(booze)
                return
            exhausted_horns = getattr(self, '_food_horn_exhausted', set())
            horn = next((
                i for i in all_pack
                if not self.hostile_near(3) and not self.hands_welded()
                and self.blstats.time > getattr(self, '_pf_horn_cooldown_until', -1)
                and i.category == nh.TOOL_CLASS and i.is_unambiguous()
                and i.object.name == 'horn of plenty' and i.status != Item.CURSED
                and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
                and not self.inventory.is_known_empty(i)
                and tuple(sorted(map(int, i.glyphs))) not in exhausted_horns
            ), None)
            if horn is not None:
                yield True
                horn = ensure_in_main_inventory(self, horn)
                if horn is not None and any(x is horn for x in self.inventory.items):
                    h_let = self.inventory.items.get_letter(horn)
                    h_key = tuple(sorted(map(int, horn.glyphs)))
                    self._pf_horn_cooldown_until = int(self.blstats.time) + 5
                    with self.atom_operation():
                        self.step(A.Command.APPLY)
                        if 'What do you want to use or apply?' in ((self.single_message or '') + ' ' + (self.message or '')):
                            self.type_text(h_let)
                        else:
                            self.step(A.Command.ESC)
                    if 'Nothing happens' in (self.message or ''):
                        self._food_horn_exhausted = set(exhausted_horns) | {h_key}
                    self.inventory.items.update(force=True)
                    self.log(f'PF_RESCUE applied {horn.text!r} -> {(self.message or "")[:60]!r}')
                return

        if run_general and self._weld_prayer_due():
            yield True
            self._pray_reason = 'welded hands'
            self.pray()
            return

        # Last resort (LAST_RESORT): about to die, no safe prayer, a hostile adjacent. The game is
        # usually lost here, so gambles have positive value for a max-progress score: stairs (down
        # also banks depth), unknown wands at the attacker, unknown potions, unknown scrolls.
        # Overtaxed or worse: NetHack refuses zapping, reading and quaffing without using a turn, and the last
        # resort looped on it (330 turn-inactivity asserts in one jf24 game)
        if self._critically_low_hp() and getattr(self, '_lr_gate_logged', -1) != self.blstats.time:
            # (diagnostic) why the last resort does or doesn't fire: b22_0 had 17 deaths at critical HP with an
            # identified escape item and no LAST RESORT line
            self._lr_gate_logged = self.blstats.time
            try:
                adj = [m[3].mname for m in self.get_visible_monsters()
                       if utils.adjacent((m[1], m[2]), (self.blstats.y, self.blstats.x))]
                self.log(f'LR gate hp={self.blstats.hitpoints}/{self.blstats.max_hitpoints} cap={self.blstats.carrying_capacity} '
                         f'poly_buffer={poly_buffer} adj={adj} escape={self._instant_escape_ok()} '
                         f'engr={(self.inventory.engraving_below_me or "")[:10]!r} can_engrave={self.can_engrave()} '
                         f'safe500={self.is_safe_to_pray(500)} lpt={self.last_prayer_turn} '
                         f'luck_until={getattr(self, "_luck_penalty_until", -1)} hold={self.prayer_hold_until} '
                         f'failed={self.prayer_failed}')
            except Exception as e:  # noqa: BLE001
                self.log(f'LR gate log failed: {type(e).__name__}: {e}')
        # EARLY_ESCAPE (B2: 3 deaths with a known teleport scroll, 5 with a wand of digging in disc16-17): a fast hitter
        # kills from well above the critical-HP gate (disc17 s10278: a leocrotta, 76/113 -> dead in ~2 turns). With a
        # known instant escape and the adjacent monsters' expected damage (escalation.their_dpt: mhitu.c to-hit x
        # attacks x speed) able to kill within EARLY_ESCAPE_TTD turns, leave now: dig down, else teleport.
        # (2026-10-10, David: 'did you even fix the item stuff?') ESCDIAG: why a known escape isn't used -- every turn with
        # HP < 60%, a hostile adjacent and a known digging wand / teleport scroll or wand, log each gate's value
        if getattr(self, '_env_escdiag', False) and self.blstats.hitpoints * 10 < self.blstats.max_hitpoints * 6:
            try:
                _y, _x = self.blstats.y, self.blstats.x
                _adj = [m for m in self.get_visible_monsters() if utils.adjacent((m[1], m[2]), (_y, _x))]
                _esc = [i.object.name + ('/w' if i.category == nh.WAND_CLASS else '/s') for i in self.inventory.items
                        if i.is_unambiguous() and i.category in (nh.WAND_CLASS, nh.SCROLL_CLASS) and
                        i.object.name in ('digging', 'teleportation') and
                        not (i.category == nh.WAND_CLASS and (self.inventory.is_known_empty(i) or i.comment == 'EMPT'))]
                if _adj and _esc and getattr(self, '_escdiag_t', -1) != self.blstats.time:
                    self._escdiag_t = self.blstats.time
                    import escalation as _esc_mod
                    _dpt = sum(_esc_mod.their_dpt(m[3].mname, self.blstats.armor_class) for m in _adj)
                    try:
                        _lose = self.losing_fight()
                    except Exception:  # noqa: BLE001
                        _lose = None
                    self.log(f'ESCDIAG hp={self.blstats.hitpoints}/{self.blstats.max_hitpoints} esc={_esc} '
                             f'adj={[m[3].mname for m in _adj]} dpt={_dpt:.1f} crit={self._critically_low_hp()} '
                             f'cap={self.blstats.carrying_capacity} poly={poly_buffer} '
                             f'hp<75={self.blstats.hitpoints * 4 < self.blstats.max_hitpoints * 3} losing={_lose} '
                             f'ttd_ok={self.blstats.hitpoints < jf_config.EARLY_ESCAPE_TTD * _dpt} '
                             f'shop={bool(self.current_level().shop[_y, _x])} inst_ok={self._instant_escape_ok()} '
                             f'dig_ok={self._dig_down_possible()} tele_ok={self._teleport_possible()} '
                             f'lvl={self.current_level().key()} since_last={self.blstats.time - getattr(self, "_early_escape_turn", -99)}')
            except Exception as _e:  # noqa: BLE001
                self.log(f'ESCDIAG failed: {type(_e).__name__}: {_e}')
        from ..ranged_knowledge import recent as recent_zapper, lethal_ray_warning
        known_lethal_ray = lethal_ray_warning(self)
        if run_general and not self._critically_low_hp() and self.blstats.carrying_capacity < 4 and not poly_buffer and (self.blstats.hitpoints * 4 < self.blstats.max_hitpoints * 3 or
                                     known_lethal_ray or
                                     (self.losing_fight())) and not (self.character.prop.hallu and self.blstats.hitpoints * 2 >= self.blstats.max_hitpoints) and self.blstats.time - getattr(self, '_early_escape_turn', -99) > 20:   # hallucinated names: HP only
            try:
                import escalation
                y, x = self.blstats.y, self.blstats.x
                # (2026-10-09) ESCAPE_CROWD: count every hostile within 2 squares, not just adjacent ones -- 56 of the
                # disc111 deaths holding a known escape went from > 50% HP to dead within 30 turns, mostly in crowds
                # (ogre lord + mumak + rust monster, gremlin packs) that close in one or two at a time
                rad = 2
                adj = [m for m in self.get_visible_monsters()
                       if max(abs(m[1] - y), abs(m[2] - x)) <= rad and
                       not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
                dpt = sum(escalation.their_dpt(m[3].mname, self.blstats.armor_class) for m in adj)
            except Exception:  # noqa: BLE001
                adj, dpt = [], 0
            # Fainting: helpless for turns at a time, any attacker lands free hits (dev7 s20? 37602: Uruk-hai, 80 -> 9 HP
            # while Fainting, died holding a wand of digging and a teleport scroll)
            fainting = self.blstats.hunger_state >= Hunger.FAINTING
            zp = recent_zapper(self)
            if zp is not None and (zp[1] != 'death' or known_lethal_ray):
                near = [m for m in self.get_visible_monsters()
                        if m[3].mname == zp[0] and max(abs(m[1] - y), abs(m[2] - x)) <= 8]
                if near:
                    dpt += {'striking': 13, 'magic missile': 7, 'fire': 21, 'cold': 21, 'lightning': 21,
                            'sleep': 40, 'death': 999}[zp[1]]
                    adj = adj or near
            if adj and dpt > 0 and (fainting or self.blstats.hitpoints < jf_config.EARLY_ESCAPE_TTD * dpt or
                                    (self.losing_fight())) and \
                    not self.current_level().shop[y, x] and self._instant_escape_ok():
                items = list(self.inventory.items)
                dig = next((i for i in items if i.category == nh.WAND_CLASS and i.is_unambiguous() and
                            i.object.name == 'digging' and not self.inventory.is_known_empty(i) and
                            i.comment != 'EMPT'), None) if self._dig_down_possible() else None
                tele_ok = self._teleport_possible()
                scroll = next((i for i in items if i.category == nh.SCROLL_CLASS and i.is_unambiguous() and
                               i.object.name == 'teleportation'), None) if (tele_ok and can_read_scroll) else None
                twand = next((i for i in items if i.category == nh.WAND_CLASS and i.is_unambiguous() and
                              i.object.name == 'teleportation' and not self.inventory.is_known_empty(i) and
                              i.comment != 'EMPT'), None) if tele_ok else None
                if dig is not None:
                    gl_ = getattr(self, 'global_logic', None)
                    ms_name = getattr(getattr(gl_, 'milestone', None), 'name', '')
                    if ms_name == 'FIND_SOKOBAN' and self.current_level().dungeon_number == Level.DUNGEONS_OF_DOOM:
                        dt_dig = int(self.blstats.time) - int(getattr(self, '_last_dig_down_escape_t', -99))
                        if (dt_dig <= 10 or int(self.blstats.depth) >= 12) and (scroll is not None or twand is not None):
                            dig = None
                        elif dt_dig <= 3 and int(self.blstats.depth) >= 11:
                            dig = None
                        elif (int(self.blstats.depth) >= 11 and not fainting and self.blstats.hitpoints * 3 >= self.blstats.max_hitpoints and self.blstats.hitpoints >= 2.0 * dpt):
                            dig = None
                if dig is not None or scroll is not None or twand is not None:
                    yield True
                    self._early_escape_turn = self.blstats.time
                    if known_lethal_ray:
                        self.log('ZAPPER escape: remembered death-ray warning, without waiting for HP loss')
                    self.log(f'EARLY ESCAPE hp={self.blstats.hitpoints}/{self.blstats.max_hitpoints} dpt={dpt:.1f} '
                             f'adj={[m[3].mname for m in adj]}')
                    if dig is not None:
                        self._last_resort_dig_turn = self.blstats.time
                        self._last_dig_down_escape_t = int(self.blstats.time)
                        self.zap(dig, '>')
                        if 'too hard to dig' in (self.message or ''):
                            self.global_logic.dive.undiggable.add(self.current_level().key())
                    elif scroll is not None:
                        self.teleport_escape(scroll, scroll=True)
                    else:
                        self.teleport_escape(twand)
                    self.log(f'EARLY ESCAPE used {(dig or scroll or twand).text!r}: {(self.message or "")[:90]!r} '
                             f'now d{self.blstats.depth} ({self.blstats.y},{self.blstats.x})')
                    return
        # (2026-10-09, David: 'are you using any item strategy?!') HEAL_POTIONS: disc111 -- 49 of 396 bots died holding a
        # KNOWN potion of healing / extra healing and never drank one (0 emergency quaffs in 396 games). potion.c:
        # healing d(6+2*bcsign,4) (max HP +1 at full), extra 6d4/8d4, full 400; any BUC heals. Drink the best one when HP
        # < 1/3 with a hostile adjacent, or < 1/7 when the HP prayer isn't safe
        if run_general and not self.character.prop.polymorph:
            bl_ = self.blstats
            adj_ = [m for m in self.get_visible_monsters() if utils.adjacent((m[1], m[2]), (bl_.y, bl_.x)) and
                    not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
            low = bl_.hitpoints * 3 < bl_.max_hitpoints and adj_
            very_low = bl_.hitpoints * 7 < bl_.max_hitpoints and not self.is_safe_to_pray(500)
            zapper_low = False
            if bl_.hitpoints * 2 < bl_.max_hitpoints:
                zp_ = recent_zapper(self)
                if zp_ is not None and int(bl_.time) - zp_[2] <= 5 and zp_[1] != 'sleep':
                    zapper_low = any(
                        m[3].mname == zp_[0] and not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]
                        for m in self.get_visible_monsters()
                    )
            if low or very_low or zapper_low:
                order = {'full healing': 0, 'extra healing': 1, 'healing': 2}
                pots = sorted((i for i in flatten_items(self.inventory.items) if i.category == nh.POTION_CLASS and
                               i.is_unambiguous() and i.object.name in order),
                              key=lambda i: order[i.object.name])
                if pots and not (bl_.hitpoints * 7 < bl_.max_hitpoints and self.is_safe_to_pray(500)):
                    yield True
                    pot = self.inventory.move_to_inventory(pots[0])
                    self.log(f'HEAL quaffing {pot.text!r} at hp {bl_.hitpoints}/{bl_.max_hitpoints} adj={[m[3].mname for m in adj_]}')
                    self.inventory.quaff(pot)
                    self.log(f'HEAL result: {(self.message or "")[:80]!r} hp now {self.blstats.hitpoints}')
                    return
        if run_critical and self._critically_low_hp() and self.blstats.carrying_capacity < 4 and not poly_buffer:
            y, x = self.blstats.y, self.blstats.x
            adjacent = [m for m in self.get_visible_monsters() if utils.adjacent((m[1], m[2]), (y, x))]
            # LR_ELBERETH: with every monster close by respecting Elbereth, the Elbereth rest (below us) is the
            # safer answer: a scared monster doesn't melee, while a zap from the square erases it ('You feel
            # like a hypocrite') and an unknown ray can bounce back (base2-jf25 s1: a wand of cold at an adjacent
            # jackal at 2 HP; base2-public s3: zapped from a fresh Elbereth, then a potion of sickness killed
            # at 3 HP)
            # (bug fix 2026-09-29) at a hit or two from death, an instant escape beats Elbereth (engraving costs the turn and
            # monsters sometimes ignore it): b21_0 s43725 engraved at 2/79 HP carrying a wand of digging and was bitten
            # to death while engraving
            desperate = (self.blstats.hitpoints <= max(5, self.blstats.max_hitpoints // 10) or
                         (self.blstats.hunger_state >= Hunger.FAINTING)) and \
                self._instant_escape_ok()
            if adjacent and self.current_level().dungeon_number != 1 and not desperate:
                dive = self.global_logic.dive
                close = dive._near_hostiles(radius=3)
                engraving = (self.inventory.engraving_below_me or '').lower()
                if not any(dive._ignores_elbereth(m[3]) for m in close) and not self.character.prop.blind and (engraving == 'elbereth' or self.can_engrave()) and not self.elbereth_blocked():
                    adjacent = []
            from ..global_logic import Milestone
            cur_lv_lr = self.current_level()
            lr_soko_or_find = (
                (cur_lv_lr.key() == (Level.SOKOBAN, 1))
                or (cur_lv_lr.dungeon_number == Level.SOKOBAN
                         or (self.global_logic.milestone >= Milestone.FIND_SOKOBAN and self.blstats.depth >= 5))
            )
            ranged_lr = bool(
                lr_soko_or_find
                and not adjacent
                and self._hurt_recently(2)
                and (self.global_logic.dive.shot_recently() or recent_zapper(self) is not None)
            )
            p35_lof_lr = None
            if adjacent or ranged_lr or p35_lof_lr is not None:
                level = self.current_level()
                here = level.objects[y, x]
                # the stairs once: after that the same crowd followed us (an s9 rescue dive ping-ponged
                # down/retreat-up at 15 HP until it died, never trying its wands or potions)
                stairs_ok = self.blstats.time - self._last_resort_stairs_turn > 20
                dive = self.global_logic.dive
                # LAST_RESORT_DIG: a known wand of digging zapped down is a way out that also banks a level
                # (dig.c zap_dig: a hole at once where the floor can be dug; not on stairs, where the beam
                # bounces). ~12% of castle arrivals carried one, engrave-identified.
                if self._dig_down_possible():
                    wand = next((i for i in self.inventory.items if i.category == nh.WAND_CLASS and
                                 i.is_unambiguous() and i.object.name == 'digging' and
                                 not self.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
                    if wand is not None and self._last_resort_dig_turn != self.blstats.time:
                        yield True
                        self._last_resort_dig_turn = self.blstats.time
                        self.log(f'LAST RESORT: zapping {wand.text!r} down')
                        self.zap(wand, '>')
                        if 'too hard to dig' in (self.message or ''):
                            dive.undiggable.add(level.key())   # Mines' End, the Castle...: not again here
                        return
                if stairs_ok and here in G.STAIR_DOWN and level.dungeon_number != Level.SOKOBAN:
                    yield True
                    self.log('LAST RESORT: down the stairs')
                    self._last_resort_stairs_turn = self.blstats.time
                    dive._retreat_blocked_until = self.blstats.time + 20
                    self.move('>')
                    return
                # (not the Valley's '<': it leads to the castle's east edge, with no way back down to Gehennom)
                castle_key = dive.castle.castle_key
                if (stairs_ok and here in G.STAIR_UP and self.blstats.depth > 1 and level.dungeon_number != Level.SOKOBAN and not dive.in_valley() and not ((castle_key is not None and level.key() == castle_key))):
                    yield True
                    self.log('LAST RESORT: up the stairs')
                    self._last_resort_stairs_turn = self.blstats.time
                    self.move('<')
                    return
                # DESPERATE_PRAYER_GAP: a prayer that may come too soon beats dying. pray.c fixes critically low HP
                # while the timeout is <= 200; after a successful prayer it is rnz(350), which leaves ~62% of
                # prayers working 250 turns later and ~77% after 400 (the usual rule waits 500: ~87%). A failure
                # costs Luck -3 and an angry god -- about what dying here costs. In base/base2, 14 deaths came
                # 250-499 turns after a prayer that had worked, 7 of them with this last resort firing.
                # (only in the dive below Dlvl 4: the grind's jackals at low HP are usually beaten, and a failed
                # prayer there ruins the game; and only when Elbereth can't help: against trolls a 12-HP XL8 sat
                # it out on Elbereth in 8 of 10 harness games -- dive-mid-desperate, off arm)
                # (hurt while standing on Elbereth counts too: wands and breath ignore it -- base2-jf14 s12 read
                # five unknown scrolls at 4 HP while a bugbear zapped magic missiles, 364 turns after a prayer)
                elbereth_futile = ranged_lr or any(dive._ignores_elbereth(m[3]) for m in adjacent) or \
                    self.character.prop.blind or not self.can_engrave() or self.elbereth_blocked() or \
                    ((self.inventory.engraving_below_me or '').lower() == 'elbereth' and self._hurt_recently(2))
                # LR_TELEPORT (bug fix 2026-09-29): a known scroll of teleportation (read.c: a random spot on the level,
                # a level teleport if confused) or wand of teleportation zapped at ourselves (zap.c) leaves the crowd
                # behind; 40 of 216 rep deaths carried an identified scroll, several at < 10% HP for many turns.
                # Sokoban is a no-teleport level (the scroll only makes us feel disoriented).
                if self._teleport_possible():
                    scroll = next((i for i in self.inventory.items if i.category == nh.SCROLL_CLASS and
                                   i.is_unambiguous() and i.object.name == 'teleportation'), None) if can_read_scroll else None
                    wand = next((i for i in self.inventory.items if i.category == nh.WAND_CLASS and
                                 i.is_unambiguous() and i.object.name == 'teleportation' and
                                 not self.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
                    if (scroll is not None or wand is not None) and \
                            self.blstats.time - getattr(self, '_lr_teleport_turn', -99) > 2:
                        yield True
                        self._lr_teleport_turn = self.blstats.time
                        if scroll is not None:
                            self.log(f'LAST RESORT: reading {scroll.text!r}')
                            self.teleport_escape(scroll, scroll=True)
                        else:
                            self.log(f'LAST RESORT: zapping {wand.text!r} at ourselves')
                            self.teleport_escape(wand)
                        return
                if jf_config.DESPERATE_PRAYER_GAP and not self.prayer_failed and level.dungeon_number != 1 and \
                        ((dive.diving and self.blstats.depth >= 5) or lr_soko_or_find) and \
                        elbereth_futile and \
                        self.is_safe_to_pray(jf_config.DESPERATE_PRAYER_GAP):
                    yield True
                    gap = None if self.last_prayer_turn is None else self.blstats.time - self.last_prayer_turn
                    self.log(f'LAST RESORT: desperate prayer (gap {gap})')
                    self.pray()
                    return
                # top-level items only: a wand inside a bag has no inventory letter, and zapping one left the
                # 'What do you want to zap?' prompt looping at 9 HP until a goblin finished the XL6
                items = list(self.inventory.items)
                # in Minetown (or with the Watch in view) a ray or an area scroll can hit the Watch (a
                # scroll of earth dropped a boulder on a watch captain): only the potions, which touch us
                watch = (not adjacent) or combat.fight_heur.missiles_risk_the_watch(self)
                if adjacent:
                    _, my, mx, _, _ = adjacent[0]
                # (2026-10-10) an intact Elbereth that every adjacent monster respects is holding: no random zaps or
                # scrolls from it (hunt14 s10987: a stinking cloud read at 2 HP drove us off a working Elbereth)
                elb_holds = (
                    (self.inventory.engraving_below_me or '').lower() == 'elbereth' and not any(self.global_logic.dive._ignores_elbereth(m[3]) for m in self.get_visible_monsters()
                                if max(abs(m[1] - y), abs(m[2] - x)) <= 1)
                )
                if elb_holds:
                    watch = True   # suppresses the zap and read loops below; potions stay allowed
                p35_lof_ok = (
                    p35_lof_lr is not None
                    and not adjacent
                    and not combat.fight_heur.missiles_risk_the_watch(self)
                    and not (elb_holds and not self.global_logic.dive.shot_recently() and recent_zapper(self) is None)
                )
                if not watch or p35_lof_ok:
                    from ..combat.wand_safety import safe_striking_path, wand_affects_species
                    if adjacent:
                        try:
                            import escalation
                            lr_target = max(
                                adjacent,
                                key=lambda m: (
                                    bool(dive._melee_ignores_elbereth(m[3])),
                                    escalation.their_dpt(getattr(m[3], 'mname', ''), self.blstats.armor_class),
                                ),
                            )
                        except Exception:  # noqa: BLE001
                            lr_target = max(adjacent, key=lambda m: bool(dive._melee_ignores_elbereth(m[3])))
                        _, my, mx, lr_mon, _ = lr_target
                        dy_lr, dx_lr = int(my - y), int(mx - x)
                    else:
                        lr_target, dy_lr, dx_lr = p35_lof_lr
                        _, my, mx, lr_mon, _ = lr_target
                    in_soko_lr = level.dungeon_number == Level.SOKOBAN
                    safe_str_lr = (not in_soko_lr) or safe_striking_path(self, dy_lr, dx_lr)
                    lr_pref = ('death', 'cold', 'fire', 'lightning', 'magic missile', 'striking', 'sleep')
                    vis_lr = self.get_visible_monsters()
                    known_cands = []
                    for item in items:
                        if (item.category != nh.WAND_CLASS or self.inventory.is_known_empty(item)
                                or item.comment == 'EMPT'
                                or (callable(getattr(item, 'has_known_empty_charges', None))
                                    and item.has_known_empty_charges())):
                            continue
                        if item.is_unambiguous():
                            wname = item.object.name
                            if wname not in lr_pref:
                                continue
                            if not wand_affects_species(wname, lr_mon):
                                continue
                            if wname == 'striking' and not safe_str_lr:
                                continue
                            if not self.wand_ray_self_safe(item, wname, dy_lr, dx_lr, vis_lr):
                                continue
                            known_cands.append((lr_pref.index(wname), item))
                        elif item.objs and {o.name for o in item.objs} <= {'death', 'sleep'}:
                            if not (wand_affects_species('death', lr_mon) or wand_affects_species('sleep', lr_mon)):
                                continue
                            if not self.wand_ray_self_safe(item, 'death', dy_lr, dx_lr, vis_lr):
                                continue
                            known_cands.append((lr_pref.index('sleep'), item))
                    if known_cands:
                        known_cands.sort(key=lambda pair: pair[0])
                        chosen = known_cands[0][1]
                        yield True
                        self.log(f'LAST RESORT: zapping known {chosen.text!r} at {getattr(lr_mon, "mname", "?")}')
                        self.zap(chosen, self.calc_direction(y, x, y + dy_lr, x + dx_lr))
                        return
                if not adjacent and not ranged_lr:
                    yield False
                for item in items:
                    if item.category == nh.WAND_CLASS and not item.is_unambiguous() and not watch and \
                            not self.inventory.is_known_empty(item) and item.comment != 'EMPT':
                        if (item.objs and not any(o.name in self._LR_USEFUL_WANDS for o in item.objs)):
                            continue
                        # LR_WAND_ONCE: an attack wand names itself when zapped at a monster (zap.c learn_it),
                        # so one still unknown after a zap does nothing useful here -- a castle guard game zapped
                        # the same uranium wand 7 times at 2-3 HP and never reached its potions
                        if item.glyphs[0] in self._last_resort_zapped:
                            continue
                        yield True
                        self._last_resort_zapped.add(item.glyphs[0])
                        self.log(f'LAST RESORT: zapping unknown {item.text!r}')
                        self.zap(item, self.calc_direction(y, x, my, mx))
                        return
                for item in items:
                    if item.category == nh.POTION_CLASS and not item.is_unambiguous():
                        yield True
                        self.log(f'LAST RESORT: quaffing unknown {item.text!r}')
                        self.inventory.quaff(item)
                        return
                if can_read_scroll:
                    for item in items:
                        if item.category == nh.SCROLL_CLASS and not item.is_unambiguous() and not watch:
                            yield True
                            self.log(f'LAST RESORT: reading unknown {item.text!r}')
                            with self.atom_operation():
                                self.step(A.Command.READ)
                                self.type_text(self.inventory.items.get_letter(item))
                                self.finish_unplanned_scroll_read()
                            return

        # if self.inventory.engraving_below_me.lower() != 'elbereth' and self.can_engrave() and \
        #         (self.blstats.hitpoints < 1 / 5 * self.blstats.max_hitpoints or self.blstats.hitpoints < 5):
        #     yield True
        #     self.engrave('Elbereth')
        #     for _ in range(8):
        #         if self.inventory.engraving_below_me.lower() != 'elbereth':
        #             break
        #         self.direction('.')
        #     return

        yield False


    @utils.debug_log('were_unload')
    @Strategy.wrap
    def were_unload(self):
        """In a were form, drop what the form can't carry so we can eat (LYCAN_FIXES).

        polyself.c polymon() keeps the form for rn1(500, 500) turns unless its HP runs out, and weight_cap()
        scales with the form's corpse weight: a wererat (cwt 40) carries ~27, so the whole pack Overloads
        it ('You can't even move a handspan with this load!') and eat.c refuses to eat above Strained ('You
        can't do that while carrying so much stuff'). Public s4 (5 food items) and jf16 s11 starved that
        way. arrange_items() is off while polymorphed, so nothing is picked up again until we change back;
        then the usual pickup logic collects the pile."""
        # LYCAN_UNLOAD_ALWAYS: Overtaxed/Overloaded in a were form whatever the hunger: an Overloaded rat can't
        # move at all, and the bot's move attempts ('You collapse under your load') panicked for ~1100 turns
        # at one square until it died on Dlvl 2 (robustness, base3arm-jf25 s1: only Hungry, so no unload)
        if not self.character.prop.polymorph or self.blstats.carrying_capacity < 4:
            yield False
        food = self.edible_carried_food()
        keep = set(id(i) for i in food)
        to_drop = [item for item in self.inventory.items
                   if id(item) not in keep and item.can_be_dropped_from_inventory() and
                   item.category != nh.COIN_CLASS and
                   not (item.is_container() and any(id(i) in keep for i in flatten_items([item]))) and
                   # CASTLE_POLY: the wand of polymorph is our way over the castle moat (castle_power)
                   not ((item.is_wand() and item.is_unambiguous() and item.object.name == 'polymorph'))]
        if not to_drop:
            yield False
        # (bug fix 2026-09-30) a drop the game refuses (dev103 s21162: 'dropping 1 items' 7861x in 370 turns, 107k
        # steps): the same pack size after the last try -> leave it for 100 turns
        n_inv, t = len(self.inventory.items.all_items), self.blstats.time
        last = getattr(self, '_were_drop_last', None)
        if last is not None and last[0] == n_inv and t - last[1] < 100 and last[2] >= 2:
            yield False
        self._were_drop_last = (n_inv, t if last is None or last[0] != n_inv or t - last[1] >= 100 else last[1],
                                1 if last is None or last[0] != n_inv or t - last[1] >= 100 else last[2] + 1)
        yield True
        self.log(f'LYCAN were form Overloaded (hunger {self.blstats.hunger_state}): dropping {len(to_drop)} items')
        self.inventory.drop(to_drop, smart=False)
        # WERE_REFETCH: remember the pile; were_refetch walks back for it once we are ourselves again (the t35 loss of
        # LYCAN_UNLOAD_ALWAYS: a were form dropped all 20 items and never went back for them)
        self.__dict__.setdefault('_were_piles', []).append(
            (*self.current_level().key(), self.blstats.y, self.blstats.x, self.blstats.time))


    @utils.debug_log('were_refetch')
    @Strategy.wrap
    def were_refetch(self):
        piles = getattr(self, '_were_piles', [])
        if not piles or self.character.prop.polymorph:
            yield False
        # (2026-10-09, early_deaths.md C) never walk back for the pile with a hostile next to us: the refetch looped
        # ('Monster on a next tile') while a rothe hit the bot from 20 to 9 HP (edsm1 s10350); fight first.
        _refetch_rad = 1 if ((int(self.blstats.armor_class) >= 8 and self.blstats.hitpoints * 2 >= self.blstats.max_hitpoints)) else 2
        if self._mobile_hostile_adjacent(_refetch_rad):
            yield False
        if (self.blstats.hitpoints * 4 < self.blstats.max_hitpoints and self.hostile_near(4)):
            yield False
        cur_lv_wr = self.current_level()
        key = cur_lv_wr.key()
        dis = self.bfs()
        here = [
            p for p in piles
            if (p[0], p[1]) == key and dis[p[2], p[3]] != -1
            and not ((key[0] == Level.SOKOBAN and (self.glyphs[p[2], p[3]] in G.BOULDER or cur_lv_wr.objects[p[2], p[3]] in G.BOULDER)))
        ]
        if not here:
            _gr_lycan = False
            p35_poly = True
            need_gear = (
                int(self.blstats.armor_class) >= 6
                or self.inventory.items.main_hand is None
                or (getattr(self.inventory.items.main_hand, 'is_unambiguous', lambda: False)()
                    and getattr(getattr(self.inventory.items.main_hand, 'object', None), 'name', '') in ('knife', 'dagger', 'orcish dagger'))
            )
            max_lvl_delta = 4 if (p35_poly and need_gear) else 2
            max_xl_tries = 5 if (p35_poly and need_gear) else 3
            if (key[0] == Level.DUNGEONS_OF_DOOM and not self.hostile_near(3) and self.blstats.hitpoints * 2 >= self.blstats.max_hitpoints):
                tries_xl = self.__dict__.setdefault('_were_refetch_xl_tries', {})
                cands = [
                    p for p in reversed(piles)
                    if p[0] == Level.DUNGEONS_OF_DOOM and abs(p[1] - key[1]) <= max_lvl_delta
                    and tries_xl.get(p[:4], 0) < max_xl_tries
                ]
                for p in cands:
                    path = self.exploration.get_path_to_level(p[0], p[1])
                    if path:
                        yield True
                        tries_xl[p[:4]] = tries_xl.get(p[:4], 0) + 1
                        self.log(f'WERE refetch cross-level: heading from {key} to {(p[0], p[1])} for pile at {(p[2], p[3])}')
                        try:
                            self.exploration.follow_level_path_strategy(path, self.exploration.go_to_strategy).run()
                        except (AgentPanic, AssertionError):
                            pass
                        return
            yield False
        yield True
        pile = min(here, key=lambda p: dis[p[2], p[3]])
        dn, ln, y, x, t0 = pile
        self.log(f'WERE refetch: back to the pile at ({y}, {x}) dropped T{t0}')
        if (self.blstats.y, self.blstats.x) != (y, x):
            try:
                self.go_to(y, x)
            except (AgentPanic, AssertionError):
                if dn == Level.SOKOBAN and pile in piles:
                    piles.remove(pile)
                    return
                raise
            if (self.blstats.y, self.blstats.x) != (y, x):
                gf = self.__dict__.setdefault('_were_goto_fails', {})
                gf[pile[:4]] = gf.get(pile[:4], 0) + 1
                if gf[pile[:4]] >= 4 and pile in piles:
                    piles.remove(pile)
                return
        _gr_lycan = False
        p35_poly = True
        self.inventory.unreachable_items_until.pop((dn, ln, y, x), None)
        self.inventory.get_items_below_me()
        items = [
            i for i in self.inventory.items_below_me
            if not i.is_corpse() and i.shop_status not in (Item.FOR_SALE, Item.UNPAID)
        ]
        self.log(f'LYCAN back to normal: picking up the {len(items)} items dropped at t{t0}')
        if items:
            self.inventory.pickup(items)
        else:
            piles[:] = [p for p in piles if p[:4] != pile[:4]]
        if p35_poly:
            visits = self.__dict__.setdefault('_were_pile_visits', {})
            v_cnt = visits.get(pile[:4], 0) + 1
            visits[pile[:4]] = v_cnt
            self.inventory.get_items_below_me()
            rem_gear = [
                i for i in self.inventory.items_below_me
                if not i.is_corpse() and (i.is_armor() or i.is_weapon())
                and (i.shop_status not in (Item.FOR_SALE, Item.UNPAID))
            ]
            if (not rem_gear or v_cnt >= 3) and pile in piles:
                piles.remove(pile)
        elif pile in piles:
            piles.remove(pile)
        _soko_gear_rec = bool(dn == Level.SOKOBAN)
        if not self.character.prop.polymorph and (not self._mobile_hostile_adjacent(1) or p35_poly or _soko_gear_rec):
            try:
                if self.inventory.items.main_hand is None or _soko_gear_rec:
                    best_wep = self.inventory.get_best_melee_weapon()
                    if best_wep is not None and not best_wep.equipped and best_wep.status != Item.CURSED:
                        self.inventory.wield(best_wep)
                if not self._mobile_hostile_adjacent(1):
                    self.inventory.wear_best_stuff().run()
            except (AgentPanic, AssertionError):
                pass


    @utils.debug_log('naked_combat_recovery')
    @Strategy.wrap
    def naked_combat_recovery(self):
        """P30_NAKED_RECOVERY_V1: strictly when human, unarmed, and (AC>=9 or _were_piles) with a hostile within 2:
        (1) 1-turn wield(best_wep) from pack instead of punching with 1d2 fists;
        (2) when AC>=9 and a same-floor _were_piles tile is <=6 BFS steps away with safe HP, step/pick up/wield."""
        if self.character.prop.polymorph:
            yield False
        mh = self.inventory.items.main_hand
        weak_mh = (
            mh is not None and mh.is_unambiguous() and getattr(getattr(mh, 'object', None), 'name', '') in ('knife', 'dagger', 'orcish dagger')
        )
        if mh is not None and not weak_mh:
            yield False
        bl = self.blstats
        if self._critically_low_hp() or self.character.prop.blind or self.character.prop.stun or self.character.prop.confusion:
            yield False
        piles = getattr(self, '_were_piles', [])
        ac_naked = int(bl.armor_class) >= 9
        if not ac_naked:
            yield False
        if not self._mobile_hostile_adjacent(2):
            yield False
        # Avoid wielding into a floating eye stun-lock
        for _, my, mx, mon, _ in self.get_visible_monsters():
            if getattr(mon, 'mname', '') == 'floating eye' and max(abs(int(my) - bl.y), abs(int(mx) - bl.x)) <= 1:
                yield False
        # 1) Immediate 1-turn wield from pack if a non-cursed melee weapon is already carried
        best_wep = self.inventory.get_best_melee_weapon()
        if best_wep is not None and not best_wep.equipped and best_wep.status != Item.CURSED:
            if bl.time != getattr(self, '_p30_naked_wield_t', -1):
                yield True
                self._p30_naked_wield_t = int(bl.time)
                self.log(f'P30_NAKED_RECOVERY wield {best_wep.text} while unarmed (AC={bl.armor_class})')
                try:
                    self.inventory.wield(best_wep)
                except (AgentPanic, AssertionError):
                    pass
                return
        # 2) If naked (AC>=9) and a same-floor _were_piles tile is within <=6 BFS steps, fetch & wield safely
        if not ac_naked or not piles:
            yield False
        key = self.current_level().key()
        dis = self.bfs()
        here = [p for p in piles if (p[0], p[1]) == key and 0 <= dis[p[2], p[3]] <= 6]
        if not here:
            yield False
        # Safety gate: require HP > 2 * adjacent hostile dpt before walking to pile
        adj_dpt = 0.0
        try:
            import escalation as _esc
        except Exception:  # noqa: BLE001
            _esc = None
        for _, my, mx, mon, _ in self.get_visible_monsters():
            if self.monster_tracker.peaceful_monster_mask[my, mx]:
                continue
            if max(abs(int(my) - bl.y), abs(int(mx) - bl.x)) <= 1:
                adj_dpt += _esc.their_dpt(mon.mname, bl.armor_class) if _esc is not None else float(getattr(mon, 'difficulty', 2)) * 2.5
        if adj_dpt > 0 and bl.hitpoints <= 2.0 * adj_dpt:
            yield False
        pile = min(here, key=lambda p: dis[p[2], p[3]])
        dn, ln, py, px, t0 = pile
        if bl.time - getattr(self, '_p30_pile_try_t', -999) < 2:
            yield False
        yield True
        self._p30_pile_try_t = int(bl.time)
        self.log(f'P30_NAKED_RECOVERY fetching pile ({py},{px}) dist={dis[py, px]} (AC={bl.armor_class}, HP={bl.hitpoints}/{bl.max_hitpoints})')
        try:
            if (bl.y, bl.x) != (py, px):
                self.go_to(py, px, max_steps=1)
                return
            self.inventory.unreachable_items_until.pop((dn, ln, py, px), None)
            self.inventory.get_items_below_me()
            items = [
                i for i in self.inventory.items_below_me
                if not i.is_corpse() and i.shop_status not in (Item.FOR_SALE, Item.UNPAID)
            ]
            if items:
                self.inventory.pickup(items)
            if pile in piles:
                piles.remove(pile)
            bw = self.inventory.get_best_melee_weapon()
            if bw is not None and not bw.equipped and bw.status != Item.CURSED:
                self.inventory.wield(bw)
        except (AgentPanic, AssertionError):
            pass


    @utils.debug_log('cure_disease')
    @Strategy.wrap
    def cure_disease(self):
        if self.character.is_lycanthrope:
            # spring of wolfsbane
            for item in flatten_items(self.inventory.items):
                if item.objs[0].name == 'sprig of wolfsbane':
                    yield True
                    self.inventory.eat(item)
                    return

            # holy water
            for item in flatten_items(self.inventory.items):
                if item.objs[0].name == 'water' and item.status == Item.BLESSED:
                    yield True
                    self.inventory.quaff(item)
                    return

            # pray: lycanthropy is a nuisance, not an emergency -- wait for the gap where prayers fail ~1%
            # (at the old 500-turn gap rnz(350) leaves ~12% of these too soon)
            # pray.c fixes the worst trouble first: in a were form at <= 5 HP (or 1/7) that is TROUBLE_HIT
            # (7), above TROUBLE_LYCANTHROPE (6), and with Luck 0 only half the prayers fix more than one
            # trouble -- wait until the form's HP is back up, or it dies and we rehumanize
            if self.character.prop.polymorph and (self.blstats.hitpoints <= 5 or self.blstats.hitpoints * 7 <= self.blstats.max_hitpoints):
                yield False
            # Hungry (minor trouble, not fixed at Luck 0): a cure prayer now restarts the prayer timeout just
            # before the hunger runs out, so the next ~1000 turns are spent Weak/Fainting with no prayer (gc-lf2
            # public s4 cured at T10201 while Hungry, fainted at gap 445 among werejackals and died). Wait for
            # Weak: that hunger prayer fixes starvation and, half the time, the lycanthropy too (pray.c pleased)
            # (food or not: a lichen corpse let a Hungry cure prayer through at gap 1204 with ~120 nutrition
            # left; Weak 75 turns later, a Fainting hold until the 1400 gap, dead at XL 6 -- grind-food's
            # t2smoke public s0). The dive eats when Hungry, so there the cure may come early.
            # Not Hungry is no better: that prayer fixes no hunger either and restarts the timer, so with ~500
            # nutrition left the next hunger prayer comes after ~600+ turns of Fainting (grind-food). Only with
            # a food ration's worth carried is the early cure free.
            # (B9, disc16 s10259/s10265) the dive exception and the carried-food-only test let cure prayers through
            # that left <1000 turns of food: Weak with no prayer, fainted, dead. Pray only when the nutrition
            # estimate plus carried food lasts until the next prayer is safe (Weak below 50: eat.c newuhs).
            # (dev2 smoke: waiting while Not Hungry kept 2 games lycanthropic for 600+ turns -- rat form at 10 HP, pack
            # dropped, an HP prayer, dead as a rat. Wait only while Hungry: Weak is ~100 turns off (eat.c: 150 -> 50))
            if self.blstats.hunger_state == Hunger.HUNGRY:
                est = self.nutrition()
                if est is None:
                    est = 150 if self.blstats.hunger_state >= Hunger.HUNGRY else 500
                runway = est + self.inventory.carried_nutrition() - 50
                need_runway = jf_config.WEAK_PRAYER_GAP
                if runway < need_runway:
                    if self.__dict__.get('_lycan_wait_logged') != self.blstats.time // 500:
                        self._lycan_wait_logged = self.blstats.time // 500
                        self.log(f'LYCAN cure prayer waits: food runway {runway:.0f} < {need_runway} turns')
                    yield False
            cure_gap = (jf_config.WEAK_PRAYER_GAP)
            if self.is_safe_to_pray(cure_gap):
                yield True
                self.pray()
                return

        yield False
