"""Sokoban routing, budgets, and zoo/floor navigation strategies."""
import json
import os
import re

import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A

from .. import jf_config, objects as O, soko_solver, utils
from ..character import Character
from ..exceptions import AgentChangeStrategy, AgentFinished, AgentPanic
from ..glyph import G, Hunger, MON, SS
from ..item import Item, flatten_items
from ..level import Level
from ..milestone import Milestone
from ..strategy import Strategy


class SokobanNavMixin:
    def _soko_budget_expired(self, since):
        """(ours) JF_SOKO_IDLE_BUDGET: the solve budget counts idle turns only -- while boulders still move, keep
        solving (w4s 216 games: 16 hit the 8000-turn budget mid-solve, several on the top level, then spent
        3000-7000 turns failing to walk back out past their own boulders). Out after 2000 turns without a push
        (and the normal budget spent), or at 25000 total."""
        t = self.agent.blstats.time
        if self.agent.current_level().key() == (Level.SOKOBAN, 1):
            if callable(getattr(self.agent, '_soko_top_solved', None)) and self.agent._soko_top_solved():
                return False
            return t - since > 60000
        if getattr(self.agent.current_level(), 'dungeon_number', None) == Level.SOKOBAN:
            return t - since > 30000
        cap = int(os.environ.get("JF_SOKO_SOLVE_TURNS", 8000))
        # (2026-09-29) the top level holds the prize and comes last: 3 of 6 sok3 games that reached it quit on the budget.
        # There, allow SOKO_TOP_EXTRA more turns while pushes still happen (last push < 2000 turns ago)
        if self.agent.current_level().key() == (Level.SOKOBAN, 1) and (
                t - max(since, getattr(self, '_soko_last_push_t', since)) < 2000 or
                (self.agent._soko_top_solved())):
            cap += jf_config.SOKO_TOP_EXTRA
        return t - since > cap


    def _soko_budget_out(self):
        if not getattr(self, '_soko_budget_hit', False):
            self._soko_budget_hit = True
            self.agent.log(f'SOKO DROP {self.agent.current_level().key()} reason=solve budget')
        return True


    def _soko_return_check(self):
        """(ours) JF_SOKO_RETURN: Sokoban left unfinished (a dropped level, the solve budget) -> once, at XL
        JF_SOKO_RETURN_XL and no deeper than JF_SOKO_RETURN_MAXDL, stop the dive and go back to finish it
        (the top level's prize: an amulet of reflection or a bag of holding)."""
        if getattr(self, '_soko_returned', False):
            return
        if self.milestone < Milestone.FIND_MINES_END or \
                not (getattr(self, '_soko_dropped', None) or getattr(self, '_soko_budget_hit', False)):
            return
        bl = self.agent.blstats
        lv = self.agent.current_level()
        if bl.experience_level < int(os.environ.get("JF_SOKO_RETURN_XL", 12)) or \
                bl.depth > int(os.environ.get("JF_SOKO_RETURN_MAXDL", 16)) or \
                lv.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES) or self.dive.rescue:
            return
        self._soko_returned = True
        self.agent.log(f'SOKO RETURN at XL {bl.experience_level} Dlvl {bl.depth}: going back to finish Sokoban '
                       f'(dropped {sorted(getattr(self, "_soko_dropped", set()))})')
        self.milestone = Milestone.FIND_SOKOBAN
        self.dive.diving = False
        self._stall_anchor = None
        self._soko_stall_retries = 0
        self._soko_budget_hit = False
        for k in (Milestone.FIND_SOKOBAN, Milestone.SOLVE_SOKOBAN):
            self._milestone_since.pop(k, None)
        old_blocks = len(self.__dict__.get('_bh_block', {}))
        if old_blocks:
            self.agent.log(f'SOKO RETURN resets {old_blocks} old blocked-push ages and bounded shot budgets')
        for attr in ('_soko_push_tries', '_soko_waits', '_soko_lr_fails', '_bh_block', '_bh_zapped'):
            self.__dict__.pop(attr, None)
        # This is the single, bounded return with potentially new equipment.
        # Old wall-clock ages/shot budgets must not instantly abandon the same
        # push after thousands of turns elsewhere. Preserve peaceful refusals.
        self._bh_thrown = {k: v for k, v in self.__dict__.get('_bh_thrown', {}).items() if v >= 99}


    @utils.debug_log('soko_rocks')
    @Strategy.wrap
    def soko_rocks(self):
        """Pick only an approved underfoot fragment/projectile reserve; never detour."""
        agent = self.agent
        bl = agent.blstats
        inv = agent.inventory
        if bl.dungeon_number != Level.SOKOBAN or self.milestone > Milestone.SOLVE_SOKOBAN or (bl.hitpoints * 4 < bl.max_hitpoints * 3) or (bl.hunger_state > Hunger.HUNGRY) or bl.prop_mask or bl.carrying_capacity or agent.character.prop.polymorph or any(agent._observation['misc']):
            yield False
        below = inv.items_below_me or []
        rocks = [i for i in below if i.is_unambiguous() and
                 (i.object.name == 'rock' or (i.is_thrown_projectile())) and
                 i.shop_status == Item.NOT_SHOP and not inv.dropped_here(i)]
        if not rocks or any(i.category == nh.FOOD_CLASS and i.shop_status == Item.NOT_SHOP for i in below):
            yield False
        mt = agent.monster_tracker
        for y in range(max(0, int(bl.y)-1), min(agent.glyphs.shape[0], int(bl.y)+2)):
            for x in range(max(0, int(bl.x)-1), min(agent.glyphs.shape[1], int(bl.x)+2)):
                if mt.monster_mask[y, x] and not mt.peaceful_monster_mask[y, x]:
                    glyph = agent.glyphs[y, x]
                    if not MON.is_monster(glyph) or MON.permonst(glyph).mmove > 3:
                        yield False
        forced = [i for i in flatten_items(inv.items) if not inv._droppable(i)]
        free = [i for i in flatten_items(inv.items) if inv._droppable(i)]
        pool = free + rocks
        split = self.item_priority.split(pool, forced, agent.character.carrying_capacity)
        counts = split[None][len(free):]
        chosen = [(i, int(n)) for i, n in zip(rocks, counts) if n > 0]
        if not chosen:
            yield False
        rtries = self.__dict__.setdefault('_soko_rocks_tries', {})
        rk = (agent.current_level().key(), int(bl.y), int(bl.x))
        if rtries.get(rk, 0) >= 3:
            yield False
        yield True
        rtries[rk] = rtries.get(rk, 0) + 1
        agent.log(f'SOKO local ammo reserve: pickup {[(i.object.name, n) for i, n in chosen]} after food/gear priority')
        inv.pickup([i for i, _ in chosen], counts=[n for _, n in chosen])


    @utils.debug_log('soko_food')
    @Strategy.wrap
    def soko_food(self):
        """SOKO_GATHER: walk to and pick up non-corpse food lying in Sokoban (David: 'there's usually food in sok').
        Food only: the full gather_items (dev103) ping-ponged with the solver on soko1 for 1500 turns (s10324: off ->
        prize, on -> stall). Each square is tried at most twice."""
        agent = self.agent
        lv = agent.current_level()
        tries = self.__dict__.setdefault('_soko_food_tries', {})
        dis = agent.bfs()
        here = (int(agent.blstats.y), int(agent.blstats.x))
        holes = set(getattr(lv, 'soko_holes', ()) or ())
        cand = []
        for y, x in zip(*((lv.item_count != 0) & (dis >= 0) & ~lv.shop_interior).nonzero()):
            q = (int(y), int(x))
            if q in holes or tries.get((lv.key(), q), 0) >= 2 or int(agent.glyphs[q]) in G.BOULDER:
                continue
            if any(i.is_glob() for i in lv.items[q]):
                skipped = self.__dict__.setdefault('_soko_glob_skipped', set())
                if (lv.key(), q) not in skipped:
                    skipped.add((lv.key(), q))
                    agent.log(f'FOOD SAFETY skipping Sokoban glob at {q}: freshness unknown')
            if any(i.category == nh.FOOD_CLASS and i.objs and not i.is_glob() and 'corpse' not in i.objs[0].name and
                   not agent.inventory.dropped_here(i, q) for i in lv.items[q]):
                cand.append(q)
        if not cand:
            yield False
        yield True
        q = min(cand, key=lambda c: dis[c])
        tries[(lv.key(), q)] = tries.get((lv.key(), q), 0) + 1
        if q != here:
            agent.go_to(*q)
        if (int(agent.blstats.y), int(agent.blstats.x)) == q:
            food = [i for i in agent.inventory.items_below_me if i.category == nh.FOOD_CLASS and i.objs and
                    not i.is_glob() and 'corpse' not in i.objs[0].name]
            if food:
                agent.log(f'SOKO_GATHER picking up {[i.text for i in food]}')
                agent.inventory.pickup(food)
                tries[(lv.key(), q)] = 2


    @utils.debug_log('soko_blind_wait')
    @Strategy.wrap
    def soko_blind_wait(self):
        """SOKO_BLIND_WAIT (2026-09-30): blinded in Sokoban (not by our own blindfold) -- engrave Elbereth once on this
        square (engraving works blind; we just can't read it back) and wait the blindness out instead of fighting
        what we can't see. dbg149 s10347: a yellow light blinded it in the top-level zoo, it hit an unseen black
        pudding ('It divides as you hit it!') and fell 83 -> 34 HP in ten turns, then died."""
        agent = self.agent
        bl = agent.blstats
        yield False
        # only while nothing is hurting us: under attack (or below half HP) the fight / prayer / last resort decide --
        # dbg150 s10336 searched at 3 HP while a giant rat and a large kobold killed it
        hurt = agent._hurt_recently(2) if hasattr(agent, '_hurt_recently') else False
        if hurt or bl.hitpoints < 0.5 * bl.max_hitpoints or agent.hostile_near(1):
            yield False
        yield True
        here = (agent.current_level().key(), int(bl.y), int(bl.x))
        if getattr(self, '_blind_engraved', None) != here and agent.can_engrave():
            agent.log(f'SOKO_BLIND_WAIT blind at {here[1:]}, hp {bl.hitpoints}/{bl.max_hitpoints}: Elbereth, then waiting')
            self._blind_engraved = here
            try:
                agent.engrave('Elbereth')
            except (AgentPanic, AssertionError):
                agent.search()
            return
        agent.search(3)


    @utils.debug_log('soko_top_retreat')
    @Strategy.wrap
    def soko_top_retreat(self):
        """SOKO_TOP_RETREAT (see solve_sokoban_strategy): on the top level at low HP, down the stairs to the solved
        level below. A survival preempt beside retreat_upstairs: the fight logic runs before the solver at low HP
        (dbg137: the solver-side version never fired)."""
        agent = self.agent
        bl = agent.blstats
        lv0 = agent.current_level()
        lv0_key = lv0.key()
        in_lower_soko = (lv0_key[0] == Level.SOKOBAN and lv0_key[1] in (2, 3, 4))
        if self.milestone != Milestone.SOLVE_SOKOBAN or (lv0_key != (Level.SOKOBAN, 1) and not in_lower_soko):
            yield False
        if in_lower_soko:
            if (bl.time >= getattr(self, '_soko_stair_escape_until', -1)
                    and not agent.character.prop.polymorph
                    and bl.carrying_capacity < 4):
                from ..glyph.monflag import M2_STALK
                y0, x0 = int(bl.y), int(bl.x)
                vis_h = [m for m in agent.get_visible_monsters()
                         if not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
                near4 = [m for m in vis_h if max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 4]
                near3 = [m for m in near4 if max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 3]
                adj = [m for m in near3 if utils.adjacent((int(m[1]), int(m[2])), (y0, x0))]
                stalker_adj = any(getattr(m[3], 'mflags2', 0) & M2_STALK for m in adj)
                fast_adj = any(getattr(m[3], 'mmove', 12) > 12 for m in adj)
                post_hp_pray = (agent.last_prayer_turn is not None
                                and 0 <= int(bl.time) - int(agent.last_prayer_turn) <= 30
                                and bl.hitpoints * 10 < bl.max_hitpoints * 6)
                elb_futile = (any(self.dive._ignores_elbereth(m[3]) for m in near3)
                              or agent.character.prop.blind
                              or not agent.can_engrave()
                              or agent.elbereth_blocked())
                losing_futile = (agent.losing_fight() and elb_futile
                                 and bl.hitpoints * 2 < bl.max_hitpoints)
                if near4 and not stalker_adj and not fast_adj and (post_hp_pray or losing_futile):
                    dis = agent.bfs()
                    downs = [(int(y), int(x)) for y, x in zip(*utils.isin(lv0.objects, G.STAIR_DOWN).nonzero())
                             if 0 <= dis[y, x] <= 8]
                    if downs:
                        q = min(downs, key=lambda c: dis[c])
                        yield True
                        reason = 'post_pray' if post_hp_pray else 'losing_elb_futile'
                        agent.log(f'SOKO_LOWER_COMBAT stair escape on {lv0.key()} to {q} (dist={int(dis[q])}) '
                                  f'hp={bl.hitpoints}/{bl.max_hitpoints} reason={reason}')
                        try:
                            if (y0, x0) != q:
                                agent.go_to(*q)
                            if (int(agent.blstats.y), int(agent.blstats.x)) == q:
                                prev_dlev = int(lv0_key[1])
                                self._soko_stair_escape_until = int(agent.blstats.time) + 50
                                agent.move('>')
                                if prev_dlev < 4:
                                    self._soko_heal_below = agent.blstats.time
                                    self._soko_heal_below_lv = (Level.SOKOBAN, prev_dlev + 1)
                        except (AgentPanic, AssertionError):
                            agent.search()
                        return
            yield False
        if (bl.time >= getattr(self, '_soko_stair_escape_until', -1) and not agent.character.prop.polymorph and not agent.character.prop.blind and bl.carrying_capacity < 4 and lv0.objects[bl.y, bl.x] in G.STAIR_DOWN):
            # NetHack 3.6.7 mondata.c:930-945, dog.c:590: only adjacent M2_STALK followers
            # follow across stairs. Standing on > on 4:1 while losing or crowded by a cube
            # lets the hero reset onto the solved 4:2 floor instead of stepping into a corner.
            from ..glyph.monflag import M2_STALK
            y0, x0 = int(bl.y), int(bl.x)
            near2 = [m for m in agent.get_visible_monsters()
                     if max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 2
                     and not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
            adj = [m for m in near2 if utils.adjacent((int(m[1]), int(m[2])), (y0, x0))]
            stalker_adj = any(getattr(m[3], 'mflags2', 0) & M2_STALK for m in adj)
            cube_near = any(m[3].mname == 'gelatinous cube' for m in near2)
            cube_adj = any(m[3].mname == 'gelatinous cube' for m in adj)
            corner_pressure = cube_near and len(near2) >= 2 and (cube_adj or bl.hitpoints * 20 < bl.max_hitpoints * 17)
            if near2 and not stalker_adj and (agent.losing_fight() or corner_pressure):
                yield True
                self._soko_stair_escape_until = int(bl.time) + 50
                agent.log(f'SOKO_TOP_STAIR_ESCAPE descending > at {(y0, x0)} hp {bl.hitpoints}/{bl.max_hitpoints} '
                          f'near2={[m[3].mname for m in near2]}')
                try:
                    agent.move('>')
                    self._soko_heal_below = agent.blstats.time
                except (AgentPanic, AssertionError):
                    agent.search()
                return
        if (bl.time >= getattr(self, '_soko_stair_escape_until', -1) and not agent.character.prop.polymorph and not agent.character.prop.blind and bl.carrying_capacity < 4 and (not agent.is_safe_to_pray(500)
                     or (agent.losing_fight() and bl.hitpoints * 20 < bl.max_hitpoints * 11)) and (bl.hitpoints * 20 < bl.max_hitpoints * 17) and (agent.losing_fight() or bl.hitpoints * 20 < bl.max_hitpoints * 9)):
            from ..glyph.monflag import M2_STALK
            y0, x0 = int(bl.y), int(bl.x)
            vis_h = [m for m in agent.get_visible_monsters()
                     if not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
            adj = [m for m in vis_h if utils.adjacent((int(m[1]), int(m[2])), (y0, x0))]
            stalker_adj = any(getattr(m[3], 'mflags2', 0) & M2_STALK for m in adj)
            fast_adj = any(getattr(m[3], 'mmove', 12) > 12 for m in adj)
            fast_near = (
                (any(getattr(m[3], 'mmove', 12) > 12
                        and max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 4 for m in vis_h))
            )
            if vis_h and not stalker_adj and not fast_adj:
                dis = agent.bfs()
                max_d = 1 if fast_near else 12
                downs = [(int(y), int(x)) for y, x in zip(*utils.isin(lv0.objects, G.STAIR_DOWN).nonzero())
                         if 0 <= dis[y, x] <= max_d]
                if downs:
                    q = min(downs, key=lambda c: dis[c])
                    yield True
                    agent.log(f'SOKO_41_COMBAT stair escape to {q} (dist={int(dis[q])}) '
                              f'hp={bl.hitpoints}/{bl.max_hitpoints} no_pray=True')
                    try:
                        if (y0, x0) != q:
                            agent.go_to(*q)
                        if (int(agent.blstats.y), int(agent.blstats.x)) == q:
                            self._soko_stair_escape_until = int(agent.blstats.time) + 50
                            agent.move('>')
                            self._soko_heal_below = agent.blstats.time
                    except (AgentPanic, AssertionError):
                        agent.search()
                    return
        yield False
        no_pray = agent.last_prayer_turn is not None and bl.time - agent.last_prayer_turn < 1000
        if lv0.key() == (Level.SOKOBAN, 1) and \
                (bl.hitpoints < 0.4 * bl.max_hitpoints or (no_pray and bl.hitpoints < 0.55 * bl.max_hitpoints)):
            dis = agent.bfs()
            downs = [(int(y), int(x)) for y, x in zip(*utils.isin(lv0.objects, G.STAIR_DOWN).nonzero())
                     if 0 <= dis[y, x] <= 25]
            if downs:
                yield True
                q = min(downs, key=lambda c: dis[c])
                if getattr(self, '_top_retreat_logged', None) != bl.time // 100:
                    self._top_retreat_logged = bl.time // 100
                    agent.log(f'SOKO_TOP_RETREAT hp {bl.hitpoints}/{bl.max_hitpoints} (prayer used: {no_pray}): '
                              f'down to the solved level to heal')
                try:
                    if (bl.y, bl.x) != q:
                        agent.go_to(*q)
                    if (agent.blstats.y, agent.blstats.x) == q:
                        agent.move('>')
                        self._soko_heal_below = agent.blstats.time
                except (AgentPanic, AssertionError):
                    agent.search()
                return
        yield False


    @utils.debug_log('wear_soko_prize')
    @Strategy.wrap
    def wear_soko_prize(self):
        """(ours) The Sokoban prize is an amulet of reflection or a bag of holding (soko1-1/soko1-2), so an amulet
        verified by a reward-square pickup receipt is reflection: teach the item manager (like power.learn_wished) and put it
        on -- reflection stops the rays, breath and Medusa's gaze that kill this bot."""
        agent = self.agent
        level = agent.current_level()
        im = agent.inventory.item_manager
        refl = O.from_name('amulet of reflection')
        worn = any(i.category == nh.AMULET_CLASS and i.equipped for i in agent.inventory.items)
        evidence = getattr(agent, '_soko_prize_evidence', None)
        if evidence and evidence['kind'] == 'amulet of reflection':
            gl = evidence['glyph']
            if gl not in im.glyph_to_object and refl not in im.object_to_glyph:
                im.glyph_to_object[gl] = refl
                im.object_to_glyph[refl] = gl
                agent.inventory.items._previous_inv_strs = None
                agent.log(f'SOKO prize amulet (glyph {gl}) learned as reflection from pickup receipt')
        elif evidence and evidence['kind'] == 'bag of holding':
            item = next((i for i in agent.inventory.items if evidence['glyph'] in i.glyphs), None)
            if item is not None:
                agent._learn_prize_bag(item.text)
        prize = refl in im.object_to_glyph and next(
            (i for i in agent.inventory.items if i.category == nh.AMULET_CLASS and i.glyphs[0] == im.object_to_glyph[refl]
             and not i.equipped), None)
        if not prize or worn or agent.character.prop.polymorph:
            yield False
        yield True
        letter = agent.inventory.items.get_letter(prize)

        def gen():
            if 'What do you want to put on?' in agent.single_message:
                yield letter

        agent.step(A.Command.PUTON, gen())
        agent.log(f'SOKO wearing the prize amulet: {(agent.message or "")[:80]!r}')
        agent.inventory.items.update(force=True)


    def _soko_over_budget(self):
        """(ours) JF_SOKO_WAIT: the Sokoban time budget, checked where the solver starts (a global preempt that the
        tour's own milestone check never sees: one game sat 17,500 turns on the top level)."""
        since = self._milestone_since.setdefault(Milestone.SOLVE_SOKOBAN, self.agent.blstats.time)
        if not self._soko_budget_expired(since):
            return False
        self.agent.log(f'SOKO budget spent ({self.agent.blstats.time - since} turns): on to Mines\' End')
        self.milestone = Milestone.FIND_MINES_END
        self._stop_after_soko()
        return True


    def _soko_route_xp_blocked(self):
        """Existing native route eligibility; no extra BFS, commands or gate changes."""
        agent = self.agent
        _plan = None
        if (getattr(agent, 'prayer_failed', False) or _plan is not None and _plan.has_exited_grind() or self._mines_prog_active()):
            return False
        level = agent.current_level()
        overshot = level.dungeon_number == Level.DUNGEONS_OF_DOOM and self.oracle_level is not None and level.level_number > self.oracle_level[1] + 1
        _xl7_ok = bool(
            (_plan is not None and _plan.allows_xl7_exit())
        )
        _min_xl_soko = min(int(os.environ.get("JF_SOKO_MIN_XL", 0)), 7) if _xl7_ok else int(os.environ.get("JF_SOKO_MIN_XL", 0))
        return (agent.blstats.experience_level < _min_xl_soko
                and level.dungeon_number != Level.GNOMISH_MINES and not overshot)


    def _shared_search_budget_owned(self):
        return False


    @staticmethod
    def _soko_search_budget_cap():
        return int(os.environ.get("JF_SOKO_SEARCH_TURNS", 6000))


    def _shared_search_budget_expired(self):
        """Read-only route admission; clock creation belongs to selected execution."""
        if not self._shared_search_budget_owned() or not getattr(self, '_shared_soko_budget_started', False):
            return False
        since = self._milestone_since.get(Milestone.FIND_SOKOBAN)
        cap = self._soko_search_budget_cap()
        return bool(since is not None and cap and self.agent.blstats.time - since > cap)


    def _soko_search_budget_start(self):
        if self._shared_search_budget_owned():
            if not getattr(self, '_shared_soko_budget_started', False) and self._soko_route_xp_blocked():
                self._milestone_since.pop(Milestone.FIND_SOKOBAN, None)
                if not getattr(self, '_shared_soko_budget_wait_logged', False):
                    self.agent.log('CALM_MILESTONE search_budget waiting_for_existing_route_xp_gate')
                    self._shared_soko_budget_wait_logged = True
                return None
            if not getattr(self, '_shared_soko_budget_started', False):
                self.agent.log('CALM_MILESTONE search_budget started_at_existing_route_xp_gate')
            self._shared_soko_budget_started = True
        return self._milestone_since.setdefault(Milestone.FIND_SOKOBAN, self.agent.blstats.time)


    @utils.debug_log('go_to_sokoban')
    @Strategy.wrap
    def go_to_sokoban(self):
        """(ours) JF_SOKO_NAV: a direct route to Sokoban for the FIND_SOKOBAN milestone, replacing the tour's level
        search. dungeon.def: 'CHAINBRANCH "Sokoban" "oracle" + (1, 0) up' -- the entrance is a second up staircase
        on the level right below the Oracle (entrance Dlvl 6-10).
          1. In the Mines: take the known up stairs, level by level, back to the main dungeon.
          2. Main dungeon above the entrance level: take the nearest known down stairs (no exhaustive exploration).
          3. On the entrance level: take an up staircase that does not lead back to the Oracle's level; while only
             the ordinary one is known, let exploration find the second one.
          4. Below it (overshot): go back up.
        Anything unknown (no stairs seen yet, Oracle not identified past Dlvl 10) falls back to normal exploration."""
        agent = self.agent
        level = agent.current_level()
        if self.milestone != Milestone.FIND_SOKOBAN or level.dungeon_number == Level.SOKOBAN or \
                agent.character.prop.polymorph:
            yield False
        if self._shared_search_budget_expired():
            yield False  # Defer to the existing tour cap/goal handoff, not another direct route.
        bl_ = agent.blstats
        if (bl_.hitpoints < 0.6 * bl_.max_hitpoints or
                                           bl_.time - getattr(agent, '_last_retreat_t', -999) < 100):
            # (2026-09-30) Luna autopsy q18esc s10302: retreat up at 19/79 HP, then this route took '>' straight back
            # down into the same monster -- 4 times, dead at 7 HP. Hurt or just retreated: no stairs, recover first
            yield False
        if self._soko_route_xp_blocked():
            yield False   # Existing XP gate, including Mines/overshoot exceptions.
        if self._doorstep_excal_active_now() or self._oracle_excal_hold_active():
            yield False   # Pause Sokoban entry while bounded Excalibur dip detour/hold is active.
        dis = agent.bfs()
        def reachable(glyphs):
            return [p for p in zip(*utils.isin(level.objects, glyphs).nonzero()) if dis[p] != -1]
        target, direction = None, None
        entry = (Level.DUNGEONS_OF_DOOM, self.oracle_level[1] + 1) if self.oracle_level is not None else None
        if level.dungeon_number == Level.GNOMISH_MINES:
            ups = reachable(G.STAIR_UP)
            target, direction, why = (ups, '<', 'leaving the Mines') if ups else (None, None, '')
        elif level.dungeon_number == Level.DUNGEONS_OF_DOOM:
            depth = level.level_number
            above = (Level.DUNGEONS_OF_DOOM, depth - 1)
            dest = lambda p: (level.stair_destination.get(p) or (None,))[0]
            all_ups = reachable(G.STAIR_UP)
            # an up staircase that does not lead to the level above is Sokoban's (the entrance level has two)
            soko_ups = [p for p in all_ups if dest(p) != above and (dest(p) is None or dest(p)[0] == Level.SOKOBAN)]
            since = self.__dict__.setdefault('_soko_lvl_since', {}).setdefault(level.key(), agent.blstats.time)
            if entry is not None:
                self._soko_d10_no_oracle = False
            elif depth >= 10:
                self._soko_d10_no_oracle = True
            if (entry is not None and level.key() == entry) or (len(all_ups) >= 2 and soko_ups):
                target, direction, why = (soko_ups, '<', 'taking the Sokoban stairs') if soko_ups else (None, None, '')
            elif (entry is not None and depth > entry[1]) or (entry is None and depth > 10):
                target, direction, why = (all_ups, '<', 'overshot, going back up') if all_ups else (None, None, '')
            elif (entry is None and getattr(self, '_soko_d10_no_oracle', False) and depth >= 5):
                # Reached Dlvl 10 without finding the Oracle (e.g. skipped 0:5-0:7 via trap door
                # or digging escape): never push '>' back down into a 0:9<->0:10 ping-pong loop.
                # Climb up if any shallower candidate level 0:5..0:(depth-1) was skipped; else let
                # normal exploration search the least-explored candidate level.
                lvl_since = self.__dict__.get('_soko_lvl_since', {})
                skipped_above = any((Level.DUNGEONS_OF_DOOM, d) not in lvl_since for d in range(5, depth))
                if skipped_above and all_ups:
                    target, direction, why = (all_ups, '<', 'returning up for skipped Oracle candidate')
                else:
                    yield False
            elif depth < (entry[1] if entry is not None else 10):
                # never the Mines branch staircase (the Dlvl 2-4 branch level has two '>': ping-pong seen)
                downs = [p for p in reachable(G.STAIR_DOWN) if (dest(p) or (None,))[0] != Level.GNOMISH_MINES]
                elapsed = agent.blstats.time - since
                if entry is None and 5 <= depth and downs:
                    fast_done = self.__dict__.setdefault('_soko_fast_done', set())
                    if level.key() not in fast_done and elapsed < 650:
                        yield True
                        before_s = agent.step_count
                        did = agent.exploration.explore1(0).run()
                        if not did:
                            if agent.blstats.time - since < 450:
                                did = agent.exploration.explore1(-15).run()
                            if not did or agent.blstats.time - since >= 450:
                                fast_done.add(level.key())
                                agent.log(
                                    f'SOKO fast candidate advance on {level.key()}: '
                                    f'elapsed={agent.blstats.time - since}; rooms/doors explored, descending'
                                )
                                if agent.step_count == before_s:
                                    p = min(downs, key=lambda q: dis[q])
                                    try:
                                        if (agent.blstats.y, agent.blstats.x) != p:
                                            agent.go_to(*p)
                                        else:
                                            agent.move('>')
                                    except (AgentPanic, AssertionError):
                                        agent.search()
                        return
                        yield False
                elif entry is None and 5 <= depth and elapsed < int(jf_config.SOKO_ORACLE_EXPLORE_TURNS):
                    # Oracle not identified yet: explore THIS candidate level a while (her room, fountains). (bug fix
                    # 2026-09-29) yielding False handed control to go_to_least_explored_level, which climbed back to the
                    # level above, where this strategy sent us down again: sok3 s10012 ping-ponged Dlvl 7<->8 ~835 times
                    yield True
                    agent.exploration.explore1(None).run()
                    return
                    yield False
                elif (5 <= depth < 10 and not downs and self.__dict__.get('_soko_oracle_bounces_v2', {}).get((Level.DUNGEONS_OF_DOOM, depth - 1), (0, -999))[0] >= 3 and agent.blstats.time - self.__dict__.get('_soko_oracle_bounces_v2', {}).get((Level.DUNGEONS_OF_DOOM, depth - 1), (0, -999))[1] <= 50):
                    # Confirmed stair ping-pong (>=3 recent '>' descents from floor above with no '>' here,
                    # regardless of elapsed or whether Oracle is known yet): explore THIS floor (fixes s012).
                    yield True
                    before_s = agent.step_count
                    did = agent.exploration.explore1(None).run()
                    if not did and agent.step_count == before_s:
                        agent.search()
                    return
                elif (entry is None and 5 <= depth < 10 and not downs and (Level.DUNGEONS_OF_DOOM, depth - 1) in self.__dict__.get('_soko_fast_done', ()) and self.__dict__.get('_soko_oracle_bounces', {}).get((Level.DUNGEONS_OF_DOOM, depth - 1), (0, -999))[0] >= 3 and agent.blstats.time - self.__dict__.get('_soko_oracle_bounces', {}).get((Level.DUNGEONS_OF_DOOM, depth - 1), (0, -999))[1] <= 50 and elapsed < 2500):
                    # Confirmed Oracle stair ping-pong (>=3 recent '>' descents from fast_done floor above):
                    # explore THIS floor instead of yielding False back to go_to_least_explored_level (s975200078: 399x).
                    yield True
                    before_s = agent.step_count
                    did = agent.exploration.explore1(None).run()
                    if not did and agent.step_count == before_s:
                        agent.search()
                    return
                if (downs and 4 <= depth < 10):
                    bmap2 = self.__dict__.setdefault('_soko_oracle_bounces_v2', {})
                    cnt2, last_t2 = bmap2.get(level.key(), (0, -999))
                    if agent.blstats.time - last_t2 > 50:
                        cnt2 = 0
                    bmap2[level.key()] = (cnt2 + 1, int(agent.blstats.time))
                if (downs and entry is None and 5 <= depth < 10 and level.key() in self.__dict__.get('_soko_fast_done', ())):
                    bmap = self.__dict__.setdefault('_soko_oracle_bounces', {})
                    cnt_, last_t_ = bmap.get(level.key(), (0, -999))
                    if agent.blstats.time - last_t_ > 50:
                        cnt_ = 0
                    bmap[level.key()] = (cnt_ + 1, int(agent.blstats.time))
                target, direction, why = (downs, '>', 'heading down to the Oracle') if downs else (None, None, '')
                if downs and entry is None and depth >= 5:
                    logged = self.__dict__.setdefault('_soko_candidate_budget_logged', set())
                    if level.key() not in logged:
                        logged.add(level.key())
                        lim = 650
                        agent.log(f'SOKO candidate budget: limit={lim} '
                                  f'elapsed={agent.blstats.time - since}; known down stairs, Oracle unknown')
        if not target and level.dungeon_number in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES) and utils.isin(level.objects, G.STAIR_UP | G.STAIR_DOWN).any() and agent._last_turn - agent._allow_walking_through_traps_turn > 50:
            # (bug fix 2026-09-29) stairs known but cut off by known traps: the dive walks through them, the Sokoban route
            # didn't and explored instead (b22_1 s56668: ~10000 turns on Dlvl 4 until the search budget ran out)
            tries = self.__dict__.setdefault('_soko_trap_try', {})
            retry_gap = 300
            if agent.blstats.time - tries.get(level.key(), -10 ** 9) > retry_gap:
                tries[level.key()] = agent.blstats.time
                saved = agent._allow_walking_through_traps_turn
                agent._allow_walking_through_traps_turn = agent._last_turn
                agent.last_bfs_step = -1
                dis2 = agent.bfs()
                opened = [p for p in zip(*utils.isin(level.objects, G.STAIR_UP | G.STAIR_DOWN).nonzero())
                          if dis2[p] != -1 and dis[p] == -1]
                if opened:
                    agent.log(f'SOKO nav: stairs {opened[:2]} cut off by known traps: walking through them')
                else:
                    agent._allow_walking_through_traps_turn = saved   # traps aren't what hides the stairs
                agent.last_bfs_step = -1
        if not target:
            yield False           # nothing known to walk to: normal exploration finds it
        if (why.startswith('taking the Sokoban stairs') and not self.__dict__.get('_doorstep_excal_done', False) and self._try_start_doorstep_excal(level)):
            yield False           # Detour for Excalibur before climbing into 4:4 (0% churn on Has-Excal games)
        if self._mines_prog_active() and why.startswith('taking the Sokoban stairs'):
            mp = self._get_mines_prog()
            mp.note_soko_doorstep()
            if mp.needs_presoko_xl_prep():
                yield False       # Gain safe XL on D5-D8 before entering Sokoban 4:4
        if (self._mines_prog_active() and direction == '>'
                and level.dungeon_number == Level.DUNGEONS_OF_DOOM and level.level_number in (4, 5)):
            mp = self._get_mines_prog()
            mp.note_d5_hold()
            if mp.needs_d5_xl_prep():
                yield False       # Gain XL 6 on D4-D5 before plunging into D6-D9 hazards
        yield True
        y, x = min(target, key=lambda p: dis[p])
        if (agent.blstats.y, agent.blstats.x) != (y, x):
            agent.go_to(y, x)
            return
        if (why.startswith('taking the Sokoban stairs') and not self.__dict__.get('_doorstep_curse_unlock_done', False)):
            if int(agent.blstats.armor_class) <= 1:
                self._doorstep_curse_unlock_done = True
            else:
                from ..curse_unlock import find_cursed_armor_blocker, try_unlock_cursed_armor
                found_blk = find_cursed_armor_blocker(agent, min_ac_gain=3)
                if found_blk is None:
                    self._doorstep_curse_unlock_done = True
                elif not agent.hostile_near(3):
                    self._doorstep_curse_unlock_done = True
                    try_unlock_cursed_armor(agent, at_solved_41=False, min_ac_gain=3)
                    return
        if why == 'taking the Sokoban stairs':
            # (ours) no pet in Sokoban: dog.c keepdogs() takes along a pet adjacent when we change levels; in the
            # Sokoban corridors it stood behind the boulders we pushed ('You hear a monster behind the boulder', 9
            # of 11 soko29 level drops). Climb only when it is not next to us (after 60 turns: anyway)
            pets = [(int(py), int(px)) for py, px in zip(*utils.isin(agent.glyphs, G.PETS).nonzero())]
            near = [q for q in pets if max(abs(q[0] - agent.blstats.y), abs(q[1] - agent.blstats.x)) <= 1]
            waited = self.__dict__.setdefault('_soko_pet_wait', 0)
            if near and waited < 60:
                self._soko_pet_wait = waited + 1
                if waited == 0:
                    agent.log(f'SOKO no pet: waiting for the pet at {near[0]} to move off before climbing')
                agent.search()
                return
            if waited:
                agent.log(f'SOKO no pet: climbing after {waited} turns ({"pet adjacent" if near else "pet not adjacent"})')
            self._soko_pet_wait = 0
        agent.log(f'SOKO nav: {why} from {level.key()}')
        agent.move(direction)


    @utils.debug_log('climb_out_of_mines')
    @Strategy.wrap
    def climb_out_of_mines(self):
        """(ours) JF_SOKO_FIND: looking for Sokoban while still in the Gnomish Mines, take the known up staircase level
        by level back to the main dungeon (the tour's level search bounced between Mines 1-3 for thousands of turns)."""
        agent = self.agent
        level = agent.current_level()
        if self.milestone != Milestone.FIND_SOKOBAN or level.dungeon_number != Level.GNOMISH_MINES:
            yield False
        ups = list(zip(*utils.isin(level.objects, G.STAIR_UP).nonzero()))
        dis = agent.bfs()
        reach = [p for p in ups if dis[p] != -1]
        if getattr(self, '_climb_dbg', -1) != agent.blstats.time // 200:
            self._climb_dbg = agent.blstats.time // 200
            agent.log(f'SOKO climb check on {level.key()}: up stairs known {len(ups)}, reachable {len(reach)}')
        ups = reach
        if not ups:
            yield False           # not seen yet: normal exploration finds it
        yield True
        y, x = min(ups, key=lambda p: dis[p])
        if (agent.blstats.y, agent.blstats.x) != (y, x):
            agent.go_to(y, x)
            return
        agent.log(f'SOKO leaving the Mines by the up stairs on {level.key()}')
        agent.move('<')


    @utils.debug_log('peaceful_mines_fast_nav')
    @Strategy.wrap
    def peaceful_mines_fast_nav(self):
        """Fast navigation for peaceful Mines 1-2 gear-up (PreSokoMacroPlan / PRESOKO_MACRO_RL_V1):
        - On Dlvl 1-4: find the Mines branch '>' via bounded explore1(0) without wasting turns wall-searching.
        - Inside Mines: descend known '>' toward target floor; once finished/aborted, climb '<' back out."""
        _plan = None
        if not ((_plan is not None and _plan.uses_peaceful_mines())):
            yield False
        agent = self.agent
        if self.milestone != Milestone.BE_ON_FIRST_LEVEL or agent.character.prop.polymorph:
            yield False
        bl = agent.blstats
        if (bl.hitpoints < 0.6 * bl.max_hitpoints
                or bl.time - getattr(agent, '_last_retreat_t', -999) < 80
                or agent.hostile_near(3)):
            yield False

        level = agent.current_level()
        dis = agent.bfs()

        def reachable(glyphs):
            return [p for p in zip(*utils.isin(level.objects, glyphs).nonzero()) if dis[p] != -1]

        if _plan is not None and _plan.uses_peaceful_mines():
            mines_tgt = _plan.active_mines_target()
            _mines_climb_out = _plan.should_climb_out_of_mines()
        else:
            yield False
        if mines_tgt is None:
            if _mines_climb_out:
                ups = reachable(G.STAIR_UP)
                if ups:
                    yield True
                    y, x = min(ups, key=lambda p: dis[p])
                    if (bl.y, bl.x) != (y, x):
                        agent.go_to(y, x)
                    else:
                        agent.log(f'PEACEFUL_MINES fast-nav climbing out of {level.key()}')
                        agent.move('<')
                    return
            yield False

        if level.dungeon_number == Level.DUNGEONS_OF_DOOM:
            depth = level.level_number
            # Check all visited Dlvl 2-4 for a known or candidate Mines branch '>'
            branch_hit = None
            for d in (2, 3, 4):
                k = (Level.DUNGEONS_OF_DOOM, d)
                lv = agent.levels.get(k)
                if lv is None:
                    continue
                all_d = list(zip(*utils.isin(lv.objects, G.STAIR_DOWN).nonzero()))
                for p in all_d:
                    dest = (lv.stair_destination.get(p) or (None,))[0]
                    if dest is not None and dest[0] == Level.GNOMISH_MINES:
                        branch_hit = (k, p)
                        break
                if branch_hit is not None:
                    break
                if len(all_d) >= 2:
                    cands = [p for p in all_d if (lv.stair_destination.get(p) or (None,))[0] != (Level.DUNGEONS_OF_DOOM, d + 1)]
                    if cands:
                        branch_hit = (k, cands[0])
                        break

            if branch_hit is not None:
                bkey, bp = branch_hit
                if level.key() == bkey:
                    if dis[bp] != -1:
                        yield True
                        if (bl.y, bl.x) != bp:
                            agent.go_to(*bp)
                        else:
                            agent.log(f'PEACEFUL_MINES fast-nav entering Mines branch at {bp} on {bkey}')
                            agent.move('>')
                        return
                    yield False
                elif depth > bkey[1]:
                    ups = reachable(G.STAIR_UP)
                    if ups:
                        yield True
                        y, x = min(ups, key=lambda p: dis[p])
                        if (bl.y, bl.x) != (y, x):
                            agent.go_to(y, x)
                        else:
                            agent.move('<')
                        return
                    yield False
                else:
                    dest_fn = lambda p: (level.stair_destination.get(p) or (None,))[0]
                    downs = [p for p in reachable(G.STAIR_DOWN) if (dest_fn(p) or (None,))[0] != Level.GNOMISH_MINES]
                    if downs:
                        yield True
                        y, x = min(downs, key=lambda p: dis[p])
                        if (bl.y, bl.x) != (y, x):
                            agent.go_to(y, x)
                        else:
                            agent.move('>')
                        return
                    yield False

            if depth > 4:
                ups = reachable(G.STAIR_UP)
                if ups:
                    yield True
                    y, x = min(ups, key=lambda p: dis[p])
                    if (bl.y, bl.x) != (y, x):
                        agent.go_to(y, x)
                    else:
                        agent.move('<')
                    return
                yield False

            if depth == 1:
                downs = reachable(G.STAIR_DOWN)
                if downs:
                    yield True
                    y, x = min(downs, key=lambda p: dis[p])
                    if (bl.y, bl.x) != (y, x):
                        agent.go_to(y, x)
                    else:
                        agent.move('>')
                    return
                yield False

            # Dlvl 2-4, no Mines branch seen yet: fast explore reachable rooms (no exhaustive wall search)
            d_since = self.__dict__.setdefault('_pmines_d_since', {}).setdefault(level.key(), int(bl.time))
            d_done = self.__dict__.setdefault('_pmines_d_done', set())
            if level.key() not in d_done and int(bl.time) - d_since < 250:
                yield True
                before = agent.step_count
                did = agent.exploration.explore1(0).run()
                if not did:
                    d_done.add(level.key())
                    if agent.step_count == before:
                        downs = reachable(G.STAIR_DOWN)
                        if depth < 4 and downs:
                            y, x = min(downs, key=lambda p: dis[p])
                            try:
                                if (bl.y, bl.x) != (y, x):
                                    agent.go_to(y, x)
                                else:
                                    agent.move('>')
                            except (AgentPanic, AssertionError):
                                agent.search()
                        else:
                            agent.search()
                return
            d_done.add(level.key())
            if depth < 4:
                downs = reachable(G.STAIR_DOWN)
                if downs:
                    yield True
                    y, x = min(downs, key=lambda p: dis[p])
                    if (bl.y, bl.x) != (y, x):
                        agent.go_to(y, x)
                    else:
                        agent.move('>')
                    return
            elif all((Level.DUNGEONS_OF_DOOM, dd) in d_done for dd in (2, 3, 4)):
                agent.log(f'PEACEFUL_MINES fast-nav: D2-D4 fast-explored with no branch found; aborting cleanly')
                self._peaceful_mines_done = True
                if _plan is not None:
                    _plan.mark_mines_done()
            yield False

        if level.dungeon_number == Level.GNOMISH_MINES:
            cur_d = level.level_number
            tgt_d = mines_tgt[1]
            if cur_d == tgt_d:
                yield False  # On target Mines / Minetown level: let normal tour exploration + shopping run
            if cur_d > tgt_d:
                ups = reachable(G.STAIR_UP)
                if ups:
                    yield True
                    y, x = min(ups, key=lambda p: dis[p])
                    if (bl.y, bl.x) != (y, x):
                        agent.go_to(y, x)
                    else:
                        agent.move('<')
                    return
                yield False
            downs = reachable(G.STAIR_DOWN)
            if downs:
                yield True
                y, x = min(downs, key=lambda p: dis[p])
                if (bl.y, bl.x) != (y, x):
                    agent.go_to(y, x)
                else:
                    agent.log(f'PEACEFUL_MINES fast-nav descending from {level.key()} toward {mines_tgt}')
                    agent.move('>')
                return
            yield True
            before = agent.step_count
            did = agent.exploration.explore1(0, kick_doors=False).run()
            if not did and agent.step_count == before:
                did = agent.exploration.explore1(None, kick_doors=False).run()
                if not did and agent.step_count == before:
                    agent.search()
            return
        yield False


    @utils.debug_log('soko_zoo_lcorner')
    @Strategy.wrap
    def soko_zoo_lcorner(self):
        """SOKO_ZOO_LCORNER_V1: After opening the solved 4:1 zoo gate, step 1 tile north into the
        blind L-corner (gate_y - 1, 50) in the 1-wide east corridor so zero zoo monsters have
        horizontal ray LOS and every mobile zoo monster enters 1-v-1 melee range one at a time.
        """
        agent = self.agent
        lv = agent.current_level()
        if (lv.key() != (Level.SOKOBAN, 1)
                or getattr(self, '_zoo_lcorner_done', False)
                or utils.any_in(lv.objects, G.TRAPS)):
            yield False
        tag = self.__dict__.get('_bh_tags', {}).get((Level.SOKOBAN, 1))
        gate = {'soko-4a': (16, 49), 'soko-4b': (15, 49)}.get(tag)
        if gate is None:
            yield False
        # Only activate once the zoo gate door has actually been seen AND is opened or broken
        gate_obj = int(lv.objects[gate])
        if gate_obj < 0 or gate_obj in G.DOOR_CLOSED or gate_obj in G.WALL:
            yield False
        if not getattr(agent, '_soko_top_solved', lambda: False)():
            yield False
        bl = agent.blstats
        if bl.hunger_state >= Hunger.WEAK or agent.character.prop.blind or agent.character.prop.polymorph:
            self._zoo_lcorner_done = True
            yield False
        gy, gx = gate
        hy, hx = int(bl.y), int(bl.x)
        lcorner = (gy - 1, 50)
        # Only hold L-corner while still in the east corridor right by the zoo gate
        if hx != 50 or not (gy - 2 <= hy <= gy + 1):
            if hx <= 48:
                self._zoo_lcorner_done = True
            yield False
        # If any hostile is already adjacent, yield False so fight2/item_use/elbereth destroys it 1-v-1
        if agent.hostile_near(1):
            self._zoo_lcorner_quiet = 0
            # Even better: if we're standing right at (gy, 50) with a monster in the doorway (gy, 49),
            # step 1 tile north to (gy - 1, 50) if unobstructed so we break ray LOS and pull it around the corner!
            if (hy, hx) == (gy, 50) and not agent.monster_tracker.monster_mask[lcorner] and lv.walkable[lcorner]:
                yield True
                self._zoo_lcorner_turns = getattr(self, '_zoo_lcorner_turns', 0) + 1
                agent.log(f'SOKO_ZOO_LCORNER_V1 pulling around blind L-corner {lcorner}')
                try:
                    agent.move(agent.calc_direction(hy, hx, lcorner[0], lcorner[1]))
                except (AgentPanic, AssertionError):
                    agent.search()
                return
            yield False
        turns = getattr(self, '_zoo_lcorner_turns', 0)
        quiet = getattr(self, '_zoo_lcorner_quiet', 0)
        if turns >= 200 or quiet >= 14:
            self._zoo_lcorner_done = True
            agent.log(f'SOKO_ZOO_LCORNER_V1 done (turns={turns}, quiet={quiet}) -> entering zoo')
            yield False
        if (hy, hx) != lcorner:
            if not agent.monster_tracker.monster_mask[lcorner] and lv.walkable[lcorner]:
                yield True
                self._zoo_lcorner_turns = turns + 1
                agent.log(f'SOKO_ZOO_LCORNER_V1 stepping to blind L-corner {lcorner}')
                try:
                    agent.go_to(*lcorner)
                except (AgentPanic, AssertionError):
                    agent.search()
                return
            yield False
        # Standing safely at blind L-corner (gy - 1, 50), no adjacent hostile yet: wait 1 turn for next zoo monster
        yield True
        self._zoo_lcorner_turns = turns + 1
        self._zoo_lcorner_quiet = quiet + 1
        agent.search()


    def _soko_stall_dig(self):
        """(ours) JF_SOKO_STALL_DIG (David's idea): a FIND_SOKOBAN stall above or on the entrance level (the
        Oracle's + 1) digs down one level -- even under JF_NO_DIG, this is strategic digging. On the entrance level
        the route then says 'overshot, going back up' and the '<' brings us back onto its '>', away from whatever
        held us (a '>' behind a secret door on Dlvl 2, a floating eye in a Dlvl 7 corridor). True if we dug through."""
        lv = self.agent.current_level()
        if lv.dungeon_number != Level.DUNGEONS_OF_DOOM:
            return False
        entry = self.oracle_level[1] + 1 if self.oracle_level is not None else 10
        if lv.level_number > entry:
            return False   # below the entrance: digging only takes us further away
        inv = self.agent.inventory.items
        tool = self.dive.best_digging_tool(inv)
        main = inv.main_hand
        if tool is None or (main is not None and main is not tool and main.status == Item.CURSED):
            if self.agent._dig_down_possible():
                # NetHack 3.6.7 dig.c:1442: a wand of digging zapped '>' digs down 1 level
                # even when a floating eye traps us in a dead-end corridor (978800038).
                dwand = next((i for i in inv if i.category == nh.WAND_CLASS and i.is_unambiguous()
                              and i.object.name == 'digging' and not self.agent.inventory.is_known_empty(i)
                              and i.comment != 'EMPT'), None)
                if dwand is not None:
                    key = lv.key()
                    self.agent.log(f'TOUR stalled in FIND_SOKOBAN on {key} (entrance Dlvl {entry}): '
                                   f'zapping {dwand.text!r} down')
                    try:
                        self.agent.zap(dwand, '>')
                    except (AgentPanic, AssertionError):
                        pass
                    if 'too hard to dig' in (self.agent.message or ''):
                        self.dive.undiggable.add(key)
                    if self.agent.current_level().key() != key:
                        self.agent.log(f'TOUR wand-dug through to {self.agent.current_level().key()}')
                        return True
            return False
        key = lv.key()
        self.agent.log(f'TOUR stalled in FIND_SOKOBAN on {key} (entrance Dlvl {entry}): digging down '
                       f'with {tool.text!r}')
        for _ in range(15):
            try:
                self.dive.dig_with_tool(tool)
            except AgentPanic:
                pass
            if self.agent.current_level().key() != key:
                self.agent.log(f'TOUR dug through to {self.agent.current_level().key()}')
                return True
            tool = self.dive.best_digging_tool(self.agent.inventory.items)
            if tool is None:
                break
        return False


    @utils.debug_log('soko_zoo_commander')
    @Strategy.wrap
    def soko_zoo_commander_step(self):
        """Bounded-menu Zoo Tactical Commander / Deterministic Zoo Planner on solved 4:1."""
        commander = getattr(self, '_soko_zoo_commander', None)
        if commander is None:
            from ..soko_zoo_commander import SokoZooCommander
            commander = SokoZooCommander(self.agent)
            self._soko_zoo_commander = commander
        hold_spec = commander.pending_hold_spec()
        if hold_spec is not None:
            yield True
            commander.execute(hold_spec)
            return
        mons = commander.should_consult()
        if not mons:
            yield False
        spec = commander.choose(mons)
        if spec is None:
            # Pure non-interference: fight_choke or transient API error yields False
            # so fight2's active generator is never preempted or reset.
            yield False
        yield True
        commander.execute(spec)
