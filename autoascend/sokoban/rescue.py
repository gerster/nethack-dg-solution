"""Sokoban drop elimination, 4:1 hole rescue, pit-walk, and breakthrough."""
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


class SokobanRescueMixin:
    def _soko_41_earth_scroll(self):
        agent = self.agent
        src = flatten_items(agent.inventory.items)
        return next((i for i in src
                     if i.category == nh.SCROLL_CLASS and i.is_unambiguous()
                     and i.object.name == 'earth' and i.shop_status == Item.NOT_SHOP
                     and i.count > 0), None)


    def _soko_41_earth_scroll_count(self):
        agent = self.agent
        src = flatten_items(agent.inventory.items)
        return sum(int(i.count) for i in src
                   if i.category == nh.SCROLL_CLASS and i.is_unambiguous()
                   and i.object.name == 'earth' and i.shop_status == Item.NOT_SHOP
                   and i.count > 0)


    def _soko_41_cut_hole_info(self, lv):
        """SOKO_41_HOLE_RESCUE_V1: admit rescue ONLY on a solved 4:1 board where a single
        monster-dug S_hole on the 1-wide east corridor (x=50) or zoo doorway (x=49) cuts off
        all unwalked prize closets, AND an exit-safe post-prize return method exists."""
        agent = self.agent
        bl = agent.blstats
        if lv.key() != (Level.SOKOBAN, 1):
            return None
        if (bl.hunger_state >= Hunger.WEAK or agent.character.prop.blind or agent.character.prop.hallu or agent.character.prop.polymorph):
            return None
        # Never incur -1 Luck while carrying an unidentified gray stone (potential luckstone),
        # unless already rescuing a 4:1 drop (matching SOKO_DROP_RESCUE_V3 dk4_is_top).
        try:
            agent._soko_terrain_refresh(lv, push_boundary=True)
        except (AgentPanic, AssertionError):
            pass
        oholes = self._soko_official_match(lv)[3]
        if oholes is None:
            return None
        traps = utils.isin(lv.objects, G.TRAPS)
        soko_holes = set(getattr(lv, 'soko_holes', ()))
        traps_set = {(int(y), int(x)) for y, x in zip(*traps.nonzero())}
        all_fillable = {q for q in (traps_set | soko_holes)
                        if lv.objects[q] in self._SOKO_FILLABLE or q in soko_holes}
        extra = all_fillable - oholes
        # All official puzzle holes must already be filled for legacy east/doorway rescue,
        # OR under SOKO_NORTH_HOLE_AND_PRAY_ELB_V1 a single remaining deadlocked hole on 4:1
        # (including a sergeant-dug or 1-left hole on the 1-wide north corridor) may be rescued.
        oholes_open = any(traps[q] for q in oholes) or bool(soko_holes & oholes)
        cut_holes = [] if oholes_open else sorted(q for q in extra if q[1] in (49, 50) and 4 <= q[0] <= 19)
        north_mode = False
        need_scrolls = 1
        if len(cut_holes) == 1:
            hole = cut_holes[0]
        elif len(all_fillable) == 1:
            h0 = next(iter(all_fillable))
            hy0, hx0 = h0
            hh, ww = lv.objects.shape
            is_north_corr = (
                1 <= hy0 <= 5 and 2 <= hx0 < ww
                and lv.objects[hy0 - 1, hx0] in G.WALL
                and lv.objects[hy0 + 1, hx0] in G.WALL
                and lv.objects[hy0, hx0 - 1] not in G.WALL
                and not traps[hy0, hx0 - 1]
            )
            if is_north_corr:
                # Check north corridor FIRST so soko-4a's final official hole at (4, 49)
                # stands at reachable (4, 48) instead of unreachable (4, 50) past the hole!
                hole = h0
                north_mode = True
            elif hx0 in (49, 50) and 4 <= hy0 <= 19:
                hole = h0
            elif (1 <= hy0 <= 6 and 2 <= hx0 < ww
                  and lv.objects[hy0 - 1, hx0] in G.WALL
                  and lv.objects[hy0 + 1, hx0] in G.WALL
                  and lv.objects[hy0, hx0 - 1] not in G.WALL
                  and not traps[hy0, hx0 - 1]):
                hole = h0
                north_mode = True
            else:
                return None
        elif (len(all_fillable) == 2):
            h0, h1 = sorted(all_fillable)
            hy0, hx0 = h0
            hy1, hx1 = h1
            hh, ww = lv.objects.shape
            if (hy0 == hy1 and hx1 == hx0 + 1 and 1 <= hy0 <= 6 and 2 <= hx0 < ww - 1
                    and lv.objects[hy0 - 1, hx0] in G.WALL and lv.objects[hy0 + 1, hx0] in G.WALL
                    and lv.objects[hy1 - 1, hx1] in G.WALL and lv.objects[hy1 + 1, hx1] in G.WALL
                    and lv.objects[hy0, hx0 - 1] not in G.WALL and not traps[hy0, hx0 - 1]):
                hole = h0
                north_mode = True
                need_scrolls = 2
            else:
                return None
        else:
            if self._bt_pick() is not None or self._bt_strike() is not None:
                # General 0-1 BFS over fillable holes to find 1-2 corridor cut-holes separating
                # hero from any unwalked 4:1 prize closet, ignoring irrelevant puzzle-room holes.
                tag_v12 = self.__dict__.get('_bh_tags', {}).get(lv.key())
                prize_v12 = self._BT_PRIZE.get(tag_v12, [])
                walked_v12 = self.__dict__.get('_bh_prize_walked', set())
                left_v12 = {(row - 1, x) for (x, row) in prize_v12 if (x, row) not in walked_v12}
                if left_v12:
                    from collections import deque
                    walls_v12 = (utils.isin(lv.objects, G.WALL | G.BARS | G.DOOR_CLOSED)
                                 | utils.isin(agent.glyphs, G.WALL | G.BARS))
                    hh_v, ww_v = walls_v12.shape
                    start_v = (int(bl.y), int(bl.x))
                    dist_v = {start_v: 0}
                    prev_v = {start_v: None}
                    q_v = deque([start_v])
                    goal_v = None
                    while q_v:
                        cv = q_v.popleft()
                        if cv in left_v12:
                            goal_v = cv
                            break
                        d0v = dist_v[cv]
                        for dyv, dxv in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nyv, nxv = cv[0] + dyv, cv[1] + dxv
                            if not (0 <= nyv < hh_v and 0 <= nxv < ww_v) or walls_v12[nyv, nxv]:
                                continue
                            wv = 1 if (nyv, nxv) in all_fillable else 0
                            ndv = d0v + wv
                            if ndv > 2:
                                continue
                            nv = (nyv, nxv)
                            if ndv < dist_v.get(nv, 10**9):
                                dist_v[nv] = ndv
                                prev_v[nv] = cv
                                if wv == 0:
                                    q_v.appendleft(nv)
                                else:
                                    q_v.append(nv)
                    if goal_v is not None and dist_v[goal_v] in (1, 2):
                        # Reconstruct path start -> goal and pick the FIRST fillable hole on it.
                        path_v = []
                        cv = goal_v
                        while cv is not None:
                            path_v.append(cv)
                            cv = prev_v[cv]
                        path_v.reverse()
                        path_holes = [p for p in path_v if p in all_fillable]
                        if path_holes:
                            h0 = path_holes[0]
                            hy0, hx0 = h0
                            is_nc = (
                                1 <= hy0 <= 6 and 2 <= hx0 < ww_v
                                and lv.objects[hy0 - 1, hx0] in G.WALL
                                and lv.objects[hy0 + 1, hx0] in G.WALL
                                and lv.objects[hy0, hx0 - 1] not in G.WALL
                                and not traps[hy0, hx0 - 1]
                            )
                            if is_nc:
                                hole = h0
                                north_mode = True
                                need_scrolls = len(path_holes)
                            elif hx0 in (49, 50) and 4 <= hy0 <= 19:
                                hole = h0
                                north_mode = False
                                need_scrolls = len(path_holes)
                            else:
                                return None
                        else:
                            return None
                    else:
                        return None
                else:
                    return None
            else:
                return None
        if self._soko_bt_min_boulders() is not None:
            return None
        hy, hx = hole
        if north_mode:
            stance = (hy, hx - 1)
            step_dir = (0, 1)
        elif hx == 50:
            stance = (hy - 1, 50)
            step_dir = (1, 0)
        else:
            stance = (hy, 50)
            step_dir = (0, -1)
        if not (0 <= stance[0] < lv.objects.shape[0] and 0 <= stance[1] < lv.objects.shape[1]):
            return None
        if lv.objects[stance] in G.WALL or traps[stance]:
            return None
        if north_mode and int(agent.bfs()[stance]) < 0:
            return None
        # Mandatory exit-safety precondition so full games never softlock in the zoo.
        scroll = self._soko_41_earth_scroll()
        _inv_cut = flatten_items(agent.inventory.items)
        exit_mode = None
        if self._bt_pick() is not None:
            exit_mode = 'pick'
        elif any(i.is_wand() and i.is_unambiguous() and i.object.name == 'striking'
                 and i.status != Item.CURSED and not agent.inventory.is_known_empty(i)
                 and i.comment != 'EMPT' for i in _inv_cut):
            exit_mode = 'striking'
        elif any(q != hole and q[1] <= 48 for q in extra):
            exit_mode = 'zoo_hole'
        elif scroll is not None and scroll.status == Item.CURSED:
            exit_mode = 'cursed_earth'
        elif (not north_mode and hx == 49 and stance == (hy, 50) and hy >= 2 and lv.objects[hy - 1, 50] not in G.WALL):
            exit_mode = 'corridor_plug'
        elif (north_mode and need_scrolls == 1 and hx >= 4 and lv.objects[hy, hx - 2] not in G.WALL and lv.objects[hy, hx - 3] not in G.WALL and not self.soko_boulders()[hy, hx - 3]):
            # After reading scroll of earth at (hy, hx-1), the boulder on (hy, hx) plugs the hole
            # and the boulder on (hy, hx-2) can be pushed back west from (hy, hx-1) to exit!
            exit_mode = 'north_push_back'
        if exit_mode is None:
            return None
        if need_scrolls > 1 and exit_mode not in ('pick', 'striking', 'dig_wand'):
            return None
        have_scrolls = self._soko_41_earth_scroll_count()
        phase = 'plug' if have_scrolls >= need_scrolls else 'fetch_44'
        return dict(
            hole=hole, stance=stance, step_dir=step_dir, exit_mode=exit_mode,
            phase=phase, started=int(bl.time), tries=0, checked_cells=[],
            need_scrolls=need_scrolls,
        )


    def _soko_41_hole_rescue_should_act(self):
        job = getattr(self, '_soko_hole_rescue', None)
        if job is None:
            return False
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        max_dt_hr = 3500
        max_tries_hr = 1200
        if (lv.dungeon_number != Level.SOKOBAN
                or bl.time - job['started'] > max_dt_hr
                or job['tries'] > max_tries_hr):
            agent.log(f'SOKO_41_HOLE_RESCUE_V1 aborted (lv={lv.key()}, dt={bl.time - job["started"]}, tries={job["tries"]})')
            _ab_phase = job.get('phase')
            self._soko_hole_rescue = None
            _hr_aborts = int(getattr(self, '_soko_hole_rescue_aborts', 0)) + 1
            self._soko_hole_rescue_aborts = _hr_aborts
            if (not (self._soko_41_earth_scroll_count() >= 1)
                    or (_ab_phase == 'plug' or _hr_aborts >= 2)):
                self._soko_hole_rescue_failed = True
            return False
        if bl.hunger_state >= Hunger.WEAK:
            return False
        # Let combat clear nearby reachable monsters before reading earth on the target level.
        # For cut-hole plugs (e.g. 4:1 zoo doorway (15,49)/(16,49)), zoo monsters on the far side
        # of the cut hole are unreachable (bfs < 0) and must NOT veto plugging the hole (fixes
        # 1,200-try ping-pong aborts on s979000015, s979000016, s979000164, s979000182).
        tgt_lv = tuple(job.get('target_lv', (Level.SOKOBAN, 1)))
        if job['phase'] == 'plug' and lv.key() == tgt_lv:
            if job.get('mode') == 'open_room':
                if agent.hostile_near(3):
                    return False
                sy, sx = job['stance']
                if (int(bl.y), int(bl.x)) == (sy, sx):
                    h, w = agent.glyphs.shape
                    for yy in range(max(0, sy - 3), min(h, sy + 4)):
                        for xx in range(max(0, sx - 3), min(w, sx + 4)):
                            if (yy, xx) == (sy, sx):
                                continue
                            g = int(agent.glyphs[yy, xx])
                            if nh.glyph_is_monster(g) or g in G.INVISIBLE_MON:
                                return False
            else:
                if agent.hostile_near(1):
                    return False
                dis_hr = agent.bfs()
                y0_hr, x0_hr = int(bl.y), int(bl.x)
                for m_hr in agent.get_visible_monsters():
                    my_hr, mx_hr = int(m_hr[1]), int(m_hr[2])
                    if agent.monster_tracker.peaceful_monster_mask[my_hr, mx_hr]:
                        continue
                    if max(abs(my_hr - y0_hr), abs(mx_hr - x0_hr)) <= 3 and int(dis_hr[my_hr, mx_hr]) >= 0:
                        return False
                sy, sx = job['stance']
                if (y0_hr, x0_hr) == (sy, sx):
                    hole_hr = tuple(job['hole'])
                    g_h = int(agent.glyphs[hole_hr])
                    if nh.glyph_is_monster(g_h) or g_h in G.INVISIBLE_MON:
                        return False
        return True


    _SOKO_SAFE_CLEAR_PEACEFUL = frozenset({
        'dwarf', 'dwarf lord', 'dwarf king',
        'gnome', 'gnome lord', 'gnomish wizard', 'gnome king',
        'hobbit',
    })

    def _soko_safe_clear_peaceful(self, y, x):
        """NetHack 3.6.7 mon.c:2463-2516: attacking a peaceful non-human, non-unicorn, non-tame,
        non-shopkeeper/priest/guard nuisance blocker (dwarf/gnome/hobbit) incurs zero murder
        penalty and zero god anger (only adjalign(-5) and 50% Luck -1)."""
        agent = self.agent
        if not (0 <= y < agent.glyphs.shape[0] and 0 <= x < agent.glyphs.shape[1]):
            return False
        g = int(agent.glyphs[y, x])
        if g in G.PETS or not nh.glyph_is_monster(g):
            return False
        pm = MON.permonst(g)
        return getattr(pm, 'mname', '') in self._SOKO_SAFE_CLEAR_PEACEFUL

    def _soko_clear_peaceful_toward_stairs(self, lv, targets, job):
        """Clear or step back from a peaceful corridor blocker preventing Sokoban stair travel."""
        agent = self.agent
        bl = agent.blstats
        peaceful = getattr(agent.monster_tracker, 'peaceful_monster_mask', None)
        if peaceful is None or not peaceful.any() or not targets:
            return False
        y0, x0 = int(bl.y), int(bl.x)
        non_wall = ~utils.isin(lv.objects, G.WALL | G.BARS | G.TRAPS)
        boulders = (utils.isin(agent.glyphs, G.BOULDER) | utils.isin(lv.objects, G.BOULDER)
                    | self.soko_boulders())
        w_rel = (lv.walkable | peaceful | utils.isin(lv.objects, G.DOOR_CLOSED | G.STAIR_UP | G.STAIR_DOWN)) & non_wall & ~boulders
        wd_rel = w_rel & ~utils.isin(lv.objects, G.DOORS)
        dis2 = utils.bfs(y0, x0, walkable=w_rel, walkable_diagonally=wd_rel, can_squeeze=False)
        reach2 = [q for q in targets if dis2[q] != -1]
        if not reach2:
            return False
        ty, tx = min(reach2, key=lambda q: int(dis2[q]))
        path = [(ty, tx)]
        cy, cx = ty, tx
        while dis2[cy, cx] > 0:
            nxt = next(((ny, nx) for ny, nx in agent.neighbors(cy, cx, shuffle=False)
                        if dis2[ny, nx] == dis2[cy, cx] - 1), None)
            if nxt is None:
                return False
            path.append(nxt)
            cy, cx = nxt
        path = path[::-1]
        first = next((k for k, (py, px) in enumerate(path) if peaceful[py, px]), None)
        if first is None or first == 0:
            return False
        stand, (py, px) = path[first - 1], path[first]
        if stand != (y0, x0):
            if int(agent.bfs()[stand]) < 0:
                return False
            try:
                agent.go_to(*stand)
            except (AgentPanic, AssertionError):
                return False
            return True
        if job.get('pea_retreats', 0) < 2 and job.get('unreach', 0) < 25:
            # Give the peaceful blocker a chance to exit the corridor before force-clearing.
            dy_b, dx_b = y0 - py, x0 - px
            hh_, ww_ = lv.objects.shape
            for rdy, rdx in ((dy_b, dx_b), (-1, 0), (1, 0), (0, -1), (0, 1)):
                ry, rx = y0 + rdy, x0 + rdx
                if ((ry, rx) == (py, px) or not (0 <= ry < hh_ and 0 <= rx < ww_)
                        or not w_rel[ry, rx] or agent.monster_tracker.monster_mask[ry, rx]):
                    continue
                try:
                    agent.move(ry, rx)
                    job['pea_retreats'] = job.get('pea_retreats', 0) + 1
                    agent.search(4)
                    return True
                except (AgentPanic, AssertionError):
                    pass
        if (self._soko_safe_clear_peaceful(py, px)
                and bl.hitpoints * 2 >= bl.max_hitpoints
                and not agent.character.prop.polymorph):
            d_p = agent.calc_direction(y0, x0, py, px)
            agent.log(f'SOKO_41_HOLE_RESCUE_V1 clearing peaceful corridor blocker at {(py, px)} toward {(ty, tx)}')
            agent._luck_penalty_until = max(
                getattr(agent, '_luck_penalty_until', -1),
                (int(bl.time) // 600 + 1) * 600 + 2,
            )
            try:
                with agent.atom_operation():
                    agent.step(A.Command.FIGHT)
                    agent.direction(d_p)
                    if 'Really attack' in (agent.single_message or ''):
                        agent.type_text('y')
            except (AgentPanic, AssertionError):
                return False
            return True
        return False

    def _soko_41_hole_rescue_step(self):
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        job = self._soko_hole_rescue
        job['tries'] += 1

        def _abort(why):
            agent.log(f'SOKO_41_HOLE_RESCUE_V1 failed: {why}')
            self._soko_hole_rescue = None
            self._soko_hole_rescue_failed = True

        if job['phase'] == 'fetch_44':
            need_s = job.get('need_scrolls', 1)
            if self._soko_41_earth_scroll_count() >= need_s:
                job['phase'] = 'return_41'
                job['tries'] = 0
                return
            if lv.key() != (Level.SOKOBAN, 4):
                downs = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_DOWN).nonzero())]
                if not downs:
                    _abort(f'no down stairs on {lv.key()}')
                    return
                dis = agent.bfs()
                reach = [q for q in downs if dis[q] >= 0]
                if not reach:
                    job['unreach'] = job.get('unreach', 0) + 1
                    if job['unreach'] >= 3:
                        if job['unreach'] % 8 == 3:
                            # Clear stale monster-blocker cooldowns and out-of-view sessile memories on
                            # empty tiles so 100-turn cooldowns or drifted gelatinous cubes / floating eyes
                            # do not stall fetch_44 on 1-wide 4:3 corridors (s979000204, s979000234).
                            mm_u = agent.monster_tracker.monster_mask
                            fb_u = getattr(lv, 'forbidden_until', None)
                            if fb_u is not None:
                                fb_u[(fb_u > int(bl.time)) & ~mm_u] = 0
                            ses_u = getattr(lv, 'sessile', None)
                            if ses_u:
                                for sq_s in list(ses_u.keys()):
                                    if not mm_u[sq_s]:
                                        ses_u.pop(sq_s, None)
                            dis = agent.bfs()
                            reach = [q for q in downs if dis[q] >= 0]
                            if reach:
                                job['unreach'] = 0
                                target = min(reach, key=lambda q: int(dis[q]))
                                try:
                                    if (int(bl.y), int(bl.x)) != target:
                                        agent.go_to(*target)
                                    if (int(bl.y), int(bl.x)) == target:
                                        agent.move('>')
                                except (AgentPanic, AssertionError):
                                    agent.search()
                                return
                        if (agent._soko_break_boulder_toward_stairs(lv, downs)
                                or agent._soko_clear_monster_toward_stairs(lv, downs)
                                or (self._soko_clear_path_blocker(downs[0]))
                                or (job['unreach'] >= 6 and self._soko_clear_peaceful_toward_stairs(lv, downs, job))):
                            job['unreach'] = 0
                            return
                        # If still blocked after >=15 turns (e.g. floating eye in a 1-wide 4:3 choke with
                        # zero remaining ammo on s979000204), pull back into a wide room tile (deg >= 3)
                        # so the monster follows out of the choke and we can walk around it to '>'.
                        if job['unreach'] >= 15 and job.get('lure_tries', 0) < 3:
                            y0_l, x0_l = int(bl.y), int(bl.x)
                            vis_e = [
                                (int(m[1]), int(m[2])) for m in agent.get_visible_monsters()
                                if not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]
                            ]
                            if vis_e:
                                hh_l, ww_l = dis.shape
                                best_l = None
                                for ly_ in range(1, hh_l - 1):
                                    for lx_ in range(1, ww_l - 1):
                                        d_l = int(dis[ly_, lx_])
                                        if d_l < 2 or d_l > 14:
                                            continue
                                        deg_l = sum(
                                            1 for ddy_, ddx_ in ((-1, 0), (1, 0), (0, -1), (0, 1))
                                            if 0 <= ly_ + ddy_ < hh_l and 0 <= lx_ + ddx_ < ww_l
                                            and int(dis[ly_ + ddy_, lx_ + ddx_]) >= 0
                                        )
                                        if deg_l < 3:
                                            continue
                                        md_e = min(abs(ly_ - ey_) + abs(lx_ - ex_) for ey_, ex_ in vis_e)
                                        cand_l = (deg_l, min(md_e, 6), -d_l, ly_, lx_)
                                        if best_l is None or cand_l > best_l:
                                            best_l = cand_l
                                if best_l is not None:
                                    _, _, _, ly_, lx_ = best_l
                                    job['lure_tries'] = job.get('lure_tries', 0) + 1
                                    agent.log(
                                        f'SOKO_41_HOLE_RESCUE_V1 luring corridor blocker from {(y0_l, x0_l)} '
                                        f'to open tile {(ly_, lx_)} ({job["lure_tries"]}/3)'
                                    )
                                    try:
                                        agent.go_to(ly_, lx_)
                                        agent.search(12)
                                        job['unreach'] = 0
                                        return
                                    except (AgentPanic, AssertionError):
                                        pass
                    if ((lv.key() in (
                                ((Level.SOKOBAN, 1), (Level.SOKOBAN, 2), (Level.SOKOBAN, 3))
                            )) and job['unreach'] >= 4):
                        # NetHack 3.6.7 trap.c:458-489: a Sokoban hole on 4:2/4:3 drops directly
                        # to the next floor down toward 4:4 (fixes 975200018, 975200121).
                        holes_d = (
                            {(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.TRAPS).nonzero())}
                            | set(getattr(lv, 'soko_holes', ()))
                        )
                        best_h = None
                        hh_, ww_ = dis.shape
                        for hy_, hx_ in sorted(holes_d):
                            for ddy_, ddx_ in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                sy_, sx_ = hy_ + ddy_, hx_ + ddx_
                                if 0 <= sy_ < hh_ and 0 <= sx_ < ww_ and int(dis[sy_, sx_]) >= 0:
                                    cand_h = (int(dis[sy_, sx_]), sy_, sx_, hy_, hx_)
                                    if best_h is None or cand_h < best_h:
                                        best_h = cand_h
                        if best_h is not None:
                            _, sy_, sx_, hy_, hx_ = best_h
                            try:
                                if (int(bl.y), int(bl.x)) != (sy_, sx_):
                                    agent.go_to(sy_, sx_)
                                if (int(bl.y), int(bl.x)) == (sy_, sx_):
                                    agent.log(f'SOKO_41_HOLE_RESCUE_V1 fetch_44 dropping via Sokoban hole {(hy_, hx_)} on {lv.key()}')
                                    agent.direction(agent.calc_direction(sy_, sx_, hy_, hx_))
                                    job['unreach'] = 0
                            except (AgentPanic, AssertionError):
                                agent.search()
                            return
                    if job['unreach'] > 120:
                        _abort(f'down stairs unreachable on {lv.key()}')
                        return
                    agent.search()
                    return
                job['unreach'] = 0
                target = min(reach, key=lambda q: int(dis[q]))
                try:
                    if (int(bl.y), int(bl.x)) != target:
                        agent.go_to(*target)
                    if (int(bl.y), int(bl.x)) == target:
                        agent.move('>')
                except (AgentPanic, AssertionError):
                    agent.search()
                return
            # On 4:4: walk to untouched soko_fixed_items.EARTH_CELLS and validate via certificate().
            from ..soko_fixed_items import EARTH_CELLS, certificate
            from ..soko_maps import exact_wall_layout
            from ..item_id import learn_names
            walls = utils.isin(lv.objects, G.WALL)
            layout = exact_wall_layout(walls, 4)
            if layout not in EARTH_CELLS:
                _abort(f'unrecognized 4:4 layout {layout!r}')
                return
            ys, xs = walls.nonzero()
            offset = (int(ys.min()), int(xs.min()))
            cells = [(offset[0] + cy, offset[1] + cx) for cy, cx in EARTH_CELLS[layout]]
            todo = [c for c in cells if list(c) not in job['checked_cells']]
            if not todo:
                dis_e = agent.bfs()
                floor_e = None
                H_e, W_e = dis_e.shape
                for ey_ in range(H_e):
                    for ex_ in range(W_e):
                        if dis_e[ey_, ex_] < 0 or [ey_, ex_] in job['checked_cells']:
                            continue
                        cell_its = lv.items[ey_, ex_]
                        if cell_its and any(
                            it.category == nh.SCROLL_CLASS and it.is_unambiguous()
                            and it.object.name == 'earth' and it.shop_status == Item.NOT_SHOP
                            for it in cell_its
                        ):
                            cand_e = (int(dis_e[ey_, ex_]), ey_, ex_)
                            if floor_e is None or cand_e < floor_e:
                                floor_e = cand_e
                if floor_e is not None:
                    _, ey_, ex_ = floor_e
                    if (int(bl.y), int(bl.x)) != (ey_, ex_):
                        try:
                            agent.go_to(ey_, ex_)
                        except (AgentPanic, AssertionError):
                            agent.search()
                        return
                    try:
                        agent.inventory.get_items_below_me()
                        e_it = next((
                            it for it in (agent.inventory.items_below_me or [])
                            if it.category == nh.SCROLL_CLASS and it.is_unambiguous()
                            and it.object.name == 'earth' and it.shop_status == Item.NOT_SHOP
                        ), None)
                        if e_it is not None and agent.inventory.items.free_slots() >= 1:
                            with agent.inventory_transaction():
                                agent.inventory.pickup(e_it, 1)
                            agent.inventory.items.update(force=True)
                            if self._soko_41_earth_scroll_count() >= job.get('need_scrolls', 1):
                                job['phase'] = 'return_41'
                                job['tries'] = 0
                                agent.log(f'SOKO_41_HOLE_RESCUE_V1 recovered floor scroll of earth at {(ey_, ex_)} on 4:4')
                                return
                    except (AgentPanic, AssertionError):
                        pass
                    job['checked_cells'].append([ey_, ex_])
                    return
                _abort('no valid scroll of earth found on 4:4 EARTH_CELLS')
                return
            dis = agent.bfs()
            reach = [c for c in todo if dis[c] >= 0]
            if not reach:
                job['unreach'] = job.get('unreach', 0) + 1
                if job['unreach'] > 25:
                    _abort(f'4:4 EARTH_CELLS unreachable: {todo}')
                    return
                agent.search()
                return
            job['unreach'] = 0
            cell = min(reach, key=lambda c: int(dis[c]))
            if (int(bl.y), int(bl.x)) != cell:
                try:
                    agent.go_to(*cell)
                except (AgentPanic, AssertionError):
                    agent.search()
                return
            try:
                agent.inventory.get_items_below_me()
            except (AgentPanic, AssertionError):
                agent.search()
                return
            items = agent.inventory.items_below_me or []
            rows = [dict(category=i.category, glyphs=i.glyphs,
                         names=[o.name for o in i.objs]) for i in items]
            ev = certificate(layout, offset, cell, rows)
            if ev is None:
                job['checked_cells'].append(list(cell))
                agent.log(f'SOKO_41_HOLE_RESCUE_V1 4:4 {cell} did not certify as earth scroll')
                return
            scroll_item = next((i for i in items if i.category == nh.SCROLL_CLASS), None)
            if scroll_item is None:
                job['checked_cells'].append(list(cell))
                return
            if not (scroll_item.is_unambiguous() and scroll_item.object.name == 'earth'):
                learn_names(agent, scroll_item, ['earth'], 'source-bound 4:4 earth scroll for 4:1 cut-hole rescue')
            if agent.inventory.items.free_slots() < 1:
                _abort('no free inventory slot for scroll of earth')
                return
            try:
                with agent.inventory_transaction():
                    agent.inventory.pickup(scroll_item, 1)
                agent.inventory.items.update(force=True)
            except (AgentPanic, AssertionError) as e:
                _abort(f'pickup of 4:4 earth scroll failed: {e}')
                return
            job['checked_cells'].append(list(cell))
            need_s = job.get('need_scrolls', 1)
            have_s = self._soko_41_earth_scroll_count()
            if have_s >= need_s:
                tgt_lv = tuple(job.get('target_lv', (Level.SOKOBAN, 1)))
                agent.log(f'SOKO_41_HOLE_RESCUE_V1 acquired scroll of earth ({have_s}/{need_s}) at {cell} on 4:4; returning to {tgt_lv}')
                job['phase'] = 'return_41'
                job['tries'] = 0
            elif have_s > 0:
                agent.log(f'SOKO_41_HOLE_RESCUE_V1 acquired scroll of earth ({have_s}/{need_s}) at {cell} on 4:4; checking next cell')
            return

        tgt_lv = tuple(job.get('target_lv', (Level.SOKOBAN, 1)))
        if job['phase'] == 'return_41':
            if lv.key() == tgt_lv:
                job['phase'] = 'plug'
                job['tries'] = 0
                return
            ups = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP).nonzero())]
            if not ups:
                _abort(f'no up stairs on {lv.key()}')
                return
            dis = agent.bfs()
            reach = [q for q in ups if dis[q] >= 0]
            if not reach:
                job['unreach'] = job.get('unreach', 0) + 1
                if job['unreach'] >= 3:
                    if job['unreach'] % 8 == 3:
                        mm_u = agent.monster_tracker.monster_mask
                        fb_u = getattr(lv, 'forbidden_until', None)
                        if fb_u is not None:
                            fb_u[(fb_u > int(bl.time)) & ~mm_u] = 0
                        ses_u = getattr(lv, 'sessile', None)
                        if ses_u:
                            for sq_s in list(ses_u.keys()):
                                if not mm_u[sq_s]:
                                    ses_u.pop(sq_s, None)
                        dis = agent.bfs()
                    if (agent._soko_break_boulder_toward_stairs(lv, ups)
                            or agent._soko_clear_monster_toward_stairs(lv, ups)
                            or self._soko_clear_path_blocker(ups[0])
                            or (job['unreach'] >= 6 and self._soko_clear_peaceful_toward_stairs(lv, ups, job))):
                        job['unreach'] = 0
                        return
                max_unreach = 80
                if job['unreach'] > max_unreach:
                    if self._soko_41_earth_scroll_count() >= 1:
                        # Still holding scroll of earth: yield cleanly without blacklisting so
                        # normal solve_sokoban_strategy climbs < back to tgt_lv and resumes plug!
                        agent.log(f'SOKO_41_HOLE_RESCUE_V1 yielding on temporarily unreachable up stairs on {lv.key()} (still holding earth scroll)')
                        self._soko_hole_rescue = None
                        self.__dict__.get('_soko_earth_deadlock_used', set()).discard(tgt_lv)
                        _ec_y = self.__dict__.get('_soko_earth_deadlock_count', {})
                        if _ec_y.get(tgt_lv, 0) > 0:
                            _ec_y[tgt_lv] -= 1
                        return
                    _abort(f'up stairs unreachable on {lv.key()}')
                    return
                agent.search()
                return
            job['unreach'] = 0
            target = min(reach, key=lambda q: int(dis[q]))
            try:
                if (int(bl.y), int(bl.x)) != target:
                    agent.go_to(*target)
                if (int(bl.y), int(bl.x)) == target:
                    agent.move('<')
            except (AgentPanic, AssertionError):
                agent.search()
            return

        # phase == 'plug' on tgt_lv
        if lv.key() != tgt_lv:
            job['phase'] = 'return_41'
            return
        if job.get('mode') == 'open_room':
            stance = tuple(job['stance'])
            exit_dir = tuple(job['exit_dir'])
            scroll = self._soko_41_earth_scroll()
            if scroll is None:
                _abort('scroll of earth missing before open_room read')
                return
            if not any(x is scroll for x in agent.inventory.items):
                try:
                    scroll = agent.inventory.move_to_inventory(scroll)
                except (AgentPanic, AssertionError):
                    _abort('could not take scroll of earth out of bag')
                    return
            if bl.hitpoints < max(60, int(0.75 * bl.max_hitpoints)) and bl.hunger_state < Hunger.HUNGRY:
                agent.search(5)
                return
            if (int(bl.y), int(bl.x)) != stance:
                if int(agent.bfs()[stance]) < 0:
                    # Stance from before fetch_44 is now on the unreachable side of the level;
                    # dynamically recompute a reachable open-room stance on tgt_lv instead of dropping!
                    dis_r = agent.bfs()
                    H_r, W_r = lv.walkable.shape
                    bmap_r = self.soko_boulders()
                    blocked_r = (utils.isin(lv.objects, G.WALL | G.BARS | G.DOOR_CLOSED | G.STAIR_UP | G.STAIR_DOWN | G.TRAPS)
                                 | bmap_r)
                    best_o, best_rel = None, None
                    for cy_r in range(2, H_r - 2):
                        for cx_r in range(2, W_r - 2):
                            if dis_r[cy_r, cx_r] < 0 or blocked_r[cy_r, cx_r]:
                                continue
                            ed_r = None
                            for ddy_r, ddx_r in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                ny_r, nx_r = cy_r + ddy_r, cx_r + ddx_r
                                ey_r, ex_r = cy_r + 2 * ddy_r, cx_r + 2 * ddx_r
                                if (0 <= ey_r < H_r and 0 <= ex_r < W_r
                                        and lv.walkable[ny_r, nx_r] and not blocked_r[ny_r, nx_r]
                                        and lv.walkable[ey_r, ex_r] and not blocked_r[ey_r, ex_r]):
                                    ed_r = (ddy_r, ddx_r)
                                    break
                            if ed_r is None:
                                continue
                            if lv.walkable[cy_r - 1:cy_r + 2, cx_r - 1:cx_r + 2].all() and not blocked_r[cy_r - 1:cy_r + 2, cx_r - 1:cx_r + 2].any():
                                cand_o = (int(dis_r[cy_r, cx_r]), cy_r, cx_r, ed_r)
                                if best_o is None or cand_o < best_o:
                                    best_o = cand_o
                            else:
                                fnb_r = int((lv.walkable[cy_r - 1:cy_r + 2, cx_r - 1:cx_r + 2] & ~blocked_r[cy_r - 1:cy_r + 2, cx_r - 1:cx_r + 2]).sum()) - 1
                                if fnb_r >= 4:
                                    cand_rr = (-fnb_r, int(dis_r[cy_r, cx_r]), cy_r, cx_r, ed_r)
                                    if best_rel is None or cand_rr < best_rel:
                                        best_rel = cand_rr
                    if best_o is None and best_rel is not None:
                        best_o = (best_rel[1], best_rel[2], best_rel[3], best_rel[4])
                    if best_o is not None:
                        _, cy_r, cx_r, ed_r = best_o
                        stance = (cy_r, cx_r)
                        exit_dir = ed_r
                        job['stance'] = stance
                        job['exit_dir'] = exit_dir
                        job['unreach'] = 0
                        agent.log(f'SOKO_DROP_ELIM_V10 recomputed reachable open_room stance={stance} exit_dir={exit_dir} on {tgt_lv}')
                try:
                    agent.go_to(*stance)
                except (AgentPanic, AssertionError):
                    job['unreach'] = job.get('unreach', 0) + 1
                    if job['unreach'] > 25:
                        _abort(f'open_room stance {stance} unreachable')
                        return
                    agent.search()
                return
            letter = agent.inventory.items.get_letter(scroll)
            agent.log(f'SOKO_DROP_RESCUE_V3 reading {scroll.text!r} at open-room {stance} on {tgt_lv} (exit_dir={exit_dir})')
            lv.soko_earth = True
            _erc = self.__dict__.setdefault('_soko_earth_read_count', {})
            _erc[tgt_lv] = _erc.get(tgt_lv, 0) + 1
            agent.add_bad_luck(1, 'open-room earth deadlock rescue')
            agent._luck_penalty_until = max(
                getattr(agent, '_luck_penalty_until', -1),
                (int(bl.time) // 600 + 1) * 600 + 2,
            )
            try:
                with agent.atom_operation():
                    agent.step(A.Command.READ)
                    agent.type_text(letter)
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO_DROP_RESCUE_V3 read interrupted: {e}')
            agent.inventory.items.update(force=True)
            # Push 1 cardinal boulder outward along exit_dir so we step free of the 3x3 ring.
            dy, dx = exit_dir
            try:
                agent.direction(agent.calc_direction(stance[0], stance[1], stance[0] + dy, stance[1] + dx))
            except (AgentPanic, AssertionError):
                pass
            try:
                agent._soko_terrain_refresh(lv, push_boundary=True)
            except (AgentPanic, AssertionError):
                pass
            for attr in ('_recover_fail', '_endgame_giveup', '_bh_offtable'):
                self.__dict__.get(attr, set()).clear()
            self.__dict__.get('_endgame_plan', {}).clear()
            self.__dict__.setdefault('_soko_recover_mode', set()).add(tgt_lv)
            self._soko_hole_rescue = None
            return
        hole = tuple(job['hole'])
        stance = tuple(job['stance'])
        try:
            agent._soko_terrain_refresh(lv, push_boundary=True)
        except (AgentPanic, AssertionError):
            pass
        if lv.objects[hole] not in self._SOKO_FILLABLE and hole not in getattr(lv, 'soko_holes', ()):
            agent.log(f'SOKO_41_HOLE_RESCUE_V1 cut hole {hole} already gone; resuming 4:1')
            self._soko_hole_rescue = None
            return
        scroll = self._soko_41_earth_scroll()
        if scroll is None:
            if job.get('scroll_retries', 0) < 2:
                job['scroll_retries'] = job.get('scroll_retries', 0) + 1
                job['phase'] = 'fetch_44'
                job['tries'] = 0
                job['unreach'] = 0
                agent.log(
                    f'SOKO_41_HOLE_RESCUE_V1 scroll of earth missing before plug; '
                    f'fetching 2nd scroll from 4:4 (retry {job["scroll_retries"]}/2)'
                )
                return
            _abort('scroll of earth missing before plug')
            return
        if not any(x is scroll for x in agent.inventory.items):
            try:
                scroll = agent.inventory.move_to_inventory(scroll)
            except (AgentPanic, AssertionError):
                _abort('could not take scroll of earth out of bag before plug')
                return
        if bl.hitpoints < max(60, int(0.75 * bl.max_hitpoints)) and bl.hunger_state < Hunger.HUNGRY:
            agent.search(5)
            return
        if (int(bl.y), int(bl.x)) != stance:
            # If a boulder sits on stance (e.g. from an earlier cursed scroll of earth), break it first.
            if (agent.glyphs[stance] in G.BOULDER or self.soko_boulders()[stance]):
                if agent._soko_break_boulder_toward_stairs(lv, [stance]):
                    return
            # Atomic 1-step entry + immediate read when standing 1 orthogonal tile away from stance:
            # prevents outer fight2/soko_zoo_commander from yanking hero back north of the zoo doorway
            # before reading the scroll of earth (fixes s979000015, s979000016, s979000164).
            y0_p, x0_p = int(bl.y), int(bl.x)
            if (abs(y0_p - stance[0]) + abs(x0_p - stance[1]) == 1
                    and lv.walkable[stance]
                    and lv.objects[stance] not in (G.WALL | G.BARS | G.DOOR_CLOSED | G.TRAPS)
                    and agent.glyphs[stance] not in G.BOULDER
                    and not agent.monster_tracker.monster_mask[stance]
                    and not agent.hostile_near(1)):
                try:
                    with agent.atom_operation(allow_update=True):
                        agent.direction(agent.calc_direction(y0_p, x0_p, stance[0], stance[1]))
                        agent.update_state(allow_update=True, allow_callbacks=False)
                except (AgentPanic, AssertionError):
                    agent.search()
                    return
                if (int(agent.blstats.y), int(agent.blstats.x)) != stance:
                    return
                if agent.hostile_near(1) or agent.blstats.hitpoints < max(45, int(0.55 * agent.blstats.max_hitpoints)):
                    return
                agent.inventory.items.update(force=True)
                scroll = self._soko_41_earth_scroll()
                if scroll is None or not any(x is scroll for x in agent.inventory.items):
                    return
                bl = agent.blstats
            else:
                try:
                    agent.go_to(*stance)
                except (AgentPanic, AssertionError):
                    job['unreach'] = job.get('unreach', 0) + 1
                    if job['unreach'] % 5 == 1:
                        if (agent._soko_break_boulder_toward_stairs(lv, [stance])
                                or agent._soko_clear_monster_toward_stairs(lv, [stance])
                                or self._soko_clear_path_blocker(stance)):
                            return
                    agent.search()
                return
        letter = agent.inventory.items.get_letter(scroll)
        agent.log(f'SOKO_41_HOLE_RESCUE_V1 reading {scroll.text!r} at {stance} to plug {hole} '
                  f'(exit_mode={job["exit_mode"]})')
        lv.soko_earth = True
        agent.add_bad_luck(1, '4:1 cut-hole earth rescue')
        agent._luck_penalty_until = max(
            getattr(agent, '_luck_penalty_until', -1),
            (int(bl.time) // 600 + 1) * 600 + 2,
        )
        try:
            with agent.atom_operation():
                agent.step(A.Command.READ)
                agent.type_text(letter)
        except (AgentPanic, AssertionError) as e:
            agent.log(f'SOKO_41_HOLE_RESCUE_V1 read interrupted: {e}')
        agent.inventory.items.update(force=True)
        try:
            agent._soko_terrain_refresh(lv, push_boundary=True)
        except (AgentPanic, AssertionError):
            pass
        plugged = lv.objects[hole] not in self._SOKO_FILLABLE and hole not in getattr(lv, 'soko_holes', ())
        if plugged:
            dy, dx = job['step_dir']
            try:
                agent.direction(agent.calc_direction(stance[0], stance[1], stance[0] + dy, stance[1] + dx))
            except (AgentPanic, AssertionError):
                pass
            lv._soko_41_earth_exit_mode = job['exit_mode']
            agent.log(f'SOKO_41_HOLE_RESCUE_V1 plugged cut hole {hole}; stepping into zoo side')
            self._soko_hole_rescue = None
        else:
            # Cursed scroll dropped 1 boulder underfoot at stance (read.c:1683):
            # step opposite step_dir and push that boulder directly into hole (fixes s979000007).
            # If backed against a wall (e.g. (16,50) vs wall (16,51) in s979000237), fetch 2nd 4:4 scroll.
            dy, dx = job['step_dir']
            by, bx = (stance[0] - dy, stance[1] - dx)
            pushed_plug = False
            try:
                if (1 <= by < lv.objects.shape[0] and 1 <= bx < lv.objects.shape[1]
                        and lv.objects[by, bx] not in (G.WALL | G.BARS | G.DOOR_CLOSED | G.TRAPS)
                        and not agent.monster_tracker.monster_mask[by, bx]):
                    agent.direction(agent.calc_direction(stance[0], stance[1], by, bx))
                    if (int(agent.blstats.y), int(agent.blstats.x)) == (by, bx):
                        agent.direction(agent.calc_direction(by, bx, stance[0], stance[1]))
                        agent._soko_terrain_refresh(lv, push_boundary=True)
                        if lv.objects[hole] not in self._SOKO_FILLABLE and hole not in getattr(lv, 'soko_holes', ()):
                            pushed_plug = True
            except (AgentPanic, AssertionError):
                pass
            if pushed_plug:
                lv._soko_41_earth_exit_mode = job['exit_mode']
                agent.log(f'SOKO_41_HOLE_RESCUE_V1 plugged cut hole {hole} via cursed-earth 1-push!')
                self._soko_hole_rescue = None
            elif job.get('scroll_retries', 0) < 2:
                # Step off underfoot boulder to any adjacent free non-hole tile and fetch 2nd scroll from 4:4.
                cy_c, cx_c = int(agent.blstats.y), int(agent.blstats.x)
                if (cy_c, cx_c) == stance:
                    for ndy, ndx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ey, ex = stance[0] + ndy, stance[1] + ndx
                        if ((ey, ex) != hole and 0 <= ey < lv.objects.shape[0] and 0 <= ex < lv.objects.shape[1]
                                and lv.walkable[ey, ex]
                                and lv.objects[ey, ex] not in (G.WALL | G.BARS | G.TRAPS | G.DOOR_CLOSED)
                                and not agent.monster_tracker.monster_mask[ey, ex]):
                            try:
                                agent.direction(agent.calc_direction(cy_c, cx_c, ey, ex))
                                break
                            except (AgentPanic, AssertionError):
                                pass
                job['scroll_retries'] = job.get('scroll_retries', 0) + 1
                job['phase'] = 'fetch_44'
                job['tries'] = 0
                job['unreach'] = 0
                agent.log(
                    f'SOKO_41_HOLE_RESCUE_V1 hole {hole} still open after cursed earth; '
                    f'fetching 2nd scroll from 4:4 ({job["scroll_retries"]}/2)'
                )
            else:
                agent.log(f'SOKO_41_HOLE_RESCUE_V1 hole {hole} still open after read (cursed earth); handing to solver')
                self._soko_hole_rescue = None
                self._soko_hole_rescue_failed = True


    def _soko_41_exit_after_earth(self, exit_to):
        """Post-prize exit safety on 4:1 after SOKO_41_HOLE_RESCUE_V1 plugged a cut-vertex hole."""
        from collections import deque
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        here = (int(bl.y), int(bl.x))
        # 1) Prefer breaking <=2 corridor boulders with pick-axe/mattock (same pattern as _soko_pit_walk_break_step).
        pick = self._bt_pick()
        breaks_done = getattr(lv, '_soko_41_exit_breaks', 0)
        if pick is not None and breaks_done < 2 and bl.hunger_state < Hunger.WEAK:
            walls = utils.isin(lv.objects, G.WALL) | utils.isin(agent.glyphs, G.WALL) | \
                utils.isin(lv.objects, G.BARS) | utils.isin(agent.glyphs, G.BARS)
            boulders = utils.isin(agent.glyphs, G.BOULDER)
            holes = utils.isin(lv.objects, G.TRAPS)
            passable = ~walls & ~holes
            hh, ww = passable.shape
            dist = {here: 0}
            prev = {here: None}
            q = deque([here])
            goal = None
            while q:
                c = q.popleft()
                if c in exit_to:
                    goal = c
                    break
                d0 = dist[c]
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = c[0] + dy, c[1] + dx
                    if not (0 <= ny < hh and 0 <= nx < ww) or not passable[ny, nx]:
                        continue
                    w = 1 if boulders[ny, nx] else 0
                    nd = d0 + w
                    if nd > 2 - breaks_done:
                        continue
                    n = (ny, nx)
                    if nd < dist.get(n, 10**9):
                        dist[n] = nd
                        prev[n] = c
                        (q.appendleft if w == 0 else q.append)(n)
            if goal is not None and dist[goal] >= 1:
                c = goal
                while prev[c] != here:
                    c = prev[c]
                ny, nx = c
                if not boulders[ny, nx]:
                    agent.direction(agent.calc_direction(here[0], here[1], ny, nx))
                    return False
                if not any(x is pick for x in agent.inventory.items):
                    try:
                        pick = agent.inventory.move_to_inventory(pick)
                        agent.inventory.items.update(force=True)
                    except (AgentPanic, AssertionError):
                        return None
                shield = agent.inventory.items.off_hand
                if pick.object.name == 'dwarvish mattock' and shield is not None and shield.is_armor() and shield.equipped:
                    agent.inventory.takeoff(shield)
                    agent.inventory.items.update(force=True)
                    pick = self._bt_pick()
                    if pick is None:
                        return None
                d = agent.calc_direction(here[0], here[1], ny, nx)
                agent.log(f'SOKO_41_HOLE_RESCUE_V1 exit breaking boulder at {(ny, nx)} with {pick.object.name}')
                try:
                    with agent.atom_operation():
                        agent.step(A.Command.APPLY)
                        agent.type_text(agent.inventory.items.get_letter(pick))
                        for _ in range(4):
                            m = agent.single_message or ''
                            if 'In what direction do you want to dig' in m:
                                agent.direction(d)
                                break
                            if 'You are now wielding' in m or '--More--' in m or agent._observation['misc'][2]:
                                agent.type_text(' ')
                            else:
                                break
                except (AgentPanic, AssertionError):
                    pass
                if agent.glyphs[ny, nx] not in G.BOULDER:
                    lv._soko_41_exit_breaks = breaks_done + 1
                    agent.add_bad_luck(1, '4:1 earth exit boulder break')
                agent.inventory.items.update(force=True)
                try:
                    agent.wield_best_melee_weapon()
                except (AgentPanic, AssertionError):
                    pass
                return False
        # 2) Wand of digging downward to drop safely to 4:2.
        dig_w = next((i for i in agent.inventory.items if i.is_wand() and i.is_unambiguous()
                      and i.object.name == 'digging' and i.status != Item.CURSED
                      and not agent.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
        if dig_w is not None:
            agent.log('SOKO_41_HOLE_RESCUE_V1 exit zapping wand of digging downward to 4:2')
            try:
                agent.zap(dig_w, '>')
            except (AgentPanic, AssertionError):
                pass
            return False
        # 3) Existing zoo-side S_hole to drop safely to 4:2.
        traps = utils.isin(lv.objects, G.TRAPS)
        zoo_holes = [(int(y), int(x)) for y, x in zip(*traps.nonzero())
                     if x <= 48 and lv.objects[y, x] in self._SOKO_FILLABLE]
        if zoo_holes:
            dis = agent.bfs()
            for hy, hx in zoo_holes:
                for ny, nx in ((hy - 1, hx), (hy + 1, hx), (hy, hx - 1), (hy, hx + 1)):
                    if 0 <= ny < dis.shape[0] and 0 <= nx < dis.shape[1] and dis[ny, nx] >= 0:
                        if here != (ny, nx):
                            agent.go_to(ny, nx)
                        else:
                            agent.log(f'SOKO_41_HOLE_RESCUE_V1 exit stepping onto zoo hole {(hy, hx)} to 4:2')
                            agent.direction(agent.calc_direction(here[0], here[1], hy, hx))
                        return False
        return None


    def _soko_pinned_rescue_v3(self, tk, ax, ay, bx, by, tag, t, since, tcap, thrown, preparation):
        """SOKO_PINNED_RESCUE_V3: tiered last-resort rescue immediately before SOKO DROP on a
        300-turn pinned blocker. Zero change to non-drop games (only invoked at t - since > 300).

        Rung 0: Extend bounded throw budget if pack still holds real ammo/gem.
        Rung 1: Zero-walk, zero-Luck underfoot pickup of return-fire weapons/gems/ray-wands.
        Rung 2: Expanded floor scavenge (covered lv.items piles, gems, floor wands) via
                ObservedAmmoPreparation(last_resort=True), zero Luck cost.
        Rung 3: Fracture an immutable wall-corner spare boulder (1 Luck, pick/mattock/striking)
                to harvest rocks when 0 floor ammo/wands remain.
        """
        from ..soko_resource_preparation import _maps, corner_candidates, headroom
        agent = self.agent
        lv = agent.current_level()
        key = lv.key()
        zapped = self.__dict__.setdefault('_bh_zapped', {})
        zcap = 12

        # Rung 0: If throw cap (tcap) was reached while pack still holds real ammo/gem,
        # grant up to 2 bounded +12 throw extensions before scavenging or breaking boulders.
        ext = self.__dict__.setdefault('_soko_v3_ext', {})
        if thrown.get(tk, 0) >= tcap and ext.get(tk, 0) < 2:
            agent.inventory.items.update(force=True)
            has_real = (
                (not agent.character.prop.polymorph and agent.inventory.get_best_ranged_set()[1] is not None)
                or agent._feye_junk() is not None
                or any(
                    not i.equipped and i.objs and i.shop_status != Item.UNPAID
                    and i.category == nh.GEM_CLASS
                    and not any(o.name in ('luckstone', 'loadstone', 'touchstone') for o in i.objs)
                    and i.unit_weight(with_content=False) <= 15
                    for i in agent.inventory.items
                )
            )
            if has_real:
                ext[tk] = ext.get(tk, 0) + 1
                thrown[tk] = max(0, tcap - 12)
                agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): extending throw budget ({ext[tk]}/2) for remaining real ammo')
                return False

        # Rung 1: Zero-walk underfoot return-fire / wand / gem pickup (0 Luck).
        uf_tries = self.__dict__.setdefault('_soko_v3_underfoot', {})
        burden = int(agent.blstats.carrying_capacity)
        if (not agent.character.prop.blind and burden in (0, 1)
                and agent.inventory.items.free_slots() >= 1
                and headroom(agent, burden) >= 1
                and uf_tries.get(tk, 0) < 4):
            try:
                agent.inventory.get_items_below_me()
            except (AgentPanic, AssertionError):
                pass
            ok_rays = ('cold', 'fire', 'lightning', 'magic missile')
            best_uf = None
            for it in (agent.inventory.items_below_me or ()):
                if it.shop_status != Item.NOT_SHOP or not it.objs:
                    continue
                wt = max(1, int(it.unit_weight(with_content=False)))
                if headroom(agent, burden) < wt:
                    continue
                prio = None
                if (it.category == nh.WAND_CLASS
                        and not agent.inventory.is_known_empty(it)
                        and it.comment != 'EMPT'
                        and not (callable(getattr(it, 'has_known_empty_charges', None))
                                 and it.has_known_empty_charges())
                        and any(o.name in ok_rays for o in it.objs)):
                    prio = 0
                elif (it.category == nh.WEAPON_CLASS
                        and all(o.name not in ('pick-axe', 'dwarvish mattock') for o in it.objs)
                        and 'Mjollnir' not in (it.text or '')
                        and wt <= 60):
                    prio = 1
                elif (it.category == nh.GEM_CLASS
                        and not any(o.name in ('luckstone', 'loadstone', 'touchstone') for o in it.objs)
                        and wt <= 15):
                    prio = 2
                if prio is not None and (best_uf is None or prio < best_uf[0]):
                    best_uf = (prio, it, wt)
            if best_uf is not None:
                prio, it, wt = best_uf
                req = min(12, int(it.count), headroom(agent, burden) // wt)
                if req >= 1:
                    uf_tries[tk] = uf_tries.get(tk, 0) + 1
                    try:
                        with agent.inventory_transaction():
                            agent.inventory.pickup(it, req)
                        agent.inventory.items.update(force=True)
                    except (AgentPanic, AssertionError) as e:
                        agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): underfoot pickup failed: {e}')
                        return False
                    thrown[tk] = min(thrown.get(tk, 0), max(0, tcap - 12))
                    if prio == 0:
                        zapped[tk] = min(zapped.get(tk, 0), max(0, zcap - 4))
                    agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): underfoot pickup {req}x {it.text!r} ({uf_tries[tk]}/4)')
                    return False

        # Rung 2: Expanded floor scavenge (covered lv.items piles, gems, floor wands), 0 Luck.
        lr_trips = self.__dict__.setdefault('_soko_lr_scavenge_trips', {})
        lr_cap = 16
        if preparation is not None and lr_trips.get(tk, 0) < lr_cap:
            lr_burst = 24 if (key == (Level.SOKOBAN, 1)) else 12
            rem_budget = max(lr_burst, tcap - thrown.get(tk, 0))
            proposal = preparation.propose(
                (ay - 1, ax), (by - 1, bx),
                t - since, rem_budget,
                last_resort=True,
            )
            if proposal is not None:
                lr_trips[tk] = lr_trips.get(tk, 0) + 1
                thrown[tk] = min(thrown.get(tk, 0), max(0, tcap - lr_burst))
                if proposal.get('supply_name') == '__wand__':
                    zapped[tk] = min(zapped.get(tk, 0), max(0, zcap - 4))
                # Do not let intentional rescue walks trip BotHack's walked-back-40x off-table fallback.
                bh_back = self.__dict__.get('_bh_back')
                if bh_back:
                    for bk in [k for k in bh_back if k[0] == key]:
                        bh_back[bk] = 0
                agent.log(
                    f'SOKO_PINNED_RESCUE_V3 ({tag}): floor scavenge ({lr_trips[tk]}/{lr_cap}): '
                    f'fetching {proposal["supply_name"]} at {proposal["corner"]}'
                )
                if preparation.start(proposal):
                    preparation.advance()
                    return False

        # Rung 2.5 (SOKO_CROSS_FLOOR_AMMO_V1): When same-floor ammo is exhausted on 4:1-4:3,
        # descend '>' to already-visited lower Sokoban floors (4:2-4:4) for a burst of floor
        # weapons/projectiles/rocks/gems/ray-wands (0 Luck cost) before boulder-break or SOKO DROP.
        xf = self._soko_xfloor_ammo_start(tk, ax, ay, bx, by, tag, t, tcap, thrown)
        if xf is not None:
            return xf

        # Rung 3: Fracture an immutable wall-corner spare boulder for ~30 rocks (1 Luck).
        cf_tries = self.__dict__.setdefault('_soko_v3_corner_breaks', {})
        def _rung4_last_resort_junk():
            if agent.character.prop.polymorph:
                return None
            lr_j = self.__dict__.setdefault('_soko_v3_lr_junk', {})
            lr_max = 24
            if lr_j.get(tk, 0) >= lr_max or agent.hostile_near(1):
                return None
            agent.inventory.items.update(force=True)
            junk = self._soko_junk_throw_item(last_resort=True)
            if junk is None:
                r_db = self._soko_dig_break(ax, ay, bx, by, tag, last_resort=True)
                if r_db is not None:
                    return r_db
                return None
            stance_j = (int(ay - 1), int(ax))
            here_j = (int(agent.blstats.y), int(agent.blstats.x))
            if here_j != stance_j:
                if int(agent.bfs()[stance_j]) < 0:
                    return None
                try:
                    agent.go_to(*stance_j)
                except (AgentPanic, AssertionError):
                    agent.search()
                return False
            lr_j[tk] = lr_j.get(tk, 0) + 1
            d_j = agent.calc_direction(ay - 1, ax, by - 1, bx)
            agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): Rung 4 last-resort junk throw {junk.text!r} ({lr_j[tk]}/24)')
            try:
                agent.fire(junk, d_j)
            except (AgentPanic, AssertionError):
                agent.inventory.items.update(force=True)
            return False

        if cf_tries.get(tk, 0) >= 2:
            return _rung4_last_resort_junk()
        pinned_sq = (int(2 * by - ay - 1), int(2 * bx - ax))
        y0_, x0_ = int(agent.blstats.y), int(agent.blstats.x)
        hp_ok75 = agent.blstats.hitpoints * 4 >= agent.blstats.max_hitpoints * 3
        r3_hostile = any(
            max(abs(int(m[1]) - y0_), abs(int(m[2]) - x0_)) <= 3
            and (int(m[1]), int(m[2])) != pinned_sq
            and not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]
            and (
                getattr(m[3], 'mmove', 12) > 3
                or (
                    max(abs(int(m[1]) - y0_), abs(int(m[2]) - x0_)) <= 1
                    and not (hp_ok75 and (m[3].mname in self._SOKO_MELEE_OK or m[3].mname == 'brown pudding'))
                )
            )
            for m in agent.get_visible_monsters()
        )
        if (agent.blstats.hunger_state >= Hunger.WEAK
                or agent.blstats.hitpoints * 2 < agent.blstats.max_hitpoints
                or agent.hands_welded()
                or agent.character.prop.polymorph
                or agent.character.prop.blind
                or r3_hostile
                or burden not in (0, 1)
                or agent.inventory.items.free_slots() < 1
                or headroom(agent, burden) < 10
                or t < getattr(agent, '_luck_penalty_until', -1)):
            return _rung4_last_resort_junk()
        # Never incur Sokoban Luck penalty while carrying an unidentified gray stone (luckstone).
        if any(i.objs and any(o.name in ('luckstone', 'loadstone', 'touchstone', 'flint') for o in i.objs)
               and i.category == nh.GEM_CLASS
               and not (i.is_unambiguous() and i.object.name in ('touchstone', 'flint'))
               for i in agent.inventory.items):
            return _rung4_last_resort_junk()
        pick = None
        if not getattr(agent, '_pick_unusable', False):
            pick = next((i for i in agent.inventory.items if i.is_unambiguous()
                         and i.object.name == 'pick-axe' and i.status != Item.CURSED), None)
            if pick is None:
                cand_m = next((i for i in agent.inventory.items if i.is_unambiguous()
                               and i.object.name == 'dwarvish mattock' and i.status != Item.CURSED), None)
                shield = agent.inventory.items.off_hand
                if cand_m is not None and not (shield is not None and shield.is_armor() and shield.status == Item.CURSED):
                    pick = cand_m
        strike = None
        if pick is None:
            strike = next((i for i in agent.inventory.items if i.is_wand() and i.is_unambiguous()
                           and i.object.name == 'striking' and i.status != Item.CURSED
                           and not agent.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
        if pick is None and strike is None:
            return _rung4_last_resort_junk()
        holes_n = int(utils.isin(lv.objects, G.TRAPS).sum())
        boulders_n = int(self.soko_boulders().sum())
        if boulders_n - 1 < holes_n:
            return _rung4_last_resort_junk()
        from ..soko_maps import BOULDERS, HOLES
        hit = self._soko_official_match(lv)
        if hit[1] is not None and hit[0] in BOULDERS and not getattr(lv, 'soko_earth', False):
            real = BOULDERS[hit[0]] - (len(HOLES[hit[0]]) - holes_n) - getattr(lv, 'soko_broken', 0)
            if real - 1 < holes_n or (real - 1 == holes_n and boulders_n > real):
                return _rung4_last_resort_junk()
        walls, walk, boxes, holes = _maps(agent)
        here = (int(agent.blstats.y), int(agent.blstats.x))
        cands = corner_candidates(walls, walk, boxes, holes, here, (by - 1, bx), max_route=45)
        confirmed = self.__dict__.get('_bh_prev_b', {}).get(key)
        if confirmed is not None:
            cands = [row for row in cands if (row['corner'][1], row['corner'][0] + 1) in confirmed]
        direct_break = False
        if cands:
            chosen = cands[0]
            corner = tuple(chosen['corner'])
            stance = tuple(chosen['stance'])
        elif cf_tries.get(tk, 0) == 0:
            b_sq = (int(by - 1), int(bx))
            stance_b = (int(ay - 1), int(ax))
            hh_, ww_ = agent.glyphs.shape
            if (0 <= b_sq[0] < hh_ and 0 <= b_sq[1] < ww_
                    and 0 <= stance_b[0] < hh_ and 0 <= stance_b[1] < ww_
                    and utils.isin(agent.glyphs[b_sq[0]:b_sq[0] + 1, b_sq[1]:b_sq[1] + 1], G.BOULDER).any()
                    and (here == stance_b or int(agent.bfs()[stance_b]) >= 0)
                    and (self._soko_solvable_without(b_sq, max_sec=1.5))):
                corner = b_sq
                stance = stance_b
                direct_break = True
                chosen = {'path': []}
            else:
                return None
        else:
            return None
        if here != stance:
            bh_back = self.__dict__.get('_bh_back')
            if bh_back:
                for bk in [k for k in bh_back if k[0] == key]:
                    bh_back[bk] = 0
            agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): walking to corner spare {corner} stance {stance} (len={len(chosen["path"])})')
            try:
                agent.go_to(*stance)
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): walk to corner stance interrupted: {e}')
                return False
            if (int(agent.blstats.y), int(agent.blstats.x)) != stance:
                return False
        cf_tries[tk] = cf_tries.get(tk, 0) + 1
        d = agent.calc_direction(stance[0], stance[1], corner[0], corner[1])
        t0 = agent.blstats.time
        fractured = False
        if pick is None:
            agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): zapping {strike.text!r} at corner spare {corner} for rocks')
            agent._luck_penalty_until = (t0 // 600 + 1) * 600 + 2
            try:
                agent.zap(strike, d)
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): corner strike failed: {e}')
            finally:
                m = agent.message or ''
                fractured = ('falls apart' in m or 'crumbling sound' in m
                             or not utils.isin(agent.glyphs[corner[0]:corner[0] + 1, corner[1]:corner[1] + 1], G.BOULDER).any())
                if fractured and getattr(agent, '_boulder_msg_t', None) != agent.blstats.time:
                    agent._boulder_msg_t = agent.blstats.time
                    lv.soko_broken = getattr(lv, 'soko_broken', 0) + 1
            if 'Nothing happens' in m or 'You wrest' in m:
                agent.inventory.mark_empty(strike)
        else:
            shield = agent.inventory.items.off_hand
            if pick.object.name == 'dwarvish mattock' and shield is not None and shield.is_armor() and shield.equipped:
                try:
                    agent.inventory.takeoff(shield)
                    agent.inventory.items.update(force=True)
                except (AgentPanic, AssertionError) as e:
                    agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): shield takeoff failed: {e}')
                    return False
            pname = pick.object.name
            pick = next((i for i in agent.inventory.items if i.is_unambiguous() and i.object.name == pname), None)
            if pick is None:
                return False
            letter = agent.inventory.items.get_letter(pick)
            agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): breaking corner spare {corner} with {pname} for rocks')
            agent._luck_penalty_until = (t0 // 600 + 1) * 600 + 2
            try:
                with agent.atom_operation():
                    agent.step(A.Command.APPLY)
                    agent.type_text(letter)
                    for _ in range(4):
                        m = agent.single_message or ''
                        if 'In what direction do you want to dig' in m:
                            agent.direction(d)
                            break
                        if 'You are now wielding' in m or '--More--' in m or agent._observation['misc'][2]:
                            agent.type_text(' ')
                        else:
                            break
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): corner dig failed: {e}')
            finally:
                m = agent.message or ''
                fractured = ('falls apart' in m or 'crumbling sound' in m
                             or not utils.isin(agent.glyphs[corner[0]:corner[0] + 1, corner[1]:corner[1] + 1], G.BOULDER).any())
                if fractured and getattr(agent, '_boulder_msg_t', None) != agent.blstats.time:
                    agent._boulder_msg_t = agent.blstats.time
                    lv.soko_broken = getattr(lv, 'soko_broken', 0) + 1
                if 'welded to your hand' in m:
                    agent._pick_unusable = True
            agent.inventory.items.update(force=True)
            try:
                agent.wield_best_melee_weapon()
            except (AgentPanic, AssertionError):
                pass
        if not fractured:
            return False
        if direct_break:
            ep = self.__dict__.get('_endgame_plan')
            if ep:
                for ek in [k for k in ep if k[0] == key]:
                    ep.pop(ek, None)
            agent.log(f'SOKO_ZAPPER_AND_PINNED_V4 ({tag}): broke blocking boulder {corner} directly to expose pinned monster')
            return False
        if preparation is not None:
            preparation.retired.setdefault(key, set()).add(corner)
        try:
            agent.move(*corner)
            if (int(agent.blstats.y), int(agent.blstats.x)) == corner:
                agent.inventory.get_items_below_me()
                rock = next((i for i in (agent.inventory.items_below_me or ())
                             if i.is_unambiguous() and i.object.name == 'rock' and i.shop_status == Item.NOT_SHOP), None)
                if rock is not None:
                    b_now = int(agent.blstats.carrying_capacity)
                    req = min(12, int(rock.count), headroom(agent, b_now) // max(1, int(rock.unit_weight(with_content=False))))
                    if req >= 1:
                        with agent.inventory_transaction():
                            agent.inventory.pickup(rock, req)
                        agent.inventory.items.update(force=True)
                        agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): harvested {req} rocks from corner spare {corner}')
                        if (preparation is not None and int(rock.count) > int(req)):
                            preparation.supplies[(key, corner)] = dict(
                                level=list(key), position=list(corner),
                                count=int(rock.count) - int(req),
                                observed_step=int(agent.step_count),
                                own_luck_lock=getattr(agent, '_luck_penalty_until', None),
                            )
        except (AgentPanic, AssertionError) as e:
            agent.log(f'SOKO_PINNED_RESCUE_V3 ({tag}): rock harvest interrupted: {e}')
        thrown[tk] = min(thrown.get(tk, 0), max(0, tcap - 12))
        return False


    def _soko_xfloor_item_match(self, item, max_wt):
        agent = self.agent
        if item.shop_status != Item.NOT_SHOP or not item.objs or item.equipped:
            return False
        wt = max(1, int(item.unit_weight(with_content=False)))
        if wt > max_wt:
            return False
        if item.category == nh.WAND_CLASS:
            if agent.inventory.is_known_empty(item) or item.comment == 'EMPT':
                return False
            if callable(getattr(item, 'has_known_empty_charges', None)) and item.has_known_empty_charges():
                return False
            return any(o.name in ('cold', 'fire', 'lightning', 'magic missile') for o in item.objs)
        if item.category == nh.WEAPON_CLASS:
            return (all(o.name not in ('pick-axe', 'dwarvish mattock') for o in item.objs)
                    and 'Mjollnir' not in (item.text or '') and wt <= 60)
        if item.category == nh.GEM_CLASS:
            if item.is_unambiguous() and item.object.name == 'rock':
                return True
            if any(o.name in ('luckstone', 'loadstone', 'touchstone') for o in item.objs):
                return False
            return wt <= 15
        return False


    def _soko_xfloor_glyph_match(self, g, max_wt):
        from .. import objects as O
        if not nh.glyph_is_object(g):
            return False
        try:
            poss = O.possibilities_from_glyph(g)
        except AssertionError:
            return False
        if not poss:
            return False
        if len(poss) == 1 and poss[0].name == 'rock':
            return int(poss[0].wt) <= max_wt
        if all(isinstance(o, O.Weapon) and o.name not in ('pick-axe', 'dwarvish mattock')
               and int(o.wt) <= min(60, max_wt) for o in poss):
            return True
        if all(isinstance(o, O.Gem) and o.name not in ('luckstone', 'loadstone', 'touchstone')
               and int(o.wt) <= min(15, max_wt) for o in poss):
            return True
        if all(isinstance(o, O.Wand) for o in poss) and 7 <= max_wt:
            im = getattr(self.agent.inventory, 'item_manager', None)
            wand_types_map = getattr(im, '_glyph_to_possible_wand_types', {}) if im is not None else {}
            narrowed = wand_types_map.get(g, poss)
            if any(o.name in ('cold', 'fire', 'lightning', 'magic missile') for o in narrowed):
                return True
        return False


    def _soko_xfloor_ammo_start(self, tk, ax, ay, bx, by, tag, t, tcap, thrown):
        """Start a bounded cross-floor Sokoban ammo harvest trip to lower solved Sokoban floors."""
        from ..soko_resource_preparation import headroom
        agent = self.agent
        lv = agent.current_level()
        key = lv.key()
        if key[0] != Level.SOKOBAN or key[1] not in (1, 2, 3):
            return None
        if getattr(self, '_soko_xfloor_ammo', None) is not None:
            return True
        trips = self.__dict__.setdefault('_soko_xfloor_trips', {})
        if trips.get(tk, 0) >= 3:
            return None
        bl = agent.blstats
        burden = int(bl.carrying_capacity)
        target_burden = burden
        if (burden == 0 and headroom(agent, 0) < 10 and headroom(agent, 1) >= 20):
            target_burden = 1
        if (bl.hunger_state >= Hunger.WEAK
                or bl.hitpoints * 2 < bl.max_hitpoints
                or agent.character.prop.blind
                or agent.character.prop.polymorph
                or burden not in (0, 1)
                or agent.inventory.items.free_slots() < 1
                or headroom(agent, target_burden) < 10):
            return None
        pinned_sq = (int(2 * by - ay - 1), int(2 * bx - ax))
        y0_, x0_ = int(bl.y), int(bl.x)
        hp_ok75 = bl.hitpoints * 4 >= bl.max_hitpoints * 3
        if any(
            max(abs(int(m[1]) - y0_), abs(int(m[2]) - x0_)) <= 3
            and (int(m[1]), int(m[2])) != pinned_sq
            and not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]
            and (getattr(m[3], 'mmove', 12) > 3 or (
                max(abs(int(m[1]) - y0_), abs(int(m[2]) - x0_)) <= 1
                and not (hp_ok75 and (m[3].mname in self._SOKO_MELEE_OK or m[3].mname == 'brown pudding'))
            ))
            for m in agent.get_visible_monsters()
        ):
            return None
        downs = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_DOWN).nonzero())]
        if not downs:
            return None
        dis = agent.bfs()
        if not any(dis[q] >= 0 for q in downs):
            return None
        exhausted = self.__dict__.setdefault('_soko_xfloor_exhausted', {}).setdefault(tk, set())
        target_d = None
        for dl in range(int(key[1]) + 1, 5):
            if dl not in exhausted and (Level.SOKOBAN, dl) in agent.levels:
                target_d = dl
                break
        if target_d is None:
            return None
        trips[tk] = trips.get(tk, 0) + 1
        self._soko_xfloor_ammo = dict(
            origin_d=int(key[1]), target_d=target_d, tk=tk, tcap=int(tcap),
            phase='descend', started=int(bl.time), tries=0, baseline_burden=target_burden,
            collected=0, piles_done=0, visited=[], unreach=0, trip_no=trips[tk],
        )
        agent.log(
            f'SOKO_CROSS_FLOOR_AMMO_V1 ({tag}): starting harvest trip {trips[tk]}/3 '
            f'from 4:{key[1]} -> 4:{target_d} (headroom={headroom(agent, target_burden)})'
        )
        return True


    def _soko_xfloor_ammo_should_act(self):
        job = getattr(self, '_soko_xfloor_ammo', None)
        if job is None:
            return False
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        if lv.dungeon_number != Level.SOKOBAN:
            agent.log(f'SOKO_CROSS_FLOOR_AMMO_V1 aborted outside Sokoban (lv={lv.key()})')
            self._soko_xfloor_ammo = None
            return False
        if agent.hostile_near(2):
            return False
        dt = int(bl.time) - job['started']
        if dt > 650 or job['tries'] > 550:
            self.__dict__.setdefault('_soko_xfloor_exhausted', {}).setdefault(job['tk'], set()).add(job['target_d'])
            agent.log(f'SOKO_CROSS_FLOOR_AMMO_V1 hard-aborted (lv={lv.key()}, dt={dt}, tries={job["tries"]})')
            self._soko_xfloor_ammo = None
            return False
        if (dt > 450 or job['tries'] > 400
                or bl.hunger_state >= Hunger.WEAK
                or bl.hitpoints * 2 < bl.max_hitpoints):
            if dt > 450 or job['tries'] > 400:
                self.__dict__.setdefault('_soko_xfloor_exhausted', {}).setdefault(job['tk'], set()).add(job['target_d'])
            if int(lv.key()[1]) <= job['origin_d']:
                self._soko_xfloor_ammo = None
                return False
            job['phase'] = 'return'
        return True


    def _soko_xfloor_ammo_step(self):
        from ..soko_resource_preparation import headroom
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        job = self._soko_xfloor_ammo
        if job is None:
            return
        job['tries'] += 1
        cur_d = int(lv.key()[1])

        def _finish(why):
            tk = job['tk']
            if job['collected'] < 4:
                self.__dict__.setdefault('_soko_xfloor_exhausted', {}).setdefault(tk, set()).add(job['target_d'])
            if job['collected'] > 0:
                tcap = job['tcap']
                th_bh = self.__dict__.setdefault('_bh_thrown', {})
                th_eg = self.__dict__.setdefault('_eg_thrown', {})
                th_bh[tk] = min(th_bh.get(tk, 0), max(0, tcap - 12))
                th_eg[tk] = min(th_eg.get(tk, 0), max(0, tcap - 12))
                self.__dict__.setdefault('_bh_zapped', {})[tk] = 0
                okey = (Level.SOKOBAN, job['origin_d'])
                zc = self.__dict__.get('_soko_blocker_zaps')
                if zc:
                    for zk in [k for k in zc if k[0] == okey]:
                        zc[zk] = 0
                bh_back = self.__dict__.get('_bh_back')
                if bh_back:
                    okey = (Level.SOKOBAN, job['origin_d'])
                    for bk in [k for k in bh_back if k[0] == okey]:
                        bh_back[bk] = 0
            agent.log(
                f'SOKO_CROSS_FLOOR_AMMO_V1 finished ({why}): lv=4:{cur_d} '
                f'collected={job["collected"]} piles={job["piles_done"]} trip={job["trip_no"]}/3'
            )
            self._soko_xfloor_ammo = None

        if job['phase'] == 'descend':
            if cur_d == job['target_d']:
                job['phase'] = 'harvest'
                job['unreach'] = 0
                return
            if cur_d > job['target_d']:
                job['phase'] = 'return'
                job['unreach'] = 0
                return
            downs = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_DOWN).nonzero())]
            dis = agent.bfs()
            reach = [q for q in downs if dis[q] >= 0]
            if not reach:
                job['unreach'] += 1
                if job['unreach'] > 25:
                    job['phase'] = 'return'
                    return
                agent.search()
                return
            job['unreach'] = 0
            target = min(reach, key=lambda q: int(dis[q]))
            descended = False
            try:
                if (int(bl.y), int(bl.x)) != target:
                    agent.go_to(*target)
                if (int(bl.y), int(bl.x)) == target:
                    job['descends'] = job.get('descends', 0) + 1
                    if job['descends'] > 12:
                        job['phase'] = 'return'
                        return
                    agent.move('>')
                    descended = (int(agent.current_level().key()[1]) > cur_d)
            except (AgentPanic, AssertionError):
                agent.search()
            if descended:
                # Break out of any preempted go_to_level_strategy(4:1) so it cannot immediately climb '<'
                # back up from 4:3 -> 4:2 before our next _soko_xfloor_ammo_step runs (974000227).
                raise AgentPanic('xfloor_ammo descended')
            return

        if job['phase'] == 'harvest':
            if cur_d != job['target_d']:
                job['phase'] = 'descend' if (cur_d < job['target_d'] and job['collected'] == 0) else 'return'
                return
            max_wt = headroom(agent, job['baseline_burden'])
            if (job['collected'] >= 12 or job['piles_done'] >= 6
                    or agent.inventory.items.free_slots() < 1
                    or max_wt < 10
                    or int(bl.carrying_capacity) > job['baseline_burden']):
                job['phase'] = 'return'
                return
            dis = agent.bfs()
            visited = {(d, y, x) for d, y, x in job['visited']}
            cands = []
            for y, x in zip(*(dis >= 0).nonzero()):
                y, x = int(y), int(x)
                if (cur_d, y, x) in visited:
                    continue
                ok = self._soko_xfloor_glyph_match(int(agent.glyphs[y, x]), max_wt)
                if not ok:
                    try:
                        pile = lv.items[y, x]
                    except Exception:  # noqa: BLE001
                        pile = ()
                    for it in (pile or ()):
                        for g in (it.display_glyphs() if callable(getattr(it, 'display_glyphs', None)) else ()):
                            if self._soko_xfloor_glyph_match(int(g), max_wt):
                                ok = True
                                break
                        if ok:
                            break
                if ok:
                    cands.append((int(dis[y, x]), y, x))
            if not cands:
                exhausted = self.__dict__.setdefault('_soko_xfloor_exhausted', {}).setdefault(job['tk'], set())
                exhausted.add(cur_d)
                if job['collected'] == 0 and cur_d < 4:
                    for dl in range(cur_d + 1, 5):
                        if dl not in exhausted and (Level.SOKOBAN, dl) in agent.levels:
                            job['target_d'] = dl
                            job['phase'] = 'descend'
                            return
                job['phase'] = 'return'
                return
            _, cy, cx = min(cands)
            if (int(bl.y), int(bl.x)) != (cy, cx):
                try:
                    agent.go_to(cy, cx)
                except (AgentPanic, AssertionError):
                    job['visited'].append([cur_d, cy, cx])
                    agent.search()
                return
            job['visited'].append([cur_d, cy, cx])
            job['piles_done'] += 1
            for _ in range(6):
                if (job['collected'] >= 16 or agent.inventory.items.free_slots() < 1
                        or int(bl.carrying_capacity) > job['baseline_burden']):
                    break
                cur_wt = headroom(agent, job['baseline_burden'])
                if cur_wt < 1:
                    break
                try:
                    agent.inventory.get_items_below_me()
                except (AgentPanic, AssertionError):
                    break
                pick_it = next(
                    (it for it in (agent.inventory.items_below_me or ())
                     if self._soko_xfloor_item_match(it, cur_wt)),
                    None,
                )
                if pick_it is None:
                    break
                wt = max(1, int(pick_it.unit_weight(with_content=False)))
                req = min(12, 16 - job['collected'], int(pick_it.count), cur_wt // wt)
                if req < 1:
                    break
                try:
                    with agent.inventory_transaction():
                        agent.inventory.pickup(pick_it, req)
                    agent.inventory.items.update(force=True)
                    job['collected'] += int(req)
                except (AgentPanic, AssertionError):
                    break
            if job['collected'] >= 12:
                job['phase'] = 'return'
            return

        # phase == 'return'
        if cur_d <= job['origin_d']:
            _finish('returned_to_origin')
            return
        ups = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP).nonzero())]
        dis = agent.bfs()
        reach = [q for q in ups if dis[q] >= 0]
        if not reach:
            job['unreach'] += 1
            if job['unreach'] > 25:
                _finish('up_stairs_unreachable')
                return
            agent.search()
            return
        job['unreach'] = 0
        target = min(reach, key=lambda q: int(dis[q]))
        try:
            if (int(bl.y), int(bl.x)) != target:
                agent.go_to(*target)
            if (int(bl.y), int(bl.x)) == target:
                agent.move('<')
        except (AgentPanic, AssertionError):
            agent.search()


    def _soko_junk_throw_item(self, last_resort=False):
        """Return a safe non-weapon throwable item for clearing a pinned Sokoban blocker (dothrow.c)."""
        agent = self.agent
        junk_tools = ('skeleton key', 'lock pick', 'credit card', 'tin opener', 'leash', 'wax candle',
                      'tallow candle', 'expensive camera', 'tinning kit', 'can of grease')
        horns = [i for i in agent.inventory.items if i.objs and i.is_unambiguous() and
                 i.object.name == 'unicorn horn' and i.status != Item.CURSED]
        ammo = next((i for i in agent.inventory.items if not i.equipped and i.objs and
                     i.shop_status != Item.UNPAID and i.category == nh.TOOL_CLASS and
                     all(o.name in ('wax candle', 'tallow candle') for o in i.objs)), None)
        if ammo is None and len(horns) > 1:
            ammo = next((i for i in horns if not i.equipped), None)
        res = ammo or next((i for i in agent.inventory.items if not i.equipped and i.objs and
                            i.shop_status != Item.UNPAID and i.is_unambiguous() and
                            ((i.category == nh.ARMOR_CLASS and i.status != Item.CURSED and
                              'shield' not in i.text and not re.search(r'\+[1-9]', i.text)) or
                             (i.category == nh.TOOL_CLASS and i.object.name in junk_tools)) and
                            i.unit_weight() <= 120), None)
        if res is not None or not (last_resort):
            return res
        # Safe non-glass last-resort throwables over Sokoban boulders (dothrow.c; never mirrors/glass):
        # 1) Known-empty wands (wt 7, 1d2 damage) — never throw a wand of wishing (wrestable/rechargeable)
        res = next((i for i in agent.inventory.items if not i.equipped and i.objs
                    and i.shop_status != Item.UNPAID and i.is_wand()
                    and not (i.is_unambiguous() and i.object.name == 'wishing')
                    and (agent.inventory.is_known_empty(i) or i.comment == 'EMPT')), None)
        if res is not None:
            return res
        # 2) Non-magic mundane non-glass tools (tin whistle, wooden flute, leather drum, bugle, tooled horn)
        #    and spare towels (keep at least 1 blindfold/towel if blind or sole eye cover).
        extra_tools = ('tin whistle', 'wooden flute', 'leather drum', 'bugle', 'tooled horn')
        res = next((i for i in agent.inventory.items if not i.equipped and i.objs
                    and i.shop_status != Item.UNPAID and i.is_unambiguous()
                    and i.category == nh.TOOL_CLASS and i.object.name in extra_tools
                    and i.unit_weight(with_content=False) <= 60), None)
        if res is not None:
            return res
        if not agent.character.prop.blind:
            eye_covers = [i for i in agent.inventory.items if i.objs and i.is_unambiguous()
                          and i.category == nh.TOOL_CLASS and i.object.name in ('towel', 'blindfold')]
            if len(eye_covers) > 1:
                res = next((i for i in eye_covers if not i.equipped and i.shop_status != Item.UNPAID
                            and i.object.name == 'towel'), None)
                if res is not None:
                    return res
        # 3) Unopened tins (wt 10, 1d2 damage)
        res = next((i for i in agent.inventory.items if not i.equipped and i.objs
                    and i.shop_status != Item.UNPAID and i.is_unambiguous()
                    and i.category == nh.FOOD_CLASS and i.object.name == 'tin'), None)
        if res is not None:
            return res
        # 4) Excess cheap fruit when well-fed with >=2 solid rations remaining
        est = agent.nutrition() if hasattr(agent, 'nutrition') else 0
        if agent.blstats.hunger_state <= Hunger.NOT_HUNGRY and (est or 0) >= 700:
            rations = sum(int(i.count) for i in agent.inventory.items if i.objs and i.is_unambiguous()
                          and i.category == nh.FOOD_CLASS
                          and i.object.name in ('food ration', 'cram ration', 'K-ration', 'C-ration', 'lembas wafer'))
            if rations >= 2:
                cheap_fruit = ('clove of garlic', 'pear', 'apple', 'banana', 'orange', 'melon', 'slime mold')
                res = next((i for i in agent.inventory.items if not i.equipped and i.objs
                            and i.shop_status != Item.UNPAID and i.is_unambiguous()
                            and i.category == nh.FOOD_CLASS and i.object.name in cheap_fruit), None)
        if res is not None:
            return res
        # 5) Known non-offensive utility wands (never glass/mirrors; wt 7, 1d2 damage)
        util_wands = ('light', 'enlightenment', 'nothing', 'secret door detection',
                      'locking', 'opening', 'speed monster')
        res = next((i for i in agent.inventory.items if not i.equipped and i.objs
                    and i.shop_status != Item.UNPAID and i.is_wand() and i.is_unambiguous()
                    and i.object.name in util_wands), None)
        if res is not None:
            return res
        # 6) Excess non-essential snacks, fruits & surplus rations when not weak (keep >=2 solid rations)
        if agent.blstats.hunger_state < Hunger.WEAK:
            rations = sum(int(i.count) for i in agent.inventory.items if i.objs and i.is_unambiguous()
                          and i.category == nh.FOOD_CLASS
                          and i.object.name in ('food ration', 'cram ration', 'K-ration', 'C-ration', 'lembas wafer'))
            if rations >= 2:
                extra_snacks = ('clove of garlic', 'pear', 'apple', 'banana', 'orange', 'melon', 'slime mold',
                                'fortune cookie', 'pancake', 'candy bar', 'cream pie',
                                'carrot', 'tripe ration', 'kelp frond', 'sprig of wolfsbane')
                res = next((i for i in agent.inventory.items if not i.equipped and i.objs
                            and i.shop_status != Item.UNPAID and i.is_unambiguous()
                            and i.category == nh.FOOD_CLASS and i.object.name in extra_snacks), None)
                if res is None and rations >= 4:
                    res = next((i for i in agent.inventory.items if not i.equipped and i.objs
                                and i.shop_status != Item.UNPAID and i.is_unambiguous()
                                and i.category == nh.FOOD_CLASS and i.object.name in ('food ration', 'lembas wafer')), None)
        if res is not None:
            return res
        # 7) Non-gray gems / glass (0 Luck cost; never luckstone/loadstone/touchstone/flint/gray stone)
        _gray_stones = ('luckstone', 'loadstone', 'touchstone', 'flint')
        res = next((
            i for i in agent.inventory.items
            if not i.equipped and i.objs and i.shop_status != Item.UNPAID
            and i.category == nh.GEM_CLASS
            and not any(o.name in _gray_stones for o in i.objs)
            and 'gray stone' not in (i.text or '').lower()
        ), None)
        if res is not None:
            return res
        # 8) Spare mundane non-cursed non-enchanted weapons (wt <= 100, never primary/artifact/digger/horn)
        best_m = None
        try:
            best_m = agent.inventory.get_best_melee_weapon()
        except Exception:  # noqa: BLE001
            best_m = None
        _keep_wpns = ('pick-axe', 'dwarvish mattock', 'unicorn horn', 'athame')
        _art_names = ('Excalibur', 'Stormbringer', 'Mjollnir', 'Grayswandir', 'Frost Brand', 'Fire Brand', 'Magicbane')
        res = next((
            i for i in agent.inventory.items
            if not i.equipped and i != best_m and i.objs and i.shop_status != Item.UNPAID
            and i.category == nh.WEAPON_CLASS and i.status != Item.CURSED
            and not any(o.name in _keep_wpns for o in i.objs)
            and not any(an in (i.text or '') for an in _art_names)
            and not re.search(r'\+[1-9]', i.text or '')
            and i.unit_weight() <= 100
        ), None)
        return res


    def _soko_clearable_eye_after_break(self, gone):
        """Melee-based clearance is forbidden, so it cannot justify a break."""
        return None


    def _soko_solvable_without(self, gone, clear_eye=None, max_sec=None):
        """(2026-09-30) Is this Sokoban board still solvable with the boulder at `gone` (y, x) destroyed? The whole-
        board solver on our model (official floor + holes, visible blockers, doors, stairs). dev33 s10315: dig-break
        smashed 2 boulders on the top level by a boulder count alone and left 1 boulder for 2 holes (probe: the real
        level held exactly 1 boulder) -- never break one unless the solver still finds a plan without it."""
        from .. import soko_recover
        agent = self.agent
        lv = agent.current_level()
        # A conditional proof is admitted only for the exact eye which becomes
        # adjacent after walking onto the removed front boulder's square.
        if clear_eye is not None and clear_eye != self._soko_clearable_eye_after_break(gone):
            return False
        bmap = self.soko_boulders()
        B0 = frozenset((int(y), int(x)) for y, x in zip(*bmap.nonzero())) - {gone}
        holes0 = frozenset((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.TRAPS).nonzero())) | \
            frozenset(getattr(lv, 'soko_holes', ()))
        oholes = self._soko_clear_phantoms(lv)
        if oholes is not None:
            holes0 = holes0 & oholes
        if not holes0:
            return True
        floor = lv.walkable.copy()
        for q in B0 | holes0 | {gone}:
            floor[q] = True
        off = self._soko_official_match(lv)[1]
        if off is not None:
            floor |= off & (lv.objects == -1)    # unseen official floor only (as in _soko_endgame_push)
        mons_now = utils.isin(agent.glyphs, G.MONS)
        for q in getattr(lv, 'sessile', {}):
            if mons_now[q] and q not in B0 and q not in holes0 and \
                    MON.permonst(agent.glyphs[q]).mname not in self._SOKO_MELEE_OK and q != clear_eye:
                floor[q] = False
        if clear_eye is not None:
            floor[clear_eye] = True
        cells = lambda gl: set((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, gl).nonzero()))
        doors = utils.isin(lv.objects, G.DOORS) | lv.intact_doors
        plan = soko_recover.solve(floor, lv.objects, doors, utils.isin(lv.objects, G.DOOR_CLOSED), B0, holes0,
                                  (int(agent.blstats.y), int(agent.blstats.x)), cells(G.STAIR_UP), cells(G.STAIR_DOWN),
                                  lv.key(), jf_config.SOKO_RECOVER_SECONDS if max_sec is None else max_sec, agent.log)
        return plan is not None


    def _soko_dig_break(self, ax, ay, bx, by, tag, last_resort=False, drop_rescue=False, earth_unblock=False):
        """(ours) JF_SOKO_DIGBREAK: a monster pinned behind the boulder (pf+junk 432: 24 of 52 top-level prize losses;
        72 of 91 blocked games carried a pick): dig.c -- a pick applied at a boulder fractures it ('The boulder
        falls apart', rocks left behind; floors and boulders are diggable in Sokoban, only walls aren't); then the
        monster is in reach. Costs Luck -1 (zap.c fracture_rock -> sokoban_guilt), so: only a one-handed pick-axe
        (a mattock is two-handed and we wear a shield), only well fed (no prayer may come until Luck times out at the
        next moves % 600 == 0), and only with a spare boulder left (boulders - 1 >= holes). False: acted."""
        agent = self.agent
        lv = agent.current_level()
        if getattr(self, '_digbreak_called', None) != lv.key():
            self._digbreak_called = lv.key()
            agent.log(f'SOKO dig-break considered (luck until {getattr(agent, "_luck_penalty_until", -1)}, '
                      f'pick unusable {getattr(agent, "_pick_unusable", False)})')
        holes = int(utils.isin(lv.objects, G.TRAPS).sum())
        boulders = int(self.soko_boulders().sum())
        dk4_lr = bool(earth_unblock) or (bool(
            (drop_rescue)
        ) and bool(
            lv.key() in ((Level.SOKOBAN, 1), (Level.SOKOBAN, 2), (Level.SOKOBAN, 3), (Level.SOKOBAN, 4))
            and (lv.key() not in self.__dict__.get('_soko_earth_deadlock_used', set())
                 or boulders >= holes + 3)
        ))
        if not dk4_lr and agent.blstats.time < getattr(agent, '_luck_penalty_until', -1):
            return None      # one penalty at a time (RETRY: unless the last dig never broke anything)
        pick = next((i for i in agent.inventory.items if i.is_unambiguous() and i.object.name == 'pick-axe' and
                     i.status != Item.CURSED), None)
        if pick is None:
            # a dwarvish mattock digs too, but it is two-handed (wield.c: can't wield it over a shield): take an
            # uncursed shield off first; wear_best_stuff puts it back once Excalibur is re-wielded
            shield = agent.inventory.items.off_hand
            shield_worn = shield is not None and shield.is_armor() and shield.equipped
            allow_unid_mattock = bool((last_resort) or (drop_rescue))
            pick = next((i for i in agent.inventory.items if i.is_unambiguous() and
                         i.object.name == 'dwarvish mattock' and i.status != Item.CURSED and
                         (allow_unid_mattock or not (shield_worn) or getattr(i, 'buc_seen', False))), None)
            if pick is not None and shield is not None and shield.is_armor() and shield.status == Item.CURSED:
                pick = None
        strike = None
        if pick is None:
            # (2026-09-30) or a wand of striking: zap.c bhito WAN_STRIKING -> 'The boulder falls apart' (fracture_rock,
            # same Luck -1), and the bolt goes on into the pinned monster. dev55 s10314: top level dropped with an
            # identified wand of striking in the pack (pinned monster, no ammo left)
            strike = next((i for i in agent.inventory.items if i.is_wand() and i.is_unambiguous() and
                           (i.object.name == 'striking' or (drop_rescue and i.object.name == 'digging'))
                           and not agent.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
        est = agent.nutrition() if hasattr(agent, 'nutrition') else None
        holes = int(utils.isin(lv.objects, G.TRAPS).sum())
        boulders = int(self.soko_boulders().sum())
        min_est = int(os.environ.get("JF_SOKO_DIGBREAK_NUT", 800))
        if getattr(agent, '_pick_unusable', False) and pick is not None:
            return None
        if not dk4_lr and any(i.objs and any(o.name in ('luckstone', 'loadstone', 'touchstone', 'flint') for o in i.objs) and
               i.category == nh.GEM_CLASS and not (i.is_unambiguous() and i.object.name in ('touchstone', 'flint'))
               for i in agent.inventory.items):
            return None      # timeout.c: a carried luckstone stops bad Luck from timing out -- never with a gray stone
        why = ('no pick/striking' if pick is None and strike is None else
               f'nutrition est {est} < {min_est}' if (not dk4_lr and not (drop_rescue) and (est is None or est < min_est)) else
               f'hunger {agent.blstats.hunger_state}' if agent.blstats.hunger_state >= (Hunger.FAINTING if (drop_rescue) else (Hunger.WEAK if (dk4_lr) else Hunger.HUNGRY))
               else 'hands welded' if (agent.hands_welded() and pick is not None) else
               f'{boulders} boulders for {holes} holes' if (not dk4_lr and boulders - 1 < holes) else
               'polymorphed' if agent.character.prop.polymorph else
               'not at the push square' if (agent.blstats.x, agent.blstats.y + 1) != (ax, ay) else None)
        if why is not None:
            # (2026-09-30) say why once per reason: dbg111 s10315 carried a pick-axe and never broke the boulder
            if getattr(self, '_digbreak_why', None) != (lv.key(), why.split(' ')[0]):
                self._digbreak_why = (lv.key(), why.split(' ')[0])
                agent.log(f'SOKO dig-break not now: {why}')
            return None
        if not dk4_lr:
            # (2026-09-30) the boulders that really exist: official boulders - holes filled - boulders destroyed (every
            # filled hole took one). The model can count a giant mimic as a boulder (soko1-2 has two, sokoban.des): dev34
            # s10315 broke 'the spare' of 3 model boulders, one was a mimic -> 1 boulder for 2 holes. Keep one real spare.
            from ..soko_maps import BOULDERS, HOLES
            hit = self._soko_official_match(lv)
            if hit[1] is not None and hit[0] in BOULDERS and not getattr(lv, 'soko_earth', False):
                real = BOULDERS[hit[0]] - (len(HOLES[hit[0]]) - holes) - getattr(lv, 'soko_broken', 0)
                # a break must leave a boulder per hole; exactly one per hole only when the model holds no phantom
                # (model > real = a mimic counted), since the solver check below plans on the model
                if real - 1 < holes or (real - 1 == holes and boulders > real):
                    if getattr(self, '_digbreak_spare_logged', None) != (lv.key(), real, holes):
                        self._digbreak_spare_logged = (lv.key(), real, holes)
                        agent.log(f'SOKO dig-break refused: {real} real boulders (model {boulders}) for {holes} holes -- '
                                  f'no spare after a break')
                    return None
        if not dk4_lr:
            gone = (int(by - 1), int(bx))
            clear_eye = self._soko_clearable_eye_after_break(gone)
            memo = self.__dict__.setdefault('_digbreak_ok', {})
            mk = (lv.key(), gone, boulders, holes, clear_eye)
            if mk not in memo:
                memo[mk] = self._soko_solvable_without(gone, clear_eye=clear_eye)
                agent.log(f'SOKO dig-break check: board {"still solvable" if memo[mk] else "UNSOLVABLE"} without the '
                          f'boulder at {gone} ({boulders} boulders, {holes} holes)')
                if memo[mk] and clear_eye is not None:
                    agent.log(f'SOKO dig-break conditional eye clearance: {clear_eye}; requires safe blind combat after break')
            if not memo[mk]:
                return None
        if (500 <= agent.blstats.time % 600 < 565 and not agent.hostile_near(3) and agent.blstats.hunger_state < Hunger.HUNGRY):
            self._dig_waiting = True
            agent.search()
            return False
        self._dig_waiting = False
        d = agent.calc_direction(ay - 1, ax, by - 1, bx)
        if pick is None:
            agent.log(f'SOKO BOTHACK {tag}: monster pinned behind the boulder at {(bx, by)}: zapping {strike.text!r} '
                      f'to break it ({boulders} boulders, {holes} holes); Luck -1, no prayer until the next turn % 600')
            t0 = agent.blstats.time
            if t0 >= getattr(agent, '_luck_penalty_until', -1):
                agent._luck_penalty_until = (t0 // 600 + 1) * 600 + 2
            try:
                agent.zap(strike, d)
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO strike-break failed: {e}')
            finally:
                # (bug fix 2026-09-30) count the break even when the zap is cut short by another exception (dev122
                # s10287: neither 'result' nor 'failed' logged, the break went uncounted, a 2nd break passed the
                # real-boulder check and left 2 boulders for 3 holes). Once per turn: agent.update's message hook
                # counts 'falls apart' too (_boulder_msg_t)
                m = agent.message or ''
                self._dig_fractured = 'falls apart' in m or 'crumbling sound' in m or \
                    not utils.isin(agent.glyphs[by - 1:by, bx:bx + 1], G.BOULDER).any()
                if self._dig_fractured and getattr(agent, '_boulder_msg_t', None) != agent.blstats.time:
                    agent._boulder_msg_t = agent.blstats.time
                    lv.soko_broken = getattr(lv, 'soko_broken', 0) + 1
            if 'Nothing happens' in m or 'You wrest' in m:
                agent.inventory.mark_empty(strike)
            agent.log(f'SOKO strike-break result: {m[:100]!r}')
            agent.inventory.items.update(force=True)
            return False
        shield = agent.inventory.items.off_hand
        if not any(x is pick for x in agent.inventory.items):
            try:
                pick = agent.inventory.move_to_inventory(pick)
                agent.inventory.items.update(force=True)
            except (AgentPanic, AssertionError):
                return None
        if pick.object.name == 'dwarvish mattock' and shield is not None and shield.is_armor() and shield.equipped:
            try:
                agent.inventory.takeoff(shield)
                agent.inventory.items.update(force=True)
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO dig-break: shield would not come off: {e}')
                return None
            agent.log('SOKO dig-break: took the shield off for the mattock')
        # inventory updates (shield takeoff, earlier steps) rebuild the Item objects: re-fetch the digger by name
        # before get_letter (disc122: 818 AssertionErrors on a stale mattock)
        name = pick.object.name
        pick = next((i for i in agent.inventory.items if i.is_unambiguous() and i.object.name == name), None)
        if pick is None:
            agent.log(f'SOKO dig-break: {name} no longer in inventory')
            return None
        letter = agent.inventory.items.get_letter(pick)
        agent.log(f'SOKO BOTHACK {tag}: monster pinned behind the boulder at {(bx, by)}: breaking it with the '
                  f'{pick.object.name} ({boulders} boulders, {holes} holes, nutrition ~{est:.0f}); Luck -1, no prayer until the '
                  f'next turn % 600')
        t0 = agent.blstats.time
        retry = t0 < getattr(agent, '_luck_penalty_until', -1)
        if not retry:
            agent._luck_penalty_until = (t0 // 600 + 1) * 600 + 2
        # NetHack 3.6.7 dig.c: breaking a boulder with a pick/mattock can stop before fracture
        # ('You start hitting the boulder... You stop digging.'); retry up to 4x while still intact.
        gone = False
        for _dig_try in range(4):
            if _dig_try > 0:
                agent.inventory.items.update(force=True)
                pick = next((i for i in agent.inventory.items if i.is_unambiguous() and i.object.name == name), None)
                if (pick is None or getattr(agent, '_pick_unusable', False)
                        or agent.hostile_near(1)
                        or agent.blstats.hitpoints * 2 < agent.blstats.max_hitpoints):
                    break
                letter = agent.inventory.items.get_letter(pick)
            try:
                with agent.atom_operation():
                    agent.step(A.Command.APPLY)
                    agent.type_text(letter)
                    for _ in range(4):
                        m = agent.single_message or ''
                        if 'In what direction do you want to dig' in m:
                            agent.direction(d)
                            break
                        if 'You are now wielding' in m or '--More--' in m or agent._observation['misc'][2]:
                            agent.type_text(' ')
                        else:
                            break
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO dig-break failed: {e}')
                break
            except Exception as e:  # noqa: BLE001 -- a preempting strategy mid-dig (dgb: 15 of 30 left no result)
                raise
            gone = not utils.isin(agent.glyphs[by - 1:by, bx:bx + 1], G.BOULDER).any()
            if 'welded to your hand' in (agent.message or ''):
                agent._pick_unusable = True     # a cursed weapon stays welded: never again this game (dgr: 302 retries)
                break
            if 'falls apart' in (agent.message or '') or gone:
                break
        self._dig_fractured = 'falls apart' in (agent.message or '') or gone
        # (a retry only follows a dig that broke nothing, so this is the window's first fracture either way)
        agent.log(f'SOKO dig-break result: {(agent.message or "")[:100]!r}')
        agent.inventory.items.update(force=True)
        try:
            if agent.wield_best_melee_weapon():      # back to Excalibur: the pick is now in hand
                agent.log('SOKO dig-break: re-wielded the best melee weapon')
        except (AgentPanic, AssertionError):
            pass
        if drop_rescue and not self._dig_fractured:
            return None
        return False


    def _soko_drop(self, reason, y=None):
        self._last_soko_drop_reason = str(reason)[:160]
        if os.environ.get("JF_SOKO_DUMP") == "1":
            rows = [bytes(r).decode(errors='replace').replace('\0', ' ') for r in self.agent.last_observation['tty_chars']]
            traps = [(int(a) + 1, int(b)) for a, b in zip(*utils.isin(self.agent.current_level().objects, G.TRAPS).nonzero())]
            self.agent.log(f'SOKO DUMP at drop ({reason}); remembered traps (tty row, col): {traps}\n' +
                           '\n'.join(f'{yy:2d} {rows[yy][20:62]}' for yy in range(1, 22)))
        """(ours) drop the current Sokoban level: log why (JF_SOKO_MB drop diagnosis), remember it for the return
        trip (JF_SOKO_RETURN), move the tour on."""
        lv = self.agent.current_level().key()
        # (bug fix 2026-09-29) SOKO_BREAKTHROUGH: on the top level, one or two boulders from the prize, don't walk away --
        # b22_0: 11 games reached it, 2 got the prize; 8 dropped it (4 pinned monsters incl. a stationary giant mimic,
        # 4 'no solution' positions). dig.c: a pick fractures a Sokoban boulder (Luck -1 each, trap.c sokoban_guilt).
        if lv == (Level.SOKOBAN, 1) and lv not in self.__dict__.get('_bt_failed', set()) and self.__dict__.get('_bh_tags', {}).get(lv) in self._BT_PRIZE:
            can_bt = self._bt_pick() is not None or self._bt_strike() is not None
            if not can_bt:
                # Even without a pick-axe, rescue if any prize closet is already reachable with 0 boulder breaks!
                can_bt = self._soko_bt_min_boulders() == 0
            if can_bt and (self._soko_bt_min_boulders() is not None):
                self._soko_breakthrough = lv
                self._bt_start = self.agent.blstats.time
                self._bt_breaks = 0
                self._bt_tries = 0
                self.agent.log(f'SOKO BREAKTHROUGH instead of dropping the top level ({reason})')
                raise AgentPanic('sokoban breakthrough')
        if (lv == (Level.SOKOBAN, 1) and not getattr(self, '_soko_hole_rescue_failed', False) and self.__dict__.get('_bh_tags', {}).get(lv) in self._BT_PRIZE):
            info = self._soko_41_cut_hole_info(self.agent.current_level())
            if info is not None:
                self._soko_hole_rescue = info
                self.agent.log(
                    f'SOKO_41_HOLE_RESCUE_V1 instead of dropping 4:1 ({reason}): '
                    f'hole={info["hole"]} stance={info["stance"]} exit_mode={info["exit_mode"]} '
                    f'phase={info["phase"]}'
                )
                raise AgentPanic('sokoban 4:1 cut-hole rescue')
        # SOKO_DROP_ONLY_RESCUE_V5: Strictly inside _soko_drop() ONLY (0% pre-drop divergence).
        # Before giving up on a pinned-monster drop on 4:1-4:3, try (1) bag-aware dig-break / striking
        # with 4:4 earth-scroll backup, then (2) bounded offensive-wand / gold-coin barrage at the pinned square.
        self._soko_drop_rescue_v6(reason)
        if (lv in (
                    ((Level.SOKOBAN, 1), (Level.SOKOBAN, 2), (Level.SOKOBAN, 3))
                ) and ('blocked for 300 turns' in reason or 'monster behind boulder' in reason)):
            last_bp = getattr(self, '_last_soko_blocked_push', None)
            if last_bp is not None and last_bp[0] == lv:
                _, bp_ax, bp_ay, bp_bx, bp_by, _ = last_bp
                bp_key = (lv, int(bp_bx), int(bp_by))
                tried_v8 = self.__dict__.setdefault('_soko_drop_v8_barrage_tried', set())
                ag_ = self.agent
                bl_ = ag_.blstats
                stance_bp = (int(bp_ay - 1), int(bp_ax))
                _v9_passive = frozenset({
                    'floating eye', 'brown pudding', 'black pudding',
                    'blue jelly', 'spotted jelly', 'ochre jelly',
                    'acid blob', 'gelatinous cube', 'gas spore', 'shrieker',
                    'violet fungus', 'yellow mold', 'brown mold', 'green mold', 'red mold',
                })
                def _v9_active_adj(ag_c):
                    return ag_c.hostile_near(1)
                    bl_c = ag_c.blstats
                    return any(
                        max(abs(int(m[1]) - int(bl_c.y)), abs(int(m[2]) - int(bl_c.x))) <= 1
                        and not ag_c.monster_tracker.peaceful_monster_mask[m[1], m[2]]
                        and (m[3] is None or (getattr(m[3], 'mmove', 12) > 0 and getattr(m[3], 'mname', '') not in _v9_passive))
                        for m in ag_c.get_visible_monsters()
                    )
                if (bp_key not in tried_v8
                        and bl_.hunger_state < Hunger.FAINTING
                        and not ag_.character.prop.polymorph
                        and not ag_.character.prop.blind
                        and not _v9_active_adj(ag_)):
                    tried_v8.add(bp_key)
                    if (int(ag_.blstats.y), int(ag_.blstats.x)) != stance_bp:
                        try:
                            if int(ag_.bfs()[stance_bp]) >= 0:
                                ag_.go_to(*stance_bp)
                        except (AgentPanic, AssertionError):
                            pass
                    if (int(ag_.blstats.y), int(ag_.blstats.x)) == stance_bp:
                        d_bp = ag_.calc_direction(bp_ay - 1, bp_ax, bp_by - 1, bp_bx)
                        pin_y, pin_x = int(2 * bp_by - bp_ay - 1), int(2 * bp_bx - bp_ax)
                        acted_bar = False
                        had_mon = bool(0 <= pin_y < ag_.glyphs.shape[0] and 0 <= pin_x < ag_.glyphs.shape[1]
                                       and ag_.monster_tracker.monster_mask[pin_y, pin_x])
                        had_invis = bool(0 <= pin_y < ag_.glyphs.shape[0] and 0 <= pin_x < ag_.glyphs.shape[1]
                                         and ag_.glyphs[pin_y, pin_x] in G.INVISIBLE_MON)
                        quiet_throws = 0
                        for _step in range(100):
                            if _v9_active_adj(ag_) or ag_.blstats.hitpoints * 2 < ag_.blstats.max_hitpoints or ag_.character.prop.blind:
                                break
                            if (int(ag_.blstats.y), int(ag_.blstats.x)) != stance_bp:
                                break
                            ag_.inventory.items.update(force=True)
                            coin = next((i for i in ag_.inventory.items if i.category == nh.COIN_CLASS and i.count > 0), None)
                            if coin is None:
                                break
                            acted_bar = True
                            try:
                                ag_.fire(coin, d_bp)
                            except (AgentPanic, AssertionError):
                                break
                            m_bar = ag_.message or ''
                            if 'You kill' in m_bar or 'is killed' in m_bar:
                                ag_.log(f'SOKO_DROP_ELIM_V8 killed pinned blocker on {lv} after {_step + 1} coins!')
                                break
                            if any(w in m_bar for w in ('hit', 'miss', 'hurt', 'thud', 'something')):
                                quiet_throws = 0
                            else:
                                quiet_throws += 1
                                if quiet_throws >= (25 if had_invis else 6):
                                    break
                            if had_invis and (_step + 1) % 15 == 0:
                                try:
                                    ag_.direction(d_bp)
                                    if (int(ag_.blstats.y), int(ag_.blstats.x)) != stance_bp:
                                        ag_.log(f'SOKO_DROP_ELIM_V8 cleared invisible blocker on {lv} after {_step + 1} coins!')
                                        break
                                except (AgentPanic, AssertionError):
                                    break
                            if had_mon and 0 <= pin_y < ag_.glyphs.shape[0] and 0 <= pin_x < ag_.glyphs.shape[1]:
                                if not ag_.monster_tracker.monster_mask[pin_y, pin_x]:
                                    break
                        if acted_bar:
                            for d_ in ('_bh_block', '_endgame_refused', '_endgame_refused_t', '_bh_back', '_bh_offtable'):
                                self.__dict__.pop(d_, None)
                            raise AgentPanic('soko drop v8 barrage')
        have_e_pre = self._soko_41_earth_scroll_count()
        _earth_dl_cnt = self.__dict__.get('_soko_earth_deadlock_count', {})
        _earth_rd_cnt = self.__dict__.get('_soko_earth_read_count', {})
        _earth_max_rd = 2 if lv == (Level.SOKOBAN, 1) else 1
        _earth_dl_ok = (
            _earth_rd_cnt.get(lv, 0) < _earth_max_rd
            and _earth_dl_cnt.get(lv, 0) < max(3, _earth_max_rd + 1)
        )
        if (lv in ((Level.SOKOBAN, 1), (Level.SOKOBAN, 2), (Level.SOKOBAN, 3)) and _earth_dl_ok and (not getattr(self, '_soko_hole_rescue_failed', False) or (have_e_pre >= 1))):
            lv_obj = self.agent.current_level()
            bl_ = self.agent.blstats
            bmap_ = self.soko_boulders()
            n_b_ = int(bmap_.sum())
            holes_s_ = set((int(yy), int(xx)) for yy, xx in zip(*utils.isin(lv_obj.objects, G.TRAPS).nonzero())) | set(getattr(lv_obj, 'soko_holes', ()))
            n_h_ = len(holes_s_)
            has_gray_stone = any(
                i.objs and i.category == nh.GEM_CLASS
                and any(o.name in ('luckstone', 'loadstone', 'touchstone', 'flint') for o in i.objs)
                and not (i.is_unambiguous() and i.object.name in ('touchstone', 'flint'))
                for i in self.agent.inventory.items
            )
            _max_nh_earth = 18 if (lv == (Level.SOKOBAN, 1)) else 8
            dk4_deadlock = bool(
                1 <= n_h_ <= _max_nh_earth and (n_b_ < n_h_ or 'no solution' in reason or 'no more moves' in reason)
            )
            dk4_is_top = bool(lv == (Level.SOKOBAN, 1))
            _earth_h_lim = Hunger.FAINTING if (dk4_is_top) else Hunger.WEAK
            if (((n_b_ < n_h_ and 1 <= n_h_ - n_b_ <= 6) or dk4_deadlock)
                    and bl_.hunger_state < _earth_h_lim
                    and not self.agent.character.prop.blind
                    and not self.agent.character.prop.hallu
                    and not self.agent.character.prop.polymorph
                    and (dk4_is_top or not has_gray_stone)
                    and (dk4_is_top or bl_.time >= getattr(self.agent, '_luck_penalty_until', -1))):
                # Find a reachable open 3x3 room center with a 2-step cardinal push exit
                dis_ = self.agent.bfs()
                H_, W_ = lv_obj.walkable.shape
                blocked_t = (utils.isin(lv_obj.objects, G.WALL | G.BARS | G.DOOR_CLOSED | G.STAIR_UP | G.STAIR_DOWN | G.TRAPS)
                             | bmap_)
                best_open = None
                best_relaxed = None
                for cy in range(2, H_ - 2):
                    for cx in range(2, W_ - 2):
                        if dis_[cy, cx] < 0 or blocked_t[cy, cx]:
                            continue
                        # Need at least one cardinal 2-step exit so we can push out of the boulder ring
                        edir = None
                        for ddy, ddx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            ny, nx = cy + ddy, cx + ddx
                            ey, ex = cy + 2 * ddy, cx + 2 * ddx
                            if (0 <= ey < H_ and 0 <= ex < W_
                                    and lv_obj.walkable[ny, nx] and not blocked_t[ny, nx]
                                    and lv_obj.walkable[ey, ex] and not blocked_t[ey, ex]):
                                edir = (ddy, ddx)
                                break
                        if edir is None:
                            continue
                        if lv_obj.walkable[cy - 1:cy + 2, cx - 1:cx + 2].all() and not blocked_t[cy - 1:cy + 2, cx - 1:cx + 2].any():
                            cand = (int(dis_[cy, cx]), cy, cx, edir)
                            if best_open is None or cand[0] < best_open[0]:
                                best_open = cand
                        else:
                            free_nb = int((lv_obj.walkable[cy - 1:cy + 2, cx - 1:cx + 2] & ~blocked_t[cy - 1:cy + 2, cx - 1:cx + 2]).sum()) - 1
                            _min_free_nb = 2 if (dk4_is_top) else 4
                            if free_nb >= _min_free_nb:
                                cand_r = (-free_nb, int(dis_[cy, cx]), cy, cx, edir)
                                if best_relaxed is None or cand_r < best_relaxed:
                                    best_relaxed = cand_r
                if best_open is None and best_relaxed is not None:
                    best_open = (best_relaxed[1], best_relaxed[2], best_relaxed[3], best_relaxed[4])
                if best_open is not None:
                    _, cy, cx, edir = best_open
                    self.__dict__.setdefault('_soko_earth_deadlock_used', set()).add(lv)
                    _ec = self.__dict__.setdefault('_soko_earth_deadlock_count', {})
                    _ec[lv] = _ec.get(lv, 0) + 1
                    have_e = self._soko_41_earth_scroll_count() >= 1
                    self._soko_hole_rescue = {
                        'mode': 'open_room',
                        'target_lv': lv,
                        'stance': (cy, cx),
                        'exit_dir': edir,
                        'phase': 'plug' if have_e else 'fetch_44',
                        'need_scrolls': 1,
                        'checked_cells': [],
                        'started': int(bl_.time),
                        'tries': 0,
                        'unreach': 0,
                    }
                    self.agent.log(
                        f'SOKO_DROP_RESCUE_V3 open-room earth rescue instead of dropping {lv} ({reason}): '
                        f'boulders={n_b_} holes={n_h_} stance={(cy, cx)} exit_dir={edir} phase={self._soko_hole_rescue["phase"]}'
                    )
                    raise AgentPanic('sokoban open-room earth rescue')
        # (2026-09-30) SOKO_PIT_WALK: the entry level's traps are pits, not holes (sokoban.des soko4-*), and a Sokoban pit
        # is crawled out of like any other (trap.c climb_pit; no sokoban_guilt): a dead entry board still leads up. dev50:
        # 3 of 8 'no solution' drops were entry levels (s20802: an ogre lord's scroll of earth walled the pits off)
        if lv == (Level.SOKOBAN, 4) and self.__dict__.setdefault('_pit_walk_tries', {}).get(lv, 0) < 2:
            self._pit_walk_tries[lv] = self._pit_walk_tries.get(lv, 0) + 1
            self._soko_pit_walk = lv
            self._pw_start = self.agent.blstats.time
            self._pw_stuck = 0
            self._pw_breaks = 0
            self._pw_dig_tries = 0
            self._pw_pea_wait = 0
            self._pw_pea_retreats = 0
            self._pw_retreat_until = -1
            self._pw_push_tries = 0
            self._pw_sq_tries = 0
            self.agent.log(f'SOKO PIT_WALK instead of dropping the entry level ({reason}): walking through the pits to <')
            raise AgentPanic('sokoban pit walk')
        if lv in ((Level.SOKOBAN, 2), (Level.SOKOBAN, 3)) and lv not in self.__dict__.get('_bt_failed', set()):
            # Hole-free 0-1 BFS breakthrough to '<' on 4:3/4:2 strictly as last resort before dropping Sokoban
            # (dig.c:218 fractures Sokoban boulders; trap.c:sokoban_guilt -1 Luck, never steps onto unfilled holes).
            nb_up = self._soko_bt_min_boulders()
            if nb_up is not None and (nb_up == 0 or self._bt_pick() is not None or self._bt_strike() is not None):
                self._soko_breakthrough = lv
                self._bt_start = self.agent.blstats.time
                self._bt_breaks = 0
                self._bt_tries = 0
                self.agent.log(f'SOKO BREAKTHROUGH on {lv} to < ({nb_up} boulders) instead of dropping ({reason})')
                raise AgentPanic('sokoban breakthrough upper')
        row = self._soko_screen_row(y if y is not None else self.agent.blstats.y)
        self.agent.log(f'SOKO DROP {lv} reason={reason} msg={(self.agent.message or "")[:90]!r} row={row!r}')
        if os.environ.get("JF_SOKO_BLOCK_TRACE") == "1":
            self.agent.log('SOKO TRACE inventory at drop: ' + '; '.join(
                f'{i.text}{" [equipped]" if i.equipped else ""}' for i in self.agent.inventory.items))
        self.__dict__.setdefault('_soko_dropped', set()).add(lv)
        self.agent.stats_logger.log_event('sokoban_dropped')
        self.milestone = Milestone(int(self.milestone) + 1)
        self._stop_after_soko()
        raise AgentPanic(f'sokoban level dropped: {reason}')


    _BT_PRIZE = {'soko-4a': [(42, 15), (42, 17), (42, 19)], 'soko-4b': [(42, 14), (42, 16), (42, 18)]}  # (x, tty row)


    def _soko_drop_rescue_v6(self, reason):
        """SOKO_DROP_RESCUE_V6: strictly inside _soko_drop() (0% pre-drop divergence).
        Recovers blocked-monster drops across 4:1-4:4 via:
          (1) Zero-Luck gold-coin barrage ('t $ <dir>') + offensive wands with periodic push-probes
          (2) Unconditional pick-axe/mattock/striking break on the blocking boulder if spare boulder exists
        """
        import re
        import time
        ag = self.agent
        lv_obj = ag.current_level()
        lv = lv_obj.key()
        if lv[0] != Level.SOKOBAN:
            return
        bl = ag.blstats
        _PASSIVE_SESSILE = frozenset({
            'floating eye', 'brown pudding', 'black pudding',
            'blue jelly', 'spotted jelly', 'ochre jelly',
            'acid blob', 'gelatinous cube', 'gas spore', 'shrieker',
            'violet fungus', 'yellow mold', 'brown mold', 'green mold', 'red mold',
        })
        _active_adj = any(
            max(abs(int(m[1]) - int(bl.y)), abs(int(m[2]) - int(bl.x))) <= 1
            and not ag.monster_tracker.peaceful_monster_mask[m[1], m[2]]
            and (m[3] is None or (getattr(m[3], 'mmove', 12) > 0 and getattr(m[3], 'mname', '') not in _PASSIVE_SESSILE))
            for m in ag.get_visible_monsters()
        )
        if bl.hunger_state >= Hunger.FAINTING or ag.character.prop.polymorph or ag.character.prop.blind or _active_adj:
            return
        bmap = self.soko_boulders()
        H, W = bmap.shape
        holes_s = set((int(yy), int(xx)) for yy, xx in zip(*utils.isin(lv_obj.objects, G.TRAPS).nonzero())) | set(getattr(lv_obj, 'soko_holes', ()))
        boulders_s = set((int(yy), int(xx)) for yy, xx in zip(*bmap.nonzero()))
        holes_s -= boulders_s

        # 1) Identify target push (stance_y, stance_x) -> boulder (b_y, b_x)
        target = None
        m = re.search(r'move \((\d+),\s*(\d+)\)->\((\d+),\s*(\d+)\)', str(reason))
        if m is not None:
            x1, y1, x2, y2 = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            # BotHack emits boulder_from -> boulder_to: (x1, y1) is the boulder and (x2, y2) is its destination.
            if 0 <= y1 - 1 < H and 0 <= x1 < W and bmap[y1 - 1, x1]:
                bby, bbx = y1 - 1, x1
                dy_, dx_ = (y2 - 1) - bby, x2 - bbx
                sy, sx = bby - dy_, bbx - dx_
                if 0 <= sy < H and 0 <= sx < W:
                    target = (sy, sx, bby, bbx)
            elif 0 <= y2 - 1 < H and 0 <= x2 < W and bmap[y2 - 1, x2]:
                target = (y1 - 1, x1, y2 - 1, x2)
        if target is None:
            last_bp = getattr(self, '_last_soko_blocked_push', None)
            if last_bp is not None and last_bp[0] == lv:
                _, ax, ay, bx, by, _ = last_bp
                if 0 <= by - 1 < H and 0 <= bx < W and bmap[by - 1, bx]:
                    target = (int(ay - 1), int(ax), int(by - 1), int(bx))
                elif 0 <= ay - 1 < H and 0 <= ax < W and bmap[ay - 1, ax]:
                    bby, bbx = int(ay - 1), int(ax)
                    dy_, dx_ = int(by - 1) - bby, int(bx) - bbx
                    if 0 <= bby - dy_ < H and 0 <= bbx - dx_ < W:
                        target = (bby - dy_, bbx - dx_, bby, bbx)
        if target is None and getattr(lv_obj, 'soko_blocks', None):
            dis = ag.bfs()
            for (py, px) in sorted(lv_obj.soko_blocks):
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    bby, bbx = int(py) - dy, int(px) - dx
                    sy, sx = bby - dy, bbx - dx
                    if (0 <= bby < H and 0 <= bbx < W and bmap[bby, bbx]
                            and 0 <= sy < H and 0 <= sx < W and int(dis[sy, sx]) >= 0):
                        target = (sy, sx, bby, bbx)
                        break
                if target is not None:
                    break
        def _clear_and_resume(why_tag, bpos):
            if getattr(lv_obj, 'soko_blocks', None):
                lv_obj.soko_blocks = set()
                lv_obj.soko_unreach_blocks = set()
            for d_ in ('_bh_block', '_endgame_refused', '_endgame_refused_t', '_bh_back', '_bh_offtable', '_endgame_plan'):
                self.__dict__.pop(d_, None)
            self.__dict__.get('_soko_recover_mode', set()).discard(lv)
            self.__dict__.get('_recover_fail', set()).clear()
            ag.log(f'SOKO_DROP_RESCUE_V6 {why_tag} rescued {lv} at boulder {bpos}')
            raise AgentPanic(f'soko drop v6 {why_tag}')

        def _find_break_tool():
            ag.inventory.items.update(force=True)
            can_dig_hand = not ag.hands_welded() and not getattr(ag, '_pick_unusable', False)
            shield_bp = ag.inventory.items.off_hand
            shield_cursed = bool(shield_bp is not None and shield_bp.is_armor() and shield_bp.status == Item.CURSED)
            all_inv = list(flatten_items(ag.inventory.items))
            t_ = None
            if can_dig_hand:
                t_ = next((i for i in all_inv if i.is_unambiguous() and i.object.name == 'pick-axe' and i.status != Item.CURSED), None)
                if t_ is None and not shield_cursed:
                    t_ = next((i for i in all_inv if i.is_unambiguous() and i.object.name == 'dwarvish mattock' and i.status != Item.CURSED), None)
            if t_ is None:
                _ok_brk_wands = ('striking',)
                t_ = next((i for i in all_inv if i.is_wand() and i.is_unambiguous() and i.object.name in _ok_brk_wands
                           and not ag.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
            return t_

        have_earth = self._soko_41_earth_scroll_count()
        _v7_earth_avail = bool(
            lv == (Level.SOKOBAN, 1) and lv not in self.__dict__.get('_soko_earth_deadlock_used', set()) and not getattr(self, '_soko_hole_rescue_failed', False)
        )
        can_spare = (len(boulders_s) - 1 >= len(holes_s)) or (have_earth >= 1) or (_v7_earth_avail and len(boulders_s) >= len(holes_s))

        if target is not None:
            sy, sx, bby, bbx = target
            bp_key = (lv, bby, bbx)
            d_bp = ag.calc_direction(sy, sx, bby, bbx)
            dy_bp, dx_bp = bby - sy, bbx - sx

            def _walk_to_stance():
                if (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx):
                    return True
                try:
                    if int(ag.bfs()[sy, sx]) >= 0:
                        ag.go_to(sy, sx)
                except (AgentPanic, AssertionError):
                    pass
                return (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx)

            def _probe_push():
                if not _walk_to_stance():
                    return False
                try:
                    ag.move(d_bp)
                except (AgentPanic, AssertionError):
                    pass
                bmap_now = self.soko_boulders()
                return (int(ag.blstats.y), int(ag.blstats.x)) != (sy, sx) or not bool(bmap_now[bby, bbx])

            # Phase 1: Safe known offensive wand + bag-aware ammo/coin/junk barrage with push-probes
            tried_wand = self.__dict__.setdefault('_soko_v6_wand_tried', set())
            if bp_key not in tried_wand:
                tried_wand.add(bp_key)
                ok_atk = {'cold', 'fire', 'lightning', 'magic missile', 'death'}
                def _v6_junk_item():
                    best_m = None
                    try:
                        best_m = ag.inventory.get_best_melee_weapon()
                    except Exception:  # noqa: BLE001
                        best_m = None
                    for i in ag.inventory.items:
                        if i.equipped or i.shop_status == Item.UNPAID or i == best_m:
                            continue
                        if i.category in (nh.COIN_CLASS, nh.FOOD_CLASS, nh.POTION_CLASS):
                            continue
                        txt_ = i.text or ''
                        if ('Excalibur' in txt_ or 'Stormbringer' in txt_ or 'Mjollnir' in txt_
                                or getattr(i, 'dmg_bonus', None) is not None):
                            continue
                        _v6_ban = (
                            'pick-axe', 'dwarvish mattock', 'unicorn horn', 'earth',
                            'scare monster', 'bag of holding', 'sack', 'oilskin sack',
                            'luckstone', 'loadstone', 'touchstone',
                            # NetHack 3.6.7 dothrow.c:1974-1976: breaking a thrown mirror costs -2 Luck
                            # (blocking prayer for 1,200 turns!); also protect fragile/valuable tools & amulets.
                            'mirror', 'crystal ball', 'expensive camera', 'magic lamp',
                            'magic marker', 'egg', 'amulet of reflection', 'amulet of life saving',
                        )
                        if i.objs and any(o.name in _v6_ban for o in i.objs):
                            continue
                        if 'looking glass' in txt_.lower() or 'mirror' in txt_.lower():
                            continue
                        if i.category == nh.TOOL_CLASS and i.is_container():
                            continue
                        if i.category == nh.WAND_CLASS and i.is_unambiguous() and not ag.inventory.is_known_empty(i):
                            continue
                        return i
                    return None
                all_p1 = list(flatten_items(ag.inventory.items))
                # Unpack 1 attack wand, thrown projectile stack, or gold coins from bags if none in main pack
                for cand_b in all_p1:
                    _in_main = any(x is cand_b for x in ag.inventory.items)
                    if _in_main or cand_b.shop_status == Item.UNPAID:
                        continue
                    is_aw = (cand_b.is_wand() and cand_b.is_unambiguous() and cand_b.object.name in ok_atk
                             and not ag.inventory.is_known_empty(cand_b) and cand_b.comment != 'EMPT')
                    is_pr = cand_b.is_thrown_projectile() and cand_b.count > 0
                    if is_aw or is_pr:
                        try:
                            ag.inventory.move_to_inventory(cand_b)
                            ag.inventory.items.update(force=True)
                        except (AgentPanic, AssertionError):
                            pass
                        break
                has_w = any(
                    i.is_wand() and i.is_unambiguous() and i.object.name in ok_atk
                    and i.shop_status != Item.UNPAID
                    and not ag.inventory.is_known_empty(i) and i.comment != 'EMPT'
                    and not (callable(getattr(i, 'has_known_empty_charges', None)) and i.has_known_empty_charges())
                    for i in ag.inventory.items
                )
                has_ammo = any(
                    (i.is_thrown_projectile() or i.category == nh.COIN_CLASS) and i.count > 0 and not i.equipped
                    for i in ag.inventory.items
                )
                has_junk = _v6_junk_item() is not None
                if (has_w or has_ammo or has_junk) and _walk_to_stance():
                    threw = 0
                    quiet_bar = 0
                    pin_y, pin_x = bby + dy_bp, bbx + dx_bp
                    _v6_max_shots = 25
                    _v6_quiet_lim = 6
                    for _ in range(_v6_max_shots):
                        bl_i = ag.blstats
                        _adj_stop = (
                            ag.hostile_near(1)
                        )
                        if (_adj_stop or bl_i.hitpoints * 5 < bl_i.max_hitpoints * 3
                                or ag.character.prop.blind or bl_i.hunger_state >= Hunger.WEAK
                                or (int(bl_i.y), int(bl_i.x)) != (sy, sx)):
                            break
                        vis_i = ag.get_visible_monsters()
                        atk_w = next((
                            i for i in ag.inventory.items
                            if i.is_wand() and i.is_unambiguous() and i.object.name in ok_atk
                            and i.shop_status != Item.UNPAID
                            and not ag.inventory.is_known_empty(i) and i.comment != 'EMPT'
                            and not (callable(getattr(i, 'has_known_empty_charges', None)) and i.has_known_empty_charges())
                            and ag.wand_ray_self_safe(i, i.object.name, dy_bp, dx_bp, vis_i)
                        ), None)
                        if atk_w is not None:
                            threw += 1
                            try:
                                ag.zap(atk_w, d_bp)
                            except (AgentPanic, AssertionError):
                                break
                            if 'Nothing happens' in (ag.message or '') or 'You wrest' in (ag.message or ''):
                                ag.inventory.mark_empty(atk_w)
                        else:
                            proj_i = next((i for i in ag.inventory.items if i.is_thrown_projectile() and i.count > 0 and not i.equipped), None)
                            if proj_i is None:
                                # NetHack 3.6.7 dokick.c:289 ghitm(): thrown gold coins deal 0 damage (only wake/bribe).
                                # Throw real damaging junk items (spare weapons, gems, tools) instead of wasting shots on gold.
                                proj_i = _v6_junk_item()
                            if proj_i is None:
                                break
                            threw += 1
                            try:
                                ag.fire(proj_i, d_bp)
                            except (AgentPanic, AssertionError):
                                break
                        m_bar = ag.message or ''
                        if 'You kill' in m_bar or 'is killed' in m_bar or 'You destroy' in m_bar:
                            ag.log(f'SOKO_DROP_RESCUE_V6 barrage killed blocker on {lv} after {threw} shots!')
                            _clear_and_resume('wand_kill', (bby, bbx))
                        if any(w in m_bar for w in ('hit', 'miss', 'hurt', 'burn', 'freez', 'shock', 'strike', 'zap', 'thud', 'something')):
                            quiet_bar = 0
                        else:
                            quiet_bar += 1
                            if quiet_bar >= _v6_quiet_lim:
                                break
                        if threw % (20) == 0:
                            if _probe_push():
                                _clear_and_resume('wand_push', (bby, bbx))
                    if threw > 0 and _probe_push():
                        _clear_and_resume('wand_push', (bby, bbx))

            # Phase 1b (SOKO_TELEPORT_WAND_RESCUE_V1): NetHack 3.6.7 zap.c:295-300,1995-1998,
            # teleport.c:1228-1582, dat/sokoban.des:12 — wand of teleportation works in Sokoban with
            # 0 Luck penalty and 0% MR, relocating both the blocking boulder (rloco) and the pinned
            # monster behind it (u_teleport_mon) without losing a boulder!
            tried_tp = self.__dict__.setdefault('_soko_v6_tp_tried', set())
            if bp_key not in tried_tp:
                ag.inventory.items.update(force=True)
                tp_w = next((
                    i for i in flatten_items(ag.inventory.items)
                    if i.is_wand() and i.is_unambiguous() and i.object.name == 'teleportation'
                    and i.shop_status != Item.UNPAID
                    and not ag.inventory.is_known_empty(i) and i.comment != 'EMPT'
                    and not (callable(getattr(i, 'has_known_empty_charges', None)) and i.has_known_empty_charges())
                ), None)
                if tp_w is not None:
                    tried_tp.add(bp_key)
                    if not any(x is tp_w for x in ag.inventory.items):
                        try:
                            tp_w = ag.inventory.move_to_inventory(tp_w)
                            ag.inventory.items.update(force=True)
                        except (AgentPanic, AssertionError):
                            tp_w = None
                    if tp_w is not None and _walk_to_stance():
                        ag.log(f'SOKO_TELEPORT_WAND_RESCUE_V1 zapping {tp_w.text!r} at pinned boulder {(bby, bbx)} dir={d_bp}')
                        try:
                            ag.zap(tp_w, d_bp)
                        except (AgentPanic, AssertionError):
                            pass
                        m_tp = ag.message or ''
                        if 'Nothing happens' in m_tp or 'You wrest' in m_tp:
                            ag.inventory.mark_empty(tp_w)
                        if ag.glyphs[bby, bbx] not in G.BOULDER:
                            if lv_obj.objects[bby, bbx] in G.BOULDER:
                                lv_obj.objects[bby, bbx] = SS.S_room
                            _clear_and_resume('tp_wand', (bby, bbx))

            # Phase 2: Unconditional pick-axe / dwarvish mattock / wand of striking / digging boulder break when spare boulder exists.
            # Defer an unknown-BUC two-handed dwarvish mattock until AFTER Phase 2b boulder squeeze when wearing a
            # shield or wielding Excalibur/enchanted weapon (prevents cursed 2H mattock welding suicide: s979000032, s975200287).
            tried_brk = self.__dict__.setdefault('_soko_v6_break_tried', set())
            deferred_unid_mattock = None
            if bp_key not in tried_brk and can_spare:
                tool = _find_break_tool()
                _sh_v6 = ag.inventory.items.off_hand
                _mh_v6 = ag.inventory.items.main_hand
                _risky_unid_mattock = bool(
                    tool is not None and tool.is_unambiguous()
                    and tool.object.name == 'dwarvish mattock'
                    and not getattr(tool, 'buc_seen', False)
                    and ((_sh_v6 is not None and _sh_v6.is_armor() and _sh_v6.equipped)
                         or (_mh_v6 is not None and ('Excalibur' in (_mh_v6.text or '')
                                                     or bool(re.search(r'\+[1-9]', _mh_v6.text or '')))))
                )
                if _risky_unid_mattock:
                    deferred_unid_mattock = tool
                elif tool is not None:
                    tried_brk.add(bp_key)
                    if not any(x is tool for x in ag.inventory.items):
                        try:
                            ag.inventory.move_to_inventory(tool)
                            ag.inventory.items.update(force=True)
                        except (AgentPanic, AssertionError):
                            pass
                    if _walk_to_stance():
                        tag_v6 = self.__dict__.get('_bh_tags', {}).get(lv, 'v6')
                        r_brk = self._soko_dig_break(sx, sy + 1, bbx, bby + 1, tag_v6, last_resort=True, drop_rescue=True)
                        if r_brk is not None:
                            _clear_and_resume('pick_break', (bby, bbx))

            # Phase 2b (SOKO_SQUEEZE_PINNED_V1): NetHack 3.6.7 hack.c:367-375, 1647-1710, 3023-3096,
            # dat/sokoban.des:21 — drop excess weight <= carrying_capacity - 850 (or empty), squeeze
            # orthogonally onto the blocking boulder (-1 Luck), melee-clear the pinned monster behind
            # it, step back to stance, recover all dropped gear, and resume solving!
            # Allow up to 5 attempts per (lv, bby, bbx) so multi-monster queues (s979000177) or
            # high-HP blockers (winged gargoyle on s979000296) complete instead of dropping Sokoban.
            tried_sq = self.__dict__.setdefault('_soko_v6_squeeze_cnt', {})
            if tried_sq.get(bp_key, 0) < 5 and (sy, sx) not in holes_s:
                pin_y, pin_x = bby + dy_bp, bbx + dx_bp
                if (0 <= pin_y < H and 0 <= pin_x < W
                        and lv_obj.objects[pin_y, pin_x] not in (G.WALL | G.BARS | G.DOOR_CLOSED)
                        and _walk_to_stance()):
                    tried_sq[bp_key] = tried_sq.get(bp_key, 0) + 1
                    sq_ok = self._soko_squeeze_pinned_clear(sy, sx, bby, bbx, pin_y, pin_x, d_bp)
                    if sq_ok or _probe_push():
                        _clear_and_resume('squeeze_kill', (bby, bbx))

            # Phase 2c: Fallback to deferred unknown-BUC mattock ONLY after ALL 5 squeeze attempts fail
            # (prevents welding a cursed 2H mattock on squeeze attempt #1 before retrying squeeze: s975200287).
            if deferred_unid_mattock is not None and tried_sq.get(bp_key, 0) >= 5 and bp_key not in tried_brk and can_spare:
                tried_brk.add(bp_key)
                tool = _find_break_tool()
                if tool is not None:
                    if not any(x is tool for x in ag.inventory.items):
                        try:
                            ag.inventory.move_to_inventory(tool)
                            ag.inventory.items.update(force=True)
                        except (AgentPanic, AssertionError):
                            pass
                    if _walk_to_stance():
                        tag_v6 = self.__dict__.get('_bh_tags', {}).get(lv, 'v6')
                        r_brk = self._soko_dig_break(sx, sy + 1, bbx, bby + 1, tag_v6, last_resort=True, drop_rescue=True)
                        if r_brk is not None:
                            _clear_and_resume('pick_break', (bby, bbx))

        # Phase 3: Deadlock boulder-break (no solution / no more moves) when spare boulder exists & removal makes board solvable
        tried_dl = self.__dict__.setdefault('_soko_v6_dl_tried', set())
        dl_key = (lv, frozenset(boulders_s))
        if dl_key not in tried_dl and can_spare and len(boulders_s) > len(holes_s):
            if getattr(lv_obj, 'soko_blocks', None):
                # Prune stale/reachable soko_blocks before testing deadlock solvability
                _dis_dl0 = ag.bfs()
                _mons_dl0 = ag.monster_tracker.monster_mask
                for _sb in list(lv_obj.soko_blocks):
                    _sby, _sbx = _sb
                    if (not (0 <= _sby < H and 0 <= _sbx < W)
                            or not _mons_dl0[_sb]
                            or int(_dis_dl0[_sb]) >= 0
                            or any(0 <= _sby + ddy < H and 0 <= _sbx + ddx < W and int(_dis_dl0[_sby + ddy, _sbx + ddx]) >= 0
                                   for ddy in (-1, 0, 1) for ddx in (-1, 0, 1) if (ddy or ddx))):
                        lv_obj.soko_blocks.discard(_sb)
            tool = _find_break_tool()
            tp_dl_wand = None
            if tool is None:
                ag.inventory.items.update(force=True)
                tp_dl_wand = next((
                    i for i in flatten_items(ag.inventory.items)
                    if i.is_wand() and i.is_unambiguous() and i.object.name == 'teleportation'
                    and i.status != Item.CURSED and not ag.inventory.is_known_empty(i) and i.comment != 'EMPT'
                ), None)
            if tool is not None or tp_dl_wand is not None:
                tried_dl.add(dl_key)
                dis = ag.bfs()
                cands_dl = []
                for (bby, bbx) in sorted(boulders_s):
                    best_st = None
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        sy, sx = bby + dy, bbx + dx
                        if (0 <= sy < H and 0 <= sx < W and int(dis[sy, sx]) >= 0
                                and (sy, sx) not in boulders_s and (sy, sx) not in holes_s):
                            st = (int(dis[sy, sx]), sy, sx)
                            if best_st is None or st < best_st:
                                best_st = st
                    if best_st is not None:
                        cands_dl.append((best_st[0], best_st[1], best_st[2], bby, bbx))
                cands_dl.sort()
                t_dl = time.monotonic()
                for _, sy, sx, bby, bbx in cands_dl[:14]:
                    if time.monotonic() - t_dl > 8.0:
                        break
                    if self._soko_solvable_without((bby, bbx), max_sec=2.0):
                        use_item = tool if tool is not None else tp_dl_wand
                        if not any(x is use_item for x in ag.inventory.items):
                            try:
                                ag.inventory.move_to_inventory(use_item)
                                ag.inventory.items.update(force=True)
                            except (AgentPanic, AssertionError):
                                pass
                        try:
                            if (int(ag.blstats.y), int(ag.blstats.x)) != (sy, sx) and int(ag.bfs()[sy, sx]) >= 0:
                                ag.go_to(sy, sx)
                        except (AgentPanic, AssertionError):
                            pass
                        if (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx):
                            if tool is not None:
                                tag_v6 = self.__dict__.get('_bh_tags', {}).get(lv, 'v6')
                                r_brk = self._soko_dig_break(sx, sy + 1, bbx, bby + 1, tag_v6, last_resort=True, drop_rescue=True)
                                if r_brk is not None:
                                    _clear_and_resume('deadlock_pick_break', (bby, bbx))
                            elif tp_dl_wand is not None:
                                d_tp = ag.calc_direction(sy, sx, bby, bbx)
                                ag.log(f'SOKO_DROP_ELIM_V13 zapping {tp_dl_wand.text!r} at deadlocked boulder {(bby, bbx)} (0 Luck)')
                                try:
                                    ag.zap(tp_dl_wand, d_tp)
                                    ag.update_state(allow_update=True, allow_callbacks=False)
                                except (AgentPanic, AssertionError):
                                    pass
                                if 'Nothing happens' in (ag.message or '') or 'You wrest' in (ag.message or ''):
                                    ag.inventory.mark_empty(tp_dl_wand)
                                if ag.glyphs[bby, bbx] not in G.BOULDER:
                                    if lv_obj.objects[bby, bbx] in G.BOULDER:
                                        lv_obj.objects[bby, bbx] = SS.S_room
                                    _clear_and_resume('deadlock_tp_wand', (bby, bbx))
                        break
                # Phase 3b: After an open-room scroll of earth created a dense 3x3 ring (s975200079, s975200250, s979000165),
                # breaking 1 boulder may not yet make the whole board single-break solvable, so break up to 6 closest
                # clustered boulders while >=2 surplus boulders remain before dropping.
                eu_cnt = self.__dict__.setdefault('_soko_v6_earth_unblock_cnt', {})
                if (lv in self.__dict__.get('_soko_earth_deadlock_used', set())
                        and len(boulders_s) >= len(holes_s) + 2
                        and tool is not None
                        and eu_cnt.get(lv, 0) < 6
                        and cands_dl):
                    # Prefer breaking a boulder adjacent to other boulders (opens earth-ring clusters) then closest.
                    cands_eu = sorted(
                        cands_dl,
                        key=lambda t: (
                            -sum(1 for dy_, dx_ in ((-1, 0), (1, 0), (0, -1), (0, 1)) if (t[3] + dy_, t[4] + dx_) in boulders_s),
                            t[0],
                        ),
                    )
                    _, sy_e, sx_e, bby_e, bbx_e = cands_eu[0]
                    eu_cnt[lv] = eu_cnt.get(lv, 0) + 1
                    if not any(x is tool for x in ag.inventory.items):
                        try:
                            ag.inventory.move_to_inventory(tool)
                            ag.inventory.items.update(force=True)
                        except (AgentPanic, AssertionError):
                            pass
                    try:
                        if (int(ag.blstats.y), int(ag.blstats.x)) != (sy_e, sx_e) and int(ag.bfs()[sy_e, sx_e]) >= 0:
                            ag.go_to(sy_e, sx_e)
                    except (AgentPanic, AssertionError):
                        pass
                    if (int(ag.blstats.y), int(ag.blstats.x)) == (sy_e, sx_e):
                        tag_v6 = self.__dict__.get('_bh_tags', {}).get(lv, 'v6')
                        r_brk = self._soko_dig_break(
                            sx_e, sy_e + 1, bbx_e, bby_e + 1, tag_v6,
                            last_resort=True, drop_rescue=True, earth_unblock=True,
                        )
                        if r_brk is not None:
                            _clear_and_resume('earth_unblock_break', (bby_e, bbx_e))


    def _soko_squeeze_pinned_clear(self, sy, sx, bby, bbx, pin_y, pin_x, d_bp):
        """SOKO_SQUEEZE_PINNED_V1 (NetHack 3.6.7 hack.c:367-375, 1647-1710, 3023-3096, dat/sokoban.des:21):
        Drop excess weight <= carrying_capacity - 850 (or empty inventory), squeeze orthogonally
        onto blocking boulder (bby, bbx), melee-clear the pinned monster at (pin_y, pin_x),
        step back to (sy, sx), and recover all dropped gear in a guaranteed finally block."""
        from collections import Counter
        ag = self.agent
        bl = ag.blstats
        if (bl.hitpoints < max(35, int(bl.max_hitpoints * 0.55))
                or bl.hunger_state >= Hunger.WEAK
                or ag.character.prop.blind
                or ag.character.prop.hallu
                or ag.character.prop.polymorph
                or (int(getattr(bl, 'prop_mask', 0)) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN))):
            return False
        if (int(bl.y), int(bl.x)) != (sy, sx):
            return False
        ag.inventory.items.update(force=True)
        cap = int(ag.character.carrying_capacity)
        # hack.c:368: (!invent || inv_weight() <= -850) where inv_weight() = wt - weight_cap()
        budget = cap - 851  # 1-aum safety margin below cap - 850

        # Pre-check mandatory non-droppable weight (cursed worn armor/accessories/welded weapon/loadstone)
        inv_list = list(ag.inventory.items)
        fixed_items = []
        for it in inv_list:
            if it.equipped and it.status == Item.CURSED:
                fixed_items.append(it)
            elif not it.equipped and not it.can_be_dropped_from_inventory():
                fixed_items.append(it)
        # If budget < 0 (cap <= 870), only !invent can squeeze; abort if anything cannot be dropped
        if budget < 0 and (fixed_items or ag.hands_welded()):
            return False
        fixed_wt = sum(int(i.weight()) for i in fixed_items)
        if budget >= 0 and fixed_wt > budget:
            return False

        # Choose items to KEEP by slot/text (inventory.items.update(force=True) refreshes Item objects)
        keep_slots = set()
        keep_texts = set()
        kept_wt = fixed_wt
        for it in fixed_items:
            keep_texts.add(it.text)
        main_w = ag.inventory.items.main_hand
        light_w_text = None
        if main_w is not None and budget >= 0:
            mw_wt = int(main_w.weight())
            if main_w in fixed_items or kept_wt + mw_wt <= budget:
                keep_slots.add('main_hand')
                if main_w not in fixed_items:
                    kept_wt += mw_wt
        if ('main_hand' not in keep_slots and budget >= 10
                and not ag.hands_welded()
                and (main_w is None or main_w.status != Item.CURSED)):
            # When Excalibur (40 aum) exceeds tight Str+Con budget (e.g. cap=875 -> budget=24 on s975200210),
            # temporarily wield the best light uncursed melee weapon fitting inside budget instead of going unarmed.
            _lw_pref = ('silver dagger', 'elven dagger', 'athame', 'dagger', 'orcish dagger', 'knife', 'scalpel', 'worm tooth')
            lw_cands = []
            for it in inv_list:
                if (it.equipped or it.category != nh.WEAPON_CLASS or it.status == Item.CURSED
                        or not it.objs or int(it.weight()) <= 0 or kept_wt + int(it.weight()) > budget):
                    continue
                nm_l = it.object.name if it.is_unambiguous() else it.objs[0].name
                rk = _lw_pref.index(nm_l) if nm_l in _lw_pref else len(_lw_pref)
                lw_cands.append((rk, int(it.weight()), it))
            if lw_cands:
                lw_cands.sort(key=lambda x: (x[0], x[1]))
                lw_pick = lw_cands[0][2]
                light_w_text = lw_pick.text
                keep_slots.add('main_hand')
                kept_wt += int(lw_pick.weight())
        bf_tool = next(
            (i for i in inv_list if i not in fixed_items and i.objs and i.objs[0].name in self._MB_TOOLS
             and not i.equipped and i.status != Item.CURSED and not getattr(ag, '_feye_blindfold_stuck', False)),
            None,
        )
        keep_bf_text = None
        if bf_tool is not None and budget >= 0 and kept_wt + int(bf_tool.weight()) <= budget:
            keep_bf_text = bf_tool.text
            kept_wt += int(bf_tool.weight())

        # Keep light equipped armor that fits in remaining budget (respecting cloak -> suit -> shirt layering)
        for sl_name in ('suit', 'shirt', 'off_hand', 'helm', 'gloves', 'boots', 'cloak'):
            arm = getattr(ag.inventory.items, sl_name, None)
            if arm is None or budget < 0:
                continue
            if arm in fixed_items:
                keep_slots.add(sl_name)
                continue
            aw = int(arm.weight())
            if kept_wt + aw <= budget:
                keep_slots.add(sl_name)
                kept_wt += aw
        # If suit or shirt must come off, cloak must also come off first (NetHack do_wear.c layering)
        if ag.inventory.items.suit is not None and 'suit' not in keep_slots:
            keep_slots.discard('cloak')
        if ag.inventory.items.shirt is not None and 'shirt' not in keep_slots:
            keep_slots.discard('cloak')
            keep_slots.discard('suit')

        # Snapshot floor items at (sy, sx) before dropping so recovery picks up exactly what we dropped
        try:
            ag.inventory.get_items_below_me()
        except (AgentPanic, AssertionError):
            return False
        pre_below = Counter(i.text for i in (ag.inventory.items_below_me or ()))
        had_excal_pre = any('Excalibur' in (i.text or '') for i in flatten_items(ag.inventory.items))
        dropped_texts = set()
        did_drop = False
        put_on_bf = False
        swapped_light_w = False
        cleared = False

        def _sync_state():
            ag.update_state(allow_update=True, allow_callbacks=False)
            ag.inventory.items.update(force=True)

        def _drop_unequipped(allow_bf=True):
            nonlocal did_drop
            _sync_state()
            kept_bf_once = False
            to_d = []
            for i in ag.inventory.items:
                if i.equipped or not i.can_be_dropped_from_inventory():
                    continue
                if allow_bf and keep_bf_text is not None and not kept_bf_once and i.text == keep_bf_text:
                    kept_bf_once = True
                    continue
                if budget >= 0 and i.category == nh.COIN_CLASS and int(i.weight()) == 0:
                    continue
                to_d.append(i)
            if to_d:
                for it_d in to_d:
                    dropped_texts.add(it_d.text)
                ag.inventory.drop(to_d, smart=False)
                did_drop = True
                _sync_state()

        def _takeoff_for_squeeze(slots_to_keep):
            # Respect NetHack do_wear.c outer->inner order: cloak before suit/shirt, suit before shirt
            _sync_state()
            need_suit = (ag.inventory.items.suit is not None and 'suit' not in slots_to_keep)
            need_shirt = (ag.inventory.items.shirt is not None and 'shirt' not in slots_to_keep)
            slot_order = []
            if need_suit or need_shirt:
                slot_order.append('cloak')
            if need_shirt:
                slot_order.append('suit')
            for sl_n in ('suit', 'shirt', 'off_hand', 'boots', 'helm', 'gloves', 'cloak'):
                if sl_n not in slots_to_keep and sl_n not in slot_order:
                    slot_order.append(sl_n)
            for sl_n in slot_order:
                _sync_state()
                a_it = getattr(ag.inventory.items, sl_n, None)
                if a_it is None or not a_it.equipped or a_it.status == Item.CURSED:
                    continue
                if sl_n == 'gloves' and ag.hands_welded():
                    continue
                try:
                    ok_to = ag.inventory.takeoff(a_it)
                    _sync_state()
                    # Inventory.takeoff() returns None on success and False ONLY when cursed!
                    if ok_to is False:
                        break
                except (AgentPanic, AssertionError):
                    break

        def _drop_all_possible():
            nonlocal did_drop
            _takeoff_for_squeeze(set())
            _sync_state()
            # NetHack 3.6.7 hack.c:368: !invent boulder squeeze for Str+Con<=32 (cap<=850) requires
            # removing uncursed rings/amulets too (safe after gloves are off above).
            for _ in range(4):
                acc = next(
                    (i for i in ag.inventory.items
                     if i.equipped and i.category in (nh.RING_CLASS, nh.AMULET_CLASS)
                     and i.status != Item.CURSED),
                    None,
                )
                if acc is None:
                    break
                a_let = ag.inventory.items.get_letter(acc)
                try:
                    with ag.atom_operation():
                        def _rem_acc(ch=a_let):
                            if 'What do you want to remove?' in (ag.single_message or ''):
                                yield ch
                        ag.step(A.Command.REMOVE, _rem_acc())
                    _sync_state()
                except (AgentPanic, AssertionError):
                    break
            mw = ag.inventory.items.main_hand
            if mw is not None and mw.status != Item.CURSED and not ag.hands_welded():
                try:
                    with ag.atom_operation():
                        ag.step(A.Command.WIELD)
                        if 'What do you want to wield?' in (ag.single_message or ''):
                            ag.type_text('-')
                except (AgentPanic, AssertionError):
                    pass
                _sync_state()
            _drop_unequipped(allow_bf=False)

        try:
            with ag.atom_operation(allow_update=True):
                ag.log(
                    f'SOKO_SQUEEZE_PINNED_V1 attempting boulder squeeze at {(bby, bbx)} '
                    f'from {(sy, sx)} (cap={cap}, budget={budget}, keep_slots={sorted(keep_slots)})'
                )
                if light_w_text is not None:
                    lw_cur = next((i for i in ag.inventory.items if not i.equipped and i.text == light_w_text), None)
                    if lw_cur is not None:
                        try:
                            ag.inventory.wield(lw_cur)
                            _sync_state()
                            if ag.inventory.items.main_hand is not None and ag.inventory.items.main_hand.text == light_w_text:
                                swapped_light_w = True
                        except (AgentPanic, AssertionError):
                            pass
                _drop_unequipped(allow_bf=True)
                _takeoff_for_squeeze(keep_slots)
                _drop_unequipped(allow_bf=True)
                # If budget < 0 (!invent squeeze), also unwield and drop main_hand
                if budget < 0:
                    _drop_all_possible()

                if (int(ag.blstats.y), int(ag.blstats.x)) != (sy, sx):
                    return False

                # Step 1: Orthogonal squeeze onto boulder (bby, bbx)
                ag.direction(d_bp)
                _sync_state()
                if (int(ag.blstats.y), int(ag.blstats.x)) != (bby, bbx):
                    # Fallback 1: drop down to weapon-only (handles slight weight underestimation)
                    if budget >= 40 and ag.inventory.items.main_hand is not None:
                        _takeoff_for_squeeze({'main_hand'})
                        _drop_unequipped(allow_bf=False)
                        if (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx):
                            ag.direction(d_bp)
                            _sync_state()
                    # Fallback 2: drop entire inventory (!invent in hack.c:368 works even with wounded legs)
                    if (int(ag.blstats.y), int(ag.blstats.x)) != (bby, bbx):
                        _drop_all_possible()
                        if (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx):
                            ag.direction(d_bp)
                            _sync_state()

                if (int(ag.blstats.y), int(ag.blstats.x)) == (bby, bbx):
                    m_sq = (ag.message or '').lower()
                    if 'squeeze' in m_sq:
                        ag._luck_penalty_until = max(
                            getattr(ag, '_luck_penalty_until', -1),
                            (int(ag.blstats.time) // 600 + 1) * 600 + 2,
                        )
                    elif 'move the boulder' in m_sq or 'falls into' in m_sq or 'plug' in m_sq:
                        cleared = True

                    # Step 2: Melee-clear the pinned monster at (pin_y, pin_x) from on top of the boulder
                    pea_waits = 0
                    for step_i in range(25):
                        if cleared or (int(ag.blstats.y), int(ag.blstats.x)) != (bby, bbx):
                            break
                        bl_f = ag.blstats
                        if (bl_f.hitpoints < max(30, int(bl_f.max_hitpoints * 0.45))
                                or bl_f.hunger_state >= Hunger.WEAK
                                or (int(getattr(bl_f, 'prop_mask', 0)) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN))):
                            break
                        g_pin = int(ag.glyphs[pin_y, pin_x])
                        if nh.glyph_is_monster(g_pin):
                            pm = MON.permonst(g_pin)
                            mname = getattr(pm, 'mname', '')
                            if ag.monster_tracker.peaceful_monster_mask[pin_y, pin_x]:
                                pea_waits += 1
                                if pea_waits <= 2:
                                    ag.search()
                                    continue
                                if not (self._soko_safe_clear_peaceful(pin_y, pin_x)
                                        and bl_f.hitpoints * 2 >= bl_f.max_hitpoints):
                                    if pea_waits > 4:
                                        break
                                    ag.search()
                                    continue
                            if mname == 'floating eye':
                                if not ag.character.prop.blind:
                                    bf_cur = next(
                                        (i for i in ag.inventory.items if i.objs and i.objs[0].name in self._MB_TOOLS
                                         and not i.equipped and i.status != Item.CURSED),
                                        None,
                                    )
                                    if bf_cur is None or getattr(ag, '_feye_blindfold_stuck', False):
                                        break
                                    b_let = ag.inventory.items.get_letter(bf_cur)
                                    with ag.atom_operation():
                                        def _put_bf():
                                            if 'What do you want to put on?' in (ag.single_message or ''):
                                                yield b_let
                                        ag.step(A.Command.PUTON, _put_bf())
                                    _sync_state()
                                    if not ag.character.prop.blind:
                                        break
                                    put_on_bf = True
                            elif mname == 'gas spore' and bl_f.hitpoints <= 32:
                                break
                            elif ag.inventory.items.main_hand is None and (
                                    getattr(pm, 'mlevel', 0) > 9
                                    or mname in ('cockatrice', 'chickatrice', 'floating eye', 'acid blob',
                                                 'green slime', 'black pudding', 'brown pudding', 'spotted jelly',
                                                 'ochre jelly', 'blue jelly', 'rust monster', 'disenchanter')):
                                break
                            pea_stop = False
                            allow_pea_clear = (
                                self._soko_safe_clear_peaceful(pin_y, pin_x)
                                and bl_f.hitpoints * 2 >= bl_f.max_hitpoints
                            )
                            with ag.atom_operation():
                                ag.step(A.Command.FIGHT)
                                ag.direction(d_bp)
                                if 'Really attack' in (ag.single_message or ''):
                                    if allow_pea_clear:
                                        ag.type_text('y')
                                        ag._luck_penalty_until = max(
                                            getattr(ag, '_luck_penalty_until', -1),
                                            (int(ag.blstats.time) // 600 + 1) * 600 + 2,
                                        )
                                    else:
                                        ag.type_text('n')
                                        pea_stop = True
                            _sync_state()
                            if pea_stop:
                                break
                            m_f = ag.message or ''
                            if 'You kill' in m_f or 'is killed' in m_f or 'You destroy' in m_f or 'thin air' in m_f:
                                if not nh.glyph_is_monster(int(ag.glyphs[pin_y, pin_x])):
                                    cleared = True
                                    break
                        elif g_pin in G.INVISIBLE_MON or step_i == 0 or (step_i < 4):
                            pea_stop = False
                            allow_pea_invis = (
                                self._soko_safe_clear_peaceful(pin_y, pin_x)
                                and bl_f.hitpoints * 2 >= bl_f.max_hitpoints
                            )
                            with ag.atom_operation():
                                ag.step(A.Command.FIGHT)
                                ag.direction(d_bp)
                                if 'Really attack' in (ag.single_message or ''):
                                    if allow_pea_invis:
                                        ag.type_text('y')
                                        ag._luck_penalty_until = max(
                                            getattr(ag, '_luck_penalty_until', -1),
                                            (int(ag.blstats.time) // 600 + 1) * 600 + 2,
                                        )
                                    else:
                                        ag.type_text('n')
                                        pea_stop = True
                            _sync_state()
                            if pea_stop:
                                break
                            m_f = ag.message or ''
                            if 'You kill' in m_f or 'is killed' in m_f or 'You destroy' in m_f or 'thin air' in m_f:
                                if not nh.glyph_is_monster(int(ag.glyphs[pin_y, pin_x])):
                                    cleared = True
                                    break
                            if 'strike at thin air' in m_f:
                                cleared = True
                                break
                        else:
                            cleared = True
                            break
        except (AgentPanic, AssertionError) as exc:
            ag.log(f'SOKO_SQUEEZE_PINNED_V1 interrupted: {exc}')
        finally:
            # Guaranteed recovery (inside atom_operation so preempts cannot interrupt gear restoration!)
            try:
                with ag.atom_operation(allow_update=True):
                    if put_on_bf and ag.character.prop.blind:
                        try:
                            ag.inventory.items.update(force=True)
                            worn_bf = next(
                                (i for i in ag.inventory.items if i.objs and i.objs[0].name in self._MB_TOOLS and i.equipped),
                                None,
                            )
                            if worn_bf is not None:
                                w_let = ag.inventory.items.get_letter(worn_bf)
                                with ag.atom_operation():
                                    def _rem_bf():
                                        if 'What do you want to remove?' in (ag.single_message or ''):
                                            yield w_let
                                    ag.step(A.Command.REMOVE, _rem_bf())
                                _sync_state()
                        except (AgentPanic, AssertionError):
                            pass
                    if (int(ag.blstats.y), int(ag.blstats.x)) == (bby, bbx):
                        d_back = ag.calc_direction(bby, bbx, sy, sx)
                        for _ in range(8):
                            if (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx):
                                break
                            try:
                                if ag.monster_tracker.monster_mask[sy, sx]:
                                    with ag.atom_operation():
                                        ag.step(A.Command.FIGHT)
                                        ag.direction(d_back)
                                        if 'Really attack' in (ag.single_message or ''):
                                            ag.type_text('n')
                                            break
                                    _sync_state()
                                else:
                                    ag.direction(d_back)
                                    _sync_state()
                            except (AgentPanic, AssertionError):
                                break
                    if did_drop and (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx):
                        for _ in range(6):
                            try:
                                ag.inventory.get_items_below_me()
                                below = list(ag.inventory.items_below_me or ())
                                if not below:
                                    break
                                rem_pre = Counter(pre_below)
                                to_pick = []
                                for it in below:
                                    if rem_pre.get(it.text, 0) > 0:
                                        rem_pre[it.text] -= 1
                                        continue
                                    if it.category == nh.FOOD_CLASS and 'corpse' in (it.text or '') and it.text not in dropped_texts:
                                        continue
                                    to_pick.append(it)
                                if not to_pick:
                                    break
                                ag.inventory.pickup(to_pick)
                                _sync_state()
                            except (AgentPanic, AssertionError):
                                break
            except (AgentPanic, AssertionError):
                pass
            if (did_drop or swapped_light_w) and (int(ag.blstats.y), int(ag.blstats.x)) == (sy, sx):
                try:
                    ag.inventory.items.update(force=True)
                    if ag.inventory.items.main_hand is None or swapped_light_w:
                        ag.wield_best_melee_weapon()
                    ag.inventory.wear_best_stuff().run()
                except (AgentPanic, AssertionError):
                    pass
            if did_drop:
                try:
                    ag.inventory.items.update(force=True)
                    has_excal_now = any('Excalibur' in (i.text or '') for i in flatten_items(ag.inventory.items))
                    left_on_floor = (
                        (int(ag.blstats.y), int(ag.blstats.x)) != (sy, sx)
                        or (had_excal_pre and not has_excal_now)
                    )
                    if left_on_floor and ag.glyphs[sy, sx] not in G.BOULDER:
                        pile_sq = (*ag.current_level().key(), sy, sx, int(ag.blstats.time))
                        piles_sq = ag.__dict__.setdefault('_were_piles', [])
                        if not any(p[:4] == pile_sq[:4] for p in piles_sq):
                            piles_sq.append(pile_sq)
                            ag.log(f'SOKO_SQUEEZE_PINNED_V1 queued gear recovery pile at {(sy, sx)}')
                except (AgentPanic, AssertionError):
                    pass
        ag.log(f'SOKO_SQUEEZE_PINNED_V1 finished at {(bby, bbx)}: cleared={cleared}')
        return cleared


    def _bt_pick(self):
        agent = self.agent
        if getattr(agent, '_pick_unusable', False):
            return None
        if agent.hands_welded():
            mh = agent.inventory.items.main_hand
            if mh is not None and mh.is_unambiguous() and mh.object.name in ('pick-axe', 'dwarvish mattock'):
                if mh.object.name == 'dwarvish mattock':
                    sh = agent.inventory.items.off_hand
                    if sh is not None and sh.is_armor() and sh.status == Item.CURSED:
                        return None
                return mh
            return None
        src = flatten_items(agent.inventory.items)
        for i in src:
            if i.is_unambiguous() and i.status != Item.CURSED and i.object.name in ('pick-axe', 'dwarvish mattock'):
                if i.object.name == 'dwarvish mattock':
                    sh = agent.inventory.items.off_hand
                    if sh is not None and sh.is_armor() and sh.status == Item.CURSED:
                        continue
                return i
        return None


    def _bt_strike(self):
        agent = self.agent
        names = ('striking', 'teleportation')
        src = flatten_items(agent.inventory.items)
        for i in src:
            if (i.is_wand() and i.is_unambiguous() and i.object.name in names
                    and i.status != Item.CURSED and not agent.inventory.is_known_empty(i)
                    and i.comment != 'EMPT'):
                return i
        return None


    def _soko_pit_walk_step(self):
        """SOKO_PIT_WALK: 4-way walk to the entry level's up stairs, through unfilled pits (crawling out takes a few
        turns) and around boulders. True: went up; False: acted; None: give up (then the level is dropped)."""
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        here = (int(bl.y), int(bl.x))
        ups = set((int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP).nonzero()))
        if not ups:
            agent.log('SOKO PIT_WALK no up stairs known')
            return None
        if here in ups:
            agent.log(f'SOKO PIT_WALK at the up stairs after {bl.time - self._pw_start} turns: going up')
            agent.direction('<')
            return True
        _pw_max_t = 2000
        if bl.time - self._pw_start > _pw_max_t or self._pw_stuck > 40:
            agent.log(f'SOKO PIT_WALK gives up ({bl.time - self._pw_start} turns, stuck {self._pw_stuck})')
            return None
        walls = utils.isin(lv.objects, G.WALL) | utils.isin(agent.glyphs, G.WALL) | \
            utils.isin(lv.objects, G.BARS) | utils.isin(agent.glyphs, G.BARS)
        boulders = utils.isin(agent.glyphs, G.BOULDER) | utils.isin(lv.objects, G.BOULDER)
        passable = ~walls & ~boulders & (lv.walkable | utils.isin(lv.objects, G.TRAPS) |
                                          utils.isin(lv.objects, G.STAIR_UP) | (lv.objects == -1) |
                                          (utils.isin(lv.objects, G.DOOR_CLOSED)))
        from collections import deque
        prev = {here: None}
        q = deque([here])
        goal = None
        doors = utils.isin(lv.objects, G.DOORS) | getattr(lv, 'intact_doors', np.zeros_like(passable))
        HH, WW = passable.shape
        blocked = lambda c: not (0 <= c[0] < HH and 0 <= c[1] < WW) or not passable[c]
        while q:
            c = q.popleft()
            if c in ups:
                goal = c
                break
            # (2026-09-30) 8-way like hack.c test_move: a diagonal step never squeezes between two blocked orthogonal
            # squares (walls/boulders; Sokoban forbids it) and never enters or leaves a doorway (dev64 s10321: '4-way
            # path' found none, the entry level and with it Sokoban were dropped)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                n = (c[0] + dy, c[1] + dx)
                if n in prev or blocked(n):
                    continue
                if dy and dx and (doors[c] or doors[n] or (blocked((c[0] + dy, c[1])) and blocked((c[0], c[1] + dx)))):
                    continue
                prev[n] = c
                q.append(n)
        if goal is None:
            res = self._soko_pit_walk_break_step(ups, walls, here)
            if res is not None:
                return res
            res_p = self._soko_pit_walk_push_step(ups, walls, boulders, here, prev)
            if res_p is not None:
                return res_p
            res_sq = self._soko_pit_walk_squeeze_unblock(ups, walls, boulders, here, prev)
            if res_sq is not None:
                return res_sq
            agent.log(f'SOKO PIT_WALK no path to {sorted(ups)}')
            return None
        c = goal
        while prev[c] != here:
            c = prev[c]
        if lv.objects[c] in G.DOOR_CLOSED or agent.glyphs[c] in G.DOOR_CLOSED:
            d_cd = agent.calc_direction(here[0], here[1], c[0], c[1])
            try:
                agent.open_door(d_cd)
            except (AgentPanic, AssertionError):
                pass
            if lv.objects[c] in G.DOOR_CLOSED or agent.glyphs[c] in G.DOOR_CLOSED:
                try:
                    with agent.atom_operation():
                        agent.step(A.Command.KICK)
                        agent.direction(d_cd)
                except (AgentPanic, AssertionError):
                    pass
            self._pw_stuck = 0 if (lv.objects[c] not in G.DOOR_CLOSED and agent.glyphs[c] not in G.DOOR_CLOSED) else self._pw_stuck + 1
            return False
        peaceful = getattr(agent.monster_tracker, 'peaceful_monster_mask', None)
        if int(bl.time) < getattr(self, '_pw_retreat_until', -1):
            pea_pos = getattr(self, '_pw_pea_pos', None)
            if pea_pos is not None:
                d_now = abs(here[0] - pea_pos[0]) + abs(here[1] - pea_pos[1])
                if d_now < 4:
                    best_step = None
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nb = (here[0] + dy, here[1] + dx)
                        if blocked(nb) or (peaceful is not None and peaceful[nb]):
                            continue
                        if agent.monster_tracker.monster_mask[nb]:
                            continue
                        d_nb = abs(nb[0] - pea_pos[0]) + abs(nb[1] - pea_pos[1])
                        deg = sum(1 for ay_, ax_ in ((-1, 0), (1, 0), (0, -1), (0, 1))
                                  if not blocked((nb[0] + ay_, nb[1] + ax_)))
                        score = (d_nb, deg)
                        if best_step is None or score > best_step[0]:
                            best_step = (score, nb)
                    if best_step is not None and best_step[0][0] > d_now:
                        agent.direction(agent.calc_direction(here[0], here[1], best_step[1][0], best_step[1][1]))
                        self._pw_stuck = 0
                        return False
            agent.search()
            return False
        if peaceful is not None and peaceful[c]:
            # Try routing around the peaceful monster before waiting 1 turn for it to move.
            prev2 = {here: None}
            q2 = deque([here])
            goal2 = None
            while q2:
                u = q2.popleft()
                if u in ups:
                    goal2 = u
                    break
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                    n = (u[0] + dy, u[1] + dx)
                    if n in prev2 or blocked(n) or peaceful[n]:
                        continue
                    if dy and dx and (doors[u] or doors[n] or (blocked((u[0] + dy, u[1])) and blocked((u[0], u[1] + dx)))):
                        continue
                    prev2[n] = u
                    q2.append(n)
            if goal2 is not None:
                c2 = goal2
                while prev2[c2] != here:
                    c2 = prev2[c2]
                c = c2
            else:
                pw_w = getattr(self, '_pw_pea_wait', 0) + 1
                self._pw_pea_wait = pw_w
                pw_r = getattr(self, '_pw_pea_retreats', 0)
                if pw_w >= 6 and pw_r < 5:
                    self._pw_pea_retreats = pw_r + 1
                    self._pw_pea_wait = 0
                    self._pw_pea_pos = c
                    self._pw_retreat_until = int(bl.time) + 12
                    self._pw_stuck = 0
                    agent.log(f'SOKO PIT_WALK retreating from peaceful blocker at {c} '
                              f'({self._pw_pea_retreats}/5)')
                    return False
                if pw_r >= 5:
                    if (self._soko_safe_clear_peaceful(c[0], c[1])
                            and bl.hitpoints * 2 >= bl.max_hitpoints
                            and not agent.character.prop.polymorph):
                        agent.log(f'SOKO PIT_WALK clearing peaceful blocker at {c} after {pw_r} retreats')
                        agent._luck_penalty_until = max(
                            getattr(agent, '_luck_penalty_until', -1),
                            (int(bl.time) // 600 + 1) * 600 + 2,
                        )
                        try:
                            with agent.atom_operation():
                                agent.step(A.Command.FIGHT)
                                agent.direction(agent.calc_direction(here[0], here[1], c[0], c[1]))
                                if 'Really attack' in (agent.single_message or ''):
                                    agent.type_text('y')
                            self._pw_stuck = 0
                            return False
                        except (AgentPanic, AssertionError):
                            pass
                    agent.search()
                    self._pw_stuck += 1
                    return False
                agent.search()
                return False
        else:
            self._pw_pea_wait = 0
        t0 = int(agent.blstats.time)
        agent.direction(agent.calc_direction(here[0], here[1], c[0], c[1]))
        moved = (int(agent.blstats.y), int(agent.blstats.x)) != here
        if not moved and int(agent.blstats.time) == t0:
            # 0-turn bump (e.g. declined 'Really attack the peaceful monster? [yn] (n)'):
            # advance 1 turn so it can step out of the corridor instead of burning 41 stucks in 0t.
            agent.search()
        self._pw_stuck = 0 if moved else self._pw_stuck + 1
        return False
        agent.direction(agent.calc_direction(here[0], here[1], c[0], c[1]))
        self._pw_stuck = 0 if (int(agent.blstats.y), int(agent.blstats.x)) != here else self._pw_stuck + 1
        return False


    def _soko_pit_walk_can_reach_ups(self, start, ups, walls, boulders_grid):
        """4-way + legal Sokoban 8-way BFS test from `start` to any square in `ups`."""
        from collections import deque
        lv = self.agent.current_level()
        passable = (~walls & ~boulders_grid & (
            lv.walkable | utils.isin(lv.objects, G.TRAPS)
            | utils.isin(lv.objects, G.STAIR_UP) | utils.isin(lv.objects, G.DOOR_CLOSED)
            | (lv.objects == -1)
        ))
        doors = utils.isin(lv.objects, G.DOORS) | getattr(lv, 'intact_doors', np.zeros_like(passable))
        HH, WW = passable.shape
        if not (0 <= start[0] < HH and 0 <= start[1] < WW) or not passable[start]:
            return False
        seen = {start}
        q = deque([start])
        while q:
            c = q.popleft()
            if c in ups:
                return True
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                n = (c[0] + dy, c[1] + dx)
                if n in seen or not (0 <= n[0] < HH and 0 <= n[1] < WW) or not passable[n]:
                    continue
                if dy and dx:
                    c1 = (c[0] + dy, c[1])
                    c2 = (c[0], c[1] + dx)
                    b1 = not (0 <= c1[0] < HH and 0 <= c1[1] < WW) or not passable[c1]
                    b2 = not (0 <= c2[0] < HH and 0 <= c2[1] < WW) or not passable[c2]
                    if doors[c] or doors[n] or (b1 and b2):
                        continue
                seen.add(n)
                q.append(n)
        return False


    def _soko_pit_walk_push_step(self, ups, walls, boulders, here, reach_prev):
        """SOKO_DROP_ELIM_V13: 0-tool, 0-Luck 1-boulder push unblock during 4:4 PIT_WALK.
        If pushing a reachable boulder 1 tile orthogonally (including into a pit) opens a
        boulder-free path to `<`, walk to its push stance and push it."""
        agent = self.agent
        lv = agent.current_level()
        if getattr(self, '_pw_push_tries', 0) >= 6:
            return None
        HH, WW = boulders.shape
        traps = utils.isin(lv.objects, G.TRAPS)
        closed_d = utils.isin(lv.objects, G.DOOR_CLOSED) | utils.isin(agent.glyphs, G.DOOR_CLOSED)
        mons = getattr(getattr(agent, 'monster_tracker', None), 'monster_mask', None)
        if mons is None:
            mons = np.zeros_like(boulders, dtype=bool)
        cands = []
        for s_pos in reach_prev:
            sy, sx = s_pos
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                by, bx = sy + dy, sx + dx
                ny, nx = by + dy, bx + dx
                if not (0 <= by < HH and 0 <= bx < WW and boulders[by, bx]):
                    continue
                if not (0 <= ny < HH and 0 <= nx < WW):
                    continue
                if walls[ny, nx] or boulders[ny, nx] or closed_d[ny, nx] or mons[ny, nx]:
                    continue
                if not (lv.walkable[ny, nx] or traps[ny, nx]):
                    continue
                b_next = boulders.copy()
                b_next[by, bx] = False
                if not traps[ny, nx]:
                    b_next[ny, nx] = True
                opens = self._soko_pit_walk_can_reach_ups((by, bx), ups, walls, b_next)
                if not opens and not traps[ny, nx]:
                    # Also allow 2-step straight push (e.g. pushing a boulder out of a 1-wide choke into a room)
                    n2y, n2x = ny + dy, nx + dx
                    if (0 <= n2y < HH and 0 <= n2x < WW and not walls[n2y, n2x]
                            and not boulders[n2y, n2x] and not closed_d[n2y, n2x]
                            and not mons[n2y, n2x] and (lv.walkable[n2y, n2x] or traps[n2y, n2x])):
                        b_next2 = boulders.copy()
                        b_next2[by, bx] = False
                        if not traps[n2y, n2x]:
                            b_next2[n2y, n2x] = True
                        opens = self._soko_pit_walk_can_reach_ups((ny, nx), ups, walls, b_next2)
                if opens:
                    # Distance from hero to stance s_pos
                    d_steps = 0
                    cur_p = s_pos
                    while cur_p != here and reach_prev.get(cur_p) is not None:
                        cur_p = reach_prev[cur_p]
                        d_steps += 1
                    cands.append((d_steps, s_pos, (by, bx)))
        if not cands:
            return None
        cands.sort()
        _, stance, bpos = cands[0]
        if here != stance:
            c = stance
            while reach_prev[c] != here:
                c = reach_prev[c]
            if agent.monster_tracker.monster_mask[c]:
                agent.search()
                return False
            agent.direction(agent.calc_direction(here[0], here[1], c[0], c[1]))
            self._pw_stuck = 0 if (int(agent.blstats.y), int(agent.blstats.x)) != here else self._pw_stuck + 1
            return False
        self._pw_push_tries = getattr(self, '_pw_push_tries', 0) + 1
        agent.log(f'SOKO PIT_WALK 1-push unblock: pushing boulder {bpos} from {stance}')
        agent.direction(agent.calc_direction(here[0], here[1], bpos[0], bpos[1]))
        moved = (int(agent.blstats.y), int(agent.blstats.x)) != here
        self._pw_stuck = 0 if moved else self._pw_stuck + 1
        return False


    def _soko_pit_walk_squeeze_unblock(self, ups, walls, boulders, here, reach_prev):
        """SOKO_DROP_ELIM_V13 (NetHack 3.6.7 hack.c:368, 105-378): 0-tool Squeeze-Push-Unblock
        when 4:4 PIT_WALK is sealed by a boulder wall and no pick-axe/striking/1-push exists (s979000144).
        Drops excess weight at stance S, squeezes orthogonally onto neck boulder B, pushes
        perpendicular neighbor boulder(s) aside, pushes B out of the neck, steps back to S,
        and recovers 100% of dropped gear in a guaranteed finally block."""
        from collections import Counter
        ag = self.agent
        lv = ag.current_level()
        bl = ag.blstats
        if getattr(self, '_pw_sq_tries', 0) >= 3:
            return None
        if (bl.hitpoints < max(35, int(bl.max_hitpoints * 0.55))
                or bl.hunger_state >= Hunger.WEAK
                or ag.character.prop.blind
                or ag.character.prop.hallu
                or ag.character.prop.polymorph
                or (int(getattr(bl, 'prop_mask', 0)) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN))):
            return None
        HH, WW = boulders.shape
        traps = utils.isin(lv.objects, G.TRAPS)
        closed_d = utils.isin(lv.objects, G.DOOR_CLOSED) | utils.isin(ag.glyphs, G.DOOR_CLOSED)
        mons = getattr(getattr(ag, 'monster_tracker', None), 'monster_mask', None)
        if mons is None:
            mons = np.zeros_like(boulders, dtype=bool)

        def _is_floor_like(p):
            y_, x_ = p
            return (0 <= y_ < HH and 0 <= x_ < WW and not walls[y_, x_]
                    and not closed_d[y_, x_] and (lv.walkable[y_, x_] or traps[y_, x_]))

        plan = None
        for s_pos in reach_prev:
            sy, sx = s_pos
            if traps[sy, sx]:
                continue
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                B = (sy + dy, sx + dx)
                if not (0 <= B[0] < HH and 0 <= B[1] < WW and boulders[B]):
                    continue
                # Perpendicular axis for sliding B out of the choke
                pdy, pdx = (0, 1) if dy != 0 else (1, 0)
                L = (B[0] - pdy, B[1] - pdx)
                R = (B[0] + pdy, B[1] + pdx)
                L2 = (L[0] - pdy, L[1] - pdx)
                R2 = (R[0] + pdy, R[1] + pdx)
                if not (_is_floor_like(L) and _is_floor_like(R)):
                    continue
                if mons[L] or mons[R]:
                    continue
                L_has_b = bool(boulders[L])
                R_has_b = bool(boulders[R])
                L_push_ok = (not L_has_b) or (_is_floor_like(L2) and not boulders[L2] and not mons[L2])
                R_push_ok = (not R_has_b) or (_is_floor_like(R2) and not boulders[R2] and not mons[R2])
                if not (L_push_ok and R_push_ok):
                    continue
                # Try both final placements of B (into R or into L)
                for push_B_into_R in (True, False):
                    b_after = boulders.copy()
                    b_after[B] = False
                    if L_has_b:
                        # Only push a side boulder if needed (pushing both if both exist)
                        pass
                    # Exact step plan:
                    # - Case A: push B into R (need R empty & L empty so hero can stand on L and push B->R)
                    # - Case B: push B into L (need L empty & R empty so hero can stand on R and push B->L)
                    if push_B_into_R:
                        if R_has_b:
                            b_after[R] = False
                            if not traps[R2]:
                                b_after[R2] = True
                        if L_has_b:
                            b_after[L] = False
                            if not traps[L2]:
                                b_after[L2] = True
                        if not traps[R]:
                            b_after[R] = True
                    else:
                        if L_has_b:
                            b_after[L] = False
                            if not traps[L2]:
                                b_after[L2] = True
                        if R_has_b:
                            b_after[R] = False
                            if not traps[R2]:
                                b_after[R2] = True
                        if not traps[L]:
                            b_after[L] = True
                    if self._soko_pit_walk_can_reach_ups(s_pos, ups, walls, b_after):
                        d_steps = 0
                        cur_p = s_pos
                        while cur_p != here and reach_prev.get(cur_p) is not None:
                            cur_p = reach_prev[cur_p]
                            d_steps += 1
                        cand = (d_steps, s_pos, B, L, R, L_has_b, R_has_b, push_B_into_R)
                        if plan is None or cand[0] < plan[0]:
                            plan = cand
        if plan is None:
            return None
        _, stance, B, L, R, L_has_b, R_has_b, push_B_into_R = plan
        if here != stance:
            c = stance
            while reach_prev[c] != here:
                c = reach_prev[c]
            if ag.monster_tracker.monster_mask[c]:
                ag.search()
                return False
            ag.direction(ag.calc_direction(here[0], here[1], c[0], c[1]))
            self._pw_stuck = 0 if (int(ag.blstats.y), int(ag.blstats.x)) != here else self._pw_stuck + 1
            return False

        # Pre-check weight budget (hack.c:368: !invent || inv_weight() <= -850)
        ag.inventory.items.update(force=True)
        cap = int(ag.character.carrying_capacity)
        budget = cap - 855
        fixed_items = []
        for it in ag.inventory.items:
            if it.equipped and it.status == Item.CURSED:
                fixed_items.append(it)
            elif it.equipped and it.category in (nh.RING_CLASS, nh.AMULET_CLASS):
                fixed_items.append(it)
            elif not it.equipped and not it.can_be_dropped_from_inventory():
                fixed_items.append(it)
        if budget < 0 and (fixed_items or ag.hands_welded()):
            return None
        if budget >= 0 and sum(int(i.weight()) for i in fixed_items) > budget:
            return None

        self._pw_sq_tries = getattr(self, '_pw_sq_tries', 0) + 1
        sy, sx = stance
        by, bx = B
        try:
            ag.inventory.get_items_below_me()
        except (AgentPanic, AssertionError):
            return None
        pre_below = Counter(i.text for i in (ag.inventory.items_below_me or ()))
        dropped_texts = set()
        did_drop = False

        def _sync_pw():
            ag.update_state(allow_update=True, allow_callbacks=False)
            ag.inventory.items.update(force=True)

        def _drop_unequipped_pw():
            nonlocal did_drop
            _sync_pw()
            to_d = [
                i for i in ag.inventory.items
                if not i.equipped and i.can_be_dropped_from_inventory()
                and not (budget >= 0 and i.category == nh.COIN_CLASS and int(i.weight()) == 0)
            ]
            if to_d:
                for it_d in to_d:
                    dropped_texts.add(it_d.text)
                ag.inventory.drop(to_d, smart=False)
                did_drop = True
                _sync_pw()

        def _strip_for_squeeze_pw():
            _sync_pw()
            for sl_n in ('cloak', 'suit', 'shirt', 'off_hand', 'boots', 'helm', 'gloves'):
                _sync_pw()
                a_it = getattr(ag.inventory.items, sl_n, None)
                if a_it is None or not a_it.equipped or a_it.status == Item.CURSED:
                    continue
                if sl_n == 'gloves' and ag.hands_welded():
                    continue
                try:
                    ok_to = ag.inventory.takeoff(a_it)
                    _sync_pw()
                    if ok_to is False:
                        break
                except (AgentPanic, AssertionError):
                    break
            mw = ag.inventory.items.main_hand
            if mw is not None and mw.status != Item.CURSED and not ag.hands_welded():
                try:
                    with ag.atom_operation():
                        ag.step(A.Command.WIELD)
                        if 'What do you want to wield?' in (ag.single_message or ''):
                            ag.type_text('-')
                except (AgentPanic, AssertionError):
                    pass
                _sync_pw()
            _drop_unequipped_pw()

        def _step_to(dst):
            cur_y, cur_x = int(ag.blstats.y), int(ag.blstats.x)
            ag.direction(ag.calc_direction(cur_y, cur_x, dst[0], dst[1]))
            _sync_pw()
            return (int(ag.blstats.y), int(ag.blstats.x)) == dst

        unblocked = False
        try:
            with ag.atom_operation(allow_update=True):
                ag.log(
                    f'SOKO PIT_WALK squeeze-unblock: S={stance} B={B} L={L}({int(L_has_b)}) '
                    f'R={R}({int(R_has_b)}) into_R={int(push_B_into_R)} cap={cap}'
                )
                _strip_for_squeeze_pw()
                if (int(ag.blstats.y), int(ag.blstats.x)) != stance:
                    return False
                if not _step_to(B):
                    return False
                ag._luck_penalty_until = max(
                    getattr(ag, '_luck_penalty_until', -1),
                    (int(ag.blstats.time) // 600 + 1) * 600 + 2,
                )
                # Push target side clear first, then stand on opposite side and push B into target side
                tgt, opp, tgt_has_b, opp_has_b = (R, L, R_has_b, L_has_b) if push_B_into_R else (L, R, L_has_b, R_has_b)
                if tgt_has_b:
                    if not _step_to(tgt):
                        return False
                    # Step back onto boulder B to reach opp
                    if not _step_to(B):
                        return False
                # Move to opp (pushing opp boulder aside if present)
                if not _step_to(opp):
                    return False
                # Push B into tgt -> B becomes empty and hero lands on B!
                if _step_to(B):
                    unblocked = True
                    if lv.objects[B] in G.BOULDER:
                        lv.objects[B] = SS.S_room
                # Return to stance S to recover all dropped gear
                if (int(ag.blstats.y), int(ag.blstats.x)) != stance:
                    if abs(int(ag.blstats.y) - sy) + abs(int(ag.blstats.x) - sx) == 1:
                        _step_to(stance)
        except (AgentPanic, AssertionError) as exc:
            ag.log(f'SOKO PIT_WALK squeeze-unblock interrupted: {exc}')
        finally:
            try:
                with ag.atom_operation(allow_update=True):
                    _sync_pw()
                    # Step back to stance S if 1 or 2 orthogonal steps away
                    for _ in range(3):
                        cy_, cx_ = int(ag.blstats.y), int(ag.blstats.x)
                        if (cy_, cx_) == stance:
                            break
                        if abs(cy_ - sy) + abs(cx_ - sx) == 1:
                            _step_to(stance)
                        elif (cy_, cx_) in (L, R):
                            _step_to(B)
                        else:
                            break
                    if (int(ag.blstats.y), int(ag.blstats.x)) == stance and did_drop:
                        ag.inventory.get_items_below_me()
                        rem = Counter(pre_below)
                        pick_back = []
                        for it_b in (ag.inventory.items_below_me or ()):
                            if it_b.is_corpse():
                                continue
                            if rem.get(it_b.text, 0) > 0:
                                rem[it_b.text] -= 1
                                continue
                            pick_back.append(it_b)
                        if pick_back:
                            try:
                                ag.inventory.pickup(pick_back)
                            except (AgentPanic, AssertionError):
                                pass
                        _sync_pw()
                        try:
                            ag.wield_best_melee_weapon()
                        except (AgentPanic, AssertionError):
                            pass
                        try:
                            ag.inventory.wear_best_stuff().run()
                        except (AgentPanic, AssertionError):
                            pass
                    elif did_drop:
                        # Record pile so SOKO_GEAR_AND_COCKATRICE_V1 / were_refetch recovers it safely
                        pile_sq = (*lv.key(), sy, sx, int(ag.blstats.time))
                        piles_sq = ag.__dict__.setdefault('_were_piles', [])
                        if not any(p[:4] == pile_sq[:4] for p in piles_sq):
                            piles_sq.append(pile_sq)
            except (AgentPanic, AssertionError):
                pass
        self._pw_stuck = 0 if unblocked else self._pw_stuck + 1
        return False


    def _soko_pit_walk_break_step(self, ups, walls, here):
        """SOKO_PIT_WALK_BREAK_V1: when 4:4 PIT_WALK has no boulder-free path to < (which would
        otherwise drop all of Sokoban), run a 4-way 0-1 BFS allowing <=2 boulder breaks with an
        uncursed pick-axe/mattock (dig.c:218, sokoban_guilt() -1 Luck)."""
        import heapq
        agent = self.agent
        lv = agent.current_level()
        bl = agent.blstats
        pw_breaks = getattr(self, '_pw_breaks', 0)
        pw_dig_tries = getattr(self, '_pw_dig_tries', 0)
        h_lim = Hunger.FAINTING
        pick = self._bt_pick()
        strike = self._bt_strike() if (pick is None) else None
        if pick is None and strike is None:
            return None
        max_pw_breaks = 10 if pick is not None else 5
        max_pw_tries = 30 if pick is not None else 18
        if pw_breaks >= max_pw_breaks or pw_dig_tries >= max_pw_tries or bl.hunger_state >= h_lim:
            return None
        boulders = utils.isin(agent.glyphs, G.BOULDER) | utils.isin(lv.objects, G.BOULDER)
        passable_b = ~walls & (lv.walkable | utils.isin(lv.objects, G.TRAPS) |
                               utils.isin(lv.objects, G.STAIR_UP) | boulders | (lv.objects == -1))
        hh, ww = passable_b.shape
        # Dijkstra keyed on (boulder_breaks, steps) so step count strictly decreases on every move
        # instead of oscillating East/West across equal-break ties (fixes s975200008).
        dist = {here: (0, 0)}
        prev = {here: None}
        pq = [(0, 0, here)]
        goal = None
        while pq:
            b0, s0, c = heapq.heappop(pq)
            if (b0, s0) != dist.get(c):
                continue
            if c in ups:
                goal = c
                break
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = c[0] + dy, c[1] + dx
                if not (0 <= ny < hh and 0 <= nx < ww) or not passable_b[ny, nx]:
                    continue
                nb = b0 + (1 if boulders[ny, nx] else 0)
                if nb > max_pw_breaks - pw_breaks:
                    continue
                nc = (nb, s0 + 1)
                n = (ny, nx)
                if nc < dist.get(n, (10**9, 10**9)):
                    dist[n] = nc
                    prev[n] = c
                    heapq.heappush(pq, (nb, s0 + 1, n))
        if goal is None or dist[goal][0] < 1:
            return None
        need_breaks = dist[goal][0]
        c = goal
        while prev[c] != here:
            c = prev[c]
        ny, nx = c
        if not boulders[ny, nx]:
            if agent.monster_tracker.monster_mask[ny, nx]:
                agent.search()
                return False
            agent.direction(agent.calc_direction(here[0], here[1], ny, nx))
            self._pw_stuck = 0 if (int(agent.blstats.y), int(agent.blstats.x)) != here else self._pw_stuck + 1
            return False
        d = agent.calc_direction(here[0], here[1], ny, nx)
        if pick is None and strike is not None:
            if not any(x is strike for x in agent.inventory.items):
                try:
                    strike = agent.inventory.move_to_inventory(strike)
                    agent.inventory.items.update(force=True)
                except (AgentPanic, AssertionError) as e:
                    agent.log(f'SOKO PIT_WALK extract strike failed: {e}')
                    return None
            agent.log(f'SOKO PIT_WALK zapping {strike.text!r} at blocking boulder {(ny, nx)} '
                      f'(need {need_breaks} break(s) to <)')
            self._pw_dig_tries = pw_dig_tries + 1
            try:
                agent.zap(strike, d)
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO PIT_WALK strike failed: {e}')
            if 'Nothing happens' in (agent.message or '') or 'You wrest' in (agent.message or ''):
                agent.inventory.mark_empty(strike)
        else:
            if not any(x is pick for x in agent.inventory.items):
                try:
                    pick = agent.inventory.move_to_inventory(pick)
                    agent.inventory.items.update(force=True)
                except (AgentPanic, AssertionError) as e:
                    agent.log(f'SOKO PIT_WALK extract pick failed: {e}')
                    return None
            shield = agent.inventory.items.off_hand
            if pick.object.name == 'dwarvish mattock' and shield is not None and shield.is_armor() and shield.equipped:
                agent.inventory.takeoff(shield)
                agent.inventory.items.update(force=True)
                pick = self._bt_pick()
                if pick is None:
                    return None
            agent.log(f'SOKO PIT_WALK breaking blocking boulder at {(ny, nx)} with {pick.object.name} '
                      f'(need {need_breaks} break(s) to <)')
            self._pw_dig_tries = pw_dig_tries + 1
            agent._luck_penalty_until = max(getattr(agent, '_luck_penalty_until', -1),
                                            (int(bl.time) // 600 + 1) * 600 + 2)
            try:
                with agent.atom_operation():
                    agent.step(A.Command.APPLY)
                    agent.type_text(agent.inventory.items.get_letter(pick))
                    for _ in range(4):
                        m = agent.single_message or ''
                        if 'In what direction do you want to dig' in m:
                            agent.direction(d)
                            break
                        if 'You are now wielding' in m or '--More--' in m or agent._observation['misc'][2]:
                            agent.type_text(' ')
                        else:
                            break
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO PIT_WALK dig failed: {e}')
            if 'welded to your hand' in (agent.message or ''):
                mh_pw = agent.inventory.items.main_hand
                if not ((mh_pw is not None and mh_pw.is_unambiguous() and mh_pw.object.name in ('pick-axe', 'dwarvish mattock'))):
                    agent._pick_unusable = True
        if agent.glyphs[ny, nx] not in G.BOULDER:
            used_tp = bool(pick is None and strike is not None and strike.is_unambiguous() and strike.object.name == 'teleportation')
            self._pw_breaks = pw_breaks + 1
            if not used_tp:
                agent._luck_penalty_until = max(getattr(agent, '_luck_penalty_until', -1),
                                                (bl.time // 600 + self._pw_breaks) * 600 + 2)
            if lv.objects[ny, nx] in G.BOULDER:
                lv.objects[ny, nx] = SS.S_room
        agent.inventory.items.update(force=True)
        try:
            agent.wield_best_melee_weapon()
        except (AgentPanic, AssertionError):
            pass
        self._pw_stuck = 0
        return False


    def _soko_bt_cap(self):
        cur_lv_fn = getattr(self.agent, 'current_level', None)
        lv_key = cur_lv_fn().key() if callable(cur_lv_fn) else (Level.SOKOBAN, 1)
        has_pick = (getattr(self.agent, 'inventory', None) is not None and self._bt_pick() is not None)
        if lv_key == (Level.SOKOBAN, 1):
            return 15 if has_pick else 3
        if has_pick:
            return 10
        bt_strike_fn = getattr(self, '_bt_strike', None)
        if getattr(self.agent, 'inventory', None) is not None and callable(bt_strike_fn) and bt_strike_fn() is not None:
            return 3
        return 0


    def _soko_bt_plan_path(self):
        """0-1 BFS (hole-free, boulder-minimizing) from hero to closest unwalked 4:1 prize square,
        or to '<' up-stairs on 4:2/4:3.

        Returns (path_excluding_start, n_boulders) or (None, None) if unreachable without crossing holes.
        """
        from collections import deque
        agent = self.agent
        lv = agent.current_level()
        lv_key = lv.key()
        bl = agent.blstats
        is_top = (lv_key == (Level.SOKOBAN, 1))
        if is_top:
            tag = self.__dict__.get('_bh_tags', {}).get(lv_key)
            walked = self.__dict__.setdefault('_bh_prize_walked', set())
            prize = self._BT_PRIZE.get(tag, [])
            left = {(row - 1, x) for (x, row) in prize if (x, row) not in walked}
            if not left:
                return [], 0
        elif lv_key in ((Level.SOKOBAN, 2), (Level.SOKOBAN, 3)):
            left = {(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP).nonzero())}
            if not left:
                return None, None
        else:
            return None, None
        holes = utils.isin(lv.objects, G.TRAPS).copy()
        try:
            boulders = self.soko_boulders()
        except Exception:  # noqa: BLE001
            boulders = utils.isin(agent.glyphs, G.BOULDER)
        boulders = boulders | utils.isin(agent.glyphs, G.BOULDER)
        if not is_top:
            for hy, hx in getattr(lv, 'soko_holes', ()):
                if 0 <= hy < holes.shape[0] and 0 <= hx < holes.shape[1] and not boulders[hy, hx]:
                    holes[hy, hx] = True
        walls = utils.isin(lv.objects, G.WALL) | utils.isin(agent.glyphs, G.WALL) | \
            utils.isin(lv.objects, G.BARS) | utils.isin(agent.glyphs, G.BARS)
        if is_top:
            passable = ~walls & ~holes
        else:
            passable = ~walls & ~holes & (
                lv.walkable | boulders
                | utils.isin(lv.objects, G.STAIR_UP | G.STAIR_DOWN | G.DOOR_CLOSED | G.DOOR_OPENED)
            )
        start = (int(bl.y), int(bl.x))
        if start in left:
            return [], 0
        hh, ww = passable.shape
        dist = {start: 0}
        prev = {start: None}
        q = deque([start])
        goal = None
        while q:
            c = q.popleft()
            if c in left:
                goal = c
                break
            d0 = dist[c]
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = c[0] + dy, c[1] + dx
                if not (0 <= ny < hh and 0 <= nx < ww) or not passable[ny, nx]:
                    continue
                w = 1 if boulders[ny, nx] else 0
                nd = d0 + w
                n = (ny, nx)
                if nd < dist.get(n, 10**9):
                    dist[n] = nd
                    prev[n] = c
                    if w == 0:
                        q.appendleft(n)
                    else:
                        q.append(n)
        if goal is None:
            return None, None
        path = []
        c = goal
        while prev[c] is not None:
            path.append(c)
            c = prev[c]
        return path, dist[goal]


    def _soko_bt_min_boulders(self):
        path, nb = self._soko_bt_plan_path()
        bt_cap = SokobanRescueMixin._soko_bt_cap(self)
        if path is None or nb > bt_cap:
            return None
        return nb


    def _soko_breakthrough_step(self):
        """SOKO_BREAKTHROUGH: walk (4-way, never onto a hole) to the 4:1 prize squares or 4:2/4:3 up-stairs,
        breaking blocking boulders with a pick/mattock or striking/teleportation wand (dig.c:218, trap.c sokoban_guilt).
        True: done; False: acted; None: give up."""
        agent = self.agent
        lv = agent.current_level()
        lv_key = lv.key()
        bl = agent.blstats
        is_top = (lv_key == (Level.SOKOBAN, 1))
        if is_top:
            tag = self.__dict__.get('_bh_tags', {}).get(lv_key)
            walked = self.__dict__.setdefault('_bh_prize_walked', set())
            here = (bl.x, bl.y + 1)
            prize = self._BT_PRIZE.get(tag, [])
            if here in prize:
                try:
                    agent.inventory.get_items_below_me()
                    pitems = self._soko_prize_below(lv)
                    if pitems:
                        agent.log(f'SOKO BREAKTHROUGH picking up prize at {here}: {[i.text for i in pitems]}')
                        agent.inventory.pickup(pitems)
                except (AgentPanic, AssertionError):
                    pass
                walked.add(here)
            left = [(row - 1, x) for (x, row) in prize if (x, row) not in walked]
            if not left:
                agent.log(f'SOKO BREAKTHROUGH done: prize squares walked ({self._bt_breaks} boulders broken)')
                self._soko_breakthrough = None
                self._soko_bh_done = True
                return True
        elif lv_key in ((Level.SOKOBAN, 2), (Level.SOKOBAN, 3)):
            ups = {(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, G.STAIR_UP).nonzero())}
            if (int(bl.y), int(bl.x)) in ups:
                agent.log(f'SOKO BREAKTHROUGH on {lv_key} reached < ({self._bt_breaks} boulders broken): going up')
                agent.direction('<')
                self._soko_breakthrough = None
                return True
            left = sorted(ups)
        else:
            return None
        bt_timeout = 6000
        if bl.time - self._bt_start > bt_timeout:
            agent.log('SOKO BREAKTHROUGH out of time')
            return None
        try:
            boulders = self.soko_boulders() | utils.isin(agent.glyphs, G.BOULDER)
        except Exception:  # noqa: BLE001
            boulders = utils.isin(agent.glyphs, G.BOULDER)
        path, nb = self._soko_bt_plan_path()
        if path is None or not path:
            agent.log(f'SOKO BREAKTHROUGH no path to target {left}')
            return None
        bt_cap = self._soko_bt_cap()
        if nb > bt_cap - self._bt_breaks:
            agent.log(f'SOKO BREAKTHROUGH needs {nb} breaks (budget left {bt_cap - self._bt_breaks})')
            return None
        ny, nx = path[-1]
        if (bl.time < getattr(self, '_bt_retreat_until', -1)):
            # Walk back toward the north room (row 4) so a peaceful monster in the 1-wide
            # east corridor (x=50) can pass out instead of 1-tile tangoing forever (975200018).
            holes = utils.isin(lv.objects, G.TRAPS)
            walls = (utils.isin(lv.objects, G.WALL) | utils.isin(agent.glyphs, G.WALL)
                     | utils.isin(lv.objects, G.BARS) | utils.isin(agent.glyphs, G.BARS)
                     | utils.isin(lv.objects, G.DOOR_CLOSED))
            hh_, ww_ = lv.objects.shape
            moved_retreat = False
            for rdy, rdx in ((-1, 0), (0, -1), (0, 1)):
                ry, rx = int(bl.y) + rdy, int(bl.x) + rdx
                if (0 <= ry < hh_ and 0 <= rx < ww_
                        and not walls[ry, rx] and not holes[ry, rx] and not boulders[ry, rx]
                        and not agent.monster_tracker.monster_mask[ry, rx]):
                    if int(bl.y) > 4 or rx < int(bl.x):
                        try:
                            agent.move(ry, rx)
                            moved_retreat = True
                            break
                        except (AgentPanic, AssertionError):
                            pass
            if not moved_retreat:
                agent.search()
            return False
        if not boulders[ny, nx]:
            if agent.monster_tracker.monster_mask[ny, nx]:
                here_yx = (int(bl.y), int(bl.x))
                if getattr(self, '_bt_mwait_pos', None) != (here_yx, (ny, nx)):
                    self._bt_mwait_pos = (here_yx, (ny, nx))
                    self._bt_mwait_n = 0
                self._bt_mwait_n += 1
                is_peaceful = bool(agent.monster_tracker.peaceful_monster_mask[ny, nx])
                if is_peaceful and self._bt_mwait_n >= 6:
                    pea_ret = getattr(self, '_bt_pea_retreats', 0)
                    if pea_ret >= 3 and self._soko_safe_clear_peaceful(ny, nx) and bl.hitpoints * 2 >= bl.max_hitpoints and not agent.character.prop.polymorph:
                        agent.log(f'SOKO BREAKTHROUGH clearing peaceful corridor blocker at {(ny, nx)} after {pea_ret} retreats')
                        agent._luck_penalty_until = max(
                            getattr(agent, '_luck_penalty_until', -1),
                            (int(bl.time) // 600 + 1) * 600 + 2,
                        )
                        try:
                            with agent.atom_operation():
                                agent.step(A.Command.FIGHT)
                                agent.direction(agent.calc_direction(int(bl.y), int(bl.x), ny, nx))
                                if 'Really attack' in (agent.single_message or ''):
                                    agent.type_text('y')
                            self._bt_mwait_n = 0
                            return False
                        except (AgentPanic, AssertionError):
                            pass
                    if int(bl.x) == 50 and int(bl.y) >= 5:
                        self._bt_retreat_until = int(bl.time) + 25
                        self._bt_pea_retreats = pea_ret + 1
                        self._bt_mwait_n = 0
                        agent.log(f'SOKO BREAKTHROUGH peaceful corridor blocker at {(ny, nx)}: retreating north 25t ({self._bt_pea_retreats})')
                        return False
                    dy_b, dx_b = int(bl.y) - ny, int(bl.x) - nx
                    holes = utils.isin(lv.objects, G.TRAPS)
                    walls = (utils.isin(lv.objects, G.WALL) | utils.isin(agent.glyphs, G.WALL)
                             | utils.isin(lv.objects, G.BARS) | utils.isin(agent.glyphs, G.BARS)
                             | utils.isin(lv.objects, G.DOOR_CLOSED))
                    hh_, ww_ = lv.objects.shape
                    moved_pea_ret = False
                    for rdy, rdx in ((dy_b, dx_b), (-1, 0), (0, -1), (0, 1), (1, 0)):
                        ry, rx = int(bl.y) + rdy, int(bl.x) + rdx
                        if (ry, rx) == (ny, nx) or not (0 <= ry < hh_ and 0 <= rx < ww_):
                            continue
                        if (not walls[ry, rx] and not holes[ry, rx] and not boulders[ry, rx]
                                and not agent.monster_tracker.monster_mask[ry, rx]):
                            try:
                                agent.move(ry, rx)
                                self._bt_pea_retreats = pea_ret + 1
                                self._bt_mwait_n = 0
                                moved_pea_ret = True
                                return False
                            except (AgentPanic, AssertionError):
                                pass
                    if not moved_pea_ret and self._soko_safe_clear_peaceful(ny, nx) and bl.hitpoints * 2 >= bl.max_hitpoints and not agent.character.prop.polymorph:
                        agent.log(f'SOKO BREAKTHROUGH clearing boxed-in peaceful blocker at {(ny, nx)}')
                        agent._luck_penalty_until = max(
                            getattr(agent, '_luck_penalty_until', -1),
                            (int(bl.time) // 600 + 1) * 600 + 2,
                        )
                        try:
                            with agent.atom_operation():
                                agent.step(A.Command.FIGHT)
                                agent.direction(agent.calc_direction(int(bl.y), int(bl.x), ny, nx))
                                if 'Really attack' in (agent.single_message or ''):
                                    agent.type_text('y')
                            self._bt_mwait_n = 0
                            return False
                        except (AgentPanic, AssertionError):
                            pass
                if not is_peaceful and self._bt_mwait_n >= 3:
                    # Actively clear hostile monster blocking breakthrough step (fixes 6,000-turn
                    # floating-eye/passive deadlock on s979000047).
                    if agent._is_floating_eye_at(ny, nx):
                        if agent._feye_safe_attack(ny, nx, allow_soko_junk=True):
                            self._bt_mwait_n = 0
                            return False
                        if self._soko_clear_path_blocker((ny, nx)):
                            self._bt_mwait_n = 0
                            return False
                    else:
                        g_bt = int(agent.glyphs[ny, nx])
                        pm_bt = MON.permonst(g_bt) if MON.is_monster(g_bt) else None
                        nm_bt = getattr(pm_bt, 'mname', '') if pm_bt is not None else ''
                        from ..combat.fight_heur import _is_cockatrice_corpse_wielder
                        unsafe_melee = (
                            nm_bt in ('cockatrice', 'chickatrice', 'floating eye')
                            or (nm_bt == 'gas spore' and bl.hitpoints <= 40)
                            or (pm_bt is not None and _is_cockatrice_corpse_wielder(agent, pm_bt))
                        )
                        if not unsafe_melee and bl.hitpoints * 2 >= bl.max_hitpoints and lv.objects[ny, nx] not in G.TRAPS:
                            try:
                                with agent.atom_operation():
                                    agent.step(A.Command.FIGHT)
                                    agent.direction(agent.calc_direction(int(bl.y), int(bl.x), ny, nx))
                                    if 'Really attack' in (agent.single_message or ''):
                                        agent.type_text('n')
                                self._bt_mwait_n = 0
                                return False
                            except (AgentPanic, AssertionError):
                                pass
                        elif self._bt_mwait_n >= 6 and self._soko_clear_path_blocker((ny, nx)):
                            self._bt_mwait_n = 0
                            return False
                agent.search()
                return False
            self._bt_mwait_n = 0
            if (lv.objects[ny, nx] in G.DOOR_CLOSED or agent.glyphs[ny, nx] in G.DOOR_CLOSED):
                from ..door_reach import zoo_entry_ready
                if not zoo_entry_ready(agent, (ny, nx)):
                    self._zoo_wait = getattr(self, '_zoo_wait', 0) + 1
                    agent.search()
                    return False
                try:
                    agent.open_door(ny, nx)
                except (AgentPanic, AssertionError):
                    pass
                if lv.objects[ny, nx] in G.DOOR_CLOSED or agent.glyphs[ny, nx] in G.DOOR_CLOSED:
                    d = agent.calc_direction(bl.y, bl.x, ny, nx)
                    try:
                        with agent.atom_operation():
                            agent.step(A.Command.KICK)
                            agent.direction(d)
                    except (AgentPanic, AssertionError):
                        agent.search()
                return False
            if lv.objects[ny, nx] in G.DOOR_CLOSED:
                try:
                    agent.go_to(ny, nx)
                except (AgentPanic, AssertionError):
                    agent.move(ny, nx)
            else:
                pos0_bt = (int(bl.y), int(bl.x))
                t0_bt = int(bl.time)
                try:
                    agent.move(ny, nx)
                except (AgentPanic, AssertionError):
                    self._bt_stuck = getattr(self, '_bt_stuck', 0) + 1
                    if self._bt_stuck >= 20:
                        agent.log(f'SOKO BREAKTHROUGH stuck moving to {(ny, nx)}')
                        return None
                    return False
                if (int(agent.blstats.y), int(agent.blstats.x)) == pos0_bt and int(agent.blstats.time) == t0_bt:
                    self._bt_stuck = getattr(self, '_bt_stuck', 0) + 1
                    if self._bt_stuck >= 20:
                        agent.log(f'SOKO BREAKTHROUGH no-progress moving to {(ny, nx)}')
                        return None
                else:
                    self._bt_stuck = 0
            return False
        h_lim = Hunger.FAINTING if is_top else Hunger.WEAK
        bt_tries = getattr(self, '_bt_tries', 0)
        if self._bt_breaks >= bt_cap or bt_tries >= max(12, bt_cap * 3) or bl.hunger_state >= h_lim:
            agent.log(f'SOKO BREAKTHROUGH stops: {self._bt_breaks}/{bt_cap} breaks, tries={bt_tries}, hunger {bl.hunger_state}')
            return None
        if agent.monster_tracker.monster_mask[ny, nx]:
            agent.search()
            return False
        pick = self._bt_pick()
        strike = None if pick is not None else self._bt_strike()
        if pick is None and strike is None:
            return None
        self._bt_tries = bt_tries + 1
        if pick is None:
            if not any(x is strike for x in agent.inventory.items):
                try:
                    strike = agent.inventory.move_to_inventory(strike)
                    agent.inventory.items.update(force=True)
                except (AgentPanic, AssertionError):
                    return None
            d = agent.calc_direction(bl.y, bl.x, ny, nx)
            is_tp_bt = bool(strike.is_unambiguous() and strike.object.name == 'teleportation')
            agent.log(f'SOKO BREAKTHROUGH zapping {strike.text!r} at boulder {(ny, nx)} '
                      f'({len(path)} steps to target)')
            try:
                agent.zap(strike, d)
            except (AgentPanic, AssertionError) as e:
                agent.log(f'SOKO BREAKTHROUGH strike failed: {e}')
            finally:
                m = agent.message or ''
                fractured = ('falls apart' in m or 'crumbling sound' in m
                             or agent.glyphs[ny, nx] not in G.BOULDER)
                if fractured:
                    self._bt_breaks += 1
                    if not is_tp_bt:
                        agent._luck_penalty_until = max(getattr(agent, '_luck_penalty_until', -1),
                                                        (bl.time // 600 + self._bt_breaks) * 600 + 2)
                    if lv.objects[ny, nx] in G.BOULDER:
                        lv.objects[ny, nx] = SS.S_room
                    if (not is_tp_bt) and getattr(agent, '_boulder_msg_t', None) != agent.blstats.time:
                        agent._boulder_msg_t = agent.blstats.time
                        lv.soko_broken = getattr(lv, 'soko_broken', 0) + 1
                if 'Nothing happens' in m or 'You wrest' in m:
                    agent.inventory.mark_empty(strike)
            agent.inventory.items.update(force=True)
            return False
        shield = agent.inventory.items.off_hand
        if not any(x is pick for x in agent.inventory.items):
            try:
                pick = agent.inventory.move_to_inventory(pick)
                agent.inventory.items.update(force=True)
            except (AgentPanic, AssertionError):
                return None
        if pick.object.name == 'dwarvish mattock' and shield is not None and shield.is_armor() and shield.equipped:
            agent.inventory.takeoff(shield)
            agent.inventory.items.update(force=True)
            pick = self._bt_pick()
            if pick is None:
                return None
        d = agent.calc_direction(bl.y, bl.x, ny, nx)
        agent.log(f'SOKO BREAKTHROUGH breaking the boulder at {(ny, nx)} with the {pick.object.name} '
                  f'({len(path)} steps to target)')
        try:
            with agent.atom_operation():
                agent.step(A.Command.APPLY)
                agent.type_text(agent.inventory.items.get_letter(pick))
                for _ in range(4):
                    m = agent.single_message or ''
                    if 'In what direction do you want to dig' in m:
                        agent.direction(d)
                        break
                    if 'You are now wielding' in m or '--More--' in m or agent._observation['misc'][2]:
                        agent.type_text(' ')
                    else:
                        break
        except (AgentPanic, AssertionError) as e:
            agent.log(f'SOKO BREAKTHROUGH dig failed: {e}')
        m_dig = agent.message or ''
        if 'welded to your hand' in m_dig:
            agent._pick_unusable = True
        if ('falls apart' in m_dig or 'crumbling sound' in m_dig
                or agent.glyphs[ny, nx] not in G.BOULDER):
            self._bt_breaks += 1
            agent._luck_penalty_until = max(getattr(agent, '_luck_penalty_until', -1),
                                            (bl.time // 600 + self._bt_breaks) * 600 + 2)
            if lv.objects[ny, nx] in G.BOULDER:
                lv.objects[ny, nx] = SS.S_room
        agent.inventory.items.update(force=True)
        try:
            agent.wield_best_melee_weapon()
        except (AgentPanic, AssertionError):
            pass
        return False
