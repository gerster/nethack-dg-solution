"""Existing public projectile stock for a solver-owned, exhausted blocked push.

No fracture, puzzle search or tactical model. Source3.6.7 objects.c:1118
(known unshuffled rock, weight10), objects.c:127-130/169-170
(dart/shuriken/knife), dothrow.c:97-100/1108-1116; hack.c:3103-3113.
"""
from . import jf_config, objects as O
from .soko_resource_preparation import ResourcePreparation, safe, headroom, _maps, path_to
from .glyph import G
from nle import nethack as nh


PUBLIC_PROJECTILES = frozenset(('rock', 'knife', 'dart', 'shuriken'))
# NetHack 3.6.7 src/objects.c:127-172,1118: all unambiguous-glyph thrown projectiles
PUBLIC_PROJECTILES_V2 = PUBLIC_PROJECTILES | frozenset((
    'dagger', 'orcish dagger', 'elven dagger', 'silver dagger', 'athame',
    'stiletto', 'scalpel', 'javelin', 'spear', 'orcish spear', 'elven spear',
    'dwarvish spear', 'silver spear',
))


class ObservedAmmoPreparation(ResourcePreparation):
    def enabled(self):
        return bool(jf_config.SOKO_OBSERVED_AMMO or jf_config.SOKO_AMMO_HOARD_V2)

    def burden_limit(self,j):
        if (j.get('last_resort') and jf_config.SOKO_41_PRIZE_AND_RESCUE_V1
                and tuple(j.get('level', ())) == (4, 1)):
            return max(1, int(j.get('baseline_burden', 0)))
        return j.get('baseline_burden',0)

    def job_safe(self,j,allow_rollback=False):
        return safe(self.logic.agent,observed_supply=True,burden_limit=self.burden_limit(j),
                    allow_rollback_burden=allow_rollback,ignore_target=j.get('blocked_target'),
                    last_resort=bool(j.get('last_resort')))

    def wait_for_supply(self,goal):
        a=self.logic.agent
        if a.monster_tracker.peaceful_monster_mask[goal]:
            # Do not attack/displace a peaceful occupant or drop the valid
            # obligation immediately. Existing tick/game-time expiry bounds this.
            a.search()
            return True
        return False

    def propose(self,stance,front,waited,remaining_throws,*,last_resort=False):
        a=self.logic.agent
        def decline(reason):
            self.assessment=dict(objective='replenish_blocker_ammunition',available=False,missing_public_prerequisite=reason)
            return None
        if not self.enabled():return decline('feature_not_qualified')
        if self.job:return decline('preparation_already_owned')
        min_wait = 25 if jf_config.SOKO_AMMO_HOARD_V2 else 60
        if waited<min_wait or remaining_throws<1:return decline('persistent_blocker_and_remaining_throw_budget')
        burden=int(a.blstats.carrying_capacity)
        key=a.current_level().key()
        pick_burden = 1 if (last_resort and jf_config.SOKO_41_PRIZE_AND_RESCUE_V1 and key == (4, 1) and burden == 0) else burden
        dy,dx=front[0]-stance[0],front[1]-stance[1]
        target=(front[0]+dy,front[1]+dx)
        if burden not in (0,1)or not safe(a,observed_supply=True,burden_limit=pick_burden,ignore_target=target,last_resort=last_resort):return decline('calm_fed_public_state')
        binding=(key,tuple(stance),tuple(front))
        if not last_resort and binding in self.attempted:return decline('already_failed_for_this_blocker')
        if a._feye_junk()is not None or a.inventory.get_best_ranged_set()[1]is not None:return decline('use_existing_ammunition_first')
        if a.inventory.items.free_slots()<1 or headroom(a,pick_burden)<1:return decline('same_burden_pack_capacity')
        walls,walk,boxes,holes=_maps(a);here=(int(a.blstats.y),int(a.blstats.x))
        if here!=tuple(stance)or abs(dy)+abs(dx)!=1:return decline('current_cardinal_push_stance')
        if not(0<=front[0]<boxes.shape[0]and 0<=front[1]<boxes.shape[1]and boxes[tuple(front)]and 0<=target[0]<boxes.shape[0]and 0<=target[1]<boxes.shape[1]):return decline('bound_boulder_and_target')
        if a.monster_tracker.peaceful_monster_mask[target]or not(int(a.glyphs[target])in G.INVISIBLE_MON or nh.glyph_is_monster(int(a.glyphs[target]))):return decline('observed_nonpeaceful_blocker')
        allowed_projectiles = PUBLIC_PROJECTILES_V2 if jf_config.SOKO_AMMO_HOARD_V2 else PUBLIC_PROJECTILES
        lr_failed = self.__dict__.setdefault('_lr_failed_corners', set())
        candidates=[]
        for y,x in zip(*walk.nonzero()):
            y,x=int(y),int(x);glyph=int(a.glyphs[y,x])
            if last_resort and (key, y, x) in lr_failed:continue
            if not nh.glyph_is_object(glyph):continue
            possible=O.possibilities_from_glyph(glyph)
            if len(possible)!=1 or possible[0].name not in allowed_projectiles:continue
            if headroom(a,pick_burden)<int(possible[0].wt):continue
            route=path_to(walk,here,(y,x),walls|boxes)
            if route is not None and len(route)<=21:candidates.append((len(route),y,x,possible[0].name,21))
        if not candidates and ((jf_config.SOKO_PINNED_SCAVENGE_V1 and waited>=35) or last_resort):
            # NetHack 3.6.7 dothrow.c: any weapon (<=60 wt) flies 4+ tiles over a boulder and
            # agent._feye_junk() throws all non-digging WEAPON_CLASS items. Also allow longer
            # Sokoban routes (<=45) when close known projectiles are absent.
            lv = a.current_level()
            im = getattr(a.inventory, 'item_manager', None)
            wand_types_map = getattr(im, '_glyph_to_possible_wand_types', {}) if im is not None else {}
            ok_rays = frozenset(('cold', 'fire', 'lightning', 'magic missile'))
            v3 = bool(last_resort and jf_config.SOKO_PINNED_RESCUE_V3)

            def _classify_glyph(g):
                if not nh.glyph_is_object(g):
                    return None
                try:
                    poss = O.possibilities_from_glyph(g)
                except AssertionError:
                    return None
                if not poss:
                    return None
                if len(poss) == 1 and poss[0].name in allowed_projectiles:
                    return (0, poss[0].name, int(poss[0].wt))
                max_wpn_wt = 150 if (v3 and jf_config.SOKO_COMBAT_AND_RESCUE_V2 and key == (4, 1)) else 60
                if all(isinstance(o, O.Weapon) and o.name not in ('pick-axe', 'dwarvish mattock')
                       and int(o.wt) <= max_wpn_wt for o in poss):
                    return (1, '__weapon__', max(int(o.wt) for o in poss))
                if v3:
                    # Non-gray gems (dothrow.c: 1d3 damage; never luckstone/loadstone/touchstone)
                    if all(isinstance(o, O.Gem) and o.name not in ('luckstone', 'loadstone', 'touchstone')
                           and int(o.wt) <= 15 for o in poss):
                        return (2, '__gem__', max(int(o.wt) for o in poss))
                    # Untested or damaging-ray floor wands (e.g. wand of magic missile / cold / fire / lightning)
                    if all(isinstance(o, O.Wand) for o in poss):
                        narrowed = wand_types_map.get(g, poss)
                        if any(o.name in ok_rays for o in narrowed):
                            return (0, '__wand__', 7)
                return None

            for y, x in zip(*walk.nonzero()):
                y, x = int(y), int(x)
                if last_resort and (key, y, x) in lr_failed:
                    continue
                if v3 and (y, x) == here:
                    continue  # underfoot handled directly by zero-walk rescue
                best_tile = _classify_glyph(int(a.glyphs[y, x]))
                if best_tile is None and v3:
                    # Also scan remembered covered piles on lv.items[y, x]
                    try:
                        pile = lv.items[y, x]
                    except Exception:  # noqa: BLE001
                        pile = ()
                    for it in (pile or ()):
                        for g in (it.display_glyphs() if callable(getattr(it, 'display_glyphs', None)) else ()):
                            cand_t = _classify_glyph(int(g))
                            if cand_t is not None and (best_tile is None or cand_t[0] < best_tile[0]):
                                best_tile = cand_t
                if best_tile is None:
                    continue
                _, sname, wt = best_tile
                if headroom(a, pick_burden) < wt:
                    continue
                route = path_to(walk, here, (y, x), walls | boxes)
                lim = 70 if v3 else 45
                if route is not None and len(route) <= lim:
                    candidates.append((len(route), y, x, sname, lim))
        if not candidates:return decline('public_known_projectile_pile_on_bounded_route')
        _,y,x,supply_name,max_route=min(candidates)
        self.assessment=dict(objective='replenish_blocker_ammunition',available=True,missing_public_prerequisite=None)
        max_cnt = 24 if (last_resort and jf_config.SOKO_41_PRIZE_AND_RESCUE_V1 and key == (4, 1)) else 12
        job = dict(schema='blocked_task_preparation_v1',objective='replenish_blocker_ammunition',level=list(map(int,key)),
                   return_stance=list(map(int,stance)),essential_front=list(map(int,front)),blocked_target=list(target),
                   blocked_target_glyph=int(a.glyphs[target]),corner=[y,x],stance=[y,x],certificate='public_unambiguous_projectile_glyph_count_unknown',supply_name=supply_name,
                   count=min(max_cnt,int(remaining_throws)),phase='collect',started=int(a.blstats.time),ticks=0,
                   observed_step=int(a.step_count),waited=int(waited),remaining_throws=int(remaining_throws),
                   source='public_observed_rock_stock' if supply_name=='rock' else 'public_observed_projectile_stock',baseline_burden=burden,
                   completion='Fresh owned counted pickup, unchanged burden bound, return to original solver task.',
                   costs='Walking and counted pickup only; no fracture or Luck cost; quantity unknown until inspected.')
        if max_route > 21:
            job['max_route'] = max_route
        if last_resort:
            job['last_resort'] = True
        return job

    def _finish(self,outcome):
        j=self.job
        super()._finish(outcome)
        if outcome=='ammunition_ready_returned_to_solver':
            # Each subsequent trip still requires actual ammo exhaustion and a
            # positive remaining solver throw budget. Failed jobs stay blocked.
            self.attempted.discard((tuple(j['level']),tuple(j['return_stance']),tuple(j['essential_front'])))
        elif j and j.get('last_resort'):
            ckey = (tuple(j['level']), int(j['corner'][0]), int(j['corner'][1]))
            transient = ('aborted_route_unavailable', 'aborted_changed_or_expired', 'executor_interrupted')
            if jf_config.SOKO_CROSS_FLOOR_AMMO_V1 and outcome in transient:
                counts = self.__dict__.setdefault('_lr_failed_counts', {})
                counts[ckey] = counts.get(ckey, 0) + 1
                if counts[ckey] >= 3:
                    self.__dict__.setdefault('_lr_failed_corners', set()).add(ckey)
            else:
                self.__dict__.setdefault('_lr_failed_corners', set()).add(ckey)
        if j and j.get('last_resort'):
            bh_back = self.logic.__dict__.get('_bh_back')
            if bh_back:
                lv_key = tuple(j['level'])
                for bk in [k for k in bh_back if k[0] == lv_key]:
                    bh_back[bk] = 0
