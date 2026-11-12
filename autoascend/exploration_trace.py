"""Compact read-only snapshots of public controller exploration state."""
import base64
import zlib

import numpy as np


def door_candidate_state(agent,level,selected,limit,kick_doors,closed_shop):
    """Actual exploration parameters and cached adjacent-door guards."""
    from .door_reach import zoo_entry_ready
    from .glyph import G
    y,x=int(agent.blstats.y),int(agent.blstats.x);h,w=agent.glyphs.shape
    kick=bool(kick_doors and not closed_shop and agent.blstats.time>=agent._no_kick_until)
    rows=[]
    for yy in range(max(0,y-1),min(h,y+2)):
        for xx in range(max(0,x-1),min(w,x+2)):
            if agent.glyphs[yy,xx]not in G.DOOR_CLOSED:continue
            count=int(level.door_open_count[yy,xx]);ready=bool(zoo_entry_ready(agent,(yy,xx)))
            rows.append(dict(yx=[yy,xx],open_count=count,selected=(yy,xx)in selected,
                ready=ready,computed_eligible=bool((yy,xx)in selected and ready and(count<limit or kick))))
    return dict(turn=int(agent.blstats.time),hero=[y,x],open_count_limit=int(limit),
        kick_doors=bool(kick_doors),closed_shop=bool(closed_shop),
        shop=bool(level.shop[y,x]),shop_interior=bool(level.shop_interior[y,x]),
        engraving=agent.inventory.engraving_below_me,no_kick_until=int(agent._no_kick_until),
        kick_available=kick,doors=rows,scope='Cached guard inputs only; no new neighbors/RNG/BFS/native query.')


def zoo_readiness_state(agent,level):
    """Read existing public-derived gates; never query native private state."""
    if level.key()!=(4,1):return None
    from .door_reach import diagonal_allowed,zoo_entry_state
    from nle import nethack as nh
    logic=agent.global_logic
    optional_int=lambda v:None if v is None else int(v)
    tag=getattr(logic,'_bh_tags',{}).get((4,1))
    entry={'soko-4a':(16,49),'soko-4b':(15,49)}.get(tag)
    return dict(tag=tag,entry=list(entry)if entry else None,
        diagonal_allowed=bool(diagonal_allowed(agent,level)),
        observed_misc=np.asarray(agent.last_observation['misc']).tolist(),
        current_misc=np.asarray(agent._observation['misc']).tolist(),
        observed_condition=int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION]),
        in_atomic_operation=bool(agent.in_atom_operation),
        last_prayer_turn=optional_int(agent.last_prayer_turn),
        prayer_failed=bool(agent.prayer_failed),
        prayer_hold_until=int(agent.prayer_hold_until),
        luck_penalty_until=int(getattr(agent,'_luck_penalty_until',-1)),
        public_divine_anger=bool(getattr(agent,'_public_divine_anger',False)),
        public_zero_timeout_turn=optional_int(getattr(agent,'_prayer_timeout_zero_turn',None)),
        entry_state=zoo_entry_state(agent,entry)if entry else None,
        scope='Cached public observations and controller bookkeeping; no native query/BFS/refresh/RNG.')


def capture_shop_quote_guard(agent):
    """Cached public quote gate and local geometry; no admission or refresh."""
    level=agent.current_level();bl=agent.blstats
    y,x=int(bl.y),int(bl.x)
    bounds=(max(0,y-2),min(level.objects.shape[0],y+3),
            max(0,x-2),min(level.objects.shape[1],x+3))
    y0,y1,x0,x1=bounds
    return dict(turn=int(bl.time),step=int(agent.step_count),hero=[y,x],
        bounds_y0_y1_x0_x1=list(bounds),
        blind=bool(agent.character.prop.blind),hallu=bool(agent.character.prop.hallu),
        hero_interior=bool(level.shop_interior[y,x]),
        any_public_hostile=bool((agent.monster_tracker.monster_mask&
                               ~agent.monster_tracker.peaceful_monster_mask).any()),
        anchors=[list(map(int,p)) for p in sorted(getattr(level,'_shop_room_anchors',()))],
        layers={name:np.asarray(array[y0:y1,x0:x1]).tolist()
                for name,array in dict(objects=level.objects,walkable=level.walkable,
                    shop=level.shop,interior=level.shop_interior,glyphs=agent.glyphs).items()},
        scope='Read-only cached public quote guard; no engine query, BFS, RNG or policy input.')


def collection_state(agent, level):
    """Cached public inventory/collection beliefs; no admission/ranking calls."""
    inv=agent.inventory;key=level.key()
    piles=[]
    for y,x in zip(*level.item_count.nonzero()):
        if max(abs(int(y)-int(agent.blstats.y)),abs(int(x)-int(agent.blstats.x)))>8:continue
        piles.append(dict(yx=[int(y),int(x)],count=int(level.item_count[y,x]),
                          items=[dict(text=i.text,count=int(i.count),status=int(i.status),
                                      shop_status=int(i.shop_status),monster_id=int(i.monster_id) if i.monster_id is not None else None)
                                 for i in (level.items[y,x] or [])]))
    return dict(collection_retry_after=int(getattr(inv,'_collection_retry_after',-1)),
        blocked_inspections=[dict(yx=[int(y),int(x)],until=int(until))
            for (lk,y,x),until in getattr(inv,'_check_failed',{}).items() if lk==key],
        unreachable_items=[dict(yx=[int(k[2]),int(k[3])],until=int(until))
            for k,until in inv.unreachable_items_until.items() if tuple(k[:2])==key],
        known_nearby_piles=piles,
        corpse_records=[dict(yx=[int(y),int(x)],species=int(mid),recorded_creation_turn=int(age))
            for (y,x),bodies in level.corpses_to_eat.items() for mid,age in bodies.items()],
        limits='Cached public beliefs; unknown creation sentinel stays unknown. No fresh floor inspection, legality, capacity, ranking or engine query.')


def capture(agent, level, distances):
    # All values already exist in the public controller. Do not refresh state,
    # call BFS, consult engine memory or change the arrays to prepare a trace.
    arrays = {
        'glyphs': (agent.glyphs, '<i2'),
        'objects': (level.objects, '<i2'),
        'distances': (distances, '<i4'),
        'search_count': (level.search_count, '<i4'),
        'seen': (level.seen, 'u1'),
        'was_on': (level.was_on, 'u1'),
        'shop': (level.shop, 'u1'),
        'shop_interior': (level.shop_interior, 'u1'),
        'item_count': (level.item_count, '<i4'),
    }

    return {
        'encoding': 'zlib-base64-c-order',
        'collection': collection_state(agent,level),
        'scope': 'Cached public state and existing BFS result only; no policy input.',
        'layers': {
            name: dict(shape=list(array.shape), dtype=dtype,
                       data=base64.b64encode(zlib.compress(
                           np.asarray(array, dtype=dtype).tobytes(order='C'), 1)).decode('ascii'))
            for name, (array, dtype) in arrays.items()
        },
    }


def capture_search(agent):
    """Public cached state at SEARCH entry, after any exploration walk."""
    level = agent.current_level()
    bl = agent.blstats
    arrays = {
        'glyphs': (agent.glyphs, '<i2'),
        'objects': (level.objects, '<i2'),
        'search_count': (level.search_count, '<i4'),
        'seen': (level.seen, 'u1'),
        'was_on': (level.was_on, 'u1'),
        'shop': (level.shop, 'u1'),
        'shop_interior': (level.shop_interior, 'u1'),
        'item_count': (level.item_count, '<i4'),
        'specials': (agent.last_observation['specials'], 'u1'),
        'monster_mask': (agent.monster_tracker.monster_mask, 'u1'),
        'peaceful_monster_mask': (agent.monster_tracker.peaceful_monster_mask, 'u1'),
    }
    cached = getattr(agent, 'last_bfs_dis', None)
    cached_step = int(getattr(agent, 'last_bfs_step', -1))
    distance_status = 'UNKNOWN: no same-step current-origin cache; no BFS requested'
    if cached is not None and cached_step == agent.step_count and cached[bl.y, bl.x] == 0:
        arrays['distances'] = (cached, '<i4')
        distance_status = 'same-step current-origin cached distances; inputs NOT revalidated'
    ignored = [
        dict(glyph=int(glyph), position=[int(value[0]), int(value[1])],
             until=int(value[2]), anywhere=bool(value[3]))
        for (key, glyph), value in agent._fight_ignored.items() if key == level.key()
    ]
    return {
        'encoding': 'zlib-base64-c-order',
        'collection': collection_state(agent,level),
        'distance_status': distance_status,
        'zoo_readiness': zoo_readiness_state(agent,level),
        'cached_bfs_step': cached_step,
        'current_step': int(agent.step_count),
        'ignored_fights': ignored,
        'scope': 'Cached public state only; no BFS, refresh, RNG or native memory.',
        'layers': {
            name: dict(shape=list(array.shape), dtype=dtype,
                       data=base64.b64encode(zlib.compress(
                           np.asarray(array, dtype=dtype).tobytes(order='C'), 1)).decode('ascii'))
            for name, (array, dtype) in arrays.items()
        },
    }
