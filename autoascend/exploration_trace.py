"""Compact read-only snapshots of public controller exploration state."""
import base64
import zlib

import numpy as np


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
    }

    return {
        'encoding': 'zlib-base64-c-order',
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
        'distance_status': distance_status,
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
