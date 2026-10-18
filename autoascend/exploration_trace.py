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
