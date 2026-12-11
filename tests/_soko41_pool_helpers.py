"""Spawn-picklable worker functions for tests/test_soko41_harvest_fixes.py."""
from __future__ import annotations

import os
from pathlib import Path


def crash_once_worker(task):
    """Hard-kills its process (like an NLE segfault) the first time it sees task 'crash_once'."""
    if task.get('mode') == 'crash_once':
        marker = Path(task['marker'])
        if not marker.exists():
            marker.write_text('crashed')
            os._exit(1)
    if task.get('mode') == 'always_crash':
        os._exit(1)
    if task.get('mode') == 'raise':
        raise ValueError('real worker error')
    return {'id': task['id'], 'pid': os.getpid()}
