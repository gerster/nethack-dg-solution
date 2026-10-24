"""Completion of engine-owned transient map views before command callbacks.

NetHack3.6.7 detect.c:58-72/442/563/765/830-843/1030: browse_map
owns an unflagged getpos cursor; ESC finishes viewing, not item cancellation.
Intentional far-look/travel have no matching immediate detection receipt.
"""
import re

_RECEIPT = re.compile(
    r'You feel (?:very greedy|entrapped)|'
    r'Your .*?(?:tingles|to tingle|continues to tingle).*?you smell|'
    r'You detect the presence of|You sense your surroundings|'
    r'You sense the presence of monsters\.')


def detection_view_finished(agent, message, boundary):
    """Return the one completion key, never a speculative gameplay command."""
    receipt = bool(_RECEIPT.search(message or ''))
    previous = getattr(agent, '_pending_detection_map_receipt', None)
    agent._pending_detection_map_receipt = boundary if receipt else None
    if '(For instructions type a ' not in (message or ''):
        return False
    if not (receipt or previous == boundary):
        return False
    if getattr(agent.env, 'native_interface_enabled', False):
        request = agent.env.native_request()
        if not request or request['kind'] != 'key':
            return False
    agent._pending_detection_map_receipt = None
    return True


def at_command_boundary(agent):
    if not getattr(agent.env, 'native_interface_enabled', False):
        return True
    request = agent.env.native_request()
    return bool(request and request['kind'] == 'command')
