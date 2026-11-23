"""Detect turn-advancing route loops from ordinary NLE observations."""
from dataclasses import dataclass

from native_interface.transport import decode
from nle import nethack as nh


STAIR_COMMANDS = {ord('<'), ord('>')}
SEARCH = int(nh.Command.SEARCH)
MOVE_DELTAS = {
    nh.CompassDirection.N: (-1, 0), nh.CompassDirection.NE: (-1, 1),
    nh.CompassDirection.E: (0, 1), nh.CompassDirection.SE: (1, 1),
    nh.CompassDirection.S: (1, 0), nh.CompassDirection.SW: (1, -1),
    nh.CompassDirection.W: (0, -1), nh.CompassDirection.NW: (-1, -1),
}
DIGITS = range(ord('0'), ord('9') + 1)
STAIR_CROSSINGS = 6
SEARCH_TURNS = 40
MOVEMENT_REVERSALS = 6


@dataclass(frozen=True)
class Boundary:
    frame: int
    turn: int
    here: tuple

    @classmethod
    def capture(cls, observation, frame):
        stats = observation['blstats']
        return cls(frame, int(stats[nh.NLE_BL_TIME]), tuple(int(stats[i]) for i in (
            nh.NLE_BL_DNUM, nh.NLE_BL_DLEVEL, nh.NLE_BL_Y, nh.NLE_BL_X)))

    def same_place_and_turn(self, earlier):
        return self.here == earlier.here and self.turn == earlier.turn

    def public(self):
        return dict(frame=self.frame, turn=self.turn, here=list(self.here))


def public_progress(observation):
    stats = observation['blstats']
    return tuple(int(stats[i]) for i in (nh.NLE_BL_HP, nh.NLE_BL_HPMAX, nh.NLE_BL_GOLD,
        nh.NLE_BL_EXP, nh.NLE_BL_HUNGER, nh.NLE_BL_CONDITION)), observation['inv_strs'].tobytes()


def public_request(observation):
    if any(observation['misc']):
        return None
    return decode(observation)


class LoopDetector:
    """A driver-level observer. UI inputs can occur between related commands."""

    def __init__(self):
        self.frame = 0
        self.pending = None
        self.count_prefix = None
        self.last = None
        self.start = None
        self.count = 0
        self.reported = False
        self.last_move = None
        self.move_start = None
        self.move_count = 0
        self.move_reported = False

    def action(self, observation, action_index):
        command = int(nh.ACTIONS[action_index])
        prefix, self.count_prefix = self.count_prefix, None
        if (command not in STAIR_COMMANDS and command not in MOVE_DELTAS
                and command != SEARCH and command not in DIGITS):
            return
        request = public_request(observation)
        if request is None:
            return
        boundary = Boundary.capture(observation, self.frame)
        if request['kind'] != 'command':
            # NetHack 3.6.7 cmd.c:5702-5739,5764-5789. A command count
            # starts at the command prompt and reads the remaining keys.
            if (prefix is None or request['kind'] != 'key' or request['prompt']
                    or prefix[0] + 1 != self.frame or not boundary.same_place_and_turn(prefix[1])):
                return
            boundary = prefix[1]
        if command in DIGITS:
            self.count_prefix = self.frame, boundary
            return
        glyphs = observation['glyphs'].tobytes() if command == SEARCH or command in MOVE_DELTAS else None
        self.pending = (command, boundary, public_progress(observation), glyphs)

    def _observe_move(self, command, before, after, progress, glyphs, observation, request):
        # NetHack 3.6.7 hack.c:877-883 and 886-891 can refuse a movement
        # command. Count only the commanded displacement, confirmed by NLE.
        dy, dx = MOVE_DELTAS[command]
        dungeon, depth, y, x = before.here
        if after.here != (dungeon, depth, y + dy, x + dx) or after.turn <= before.turn:
            self.last_move = None
            return None
        arrived = observation['glyphs'].tobytes()
        previous = self.last_move
        self.last_move = (before, after, progress, glyphs, arrived)
        # Searches and other commands may pass time between consecutive
        # moves. Compare progress and the view at each end independently.
        if (previous is not None and before.here == previous[1].here and after.here == previous[0].here
                and before.turn - previous[1].turn < SEARCH_TURNS
                and previous[2:] == (progress, arrived, glyphs)):
            self.move_count += 1
        else:
            self.move_start, self.move_count, self.move_reported = before, 1, False
        elapsed = after.turn - self.move_start.turn
        if self.move_reported or self.move_count < MOVEMENT_REVERSALS or elapsed < SEARCH_TURNS:
            return None
        self.move_reported = True
        return dict(event='navigation_loop_detected', kind='movement_reversal',
                    start=self.move_start.public(), detected=after.public(),
                    repeated_commands=self.move_count, elapsed_turns=elapsed,
                    connector=[list(before.here), list(after.here)],
                    native_session=request['session'], native_sequence=request['sequence'])

    def observe(self, observation):
        """Return one diagnostic per episode, before the next command is chosen."""
        self.frame += 1
        if self.pending is None:
            return None
        request = public_request(observation)
        if request is None or request['kind'] != 'command':
            return None
        command, before, progress, glyphs = self.pending
        self.pending = None
        after = Boundary.capture(observation, self.frame)
        if public_progress(observation) != progress:
            self.last = None
            self.last_move = None
            return None
        if command in MOVE_DELTAS:
            return self._observe_move(command, before, after, progress, glyphs, observation, request)
        if command in STAIR_COMMANDS and before.here[:2] != after.here[:2]:
            kind = 'stair_reversal'
        elif (command == SEARCH and before.here == after.here and after.turn > before.turn
              and observation['glyphs'].tobytes() == glyphs):
            kind = 'stationary_search'
        else:
            self.last = None
            return None

        previous = self.last
        self.last = (kind, before, after, progress, glyphs)
        if (previous is not None and previous[0] == kind and before.same_place_and_turn(previous[2])
                and previous[3:] == (progress, glyphs)
                and (kind == 'stationary_search' or after.here == previous[1].here)):
            self.count += 1
        else:
            self.start, self.count, self.reported = before, 1, False
        elapsed = after.turn - self.start.turn
        reached_limit = self.count >= STAIR_CROSSINGS if kind == 'stair_reversal' else elapsed >= SEARCH_TURNS
        if self.reported or not reached_limit:
            return None
        self.reported = True
        return dict(event='navigation_loop_detected', kind=kind, start=self.start.public(),
                    detected=after.public(), repeated_commands=self.count, elapsed_turns=elapsed,
                    connector=[list(before.here), list(after.here)] if kind == 'stair_reversal' else None,
                    native_session=request['session'], native_sequence=request['sequence'])
