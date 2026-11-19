"""Detect turn-advancing route loops from ordinary NLE observations."""
from dataclasses import dataclass

from native_interface.transport import decode
from nle import nethack as nh


STAIR_COMMANDS = {ord('<'), ord('>')}
SEARCH = int(nh.Command.SEARCH)
DIGITS = range(ord('0'), ord('9') + 1)
STAIR_CROSSINGS = 6
SEARCH_TURNS = 40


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

    def action(self, observation, action_index):
        command = int(nh.ACTIONS[action_index])
        prefix, self.count_prefix = self.count_prefix, None
        if command not in STAIR_COMMANDS and command != SEARCH and command not in DIGITS:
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
        glyphs = observation['glyphs'].tobytes() if command == SEARCH else None
        self.pending = (command, boundary, public_progress(observation), glyphs)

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
            return None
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
