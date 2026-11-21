"""Secure a known room or the outside of the zoo while wounded."""
from dataclasses import dataclass

from autoascend import door_tools, jf_config
from autoascend.combat.monster_utils import has_active_attack
from autoascend.command_protocol import at_command_boundary
from autoascend.glyph import G, MON, SS, Hunger
from autoascend.level import Level
from autoascend.prize_approach import PrizeApproach
from autoascend.strategy import Strategy

from .loot import here
from .sokoban_retreat import NO_HEAL_TURNS, melee_reach


RECOVER_HP = 0.85
DOORWAY = G.DOORS | {SS.S_ndoor}
ROOM_FLOOR = G.FLOOR - {SS.S_ndoor}
# monflag.h:72-83,121; monmove.c:818-821,1304-1395. The known
# base species is a reason to reject cover, never proof of its inventory.
DOOR_BYPASS = 0x04 | 0x08 | 0x20  # amorphous, wallwalk, tunnel
NO_HANDS = 0x2000
GIANT = 0x2000


def _opens_unlocked(monster):
    return not monster.mflags1 & NO_HANDS and monster.msize > 0


def _bypasses_door(monster):
    return (getattr(monster, 'mflags1', DOOR_BYPASS) & DOOR_BYPASS
            or getattr(monster, 'mflags2', 0) & GIANT
            or monster.mname in ('Death', 'Famine', 'Pestilence', 'Wizard of Yendor'))


def _room_exit(agent, start):
    """One confirmed entrance from an enclosed set of observed floor tiles."""
    level = agent.current_level()
    if level.objects[start] not in ROOM_FLOOR:
        return None
    pending = [start]
    room = {start}
    exits = set()
    while pending:
        y, x = pending.pop()
        for p in agent.neighbors(y, x, shuffle=False, diagonal=False):
            terrain = level.objects[p]
            if terrain in DOORWAY:
                exits.add(p)
            elif terrain in ROOM_FLOOR and level.seen[p] and p not in room:
                room.add(p)
                pending.append(p)
            elif p not in room and terrain not in G.WALL:
                return None  # Unknown border, alternate exit, or feature.
        if len(room) > 24 or len(exits) > 1:
            return None
    if len(exits) != 1:
        return None
    door, = exits
    for y, x in room:
        if level.shop[y, x] or level.shop_interior[y, x]:
            return None
        if any(p not in room and p != door and level.objects[p] not in G.WALL
               for p in agent.neighbors(y, x, shuffle=False)):
            return None  # Do not count a diagonal gap as a sealed wall.
    return door, room


@dataclass
class Refuge:
    level: tuple
    door: tuple
    stance: tuple
    room: set | None
    lock: bool
    hp: int
    healed_at: int
    closed: bool = False
    locked: bool = False
    leaving: bool = False
    failures: int = 0


class DoorRefuge:
    def __init__(self, agent, journal):
        self.agent = agent
        self.journal = journal
        self.refuge = None
        self.last_attempt = None

    def _record(self, operation, refuge, success):
        a = self.agent
        self.journal(dict(event='native_door_refuge', operation=operation, success=success,
                          door=refuge.door, here=here(a), turn=int(a.blstats.time), hp=int(a.blstats.hitpoints)))

    def _build(self, door, stance, room, threats):
        a = self.agent
        b = a.blstats
        if not threats or any(_bypasses_door(mon) for _, _, mon in threats):
            return None
        manual = door_tools.known_tool(a, door_tools.MANUAL_LOCK_TOOLS)
        wand = door_tools.known_tool(a, ('locking',))
        opener = door_tools.known_tool(a, door_tools.UNLOCK_TOOLS)
        wand_escape = door_tools.charged_opening_wand(a)
        can_lock = manual is not None or (wand is not None and (opener is not None or wand_escape is not None))
        hostile_opener = any(_opens_unlocked(mon) for _, _, mon in threats)
        # Peaceful monsters can undo a closed door too (monmove.c:1349).
        # Use a lock if we have a way back out and see a potential opener.
        wants_lock = hostile_opener or (can_lock and any(
            p != stance and (room is None or p not in room) and MON.is_monster(int(a.glyphs[p]))
            and _opens_unlocked(MON.permonst(int(a.glyphs[p])))
            for p in a.neighbors(*door, shuffle=False)))
        glyph = int(a.glyphs[door])
        if ((glyph not in G.DOOR_OPENED and not (glyph == SS.S_ndoor and wand is not None and can_lock))
                or (hostile_opener and not can_lock)):
            return None
        return Refuge(a.current_level().key(), door, stance, room, wants_lock or glyph == SS.S_ndoor,
                      int(b.hitpoints), int(b.time))

    def _choose(self, pos, threats):
        a = self.agent
        level = a.current_level()
        tag = getattr(a.global_logic, '_bh_tags', {}).get(level.key())
        gate = PrizeApproach.ENTRIES.get(tag)
        if (level.key() == (Level.SOKOBAN, 1) and gate is not None and not getattr(level, 'soko_holes', ())
                and pos[1] == gate[1] + 1 and abs(pos[0] - gate[0]) <= 1
                and all(x < gate[1] for _, x, _ in threats)):
            return self._build(gate, pos, None, threats)

        known = _room_exit(a, pos)
        if known is not None:
            door, room = known
            if max(abs(door[0] - pos[0]), abs(door[1] - pos[1])) == 1 and all((y, x) not in room for y, x, _ in threats):
                return self._build(door, pos, room, threats)

        # Reach a confirmed single-exit room across one adjacent open door.
        # Bind both steps so combat cannot repeatedly take back the threshold.
        walking = a.walking_bfs()
        for dy, dx in a.neighbors(*pos, shuffle=False, diagonal=False):
            door = (dy, dx)
            if walking[door] != 1 or int(a.glyphs[door]) not in G.DOOR_OPENED:
                continue
            stance = (2 * dy - pos[0], 2 * dx - pos[1])
            if not (0 <= stance[0] < walking.shape[0] and 0 <= stance[1] < walking.shape[1]):
                continue
            known = _room_exit(a, stance)
            if (known is None or known[0] != door or walking[stance] != 2
                    or any((y, x) in known[1] or max(abs(y - dy), abs(x - dx)) < melee_reach(mon)
                           for y, x, mon in threats)):
                continue
            refuge = self._build(door, stance, known[1], threats)
            if refuge is not None:
                return refuge
        return None

    @Strategy.wrap
    def strategy(self):
        if not jf_config.SOKO_DEFENSIVE_DOORS:
            yield False
        a = self.agent
        b = a.blstats
        if b.prop_mask or a.character.prop.polymorph or not at_command_boundary(a):
            yield False
        pos = (int(b.y), int(b.x))
        refuge = self.refuge
        if refuge is None and (b.hitpoints >= RECOVER_HP * b.max_hitpoints or b.hunger_state >= Hunger.WEAK
                               or self.last_attempt == (a.current_level().key(), pos, int(b.time))):
            yield False
        threats = [(int(y), int(x), mon) for _, y, x, mon, _ in a.get_visible_monsters()
                   if max(abs(b.y - y), abs(b.x - x)) <= 6 and has_active_attack(mon)]
        if refuge is None:
            if not threats:
                yield False
            refuge = self._choose(pos, threats)
            if refuge is None:
                yield False
        elif a.current_level().key() != refuge.level or pos not in (refuge.stance, refuge.door):
            self.refuge = None
            yield False
        if refuge.room is not None and any((y, x) in refuge.room for y, x, _ in threats):
            self.refuge = None
            yield False
        if refuge.room is None and any(x >= refuge.door[1] for _, x, _ in threats):
            self.refuge = None
            yield False

        if pos != refuge.stance:
            step = refuge.stance if pos == refuge.door else refuge.door
            if a.walking_bfs()[step] != 1 or any(
                    max(abs(y - step[0]), abs(x - step[1])) < melee_reach(mon) for y, x, mon in threats):
                self.refuge = None
                yield False
            yield True
            self.refuge = refuge
            a.move(*step)
            self._record('enter', refuge, (a.blstats.y, a.blstats.x) == step)
            return

        glyph = int(a.glyphs[refuge.door])
        if glyph not in DOORWAY or (refuge.closed and glyph not in G.DOOR_CLOSED):
            # A door opened or broke after we secured it. Rebid combat.
            self._record('cover_lost', refuge, False)
            self.refuge = None
            self.last_attempt = (refuge.level, pos, int(b.time))
            yield False
        if refuge.closed and int(b.hitpoints) < refuge.hp:
            self._record('cover_damaged', refuge, False)
            self.refuge = None
            yield False
        if int(b.hitpoints) > refuge.hp:
            refuge.hp, refuge.healed_at = int(b.hitpoints), int(b.time)
        if (b.hitpoints >= RECOVER_HP * b.max_hitpoints or b.hunger_state >= Hunger.WEAK
                or b.time - refuge.healed_at >= NO_HEAL_TURNS):
            refuge.leaving = True

        yield True
        self.refuge = refuge
        self.last_attempt = (refuge.level, pos, int(b.time))
        door = refuge.door
        if refuge.leaving:
            self._leave(refuge)
        elif glyph == SS.S_ndoor:
            refuge.locked = refuge.closed = door_tools.change_wand_lock(a, door, lock=True)
            self._record('restore_and_lock', refuge, refuge.locked)
        elif not refuge.closed:
            refuge.closed = door_tools.close_door(a, door)
            self._record('close', refuge, refuge.closed)
        elif refuge.lock and not refuge.locked:
            if door_tools.known_tool(a, door_tools.MANUAL_LOCK_TOOLS) is not None:
                refuge.locked = door_tools.change_manual_lock(a, door, lock=True)
            else:
                refuge.locked = door_tools.change_wand_lock(a, door, lock=True)
            self._record('lock', refuge, refuge.locked)
        else:
            a.search(strategic_owned=True)
            return
        if self.refuge is not None:
            success = refuge.locked if refuge.closed and refuge.lock and glyph in G.DOOR_CLOSED else refuge.closed
            if not refuge.leaving:
                self._retry_or_leave(refuge, success)

    def _retry_or_leave(self, refuge, success):
        refuge.failures = 0 if success else refuge.failures + 1
        if refuge.failures >= 3:
            self.refuge = None

    def _leave(self, refuge):
        a = self.agent
        door = refuge.door
        if refuge.locked:
            if door_tools.known_tool(a, door_tools.UNLOCK_TOOLS) is not None:
                success = door_tools.change_manual_lock(a, door, lock=False)
            else:
                success = door_tools.change_wand_lock(a, door, lock=False)
            if success:
                refuge.locked = False
            self._record('unlock', refuge, success)
        else:
            success = (a.glyphs[door] not in G.DOOR_CLOSED or a.open_door(*door, explicit=True))
            self._record('reopen', refuge, success)
            if success:
                self.refuge = None
                return
        self._retry_or_leave(refuge, success)
