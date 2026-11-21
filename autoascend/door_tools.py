"""Verified player commands for preserving a usable door."""
from nle import nethack as nh

from .glyph import G, MON, SS


MANUAL_LOCK_TOOLS = ('skeleton key', 'lock pick')
UNLOCK_TOOLS = MANUAL_LOCK_TOOLS + ('credit card',)
LOCKING_MESSAGES = ('The door locks!', 'The door swings shut, and locks!',
                    'The broken door reassembles and locks!',
                    'A cloud of dust springs up and assembles itself into a door!')


def known_tool(agent, names):
    for name in names:
        for item in agent.inventory.items:
            if (item.is_unambiguous() and item.object.name == name
                    and (not item.is_wand() or
                         (item.comment != 'EMPT' and not agent.inventory.is_known_empty(item)))):
                return item
    return None


def charged_opening_wand(agent):
    """An unknown charge count cannot guarantee the exit from a locked room."""
    wand = known_tool(agent, ('opening',))
    if wand is not None:
        counts = wand.parse_charge_counts(wand.uses)
        if counts is not None and counts[1] > 0:
            return wand
    return None


def _ready(agent, door, glyphs):
    b = agent.blstats
    level = agent.current_level()
    return (getattr(agent.env, 'native_interface_enabled', False)
            and agent.env.native_request()['kind'] == 'command'
            and not b.prop_mask and not agent.character.prop.polymorph
            and max(abs(door[0] - b.y), abs(door[1] - b.x)) == 1
            and int(agent.glyphs[door]) in glyphs
            and not level.shop[door] and not level.shop_interior[door])


def _direction_prompt(agent):
    request = agent.env.native_request()
    return (request['kind'] == 'question' and request['prompt'] == 'In what direction?'
            and not request['choices'])


def _cancel_owned_prompt(agent):
    if agent.env.native_request()['kind'] != 'command':
        agent.step(nh.Command.ESC)


def close_door(agent, door):
    """Close an adjacent intact door and verify the changed terrain."""
    if not _ready(agent, door, G.DOOR_OPENED):
        return False
    # lock.c:777-865. An occupied, broken, or resisting door stays open.
    with agent.panic_if_position_changes(), agent.atom_operation():
        agent.step(nh.Command.CLOSE)
        if not _direction_prompt(agent):
            _cancel_owned_prompt(agent)
            return False
        agent.direction(*door)
        return int(agent.glyphs[door]) in G.DOOR_CLOSED


def change_manual_lock(agent, door, *, lock):
    """Apply a fitting tool and confirm only the requested lock direction."""
    if not _ready(agent, door, G.DOOR_CLOSED):
        return False
    # lock.c:479-525. A credit card can unlock but cannot lock. A key is
    # quicker than a pick for a Valkyrie. Both toggle only after confirmation.
    tool = known_tool(agent, MANUAL_LOCK_TOOLS if lock else UNLOCK_TOOLS)
    if tool is None:
        return False
    letter = agent.inventory.items.get_letter(tool)
    expected = 'Lock it?' if lock else 'Unlock it?'
    success = (('You succeed in locking the door.',) if lock else
               ('You succeed in unlocking the door.', 'You succeed in picking the lock.'))

    def commands():
        request = agent.env.native_request()
        if not request['prompt'].startswith('What do you want to use or apply?'):
            if request['kind'] != 'command':
                yield nh.Command.ESC
            return
        yield letter
        if not _direction_prompt(agent):
            if agent.env.native_request()['kind'] != 'command':
                yield nh.Command.ESC
            return
        direction = agent.calc_direction(agent.blstats.y, agent.blstats.x, *door)
        yield nh.CompassDirection[direction.upper()]
        request = agent.env.native_request()
        if request['kind'] == 'question' and request['prompt'] == expected:
            yield 'y'
        elif request['kind'] != 'command':
            yield nh.Command.ESC

    with agent.panic_if_position_changes(), agent.atom_operation():
        agent.step(nh.Command.APPLY, commands())
        return any(message in (agent.message or '') for message in success)


def change_wand_lock(agent, door, *, lock):
    """Apply a known door wand along a clear, adjacent line."""
    door_glyphs = G.DOOR_CLOSED | G.DOOR_OPENED | {SS.S_ndoor} if lock else G.DOOR_CLOSED
    if not _ready(agent, door, door_glyphs):
        return False
    wand = known_tool(agent, ('locking' if lock else 'opening',))
    if wand is None:
        return False
    # lock.c:954-1017 and zap.c:3449-3453. Locking makes even an open
    # doorway stop the beam. Opening still leaves a closed door to stop it.
    # Publicly visible stacks can contain boxes changed by bhitpile first.
    if agent.current_level().items[door]:
        return False
    agent.zap(wand, agent.calc_direction(agent.blstats.y, agent.blstats.x, *door))
    messages = LOCKING_MESSAGES if lock else ('The door unlocks!',)
    return any(message in (agent.message or '') for message in messages)


def strike_through_door(agent, door):
    """Fire only at a currently disclosed hostile on a checked bolt line."""
    from .combat.monster_utils import has_active_attack
    from .combat.wand_safety import safe_striking_path, striking_affects_species

    if (not _ready(agent, door, G.DOOR_CLOSED)
            or (agent.inventory.engraving_below_me or '').lower() == 'elbereth'):
        return False
    wand = known_tool(agent, ('striking',))
    if wand is None:
        return False
    b = agent.blstats
    dy, dx = int(door[0] - b.y), int(door[1] - b.x)
    height, width = agent.glyphs.shape
    # zap.c:3047,3428-3453. An immediate striking bolt can carry through
    # the destroyed door. Elemental rays end there (zap.c:4622-4650).
    for distance in range(2, 7):
        y, x = int(b.y + dy * distance), int(b.x + dx * distance)
        if not (0 <= y < height and 0 <= x < width):
            break
        glyph = int(agent.glyphs[y, x])
        if glyph not in G.MONS:
            continue
        mon = MON.permonst(glyph)
        if (not has_active_attack(mon) or not striking_affects_species(mon)
                or mon.mname == 'gas spore' or agent.monster_tracker.peaceful_monster_mask[y, x]):
            return False
        pos = (y, x)
        # Telepathy can disclose a monster without a walkable path to it.
        # Check all public listings along the full bolt line for bystanders.
        inspected = agent.monster_tracker.take_all_monsters()
        hostiles = {p for p, label in inspected.items() if 'peaceful' not in label and 'tame' not in label}
        if pos not in hostiles:
            return False
        b = agent.blstats
        if (not _ready(agent, door, G.DOOR_CLOSED) or int(agent.glyphs[pos]) != glyph
                or not safe_striking_path(agent, dy, dx, through_door=door, inspected_hostiles=hostiles)):
            return False
        agent.zap(wand, agent.calc_direction(b.y, b.x, *door))
        return True  # A shot is an action, even if the target survived or the bolt missed.
    return False
