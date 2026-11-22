"""Reopen an entry-floor route sealed by a monster reading earth."""

from nle import nethack as nh

from . import jf_config
from .command_protocol import at_command_boundary
from .glyph import G, Hunger, MON
from .item import Item
from .item.hunger import STAPLES
from .level import Level


_ORCS = frozenset({'goblin', 'hill orc', 'Mordor orc', 'Uruk-hai', 'orc-captain'})
_CACHE_KIND = 'sokoban_earth_choke'


def _here(agent):
    return int(agent.blstats.y), int(agent.blstats.x)


def observe_refusal(logic, holes, stance, delta, history_start):
    agent = logic.agent
    level = agent.current_level()
    if (level.key() != (Level.SOKOBAN, 4) or len(holes) != 1
            or sum(map(abs, delta)) != 1 or getattr(logic, '_earth_choke_attempted', False)):
        return
    if not any('You try to move the boulder, but in vain.' in message
               for message in agent._message_history[history_start:]):
        return
    # muse.c:1459-1492. A nearby reader drops boulders on adjacent squares.
    # With a blocked sight line the second boulder can still look like floor.
    recent = ' '.join(filter(None, agent._message_history[max(0, history_start - 16):history_start]))
    if (' reads ' not in recent or 'The ceiling rumbles ' not in recent
            or 'hit by a boulder!' not in recent):
        return
    y, x = stance
    dy, dx = delta
    front, beyond = (y + dy, x + dx), (y + 2 * dy, x + 2 * dx)
    if (agent.glyphs[front] in G.BOULDER and level.objects[beyond] in G.FLOOR
            and agent.walking_bfs()[beyond] < 0):
        logic._earth_choke = level.key(), stance, delta, agent.blstats.time


def _fit_light_pack(inventory, allowance):
    """Choose up to three owned food stacks, leaving equipment and ammo in hand."""
    items = inventory.items
    if items.total_weight <= allowance:
        return []
    food = sorted((item for item in items
                   if item.category == nh.FOOD_CLASS and item.shop_status == Item.NOT_SHOP
                   and item.count == 1 and item.is_unambiguous() and item.object.name in STAPLES
                   and item.can_be_dropped_from_inventory()),
                  key=lambda item: (-item.weight(), item.text))
    weight = items.total_weight
    for index, item in enumerate(food[:3]):
        weight -= item.weight()
        if weight <= allowance:
            return food[:index + 1]
    return None


def cross(logic):
    agent = logic.agent
    b = agent.blstats
    level, stance, (dy, dx), turn = logic._earth_choke
    logic._earth_choke = None
    front = stance[0] + dy, stance[1] + dx
    if (agent.current_level().key() != level or _here(agent) != stance or b.time > turn + 1
            or agent.glyphs[front] not in G.BOULDER
            or b.gold or b.carrying_capacity or b.hunger_state >= Hunger.WEAK
            or b.hitpoints * 4 < b.max_hitpoints * 3 or agent.character.prop.polymorph
            or int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION])
            or agent.in_atom_operation or getattr(agent, '_haiku_item_transaction', False)
            or not at_command_boundary(agent) or agent.hostile_near(1)):
        return False
    logic._earth_choke_attempted = True
    inv = agent.inventory
    with agent.inventory_transaction(), agent.atom_operation(allow_update=True):
        inv.items.update(force=True)
        if not inv.items.main_hand or not inv.items.off_hand:
            return True
        # hack.c:367-374,3023-3058. A normal hero can squeeze with a pack
        # at least 850 weight units below their public carrying capacity.
        allowance = agent.character.carrying_capacity - 850
        cache = _fit_light_pack(inv, allowance)
        if cache is None:
            return True
        bindings = [(inv.items.get_letter(item), item.text) for item in cache]
        agent.log(f'SOKO EARTH_CHOKE start {stance} direction {(dy, dx)} '
                  f'cache {[name for _, name in bindings]}')
        for letter, name in bindings:
            item = next((item for item in inv.items
                         if inv.items.get_letter(item) == letter and item.text == name), None)
            if item is None or not item.can_be_dropped_from_inventory() or agent.hostile_near(1):
                return True
            inv.drop(item, smart=False, recovery_kind=_CACHE_KIND)
            inv.items.update(force=True)
        if inv.items.total_weight > allowance or agent.hostile_near(1):
            return True

        squeezes = swings = 0
        for _ in range(6):
            b = agent.blstats
            if (agent.current_level().key() != level
                    or b.hitpoints * 4 < b.max_hitpoints * 3 or b.hunger_state >= Hunger.WEAK
                    or int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION])):
                break
            y, x = _here(agent)
            target = y + dy, x + dx
            glyphs = agent.glyphs
            if not (0 <= target[0] < glyphs.shape[0] and 0 <= target[1] < glyphs.shape[1]):
                break
            glyph = int(glyphs[target])
            if MON.is_monster(glyph):
                adjacent = [(my, mx) for _, my, mx, _, _ in agent.get_visible_monsters()
                            if max(abs(my - y), abs(mx - x)) <= 1]
                if (not squeezes or swings >= 2 or adjacent != [target]
                        or MON.permonst(glyph).mname not in _ORCS):
                    break
                swings += 1
            elif glyph not in G.BOULDER and glyph not in G.FLOOR:
                break
            history = len(agent._message_history)
            try:
                agent.direction(*target)
            finally:
                if agent.current_level().key() == level and _here(agent) == target:
                    if any('squeeze yourself into a small opening' in message
                           for message in agent._message_history[history:]):
                        squeezes += 1
                        logic._soko_squeeze_underfoot = level, target
                        if jf_config.SOKO_TRACK_SQUEEZE_LUCK:
                            agent.add_bad_luck(1, 'Sokoban earth choke squeeze')
                        agent.log(f'SOKO EARTH_CHOKE squeezed onto {target}')
                    else:
                        logic._soko_squeeze_underfoot = None
                        logic.__dict__.get('_endgame_plan', {}).pop((level, False), None)
                        agent.log(f'SOKO EARTH_CHOKE released at {target} with {agent.blstats.hitpoints} HP')
            if agent.current_level().key() != level:
                break
            if _here(agent) == target and (getattr(logic, '_soko_squeeze_underfoot', None) is None or squeezes >= 3):
                break
            if _here(agent) == (y, x) and not MON.is_monster(glyph):
                break
        if getattr(logic, '_soko_squeeze_underfoot', None) == (level, _here(agent)):
            agent.log(f'SOKO EARTH_CHOKE yielded on boulder {_here(agent)}')
    return True
