"""Use body armor already available along a known engulfing push lane."""
from nle import nethack as nh

from . import equipment_policy, objects as O
from .command_protocol import at_command_boundary
from .glyph import Hunger
from .item import Item


def prepare(logic, stance, front):
    a = logic.agent
    b = a.blstats
    inv = a.inventory
    lane = getattr(logic, '_soko_jelly_lane', None)
    if lane is None:
        return False
    level, origin, direction, until, attempted = lane
    dy, dx = front[0] - stance[0], front[1] - stance[1]
    sy, sx = stance[0] - origin[0], stance[1] - origin[1]
    if (a.current_level().key() != level or b.time >= until
            or (dy, dx) != direction or sy * dx != sx * dy
            or not 0 <= sy * dy + sx * dx <= 10 or (b.y, b.x) != stance
            or inv.items.suit is not None or inv.items.cloak is not None
            or b.hitpoints * 5 < b.max_hitpoints * 4 or b.hunger_state >= Hunger.WEAK
            or b.carrying_capacity or a.character.prop.polymorph
            or int(a.last_observation['blstats'][nh.NLE_BL_CONDITION])
            or not at_command_boundary(a) or a.hostile_near(4)
            or not getattr(inv.items, '_inventory_valid', False)):
        return False

    def candidates(items):
        for item in items:
            if (not item.is_armor() or not item.is_unambiguous() or item.count != 1
                    or item.shop_status != Item.NOT_SHOP or item.object.sub != O.ARM_SUIT
                    or item.object.mgc or item.weight() <= 150):
                continue
            # hack.c:367-375,3023-3058: a suit alone above 150 prevents
            # the squeeze at even the maximum native capacity of 1000.
            transition = equipment_policy.assess(a, item)
            if not transition['refusal'] and not transition['requires_strategy_choice']:
                yield transition['ac_delta'], item

    owned = min(candidates(inv.items), key=lambda c: c[0], default=None)
    if owned is not None and 'wear' not in attempted:
        attempted.add('wear')
        armor = owned[1]
        before = b.armor_class
        with a.inventory_transaction():
            inv.wear(armor, smart=False)
            inv.items.update(force=True)
        worn = inv.items.suit
        a.log(f'SOKO push armor worn={worn.text if worn else None!r} '
              f'AC={before}->{a.blstats.armor_class} pack={inv.items.total_weight}')
        return True

    old = inv._previous_blstats
    if (stance in attempted or old is None or
            (old.dungeon_number, old.level_number, old.y, old.x) != (*level, *stance)
            or inv.items.free_slots() < 1):
        return False
    cap = a.character.carrying_capacity
    ground = min((c for c in candidates(inv.items_below_me or ())
                  if inv.items.total_weight + c[1].weight() <= cap),
                 key=lambda c: c[0], default=None)
    if ground is None:
        return False
    attempted.add(stance)
    a.log(f'SOKO push armor acquire {ground[1].text!r} at {stance}')
    with a.inventory_transaction():
        inv.pickup(ground[1])
    return True
