"""Conservative mapped paths for immediate striking bolts in Sokoban."""
from ..glyph import G, MON


def safe_striking_path(agent, dy, dx, *, through_door=None, inspected_hostiles=()):
    """Check the full maximum bolt range, not just the adjacent target.

    NetHack 3.6.7 zap.c:3047 uses rn1(8,6), at most thirteen squares.
    bhit can continue beyond a monster and bhito at zap.c:1950-1960 breaks
    boulders/statues. Only a caller that selected an exact closed door can
    permit breaking it. The rest of the maximum bolt path still must be safe.
    Unknown cells fail closed. This is public map knowledge, not engine truth.
    """
    if (dy, dx) == (0, 0) or dy not in (-1, 0, 1) or dx not in (-1, 0, 1):
        return False
    if agent.character.prop.blind or agent.character.prop.hallu:
        return False
    level = agent.current_level()
    y, x = agent.blstats.y, agent.blstats.x
    for _ in range(13):
        y, x = y + dy, x + dx
        if not (0 <= y < agent.glyphs.shape[0] and 0 <= x < agent.glyphs.shape[1]):
            return False
        remembered, displayed = level.objects[y, x], agent.glyphs[y, x]
        if remembered in G.BOULDER or displayed in G.BOULDER or \
                remembered in G.STATUES or displayed in G.STATUES:
            return False
        point = (y, x)
        breaking_door = point == through_door and displayed in G.DOOR_CLOSED
        if ((remembered in G.DOOR_CLOSED or displayed in G.DOOR_CLOSED) and not breaking_door
                or remembered in G.BARS or displayed in G.BARS):
            return False
        if level.shop[y, x] or level.shop_interior[y, x] or \
                agent.monster_tracker.peaceful_monster_mask[y, x] or displayed in G.PETS:
            return False
        if remembered in G.WALL and not breaking_door:
            return True
        if (not breaking_door and (remembered < 0 or remembered in G.STONE
                                  or displayed in G.INVISIBLE_MON or not level.walkable[y, x])):
            return False
        if any(any(g in G.BOULDER or g in G.STATUES for g in item.display_glyphs())
               for item in level.items[y, x]):
            return False
        if through_door is not None and displayed in G.MONS and MON.permonst(displayed).mname == 'gas spore':
            return False
        # Do not shoot through an unclassified displayed monster.
        if (displayed in G.MONS and point not in inspected_hostiles
                and not any(m[1] == y and m[2] == x for m in agent.get_visible_monsters())):
            return False
    return True


def striking_affects_species(mon):
    """Known innate magic immunity; unknown carried defenses remain unknown.

    mondata.c:114-125 resists_magm: AD_MAGM, baby gray dragon, AD_RBRE.
    This is not the separate probabilistic monster MR saving throw.
    """
    return getattr(mon, 'mname', '') not in {
        'gray dragon', 'baby gray dragon', 'Angel', 'Oracle', 'Yeenoghu',
        'Chromatic Dragon',
    }


def elemental_ray_affects_species(item, mon):
    """Known fire/cold immunity gives no combat damage reward.

    This is public identified species knowledge, never individual monster state.
    zap.c:3624-3627,3644-3647 break before damage and item destruction. Lightning
    is deliberately separate: zap.c:3706-3715 can still blind a resistant target.
    """
    if not item.is_unambiguous():
        return True
    name = item.object.name
    resistance = {'fire': 0x01, 'cold': 0x02}.get(name, 0)
    # An adjacent invisible/unidentified threat uses Agent's dummy_permonst.
    # It has no species resistance knowledge. Keep the old damage estimate;
    # absence of knowledge must neither crash combat nor imply immunity.
    known_resists = getattr(mon, 'mresists', None)
    if known_resists is None:
        return True
    return not (resistance and int(known_resists) & resistance)
