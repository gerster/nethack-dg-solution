"""Conservative mapped paths for immediate striking bolts in Sokoban."""
from ..glyph import G


def safe_striking_path(agent, dy, dx):
    """Check the full maximum bolt range, not just the adjacent target.

    NetHack 3.6.7 zap.c:3047 uses rn1(8,6), at most thirteen squares.
    bhit can continue beyond a monster and bhito at zap.c:1950-1960 breaks
    boulders/statues. Closed doors can also break; never assume they stop it.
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
        if remembered in G.DOOR_CLOSED or displayed in G.DOOR_CLOSED or \
                remembered in G.BARS or displayed in G.BARS:
            return False
        if level.shop[y, x] or level.shop_interior[y, x] or \
                agent.monster_tracker.peaceful_monster_mask[y, x] or displayed in G.PETS:
            return False
        if remembered in G.WALL:
            return True
        if remembered < 0 or remembered in G.STONE or displayed in G.INVISIBLE_MON or not level.walkable[y, x]:
            return False
        if any(any(g in G.BOULDER or g in G.STATUES for g in item.display_glyphs())
               for item in level.items[y, x]):
            return False
        # Do not shoot through an unclassified displayed monster.
        if displayed in G.MONS and not any(m[1] == y and m[2] == x for m in agent.get_visible_monsters()):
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


def wand_affects_species(wand_name, mon):
    """Species-level wand immunity check from NetHack 3.6.7 public monster data.

    - zap.c:3624-3627 (ZT_FIRE): resists_fire (MR_FIRE=0x01) breaks before damage.
    - zap.c:3644-3647 (ZT_COLD): resists_cold (MR_COLD=0x02) breaks before damage.
    - zap.c:3656-3660, monflag.h:52 (ZT_SLEEP): resists_sleep (MR_SLEEP=0x04)
      (elves, undead, golems, elementals, jellies/puddings, orange dragons).
    - zap.c:3663-3674, mondata.h:115-117,203-205 (ZT_DEATH): nonliving
      (is_undead, manes, golem, vortex), is_demon, Death, or resists_magm.
    - mondata.c:114-125 (striking): striking_affects_species (AD_MAGM immunity).
    Always returns True when species metadata is unavailable (unknown/dummy mon).
    """
    from ..glyph.monflag import MR_FIRE, MR_COLD, MR_SLEEP, M2_UNDEAD, M2_DEMON

    if mon is None:
        return True
    if wand_name == 'striking':
        return striking_affects_species(mon)
    known_resists = getattr(mon, 'mresists', None)
    if wand_name == 'fire':
        return known_resists is None or not (int(known_resists) & MR_FIRE)
    if wand_name == 'cold':
        return known_resists is None or not (int(known_resists) & MR_COLD)
    if wand_name == 'sleep':
        return known_resists is None or not (int(known_resists) & MR_SLEEP)
    if wand_name == 'death':
        if not striking_affects_species(mon):
            return False
        mflags2 = getattr(mon, 'mflags2', None)
        if mflags2 is not None and (int(mflags2) & (M2_UNDEAD | M2_DEMON)):
            return False
        mname = getattr(mon, 'mname', '') or ''
        if mname in ('Death', 'manes') or mname.endswith(' golem') or mname.endswith(' vortex'):
            return False
        return True
    return True
