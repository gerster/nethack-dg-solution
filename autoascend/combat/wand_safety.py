"""Conservative mapped paths for immediate striking bolts in Sokoban."""
from .. import jf_config
from ..glyph import G
from ..level import Level


def safe_striking_path(agent, dy, dx):
    """Check the full maximum bolt range, not just the adjacent target.

    NetHack 3.6.7 zap.c:3047 uses rn1(8,6), at most thirteen squares.
    bhit stops at the first monster hit (zap.c:1886-1905) and stops at solid
    wall/rock (IS_ROCK); bhito at zap.c:1950-1960 breaks boulders/statues.
    Closed doors can also break; never assume they stop it.
    Unknown cells fail closed. This is public map knowledge, not engine truth.
    """
    if (dy, dx) == (0, 0) or dy not in (-1, 0, 1) or dx not in (-1, 0, 1):
        return False
    if agent.character.prop.blind or agent.character.prop.hallu:
        return False
    level = agent.current_level()
    soko_v1 = bool(
        (jf_config.P30_TE2_ZOO_SEARCH_V1 or jf_config.P32_SOKO_ZERO_CHURN_FIXES_V1 or jf_config.P32_SOKO41_LIGHTSPEED_AGENCY_V1)
        and level.dungeon_number == Level.SOKOBAN
    )
    solved_41 = False
    vis_mons = None
    if soko_v1:
        try:
            solved_41 = (
                level.key() == (Level.SOKOBAN, 1)
                and bool(getattr(agent, '_soko_top_solved', lambda: False)())
            )
            if solved_41:
                vis_mons = {(int(m[1]), int(m[2])) for m in agent.get_visible_monsters()}
        except Exception:  # noqa: BLE001
            solved_41 = False
            vis_mons = None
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
        # Only stop at first visible hostile on SOLVED 4:1 (0 holes left -> zero boulder-shortage risk).
        if solved_41 and vis_mons and (y, x) in vis_mons:
            return True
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


_SHOP_HAZARD_WANDS = frozenset({
    'striking', 'fire', 'cold', 'lightning', 'magic missile',
    'death', 'sleep', 'digging', 'teleportation', 'polymorph',
})


def wand_ray_endangers_shop(agent, wand_name, dy, dx, *, item=None, monsters=None):
    """True when zapping `wand_name` in direction (dy, dx) risks shattering shop goods
    or hitting a peaceful shopkeeper (NetHack 3.6.7 shk.c / zap.c:1950-2002).

    Returns False in Sokoban, when no shop is known on the level, or when the
    shopkeeper is already angry.
    """
    if wand_name not in _SHOP_HAZARD_WANDS:
        return False
    if (dy, dx) == (0, 0) or dy not in (-1, 0, 1) or dx not in (-1, 0, 1):
        return False
    level = agent.current_level()
    if level.dungeon_number == Level.SOKOBAN or getattr(level, 'angry_shk', False):
        return False
    shop = getattr(level, 'shop', None)
    shop_int = getattr(level, 'shop_interior', None)
    has_shop = bool((shop is not None and shop.any()) or (shop_int is not None and shop_int.any()))
    if not has_shop:
        return False
    bl = agent.blstats
    by, bx = int(bl.y), int(bl.x)
    H, W = level.objects.shape
    if 0 <= by < H and 0 <= bx < W and ((shop is not None and shop[by, bx]) or (shop_int is not None and shop_int[by, bx])):
        return True
    # Trace ray path (up to 13 tiles; also use simulate_wand_path for bouncing ray wands).
    pm = getattr(getattr(agent, 'monster_tracker', None), 'peaceful_monster_mask', None)
    if item is not None and callable(getattr(item, 'is_ray_wand', None)) and item.is_ray_wand():
        try:
            from .fight_heur import simulate_wand_path
            vis = monsters if monsters is not None else agent.get_visible_monsters()
            for ry, rx, hit_obj, p in simulate_wand_path(agent, item, vis, dy, dx):
                if p <= 0:
                    continue
                if 0 <= ry < H and 0 <= rx < W:
                    if (shop_int is not None and shop_int[ry, rx]) or (shop is not None and shop[ry, rx]):
                        return True
                    if hit_obj == 'peaceful' or (pm is not None and pm[ry, rx]):
                        return True
            return False
        except Exception:  # noqa: BLE001
            pass
    y, x = by, bx
    for _ in range(13):
        y, x = y + dy, x + dx
        if not (0 <= y < H and 0 <= x < W):
            break
        if (shop_int is not None and shop_int[y, x]) or (shop is not None and shop[y, x]):
            return True
        if pm is not None and pm[y, x]:
            return True
        rem = level.objects[y, x]
        if rem in G.WALL or rem in G.STONE:
            break
    return False
