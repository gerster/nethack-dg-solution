"""Public room-boundary shop inference, no native room-number input.

Port BotHack dungeon.clj:557-596 boundary/room-flood exclusions (doors,
corridors and missing-wall cuts). NetHack3.6.7 shk.c:391-399 uses actual
non-edge shop room membership, not arbitrary connected walkable terrain;
mklev.c:1045-1088 assigns rectangular room interiors/edges separately.
"""
import numpy as np
from . import utils
from .glyph import G,SS,SHOP


def update(level, keepers, hero, shop_type=None):
    """Rebuild anchored regions as public boundaries become known.

    Ordinary play initializes on an empty map. Do not silently clear a legacy
    map when enabled mid-game without anchor provenance. No model, native
    lookup, path request or RNG. Existing one-square safety fringe retained.
    """
    if not hasattr(level,'_shop_room_anchors'):
        if level.shop.any() or level.shop_interior.any():return False
        level._shop_room_anchors=set()
    walls=utils.isin(level.objects,G.WALL)
    corridors=utils.isin(level.objects,{SS.S_corr,SS.S_litcorr})
    doors=utils.isin(level.objects,G.DOORS)
    inferred=((utils.translate(walls,1,0)&utils.translate(walls,-1,0))
              |(utils.translate(walls,0,1)&utils.translate(walls,0,-1)))&level.walkable
    # A positively observed door already bounds the flood. Do not invent a
    # second entrance in its adjacent narrow vestibule: that erases the
    # legitimate stock fringe and can omit the real door from shop safety.
    # The explicit door and known corridors still cannot be crossed.
    inferred &= ~utils.dilate(doors,radius=1,with_diagonal=False)
    entry=inferred|doors
    room=level.walkable&~entry&~corridors
    anchors={p for p in level._shop_room_anchors if room[p]}
    for y,x in keepers:
        y,x=int(y),int(x)
        if not level.walkable[y,x] or corridors[y,x] or doors[y,x] or walls[y,x]:continue
        if room[y,x]:anchors.add((y,x))
        else:
            # BotHack floodfill-room starts from the keeper and neighbors.
            # A newly recognized narrow vestibule is a boundary, not proof
            # that the shop vanished. Seed only neighboring room cells;
            # never start BFS on a forbidden door/corridor or cross it.
            for yy in range(max(0,y-1),min(room.shape[0],y+2)):
                for xx in range(max(0,x-1),min(room.shape[1],x+2)):
                    if room[yy,xx]:anchors.add((yy,xx))
    level._shop_room_anchors=anchors
    shop=np.zeros_like(level.shop);interior=np.zeros_like(level.shop_interior)
    for y,x in sorted(anchors):
        # utils.bfs includes its origin even if forbidden. Validate the seed
        # before calling it so a doorway keeper cannot bridge both sides.
        region=utils.bfs(y,x,walkable=room,walkable_diagonally=room,can_squeeze=False)!=-1
        fringe=utils.dilate(region,radius=1)
        shop|=fringe
        # Keep the legacy conservative fringe even before adjacent terrain
        # is known. Requiring room here removed legitimate shop stock quotes;
        # only positive corridor/door evidence excludes that fringe.
        # Known doors are edges, not a one-square exclusion around the edge.
        # Their adjacent room floor remains interior (mklev.c:1063-1088).
        # Only uncertain inferred entrances retain the conservative buffer.
        interior|=fringe&~corridors&~doors&~utils.dilate(inferred,radius=1,with_diagonal=False)
        if fringe[hero] and shop_type is not None:level.shop_type[fringe]=shop_type
    level.shop[:]=shop;level.shop_interior[:]=interior
    level.shop_type[~shop]=SHOP.UNKNOWN
    return True
