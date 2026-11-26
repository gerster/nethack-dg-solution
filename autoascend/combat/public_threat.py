"""Public-state NetHack 3.6.7 LOS and action-risk comparator (read-only helper).

Uses only public map terrain, glyphs, blstats, and static species mechanics:
- NetHack 3.6.7 util/makedefs.c:3275-3345 and src/vision.c:156-184 for sight
  blockers and clear-path geometry.
- NetHack 3.6.7 src/mhitu.c:2286-2309 for pyrolisk fiery gaze (AD_FIRE, 2d6,
  requires mutual sight, ignores Elbereth).
- NetHack 3.6.7 src/monst.c:161 and src/uhitm.c:2906 for passive paralysis on
  melee contact (gelatinous cube, floating eye).
- NetHack 3.6.7 src/mondata.c:930-945 and src/dog.c:590 for stair followers.
"""
from dataclasses import dataclass, field

from ..glyph import G, MON
from ..glyph.monflag import M2_STALK


PASSIVE_PARALYSIS_SPECIES = frozenset({'gelatinous cube', 'floating eye'})
GAZE_FIRE_SPECIES = frozenset({'pyrolisk'})
# NetHack 3.6.7 mhitu.c:2288-2292: pyrolisk speed 6 vs hero 12, rn2(5) -> 4/5,
# 2d6 avg 7.0 -> 0.5 * 0.8 * 7.0 = 2.8 expected HP/turn when unresisted.
PYROLISK_GAZE_DPT = 2.8


def blocks_sight_glyph(glyph):
    """Public sight-blocking check (NetHack 3.6.7 src/vision.c:156-184)."""
    return (glyph in G.WALL or glyph in G.STONE or glyph in G.DOOR_CLOSED
            or glyph in G.BOULDER or glyph == G.UNEXPLORED)


def couldsee_clear_path(opaque_mask, src, dst):
    """Exact Bresenham clear_path from NetHack 3.6.7 util/makedefs.c:3275-3345.

    Checks intermediate squares along the hero-to-target sight ray (start square
    is assumed clear; endpoint is visible even if opaque, matching vision.c).
    """
    y1, x1 = int(src[0]), int(src[1])
    y2, x2 = int(dst[0]), int(dst[1])
    if (y1, x1) == (y2, x2):
        return True
    h, w = opaque_mask.shape
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    s1 = 1 if x2 > x1 else (-1 if x2 < x1 else 0)
    s2 = 1 if y2 > y1 else (-1 if y2 < y1 else 0)

    if s1 == 0:
        step = 1 if y2 > y1 else -1
        for y in range(y1 + step, y2, step):
            if not (0 <= y < h and 0 <= x1 < w) or opaque_mask[y, x1]:
                return False
        return True

    if s2 == 0:
        step = 1 if x2 > x1 else -1
        for x in range(x1 + step, x2, step):
            if not (0 <= y1 < h and 0 <= x < w) or opaque_mask[y1, x]:
                return False
        return True

    y, x = y1, x1
    if dy > dx:
        dxs = dy << 1
        dys = dx << 1
        error = dys - dy
        for i in range(dy):
            if i > 0 and (not (0 <= y < h and 0 <= x < w) or opaque_mask[y, x]):
                return False
            while error >= 0:
                x += s1
                error -= dxs
            y += s2
            error += dys
    else:
        dxs = dx << 1
        dys = dy << 1
        error = dys - dx
        for i in range(dx):
            if i > 0 and (not (0 <= y < h and 0 <= x < w) or opaque_mask[y, x]):
                return False
            while error >= 0:
                y += s2
                error -= dxs
            x += s1
            error += dys
    return True


@dataclass(frozen=True)
class ActionRisk:
    abstained: bool = False
    modeled_hp: float = 0.0
    adjacent_melee_hp: float = 0.0
    ranged_gaze_hp: float = 0.0
    recent_loss_hp: float = 0.0
    estimated_hp: float = 0.0
    passive_paralysis_risk: bool = False
    paralysis_followup_dpt: float = 0.0
    escape_stair_available: bool = False
    sources: tuple = field(default_factory=tuple)


def score_projected_action(
    *,
    hero_pos,
    projected_pos,
    intent,
    target_pos=None,
    monsters,
    opaque_mask,
    armor_class,
    recent_loss_by_square=None,
    blind=False,
    stair_escape_pos=None,
    dpt_fn=None,
):
    """Score one legal candidate action from a single public observation snapshot.

    - Excludes any monster entry at the real hero_pos so moving the projected
      hero square never scores the hero's own glyph as a hostile.
    - Uses NetHack 3.6.7 clear_path visibility from projected_pos to monsters
      for gaze cover.
    - Keeps passive paralysis and stair-escape availability separate from 1-turn HP.
    """
    if blind:
        recent = float((recent_loss_by_square or {}).get(tuple(projected_pos), 0.0))
        return ActionRisk(
            abstained=True,
            recent_loss_hp=recent,
            estimated_hp=recent,
        )

    if dpt_fn is None:
        import escalation
        dpt_fn = escalation.their_dpt

    hero_pos = (int(hero_pos[0]), int(hero_pos[1]))
    proj = (int(projected_pos[0]), int(projected_pos[1]))
    target = None if target_pos is None else (int(target_pos[0]), int(target_pos[1]))

    adj_melee = 0.0
    ranged_gaze = 0.0
    sources = []
    passive_risk = False
    followup_dpt = 0.0
    stalker_adj = False

    for entry in monsters:
        my, mx, mon = int(entry[0]), int(entry[1]), entry[2]
        # Never treat the hero's own glyph at hero_pos as an enemy when projecting a step.
        if (my, mx) == hero_pos:
            continue
        name = mon.mname if hasattr(mon, 'mname') else str(mon)
        dist = max(abs(my - proj[0]), abs(mx - proj[1]))
        m_dpt = float(dpt_fn(name, armor_class)) if dist <= 1 else 0.0
        g_dpt = 0.0
        if name in GAZE_FIRE_SPECIES and couldsee_clear_path(opaque_mask, proj, (my, mx)):
            g_dpt = PYROLISK_GAZE_DPT
        if dist <= 1 and (getattr(mon, 'mflags2', 0) & M2_STALK):
            stalker_adj = True
        if m_dpt > 0.0 or g_dpt > 0.0:
            adj_melee += m_dpt
            ranged_gaze += g_dpt
            sources.append((name, (my, mx), round(m_dpt, 3), round(g_dpt, 3)))
        if intent == 'melee' and target == (my, mx) and name in PASSIVE_PARALYSIS_SPECIES:
            passive_risk = True

    if passive_risk:
        # Other mobile hostiles within 2 tiles get free swings across rnd(10) paralysis turns.
        for entry in monsters:
            my, mx, mon = int(entry[0]), int(entry[1]), entry[2]
            if (my, mx) in (hero_pos, target):
                continue
            name = mon.mname if hasattr(mon, 'mname') else str(mon)
            if max(abs(my - proj[0]), abs(mx - proj[1])) <= 2 and name not in PASSIVE_PARALYSIS_SPECIES:
                followup_dpt += float(dpt_fn(name, armor_class))

    modeled = adj_melee + ranged_gaze
    recent = float((recent_loss_by_square or {}).get(proj, 0.0))
    escape_ok = (stair_escape_pos is not None and proj == tuple(stair_escape_pos) and not stalker_adj)
    return ActionRisk(
        abstained=False,
        modeled_hp=round(modeled, 3),
        adjacent_melee_hp=round(adj_melee, 3),
        ranged_gaze_hp=round(ranged_gaze, 3),
        recent_loss_hp=round(recent, 3),
        estimated_hp=round(max(modeled, recent), 3),
        passive_paralysis_risk=passive_risk,
        paralysis_followup_dpt=round(followup_dpt, 3),
        escape_stair_available=escape_ok,
        sources=tuple(sources),
    )
