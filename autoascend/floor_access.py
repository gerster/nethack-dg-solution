"""Publicly observable floor-access failures in ordinary dungeon play."""
from nle import nethack as nh

from . import utils
from .glyph import G


def floor_access_blocker(agent, *, engraving_wand=False):
    # engrave.c:146-164. The engine handles finer exceptions such as standing
    # over a pit or riding skill. Here only reject known ordinary blockers.
    if utils.any_in(agent.glyphs, G.SWALLOW):
        return 'cannot reach the floor while swallowed'
    # dungeon.def:134-142 and dungeon.c:962-968 put Air and Water at -2/-4.
    if (not engraving_wand and agent.blstats.prop_mask & nh.BL_MASK_LEV
            and agent.blstats.depth not in (-2, -4)):
        return 'cannot reach the floor while levitating'
    return None
