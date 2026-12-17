"""Source-bound public item inference, never native identification or an action plan.

Port BotHack sokoban.clj:271-275/417-429 first-walk, class and unique-appearance
guards. NetHack3.6.7 dat/sokoban.des:86-87/150-151 supplies local coordinates.
No BUC/charge inference, pickup, reading or Sokoban tactics delegation.
"""
import json
from nle import nethack as nh
from . import jf_config, utils
from .glyph import G
from .soko_maps import exact_wall_layout


EARTH_CELLS = {'soko4-1': ((11, 2), (11, 3)),
               'soko4-2': ((9, 1), (9, 2))}


def certificate(layout, offset, position, rows):
    """One matching public scroll appearance; contradictory evidence refuses."""
    cells = EARTH_CELLS.get(layout, ())
    if tuple(position) not in {(offset[0]+y, offset[1]+x) for y, x in cells}:
        return None
    scrolls = [r for r in rows if r['category'] == nh.SCROLL_CLASS]
    if not scrolls or any(len(r['glyphs']) != 1 or 'earth' not in r['names'] for r in scrolls):
        return None
    glyphs = {r['glyphs'][0] for r in scrolls}
    if len(glyphs) != 1:
        return None
    return dict(schema='fixed_item_public_inference_v1', layout=layout,
                position=list(map(int, position)), glyph=int(next(iter(glyphs))),
                inferred_type='earth', native_identity_changed=False,
                source='NetHack3.6.7 dat/sokoban.des; BotHack first-walk item rule')


def observe_first_visit(agent, level, *, first_visit=False):
    """Called only at the first physical visit, after inventory/terrain update.

    Agent consumes the first-visit bit before this call, even if LOOK fails.
    Explicit LOOK owns a fresh floor observation; a cached pile is insufficient.
    """
    from .command_protocol import at_command_boundary
    if (not (jf_config.SOKO_FIXED_ITEM_INFERENCE or jf_config.SOKO_FIXED_EARTH_ID_V1) or first_visit is not True
            or level.key() != (4, 4) or agent.in_atom_operation
            or (not jf_config.SOKO_FIXED_EARTH_ID_V1 and not getattr(agent.env, 'native_interface_enabled', False))
            or agent.character.prop.blind or agent.character.prop.hallu
            or not at_command_boundary(agent)):
        return None
    condition = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION])
    if condition & (nh.BL_MASK_BLIND | nh.BL_MASK_HALLU | nh.BL_MASK_CONF | nh.BL_MASK_STUN):
        return None
    walls = utils.isin(level.objects, G.WALL)
    layout = exact_wall_layout(walls, 4)
    if layout not in EARTH_CELLS:
        return None
    ys, xs = walls.nonzero()
    offset = int(ys.min()), int(xs.min())
    position = int(agent.blstats.y), int(agent.blstats.x)
    if position not in {(offset[0]+y, offset[1]+x) for y, x in EARTH_CELLS[layout]}:
        return None
    binding = level.key(), position, int(agent.blstats.time)
    agent.inventory.get_items_below_me()  # Explicit native LOOK, no assumption from prior message.
    if ((agent.current_level().key(), (int(agent.blstats.y), int(agent.blstats.x)),
         int(agent.blstats.time)) != binding or not at_command_boundary(agent)):
        return None
    clipped = getattr(agent.inventory, '_clipped_floor_items', {})
    if any(key[:4] == (*level.key(), *position) for key in clipped):
        return None
    items = agent.inventory.items_below_me
    if items is None:
        return None
    rows = [dict(category=i.category, glyphs=i.glyphs,
                 names=[o.name for o in i.objs]) for i in items]
    evidence = certificate(layout, offset, position, rows)
    if evidence is None:
        return None
    item = next(i for i in items if i.category == nh.SCROLL_CLASS)
    from .item_id import learn_names
    learned = learn_names(agent, item, ['earth'], 'source-bound first-visit earth scroll')
    if learned != ['earth']:
        return None
    # learn_names refreshes carried items. Refresh this observed floor pile too.
    for floor_item in items:
        if floor_item.glyphs == [evidence['glyph']]:
            floor_item.objs = [o for o in floor_item.objs if o.name == 'earth']
    evidence.update(observation_step=int(agent.step_count), first_visit=True,
                    observed_text=item.text)
    agent.__dict__.setdefault('_fixed_item_inferences', []).append(evidence)
    agent.log('SOKO_FIXED_ITEM ' + json.dumps(evidence, sort_keys=True))
    return evidence
