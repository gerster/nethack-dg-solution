"""Player-visible NLE status only; include/nletypes.h:21-47.

These are displayed current values, never diagnostic engine memory or base stats.
"""
from nle import nethack as nh

_FIELDS = (
    ('strength_3_to_25', 'STR25'), ('strength_3_to_125', 'STR125'),
    ('dexterity', 'DEX'), ('constitution', 'CON'), ('intelligence', 'INT'),
    ('wisdom', 'WIS'), ('charisma', 'CHA'), ('experience_level', 'XP'),
    ('experience_points', 'EXP'), ('energy', 'ENE'), ('max_energy', 'ENEMAX'),
    ('armor_class', 'AC'), ('burden_category', 'CAP'), ('alignment', 'ALIGN'),
    ('hitpoints', 'HP'), ('max_hitpoints', 'HPMAX'),
)


def context(agent):
    observation = getattr(agent, '_observation', None)
    if observation is None:
        return {}
    stats = observation['blstats']
    return {name: int(stats[getattr(nh, 'NLE_BL_' + key)]) for name, key in _FIELDS}


def decision_signature(agent, *, health_relevant=False):
    # XP progress alone does not create a new inventory consultation opportunity;
    # actual level/attribute/equipment-resource changes can. Retain displayed
    # HP/HPMAX (NLE include/nletypes.h:30-31) when an offered action has a
    # sourced HP-dependent effect. Full packet always supplies current health.
    excluded = {'experience_points'}
    if not health_relevant:
        excluded.update(('hitpoints', 'max_hitpoints'))
    return {k: v for k, v in context(agent).items() if k not in excluded}


_ATTRIBUTE_FIELDS = _FIELDS[:7]
_ATTRIBUTE_IDX = tuple((name, getattr(nh, 'NLE_BL_' + key)) for name, key in _ATTRIBUTE_FIELDS)
_ALL_FIELD_IDX = tuple((name, getattr(nh, 'NLE_BL_' + key)) for name, key in _FIELDS)
_HISTORY_LIMIT = 12


def observe(agent, observation):
    """Remember displayed changes only, including prompt/More observations.

    NLE include/nletypes.h:21-47 supplies displayed attributes. This is an
    observation ledger, not an inference of ABASE/AMAX (potion.c:596-636).
    """
    from .item_id_tool_context import observe as observe_tools
    observe_tools(agent, observation)
    observe_experience_level(agent, observation)
    stats = observation['blstats']
    cur_tup = (
        int(stats[nh.NLE_BL_STR25]), int(stats[nh.NLE_BL_STR125]),
        int(stats[nh.NLE_BL_DEX]), int(stats[nh.NLE_BL_CON]),
        int(stats[nh.NLE_BL_INT]), int(stats[nh.NLE_BL_WIS]),
        int(stats[nh.NLE_BL_CHA]),
    )
    prev_tup = getattr(agent, '_item_attribute_prev_tup', None)
    if prev_tup == cur_tup and getattr(agent, '_item_attr_highs_tup', None) == cur_tup:
        return
    current = {
        'strength_3_to_25': cur_tup[0], 'strength_3_to_125': cur_tup[1],
        'dexterity': cur_tup[2], 'constitution': cur_tup[3],
        'intelligence': cur_tup[4], 'wisdom': cur_tup[5], 'charisma': cur_tup[6],
    }
    # Level-zero forms also display HD:0. Use the public label as well as the
    # numeric field; never import their attributes as normal-form highs.
    from .character_form import public_polymorph
    if public_polymorph(observation) is not True:
        highs = agent.__dict__.setdefault('_item_normal_attribute_highs', {})
        for key, value in current.items():
            prev_h = highs.get(key)
            if prev_h is None or value > prev_h:
                highs[key] = value
        agent._item_attr_highs_tup = cur_tup
    previous = getattr(agent, '_item_attribute_previous', None)
    agent._item_attribute_previous = current
    agent._item_attribute_prev_tup = cur_tup
    if previous is None or previous == current:
        return
    message = bytes(observation['message']).split(b'\0', 1)[0].decode('latin1')
    changes = {key: {'before': previous[key], 'after': value}
               for key, value in current.items() if previous[key] != value}
    row = {'turn': int(stats[nh.NLE_BL_TIME]),
           'dungeon_number': int(stats[nh.NLE_BL_DNUM]),
           'dungeon_level': int(stats[nh.NLE_BL_DLEVEL]),
           'hunger_state': int(stats[nh.NLE_BL_HUNGER]),
           'changes': changes, 'observed_message': message}
    agent._item_attribute_changes = (
        getattr(agent, '_item_attribute_changes', []) + [row])[-_HISTORY_LIMIT:]


def attribute_history(agent):
    from copy import deepcopy
    return {'observed_changes': deepcopy(getattr(agent, '_item_attribute_changes', [])),
            'limits': 'Last 12 displayed attribute changes, with contemporaneous public messages; not a complete history or causal diagnosis. No hidden base/max attributes or guaranteed recoverable deficit. Equipment, form, temporary hunger penalties, exercise and drain can change displayed stats. A poison message alongside a decrease is evidence to assess, not proof every decrease is restorable. Later recovery can remove an earlier deficit; compare the full retained sequence and current state.'}


def observe_experience_level(agent, observation):
    """Record displayed XL changes only (nletypes.h XP; potion.c:629-635).

    Highest observed XL is public history, never the engine's u.ulevelmax.
    Keep this separate from attribute history so leveling cannot evict poison
    evidence. Repeated same-XL observations do not create history entries.
    """
    stats = observation['blstats']
    current = int(stats[nh.NLE_BL_XP])
    previous = getattr(agent, '_item_previous_experience_level', None)
    agent._item_previous_experience_level = current
    agent._item_highest_observed_experience_level = max(
        current, getattr(agent, '_item_highest_observed_experience_level', current))
    if previous is None or previous == current:
        return
    row = dict(before=previous, after=current, turn=int(stats[nh.NLE_BL_TIME]),
               message=bytes(observation['message']).split(b'\0', 1)[0].decode('latin1'))
    agent._item_experience_level_changes = (
        getattr(agent, '_item_experience_level_changes', []) + [row])[-6:]


def experience_level_history(agent):
    """Expose a still-observed level deficit; no inferred hidden recovery cap."""
    from copy import deepcopy
    current = getattr(agent, '_item_previous_experience_level', None)
    highest = getattr(agent, '_item_highest_observed_experience_level', None)
    if current is None or highest is None or current >= highest:
        return {}
    return dict(current_observed_level=current, highest_observed_level=highest,
                observed_changes=deepcopy(getattr(agent, '_item_experience_level_changes', [])))
