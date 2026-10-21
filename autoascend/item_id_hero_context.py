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
)


def context(agent):
    observation = getattr(agent, '_observation', None)
    if observation is None:
        return {}
    stats = observation['blstats']
    return {name: int(stats[getattr(nh, 'NLE_BL_' + key)]) for name, key in _FIELDS}


def decision_signature(agent):
    # XP progress alone does not create a new inventory consultation opportunity;
    # actual level/attribute/equipment-resource changes can. Full packet stays bound.
    return {k: v for k, v in context(agent).items() if k != 'experience_points'}
