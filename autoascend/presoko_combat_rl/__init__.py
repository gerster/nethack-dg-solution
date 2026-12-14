"""Part 1B: Encounter-Scoped Flat 1-Turn Pre-Sokoban Tactical Combat RL."""
from .actions import ACTION_NAMES, NUM_ACTIONS
from .features import (
    CONV_IN_CHANNELS,
    GRID_CHANNELS,
    GRID_CONT_CHANNELS,
    GRID_SIZE,
    MON_EMB_DIM,
    MON_ENC_DIM,
    MON_FUSED_DIM,
    MON_VOCAB_SIZE,
    SCHEMA_SHA256,
    VEC_DIM,
)

__all__ = [
    'ACTION_NAMES',
    'NUM_ACTIONS',
    'GRID_CHANNELS',
    'GRID_CONT_CHANNELS',
    'GRID_SIZE',
    'MON_VOCAB_SIZE',
    'MON_ENC_DIM',
    'MON_EMB_DIM',
    'MON_FUSED_DIM',
    'CONV_IN_CHANNELS',
    'VEC_DIM',
    'SCHEMA_SHA256',
]
