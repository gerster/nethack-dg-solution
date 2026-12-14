"""Sokoban 4:1 Combat RL package (BC -> KL-Anchored Online PPO).

Zero-churn contract:
  - Strictly gated to Sokoban 4:1 combat + active 4:1 <-> 4:2 tactical retreats.
  - 0.00% Pre-Sokoban and 4:4..4:2 churn.
  - Pure-NumPy CPU inference (< 0.35 ms/decision); zero PyTorch dependency at eval time.
"""
from .actions import NUM_ACTIONS, ACTION_NAMES, compute_action_mask, execute_action
from .controller import (
    Soko41BCCollector,
    Soko41RLController,
    Soko41RewardTracker,
    extract_agent_meta,
    hydrate_agent_meta,
    should_rl_control,
)
from .entry_router import ROUTER_FEAT_DIM, Soko41EntryRouter, extract_router_features
from .features import GRID_CHANNELS, GRID_SIZE, VEC_DIM, SCHEMA_SHA256, extract_features
from .numpy_policy import LegacyV3NumpyPolicy, NumpySoko41Policy, load_soko41_policy_dict, load_soko41_policy_npz

__all__ = [
    'NUM_ACTIONS',
    'ACTION_NAMES',
    'GRID_CHANNELS',
    'GRID_SIZE',
    'VEC_DIM',
    'SCHEMA_SHA256',
    'ROUTER_FEAT_DIM',
    'compute_action_mask',
    'execute_action',
    'extract_features',
    'extract_router_features',
    'Soko41EntryRouter',
    'NumpySoko41Policy',
    'LegacyV3NumpyPolicy',
    'load_soko41_policy_dict',
    'load_soko41_policy_npz',
    'Soko41RLController',
    'Soko41RewardTracker',
    'Soko41BCCollector',
    'extract_agent_meta',
    'hydrate_agent_meta',
    'should_rl_control',
]
