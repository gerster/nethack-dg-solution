"""Pre-Sokoban Macro RL package (Part 1: Start -> Sokoban 4:4 upstair).

Replaces contradictory Pre-Sokoban macro flags (grind floor/exit, Mines gear-up,
hunger prayer timing, peaceful dwarf hunting, and Excalibur fountain dipping) with
one unified multi-head Actor-Critic MLP trained via BC-anchored online PPO on live
--stop-at-44 episodes using calibrated V_handoff(s_4:4) terminal rewards.

Zero-peeking contract: reads ONLY public observations, inventory, and message-tracked
history. Zero divergence inside Sokoban (dnum == Level.SOKOBAN). Pure-NumPy at runtime.
"""
from .features import PRESOKO_FEAT_DIM, PRESOKO_FEAT_NAMES, extract_presoko_features
from .policy import (
    HEAD_DWARF,
    HEAD_EXCAL,
    HEAD_GOAL,
    HEAD_PRAY,
    HEAD_SIZES,
    PreSokoMacroNumpyPolicy,
    PreSokoTrajectoryRecorder,
)
from .controller import PreSokoMacroRLController, get_presoko_rl_controller

__all__ = [
    'PRESOKO_FEAT_DIM',
    'PRESOKO_FEAT_NAMES',
    'extract_presoko_features',
    'HEAD_GOAL',
    'HEAD_PRAY',
    'HEAD_DWARF',
    'HEAD_EXCAL',
    'HEAD_SIZES',
    'PreSokoMacroNumpyPolicy',
    'PreSokoTrajectoryRecorder',
    'PreSokoMacroRLController',
    'get_presoko_rl_controller',
]
