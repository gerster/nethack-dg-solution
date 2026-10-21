"""Shared bounded item-consultation timing; no per-game call cap.

The handoff includes private Keychain's 10-second subprocess bound plus
local serialization allowance. Keep the driver guard aligned with the actor.
"""
DEEPSEEK_REQUEST_TIMEOUT = 180.0
DEEPSEEK_SETUP_ALLOWANCE = 15.0
DEEPSEEK_HANDOFF_TIMEOUT = DEEPSEEK_REQUEST_TIMEOUT + DEEPSEEK_SETUP_ALLOWANCE
DEEPSEEK_MAX_COMPLETION_TOKENS = 32768
