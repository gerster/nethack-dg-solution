"""Separate purpose-agent entrypoint with an explicit legacy comparison mode.

The arena requires bot.py/make_agent; that thin shim forwards here. Both modes
share one commit, differing only in DECISION1_PURPOSE_AGENT configuration.
"""
import os
from pathlib import Path
from legacy_bot import Bot as LegacyBot
from autoascend import jf_config


class Bot(LegacyBot):
    def __init__(self):
        super().__init__()
        if jf_config.DECISION1_PURPOSE_AGENT:
            if os.environ.get('JF_STOP_AFTER_SOKO') != '1':
                raise ValueError('Bounded purpose-agent trial requires recorded JF_STOP_AFTER_SOKO=1')
            from decision1_agent.runtime import PurposeDriver
            self._driver.close()
            self._driver = PurposeDriver(hang_timeout=float(os.environ.get('JF_HANG_TIMEOUT', 20)))
            from runtime_config_receipt import verify_runtime_config
            verify_runtime_config(Path(__file__).parent)
