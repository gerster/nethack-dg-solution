"""Required arena shim; orchestration lives in the separate purpose entrypoint.

Both modes share this frozen source. DECISION1_PURPOSE_AGENT selects the new
driver; false retains the inherited legacy driver/methods for comparison.
"""
from decision1_bot import Bot


def make_agent():
    return Bot()
