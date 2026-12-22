"""Default operational environment switches for arena submissions.

All adopted boolean feature flags and numeric config defaults are now baked directly
into the codebase and `jf_config.py`; only live numeric/harness env switches remain here.
An explicit environment value always wins; JF_DEFAULTS=0 turns this off.
"""
import os

ADOPTED_ENV = {
    'JF_FAST_TRAIN': '1',
    'JF_SOKO_DIGBREAK_NUT': '300',
    'JF_SOKO_MIN_XL': '8',
    'JF_SOKO_SEARCH_TURNS': '10000',
    'JF_SOKO_STALL_RETRY': '2',
}
ADOPTED_CFG = '{}'


def apply():
    if os.environ.get("JF_DEFAULTS") == "0":
        return
    for k, v in ADOPTED_ENV.items():
        os.environ.setdefault(k, v)
    os.environ.setdefault("JF_CFG", ADOPTED_CFG)
