# (ours) adopted configuration as defaults (see adopted_defaults.py); must run before jf_config is imported
from . import adopted_defaults as _adopted_defaults
_adopted_defaults.apply()
