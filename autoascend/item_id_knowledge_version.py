"""Same-bot knowledge/context ablation; never changes execution or plan protocols.

baseline_850 reproduces the pre-improvement knowledge additions at850d4d8,
while both arms retain current typed reply/lifecycle and native legality guards.
Mechanics remain source documented: potion.c1079-1108,read.c1514-1529,
apply.c1910-2085,dig.c612/645. This selector adds no mechanics or policy.
"""
from . import jf_config

def improved():
    version = jf_config.ITEM_ID_KNOWLEDGE_VERSION
    if version not in ('improved_v1', 'baseline_850'):
        raise ValueError('Unknown item advisor knowledge version')
    return version == 'improved_v1'
