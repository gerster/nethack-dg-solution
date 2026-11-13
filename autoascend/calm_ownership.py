"""Admission ownership for migrated discretionary policies, including nested hooks.

The entries name actual replacement providers. A declaration is not proof of
native qualification. Safety, emergency recovery and puzzle policies are outside
this registry. Config-off and unsafe/emergency legacy behavior stays intact.
"""
from functools import wraps
from . import jf_config

REPLACEMENTS = {
    'regen_ring_manage': 'known_item_actions: concrete regeneration put_on/remove',
    'read_unknown_scrolls': 'ItemIDAdvisor: concrete read/identify target actions',
    'inspect_shop_prices': 'ItemIDAdvisor: quote_shop_item bound public stock',
    'buy_identify': 'ItemIDAdvisor: buy_identify_target bound public stock/target',
}


def legacy_allowed(agent, name):
    if name not in REPLACEMENTS:
        raise ValueError('Unregistered calm policy owner')
    if not jf_config.DECISION1_CALM_POLICY:
        return True
    # This also retains the failed shared provider's ownership. A continuation
    # into exploration cannot silently choose a different discretionary policy.
    return not agent.global_logic._calm_policy_manages()


def migrated(name):
    if name not in REPLACEMENTS:
        raise ValueError('Unregistered calm policy owner')
    def decorate(method):
        @wraps(method)
        def guarded(self, *args, **kwargs):
            if not legacy_allowed(self.agent, name):
                yield False
                return
            yield from method(self, *args, **kwargs)
        return guarded
    return decorate
