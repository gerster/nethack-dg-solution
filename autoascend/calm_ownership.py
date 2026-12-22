"""Admission ownership for migrated discretionary policies, including nested hooks.

The entries name actual replacement providers. A declaration is not proof of
native qualification. Safety, emergency recovery and puzzle policies are outside
this registry. Config-off and urgent survival behavior stays intact. Discretionary armor
remains owned even when the calm selector is temporarily unavailable.
"""
from functools import wraps
from . import jf_config

REPLACEMENTS = {
    'buy_food': 'calm_food_acquisition explicit purchase/inspection/tool-stash stages; owned debt/stash recovery separate',
    'collect_calm_underfoot_food': 'calm_food_acquisition exact one-unit owned floor food',
    'eat_corpses_from_ground': 'calm_food exact public corpse targets; urgent/owned rescue stays native',
    'eat_from_inventory': 'calm_food exact carried meals; urgent rescue stays native',
    'eat_staple_from_ground': 'calm_food exact underfoot staples; urgent rescue stays native',
    'wear_best_stuff': 'calm_equipment exact eligible armor targets; durable restoration remains mandatory',
    'wear_good_rings': 'ItemIDAdvisor known accessories plus calm_trials exact unknown-item choices; mandatory recovery separate',
    'wear_unknown_amulet': 'ItemIDAdvisor: concrete accessory put_on/remove choices; harmful trial recovery remains mandatory',
    'quaff_unknown_potions': 'ItemIDAdvisor known quaff choices plus calm_trials exact unknown-item choices',
    'regen_ring_manage': 'known_item_actions: concrete regeneration put_on/remove',
    'read_unknown_scrolls': 'ItemIDAdvisor known reads/targets plus calm_trials exact unknown-scroll choices',
    'inspect_shop_prices': 'ItemIDAdvisor: quote_shop_item bound public stock',
    'buy_identify': 'ItemIDAdvisor: buy_identify_target bound public stock/target',
}


def recovery_ready(agent):
    from .command_protocol import at_command_boundary
    return (not agent.in_atom_operation and not getattr(agent, '_haiku_item_transaction', False)
            and agent.inventory.items._inventory_valid and agent.last_observation is not None
            and not any(agent.last_observation['misc']) and at_command_boundary(agent))


def legacy_allowed(agent, name):
    if name not in REPLACEMENTS:
        raise ValueError('Unregistered calm policy owner')
    return True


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
