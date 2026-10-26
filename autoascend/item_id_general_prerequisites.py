"""Conjunctive public preparation facts, not future action authority.

NetHack3.6.7 apply.c2292-2329; do_wear.c1547-1578; do.c269-297.
"""
from copy import deepcopy
from . import jf_config


def enabled():
    value = jf_config.ITEM_ID_GENERAL_PREREQUISITES
    if type(value) is not bool:
        raise ValueError('Invalid general prerequisite context flag')
    return value


def enrich_environment(environment, items):
    if not enabled():return
    prep = environment.get('inventory_preparation', {})
    if 'public_hero_status' not in prep:return
    by_ref = {i['ref']: i for i in items}
    grease = environment.get('grease_preparation', {})
    targets = deepcopy(grease.get('targets', []))
    resources = []
    for item in items:
        if item.get('known_type') != 'can of grease':continue
        buc = item.get('public_buc')
        resources.append(dict(ref=item['ref'], public_buc=buc,
            known_empty=item.get('known_empty'), current_target_opportunities=targets,
            missing_prerequisites=['known_noncursed_buc'] if buc is None else
                ['uncurse_or_replace_resource'] if buc == 'cursed' else [],
            limits='Unknown charges remain unknown; an altar test neither fills nor uncurses the can. '
                   'Targets are public opportunities, not a recommendation or guarantee of future eligibility.'))
    replacements = []
    for comparison in prep.get('public_armor_comparisons', []):
        if comparison.get('worn'):continue
        replacement = by_ref.get(comparison.get('ref'))
        incumbent = by_ref.get(comparison.get('replaces_ref'))
        if replacement is None or incumbent is None:continue
        # A comparison reference alone is not proof that the incumbent is worn.
        incumbent_comparison = next((r for r in prep.get('public_armor_comparisons', [])
            if r.get('ref') == incumbent['ref'] and r.get('worn')), None)
        if incumbent_comparison is None:continue
        blockers = []
        if incumbent.get('public_buc') == 'cursed':
            blockers.append(dict(ref=incumbent['ref'], prerequisite='uncurse_current_worn_item_before_removal'))
        elif incumbent.get('public_buc') is None:
            blockers.append(dict(ref=incumbent['ref'], prerequisite='removability_unknown_until_public_observation'))
        if replacement.get('public_buc') not in ('uncursed', 'blessed'):
            blockers.append(dict(ref=replacement['ref'], prerequisite='known_noncursed_replacement'))
        replacements.append(dict(replacement_ref=replacement['ref'], incumbent_ref=incumbent['ref'],
            ac_delta_if_worn=comparison.get('ac_delta_if_worn'),
            ac_estimate_assumes_plus_zero=comparison.get('ac_estimate_assumes_plus_zero'),
            replacement_enchantment=comparison.get('enchantment'),
            public_prerequisites=blockers,
            limits='All prerequisites must hold together. BUC-testing the replacement does not uncurse '
                   'the worn item. Unknown enchantment estimates are not observed upgrades. '
                   'Other slot, layering, property and live executor guards still apply.'))
    environment.setdefault('inventory_planning', {})['general_preparation_prerequisites'] = dict(
        grease_resources=resources, armor_replacements=replacements,
        limits='Public facts only. No uncurse, identify, travel or future action is promised. '
               'Choose only a current offered action, then replan from its actual public outcome.')


def enrich_actions(packet):
    if not enabled() or packet.get('scope') != 'inventory_preparation_v1':return
    context = packet['environment'].get('inventory_planning', {}).get('general_preparation_prerequisites', {})
    resources = {r['ref']: r for r in context.get('grease_resources', [])}
    for key, action in packet['legal_actions'].items():
        resource = resources.get(action.get('letter'))
        if action.get('action') != 'altar_test' or resource is None:continue
        packet.setdefault('decision_context', {}).setdefault('actions', {}).setdefault(key, {}).update(
            conditional_preparation=dict(information_action='altar_test', item_ref=resource['ref'],
                observes='public_buc', later_use='grease',
                current_target_opportunities=deepcopy(resource['current_target_opportunities']),
                known_empty=resource['known_empty'],
                remaining_conditions='Observed noncursed can, usable charges and a fresh offered target-specific grease action.',
                limits='No useful target or known-empty can can make this information low value. '
                       'Weigh time and scarce charges; no automatic test, refill, uncurse or queued use.'))
