"""Explicit unknown-item experiments, retaining existing native safety admission.

The canonical advisor deliberately refuses unidentified accessories/potions.
These options preserve enabled legacy capabilities rather than silently dropping
them during ownership migration. Every target is explicit; Decision1 owns the
choice to experiment. The existing trial skills retain their recovery protocol.
"""
import json
import os
import nle.nethack as nh
from . import jf_config
from .strategy import Strategy
from .calm_ownership import recovery_ready


def enabled(kind):
    if kind == 'ring':
        return jf_config.UNKNOWN_RING_WEAR and (jf_config.WEAR_GOOD_RINGS or os.environ.get('JF_RINGS') == '1')
    if kind == 'amulet':return jf_config.WEAR_UNKNOWN_AMULETS
    if kind == 'scroll':return jf_config.READ_SCROLLS or os.environ.get('JF_READ_SCROLLS') == '1'
    return jf_config.QUAFF_TEST


def skill(logic, kind, ref):
    method = {'ring':logic.wear_good_rings, 'amulet':logic.wear_unknown_amulet,
              'potion':logic.quaff_unknown_potions,'scroll':logic.read_unknown_scrolls}[kind]
    return method(_trial_ref=ref)


def options(logic):
    a = logic.agent
    if not recovery_ready(a):return []
    out = []
    kinds = {nh.RING_CLASS:'ring',nh.AMULET_CLASS:'amulet',nh.POTION_CLASS:'potion',nh.SCROLL_CLASS:'scroll'}
    from .known_item_actions import references
    from .haiku_items import HaikuItems
    refs = references(a)
    for ref,item in refs.items():
        kind = kinds.get(item.category)
        if kind is None or item.equipped or item.is_unambiguous() or not enabled(kind):continue
        if '.' in ref and (kind != 'scroll' or ref.count('.') != 1 or not HaikuItems._stash_bag_safe(refs[ref.split('.')[0]])):continue
        # A pending trial removal is mandatory work, never another item option.
        if logic.recover_ring_trial().check_condition() or logic.recover_amulet_trial().check_condition():continue
        if not skill(logic,kind,ref).check_condition():continue
        out.append(dict(kind=kind,ref=ref,text=item.text,count=int(item.count),
            possible_types=sorted(o.name for o in item.objs),
            public_buc_seen=bool(getattr(item,'buc_seen',False)),
            effect='Unknown-item experiment, NOT a guaranteed upgrade or identification. Existing enabled trial admission and native follow-ups apply. Compare supported identification, food/time cost, possible harmful effects and continue. Silence does not establish a beneficial type. An accessory trial may require later removal; removal is not guaranteed if access changes.'))
    return out


@Strategy.wrap
def execute(logic, spec):
    if spec not in options(logic):yield False
    yield True
    if spec not in options(logic):return
    a = logic.agent
    from .item.consultation import inventory_snapshot,record_bot_receipt
    before = inventory_snapshot(a)
    prior = getattr(a,'_haiku_item_transaction',False)
    a._haiku_item_transaction = True
    try:skill(logic,spec['kind'],spec['ref']).run()
    finally:
        a._haiku_item_transaction = prior
        record_bot_receipt(a,'shared explicit '+spec['kind']+' trial',before,a.message or '')


def candidates(logic):
    return [('trial_'+p['kind']+'_'+p['ref'],json.dumps(p,sort_keys=True),execute(logic,p)) for p in options(logic)]
