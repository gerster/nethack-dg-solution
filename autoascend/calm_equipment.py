"""Decision1 selects exact armor targets under existing ordinary admission.

No new armor risk threshold or property assumptions. Comparing each candidate
with the worn set exposes all admitted alternatives instead of the legacy
single ranked winner. Removing gear creates a durable restoration obligation.
"""
import json
from .strategy import Strategy
from .calm_ownership import recovery_ready
from .known_item_actions import references
from .item.references import ItemReference
from . import jf_config


def options(logic):
    a = logic.agent
    if not recovery_ready(a) or a.character.prop.polymorph or a.get_visible_monsters():return []
    from .haiku_items import HaikuItems
    refs = references(a)
    out = []
    for ref,item in refs.items():
        if not item.is_armor() or item.equipped:continue
        if '.' in ref and (ref.count('.')!=1 or not HaikuItems._stash_bag_safe(refs[ref.split('.')[0]])):continue
        if not a.inventory.wear_best_stuff(_target_ref=ref).check_condition():continue
        incumbent = next((i for i in a.inventory.items if i.is_armor() and i.equipped and
                          i.objs[0].sub==item.objs[0].sub),None)
        out.append(dict(ref=ref,text=item.text,count=int(item.count),
            incumbent=None if incumbent is None else incumbent.text,
            candidate_modifier=None if item.modifier is None else int(item.modifier),
            public_buc_seen=bool(getattr(item,'buc_seen',False)),
            possible_types=sorted(o.name for o in item.objs),
            effect='Equip this exact armor target using the existing ordinary transition admission. '
                   'Compare whole-loadout AC, properties, MC and uncertainty with other offered choices. '
                   'Unknown BUC/enchantment is not safety or guaranteed benefit. Layer changes cost turns. '
                   'Temporarily removed gear remains a mandatory recovery obligation; another worn item can supersede it.'))
        if jf_config.DECISION1_CALM_ARMOR_VALUE:
            from .item_id_armor_context import transition
            out[-1]['public_effect'] = transition(a, item, incumbent, ref=ref)
    return out


@Strategy.wrap
def execute(logic,spec):
    if spec not in options(logic):yield False
    yield True
    if spec not in options(logic):return
    a=logic.agent
    from .item.consultation import inventory_snapshot,record_bot_receipt
    before=inventory_snapshot(a)
    target=ItemReference.capture(spec['ref'],references(a)[spec['ref']])
    prior=getattr(a,'_haiku_item_transaction',False);a._haiku_item_transaction=True
    try:a.inventory.wear_best_stuff(_target_ref=spec['ref']).run()
    finally:
        a._haiku_item_transaction=prior
        record_bot_receipt(a,'shared explicit armor target',before,a.message or '')
        observed=[dict(ref=ref,text=i.text) for ref,i in references(a).items()
                  if i.equipped and target.matches_after_wear(i)]
        from .item.inventory import haiku_key
        for ref,i in references(a).items():
            if i.equipped and target.matches_after_wear(i):
                a.__dict__.setdefault('_haiku_worn',set()).add(haiku_key(i))
        a.log('CALM_EQUIPMENT receipt '+json.dumps(dict(choice=spec,observed_worn_matches=observed,
              limits='Public binding/worn receipt, not guaranteed net loadout benefit.'),sort_keys=True))


def candidates(logic):
    return [('armor_target_'+p['ref'].replace('.','_'),json.dumps(p,sort_keys=True),execute(logic,p)) for p in options(logic)]
