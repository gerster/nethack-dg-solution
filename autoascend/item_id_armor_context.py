"""Public counterfactuals, not armor ranking or execution policy.

Source do_wear.c2109-2127; hack.h489-491; mhitu.c869-910.
"""
def known_physical_properties(obj):
    """Source facts for a publicly known object type, not equipment ranking.

    NetHack3.6.7 objclass.h82-84/trap.c1020-1040 check metallic helmets;
    pickup.c256-274/wield.c123-134 check gloves for bare-hand corpse contact.
    mhitu.c:1142-1177 also checks any worn helmet for AD_DRIN contact blocking.
    These physical effects are independent of enchantment and armor erosion.
    """
    from . import objects as O
    if isinstance(obj, O.Armor) and obj.sub == O.ARM_HELM:
        effects = []
        if O.IRON <= obj.metal <= O.MITHRIL:
            effects.append('hard-helmet protection against falling-rock traps')
        effects.append('helmet protection against brain-drain contact attacks')
        return effects
    if isinstance(obj, O.Armor) and obj.sub == O.ARM_GLOVES:
        return ['glove contact protection when handling petrifying corpses']
    return []

def enrich(agent,context):
    worn=[i for i in agent.inventory.items if i.is_armor()and i.equipped]
    def mc(items):
        return [max((min(getattr(o,'can',0)for o in i.objs)for i in items),default=0),
                max((max(getattr(o,'can',0)for o in i.objs)for i in items),default=0)]
    before=mc(worn)
    for row in context.get('public_armor_comparisons',[]):
        if not row['worn']:continue
        target=next((i for i in worn if agent.inventory.items.get_letter(i)==row['ref']),None)
        if target is None:continue
        row['removal_effect']={'ac_delta_if_removed':-row['ac_contribution'],
            'ac_delta_sign':'positive worsens AC; negative improves AC',
            'ac_estimate_assumes_plus_zero':row['ac_estimate_assumes_plus_zero'],
            'armor_only_mc_range_before':before,
            'armor_only_mc_range_after':mc([i for i in worn if i is not target]),
            'known_properties_lost':[v['property']for v in context.get('known_worn_gear_properties',[])if v['ref']==row['ref']],
            'limits':'Armor-only MC excludes ring/other effects. Listed properties are partial public knowledge. Removing armor can lose protection despite negative enchantment.'}
    return context


def transition(agent, item, incumbent=None, *, ref=None):
    """Arithmetic public consequences, never an admission rule or ranking.

    do_wear.c:2109-2127; hack.h:489-491; mhitu.c:869-889.
    Reuse Item.ac_for_object's capped public erosion; unknown enchantment is
    explicitly conditional, not an estimate of hidden native enchantment.
    """
    from . import objects as O
    from .item.consultation import public_buc
    worn = [i for i in agent.inventory.items if i.is_armor() and i.equipped]
    remaining = [i for i in worn if i is not incumbent and i is not item]
    def ac_range(i):
        return [min(i.ac_for_object(o) for o in i.objs),
                max(i.ac_for_object(o) for o in i.objs)] if i else [0, 0]
    def mc(items):
        return [max((min(o.can for o in i.objs) for i in items), default=0),
                max((max(o.can for o in i.objs) for i in items), default=0)]
    def properties(i):
        if i is None or not i.is_unambiguous():
            return []
        names = {O.ANTIMAGIC:'magic resistance', O.REFLECTING:'reflection',
                 O.FREE_ACTION:'free action', O.SLOW_DIGESTION:'slow digestion',
                 O.POISON_RES:'poison resistance', O.FIRE_RES:'fire resistance'}
        name = names.get(i.object.power)
        return ([name] if name else []) + known_physical_properties(i.object)
    new, old = ac_range(item), ac_range(incumbent)
    delta = [new[0]-old[1], new[1]-old[0]]
    buc = public_buc(agent, ref, item)
    return dict(schema='public_calm_armor_effect_v1',
                current_ac=int(agent.blstats.armor_class),
                ac_delta_if_equipped_range=delta,
                resulting_ac_if_equipped_range=[int(agent.blstats.armor_class)+v for v in delta],
                ac_delta_sign='negative improves protection; positive worsens AC',
                enchantment_assumed_zero_refs=([ref] if item.modifier is None else []) +
                    ([agent.inventory.items.get_letter(incumbent)]
                     if incumbent is not None and incumbent.modifier is None else []),
                empty_slot=incumbent is None,
                armor_only_mc_before=mc(worn), armor_only_mc_after=mc(remaining+[item]),
                candidate_known_properties=properties(item),
                incumbent_known_properties=properties(incumbent),
                listed_properties_partial=True,
                candidate_public_buc=buc, curse_lock_possible=buc not in ('uncursed','blessed'),
                candidate_wear_delay_range=[min(o.delay for o in item.objs),max(o.delay for o in item.objs)],
                incremental_carried_mass_from_wearing=0,
                container_extraction_mass_change=None if ref and '.' in ref else 0,
                limits='Conditional on current public types, +0 for unknown enchantment, and successful restoration of other layers. '
                       'Unknown BUC is not safe or known cursed. Wearing can lock in a curse; command admission is not a utility recommendation. '
                       'Wear delay excludes removal/restoration/UI and interruptions. Armor MC is a maximum, not additive, and is not magic resistance or reflection. '
                       'Listed properties are partial; compare the full loadout and intrinsic redundancy. No hidden identity, enchantment or curse is supplied.')
