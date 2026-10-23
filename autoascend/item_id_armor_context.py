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
