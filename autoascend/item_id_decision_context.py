"""Present fresh supplied public knowledge next to each bounded advisor action.

No ranking, hidden state, new observations or additional action authority.
Type discovery is global, individual knowledge is per object: invent.c2266-2274.
"""
def enrich(packet, public_normal_race=None):
    native = packet.get('environment', {}).get('native_inventory') or {}
    current = {i['ref']: i for i in native.get('items', [])}
    for item in packet['items']:
        observed = current.get(item['ref'])
        if not observed:
            continue
        missing = set(item['missing'])
        if observed.get('identity') is not None:
            item['known_type'] = observed['identity']
            item['possible_types'] = []
            missing.discard('type')
        if observed.get('buc') is not None:
            item['public_buc'] = observed['buc']
            missing.discard('buc')
        if observed.get('enchantment') is not None:
            missing.discard('enchantment')
        if observed.get('charges') is not None:
            item['counts'] = [observed.get('recharges'), observed['charges']]
            item['known_empty'] = observed['charges'] == 0
            missing.discard('charges')
        item['missing'] = sorted(missing)
        item['text'] = observed.get('display', item['text'])
    items = {i['ref']: i for i in packet['items']}
    view = {}
    for key, action in packet['legal_actions'].items():
        row = {'choice_key': key, 'action': action['action']}
        ref = action.get('identify_target', action.get('letter'))
        if ref in items:
            row['inventory_ref'] = ref
            row['target'] = dict(items[ref])
        if action.get('identify_target') in items:
            row['identification_subject'] = dict(items[action['identify_target']])
            row['identify_target_role'] = 'Carried item whose identity/BUC/charges are to be learned; not the scroll to read.'
            if action['action'] == 'read':
                row['identify_scroll_to_read'] = dict(items[action['letter']])
            elif action['action'] in ('quote_identify_target', 'buy_identify_target'):
                row['identify_resource_role'] = ('A separately verified owned identify scroll, or the quoted shop scroll only after it is established as identify, paid for and acquired. No read letter is promised yet.')
                row['subject_appearance_match_to_shop_object'] = 'Not established by this action; do not infer a match from identify_target.'
        if action['action']=='read' and items.get(action.get('letter'),{}).get('known_type')=='enchant weapon':
            # read.c:1393-1400; wield.c:828-833. Bind the effect to the
            # actual public main hand, never a carried/alternate weapon.
            weapon_refs=[r for r,i in current.items() if r in items and 'weapon' in i.get('slots',[])]
            if not current:
                weapon_refs=[r for r,i in items.items() if '(weapon in hand)' in i.get('text','')]
            if len(weapon_refs)==1:
                weapon=items[weapon_refs[0]]
                effect={'wielded_target':dict(weapon)}
                scroll_buc=items[action['letter']].get('public_buc')
                if scroll_buc in ('uncursed','blessed'):
                    target_buc=weapon.get('public_buc')
                    effect['positive_enchantment_clears_known_target_curse']=(
                        None if target_buc is None else target_buc=='cursed')
                    effect['limits']='Conditional on unconfused positive enchantment; not a BUC-identification receipt or an automatic weapon switch.'
                row['weapon_enchantment_effect']=effect
        if action['action']=='write':
            base = 14 if action['recipe']=='identify' else 16
            row['blank_paper']=dict(items[action['paper']])
            row['recipe']=action['recipe']
            row['ink_cost_range']=[base//2,base-1]
            row['ink_uncertainty']='Unknown is not empty. Newly generated markers start 30-99, but finding one alone does not prove unused stock. Too little ink can fail and may consume one blank scroll; exact count is not inferred.'
        if action['action']=='dip' and action.get('water')in items:
            row['holy_water_reagent']=dict(items[action['water']])
            row['expected_target_buc']='uncursed'if items.get(ref,{}).get('public_buc')=='cursed'else'blessed'
            row['reagent_cost']='one potion of holy water if successful; stack target may be affected'
            target=items.get(ref,{})
            if (target.get('known_type')=='water' and target.get('public_buc')in ('uncursed','cursed')
                    and items[action['water']].get('known_type')=='water'
                    and items[action['water']].get('public_buc')=='blessed'):
                quantity=current.get(ref,{}).get('quantity')
                if type(quantity)is not int or quantity<1:quantity=None
                row['water_preparation_effect']={
                    'public_target_quantity':quantity,
                    'blessed_reagent_units_consumed_if_successful':1,
                    'net_blessed_water_change_if_successful':(
                        -1 if target['public_buc']=='cursed'else
                        None if quantity is None else quantity-1)}
        if action['action']=='take_off':
            matches=[i for i in packet['environment'].get('inventory_preparation',{}).get('public_armor_comparisons',[])if i['ref']==ref and i.get('worn')]
            if len(matches)==1 and 'removal_effect'in matches[0]:row['armor_removal_effect']=dict(matches[0]['removal_effect'])
        if action['action']=='buy_armor':
            matches=[i for i in packet['environment'].get('armor_acquisition',{}).get('offers',[])
                     if i['ground_ref']==action['ground_ref']]
            if len(matches)==1:
                row['purchase_target']=dict(matches[0])
                row['equipment_completion']='Not completed by buying; verify ownership, then reassess wearing.'
        if action['action']=='pickup_ground':
            matches=[i for i in (packet['environment'].get('ground_acquisition')or{}).get('items',[])if i['ground_ref']==action['ground_ref']]
            if len(matches)==1:row['ground_target']=dict(matches[0])
        if action['action'] in ('quote_shop_item', 'quote_identify_target'):
            matches = [o for o in packet['environment'].get('nearby_shop_objects', [])
                       if o['position_yx'] == [action['y'], action['x']]
                       and o['glyph'] == action['glyph']]
            if len(matches) == 1:
                candidates = matches[0]['possible_types']
                row['quoted_object_possible_types'] = list(candidates)
                row['identify_in_quoted_object_candidates'] = 'identify' in candidates
                same = matches[0].get('same_public_appearance_inventory_refs')
                if same is not None:
                    row['same_public_appearance_inventory_refs'] = list(same)
                    if action.get('identify_target') in items:
                        row['subject_appearance_match_to_shop_object'] = ('Same observed appearance; subject still is not the read resource.' if action['identify_target'] in same else 'Different observed appearance.')
        view[key] = row
    packet['decision_context'] = {'source': 'supplied_player_public_fields_only',
                                  'actions': view}
    tins=[i for i in items.values()if i.get('class')=='food'and i.get('known_type')=='tin']
    openers=[i for i in items.values()if i.get('class')=='tool'and i.get('known_type')=='tin opener']
    if tins and openers:
        # Existing inventory.py:1088-1125 food route is separate from this
        # advisor's restricted meal menu. Describe its actual public inputs.
        packet['decision_context']['food_preparation']={
            'carried_tins':[dict(i)for i in tins],
            'opener_public_buc':{i['ref']:i.get('public_buc')for i in openers},
            'already_publicly_noncursed_opener_refs':[i['ref']for i in openers if i.get('public_buc')in ('uncursed','blessed')],
            'supported_bot_route_if_noncursed':'ordinary tin feeding can temporarily wield a publicly noncursed opener and restore the combat weapon',
            'ordinary_feeding_content_and_weapon_switch_guards_still_apply':True,
            'unknown_buc_is_not_permission_to_wield':True,
            'adds_tin_eat_action':False,
            'automatic_meal_or_future_consultation_guaranteed':False}
    from .item_id_energy_context import enrich_energy
    from .item_id_knowledge_version import improved
    if improved():
        enrich_energy(packet)
    from .item_id_healing_context import add_healing_effects
    add_healing_effects(packet)
    from .item_id_remove_curse_context import add_remove_curse_effects
    add_remove_curse_effects(packet)
    from .item_id_speed_context import enrich_speed
    enrich_speed(packet)
    from .item_id_food_context import enrich_food
    enrich_food(packet, public_normal_race)
    from .item_id_mechanics import enrich as enrich_mechanics
    if improved():
        enrich_mechanics(packet)
    from .item_id_prerequisites import enrich_actions
    enrich_actions(packet)
    from .item_id_general_prerequisites import enrich_actions as enrich_general_actions
    enrich_general_actions(packet)
    from .item_id_conditional_context import enrich as enrich_conditional_actions
    enrich_conditional_actions(packet)
    from .item_id_equipment_transitions import enrich as enrich_equipment_transitions
    enrich_equipment_transitions(packet)
    from .item_id_weapon_state import enrich as enrich_weapon_state
    enrich_weapon_state(packet)
    return packet
