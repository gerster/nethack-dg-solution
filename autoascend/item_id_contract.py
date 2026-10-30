"""Shared identification-only request contract; no transport or credentials."""
import json
from .deepseek_advisor import DeepSeekError

def validate_messages(messages, system):
    if len(messages)!=2 or messages[0]!={'role':'system','content':system}or messages[1]['role']!='user':raise DeepSeekError('config')
    p=json.loads(messages[1]['content'])
    from . import jf_config
    preparation=p.get('scope')=='inventory_preparation_v1' and jf_config.ITEM_ID_PREPARATION is True
    if (p.get('scope')!='item_identification_only_v1' and not preparation)or not p.get('snapshot_id'):raise DeepSeekError('config')
    items={item['ref']:item for item in p['items']}
    for action in p['legal_actions'].values():
        if action=={'action':'continue'}:continue
        if (preparation and jf_config.ITEM_ID_ASSET_IDENTIFY is True
                and jf_config.ITEM_ID_PROVIDER=='deepseek' and jf_config.ITEM_ID_NATIVE_INVENTORY is True
                and action.get('action')=='fund_identify'
                and set(action)=={'action','letter','y','x','glyph','price','min_sale_offer'}
                and items.get(action['letter'],{}).get('known_type')is not None
                and items[action['letter']].get('class')in ('potion','scroll','tool')
                and all(type(action[k])is int for k in ('y','x','glyph','price','min_sale_offer'))
                and 0<action['price']<=60 and action['min_sale_offer']>0
                and type((p.get('environment',{}).get('identify_funding')or{}).get('actual_gold'))is int
                and action['min_sale_offer']==action['price']+60-(p['environment']['identify_funding']['actual_gold'])
                and (p.get('environment',{}).get('identify_funding')or{}).get('post_purchase_reserve')==60
                and action in (p.get('environment',{}).get('identify_funding')or{}).get('available_actions',[])):
            continue
        if (preparation and jf_config.ITEM_ID_PROVIDER=='deepseek' and jf_config.ITEM_ID_NATIVE_INVENTORY is True
                and action.get('action')=='apply_unicorn_horn' and set(action)=={'action','letter'}
                and items.get(action['letter'],{}).get('known_type')=='unicorn horn'
                and items[action['letter']].get('public_buc')in ('uncursed','blessed')
                and action in (p.get('environment',{}).get('horn_restoration')or{}).get('available_actions',[])):
            continue
        if (preparation and jf_config.ITEM_ID_FOOD_HORN is True
                and jf_config.ITEM_ID_PROVIDER=='deepseek' and jf_config.ITEM_ID_NATIVE_INVENTORY is True
                and action.get('action')in ('probe_food_horn','use_food_horn') and set(action)=={'action','letter'}
                and items.get(action['letter'],{}).get('class')=='tool'
                and items[action['letter']].get('public_buc')in ('uncursed','blessed')
                and items[action['letter']].get('known_empty')is not True
                and ((action['action']=='use_food_horn' and items[action['letter']].get('known_type')=='horn of plenty')
                     or (action['action']=='probe_food_horn' and items[action['letter']].get('known_type')is None
                         and 'horn of plenty' in items[action['letter']].get('possible_types',[])
                         and set(items[action['letter']].get('possible_types',[])) <= {'tooled horn','fire horn','frost horn','horn of plenty'}))
                and action in (p.get('environment',{}).get('food_horn')or{}).get('available_actions',[])):
            continue
        grease_state=p.get('environment',{}).get('grease_preparation')or{}
        if jf_config.ITEM_ID_GREASE is True and not isinstance(grease_state,dict):raise DeepSeekError('config')
        if (preparation and jf_config.ITEM_ID_GREASE is True
                and jf_config.ITEM_ID_PROVIDER=='deepseek' and jf_config.ITEM_ID_NATIVE_INVENTORY is True
                and action.get('action')=='grease' and set(action)=={'action','letter','target'}
                and action['letter']in items and action['target']in items and action['letter']!=action['target']
                and items[action['letter']].get('class')=='tool'
                and items[action['letter']].get('known_type')=='can of grease'
                and items[action['letter']].get('known_empty')is not True
                and (items[action['letter']].get('counts')is None or
                     (isinstance(items[action['letter']]['counts'],list)and len(items[action['letter']]['counts'])==2
                      and all(type(n)is int for n in items[action['letter']]['counts'])
                      and items[action['letter']]['counts'][1]>0))
                and items[action['target']].get('class')in ('armor','weapon')
                and items[action['target']].get('known_type')is not None
                and items[action['letter']].get('public_buc')in ('uncursed','blessed')
                and action in grease_state.get('available_actions',[])):continue
        if (preparation and jf_config.ITEM_ID_SHOP_FOOD_TRADE is True
                and jf_config.ITEM_ID_PROVIDER=='deepseek' and jf_config.ITEM_ID_NATIVE_INVENTORY is True):
            trade=p.get('environment',{}).get('shop_food_trade',{})
            if not isinstance(trade,dict):raise DeepSeekError('config')
            if (action.get('action')=='quote_food_for_trade'
                    and set(action)=={'action','y','x','glyph'}
                    and all(type(action[k])is int for k in ('y','x','glyph'))
                    and action in trade.get('quote_targets',[])):continue
            if (jf_config.ITEM_ID_SHOP_FOOD_BUY is True and action.get('action')=='buy_food'
                    and set(action)=={'action','food_y','food_x','food_glyph','max_food_price'}
                    and all(type(action[k])is int for k in ('food_y','food_x','food_glyph','max_food_price'))
                    and action['max_food_price']>0
                    and type(trade.get('gold_available'))is int
                    and action['max_food_price']<=trade['gold_available']
                    and action in trade.get('buy_targets',[])):continue
            if (action.get('action')=='sell_for_food'
                    and set(action)=={'action','letter','food_y','food_x','food_glyph','max_food_price','min_sale_offer'}
                    and action['letter']in items and action['letter']in trade.get('sellable_refs',[])
                    and items[action['letter']].get('known_type')is not None
                    and all(type(action[k])is int for k in ('food_y','food_x','food_glyph','max_food_price','min_sale_offer'))
                    and action['max_food_price']>0 and action['min_sale_offer']>0
                    and type(trade.get('gold_available'))is int
                    and action['min_sale_offer']==action['max_food_price']-trade['gold_available']
                    and any(isinstance(o,dict)and o.get('y')==action['food_y']and o.get('x')==action['food_x']
                            and o.get('glyph')==action['food_glyph']and o.get('unit_price_ceiling')==action['max_food_price']
                            for o in trade.get('food_offers',[]))):continue
        if (preparation and jf_config.ITEM_ID_SHOP_ARMOR_BUY is True
                and jf_config.SHARED_ARMOR_POLICY is True
                and jf_config.ITEM_ID_PROVIDER=='deepseek' and jf_config.ITEM_ID_NATIVE_INVENTORY is True
                and action.get('action')=='buy_armor'
                and set(action)=={'action','ground_ref','max_price'}
                and type(action['ground_ref'])is str and type(action['max_price'])is int
                and action['max_price']>0):
            acquisition=p.get('environment',{}).get('armor_acquisition')or{}
            if (type(acquisition.get('gold_available'))is int
                    and action['max_price']<=acquisition['gold_available']
                    and sum(i.get('ground_ref')==action['ground_ref']
                            and i.get('price')==action['max_price'] and i.get('count')==1
                            and i.get('conditional_owned_transition',{}).get('refusal','missing')is None
                            for i in acquisition.get('offers',[]))==1):
                continue
        if (preparation and jf_config.ITEM_ID_GROUND_PICKUP is True and action.get('action')=='pickup_ground'
                and (p.get('environment',{}).get('ground_acquisition')or{}).get('pickup_safe')is True
                and set(action)=={'action','ground_ref','count'}and type(action['count'])is int and 1<=action['count']<=10
                and any(i['ground_ref']==action['ground_ref']and action['count']<=i['max_count']for i in (p.get('environment',{}).get('ground_acquisition')or{}).get('items',[]))):continue
        if (preparation and jf_config.ITEM_ID_PROVIDER=='deepseek' and jf_config.ITEM_ID_BOUND_CHARGING is True
                and jf_config.ITEM_ID_NATIVE_INVENTORY is True and action.get('action')=='charge'
                and set(action)=={'action','letter','target'}
                and action['letter']in items and action['target']in items
                and action['letter']!=action['target']
                and items[action['letter']].get('known_type')=='charging'
                and items[action['letter']].get('public_buc')in ('uncursed','blessed')
                and (items[action['target']].get('class')=='wand' or
                     (items[action['target']].get('class')=='tool'
                      and items[action['target']].get('known_type')=='magic marker'
                      and items[action['target']].get('public_buc')in ('uncursed','blessed')
                      and items[action['target']].get('counts')==[0,0]))
                and items[action['target']].get('known_type')is not None
                and isinstance(items[action['target']].get('counts'),list)
                and len(items[action['target']]['counts'])==2
                and all(type(n)is int for n in items[action['target']]['counts'])
                and items[action['target']]['counts'][0]==0
                and items[action['target']]['counts'][1]<=0):continue
        if (preparation and action.get('action')=='write'
                and set(action)=={'action','letter','paper','recipe'}
                and action['letter']in items and action['paper']in items
                and action['letter']!=action['paper']
                and items[action['letter']].get('known_type')=='magic marker'
                and items[action['letter']].get('public_buc')in ('uncursed','blessed')
                and items[action['letter']].get('known_empty')is not True
                and items[action['paper']].get('known_type')=='blank paper'
                and items[action['paper']].get('public_buc')in ('uncursed','blessed')
                and action['recipe']in ('identify','enchant armor','enchant weapon','remove curse')
                and action['recipe']in p.get('environment',{}).get('inventory_preparation',{}).get('game_discovered_scroll_recipes',[])):continue
        if (preparation and action.get('action')=='dip'
                and set(action)=={'action','letter','water'}
                and action['letter']in items and action['water']in items
                and action['letter']!=action['water']
                and items[action['letter']].get('known_type')is not None
                and items[action['letter']].get('public_buc')in ('uncursed','cursed')
                and items[action['water']].get('known_type')=='water'
                and items[action['water']].get('public_buc')=='blessed'):continue
        # apply.c:1484-1499; potion.c:2340-2349. Reuse the existing guarded
        # lamp executor; do not authorize arbitrary tool rubbing or wishes.
        if (preparation and action.get('action')=='rub'
                and set(action)=={'action','letter'}
                and action['letter']in items
                and items[action['letter']].get('class')=='tool'
                and items[action['letter']].get('known_type')=='magic lamp'
                and items[action['letter']].get('public_buc')=='blessed'):continue
        if preparation and action.get('action')in ('wear','wield','put_on','remove','take_off','read','quaff','eat'):
            allowed={'action','letter'}
            if action['action']=='eat':allowed.add('units')
            if action['action']=='put_on':allowed.add('replace')
            if (set(action)<=allowed and {'action','letter'}<=set(action)
                    and action['letter']in items and (items[action['letter']]['known_type']is not None
                        or (jf_config.SHARED_ARMOR_POLICY is True and action['action']=='wear'
                            and items[action['letter']].get('class')=='armor'
                            and any(row.get('shared_armor_transition',{}).get('schema')=='shared_public_armor_transition_v1'
                                    and row['shared_armor_transition'].get('refusal') is None
                                    for key,row in p.get('decision_context',{}).get('actions',{}).items()
                                    if p['legal_actions'].get(key)==action)))
                    and ('replace'not in action or action['replace']in items)
                    and ('units'not in action or type(action['units'])is int and action['units']in (1,2))):
                continue

        if (action.get('action')=='select_identify_target'
                and set(action)=={'action','letter'} and action['letter'] in items
                and p.get('decision_boundary')=='native_identify_menu'):
            continue
        if action.get('action')=='inspect_buc'and set(action)=={'action','letter'}:continue
        if (action.get('action')in ('altar_test','engrave_wand')and set(action)=={'action','letter'}
                and action['letter']in items):continue
        if (action.get('action')=='quote_shop_item'and set(action)=={'action','y','x','glyph'}
                and all(type(action[k])is int for k in ('y','x','glyph'))):continue
        if (action.get('action')=='quote_identify_target'
                and set(action)=={'action','y','x','glyph','identify_target'}
                and action['identify_target']in items
                and all(type(action[k])is int for k in ('y','x','glyph'))):continue
        if (action.get('action')=='read' and set(action)=={'action','letter','identify_target'}
                and items.get(action['letter'],{}).get('known_type')=='identify'
                and action['identify_target']in items and action['identify_target']!=action['letter']):continue
        if (action.get('action')=='buy_identify_target'
                and set(action)=={'action','y','x','glyph','price','identify_target'}
                and action['identify_target']in items
                and all(type(action[k])is int for k in ('y','x','glyph','price'))
                and 0<action['price']<=60):continue
        raise DeepSeekError('config')
    return p
