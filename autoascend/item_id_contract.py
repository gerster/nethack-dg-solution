"""Shared identification-only request contract; no transport or credentials."""
import json
from .deepseek_advisor import DeepSeekError

def validate_messages(messages, system):
    if len(messages)!=2 or messages[0]!={'role':'system','content':system}or messages[1]['role']!='user':raise DeepSeekError('config')
    p=json.loads(messages[1]['content'])
    if p.get('scope')!='item_identification_only_v1'or not p.get('snapshot_id'):raise DeepSeekError('config')
    items={item['ref']:item for item in p['items']}
    for action in p['legal_actions'].values():
        if action=={'action':'continue'}:continue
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
