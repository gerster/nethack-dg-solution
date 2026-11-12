"""Offline proposal-generation trigger measurements; not live scheduling.

These signatures authorize no action or reuse of a plan. The narrow capability
projection intentionally ignores quantities and numeric charge updates: it is a
candidate to test, not a claim that those facts cannot change planning value.
"""
import hashlib,json


def signatures(packet):
    items=packet['items'];env=packet['environment']
    native={i['ref']:i for i in env.get('native_inventory',{}).get('items',[])}
    capabilities=[]
    for item in items:
        if item['ref']=='$':
            continue  # Wallet changes must be assessed through purchase capabilities.
        n=native.get(item['ref'],{})
        charges=n.get('charges')
        capabilities.append({
            'class':item.get('class'),'known_type':item.get('known_type'),
            'possible_types':item.get('possible_types'),'missing':item.get('missing'),
            'public_buc':item.get('public_buc'),'known_empty':item.get('known_empty'),
            'enchantment':n.get('enchantment'),'slots':sorted(n.get('slots',[])),
            'charge_knowledge':'unknown' if charges is None else 'empty' if charges==0 else 'positive',
        })
    canonical=lambda value:json.dumps(value,sort_keys=True,separators=(',',':'))
    unique=sorted({canonical(c) for c in capabilities})
    summary={'capabilities':unique,'action_families':sorted({a['action'] for a in packet['legal_actions'].values()}),
             'needs':packet.get('needs',{}),
             'known_intrinsics':env.get('inventory_preparation',{}).get('confirmed_passive_intrinsics',[])}
    h=lambda value:hashlib.sha256(canonical(value).encode()).hexdigest()
    return {'any_inventory':h(items),
            'any_nonwallet_native':h([n for r,n in sorted(native.items()) if r!='$']),
            'legal_menu':h(packet['legal_actions']),
            'coarse_capabilities':h(summary)}
