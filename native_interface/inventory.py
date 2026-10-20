"""Strict shadow decoder for player-public native inventory snapshots.

Not an actor inventory provider: integration remains disabled pending full gates.
"""
import json

FIELDS = {'schema', 'sequence', 'revision', 'available', 'items'}
ITEM_FIELDS = {'letter','class','quantity','display','buc','enchantment','charges','recharges'}


def decode(raw, request):
    if not isinstance(raw, bytes) or len(raw) > 65536:
        raise ValueError('Invalid inventory wire format')
    packet = json.loads(raw)
    if set(packet) != FIELDS or type(packet['schema']) is not int or packet['schema'] != 1:
        raise ValueError('Invalid inventory schema')
    for field in ('sequence', 'revision'):
        if type(packet[field]) is not int or packet[field] < 1:
            raise ValueError('Invalid inventory sequence/revision')
    if packet['sequence'] != request['sequence']:
        raise ValueError('Stale inventory snapshot')
    if type(packet['available']) is not bool or not isinstance(packet['items'], list):
        raise ValueError('Invalid inventory availability/items')
    if not packet['available'] and packet['items']:
        raise ValueError('Unavailable inventory contains items')
    seen = set()
    for item in packet['items']:
        if set(item) != ITEM_FIELDS:
            raise ValueError('Invalid inventory item fields')
        for field in ('letter','class','quantity'):
            if type(item[field]) is not int or item[field] < 1:
                raise ValueError('Invalid inventory integer')
        if item['letter'] > 255 or item['class'] > 255 or item['letter'] in seen:
            raise ValueError('Invalid or duplicate inventory reference')
        seen.add(item['letter'])
        if not isinstance(item['display'],str) or item['buc'] not in (None,'blessed','uncursed','cursed'):
            raise ValueError('Invalid public inventory description')
        for field in ('enchantment','charges','recharges'):
            if item[field] is not None and type(item[field]) is not int:
                raise ValueError('Invalid known inventory value')
        if (item['charges'] is None) != (item['recharges'] is None):
            raise ValueError('Partial charge knowledge')
    # Session is owned by the same per-game producer as the request, not native memory.
    return dict(packet, session=request['session'])
