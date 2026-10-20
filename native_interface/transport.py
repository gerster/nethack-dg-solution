"""Player-public request envelope; no native handles cross process boundaries."""
import json
import uuid
import numpy as np

KEY = 'public_native_request'
FIELDS = {'schema','sequence','kind','prompt','choices','default_key','menu_page','menu_rows','session'}
KINDS = {'command','key','question','text','extended_command','menu','more'}


def validate(request):
    if set(request) != FIELDS or request['schema'] != 1:
        raise ValueError('Invalid public request schema')
    if request['kind'] not in KINDS or type(request['sequence']) is not int or request['sequence'] < 1:
        raise ValueError('Invalid public request kind/sequence')
    if not isinstance(request['session'], str) or len(request['session']) != 32:
        raise ValueError('Invalid request session')
    for field in ('prompt','choices'):
        if not isinstance(request[field], str):
            raise ValueError('Invalid public prompt')
    if type(request['default_key']) is not int or not 0 <= request['default_key'] <= 255:
        raise ValueError('Invalid default key')
    if type(request['menu_page']) is not int or request['menu_page'] < -1:
        raise ValueError('Invalid public page')
    if not isinstance(request['menu_rows'], list):
        raise ValueError('Invalid public menu')
    for row in request['menu_rows']:
        if set(row) != {'text','selector','selected'} or not isinstance(row['text'],str) or type(row['selected']) is not bool:
            raise ValueError('Invalid public menu row')
        if type(row['selector']) is not int or not 0 <= row['selector'] <= 255:
            raise ValueError('Invalid public selector')
    return request


def decode(observation):
    if KEY not in observation:
        return None
    packet = observation[KEY]
    if not isinstance(packet,np.ndarray) or packet.dtype != np.uint8 or packet.ndim != 1 or packet.size > 65536:
        raise ValueError('Invalid native request wire format')
    return validate(json.loads(packet.tobytes()))


class Producer:
    def __init__(self, getter, inventory_getter=None):
        self._getter = getter
        self._inventory_getter = inventory_getter
        self._session = uuid.uuid4().hex

    def attach(self, observation):
        request = json.loads(self._getter())
        request['session'] = self._session
        validate(request)
        encoded = json.dumps(request, separators=(',',':')).encode()
        if len(encoded) > 65536:
            raise ValueError('Native public request exceeds wire limit')
        output = dict(observation)
        output[KEY] = np.frombuffer(encoded, dtype=np.uint8).copy()
        if self._inventory_getter is not None:
            from native_interface.inventory import decode as decode_inventory
            inventory = decode_inventory(self._inventory_getter(), request)
            inventory_bytes = json.dumps(inventory, separators=(',',':')).encode()
            if len(inventory_bytes) > 65536:
                raise ValueError('Native inventory exceeds wire limit')
            output['public_native_inventory'] = np.frombuffer(inventory_bytes, dtype=np.uint8).copy()
        return output
