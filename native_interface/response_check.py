"""Native menu selection, equipment receipt, stale/foreign/tampered refusals."""
import copy
import ctypes
import hashlib
import json
import os
from unittest.mock import patch
from nle.nethack import nethack
from response import BoundInput
from shadow_check import WORK, KEYS


def main():
    with patch.dict(os.environ, {'NLE_PUBLIC_SHADOW': '1'}), patch.object(nethack, 'DLPATH', str(WORK / 'build/libnethack.so')):
        game = nethack.Nethack(observation_keys=KEYS, playername='Agent-val-dwa-law-fem',
            ttyrec=None, hackdir=str(WORK / 'build/dat'), copy=True)
        try:
            game.set_initial_seeds(7, 7, False)
            game.reset()
            dll = ctypes.CDLL(game.dlpath)
            getter = dll.nle_public_request_json
            getter.restype = ctypes.c_char_p
            calls = []
            def step(key):
                calls.append(key)
                return game.step(key)
            bound = BoundInput(getter, step)
            game.step(ord('w'))
            question = bound.request()
            obs, _ = game.step(ord('*'))
            menu = bound.request()
            assert menu['request']['kind'] == 'menu'
            rows = menu['request']['menu_rows']
            dagger = [r for r in rows if 'dagger' in r['text'] and r['selector']]
            assert len(dagger) == 1, rows
            screen = '\n'.join(bytes(row).decode('latin1') for row in obs[3])
            assert dagger[0]['text'].strip() in screen, (dagger[0], screen)
            rejected = []
            def refuse(label, request, key):
                before = len(calls)
                snapshot = getter()
                try:
                    bound.respond(request, key)
                except ValueError:
                    pass
                else:
                    raise AssertionError(label + ' accepted')
                assert len(calls) == before and getter() == snapshot
                rejected.append(label)
            refuse('stale question', question, 27)
            foreign = copy.deepcopy(menu); foreign['session'] = 'foreign'
            refuse('foreign session', foreign, 27)
            tampered = copy.deepcopy(menu); tampered['request']['kind'] = 'key'
            refuse('tampered kind', tampered, 27)
            refuse('invalid menu choice', menu, 0)
            obs, done = bound.respond(menu, dagger[0]['selector'])
            assert not done
            inventory = [bytes(row).split(b'\0')[0].decode('latin1') for row in obs[6]]
            assert any('dagger' in row and 'weapon in hand' in row for row in inventory), inventory
            refuse('replayed consumed menu', menu, dagger[0]['selector'])
            game.step(ord('w'))
            cancel = bound.request()
            obs, done = bound.respond(cancel, 27)
            assert not done and getter() != json.dumps(cancel['request']).encode()
            assert json.loads(getter())['kind'] == 'command'
            assert len(calls) == 2
            receipt = {'schema': 1, 'native_dagger_wield_verified': True,
                'native_cancel_to_normal_input': True, 'refusals_zero_native_inputs': rejected,
                'accepted_keys': calls, 'menu': menu['request'], 'inventory_after_wield': inventory,
                'library_sha256': hashlib.sha256((WORK / 'build/libnethack.so').read_bytes()).hexdigest(),
                'limitations': ['Opt-in test adapter only; no bot transaction consumer',
                    'No pagination/group selector test', 'No gameplay/strategy benefit established']}
            (WORK / 'response_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
            print(json.dumps({'wield': 'PASS', 'cancel': 'PASS', 'zero_input_refusals': len(rejected)}))
        finally:
            game.close()

if __name__ == '__main__':
    main()
