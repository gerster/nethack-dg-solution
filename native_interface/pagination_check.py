"""Exercise native five-page public command menu and page-bound stale refusal."""
import ctypes
import json
import os
from unittest.mock import patch
from nle.nethack import nethack
import shadow_check
from response import BoundInput
from shadow_check import WORK, KEYS


def main():
    shadow_check.ACTIONS = list(b'#?\n') + [32] * 4 + [27]
    off, _ = shadow_check.run(False)
    on, events = shadow_check.run(True)
    assert off == on
    menus = [row['event'] for row in events if row['event']['kind'] == 'menu']
    assert [m['menu_page'] for m in menus] == [0, 1, 2, 3, 4]
    assert [len(m['menu_rows']) for m in menus] == [23, 23, 23, 23, 4]
    assert all(m['menu_rows'] != menus[0]['menu_rows'] for m in menus[1:])
    with patch.dict(os.environ, {'NLE_PUBLIC_SHADOW': '1'}), patch.object(nethack, 'DLPATH', str(WORK / 'build/libnethack.so')):
        game = nethack.Nethack(observation_keys=KEYS, playername='Agent-val-dwa-law-fem',
            ttyrec=None, hackdir=str(WORK / 'build/dat'), copy=True)
        try:
            game.set_initial_seeds(7, 7, False)
            game.reset()
            dll = ctypes.CDLL(game.dlpath)
            getter = dll.nle_public_request_json; getter.restype = ctypes.c_char_p
            calls = []
            def step(key):
                calls.append(key)
                return game.step(key)
            bound = BoundInput(getter, step)
            for key in b'#?\n':
                game.step(key)
            first = bound.request()
            obs, _ = game.step(32)
            second = bound.request()
            assert first['request']['menu_page'] == 0 and second['request']['menu_page'] == 1
            before = getter()
            try:
                bound.respond(first, 27)
            except ValueError:
                pass
            else:
                raise AssertionError('Stale page accepted')
            assert getter() == before and calls == []
            screen = '\n'.join(bytes(row).decode('latin1') for row in obs[3])
            for row in second['request']['menu_rows']:
                if row['text'].strip():
                    assert row['text'].strip() in screen, row
            bound.respond(second, 27)
            assert calls == [27]
        finally:
            game.close()
    receipt = {'schema': 1, 'public_observations_identical': True,
        'frames_per_arm': len(on), 'pages': menus,
        'page_1_text_matches_display': True, 'stale_page_zero_input_refusal': True,
        'limitations': ['Read-only command list menu, not autoassigned selectable menu',
            'No group/count selection or pagination response helper',
            'No bot integration or gameplay benefit tested']}
    (WORK / 'pagination_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'pages': len(menus), 'neutrality': 'PASS', 'stale_page': 'REFUSED_WITHOUT_INPUT'}))

if __name__ == '__main__':
    main()
