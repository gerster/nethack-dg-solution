"""Native task-owned dagger wield, sword restoration and safe refusal controls."""
import ctypes
import json
import os
from unittest.mock import patch
from nle.nethack import nethack
from response import BoundInput
from shadow_check import WORK, KEYS
from wield_task import WieldTask, inventory


def main():
    with patch.dict(os.environ, {'NLE_PUBLIC_SHADOW': '1'}), patch.object(nethack, 'DLPATH', str(WORK / 'build/libnethack.so')):
        game = nethack.Nethack(observation_keys=KEYS, playername='Agent-val-dwa-law-fem',
            ttyrec=None, hackdir=str(WORK / 'build/dat'), copy=True)
        try:
            game.set_initial_seeds(7, 7, False)
            obs = game.reset()
            dll = ctypes.CDLL(game.dlpath)
            getter = dll.nle_public_request_json; getter.restype = ctypes.c_char_p
            calls = []
            def step(key):
                calls.append(key)
                return game.step(key)
            bound = BoundInput(getter, step)
            inv = inventory(obs)
            sword = [(k,v) for k,v in inv.items() if 'long sword' in v]
            dagger = [(k,v) for k,v in inv.items() if 'dagger' in v]
            assert len(sword) == len(dagger) == 1
            missing = WieldTask(255, 'a missing sword')
            missing.run(bound, obs)
            assert missing.status == 'blocked' and calls == []
            first = WieldTask(*dagger[0]); obs = first.run(bound, obs)
            assert first.status == 'completed', first.reason
            assert [k for k in calls if k != 32] == list(b'w*b')
            second = WieldTask(*sword[0]); obs = second.run(bound, obs)
            assert second.status == 'completed', second.reason
            assert [k for k in calls if k != 32] == list(b'w*bw*a')
            before = len(calls)
            try:
                second.run(bound, obs)
            except ValueError:
                pass
            else:
                raise AssertionError('Completed task restarted')
            assert len(calls) == before
            # A different native question cannot be used as a command boundary.
            obs, _ = game.step(ord('e'))
            interrupted = WieldTask(*dagger[0]); interrupted.run(bound, obs)
            assert interrupted.status == 'unresolved' and len(calls) == before
            bound.respond(bound.request(), 27)
            obs, done = game.step(ord('.'))
            assert not done and bound.request()['request']['kind'] == 'command'
            receipt = {'schema': 1, 'dagger_task': first.status, 'sword_restoration': second.status,
                'missing_target_zero_inputs': True, 'restarted_task_zero_inputs': True,
                'foreign_question_zero_inputs': True, 'normal_wait_handoff': True,
                'accepted_keys': calls, 'final_public_inventory': inventory(obs),
                'limitations': ['No actual fried tin/drop recovery in this fixture',
                    'No welded/threat control yet', 'No bot hook or gameplay efficacy evidence']}
            (WORK / 'wield_task_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
            print(json.dumps(receipt))
        finally:
            game.close()

if __name__ == '__main__':
    main()
