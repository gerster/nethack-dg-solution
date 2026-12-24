"""Real native menu via process pipe and production ArenaEnvAdapter queues."""
import ctypes
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import threading
from unittest.mock import patch
from nle.nethack import nethack

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))
from native_interface.transport import Producer, decode, KEY
from shadow_check import WORK, KEYS


def child(connection):
    from arena_adapter import ArenaEnvAdapter, _ACTIONS
    adapter = ArenaEnvAdapter()
    outcome = queue.Queue()
    def worker():
        try:
            obs, *_ = adapter.step(ord('w'))
            question = adapter.native_request()
            assert question['kind'] == 'question'
            adapter.bind_native_input(question, ord('*'))
            obs, *_ = adapter.step(ord('*'))
            menu = adapter.native_request()
            assert menu['kind'] == 'menu'
            try:
                adapter.bind_native_input(question, 27)
            except ValueError:
                pass
            else:
                raise AssertionError('Stale delivered observation accepted')
            row = next(r for r in menu['menu_rows'] if 'dagger' in r['text'])
            adapter.bind_native_input(menu, row['selector'])
            obs, *_ = adapter.step(row['selector'])
            for _ in range(4):
                if adapter.native_request()['kind'] != 'more': break
                obs, *_ = adapter.step(32)
            inv = [bytes(r).split(b'\0')[0].decode('latin1') for r in obs['inv_strs']]
            assert any('dagger' in s and 'weapon in hand' in s for s in inv)
            assert adapter.native_request()['kind'] == 'command'
            # Wrong bound key rejected before the production action queue.
            current = adapter.native_request()
            adapter.bind_native_input(current, ord('s'))
            try:
                adapter.step(ord('.'))
            except ValueError:
                pass
            else:
                raise AssertionError('Wrong action queued')
            assert adapter._actions.empty()
            outcome.put(('ok', {'native_dagger_wield':True,'stale_and_wrong_action_refused':True,
                'child_pid':os.getpid(),'request_session':current['session']}))
        except BaseException as error:
            outcome.put(('error',repr(error)))
    thread = threading.Thread(target=worker,daemon=True);thread.start()
    while thread.is_alive() or not outcome.empty():
        try:
            status = outcome.get_nowait()
        except queue.Empty:
            try:
                index = adapter.next_action_index(.1)
            except queue.Empty:
                continue
            connection.send(('action',int(_ACTIONS[index])))
            observation = connection.recv()
            assert adapter.provide_observation(observation)
        else:
            connection.send(status);return


def main():
    with patch.dict(os.environ,{'NLE_PUBLIC_SHADOW':'1'}), patch.object(nethack,'DLPATH',str(WORK/'build/libnethack.so')):
        game = nethack.Nethack(observation_keys=KEYS,playername='Agent-val-dwa-law-fem',
            ttyrec=None,hackdir=str(WORK/'build/dat'),copy=True)
        try:
            game.set_initial_seeds(7,7,False); game.reset()
            dll=ctypes.CDLL(game.dlpath); getter=dll.nle_public_request_json;getter.restype=ctypes.c_char_p
            producer=Producer(getter)
            public = json.loads(getter())
            public['hidden_nutrition'] = 123
            try:
                Producer(lambda:json.dumps(public)).attach({})
            except ValueError:
                pass
            else:
                raise AssertionError('Nonpublic envelope field accepted')

            ctx=mp.get_context('spawn');parent,remote=ctx.Pipe()
            process=ctx.Process(target=child,args=(remote,));process.start(); remote.close()
            actions=[]
            for _ in range(16):
                if not parent.poll(30):raise RuntimeError('Transport worker did not respond')
                kind,payload=parent.recv()
                if kind=='error':raise RuntimeError(payload)
                if kind=='ok':break
                assert kind=='action'
                obs,done=game.step(payload);assert not done
                actions.append(payload)
                envelope=producer.attach(dict(zip(KEYS,obs)))
                assert decode(envelope)['sequence']>0
                parent.send(envelope)
            else:raise AssertionError('Input budget exceeded')
            process.join(5); assert process.exitcode==0
            assert payload['child_pid']!=os.getpid()
            receipt={'schema':1,**payload,'parent_pid':os.getpid(),'actions':actions,
                'native_handles_crossed_process':False,'production_adapter_used':True,'unknown_field_rejected':True,
                'limitations':['No arena environment hook yet','No bot fullgame or efficacy evidence']}
            (WORK/'transport_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
            print(json.dumps(receipt))
        finally:
            if 'process' in locals() and process.is_alive():process.terminate();process.join()
            game.close()

if __name__=='__main__':main()
